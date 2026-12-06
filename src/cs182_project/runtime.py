"""Explicit device, environment, model provenance, and synchronized measurements."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import resource
import subprocess
import time

import psutil
import torch

from .core import ROOT, digest, setup_cache, source_snapshot


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def select_device(name: str = "mps") -> torch.device:
    if name not in ("cpu", "mps"):
        raise ValueError("Chunk 1 supports explicit cpu or mps devices")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable; choose --device cpu explicitly")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Blanket MPS CPU fallback must be disabled for this protocol")
    return torch.device(name)


def environment(device: torch.device) -> dict:
    def sysctl(key):
        try:
            return subprocess.check_output(
                ["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return platform.processor() or platform.machine()

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "macos": platform.mac_ver()[0],
        "machine": platform.machine(),
        "chip": sysctl("machdep.cpu.brand_string"),
        "physical_memory_bytes": psutil.virtual_memory().total,
        "packages": {
            n: importlib.metadata.version(n)
            for n in (
                "torch",
                "transformers",
                "datasets",
                "tokenizers",
                "huggingface-hub",
                "numpy",
                "pyarrow",
                "pytest",
                "psutil",
            )
        },
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "device": str(device),
        "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "unset"),
        "torch_cpu_threads": torch.get_num_threads(),
        "implementation_snapshot": source_snapshot(),
    }


def memory_snapshot(device: torch.device) -> dict:
    result = {
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "process_lifetime_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "system_available_bytes": psutil.virtual_memory().available,
    }
    if device.type == "mps":
        result.update(
            mps_current_allocated_bytes=torch.mps.current_allocated_memory(),
            mps_driver_allocated_bytes=torch.mps.driver_allocated_memory(),
            mps_recommended_max_bytes=torch.mps.recommended_max_memory(),
        )
    return result


def load_model(config: dict, device: torch.device):
    setup_cache()
    from transformers import AutoModelForCausalLM

    spec = config["model"]
    model, info = AutoModelForCausalLM.from_pretrained(
        spec["repo"],
        revision=spec["revision"],
        dtype=torch.float32,
        use_safetensors=False,
        cache_dir=ROOT / ".cache/huggingface/hub",
        attn_implementation=spec["attention_implementation"],
        output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(f"Checkpoint did not load exactly: {info}")
    if model.config._commit_hash != spec["revision"]:
        raise RuntimeError("Resolved checkpoint revision differs from the frozen configuration")
    model.config.use_cache = False
    model.eval()
    model.to(device)
    if not all(p.dtype == torch.float32 for p in model.parameters()):
        raise RuntimeError("Expected all model parameters in FP32")
    tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    if not tied:
        raise RuntimeError("Expected the original tied pretrained OPT LM head")
    inventory = [
        {"name": n, "shape": list(p.shape), "numel": p.numel(), "requires_grad": p.requires_grad}
        for n, p in model.named_parameters()
    ]
    metadata = {
        "repo": spec["repo"],
        "requested_revision": spec["revision"],
        "resolved_revision": model.config._commit_hash,
        "unique_parameters": sum(p.numel() for p in model.parameters()),
        "tied_input_output": tied,
        "dtype": "float32",
        "training": model.training,
        "inventory": inventory,
        "inventory_hash": digest(inventory),
        "loading_info": info,
    }
    return model, metadata


def timed_transfer(batch: dict, device: torch.device) -> tuple[dict, float]:
    synchronize(device)
    start = time.perf_counter()
    moved = {k: v.to(device) for k, v in batch.items()}
    synchronize(device)
    return moved, time.perf_counter() - start
