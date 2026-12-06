# Third-party notices

- **MeZO**: Malladi et al., *Fine-Tuning Language Models with Just Forward
  Passes*. Baseline and prompt reference: `princeton-nlp/MeZO`,
  [552cb1b](https://github.com/princeton-nlp/MeZO/tree/552cb1b710767f9a6e1dc8f9645d7640376f9941).
  See `licenses/MeZO-MIT.txt` for the upstream notice.
- **ZO-Muon**: Lang et al., *Powering Up Zeroth-Order Training via Subspace
  Gradient Orthogonalization*. Estimator and quintic reference:
  `OPTML-Group/ZO-Muon`,
  [166a8f3](https://github.com/OPTML-Group/ZO-Muon/tree/166a8f33d88d54906dad13702a38f31910b5da26).
  See `licenses/ZO-Muon-MIT.txt` for the upstream notice. The paper explains
  how our reconstructed baseline differs from the released implementation.
- **Muon**: Jordan et al., *Muon: An optimizer for hidden layers in neural
  networks*. See `licenses/Muon-MIT.txt` for the upstream notice.
- **Model and dataset**: [OPT-125M](https://huggingface.co/facebook/opt-125m)
  and [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) are fetched
  from their providers at the revisions in `configs/foundation.yaml`. They
  remain subject to their own terms, separate from the code license.
- **Paper style**: The optional LaTeX build uses the official
  [NeurIPS 2015 style](https://neurips.cc/Conferences/2015/PaperInformation/StyleFiles).
  The `.sty` file is fetched separately, as described in the README.
