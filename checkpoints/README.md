# OPT-125M/SST-2 checkpoint downloads

Download a ZIP below and follow the [evaluation instructions](../README.md#download-and-verify-checkpoints).
Exact byte sizes and SHA-256 checksums are in [manifest.json](manifest.json).
The selected position is given in training forwards; held-out accuracy is out of 1,000 examples.

## Main comparison

| Method | Seed | Selected forwards | Held-out accuracy | Candidate CE | Download |
| :--- | ---: | ---: | ---: | ---: | :--- |
| MeZO | 0 | 20,000 | 84.0% | 0.369876 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-mezo-seed0.zip) |
| MeZO | 1 | 20,000 | 83.8% | 0.362437 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-mezo-seed1.zip) |
| MeZO | 2 | 20,000 | 84.0% | 0.364753 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-mezo-seed2.zip) |
| ZO-Muon | 0 | 6,000 | 78.6% | 0.435431 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-zomuon-seed0.zip) |
| ZO-Muon | 1 | 3,000 | 82.6% | 0.388187 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-zomuon-seed1.zip) |
| ZO-Muon | 2 | 2,000 | 82.5% | 0.398737 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-zomuon-seed2.zip) |
| Variance, c = 0.25 | 0 | 1,000 | 81.1% | 0.439027 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-soft-c0.25-seed0.zip) |
| Variance, c = 0.25 | 1 | 3,000 | 81.7% | 0.409671 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-soft-c0.25-seed1.zip) |
| Variance, c = 0.25 | 2 | 3,000 | 83.4% | 0.403205 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-soft-c0.25-seed2.zip) |
| Variance, c = 1 | 0 | 5,000 | 82.1% | 0.389096 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-soft-c1-seed0.zip) |
| Variance, c = 1 | 1 | 6,000 | 83.2% | 0.381152 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-soft-c1-seed1.zip) |
| Variance, c = 1 | 2 | 5,000 | 83.1% | 0.388377 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-soft-c1-seed2.zip) |
| Variance, c = 4 | 0 | 15,000 | 85.6% | 0.346185 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-soft-c4-seed0.zip) |
| Variance, c = 4 | 1 | 9,000 | 84.8% | 0.358637 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-soft-c4-seed1.zip) |
| Variance, c = 4 | 2 | 8,000 | 83.8% | 0.384072 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-soft-c4-seed2.zip) |

## Exploratory comparison

| Method | Seed | Selected forwards | Held-out accuracy | Candidate CE | Download |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Variance, c = 4 | 6 | 9,000 | 84.0% | 0.371762 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-variance-c4-seed6.zip) |
| Variance, c = 4 | 7 | 9,000 | 83.9% | 0.363672 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-variance-c4-seed7.zip) |
| Variance, c = 4 | 8 | 8,000 | 85.3% | 0.358982 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-variance-c4-seed8.zip) |
| Variance, c = 8 | 6 | 20,000 | 85.4% | 0.350768 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-variance-c8-seed6.zip) |
| Variance, c = 8 | 7 | 20,000 | 84.1% | 0.382621 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-variance-c8-seed7.zip) |
| Variance, c = 8 | 8 | 15,000 | 86.6% | 0.349050 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-variance-c8-seed8.zip) |
| Variance, c = 16 | 6 | 17,000 | 87.5% | 0.328513 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-variance-c16-seed6.zip) |
| Variance, c = 16 | 7 | 20,000 | 84.3% | 0.380539 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-variance-c16-seed7.zip) |
| Variance, c = 16 | 8 | 19,000 | 85.7% | 0.346982 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-variance-c16-seed8.zip) |
| Energy and shape, c = 8 | 6 | 20,000 | 85.7% | 0.347897 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-energy-shape-c8-seed6.zip) |
| Energy and shape, c = 8 | 7 | 17,000 | 83.5% | 0.388118 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-energy-shape-c8-seed7.zip) |
| Energy and shape, c = 8 | 8 | 15,000 | 86.3% | 0.349544 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-energy-shape-c8-seed8.zip) |

## Additional baseline seeds

| Method | Seed | Selected forwards | Held-out accuracy | Candidate CE | Download |
| :--- | ---: | ---: | ---: | ---: | :--- |
| MeZO | 3 | 20,000 | 84.7% | 0.374765 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-mezo-seed3.zip) |
| MeZO | 4 | 20,000 | 84.4% | 0.368887 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-mezo-seed4.zip) |
| ZO-Muon | 3 | 6,000 | 80.5% | 0.429009 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-zomuon-seed3.zip) |
| ZO-Muon | 4 | 3,000 | 83.4% | 0.386455 | [ZIP (501 MB)](https://github.com/jujumumu/SoftSpectralFilteringForZO-Muon/releases/download/paper-v1/opt125m-sst2-zomuon-seed4.zip) |
