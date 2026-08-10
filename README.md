# CS-FDTR Two-Stage Thermal-Property Mapping

A compact Python/Jupyter implementation of a two-stage workflow for thermal-property microscopy using frequency-domain thermoreflectance with compressive sensing (CS-FDTR):

1. **Pointwise FDTR fitting** converts sparse multi-frequency phase measurements into sparse thermal-property maps.
2. **DCT-FISTA reconstruction** reconstructs full thermal-property maps from the fitted sparse measurements.

The repository contains the core code, two runnable notebooks, and two compact HUST interface reference examples so that the complete fitting and reconstruction workflow can be reproduced without external data.

## Repository structure

```text
fdtr-two-stage-workflow/
├── workflow/
│   ├── __init__.py
│   ├── pointwise_fitting.py
│   └── cs_reconstruction.py
├── notebooks/
│   ├── 01_pointwise_fitting.ipynb
│   └── 02_cs_reconstruction.ipynb
├── examples/
│   ├── HUST_interface_15%_sampling/
│   └── HUST_interface_25%_sampling/
├── results/
│   ├── HUST_interface_15%_sampling/
│   └── HUST_interface_25%_sampling/
├── hardware/
│   ├── CS_FDTR_hardware_sampling_core_excerpt.m
│   └── README.md
├── README.md
├── LICENSE
├── CITATION.cff
├── CITATION.bib
├── requirements.txt
└── pyproject.toml
```

## Bundled reference examples

Two cumulative HUST-interface sampling datasets are included:

- `examples/HUST_interface_15%_sampling/HUST_interface_15%_sampling.mat` — 5,940 sampled pixels on a 199 × 199 grid (14.9996%).
- `examples/HUST_interface_25%_sampling/HUST_interface_25%_sampling.mat` — cumulative 9,900 sampled pixels (24.9994%). It contains all 5,940 positions in the 15% example plus 3,960 additional non-overlapping positions.

Both datasets retain the first six modulation-frequency points. The Stage-1 reference fit jointly varies the interface thermal conductance `G_after_layer_2` and the isotropic thermal conductivity `k_iso_layer_3`. Stage 2 reconstructs only `G_after_layer_2` with log-domain DCT-FISTA; `k_iso_layer_3` is retained as a fitted sparse nuisance/companion parameter and is not compressed-sensing reconstructed.

The repository includes the actually generated reference outputs under:

```text
results/HUST_interface_15%_sampling/
results/HUST_interface_25%_sampling/
```

A direct 15%/25% reconstruction comparison is included at:

![15% and 25% reconstruction comparison](results/G_after_layer_2_15_vs_25_comparison.png)

Each result directory contains `pointwise_fitting/`, `cs_reconstruction/`, and `processing_summary.json`. The 25% Stage-1 run is incremental: the first 5,940 already processed pixels are skipped and only the 3,960 newly added pixels are fitted.

The numerical model parameters are demonstration values and must be replaced for quantitative analysis of another sample.

## Installation

Python 3.10-3.12 is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

The package may also be installed in editable mode:

```bash
python -m pip install -e ".[notebook]"
```

## Usage

For the bundled incremental example, process the two files in the same Stage-1 session, in this order:

```text
examples/HUST_interface_15%_sampling/HUST_interface_15%_sampling.mat
examples/HUST_interface_25%_sampling/HUST_interface_25%_sampling.mat
```

The first call fits 5,940 sampled pixels. The second file contains 9,900 cumulative samples, so the second call skips those 5,940 existing positions and fits only 3,960 new positions.

Run the notebooks in order:

```text
notebooks/01_pointwise_fitting.ipynb
notebooks/02_cs_reconstruction.ipynb
```

The first stage jointly fits `G_after_layer_2` and `k_iso_layer_3` in the bundled example; the second stage reconstructs only `G_after_layer_2`. Measured positions are identified from the actual finite nonzero `R`/`Phi` signals rather than `random_sampling_matrix`.

Reference outputs produced by the bundled example are already stored in `results/`. For new data, change the MAT-file path and output directory in the notebooks.


## Hardware random-sampling reference

The repository also includes the core MATLAB GUIDE logic used on the acquisition side to implement sparse random sampling:

```text
hardware/CS_FDTR_hardware_sampling_core_excerpt.m
hardware/README.md
```

The hardware reference covers sampling-rate input, loading a previous sampling-index list, generation of additional non-overlapping random points, and serpentine stage scanning. With the supplied logic, the GUI sampling rate represents the **new fraction added in the current acquisition**. For example, an initial 15% scan uses `0.15`; after loading those positions, an additional `0.10` produces approximately 25% cumulative sampling.

The hardware file is intentionally kept separate from the Python fitting/reconstruction modules because the full acquisition sequence depends on the laboratory stage controller, Zurich Instruments `ziDAQ` interface, and experiment-specific signal acquisition code. See `hardware/README.md` for integration details.

## Parallel fitting

Stage 1 supports cross-platform CPU multiprocessing. The recommended setting is:

```python
n_jobs = -2
parallel_start_method = "auto"
```

`auto` selects an appropriate multiprocessing start method for Windows, Linux, and macOS. Set `n_jobs=1` to force serial execution.

## Citation

Scholarly work using this software, its implementation, or the associated compressive-sensing FDTR methodology must cite:

> Haobo Yang, Zhenguo Zhu, Zhongnan Xie, Jinhong Du, Shuo Bai, Hong Guo, Te-Huan Liu, Ronggui Yang, and Xin Qian, “Thermal-property microscopy with compressive-sensing frequency-domain thermoreflectance,” *Physical Review Applied* **24**, 014033 (2025). DOI: 10.1103/jqgf-zgtq

Citation metadata is provided in `CITATION.cff` and `CITATION.bib`.

## Update information 

CS-FDTR_V2.1 introduces two main computational improvements. First, the FDTR signal inversion is implemented in Python with parallel pixel-wise fitting, allowing independent spatial measurement points to be processed simultaneously across multiple CPU cores. This substantially accelerates the extraction of local thermal properties than using with Matlab, particularly for large-area thermal-property maps and incremental measurements with thousands of sampled pixels. Second, the compressed-sensing reconstruction is implemented using a DCT-FISTA solver. The thermal-property image is represented sparsely in the discrete cosine transform (DCT) domain, while FISTA efficiently solves the corresponding L1-regularized optimization problem through iterative gradient and soft-thresholding steps. Compared with more general-purpose optimization approaches, DCT-FISTA requires only fast DCT/IDCT operations, has low memory overhead, provides efficient convergence for large two-dimensional images, and makes the reconstruction workflow easier to reproduce and extend.

## License and usage rights

This software is provided under the custom **Academic Research Use License** in `LICENSE`.

The software may be used and internally modified for non-commercial academic research and educational purposes subject to the terms of `LICENSE`. Redistribution, commercial use, sublicensing, and publication of modified copies require prior written permission from the copyright holders.

## Scientific caution

The model parameters shown in the notebooks are demonstration values. Replace layer thicknesses, heat capacities, conductivities, interface conductances, beam radii, offsets, fitting flags, and parameter bounds with values appropriate to the actual sample before quantitative analysis.
