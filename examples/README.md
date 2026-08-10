# Reference HUST interface examples

This directory contains two cumulative FDTR input datasets:

- `HUST_interface_15%_sampling` — 5,940 sampled pixels on a 199 × 199 grid (14.9996%).
- `HUST_interface_25%_sampling` — cumulative 9,900 sampled pixels (24.9994%), containing every 15% position plus 3,960 additional non-overlapping positions.

Both examples retain the first six modulation-frequency points. The reference Stage-1 calculation jointly fits `G_after_layer_2` and `k_iso_layer_3`, while Stage 2 reconstructs only `G_after_layer_2` with log-domain DCT-FISTA.

Process the 15% file first and the 25% file second in the same `PointwiseFittingSession`. The second call skips the already processed 5,940 positions and fits only the 3,960 newly added positions.

The corresponding generated outputs are stored under `../results/HUST_interface_15%_sampling/` and `../results/HUST_interface_25%_sampling/`.
