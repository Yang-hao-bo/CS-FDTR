# Reference results

Stage 1 jointly fits `G_after_layer_2` and `k_iso_layer_3` at every sampled pixel.

Stage 2 reconstructs **only** `G_after_layer_2` using log-domain DCT-FISTA.

- `HUST_interface_15%_sampling/`: 15% reference results.
- `HUST_interface_25%_sampling/`: cumulative 25% reference results.
- `G_after_layer_2_15_vs_25_comparison.png`: comparison of the two G reconstructions.
- `reference_summary.csv`: compact numerical summary.
