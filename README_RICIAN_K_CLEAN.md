# Rician K-Factor Controller and Clean Result Protocol

## Technical objective

The previous Full-FIS version could fail under Rician fading because the controller only used nominal SNR and instantaneous reliability. In a LoS-dominant Rician channel, high local reliability does not require the same aggressive spatial boost as a Rayleigh-like deep fade. The new code therefore adds an explicit Rician/LoS descriptor to the channel context and a new controller mode named `full_k`.

## Main code changes

`channel.py` now exports the following descriptors in `sample_context()`:

- `gamma_eff_norm`: normalized instantaneous effective SNR map, used by the original `full` controller.
- `rician_k_lin`, `rician_k_db`, `rician_k_norm`: Rician K-factor descriptors.
- `los_rel = K/(K+1)`: LoS power fraction, broadcast to the latent grid.
- `nlos_rel = 1/(K+1)`: non-LoS fraction.
- `fading_selectivity`: normalized spatial fluctuation of `|h|^2`.

`fis_modules.py` now supports six modes:

- `linear`: content-only linear spatial redistribution.
- `importance_only`: FIS content importance only; no local channel descriptor.
- `channel_only`: local channel reliability only; no content importance.
- `snr_only`: nominal SNR only; this is intentionally uniform after mean normalization.
- `full`: importance plus instantaneous reliability `gamma_eff_norm`.
- `full_k`: importance plus `gamma_eff_norm`, `los_rel`, and `fading_selectivity`.

The `full_k` rules damp redistribution when `los_rel` is high and the local channel is already reliable. This directly targets the Rician failure mode where the old Full-FIS could over-protect already stable LoS-dominant locations.

`model_baseline.py` has also been cleaned because the previous file returned a 2D latent vector while the FIS/channel pipeline required a 4D latent tensor `[B,C,H,W]`. The baseline and FIS models now share the same 4D latent-grid interface.

## Clean experiment protocol

Use this command for the Rician K-aware experiment:

```bash
bash run_clean_rician_k.sh
```

Important environment variables can be overridden without editing the script:

```bash
EPOCHS=120 \
SNR_LIST="-10 -7 -4 -1 1 4 7 10 13" \
TRAIN_K_LIST="0 1 4 10" \
EVAL_K_LIST="0 1 4 10" \
bash run_clean_rician_k.sh
```

The script performs four steps:

1. Train one baseline across the selected Rician K values.
2. Train `linear`, `importance_only`, `channel_only`, `snr_only`, `full`, and `full_k` from the same baseline checkpoint.
3. Evaluate each K value with the same SNR grid and the same method list.
4. Generate canonical CSV and LaTeX tables using `make_canonical_tables.py`.

The manuscript should use only these generated files:

- `canonical_rician_k/canonical_results.csv`
- `canonical_rician_k/canonical_tables.tex`
- `canonical_rician_k/validation_report.txt`

Do not manually copy numbers from old `tets.tex`, old plots, or earlier JSON files.

## Claim gate for the paper

The Rician-aware claim is supported only if the final canonical results show at least one of the following:

1. `full_k` improves PSNR/SSIM over `full` under one or more Rician K values without losing clearly under AWGN/Rayleigh.
2. `full_k` reduces negative gain cases where old `full` is below `importance_only` or `linear`.
3. Diagnostics show reduced `A_std` or reduced `delta_mean` at high K, while preserving useful allocation under low K or Rayleigh-like fading.

If these conditions are not met, write the result as a negative or boundary result: the fixed FIS rule base is interpretable, but the tested K-aware descriptor is not sufficient to improve end-to-end reconstruction.
