#!/usr/bin/env python3
"""
Plot publication-quality figures from multiseed_summary.csv

Output:
    plots_multiseed/
        fig_psnr_vs_k.png
        fig_gain_vs_k.png
        fig_psnr_vs_snr.png
        fig_psnr_vs_k.pdf
        fig_gain_vs_k.pdf
        fig_psnr_vs_snr.pdf
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# ==========================
# Config
# ==========================

CSV_PATH = "multiseed_v3_k/canonical_multiseed/multiseed_summary.csv"
OUT_DIR = Path("plots_multiseed")

METHOD = "full"

SELECTED_SNRS = [-7, 1, 10]

SELECTED_K = [0, 1, 4, 10]

OUT_DIR.mkdir(exist_ok=True)

plt.rcParams["figure.figsize"] = (6.5, 4.8)
plt.rcParams["font.size"] = 11
plt.rcParams["axes.grid"] = True


# ==========================
# Load
# ==========================

df = pd.read_csv(CSV_PATH)

df = df[df["method"] == METHOD]


# ==========================
# Figure 1
# PSNR vs K
# ==========================

plt.figure()

for snr in SELECTED_SNRS:

    sub = (
        df[df["snr_db"] == snr]
        .sort_values("rician_k")
    )

    plt.errorbar(
        sub["rician_k"],
        sub["psnr_mean"],
        yerr=sub["psnr_std"],
        marker="o",
        linewidth=2,
        capsize=4,
        label=f"{snr} dB",
    )

plt.xlabel("Rician K")
plt.ylabel("PSNR (dB)")
plt.title("Full-FIS: PSNR vs Rician K")
plt.legend()
plt.tight_layout()

plt.savefig(OUT_DIR / "fig_psnr_vs_k.png", dpi=300)
plt.savefig(OUT_DIR / "fig_psnr_vs_k.pdf")

plt.close()


# ==========================
# Figure 2
# Gain vs K
# ==========================

gain_col = None
gain_std_col = None

if "gain_psnr_vs_baseline_mean" in df.columns:
    gain_col = "gain_psnr_vs_baseline_mean"
    gain_std_col = "gain_psnr_vs_baseline_std"

elif "gain_psnr_mean" in df.columns:
    gain_col = "gain_psnr_mean"
    gain_std_col = "gain_psnr_std"

else:
    raise RuntimeError("Cannot find gain columns.")

plt.figure()

for snr in SELECTED_SNRS:

    sub = (
        df[df["snr_db"] == snr]
        .sort_values("rician_k")
    )

    plt.errorbar(
        sub["rician_k"],
        sub[gain_col],
        yerr=sub[gain_std_col],
        marker="o",
        linewidth=2,
        capsize=4,
        label=f"{snr} dB",
    )

plt.xlabel("Rician K")
plt.ylabel("PSNR Gain (dB)")
plt.title("Full-FIS Gain over Baseline")
plt.legend()
plt.tight_layout()

plt.savefig(OUT_DIR / "fig_gain_vs_k.png", dpi=300)
plt.savefig(OUT_DIR / "fig_gain_vs_k.pdf")

plt.close()


# ==========================
# Figure 3
# PSNR vs SNR
# ==========================

plt.figure()

for k in SELECTED_K:

    sub = (
        df[df["rician_k"] == k]
        .sort_values("snr_db")
    )

    plt.errorbar(
        sub["snr_db"],
        sub["psnr_mean"],
        yerr=sub["psnr_std"],
        marker="o",
        linewidth=2,
        capsize=4,
        label=f"K={k}",
    )

plt.xlabel("SNR (dB)")
plt.ylabel("PSNR (dB)")
plt.title("Full-FIS: PSNR vs SNR")
plt.legend()
plt.tight_layout()

plt.savefig(OUT_DIR / "fig_psnr_vs_snr.png", dpi=300)
plt.savefig(OUT_DIR / "fig_psnr_vs_snr.pdf")

plt.close()

print("=" * 50)
print("Done.")
print("Figures saved to:", OUT_DIR.resolve())
print("=" * 50)