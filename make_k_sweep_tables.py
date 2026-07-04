#!/usr/bin/env python3
"""
Generate K-sweep diagnostic tables for v3 Full-FIS experiments.

The script accepts either canonical_results.csv from make_canonical_tables.py or
multiseed_summary.csv from the multi-seed aggregator.  It reports how the Full-FIS
PSNR gain changes with Rician K and exports a descriptor map that makes the
saturation of K/(K+1) explicit.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

LATEX_NL = r" \\"  # table row ending


def ffloat(x, default=float("nan")):
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def fmt_pm(mu: float, sd: float | None = None, nd: int = 3) -> str:
    if not math.isfinite(ffloat(mu)):
        return "--"
    if sd is None or not math.isfinite(ffloat(sd)):
        return f"{float(mu):.{nd}f}"
    return f"{float(mu):.{nd}f} $\\pm$ {float(sd):.{nd}f}"


def read_rows(path: Path) -> Tuple[List[dict], str]:
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in {path}")
    fields = set(rows[0].keys())
    if {
        "psnr_mean",
        "gain_psnr_vs_baseline_mean"
    }.issubset(fields):
        return rows, "multiseed"
    if {"psnr", "gain_psnr_vs_baseline"}.issubset(fields):
        return rows, "canonical"
    raise ValueError("Unsupported CSV schema. Expected canonical_results.csv or multiseed_summary.csv")


def descriptor_for_k(k: float) -> dict:
    k = max(float(k), 0.0)
    eps = 1e-8
    los_rel = k / (k + 1.0 + eps)
    nlos_rel = 1.0 / (k + 1.0 + eps)
    los_amp = math.sqrt(max(los_rel, 0.0))
    nlos_amp = math.sqrt(max(nlos_rel, 0.0))
    k_db = 10.0 * math.log10(max(k, eps))
    k_db_norm = min(max((k_db + 20.0) / 40.0, 0.0), 1.0)
    k_log_norm = min(max(math.log1p(k) / math.log1p(10.0), 0.0), 1.0)
    return {
        "rician_k": k,
        "k_db": k_db,
        "los_rel_K_over_Kp1": los_rel,
        "nlos_power_1_over_Kp1": nlos_rel,
        "los_amp_sqrt_K_over_Kp1": los_amp,
        "nlos_amp_sqrt_1_over_Kp1": nlos_amp,
        "rician_k_db_norm": k_db_norm,
        "rician_k_log_norm": k_log_norm,
    }


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def extract_measurements(rows: List[dict], schema: str) -> Dict[Tuple[float, float, str], dict]:
    out: Dict[Tuple[float, float, str], dict] = {}
    baseline: Dict[Tuple[float, float], float] = {}
    for r in rows:
        method = str(r.get("method", "")).strip()
        k = ffloat(r.get("rician_k"))
        snr = ffloat(r.get("snr_db"))
        if schema == "canonical":
            psnr = ffloat(r.get("psnr"))
        else:
            psnr = ffloat(r.get("psnr_mean"))
        if method == "baseline" and math.isfinite(k) and math.isfinite(snr):
            baseline[(k, snr)] = psnr

    for r in rows:
        method = str(r.get("method", "")).strip()
        k = ffloat(r.get("rician_k"))
        snr = ffloat(r.get("snr_db"))
        if not (math.isfinite(k) and math.isfinite(snr) and method):
            continue
        if schema == "canonical":
            psnr = ffloat(r.get("psnr"))
            psnr_std = float("nan")
            ssim = ffloat(r.get("ssim"))
            gain = ffloat(r.get("gain_psnr_vs_baseline_mean"))
            gain_std = ffloat(r.get("gain_psnr_vs_baseline_std"))

            # tên cột trong file aggregate của bạn là *_n
            nseed = int(ffloat(
                r.get("gain_psnr_vs_baseline_n",
                    r.get("psnr_n", 0))
            ))
            if not math.isfinite(gain) and (k, snr) in baseline:
                gain = psnr - baseline[(k, snr)]
        else:
            psnr = ffloat(r.get("psnr_mean"))
            psnr_std = ffloat(r.get("psnr_std"))
            ssim = ffloat(r.get("ssim_mean"))
            gain = ffloat(r.get("gain_psnr_mean"))
            gain_std = ffloat(r.get("gain_psnr_std"))
            nseed = int(ffloat(r.get("nseed"), 0))
        out[(k, snr, method)] = {
            "rician_k": k,
            "snr_db": snr,
            "method": method,
            "psnr_mean": psnr,
            "psnr_std": psnr_std,
            "ssim_mean": ssim,
            "gain_psnr_mean": gain,
            "gain_psnr_std": gain_std,
            "nseed": nseed,
        }
    return out


def make_tables(meas: Dict[Tuple[float, float, str], dict], outdir: Path, selected_snrs: List[float], method: str) -> None:
    ks = sorted({k for k, _, _ in meas.keys()})
    snrs = sorted({s for _, s, _ in meas.keys()})
    selected_snrs = [s for s in selected_snrs if s in snrs] or snrs

    desc_rows = [descriptor_for_k(k) for k in ks]
    write_csv(outdir / "k_descriptor_map.csv", desc_rows)

    gain_rows = []
    for k in ks:
        d = descriptor_for_k(k)
        for snr in selected_snrs:
            r = meas.get((k, snr, method), {})
            gain_rows.append({
                "rician_k": k,
                "snr_db": snr,
                "method": method,
                "gain_psnr_mean": r.get("gain_psnr_mean", float("nan")),
                "gain_psnr_std": r.get("gain_psnr_std", float("nan")),
                "psnr_mean": r.get("psnr_mean", float("nan")),
                "psnr_std": r.get("psnr_std", float("nan")),
                "nseed": r.get("nseed", ""),
                "los_rel": d["los_rel_K_over_Kp1"],
                "nlos_amp_rel": d["nlos_amp_sqrt_1_over_Kp1"],
                "k_db_norm": d["rician_k_db_norm"],
                "k_log_norm": d["rician_k_log_norm"],
            })
    write_csv(outdir / "k_sweep_full_gain.csv", gain_rows)

    lines = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Rician $K$ descriptors used for K-sweep diagnostics.}")
    lines.append(r"\label{tab:k_descriptor_map}")
    lines.append(r"\begin{tabular}{c c c c c}")
    lines.append(r"\hline")
    lines.append(r"$K$ & $K/(K+1)$ & $\sqrt{1/(K+1)}$ & $K_{\mathrm{dB}}$ & $\log(1+K)$ norm." + LATEX_NL)
    lines.append(r"\hline")
    for d in desc_rows:
        k = d["rician_k"]
        lines.append(
            f"{k:g} & {d['los_rel_K_over_Kp1']:.3f} & {d['nlos_amp_sqrt_1_over_Kp1']:.3f} & "
            f"{d['k_db']:.2f} & {d['rician_k_log_norm']:.3f}" + LATEX_NL
        )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    (outdir / "table_k_descriptor_map.tex").write_text("\n".join(lines), encoding="utf-8")

    lines = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Full-FIS PSNR gain over the uniform-power baseline versus Rician $K$ at selected SNR values.}")
    lines.append(r"\label{tab:fullfis_gain_vs_k}")
    lines.append(r"\begin{tabular}{c" + "c" * len(selected_snrs) + "}")
    lines.append(r"\hline")
    lines.append("$K$ & " + " & ".join([f"{s:g} dB" for s in selected_snrs]) + LATEX_NL)
    lines.append(r"\hline")
    for k in ks:
        row = [f"{k:g}"]
        for snr in selected_snrs:
            r = meas.get((k, snr, method), {})
            row.append(fmt_pm(r.get("gain_psnr_mean", float("nan")), r.get("gain_psnr_std", float("nan"))))
        lines.append(" & ".join(row) + LATEX_NL)
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    (outdir / "table_full_gain_vs_k.tex").write_text("\n".join(lines), encoding="utf-8")

    report = []
    report.append(f"Input method for gain table: {method}")
    report.append(f"K values: {', '.join(f'{k:g}' for k in ks)}")
    report.append(f"Selected SNR values: {', '.join(f'{s:g}' for s in selected_snrs)}")
    if 4.0 in ks and 10.0 in ks:
        d4, d10 = descriptor_for_k(4.0), descriptor_for_k(10.0)
        report.append(f"los_rel difference K=10 minus K=4: {d10['los_rel_K_over_Kp1'] - d4['los_rel_K_over_Kp1']:.3f}")
        report.append(f"nlos_amp difference K=4 minus K=10: {d4['nlos_amp_sqrt_1_over_Kp1'] - d10['nlos_amp_sqrt_1_over_Kp1']:.3f}")
        report.append("Interpretation: K=4 and K=10 are both LoS-dominant under K/(K+1); small PSNR differences between them are expected.")
    for snr in selected_snrs:
        vals = [meas.get((k, snr, method), {}).get("gain_psnr_mean", float("nan")) for k in ks]
        vals = [v for v in vals if math.isfinite(ffloat(v))]
        if vals:
            report.append(f"SNR={snr:g} dB: Full-FIS gain range across K = {max(vals)-min(vals):.4f} dB")
    (outdir / "k_sweep_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True, help="canonical_results.csv or multiseed_summary.csv")
    ap.add_argument("--output_dir", default="k_sweep_tables")
    ap.add_argument("--selected_snrs", type=float, nargs="+", default=[-7, 1, 10])
    ap.add_argument("--method", default="full")
    args = ap.parse_args()

    rows, schema = read_rows(Path(args.input_csv))
    meas = extract_measurements(rows, schema)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    make_tables(meas, outdir, args.selected_snrs, args.method)
    print(f"Wrote K-sweep diagnostics to {outdir} (schema={schema}).")


if __name__ == "__main__":
    main()
