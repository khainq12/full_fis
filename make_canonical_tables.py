#!/usr/bin/env python3
"""
Create canonical CSV/LaTeX tables from paper_sims_results.json files.

Purpose
-------
This script prevents the old failure mode where the manuscript, tets.tex,
plots, and JSON files contain different numbers.  It treats JSON produced by
run_paper_sims.py as the single source of truth and regenerates all tabular
outputs from that source.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def _as_float_key(x: str) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def iter_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    channel = data.get("channel", "")
    dataset = data.get("dataset", "")
    rician_k = data.get("rician_k", None)
    rayleigh_equalize = data.get("rayleigh_equalize", False)
    results = data.get("results", {})
    control = data.get("control_stats", {})
    context = data.get("channel_context", {})

    for budget_key, snr_dict in results.items():
        for snr_key, method_dict in snr_dict.items():
            snr = _as_float_key(snr_key)
            if not isinstance(method_dict, dict):
                continue
            baseline_psnr = None
            if "baseline" in method_dict:
                baseline_psnr = method_dict["baseline"].get("psnr", None)
            for method, metrics in method_dict.items():
                if not isinstance(metrics, dict):
                    continue
                ctrl = control.get(budget_key, {}).get(snr_key, {}).get(method, {})
                ctx = context.get(budget_key, {}).get(snr_key, {})
                psnr = metrics.get("psnr", None)
                ssim = metrics.get("ssim", None)
                yield {
                    "source_json": str(path),
                    "channel": channel,
                    "dataset": dataset,
                    "rician_k": rician_k,
                    "rayleigh_equalize": rayleigh_equalize,
                    "budget": budget_key,
                    "snr_db": snr,
                    "method": method,
                    "psnr": psnr,
                    "ssim": ssim,
                    "time_sec_per_batch": metrics.get("time", None),
                    "gain_psnr_vs_baseline": (float(psnr) - float(baseline_psnr)) if _finite(psnr) and _finite(baseline_psnr) else None,
                    "A_std": ctrl.get("A_std", None),
                    "A_range": ctrl.get("A_range", None),
                    "I_A_corr": ctrl.get("I_A_corr", None),
                    "A_channel_rel_corr": ctrl.get("A_channel_rel_corr", None),
                    "A_los_rel_corr": ctrl.get("A_los_rel_corr", None),
                    "channel_rel_mean": ctrl.get("channel_rel_mean", None),
                    "los_rel_mean": ctrl.get("los_rel_mean", None),
                    "fading_selectivity_mean": ctrl.get("fading_selectivity_mean", None),
                    "delta_mean": ctrl.get("delta_mean", None),
                    "score_abs_mean": ctrl.get("score_abs_mean", None),
                    "ctx_gamma_eff_db_mean": ctx.get("gamma_eff_db", {}).get("mean_of_means", None),
                    "ctx_los_rel_mean": ctx.get("los_rel", {}).get("mean_of_means", None),
                    "ctx_nlos_rel_mean": ctx.get("nlos_rel", {}).get("mean_of_means", None),
                    "ctx_los_amp_rel_mean": ctx.get("los_amp_rel", {}).get("mean_of_means", None),
                    "ctx_nlos_amp_rel_mean": ctx.get("nlos_amp_rel", {}).get("mean_of_means", None),
                    "ctx_rician_k_db_norm_mean": ctx.get("rician_k_db_norm", {}).get("mean_of_means", None),
                    "ctx_rician_k_log_norm_mean": ctx.get("rician_k_log_norm", {}).get("mean_of_means", None),
                    "ctx_fading_selectivity_mean": ctx.get("fading_selectivity", {}).get("mean_of_means", None),
                }


def write_csv(path: Path, rows: List[dict]):
    if not rows:
        raise ValueError("No rows to write.")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_latex(path: Path, rows: List[dict]):
    groups: Dict[Tuple[str, str, str], List[dict]] = {}
    for r in rows:
        key = (str(r["channel"]), str(r["rician_k"]), str(r["budget"]))
        groups.setdefault(key, []).append(r)

    lines = []
    for (channel, k, budget), grows in sorted(groups.items()):
        snrs = sorted({float(r["snr_db"]) for r in grows})
        methods = []
        for r in grows:
            if r["method"] not in methods:
                methods.append(r["method"])
        # Stable method order.
        order = ["baseline", "linear", "importance_only", "channel_only", "snr_only", "full", "full_k"]
        methods = [m for m in order if m in methods] + [m for m in methods if m not in order]
        lines.append("\\begin{table}[!t]")
        lines.append("\\centering")
        caption = f"Canonical PSNR results for {channel}"
        if channel.lower() == "rician" and k not in {"None", ""}:
            caption += f" with K={k}"
        caption += f" and budget R={budget}."
        lines.append(f"\\caption{{{caption}}}")
        lines.append("\\begin{tabular}{c" + "c" * len(methods) + "}")
        lines.append("\\hline")
        lines.append("SNR (dB) & " + " & ".join(methods) + ' \\\\')
        lines.append("\\hline")
        for snr in snrs:
            row = [f"{snr:g}"]
            for m in methods:
                match = [r for r in grows if float(r["snr_db"]) == snr and r["method"] == m]
                if match and _finite(match[0].get("psnr")):
                    row.append(f"{float(match[0]['psnr']):.3f}")
                else:
                    row.append("--")
            lines.append(" & ".join(row) + ' \\\\')
        lines.append("\\hline")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def validate(rows: List[dict]) -> List[str]:
    warnings = []
    if not rows:
        return ["No valid result rows found."]
    bad = [r for r in rows if not _finite(r.get("psnr")) or not _finite(r.get("ssim"))]
    if bad:
        warnings.append(f"Found {len(bad)} rows with non-finite PSNR/SSIM.")

    groups: Dict[Tuple[str, str, str, float], List[dict]] = {}
    for r in rows:
        key = (str(r["source_json"]), str(r["budget"]), str(r["channel"]), float(r["snr_db"]))
        groups.setdefault(key, []).append(r)
    for key, grows in groups.items():
        methods = {r["method"] for r in grows}
        if "baseline" not in methods:
            warnings.append(f"Missing baseline for {key}.")
        # v3 uses Full-FIS as the main proposed method.  full_k is optional and
        # should not be required by the structural validator.
    return warnings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True, help="JSON file(s) or glob pattern(s).")
    ap.add_argument("--output_dir", default="canonical_results")
    args = ap.parse_args()

    paths = []
    for item in args.json:
        matches = glob.glob(item)
        paths.extend(matches if matches else [item])
    paths = [Path(p) for p in paths if Path(p).exists()]
    if not paths:
        raise FileNotFoundError("No input JSON files found.")

    rows = []
    for p in paths:
        rows.extend(iter_rows(p))
    rows.sort(key=lambda r: (str(r["channel"]), str(r["rician_k"]), float(r["snr_db"]), str(r["method"])))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "canonical_results.csv", rows)
    write_latex(out / "canonical_tables.tex", rows)
    warnings = validate(rows)
    (out / "validation_report.txt").write_text("\n".join(warnings) if warnings else "OK: no structural warning found.\n", encoding="utf-8")
    print(f"Wrote {out / 'canonical_results.csv'}")
    print(f"Wrote {out / 'canonical_tables.tex'}")
    print(f"Wrote {out / 'validation_report.txt'}")


if __name__ == "__main__":
    main()
