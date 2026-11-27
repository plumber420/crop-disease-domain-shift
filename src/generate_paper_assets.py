#!/usr/bin/env python3
"""
generate_paper_assets.py
========================
Aggregates cross-domain evaluation reports, 4-view TTA reports, Grad-CAM
shortcut summaries, training histories, and confusion matrix CSVs into
publication-ready tables and figures under `experiments/paper_assets/`.

Outputs:
- experiments/paper_assets/master_results_summary.csv
- experiments/paper_assets/master_results_summary.md
- experiments/paper_assets/training_curves.png
- experiments/paper_assets/confusion_matrix_comparison.png

Author: KU Leuven / VSC Deep Learning Project
"""

import os
import sys
import csv
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PREFERRED_ORDER = [
    "resnet50_baseline",
    "resnet50_cutmix_mixup",
    "swin_t_baseline",
    "swin_t_cutmix_mixup",
    "swin_t_bg_aug_cutmix",
    "resnet50_field_only",
    "swin_t_field_only",
    "swin_t_lab_to_field_ft",
]

REGIME_LABELS = {
    "resnet50_baseline": "Zero-Shot (Lab -> Field)",
    "resnet50_cutmix_mixup": "Zero-Shot + CutMix/MixUp",
    "swin_t_baseline": "Zero-Shot (Lab -> Field)",
    "swin_t_cutmix_mixup": "Zero-Shot + CutMix/MixUp",
    "swin_t_bg_aug_cutmix": "BG-Aug Zero-Shot (Lab+BG -> Field)",
    "resnet50_field_only": "Field-Only (Field -> Field)",
    "swin_t_field_only": "Field-Only (Field -> Field)",
    "swin_t_lab_to_field_ft": "Fine-Tuned (Lab -> Field FT)",
}

DISPLAY_NAMES = {
    "resnet50_baseline": "ResNet-50 Baseline (Zero-Shot)",
    "resnet50_cutmix_mixup": "ResNet-50 + CutMix/MixUp (Zero-Shot)",
    "swin_t_baseline": "Swin-T Baseline (Zero-Shot)",
    "swin_t_cutmix_mixup": "Swin-T + CutMix/MixUp (Zero-Shot)",
    "swin_t_bg_aug_cutmix": "Swin-T + Synth-BG + CutMix/MixUp",
    "resnet50_field_only": "ResNet-50 Field-Only",
    "swin_t_field_only": "Swin-T Field-Only",
    "swin_t_lab_to_field_ft": "Swin-T Lab->Field Fine-Tuned",
}


def _infer_regime(exp_name: str, config: Optional[Dict[str, Any]] = None) -> str:
    if exp_name in REGIME_LABELS:
        return REGIME_LABELS[exp_name]
    if config:
        mode = config.get("dataset_mode", "lab")
        if mode == "bg_augmented_lab":
            return "BG-Aug Zero-Shot (Lab+BG -> Field)"
        if mode == "field":
            return "Fine-Tuned (Lab -> Field FT)" if config.get("init_checkpoint") else "Field-Only (Field -> Field)"
    return "Zero-Shot (Lab -> Field)"


def _ordered_experiments(names: List[str]) -> List[str]:
    rank = {name: i for i, name in enumerate(PREFERRED_ORDER)}
    return sorted(set(names), key=lambda n: (rank.get(n, len(PREFERRED_ORDER)), n))


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARN] Could not parse JSON {path}: {e}")
        return None


def _fmt_pct(val: Optional[float]) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{val:.2f}%"


def _fmt_num(val: Optional[float], decimals: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{val:.{decimals}f}"


def collect_experiment_records(
    eval_dir: Path,
    gradcam_dir: Path,
    outputs_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]], Dict[str, pd.DataFrame]]:
    """Collects evaluation, TTA, Grad-CAM, and training history data across experiments."""
    exp_names: List[str] = []
    for base in (eval_dir, gradcam_dir, outputs_dir):
        if base.is_dir():
            for d in base.iterdir():
                if d.is_dir():
                    exp_names.append(d.name)

    ordered = _ordered_experiments(exp_names)
    rows: List[Dict[str, Any]] = []
    std_reports: Dict[str, Dict[str, Any]] = {}
    histories: Dict[str, pd.DataFrame] = {}

    for exp in ordered:
        report = _load_json(eval_dir / exp / "domain_shift_report.json")
        report_tta = _load_json(eval_dir / exp / "domain_shift_report_tta.json")
        config = _load_json(outputs_dir / exp / "config.json")

        hist_path = outputs_dir / exp / "metrics_history.csv"
        hist_df = None
        if hist_path.is_file():
            try:
                hist_df = pd.read_csv(hist_path)
                if not hist_df.empty:
                    histories[exp] = hist_df
            except Exception as e:
                print(f"[WARN] Failed reading {hist_path}: {e}")

        # Grad-CAM summaries (pv and pd)
        pv_cam = None
        pd_cam = None
        gc_exp_dir = gradcam_dir / exp
        if gc_exp_dir.is_dir():
            pv_matches = sorted(gc_exp_dir.glob("*_pv_gradcam_summary.json"))
            pd_matches = sorted(gc_exp_dir.glob("*_pd_gradcam_summary.json"))
            if pv_matches:
                pv_cam = _load_json(pv_matches[0])
            if pd_matches:
                pd_cam = _load_json(pd_matches[0])

        if report is None and report_tta is None and hist_df is None and pv_cam is None and pd_cam is None:
            continue

        if report is not None:
            std_reports[exp] = report

        arch = (
            (report or {}).get("model_architecture")
            or (report_tta or {}).get("model_architecture")
            or (config or {}).get("model_name")
            or ("swin_t" if "swin" in exp else ("resnet50" if "resnet" in exp else "unknown"))
        )

        src = (report or {}).get("source_domain", {})
        tgt = (report or {}).get("target_domain", {})
        dsa = (report or {}).get("domain_shift_analysis", {})
        tgt_tta = (report_tta or {}).get("target_domain", {})
        src_tta = (report_tta or {}).get("source_domain", {})

        best_epoch = np.nan
        best_val_f1 = np.nan
        final_train_loss = np.nan
        if hist_df is not None and "val_f1" in hist_df.columns and not hist_df.empty:
            best_idx = hist_df["val_f1"].idxmax()
            best_epoch = int(hist_df.loc[best_idx, "epoch"])
            best_val_f1 = float(hist_df.loc[best_idx, "val_f1"]) * 100.0
            final_train_loss = float(hist_df["train_loss"].iloc[-1])

        def _cam_val(cam_obj: Optional[Dict[str, Any]], key: str, scale: float = 100.0) -> float:
            if not cam_obj:
                return np.nan
            v = cam_obj.get("metrics", {}).get(key, {}).get("mean")
            return float(v) * scale if v is not None else np.nan

        row = {
            "experiment": exp,
            "display_name": DISPLAY_NAMES.get(exp, exp),
            "architecture": arch,
            "regime": _infer_regime(exp, config),
            "pv_samples": src.get("total_samples", np.nan),
            "pv_acc_pct": src["accuracy"] * 100.0 if "accuracy" in src else np.nan,
            "pv_macro_f1_pct": src["macro_f1"] * 100.0 if "macro_f1" in src else np.nan,
            "pd_samples": tgt.get("total_samples", np.nan),
            "pd_acc_pct": tgt["accuracy"] * 100.0 if "accuracy" in tgt else np.nan,
            "pd_macro_f1_pct": tgt["macro_f1"] * 100.0 if "macro_f1" in tgt else np.nan,
            "pd_weighted_f1_pct": tgt["weighted_f1"] * 100.0 if "weighted_f1" in tgt else np.nan,
            "pd_macro_precision_pct": tgt["macro_precision"] * 100.0 if "macro_precision" in tgt else np.nan,
            "pd_macro_recall_pct": tgt["macro_recall"] * 100.0 if "macro_recall" in tgt else np.nan,
            "delta_acc_pp": dsa["delta_accuracy"] * 100.0 if "delta_accuracy" in dsa else np.nan,
            "delta_macro_f1_pp": dsa["delta_macro_f1"] * 100.0 if "delta_macro_f1" in dsa else np.nan,
            "f1_retention_pct": dsa.get("f1_retention_percentage", np.nan),
            "pv_tta_acc_pct": src_tta["accuracy"] * 100.0 if "accuracy" in src_tta else np.nan,
            "pd_tta_acc_pct": tgt_tta["accuracy"] * 100.0 if "accuracy" in tgt_tta else np.nan,
            "pd_tta_macro_f1_pct": tgt_tta["macro_f1"] * 100.0 if "macro_f1" in tgt_tta else np.nan,
            "best_epoch": best_epoch,
            "best_val_f1_pct": best_val_f1,
            "final_train_loss": final_train_loss,
            "pv_center_focus_pct": _cam_val(pv_cam, "center_focus_ratio", 100.0),
            "pv_border_shortcut_pct": _cam_val(pv_cam, "border_shortcut_ratio", 100.0),
            "pv_focal_conc_pct": _cam_val(pv_cam, "focal_concentration", 100.0),
            "pv_spatial_entropy": _cam_val(pv_cam, "spatial_entropy", 1.0),
            "pd_center_focus_pct": _cam_val(pd_cam, "center_focus_ratio", 100.0),
            "pd_border_shortcut_pct": _cam_val(pd_cam, "border_shortcut_ratio", 100.0),
            "pd_focal_conc_pct": _cam_val(pd_cam, "focal_concentration", 100.0),
            "pd_spatial_entropy": _cam_val(pd_cam, "spatial_entropy", 1.0),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    return df, std_reports, histories


def export_summary_tables(
    df: pd.DataFrame,
    std_reports: Dict[str, Dict[str, Any]],
    output_dir: Path,
):
    """Exports master_results_summary.csv and master_results_summary.md."""
    csv_path = output_dir / "master_results_summary.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"[INFO] Saved master CSV summary to {csv_path}")

    md_lines: List[str] = [
        "# Master Experimental Results Summary",
        "",
        "## 1. Cross-Domain & Field Adaptation Benchmark",
        "",
        "| Experiment | Arch | Regime | PV Acc | PV F1 | PD Acc (N) | PD Macro F1 | F1 Retention | PD TTA Acc | PD TTA F1 |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, r in df.iterrows():
        pd_n = int(r["pd_samples"]) if pd.notna(r["pd_samples"]) else 0
        pd_acc_str = f"{_fmt_pct(r['pd_acc_pct'])} ({pd_n})" if pd.notna(r["pd_acc_pct"]) else "—"
        md_lines.append(
            f"| `{r['experiment']}` | `{r['architecture']}` | {r['regime']} | "
            f"{_fmt_pct(r['pv_acc_pct'])} | {_fmt_pct(r['pv_macro_f1_pct'])} | "
            f"{pd_acc_str} | **{_fmt_pct(r['pd_macro_f1_pct'])}** | "
            f"{_fmt_pct(r['f1_retention_pct'])} | {_fmt_pct(r['pd_tta_acc_pct'])} | {_fmt_pct(r['pd_tta_macro_f1_pct'])} |"
        )

    md_lines.extend([
        "",
        "## 2. Grad-CAM Shortcut Learning Quantitative Summary",
        "",
        "| Experiment | PV Center Focus | PV Border Ratio | PV Focal Conc | PV Entropy | PD Center Focus | PD Border Ratio | PD Focal Conc | PD Entropy |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for _, r in df.iterrows():
        md_lines.append(
            f"| `{r['experiment']}` | "
            f"{_fmt_pct(r['pv_center_focus_pct'])} | {_fmt_pct(r['pv_border_shortcut_pct'])} | "
            f"{_fmt_pct(r['pv_focal_conc_pct'])} | {_fmt_num(r['pv_spatial_entropy'])} | "
            f"{_fmt_pct(r['pd_center_focus_pct'])} | {_fmt_pct(r['pd_border_shortcut_pct'])} | "
            f"{_fmt_pct(r['pd_focal_conc_pct'])} | {_fmt_num(r['pd_spatial_entropy'])} |"
        )

    # Per-class PlantDoc F1 breakdown across available reports
    if std_reports:
        exps = list(std_reports.keys())
        first_per_class = std_reports[exps[0]].get("target_domain", {}).get("per_class", {})
        class_names = list(first_per_class.keys())
        if class_names:
            md_lines.extend([
                "",
                "## 3. Per-Class PlantDoc F1 (%) Breakdown",
                "",
                "| Canonical Class | Support | " + " | ".join(f"`{e}`" for e in exps) + " |",
                "| :--- | :---: | " + " | ".join(":---:" for _ in exps) + " |",
            ])
            for cname in class_names:
                sup = first_per_class.get(cname, {}).get("support", 0)
                vals = []
                for e in exps:
                    f1_v = std_reports[e].get("target_domain", {}).get("per_class", {}).get(cname, {}).get("f1")
                    vals.append(f"{f1_v * 100:.1f}%" if f1_v is not None else "—")
                md_lines.append(f"| `{cname}` | {sup} | " + " | ".join(vals) + " |")

    md_path = output_dir / "master_results_summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[INFO] Saved master Markdown summary to {md_path}")


def plot_training_curves(
    histories: Dict[str, pd.DataFrame],
    output_path: Path,
):
    """Generates a 2x2 publication figure of loss & Macro F1 convergence across experiments."""
    if not histories:
        print("[WARN] No metrics_history.csv files found; skipping training_curves.png")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    palette = sns.color_palette("tab10", n_colors=max(8, len(histories)))
    linestyles = ["-", "--", "-.", ":"]

    for idx, (exp, df) in enumerate(histories.items()):
        color = palette[idx % len(palette)]
        ls = linestyles[(idx // len(palette)) % len(linestyles)]
        label = DISPLAY_NAMES.get(exp, exp)
        epochs = df["epoch"]

        if "train_loss" in df.columns:
            axes[0, 0].plot(epochs, df["train_loss"], label=label, color=color, linestyle=ls, linewidth=2.0)
        if "val_loss" in df.columns:
            axes[0, 1].plot(epochs, df["val_loss"], label=label, color=color, linestyle=ls, linewidth=2.0)
        if "val_f1" in df.columns:
            axes[1, 0].plot(epochs, df["val_f1"] * 100.0, label=label, color=color, linestyle=ls, linewidth=2.0)
        if "pd_f1" in df.columns:
            valid_pd = df[df["pd_f1"] >= 0]
            if not valid_pd.empty:
                axes[1, 1].plot(
                    valid_pd["epoch"],
                    valid_pd["pd_f1"] * 100.0,
                    label=label,
                    color=color,
                    linestyle=ls,
                    marker="o",
                    markersize=5,
                    linewidth=2.0,
                )

    titles = [
        ("Training Loss Convergence", "Epoch", "Cross-Entropy Loss", None),
        ("Validation Loss Convergence", "Epoch", "Cross-Entropy Loss", None),
        ("Validation Macro F1 (%)", "Epoch", "Macro F1 (%)", (0, 102)),
        ("PlantDoc Field Macro F1 (%) Trajectory", "Epoch", "PlantDoc Macro F1 (%)", (0, 102)),
    ]
    for ax, (title, xlabel, ylabel, ylim) in zip(axes.ravel(), titles):
        ax.set_title(title, fontsize=12.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.45)
        if ylim is not None:
            ax.set_ylim(*ylim)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(3, len(labels)),
            fontsize=9.5,
            frameon=True,
            bbox_to_anchor=(0.5, 0.01),
        )

    fig.suptitle(
        "Training & Cross-Domain Convergence Across Experiments",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved training curves figure to {output_path}")


def _load_cm_csv(csv_path: Path) -> Optional[pd.DataFrame]:
    if not csv_path.is_file():
        return None
    try:
        return pd.read_csv(csv_path, index_col=0)
    except Exception as e:
        print(f"[WARN] Failed reading confusion matrix CSV {csv_path}: {e}")
        return None


def plot_confusion_matrix_comparison(
    eval_dir: Path,
    std_reports: Dict[str, Dict[str, Any]],
    output_path: Path,
):
    """
    Side-by-side 1x3 normalized 13x13 confusion matrix comparison on PlantDoc:
      1. Zero-Shot Lab->Field (swin_t_cutmix_mixup)
      2. Field-Only (swin_t_field_only)
      3. Lab->Field Fine-Tuned (swin_t_lab_to_field_ft)
    """
    panels = [
        ("swin_t_cutmix_mixup", "1. Zero-Shot (Lab -> Field)\n[Swin-T + CutMix/MixUp]"),
        ("swin_t_field_only", "2. Field-Only (Field -> Field)\n[Swin-T trained on pd_train]"),
        ("swin_t_lab_to_field_ft", "3. Lab -> Field Fine-Tuned\n[PV Swin-T FT on pd_train]"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(25, 8.5))
    cbar_ax = fig.add_axes([0.92, 0.18, 0.015, 0.68])
    plotted_any = False

    for idx, (exp_name, base_title) in enumerate(panels):
        ax = axes[idx]
        cm_df = _load_cm_csv(eval_dir / exp_name / "confusion_matrix_target_field.csv")
        rep = std_reports.get(exp_name, {})
        tgt = rep.get("target_domain", {})
        if "accuracy" in tgt and "macro_f1" in tgt:
            subtitle = f"Acc: {tgt['accuracy']*100:.1f}% | Macro F1: {tgt['macro_f1']*100:.1f}% (N={tgt.get('total_samples', '?')})"
        else:
            subtitle = "Evaluation metrics pending"

        if cm_df is not None and not cm_df.empty:
            raw_vals = cm_df.values.astype(np.float64)
            row_sums = raw_vals.sum(axis=1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                cm_norm = np.where(row_sums > 0, raw_vals / row_sums, 0.0)

            short_labels = [c.replace("_", " ") for c in cm_df.index]
            sns.heatmap(
                cm_norm,
                ax=ax,
                annot=True,
                fmt=".2f",
                annot_kws={"size": 6.5},
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                xticklabels=short_labels,
                yticklabels=short_labels if idx == 0 else False,
                cbar=(not plotted_any),
                cbar_ax=cbar_ax if not plotted_any else None,
                cbar_kws={"label": "Row-Normalized Recall"} if not plotted_any else None,
            )
            plotted_any = True
            ax.set_xticklabels(ax.get_xticklabels(), rotation=55, ha="right", fontsize=7.5)
            if idx == 0:
                ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
                ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
            ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
            ax.set_title(f"{base_title}\n{subtitle}", fontsize=11.5, fontweight="bold", pad=10)
        else:
            ax.text(
                0.5,
                0.5,
                f"Awaiting PlantDoc evaluation CSV:\n{exp_name}/confusion_matrix_target_field.csv",
                ha="center",
                va="center",
                fontsize=10.5,
                color="dimgray",
                transform=ax.transAxes,
            )
            ax.set_title(f"{base_title}\n{subtitle}", fontsize=11.5, fontweight="bold", pad=10)
            ax.set_xticks([])
            ax.set_yticks([])

    if not plotted_any:
        cbar_ax.set_visible(False)

    fig.suptitle(
        "PlantDoc Field Test Confusion Matrix Comparison: Zero-Shot vs. Field-Only vs. Lab->Field Fine-Tuned",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    plt.subplots_adjust(left=0.12, right=0.90, top=0.84, bottom=0.22, wspace=0.10)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved confusion matrix comparison figure to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate master tables and paper/poster figures.")
    parser.add_argument("--eval_dir", "--eval-dir", type=str, default="experiments/evaluation_results")
    parser.add_argument("--gradcam_dir", "--gradcam-dir", type=str, default="experiments/gradcam_analysis")
    parser.add_argument("--outputs_dir", "--outputs-dir", type=str, default="experiments/outputs")
    parser.add_argument("--output_dir", "--output-dir", type=str, default="experiments/paper_assets")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    gradcam_dir = Path(args.gradcam_dir)
    outputs_dir = Path(args.outputs_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, std_reports, histories = collect_experiment_records(
        eval_dir=eval_dir,
        gradcam_dir=gradcam_dir,
        outputs_dir=outputs_dir,
    )
    if df.empty:
        print("[WARN] No experiment results discovered yet.")
        return

    export_summary_tables(df, std_reports, out_dir)
    plot_training_curves(histories, out_dir / "training_curves.png")
    plot_confusion_matrix_comparison(eval_dir, std_reports, out_dir / "confusion_matrix_comparison.png")
    print(f"[SUCCESS] All paper assets generated under {out_dir}")


if __name__ == "__main__":
    main()
