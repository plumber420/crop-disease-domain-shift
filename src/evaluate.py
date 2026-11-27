#!/usr/bin/env python3
"""
evaluate.py
===========
Rigorous cross-domain evaluation engine for quantifying the Generalization Gap
between laboratory data (PlantVillage) and real-world field conditions (PlantDoc).

Metrics:
- In-Domain Test: Top-1 Accuracy, Macro F1, Weighted F1, Precision, Recall
- Out-of-Domain Zero-Shot: Top-1 Accuracy, Macro F1, Weighted F1, Precision, Recall
- Domain Shift Statistics: Delta Accuracy, Delta Macro F1, Retention Rate (%)
- Per-class performance breakdown and confusion matrix visualizations.

Author: KU Leuven / VSC Deep Learning Project
"""

import os
import sys
import csv
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless HPC nodes
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure src and root are in sys.path
current_dir = Path(__file__).resolve().parent
repo_root = current_dir.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.dataset import (
    MappedCropDataset,
    get_transforms,
    get_or_create_dataset_splits,
    get_or_create_plantdoc_splits,
    resolve_active_classes,
    create_stratified_split,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from src.models import build_model
from data.dataset_mapping import (
    get_canonical_class_list,
    get_canonical_name_to_id,
    get_id_to_canonical_name,
    get_active_common_classes,
)


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs forward inference and collects all predictions, ground-truths, and softmax probabilities.
    
    Device Transfer Policy:
    - images: transferred to device with non_blocking=True for model forward pass.
    - targets: kept on CPU to eliminate redundant GPU allocation and transfer overhead,
      since metrics (accuracy, macro F1, confusion matrix) are computed on host via scikit-learn.
    """
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)

        all_preds.extend(preds.detach().cpu().numpy())
        if isinstance(targets, torch.Tensor):
            all_targets.extend(targets.detach().cpu().numpy())
        else:
            all_targets.extend(np.array(targets))
        all_probs.extend(probs.detach().cpu().numpy())

    return np.array(all_preds), np.array(all_targets), np.array(all_probs)


@torch.no_grad()
def run_inference_tta(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    brightness_factor: float = 1.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs 4-view Test-Time Augmentation (TTA) inference and averages softmax probabilities:
      1. Original image
      2. Horizontal flip
      3. 90% center crop resized back to input spatial dimensions
      4. Slight brightness shift (+8% in unnormalized pixel space)
    """
    model.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    all_preds = []
    all_targets = []
    all_probs = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        _, _, h, w = images.shape

        # View 1: Original
        probs_1 = torch.softmax(model(images), dim=-1)

        # View 2: Horizontal flip
        view_hflip = torch.flip(images, dims=[-1])
        probs_2 = torch.softmax(model(view_hflip), dim=-1)

        # View 3: 90% center crop resized back to (H, W)
        crop_h = max(1, int(round(h * 0.90)))
        crop_w = max(1, int(round(w * 0.90)))
        top = (h - crop_h) // 2
        left = (w - crop_w) // 2
        cropped = images[:, :, top:top + crop_h, left:left + crop_w]
        view_crop = F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)
        probs_3 = torch.softmax(model(view_crop), dim=-1)

        # View 4: Slight brightness shift
        unnorm = images * std + mean
        bright = torch.clamp(unnorm * brightness_factor, 0.0, 1.0)
        view_bright = (bright - mean) / std
        probs_4 = torch.softmax(model(view_bright), dim=-1)

        avg_probs = 0.25 * (probs_1 + probs_2 + probs_3 + probs_4)
        preds = torch.argmax(avg_probs, dim=-1)

        all_preds.extend(preds.detach().cpu().numpy())
        if isinstance(targets, torch.Tensor):
            all_targets.extend(targets.detach().cpu().numpy())
        else:
            all_targets.extend(np.array(targets))
        all_probs.extend(avg_probs.detach().cpu().numpy())

    return np.array(all_preds), np.array(all_targets), np.array(all_probs)


def calculate_domain_metrics(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    class_names: List[str]
) -> Dict[str, Any]:
    """Computes aggregate and per-class classification metrics."""
    labels = list(range(len(class_names)))
    acc = accuracy_score(y_true, y_pred)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", labels=labels, zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", labels=labels, zero_division=0
    )
    
    # Per-class metrics
    p_cls, r_cls, f1_cls, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=labels, zero_division=0
    )
    
    per_class_data = {}
    for idx, cname in enumerate(class_names):
        per_class_data[cname] = {
            "class_id": idx,
            "precision": float(p_cls[idx]),
            "recall": float(r_cls[idx]),
            "f1": float(f1_cls[idx]),
            "support": int(support[idx]),
        }

    return {
        "accuracy": float(acc),
        "macro_f1": float(f1_macro),
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "weighted_f1": float(f1_weighted),
        "total_samples": int(len(y_true)),
        "per_class": per_class_data,
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str = "Confusion Matrix",
    output_csv_path: Optional[Path] = None,
):
    """Generates and saves a normalized confusion matrix heatmap (300 dpi) and optional raw CSV."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    # Save raw integer confusion matrix CSV if requested
    if output_csv_path is not None:
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["true_class"] + list(class_names))
            for idx, cname in enumerate(class_names):
                writer.writerow([cname] + [int(v) for v in cm[idx]])
        print(f"[INFO] Saved raw confusion matrix CSV to {output_csv_path}")

    # Normalize by row (true class count)
    with np.errstate(all='ignore'):
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm)

    annotate = len(class_names) <= 15
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm_norm,
        annot=annotate,
        fmt=".2f" if annotate else "",
        annot_kws={"size": 7} if annotate else None,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={'label': 'Normalized Recall'}
    )
    plt.title(title, fontsize=14, pad=15)
    plt.xlabel("Predicted Class", fontsize=12)
    plt.ylabel("True Class", fontsize=12)
    plt.xticks(rotation=60, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved confusion matrix to {output_path}")


def plot_per_class_gap(
    pv_per_class: Dict[str, Any],
    pd_per_class: Dict[str, Any],
    class_names: List[str],
    output_path: Path,
):
    """Side-by-side bar chart showing F1 degradation for each crop disease under domain shift."""
    active_classes = [c for c in class_names if pd_per_class[c]["support"] > 0]
    
    pv_f1s = [pv_per_class[c]["f1"] for c in active_classes]
    pd_f1s = [pd_per_class[c]["f1"] for c in active_classes]

    x = np.arange(len(active_classes))
    width = 0.38

    fig, ax = plt.subplots(figsize=(16, 7))
    rects1 = ax.bar(x - width/2, pv_f1s, width, label='In-Domain (PlantVillage Lab)', color='#2b5c8f')
    rects2 = ax.bar(x + width/2, pd_f1s, width, label='Out-of-Domain (PlantDoc Field)', color='#d95f02')

    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('Per-Class Generalization Gap: Lab vs. Field Performance', fontsize=14, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(active_classes, rotation=60, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.set_ylim([0.0, 1.05])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved per-class domain gap plot to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Domain Shift (PlantVillage -> PlantDoc).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained model checkpoint (.pt)")
    parser.add_argument("--model_name", "--model-name", type=str, default="", help="Architecture ('resnet50' or 'swin_t'). If empty, reads from checkpoint.")
    parser.add_argument("--pv_dir", "--pv-dir", type=str, default="data/PlantVillage", help="PlantVillage source dataset root directory")
    parser.add_argument("--pd_dir", "--pd-dir", type=str, default="data/PlantDoc", help="PlantDoc target field dataset root directory")
    parser.add_argument("--split_manifest", "--split-manifest", type=str, default="data/dataset_splits.json", help="Path to persistent PlantVillage split manifest JSON")
    parser.add_argument("--pd_split_manifest", "--pd-split-manifest", type=str, default="data/plantdoc_splits.json", help="Path to persistent PlantDoc split manifest JSON")
    parser.add_argument("--pd_split", "--pd-split", type=str, default="pd_test", choices=["pd_test", "all"], help="PlantDoc evaluation subset: 'pd_test' (leak-free held-out split) or 'all' (entire dataset)")
    parser.add_argument("--output_dir", "--output-dir", type=str, default="experiments/evaluation_results", help="Directory to save report and figures")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=32, help="Inference batch size")
    parser.add_argument("--num_workers", "--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Seed matching training split")
    parser.add_argument("--tta", action="store_true", help="Enable 4-view Test-Time Augmentation (saves domain_shift_report_tta.json)")
    return parser.parse_args()


def main():
    args = parse_args()
    args.pv_dir = os.path.expandvars(os.path.expanduser(args.pv_dir)) if args.pv_dir else ""
    args.pd_dir = os.path.expandvars(os.path.expanduser(args.pd_dir)) if args.pd_dir else ""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_tta" if args.tta else ""

    print("=" * 80)
    print(" DOMAIN SHIFT BENCHMARK EVALUATION ENGINE")
    print(f" Checkpoint: {args.checkpoint}")
    print(f" Source:     {args.pv_dir} (PlantVillage)")
    print(f" Target:     {args.pd_dir} (PlantDoc, split={args.pd_split})")
    print(f" PV Manifest:{args.split_manifest}")
    print(f" PD Manifest:{args.pd_split_manifest}")
    print(f" 4-View TTA: {args.tta}")
    print(f" Device:     {device}")
    print("=" * 80)

    # 1. Load Checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_name = args.model_name or checkpoint.get("model_name") or checkpoint.get("config", {}).get("model_name", "resnet50")
    
    class_names = checkpoint.get("class_names") or resolve_active_classes(
        pv_dir=args.pv_dir, pd_dir=args.pd_dir, pv_manifest_path=args.split_manifest
    )
    if not class_names:
        raise RuntimeError(f"No active overlapping classes resolved between '{args.pv_dir}' and '{args.pd_dir}'.")
    num_classes = len(class_names)

    # 2. Reconstruct Model
    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    eval_transform = get_transforms(img_size=224, is_training=False)
    infer_fn = run_inference_tta if args.tta else run_inference

    pv_exists = bool(args.pv_dir) and Path(args.pv_dir).exists()
    pd_exists = bool(args.pd_dir) and Path(args.pd_dir).exists()
    if not pv_exists and not pd_exists:
        raise FileNotFoundError("Neither pv_dir nor pd_dir exists on disk.")

    # 3. Prepare In-Domain Source Test Split (PlantVillage) via persistent manifest
    if pv_exists:
        splits = get_or_create_dataset_splits(
            pv_dir=args.pv_dir,
            manifest_path=args.split_manifest,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=args.seed,
            allowed_classes=class_names,
        )
        test_pv_dataset = MappedCropDataset(
            args.pv_dir, 
            domain="pv", 
            transform=eval_transform, 
            allowed_classes=class_names,
            samples_file_list=splits["test_pv"]
        )
        pv_test_loader = torch.utils.data.DataLoader(
            test_pv_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        print(f"\n[1/2] Running inference on In-Domain PlantVillage test set ({len(test_pv_dataset)} images)...")
        pv_preds, pv_targets, pv_probs = infer_fn(model, pv_test_loader, device)
        pv_metrics = calculate_domain_metrics(pv_targets, pv_preds, class_names)
    else:
        print("\n[WARN] PlantVillage directory not found; skipping source_domain evaluation.")
        pv_preds, pv_targets = np.array([], dtype=int), np.array([], dtype=int)
        pv_metrics = {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "total_samples": 0,
            "per_class": {
                cname: {"class_id": idx, "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
                for idx, cname in enumerate(class_names)
            },
        }

    # 4. Prepare Out-of-Domain Target Dataset (PlantDoc)
    if pd_exists:
        if args.pd_split == "pd_test":
            pd_splits = get_or_create_plantdoc_splits(
                pd_dir=args.pd_dir,
                manifest_path=args.pd_split_manifest,
                seed=args.seed,
                allowed_classes=class_names,
            )
            pd_dataset = MappedCropDataset(
                args.pd_dir,
                domain="pd",
                transform=eval_transform,
                allowed_classes=class_names,
                samples_file_list=pd_splits["pd_test"],
            )
        else:
            pd_dataset = MappedCropDataset(
                args.pd_dir, domain="pd", transform=eval_transform, allowed_classes=class_names
            )

        pd_test_loader = torch.utils.data.DataLoader(
            pd_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        print(f"[2/2] Running inference on Out-of-Domain PlantDoc field set ({len(pd_dataset)} images, split={args.pd_split})...")
        pd_preds, pd_targets, pd_probs = infer_fn(model, pd_test_loader, device)
        pd_metrics = calculate_domain_metrics(pd_targets, pd_preds, class_names)
    else:
        print("\n[WARN] PlantDoc directory not found; skipping target_domain evaluation.")
        pd_preds, pd_targets = np.array([], dtype=int), np.array([], dtype=int)
        pd_metrics = {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "total_samples": 0,
            "per_class": {
                cname: {"class_id": idx, "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
                for idx, cname in enumerate(class_names)
            },
        }

    # 5. Domain Shift Statistics
    delta_acc = pv_metrics["accuracy"] - pd_metrics["accuracy"]
    delta_f1 = pv_metrics["macro_f1"] - pd_metrics["macro_f1"]
    retention_f1 = (pd_metrics["macro_f1"] / max(pv_metrics["macro_f1"], 1e-6)) * 100.0

    # 6. Print Comprehensive Executive Summary Table
    print("\n" + "=" * 80)
    print(f" DOMAIN GENERALIZATION RESULTS SUMMARY{' (4-View TTA)' if args.tta else ''}")
    print("=" * 80)
    print(f"{'Metric':<25} {'In-Domain (PlantVillage)':<25} {'Out-of-Domain (PlantDoc)':<25} {'Domain Gap (Drop)':<15}")
    print("-" * 80)
    print(f"{'Top-1 Accuracy':<25} {pv_metrics['accuracy']*100:6.2f}%{'':<18} {pd_metrics['accuracy']*100:6.2f}%{'':<18} {-delta_acc*100:6.2f}%")
    print(f"{'Macro F1 Score':<25} {pv_metrics['macro_f1']*100:6.2f}%{'':<18} {pd_metrics['macro_f1']*100:6.2f}%{'':<18} {-delta_f1*100:6.2f}%")
    print(f"{'Weighted F1 Score':<25} {pv_metrics['weighted_f1']*100:6.2f}%{'':<18} {pd_metrics['weighted_f1']*100:6.2f}%{'':<18} {-(pv_metrics['weighted_f1']-pd_metrics['weighted_f1'])*100:6.2f}%")
    print(f"{'Macro Precision':<25} {pv_metrics['macro_precision']*100:6.2f}%{'':<18} {pd_metrics['macro_precision']*100:6.2f}%{'':<18} {-(pv_metrics['macro_precision']-pd_metrics['macro_precision'])*100:6.2f}%")
    print(f"{'Macro Recall':<25} {pv_metrics['macro_recall']*100:6.2f}%{'':<18} {pd_metrics['macro_recall']*100:6.2f}%{'':<18} {-(pv_metrics['macro_recall']-pd_metrics['macro_recall'])*100:6.2f}%")
    print("-" * 80)
    print(f"F1 Performance Retention Rate: {retention_f1:.2f}%")
    print(f"Tested Samples: In-Domain = {pv_metrics['total_samples']}, Out-of-Domain = {pd_metrics['total_samples']}")
    print("=" * 80 + "\n")

    # 7. Visualizations & Confusion Matrix CSVs
    if len(pv_targets) > 0:
        plot_confusion_matrix(
            pv_targets, pv_preds, class_names,
            out_dir / f"confusion_matrix_source_lab{suffix}.png",
            title=f"PlantVillage In-Domain Confusion Matrix (Lab){' [TTA]' if args.tta else ''}",
            output_csv_path=out_dir / f"confusion_matrix_source_lab{suffix}.csv",
        )
    if len(pd_targets) > 0:
        plot_confusion_matrix(
            pd_targets, pd_preds, class_names,
            out_dir / f"confusion_matrix_target_field{suffix}.png",
            title=f"PlantDoc Out-of-Domain Confusion Matrix (Field){' [TTA]' if args.tta else ''}",
            output_csv_path=out_dir / f"confusion_matrix_target_field{suffix}.csv",
        )
    if len(pv_targets) > 0 or len(pd_targets) > 0:
        plot_per_class_gap(
            pv_metrics["per_class"], pd_metrics["per_class"], class_names,
            out_dir / f"per_class_domain_gap{suffix}.png"
        )

    # 8. Export JSON Report (preserving exact schema; TTA written to domain_shift_report_tta.json)
    report = {
        "model_architecture": model_name,
        "checkpoint_path": str(args.checkpoint),
        "source_domain": {
            "dataset": "PlantVillage",
            "accuracy": pv_metrics["accuracy"],
            "macro_f1": pv_metrics["macro_f1"],
            "weighted_f1": pv_metrics["weighted_f1"],
            "macro_precision": pv_metrics["macro_precision"],
            "macro_recall": pv_metrics["macro_recall"],
            "total_samples": pv_metrics["total_samples"],
            "per_class": pv_metrics["per_class"],
        },
        "target_domain": {
            "dataset": "PlantDoc",
            "accuracy": pd_metrics["accuracy"],
            "macro_f1": pd_metrics["macro_f1"],
            "weighted_f1": pd_metrics["weighted_f1"],
            "macro_precision": pd_metrics["macro_precision"],
            "macro_recall": pd_metrics["macro_recall"],
            "total_samples": pd_metrics["total_samples"],
            "per_class": pd_metrics["per_class"],
        },
        "domain_shift_analysis": {
            "delta_accuracy": delta_acc,
            "delta_macro_f1": delta_f1,
            "f1_retention_percentage": retention_f1,
        }
    }

    report_filename = "domain_shift_report_tta.json" if args.tta else "domain_shift_report.json"
    report_path = out_dir / report_filename
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    print(f"[INFO] Detailed JSON domain gap report saved to {report_path}")


if __name__ == "__main__":
    main()
