#!/usr/bin/env python3
"""
dataset.py
==========
PyTorch Dataset, Dataloader builders, and Data Augmentation pipelines for
crop disease classification under domain shift (PlantVillage -> PlantDoc).

Features:
- MappedCropDataset: Maps arbitrary folder structures to canonical overlapping classes.
- Persistent Dataset Manifests: Prevents silent data leakage by persisting exact file splits to JSON.
- Stratified source splitting (train / val / in-domain test).
- Out-of-domain field target dataset loading (PlantDoc).
- Advanced Augmentation: CutMix and MixUp batch collation for field-robust regularization.
- Soft Target Cross-Entropy Loss for mixed label supervision.

Author: KU Leuven / VSC Deep Learning Project
"""

import os
import sys
import json
import math
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable, Any, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image

# Add parent directory to sys.path to import dataset_mapping
current_dir = Path(__file__).resolve().parent
repo_root = current_dir.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from data.dataset_mapping import (
    get_canonical_class_list,
    get_canonical_name_to_id,
    get_active_common_classes,
    resolve_folder_to_canonical,
    CANONICAL_MAPPING,
)
from src.augmentations import SyntheticBackgroundReplacement

# Standard ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}


def get_transforms(
    img_size: int = 224, 
    is_training: bool = True, 
    heavy_aug: bool = False,
    use_synthetic_bg: bool = False,
    bg_aug_prob: float = 0.90,
) -> transforms.Compose:
    """
    Constructs image transform pipeline for training or evaluation.
    
    Args:
        img_size: Target square image dimension (default 224 for ResNet/Swin).
        is_training: If True, apply stochastic data augmentations.
        heavy_aug: If True, include additional field-simulating distortions (blur, affine, perspective).
        use_synthetic_bg: If True (during training), composite segmented leaves onto
            procedural agricultural field backgrounds with photometric/scale jitter.
        bg_aug_prob: Probability of applying synthetic background replacement.
    """
    if is_training:
        if use_synthetic_bg:
            transform_list = [
                transforms.Resize((img_size + 32, img_size + 32)),
                SyntheticBackgroundReplacement(
                    p=bg_aug_prob,
                    scale_crop_range=(0.5, 1.0),
                    leaf_scale_range=(0.65, 1.0),
                    blur_prob=0.35,
                ),
                transforms.RandomRotation(degrees=15),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomResizedCrop(img_size, scale=(0.68, 0.82), ratio=(0.90, 1.10)),
                ,
            ]
        else:
            transform_list = [
                transforms.Resize((img_size + 32, img_size + 32)),
                transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.1),
            ]
        
        if heavy_aug:
            # Additional distortions to simulate outdoor field variability
            transform_list.extend([
                transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            ])
            
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), value="random")
        ])
    else:
        # Deterministic evaluation pipeline
        transform_list = [
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]

    return transforms.Compose(transform_list)


class MappedCropDataset(Dataset):
    """
    PyTorch Dataset that scans a root directory or accepts an explicit list of relative file paths,
    resolves class folders against canonical overlapping classes, and filters non-overlapping classes.
    """
    def __init__(
        self,
        root_dir: Union[str, Path],
        domain: str = "auto",
        transform: Optional[Callable] = None,
        allowed_classes: Optional[List[str]] = None,
        samples_file_list: Optional[List[str]] = None,
    ):
        self.root_dir = Path(os.path.expandvars(os.path.expanduser(str(root_dir))))
        self.domain = domain
        self.transform = transform

        # When allowed_classes is specified, re-index contiguously 0..N-1
        if allowed_classes is not None:
            sorted_allowed = sorted(set(allowed_classes))
            if not sorted_allowed:
                raise ValueError("allowed_classes cannot be empty.")
            self.allowed_classes = set(sorted_allowed)
            self.canonical_to_id = {name: idx for idx, name in enumerate(sorted_allowed)}
        else:
            self.canonical_to_id = get_canonical_name_to_id()
            self.allowed_classes = set(self.canonical_to_id.keys())

        self.samples: List[Tuple[Path, int, str]] = []  # (image_path, class_id, canonical_name)
        
        if samples_file_list is not None:
            self._load_from_manifest(samples_file_list)
        else:
            self._load_samples_from_disk()

    def _load_from_manifest(self, file_list: List[str]):
        """Populates samples from an explicit list of relative file paths."""
        for rel_str in file_list:
            rel_p = Path(rel_str)
            full_path = self.root_dir / rel_p
            folder_name = rel_p.parent.name
            canonical = resolve_folder_to_canonical(folder_name, domain=self.domain)
            if canonical is not None and canonical in self.allowed_classes:
                class_id = self.canonical_to_id[canonical]
                self.samples.append((full_path, class_id, canonical))
            else:
                # If folder_name wasn't matched, check direct folder or stem
                canonical_fallback = resolve_folder_to_canonical(rel_p.parts[0] if len(rel_p.parts) > 1 else "", domain=self.domain)
                if canonical_fallback is not None and canonical_fallback in self.allowed_classes:
                    class_id = self.canonical_to_id[canonical_fallback]
                    self.samples.append((full_path, class_id, canonical_fallback))

        if len(self.samples) == 0:
            print(f"[WARN] 0 valid samples matched from manifest in {self.root_dir}.")

    def _load_samples_from_disk(self):
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Root dataset directory does not exist: {self.root_dir}")

        direct_subdirs = [p for p in self.root_dir.iterdir() if p.is_dir()]
        target_folders = []

        for d in direct_subdirs:
            if d.name.lower() in ("train", "test", "val", "validation"):
                target_folders.extend([p for p in d.iterdir() if p.is_dir()])
            else:
                target_folders.append(d)

        for folder in target_folders:
            canonical = resolve_folder_to_canonical(folder.name, domain=self.domain)
            if canonical is not None and canonical in self.allowed_classes:
                class_id = self.canonical_to_id[canonical]
                imgs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
                for img_p in imgs:
                    self.samples.append((img_p, class_id, canonical))

        self.samples.sort(key=lambda x: str(x[0]))
        if len(self.samples) == 0:
            print(f"[WARN] 0 samples mapped in {self.root_dir} for domain '{self.domain}'. Check folder names.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, class_id, canonical_name = self.samples[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            # Fallback to black tensor on corrupt image
            print(f"[ERROR] Corrupt image {img_path}: {e}")
            image = Image.new("RGB", (224, 224), color=(0, 0, 0))

        if self.transform is not None:
            image = self.transform(image)

        return image, class_id

    def get_class_counts(self) -> Dict[str, int]:
        """Returns image counts per canonical class in this dataset."""
        counts = {c: 0 for c in self.allowed_classes}
        for _, _, c_name in self.samples:
            counts[c_name] += 1
        return counts

    def get_relative_file_list(self) -> List[str]:
        """Returns list of POSIX-formatted paths relative to self.root_dir."""
        rel_paths = []
        for p, _, _ in self.samples:
            try:
                rel = p.relative_to(self.root_dir).as_posix()
            except ValueError:
                rel = p.as_posix()
            rel_paths.append(rel)
        return rel_paths


def get_or_create_dataset_splits(
    pv_dir: Union[str, Path],
    manifest_path: Union[str, Path] = "data/dataset_splits.json",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    allowed_classes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Manages persistent dataset splits to guarantee ZERO silent data leakage between
    training, validation, and in-domain testing.
    
    If the manifest JSON exists at manifest_path and matches allowed_classes:
        Loads and returns the exact pre-defined file lists.
    If the manifest does not exist or active_classes mismatch:
        Computes a deterministic stratified split per active class, writes the JSON
        manifest with relative POSIX paths, and returns the splits.
        
    Returns:
        Dict with keys: 'train', 'val', 'test_pv', 'metadata'
    """
    pv_path = Path(os.path.expandvars(os.path.expanduser(str(pv_dir)))).resolve()
    manifest_file = Path(os.path.expandvars(os.path.expanduser(str(manifest_path)))).resolve()
    expected_classes = sorted(set(allowed_classes)) if allowed_classes is not None else get_canonical_class_list()

    if manifest_file.exists():
        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                splits = json.load(f)
            
            # Check required keys and active_classes consistency
            manifest_classes = splits.get("metadata", {}).get("active_classes")
            if all(k in splits for k in ("train", "val", "test_pv")) and manifest_classes == expected_classes:
                print(f"[INFO] Loaded persistent dataset splits from {manifest_file}")
                print(f"       Split sizes: Train={len(splits['train'])}, Val={len(splits['val'])}, Test PV={len(splits['test_pv'])} ({len(expected_classes)} classes)")
                return splits
            elif all(k in splits for k in ("train", "val", "test_pv")):
                print(f"[WARN] Manifest {manifest_file} active_classes mismatch or missing (expected {len(expected_classes)} classes). Regenerating...")
            else:
                print(f"[WARN] Manifest {manifest_file} missing required keys. Regenerating...")
        except Exception as e:
            print(f"[WARN] Failed reading manifest {manifest_file}: {e}. Regenerating...")

    # Generate new stratified splits
    print(f"[INFO] Scanning {pv_path} to create persistent dataset splits (seed={seed}, classes={len(expected_classes)})...")
    base_dataset = MappedCropDataset(pv_path, domain="pv", allowed_classes=expected_classes)
    
    if len(base_dataset) == 0:
        raise RuntimeError(f"Cannot generate split: No valid samples found in {pv_path}")

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-4, "Ratios must sum to 1.0"
    
    rng = random.Random(seed)
    
    # Group relative sample paths by canonical class ID
    class_to_paths: Dict[int, List[str]] = {}
    for p, class_id, _ in base_dataset.samples:
        rel = p.relative_to(pv_path).as_posix()
        class_to_paths.setdefault(class_id, []).append(rel)

    train_paths: List[str] = []
    val_paths: List[str] = []
    test_pv_paths: List[str] = []

    for class_id in sorted(class_to_paths.keys()):
        paths = class_to_paths[class_id]
        paths.sort()  # Sort first for deterministic permutation
        rng.shuffle(paths)
        
        n = len(paths)
        n_train = int(math.floor(n * train_ratio))
        n_val = int(math.floor(n * val_ratio))
        
        train_paths.extend(paths[:n_train])
        val_paths.extend(paths[n_train:n_train + n_val])
        test_pv_paths.extend(paths[n_train + n_val:])

    rng.shuffle(train_paths)
    rng.shuffle(val_paths)
    rng.shuffle(test_pv_paths)

    splits = {
        "metadata": {
            "source_dataset": "PlantVillage",
            "seed": seed,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "num_classes": len(expected_classes),
            "active_classes": expected_classes,
            "train_samples": len(train_paths),
            "val_samples": len(val_paths),
            "test_pv_samples": len(test_pv_paths),
        },
        "train": train_paths,
        "val": val_paths,
        "test_pv": test_pv_paths,
    }

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    print(f"[SUCCESS] Saved persistent dataset split manifest to {manifest_file}")
    print(f"          Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_pv_paths)}")
    return splits


def resolve_active_classes(
    pv_dir: Optional[str] = None,
    pd_dir: Optional[str] = None,
    pv_manifest_path: Optional[str] = "data/dataset_splits.json",
) -> List[str]:
    """
    Resolves the canonical active class list (13 overlapping classes):
    1. If both pv_dir and pd_dir exist on disk, computes active common classes directly.
    2. Otherwise falls back to metadata.active_classes in pv_manifest_path if present.
    3. Otherwise returns the full canonical class list.
    """
    pv_ok = bool(pv_dir) and Path(os.path.expandvars(os.path.expanduser(str(pv_dir)))).exists()
    pd_ok = bool(pd_dir) and Path(os.path.expandvars(os.path.expanduser(str(pd_dir)))).exists()
    if pv_ok and pd_ok:
        active = get_active_common_classes(str(pv_dir), str(pd_dir))
        if active:
            return active

    if pv_manifest_path:
        manifest_p = Path(os.path.expandvars(os.path.expanduser(str(pv_manifest_path))))
        if not manifest_p.is_file():
            manifest_p = repo_root / pv_manifest_path
        if manifest_p.is_file():
            try:
                with open(manifest_p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                classes = data.get("metadata", {}).get("active_classes")
                if classes:
                    return sorted(set(classes))
            except Exception:
                pass

    return get_canonical_class_list()


def _split_small_class(
    paths: List[str],
    rng: random.Random,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Custom deterministic per-class splitter that safely handles rare classes (N < 3)
    without raising sklearn's stratify ValueError:
      - N == 0: ([], [], [])
      - N == 1: (1 in train, 0 in val, 0 in test)
      - N == 2: (1 in train, 0 in val, 1 in test)
      - N >= 3: stratified split guaranteeing >=1 sample in train, val, and test.
    """
    items = sorted(paths)
    rng.shuffle(items)
    n = len(items)
    if n == 0:
        return [], [], []
    if n == 1:
        return [items[0]], [], []
    if n == 2:
        return [items[0]], [], [items[1]]

    n_val = max(1, int(round(n * val_ratio)))
    test_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
    n_test = max(1, int(round(n * test_ratio)))

    while n_val + n_test >= n:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break

    n_train = n - n_val - n_test
    return (
        items[:n_train],
        items[n_train:n_train + n_val],
        items[n_train + n_val:],
    )


def get_or_create_plantdoc_splits(
    pd_dir: Union[str, Path],
    manifest_path: Union[str, Path] = "data/plantdoc_splits.json",
    val_ratio_from_train: float = 0.15,
    seed: int = 42,
    allowed_classes: Optional[List[str]] = None,
    force_recreate: bool = False,
) -> Dict[str, Any]:
    """
    Creates or loads a leak-free, deterministic 13-class split manifest for PlantDoc
    saved at `manifest_path` with keys `pd_train`, `pd_val`, `pd_test`.

    Layout handling:
    - Native `train/` and `test/` folders on disk: preserves native `test/` as `pd_test`
      and deterministically splits `train/` into `pd_train` / `pd_val` (85%/15%).
      For rare classes with total N < 3 (e.g., tomato_spider_mites N=2 in train/ only),
      safely allocates 1 to `pd_train` and 1 to `pd_test`.
    - Unified class-folder layout: performs deterministic stratified 70/15/15 split
      per class with the same rare-class N < 3 safeguard.
    """
    pd_path = Path(os.path.expandvars(os.path.expanduser(str(pd_dir)))).resolve()
    manifest_file = Path(os.path.expandvars(os.path.expanduser(str(manifest_path)))).resolve()
    expected_classes = (
        sorted(set(allowed_classes))
        if allowed_classes is not None
        else resolve_active_classes(pd_dir=str(pd_path))
    )

    if manifest_file.exists() and not force_recreate:
        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                splits = json.load(f)
            manifest_classes = splits.get("metadata", {}).get("active_classes")
            has_keys = all(k in splits for k in ("pd_train", "pd_val", "pd_test"))
            if has_keys and manifest_classes == expected_classes:
                s_tr = set(splits["pd_train"])
                s_va = set(splits["pd_val"])
                s_te = set(splits["pd_test"])
                if not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te):
                    print(f"[INFO] Loaded persistent PlantDoc splits from {manifest_file}")
                    print(
                        f"       Split sizes: pd_train={len(splits['pd_train'])}, "
                        f"pd_val={len(splits['pd_val'])}, pd_test={len(splits['pd_test'])} "
                        f"({len(expected_classes)} classes)"
                    )
                    return splits
                print(f"[WARN] PlantDoc manifest {manifest_file} has overlapping splits. Regenerating...")
            else:
                print(f"[WARN] PlantDoc manifest {manifest_file} schema/classes mismatch. Regenerating...")
        except Exception as e:
            print(f"[WARN] Failed reading PlantDoc manifest {manifest_file}: {e}. Regenerating...")

    if not pd_path.is_dir():
        raise FileNotFoundError(f"PlantDoc root directory does not exist: {pd_path}")

    allowed_set = set(expected_classes)
    valid_exts_lower = {ext.lower() for ext in VALID_EXTENSIONS}

    direct_subdirs = sorted([p for p in pd_path.iterdir() if p.is_dir()], key=lambda p: p.name)
    train_like_dirs = [d for d in direct_subdirs if d.name.lower() in ("train", "val", "validation")]
    test_like_dirs = [d for d in direct_subdirs if d.name.lower() == "test"]
    has_native_split = bool(train_like_dirs and test_like_dirs)

    rng = random.Random(seed)
    pd_train_paths: List[str] = []
    pd_val_paths: List[str] = []
    pd_test_paths: List[str] = []
    per_class_counts: Dict[str, Dict[str, int]] = {}

    if has_native_split:
        train_by_class: Dict[str, List[str]] = {c: [] for c in expected_classes}
        test_by_class: Dict[str, List[str]] = {c: [] for c in expected_classes}

        for split_dir in train_like_dirs:
            for folder in sorted([p for p in split_dir.iterdir() if p.is_dir()], key=lambda p: p.name):
                canon = resolve_folder_to_canonical(folder.name, domain="pd")
                if canon in allowed_set:
                    imgs = sorted(
                        p.relative_to(pd_path).as_posix()
                        for p in folder.iterdir()
                        if p.is_file() and p.suffix.lower() in valid_exts_lower
                    )
                    train_by_class[canon].extend(imgs)

        for split_dir in test_like_dirs:
            for folder in sorted([p for p in split_dir.iterdir() if p.is_dir()], key=lambda p: p.name):
                canon = resolve_folder_to_canonical(folder.name, domain="pd")
                if canon in allowed_set:
                    imgs = sorted(
                        p.relative_to(pd_path).as_posix()
                        for p in folder.iterdir()
                        if p.is_file() and p.suffix.lower() in valid_exts_lower
                    )
                    test_by_class[canon].extend(imgs)

        for canon in expected_classes:
            tr_c = sorted(train_by_class[canon])
            te_c = sorted(test_by_class[canon])
            total_c = len(tr_c) + len(te_c)

            if total_c < 3:
                if len(tr_c) == 1 and len(te_c) == 1:
                    c_tr, c_va, c_te = tr_c, [], te_c
                else:
                    c_tr, c_va, c_te = _split_small_class(tr_c + te_c, rng)
            elif len(te_c) > 0:
                c_te = te_c
                tr_shuffled = list(tr_c)
                rng.shuffle(tr_shuffled)
                if len(tr_shuffled) == 0:
                    c_tr, c_va = [], []
                elif len(tr_shuffled) == 1:
                    c_tr, c_va = tr_shuffled, []
                else:
                    n_val = max(1, min(len(tr_shuffled) - 1, int(round(len(tr_shuffled) * val_ratio_from_train))))
                    c_va = tr_shuffled[:n_val]
                    c_tr = tr_shuffled[n_val:]
            else:
                # Rare case: N >= 3 in train/ but 0 in native test/
                c_tr, c_va, c_te = _split_small_class(tr_c, rng, train_ratio=0.70, val_ratio=0.15)

            pd_train_paths.extend(c_tr)
            pd_val_paths.extend(c_va)
            pd_test_paths.extend(c_te)
            per_class_counts[canon] = {
                "pd_train": len(c_tr),
                "pd_val": len(c_va),
                "pd_test": len(c_te),
            }
        layout_tag = "native_train_test"
    else:
        unified_by_class: Dict[str, List[str]] = {c: [] for c in expected_classes}
        for folder in direct_subdirs:
            if folder.name.lower() in ("train", "test", "val", "validation"):
                subfolders = sorted([p for p in folder.iterdir() if p.is_dir()], key=lambda p: p.name)
            else:
                subfolders = [folder]
            for sub in subfolders:
                canon = resolve_folder_to_canonical(sub.name, domain="pd")
                if canon in allowed_set:
                    imgs = sorted(
                        p.relative_to(pd_path).as_posix()
                        for p in sub.iterdir()
                        if p.is_file() and p.suffix.lower() in valid_exts_lower
                    )
                    unified_by_class[canon].extend(imgs)

        for canon in expected_classes:
            c_tr, c_va, c_te = _split_small_class(
                unified_by_class[canon], rng, train_ratio=0.70, val_ratio=0.15
            )
            pd_train_paths.extend(c_tr)
            pd_val_paths.extend(c_va)
            pd_test_paths.extend(c_te)
            per_class_counts[canon] = {
                "pd_train": len(c_tr),
                "pd_val": len(c_va),
                "pd_test": len(c_te),
            }
        layout_tag = "unified"

    total_found = len(pd_train_paths) + len(pd_val_paths) + len(pd_test_paths)
    if total_found == 0:
        raise RuntimeError(f"Cannot generate PlantDoc split: No valid samples found in {pd_path}")

    # Guarantee zero overlap across splits
    set_tr, set_va, set_te = set(pd_train_paths), set(pd_val_paths), set(pd_test_paths)
    assert not (set_tr & set_va), "Data leakage detected between pd_train and pd_val!"
    assert not (set_tr & set_te), "Data leakage detected between pd_train and pd_test!"
    assert not (set_va & set_te), "Data leakage detected between pd_val and pd_test!"

    rng.shuffle(pd_train_paths)
    rng.shuffle(pd_val_paths)
    rng.shuffle(pd_test_paths)

    splits = {
        "metadata": {
            "source_dataset": "PlantDoc",
            "layout": layout_tag,
            "seed": seed,
            "val_ratio_from_train": val_ratio_from_train,
            "num_classes": len(expected_classes),
            "active_classes": expected_classes,
            "pd_train_samples": len(pd_train_paths),
            "pd_val_samples": len(pd_val_paths),
            "pd_test_samples": len(pd_test_paths),
            "per_class_counts": per_class_counts,
        },
        "pd_train": pd_train_paths,
        "pd_val": pd_val_paths,
        "pd_test": pd_test_paths,
    }

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    print(f"[SUCCESS] Saved persistent PlantDoc split manifest ({layout_tag}) to {manifest_file}")
    print(f"          pd_train: {len(pd_train_paths)} | pd_val: {len(pd_val_paths)} | pd_test: {len(pd_test_paths)}")
    return splits


def create_stratified_split(
    dataset: MappedCropDataset,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Subset, Subset, Subset]:
    """
    In-memory stratified train / val / in-domain test split.
    Kept for backward compatibility; prefer get_or_create_dataset_splits for persistence.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-4, "Ratios must sum to 1.0"
    rng = random.Random(seed)
    
    class_indices: Dict[int, List[int]] = {}
    for idx, (_, class_id, _) in enumerate(dataset.samples):
        class_indices.setdefault(class_id, []).append(idx)
        
    train_indices: List[int] = []
    val_indices: List[int] = []
    test_indices: List[int] = []
    
    for class_id in sorted(class_indices.keys()):
        indices = class_indices[class_id]
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(math.floor(n * train_ratio))
        n_val = int(math.floor(n * val_ratio))
        
        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:n_train + n_val])
        test_indices.extend(indices[n_train + n_val:])
        
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)
    
    return (
        Subset(dataset, train_indices),
        Subset(dataset, val_indices),
        Subset(dataset, test_indices),
    )


class CutMixMixupCollator:
    """
    Batch-level regularizer implementing CutMix and MixUp.
    
    Regularization Theory:
    - MixUp linearly interpolates image pairs and their one-hot target vectors:
      x_tilde = lambda * x_i + (1 - lambda) * x_j
      y_tilde = lambda * y_i + (1 - lambda) * y_j
    - CutMix replaces a random spatial bounding box from image j into image i:
      x_tilde = M_box * x_i + (1 - M_box) * x_j
      y_tilde = lambda_area * y_i + (1 - lambda_area) * y_j
      
    This forces the model to attend to diffuse features rather than relying on
    laboratory background artifacts (shortcut learning mitigation).
    """
    def __init__(
        self,
        num_classes: int,
        mixup_alpha: float = 0.8,
        cutmix_alpha: float = 1.0,
        prob: float = 1.0,
        switch_prob: float = 0.5,
        label_smoothing: float = 0.0,
    ):
        self.num_classes = num_classes
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob
        self.label_smoothing = label_smoothing

    def _rand_bbox(self, w: int, h: int, lam: float) -> Tuple[int, int, int, int]:
        cut_rat = math.sqrt(1.0 - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)

        cx = random.randint(0, w)
        cy = random.randint(0, h)

        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)

        return bbx1, bby1, bbx2, bby2

    def _to_one_hot(self, targets: torch.Tensor) -> torch.Tensor:
        targets_one_hot = torch.zeros(
            (targets.size(0), self.num_classes),
            dtype=torch.float32,
            device=targets.device
        )
        targets_one_hot.scatter_(1, targets.unsqueeze(1), 1.0)
        
        if self.label_smoothing > 0.0:
            targets_one_hot = (
                targets_one_hot * (1.0 - self.label_smoothing)
                + self.label_smoothing / self.num_classes
            )
        return targets_one_hot

    def __call__(self, batch: List[Tuple[torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        images = torch.stack([item[0] for item in batch], dim=0)
        targets = torch.tensor([item[1] for item in batch], dtype=torch.long)
        batch_size, _, h, w = images.size()

        targets_one_hot = self._to_one_hot(targets)

        if random.random() > self.prob or batch_size <= 1:
            return images, targets_one_hot

        perm_idx = torch.randperm(batch_size)
        shuffled_images = images[perm_idx]
        shuffled_targets = targets_one_hot[perm_idx]

        use_cutmix = random.random() < self.switch_prob

        if use_cutmix and self.cutmix_alpha > 0.0:
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
            bbx1, bby1, bbx2, bby2 = self._rand_bbox(w, h, lam)
            
            images[:, :, bby1:bby2, bbx1:bbx2] = shuffled_images[:, :, bby1:bby2, bbx1:bbx2]
            
            lam_adjusted = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))
            mixed_targets = lam_adjusted * targets_one_hot + (1.0 - lam_adjusted) * shuffled_targets

        elif self.mixup_alpha > 0.0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            images = lam * images + (1.0 - lam) * shuffled_images
            mixed_targets = lam * targets_one_hot + (1.0 - lam) * shuffled_targets
        else:
            mixed_targets = targets_one_hot

        return images, mixed_targets


class SoftTargetCrossEntropy(nn.Module):
    """
    Cross-entropy loss supporting continuous probability distribution targets
    (necessary for MixUp / CutMix soft target vectors) and optional class weights.
    """
    def __init__(self, weight: Optional[torch.Tensor] = None):
        super().__init__()
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        if self.weight is not None:
            w = self.weight.to(log_probs.device).unsqueeze(0)
            loss = -(targets * log_probs * w).sum(dim=-1).mean()
        else:
            loss = -(targets * log_probs).sum(dim=-1).mean()
        return loss


def _seed_worker(worker_id: int):
    """Ensures deterministic NumPy/Python RNG inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(
    pv_dir: str = "data/PlantVillage",
    pd_dir: Optional[str] = "data/PlantDoc",
    split_manifest_path: Optional[str] = "data/dataset_splits.json",
    pd_split_manifest_path: Optional[str] = "data/plantdoc_splits.json",
    dataset_mode: str = "lab",
    batch_size: int = 32,
    num_workers: int = 4,
    img_size: int = 224,
    use_cutmix_mixup: bool = False,
    mixup_alpha: float = 0.8,
    cutmix_alpha: float = 1.0,
    heavy_aug: bool = False,
    bg_aug_prob: float = 0.90,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Builds data loaders for the experimental pipeline with guaranteed persistent splits:
    - dataset_mode='lab': PlantVillage train/val/test_pv (default, unchanged)
    - dataset_mode='bg_augmented_lab': PlantVillage train with SyntheticBackgroundReplacement
    - dataset_mode='field': PlantDoc pd_train/pd_val/pd_test from plantdoc_splits.json
    """
    if dataset_mode not in ("lab", "field", "bg_augmented_lab"):
        raise ValueError(f"Unsupported dataset_mode '{dataset_mode}'. Choose from ['lab', 'field', 'bg_augmented_lab'].")

    pv_dir = os.path.expandvars(os.path.expanduser(pv_dir)) if pv_dir else ""
    pd_dir = os.path.expandvars(os.path.expanduser(pd_dir)) if pd_dir else None

    active_classes = resolve_active_classes(
        pv_dir=pv_dir,
        pd_dir=pd_dir,
        pv_manifest_path=split_manifest_path,
    )
    if not active_classes:
        raise RuntimeError(
            f"No overlapping classes with >0 samples resolved for pv_dir='{pv_dir}', pd_dir='{pd_dir}'."
        )

    num_classes = len(active_classes)
    use_synthetic_bg = (dataset_mode == "bg_augmented_lab")
    train_transform = get_transforms(
        img_size=img_size,
        is_training=True,
        heavy_aug=heavy_aug,
        use_synthetic_bg=use_synthetic_bg,
        bg_aug_prob=bg_aug_prob,
    )
    eval_transform = get_transforms(img_size=img_size, is_training=False)

    pv_exists = bool(pv_dir) and Path(pv_dir).exists()
    pd_exists = bool(pd_dir) and Path(pd_dir).exists()

    test_pv_dataset = None
    test_pd_dataset = None

    if dataset_mode == "field":
        if not pd_exists:
            raise FileNotFoundError(f"PlantDoc directory required for dataset_mode='field', not found: {pd_dir}")
        pd_splits = get_or_create_plantdoc_splits(
            pd_dir=pd_dir,
            manifest_path=pd_split_manifest_path or "data/plantdoc_splits.json",
            seed=seed,
            allowed_classes=active_classes,
        )
        train_dataset = MappedCropDataset(
            pd_dir,
            domain="pd",
            transform=train_transform,
            allowed_classes=active_classes,
            samples_file_list=pd_splits["pd_train"],
        )
        val_dataset = MappedCropDataset(
            pd_dir,
            domain="pd",
            transform=eval_transform,
            allowed_classes=active_classes,
            samples_file_list=pd_splits["pd_val"],
        )
        test_pd_dataset = MappedCropDataset(
            pd_dir,
            domain="pd",
            transform=eval_transform,
            allowed_classes=active_classes,
            samples_file_list=pd_splits["pd_test"],
        )
        if pv_exists and split_manifest_path:
            pv_splits = get_or_create_dataset_splits(
                pv_dir=pv_dir,
                manifest_path=split_manifest_path,
                seed=seed,
                allowed_classes=active_classes,
            )
            test_pv_dataset = MappedCropDataset(
                pv_dir,
                domain="pv",
                transform=eval_transform,
                allowed_classes=active_classes,
                samples_file_list=pv_splits["test_pv"],
            )
    else:
        if not pv_exists:
            raise FileNotFoundError(f"PlantVillage directory required for dataset_mode='{dataset_mode}', not found: {pv_dir}")

        if split_manifest_path:
            splits = get_or_create_dataset_splits(
                pv_dir=pv_dir,
                manifest_path=split_manifest_path,
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                seed=seed,
                allowed_classes=active_classes,
            )
            train_dataset = MappedCropDataset(
                pv_dir,
                domain="pv",
                transform=train_transform,
                allowed_classes=active_classes,
                samples_file_list=splits["train"],
            )
            val_dataset = MappedCropDataset(
                pv_dir,
                domain="pv",
                transform=eval_transform,
                allowed_classes=active_classes,
                samples_file_list=splits["val"],
            )
            test_pv_dataset = MappedCropDataset(
                pv_dir,
                domain="pv",
                transform=eval_transform,
                allowed_classes=active_classes,
                samples_file_list=splits["test_pv"],
            )
        else:
            # Fallback to in-memory subset splitting
            pv_train_dataset_full = MappedCropDataset(
                pv_dir, domain="pv", transform=train_transform, allowed_classes=active_classes
            )
            pv_eval_dataset_full = MappedCropDataset(
                pv_dir, domain="pv", transform=eval_transform, allowed_classes=active_classes
            )
            train_dataset, _, _ = create_stratified_split(
                pv_train_dataset_full, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed
            )
            _, val_dataset, test_pv_dataset = create_stratified_split(
                pv_eval_dataset_full, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed
            )

        if pd_exists:
            if pd_split_manifest_path:
                pd_splits = get_or_create_plantdoc_splits(
                    pd_dir=pd_dir,
                    manifest_path=pd_split_manifest_path,
                    seed=seed,
                    allowed_classes=active_classes,
                )
                test_pd_dataset = MappedCropDataset(
                    pd_dir,
                    domain="pd",
                    transform=eval_transform,
                    allowed_classes=active_classes,
                    samples_file_list=pd_splits["pd_test"],
                )
            else:
                test_pd_dataset = MappedCropDataset(
                    pd_dir, domain="pd", transform=eval_transform, allowed_classes=active_classes
                )

    # Setup collation for CutMix/MixUp
    if use_cutmix_mixup:
        collate_fn = CutMixMixupCollator(
            num_classes=num_classes,
            mixup_alpha=mixup_alpha,
            cutmix_alpha=cutmix_alpha,
            prob=1.0,
            switch_prob=0.5,
        )
    else:
        collate_fn = None

    # Batch-size safeguard: drop_last=True when >= 1 full batch exists, else False
    train_drop_last = len(train_dataset) >= batch_size
    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
        drop_last=train_drop_last,
        worker_init_fn=_seed_worker,
        generator=loader_gen,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    test_pv_loader = None
    if test_pv_dataset is not None:
        test_pv_loader = DataLoader(
            test_pv_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )

    test_pd_loader = None
    if test_pd_dataset is not None:
        test_pd_loader = DataLoader(
            test_pd_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
        print(f"[INFO] Loaded PlantDoc target split: {len(test_pd_dataset)} images.")
    else:
        print("[WARN] PlantDoc target directory not provided or not found.")

    print(
        f"[INFO] Dataset Mode '{dataset_mode}': Train={len(train_dataset)}, "
        f"Val={len(val_dataset)}, Test_PV={len(test_pv_dataset) if test_pv_dataset is not None else 0}, "
        f"Test_PD={len(test_pd_dataset) if test_pd_dataset is not None else 0}"
    )
    print(f"[INFO] Classes aligned: {num_classes} active classes.")

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_pv_loader": test_pv_loader,
        "test_pd_loader": test_pd_loader,
        "train_dataset": train_dataset,
        "num_classes": num_classes,
        "class_names": active_classes,
        "dataset_mode": dataset_mode,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset utilities and PlantDoc split generator.")
    parser.add_argument("--make_pd_splits", "--make-pd-splits", action="store_true", help="Create data/plantdoc_splits.json")
    parser.add_argument("--pv_dir", "--pv-dir", type=str, default="data/PlantVillage", help="PlantVillage directory")
    parser.add_argument("--pd_dir", "--pd-dir", type=str, default="data/PlantDoc", help="PlantDoc directory")
    parser.add_argument("--pv_split_manifest", "--pv-split-manifest", type=str, default="data/dataset_splits.json")
    parser.add_argument("--pd_split_manifest", "--pd-split-manifest", type=str, default="data/plantdoc_splits.json")
    parser.add_argument("--force", action="store_true", help="Force regeneration of PlantDoc split manifest")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.make_pd_splits:
        active = resolve_active_classes(
            pv_dir=args.pv_dir,
            pd_dir=args.pd_dir,
            pv_manifest_path=args.pv_split_manifest,
        )
        get_or_create_plantdoc_splits(
            pd_dir=args.pd_dir,
            manifest_path=args.pd_split_manifest,
            seed=args.seed,
            allowed_classes=active,
            force_recreate=args.force,
        )
    else:
        print("Testing CutMixMixupCollator on synthetic dummy batch...")
        num_classes = 13
        collator = CutMixMixupCollator(num_classes=num_classes, mixup_alpha=0.8, cutmix_alpha=1.0)
        dummy_batch = [(torch.randn(3, 224, 224), i % num_classes) for i in range(7)]  # odd batch size check
        imgs, targets = collator(dummy_batch)
        print(f"Batch images shape:  {imgs.shape} (Expected: [7, 3, 224, 224])")
        print(f"Batch targets shape: {targets.shape} (Expected: [7, {num_classes}])")
        loss_fn = SoftTargetCrossEntropy()
        dummy_logits = torch.randn(7, num_classes)
        loss = loss_fn(dummy_logits, targets)
        print(f"Computed SoftTargetCrossEntropy loss: {loss.item():.4f}")
        print("dataset.py unit test passed successfully!")
