#!/usr/bin/env python3
"""
augmentations.py
================
100% offline agricultural synthetic background replacement for overcoming
laboratory background shortcut learning (PlantVillage -> PlantDoc).

Uses only NumPy, SciPy, Pillow, and torchvision/PyTorch (no OpenCV or internet).

Pipeline:
1. Leaf Segmentation: HSV/opponent-Lab color + saturation + brightness
   thresholding against adaptive border background statistics, followed by
   morphological opening/closing, largest/significant connected-component
   filtering, and hole filling. Falls back safely to the original image if
   segmented foreground area is <10% or >95% of the frame.
2. Agricultural Background Synthesis: Procedural multi-scale soil/mulch
   textures, out-of-focus green/yellow foliage bokeh blobs, and directional
   sunlight/shadow illumination gradients.
3. Compositing & Blending: Random leaf scale/position jitter, soft boundary
   feathering, and coherent scene illumination.
4. Photometric & Scale Jitter: Random crop/scale (0.5-1.0), color/brightness/
   contrast jitter, and mild Gaussian blur matching real field cameras.

Author: KU Leuven / VSC Deep Learning Project
"""

import os
import sys
import json
import random
import argparse
from pathlib import Path
from typing import Tuple, Optional, List, Sequence

import numpy as np
from scipy import ndimage
from PIL import Image, ImageEnhance, ImageFilter

# Ensure repo root is importable
current_dir = Path(__file__).resolve().parent
repo_root = current_dir.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


def _rgb_to_hsv_np(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0, 1] -> HSV ([0, 1), [0, 1], [0, 1]) conversion."""
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax

    h = np.zeros_like(cmax)
    nonzero = delta > 1e-6
    safe_delta = np.where(nonzero, delta, 1.0)

    mask_r = nonzero & (cmax == r)
    mask_g = nonzero & (cmax == g) & (~mask_r)
    mask_b = nonzero & (~mask_r) & (~mask_g)

    h[mask_r] = ((g[mask_r] - b[mask_r]) / safe_delta[mask_r]) % 6.0
    h[mask_g] = (b[mask_g] - r[mask_g]) / safe_delta[mask_g] + 2.0
    h[mask_b] = (r[mask_b] - g[mask_b]) / safe_delta[mask_b] + 4.0
    h = (h / 6.0) % 1.0

    return h, s, v


def _rgb_to_opponent_lab(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast approximate opponent/Lab channels from RGB [0, 1]:
    - L: luminance [0, 1]
    - A: red-green opponent [-1, 1]
    - B_opp: yellow-blue opponent [-1, 1]
    """
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    L = 0.299 * r + 0.587 * g + 0.114 * b
    A = r - g
    B_opp = 0.5 * (r + g) - b
    return L, A, B_opp


def extract_leaf_mask(
    rgb: np.ndarray,
    min_area_frac: float = 0.10,
    max_area_frac: float = 0.95,
) -> Tuple[np.ndarray, bool]:
    """
    Extracts a clean binary foreground leaf mask from a uniform-background
    laboratory image (PlantVillage).

    Args:
        rgb: Float32 RGB array of shape (H, W, 3) in [0, 1].
        min_area_frac: Minimum valid foreground fraction (fallback below this).
        max_area_frac: Maximum valid foreground fraction (fallback above this).

    Returns:
        mask: Boolean array of shape (H, W).
        is_valid: False if area falls outside [min_area_frac, max_area_frac].
    """
    h_img, w_img = rgb.shape[:2]
    hsv_h, hsv_s, hsv_v = _rgb_to_hsv_np(rgb)
    L, A, B_opp = _rgb_to_opponent_lab(rgb)

    # Estimate studio background statistics from outer border strip (6 px)
    pad = max(3, min(8, min(h_img, w_img) // 24))
    border_mask = np.zeros((h_img, w_img), dtype=bool)
    border_mask[:pad, :] = True
    border_mask[-pad:, :] = True
    border_mask[:, :pad] = True
    border_mask[:, -pad:] = True

    bg_L = float(np.median(L[border_mask]))
    bg_A = float(np.median(A[border_mask]))
    bg_B = float(np.median(B_opp[border_mask]))
    bg_S = float(np.median(hsv_s[border_mask]))

    chroma_dist = np.sqrt((A - bg_A) ** 2 + (B_opp - bg_B) ** 2)
    lab_dist = np.sqrt(0.30 * (L - bg_L) ** 2 + (A - bg_A) ** 2 + (B_opp - bg_B) ** 2)

    # Plant tissue hue band: brown/orange/yellow/green ([0.0, 0.48]) or reddish stem (>= 0.94)
    plant_hue = (hsv_h <= 0.48) | (hsv_h >= 0.94)
    # Exclude clearly blue/violet studio cards
    non_blue_cast = ~((hsv_h > 0.50) & (hsv_h < 0.88) & (hsv_s > 0.08))

    # 1. Saturated plant hues (captures healthy green, chlorotic yellow, rust, brown lesions)
    fg_saturated = plant_hue & (hsv_s > max(0.14, bg_S + 0.05)) & (hsv_v > 0.05)

    # 2. Chromatic contrast against studio backdrop (handles pale green / subtle gray-green)
    fg_chroma = (chroma_dist > 0.085) & (hsv_s > 0.08) & non_blue_cast

    # 3. Dark interior leaf / necrotic spots distinct from bright background (avoid neutral shadow)
    fg_dark_leaf = (
        (bg_L > 0.42)
        & (lab_dist > 0.30)
        & (hsv_v < 0.45)
        & (hsv_s > 0.07)
        & non_blue_cast
    )

    raw_mask = fg_saturated | fg_chroma | fg_dark_leaf

    # Suppress subtle uniform-background shadow border artifacts
    neutral_shadow = (hsv_s < 0.10) & (chroma_dist < 0.055) & (hsv_v > 0.12)
    raw_mask = raw_mask & (~neutral_shadow)

    # Morphological cleanup: opening removes background specks, closing bridges lesion gaps
    struct_3 = np.ones((3, 3), dtype=bool)
    struct_5 = np.ones((5, 5), dtype=bool)
    mask = ndimage.binary_opening(raw_mask, structure=struct_3, iterations=1)
    mask = ndimage.binary_closing(mask, structure=struct_5, iterations=2)

    # Keep significant connected components (handles compound tomato/potato leaflets)
    labeled, num_features = ndimage.label(mask)
    if num_features == 0:
        return np.zeros((h_img, w_img), dtype=bool), False

    comp_sizes = np.bincount(labeled.ravel())[1:]  # exclude label 0
    max_size = int(comp_sizes.max())
    min_keep = max(int(0.015 * h_img * w_img), int(0.08 * max_size))
    keep_labels = np.where(comp_sizes >= min_keep)[0] + 1
    mask = np.isin(labeled, keep_labels)

    # Fill enclosed holes (e.g. pale/necrotic interior spots)
    mask = ndimage.binary_fill_holes(mask)

    area_frac = float(mask.mean())
    is_valid = (area_frac >= min_area_frac) and (area_frac <= max_area_frac)
    return mask, is_valid


def _smooth_noise_2d(
    height: int,
    width: int,
    grid_h: int,
    grid_w: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generates smooth [0, 1] 2D Perlin-like noise via bilinear upsampling."""
    low_res = rng.random((grid_h, grid_w), dtype=np.float32)
    pil_low = Image.fromarray((low_res * 255.0).astype(np.uint8), mode="L")
    pil_high = pil_low.resize((width, height), resample=Image.BILINEAR)
    return np.asarray(pil_high, dtype=np.float32) / 255.0


def synthesize_agricultural_background(
    height: int,
    width: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Procedurally generates a realistic outdoor agricultural field background
    (soil/mulch textures + out-of-focus foliage bokeh + directional sun/shadow).

    Returns:
        Float32 RGB array of shape (H, W, 3) in [0, 1].
    """
    # 1. Multi-scale noise field for soil/mulch/foliage ground texture
    n_coarse = _smooth_noise_2d(height, width, 6, 6, rng)
    n_mid = _smooth_noise_2d(height, width, 18, 18, rng)
    n_fine = _smooth_noise_2d(height, width, 48, 48, rng)
    n_grain = rng.normal(0.0, 0.06, size=(height, width)).astype(np.float32)

    texture = np.clip(0.45 * n_coarse + 0.35 * n_mid + 0.20 * n_fine + n_grain, 0.0, 1.0)

    # Select realistic field backdrop palette
    mode_p = float(rng.random())
    if mode_p < 0.45:
        # Dark loam soil / organic mulch palette
        dark_col = np.array([0.14, 0.10, 0.07], dtype=np.float32) + rng.uniform(-0.04, 0.05, 3).astype(np.float32)
        light_col = np.array([0.46, 0.36, 0.24], dtype=np.float32) + rng.uniform(-0.05, 0.08, 3).astype(np.float32)
    elif mode_p < 0.75:
        # Sunlit dry earth + field litter / straw
        dark_col = np.array([0.22, 0.17, 0.11], dtype=np.float32) + rng.uniform(-0.04, 0.05, 3).astype(np.float32)
        light_col = np.array([0.62, 0.54, 0.36], dtype=np.float32) + rng.uniform(-0.06, 0.06, 3).astype(np.float32)
    else:
        # Muted out-of-focus agricultural canopy & earth mix
        dark_col = np.array([0.11, 0.18, 0.08], dtype=np.float32) + rng.uniform(-0.03, 0.05, 3).astype(np.float32)
        light_col = np.array([0.38, 0.45, 0.22], dtype=np.float32) + rng.uniform(-0.05, 0.07, 3).astype(np.float32)

    dark_col = np.clip(dark_col, 0.03, 0.85)
    light_col = np.clip(light_col, 0.10, 0.92)
    bg = dark_col[None, None, :] * (1.0 - texture[..., None]) + light_col[None, None, :] * texture[..., None]

    # 2. Out-of-focus green/yellow foliage bokeh blobs (operated at 1/2 res for speed)
    bh, bw = max(32, height // 2), max(32, width // 2)
    bokeh_layer = np.zeros((bh, bw, 3), dtype=np.float32)
    bokeh_alpha = np.zeros((bh, bw), dtype=np.float32)

    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    num_blobs = int(rng.integers(8, 18))

    foliage_colors = [
        np.array([0.16, 0.34, 0.10], dtype=np.float32),  # deep foliage green
        np.array([0.28, 0.44, 0.14], dtype=np.float32),  # mid leaf green
        np.array([0.48, 0.52, 0.16], dtype=np.float32),  # yellow-green sunlit leaf
        np.array([0.42, 0.34, 0.18], dtype=np.float32),  # dry brown/straw leaf
        np.array([0.62, 0.64, 0.42], dtype=np.float32),  # bright bokeh highlight
    ]

    for _ in range(num_blobs):
        cx = float(rng.uniform(-0.1 * bw, 1.1 * bw))
        cy = float(rng.uniform(-0.1 * bh, 1.1 * bh))
        rx = float(rng.uniform(0.10 * bw, 0.34 * bw))
        ry = float(rng.uniform(0.65, 1.45)) * rx
        dist2 = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2
        blob = np.exp(-1.8 * dist2)
        blob[dist2 > 2.5] = 0.0

        base_c = foliage_colors[int(rng.integers(0, len(foliage_colors)))]
        col = np.clip(base_c + rng.uniform(-0.07, 0.07, 3).astype(np.float32), 0.02, 0.95)
        w_blob = float(rng.uniform(0.25, 0.75)) * blob
        bokeh_layer += w_blob[..., None] * col[None, None, :]
        bokeh_alpha += w_blob

    bokeh_alpha_clipped = np.clip(bokeh_alpha, 0.0, 0.85)
    bokeh_rgb_low = np.where(
        bokeh_alpha[..., None] > 1e-4,
        bokeh_layer / np.maximum(bokeh_alpha[..., None], 1e-4),
        0.0,
    )
    # Soften bokeh layer
    bokeh_pil = Image.fromarray((np.clip(bokeh_rgb_low, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
        (width, height), resample=Image.BILINEAR
    )
    alpha_pil = Image.fromarray((bokeh_alpha_clipped * 255.0).astype(np.uint8), mode="L").resize(
        (width, height), resample=Image.BILINEAR
    )
    bokeh_rgb = np.asarray(bokeh_pil, dtype=np.float32) / 255.0
    alpha_full = (np.asarray(alpha_pil, dtype=np.float32) / 255.0)[..., None]
    bg = alpha_full * bokeh_rgb + (1.0 - alpha_full) * bg

    # 3. Mulch / soil dark speckles on exposed soil areas
    if mode_p < 0.75:
        speckles = rng.random((height, width)) < 0.04
        speckle_shade = rng.uniform(0.45, 0.75, size=(height, width, 1)).astype(np.float32)
        bg = np.where(speckles[..., None], bg * speckle_shade, bg)

    # 4. Directional sunlight / shadow illumination gradient
    gy, gx = np.mgrid[0:height, 0:width].astype(np.float32)
    gx_norm = (gx / max(width - 1, 1)) - 0.5
    gy_norm = (gy / max(height - 1, 1)) - 0.5
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    proj = np.cos(theta) * gx_norm + np.sin(theta) * gy_norm
    grad_strength = float(rng.uniform(0.20, 0.45))
    illum = 1.0 + grad_strength * proj

    # Optional dappled shadow band
    if rng.random() < 0.6:
        band_center = float(rng.uniform(-0.35, 0.35))
        band_width = float(rng.uniform(0.15, 0.35))
        shadow_dip = float(rng.uniform(0.18, 0.38))
        illum -= shadow_dip * np.exp(-((proj - band_center) / band_width) ** 2)

    bg = bg * np.clip(illum[..., None], 0.45, 1.35)
    return np.clip(bg, 0.0, 1.0).astype(np.float32)


def _apply_scale_and_offset(
    rgb: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    scale_range: Tuple[float, float] = (0.65, 1.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly rescales and shifts the segmented leaf within the frame to break center bias."""
    h, w = rgb.shape[:2]
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    if scale > 0.97:
        return rgb, mask

    new_h = max(16, int(round(h * scale)))
    new_w = max(16, int(round(w * scale)))

    pil_img = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
        (new_w, new_h), resample=Image.BILINEAR
    )
    pil_mask = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize(
        (new_w, new_h), resample=Image.NEAREST
    )

    canvas_img = np.zeros_like(rgb)
    canvas_mask = np.zeros_like(mask, dtype=bool)

    max_y = max(0, h - new_h)
    max_x = max(0, w - new_w)
    top = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
    left = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0

    canvas_img[top:top + new_h, left:left + new_w] = np.asarray(pil_img, dtype=np.float32) / 255.0
    canvas_mask[top:top + new_h, left:left + new_w] = np.asarray(pil_mask) > 127
    return canvas_img, canvas_mask


class SyntheticBackgroundReplacement:
    """
    Offline torchvision-compatible transform that segments PlantVillage leaves
    from uniform studio backgrounds and composites them onto procedural
    agricultural field scenes with photometric & scale jitter.

    Args:
        p: Probability of applying synthetic background replacement.
        scale_crop_range: Random crop/scale fraction [min_scale, max_scale] (0.5-1.0).
        leaf_scale_range: Scale jitter for placing segmented leaf on field background.
        blur_prob: Probability of applying mild Gaussian blur.
        seed: Optional fixed seed for deterministic previews/testing.
    """

    def __init__(
        self,
        p: float = 0.90,
        scale_crop_range: Tuple[float, float] = (0.5, 1.0),
        leaf_scale_range: Tuple[float, float] = (0.65, 1.0),
        blur_prob: float = 0.35,
        seed: Optional[int] = None,
    ):
        self.p = p
        self.scale_crop_range = scale_crop_range
        self.leaf_scale_range = leaf_scale_range
        self.blur_prob = blur_prob
        self._fixed_rng = np.random.default_rng(seed) if seed is not None else None
        self.last_mask_valid: Optional[bool] = None
        self.last_mask: Optional[np.ndarray] = None

    def _get_rng(self) -> np.random.Generator:
        if self._fixed_rng is not None:
            return self._fixed_rng
        return np.random.default_rng(random.randint(0, 2**31 - 1))

    def _random_crop_and_resize(
        self,
        img: Image.Image,
        rng: np.random.Generator,
    ) -> Image.Image:
        """Applies random scale crop in scale_crop_range and resizes back to original size."""
        w, h = img.size
        scale = float(rng.uniform(self.scale_crop_range[0], self.scale_crop_range[1]))
        if scale >= 0.98:
            return img

        aspect = float(rng.uniform(0.88, 1.14))
        target_area = w * h * scale
        crop_w = int(round(np.sqrt(target_area * aspect)))
        crop_h = int(round(np.sqrt(target_area / aspect)))
        crop_w = max(16, min(w, crop_w))
        crop_h = max(16, min(h, crop_h))

        left = int(rng.integers(0, max(1, w - crop_w + 1)))
        top = int(rng.integers(0, max(1, h - crop_h + 1)))
        cropped = img.crop((left, top, left + crop_w, top + crop_h))
        return cropped.resize((w, h), resample=Image.BILINEAR)

    def _apply_photometric_jitter(
        self,
        img: Image.Image,
        rng: np.random.Generator,
    ) -> Image.Image:
        """Applies random brightness, contrast, saturation/color jitter, and mild blur."""
        img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.75, 1.25)))
        img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(0.80, 1.25)))
        img = ImageEnhance.Color(img).enhance(float(rng.uniform(0.80, 1.25)))
        if float(rng.random()) < self.blur_prob:
            radius = float(rng.uniform(0.3, 1.1))
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))
        return img

    def __call__(self, img: Image.Image) -> Image.Image:
        if not isinstance(img, Image.Image):
            raise TypeError(f"Expected PIL.Image.Image, got {type(img)}")

        img_rgb = img.convert("RGB")
        rng = self._get_rng()

        if self.p <= 0.0 or float(rng.random()) >= self.p:
            self.last_mask_valid = None
            self.last_mask = None
            return img_rgb

        # Operate at <= 320px max dimension for fast CPU worker throughput
        orig_w, orig_h = img_rgb.size
        work_img = img_rgb
        if max(orig_w, orig_h) > 320:
            scale_down = 320.0 / float(max(orig_w, orig_h))
            work_img = img_rgb.resize(
                (max(32, int(orig_w * scale_down)), max(32, int(orig_h * scale_down))),
                resample=Image.BILINEAR,
            )

        rgb_np = np.asarray(work_img, dtype=np.float32) / 255.0
        h, w = rgb_np.shape[:2]

        mask, is_valid = extract_leaf_mask(rgb_np)
        self.last_mask_valid = is_valid
        self.last_mask = mask

        if not is_valid:
            # Safe fallback to original image when mask area is <10% or >95%
            return img_rgb

        # Random leaf scale/position jitter before compositing
        leaf_rgb, leaf_mask = _apply_scale_and_offset(
            rgb_np, mask, rng, scale_range=self.leaf_scale_range
        )
        # Re-verify foreground still has reasonable area after placement
        if float(leaf_mask.mean()) < 0.04:
            leaf_rgb, leaf_mask = rgb_np, mask

        # Synthesize agricultural field background
        bg_rgb = synthesize_agricultural_background(h, w, rng)

        # Light boundary feathering for natural edge integration
        alpha = ndimage.gaussian_filter(leaf_mask.astype(np.float32), sigma=1.15)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]

        # Mild per-channel leaf exposure matching to ambient scene light
        leaf_gain = float(rng.uniform(0.88, 1.12))
        leaf_adj = np.clip(leaf_rgb * leaf_gain, 0.0, 1.0)

        composite = alpha * leaf_adj + (1.0 - alpha) * bg_rgb

        # Subtle global sunlight gradient across leaf + background for scene coherence
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        proj = np.cos(theta) * (gx / max(w - 1, 1) - 0.5) + np.sin(theta) * (gy / max(h - 1, 1) - 0.5)
        scene_illum = 1.0 + float(rng.uniform(0.08, 0.22)) * proj
        composite = np.clip(composite * scene_illum[..., None], 0.0, 1.0)

        out_pil = Image.fromarray((composite * 255.0).astype(np.uint8), mode="RGB")

        # Photometric & scale jitter (0.5 - 1.0)
        out_pil = self._random_crop_and_resize(out_pil, rng)
        out_pil = self._apply_photometric_jitter(out_pil, rng)

        if out_pil.size != (orig_w, orig_h):
            out_pil = out_pil.resize((orig_w, orig_h), resample=Image.BILINEAR)
        return out_pil


def generate_synthetic_bg_preview(
    pv_dir: Optional[str] = None,
    split_manifest: str = "data/dataset_splits.json",
    output_path: str = "experiments/aug_preview/synthetic_bg_samples.png",
    num_samples: int = 12,
    seed: int = 42,
) -> Path:
    """
    Generates a 4x3 visual verification grid of 12 augmented training images
    (each cell showing Original + Leaf Mask Contour alongside Synthetic Composite)
    and saves it to output_path.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    sample_pairs: List[Tuple[Image.Image, str]] = []
    rng_py = random.Random(seed)

    # Attempt to sample 12 diverse classes from PlantVillage training split
    if pv_dir:
        pv_root = Path(os.path.expandvars(os.path.expanduser(pv_dir)))
        manifest_file = Path(split_manifest)
        if pv_root.exists() and manifest_file.exists():
            with open(manifest_file, "r", encoding="utf-8") as f:
                splits = json.load(f)
            train_files = splits.get("train", [])
            by_folder = {}
            for rel in train_files:
                folder = Path(rel).parent.name
                by_folder.setdefault(folder, []).append(rel)

            folders = sorted(by_folder.keys())
            rng_py.shuffle(folders)
            chosen_rels = []
            idx = 0
            while len(chosen_rels) < num_samples and folders:
                folder = folders[idx % len(folders)]
                pool = by_folder[folder]
                pick = pool[rng_py.randrange(len(pool))]
                if pick not in chosen_rels:
                    chosen_rels.append(pick)
                idx += 1
                if idx > num_samples * 5:
                    break

            for rel in chosen_rels[:num_samples]:
                full_p = pv_root / rel
                if full_p.is_file():
                    img = Image.open(full_p).convert("RGB")
                    sample_pairs.append((img, Path(rel).parent.name))

    # Fallback: procedural synthetic studio leaf samples if PV_DIR is unavailable locally
    if not sample_pairs:
        np_rng = np.random.default_rng(seed)
        for i in range(num_samples):
            h, w = 256, 256
            bg_val = float(np_rng.uniform(0.55, 0.82))
            canvas = np.full((h, w, 3), bg_val, dtype=np.float32)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx, cy = w / 2.0, h / 2.0
            rx, ry = float(np_rng.uniform(48, 72)), float(np_rng.uniform(70, 96))
            angle = float(np_rng.uniform(-0.5, 0.5))
            xr = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
            yr = -(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)
            leaf_area = ((xr / rx) ** 2 + (yr / ry) ** 2) <= 1.0
            canvas[leaf_area] = np.array([0.18, 0.48, 0.14], dtype=np.float32)
            # Add synthetic brown lesion spot
            lesion = ((xr - 12) ** 2 + (yr + 15) ** 2) <= 18 ** 2
            canvas[leaf_area & lesion] = np.array([0.46, 0.30, 0.14], dtype=np.float32)
            sample_pairs.append((Image.fromarray((canvas * 255).astype(np.uint8)), f"synthetic_leaf_{i+1:02d}"))

    aug = SyntheticBackgroundReplacement(p=1.0, seed=seed)

    # 4x3 grid of 12 augmented samples (showing [Raw+Contour | Augmented] per slot)
    fig, axes = plt.subplots(4, 3, figsize=(15, 16))
    axes_flat = axes.ravel()

    for idx in range(num_samples):
        ax = axes_flat[idx]
        if idx < len(sample_pairs):
            raw_img, label = sample_pairs[idx]
            raw_256 = raw_img.resize((224, 224), resample=Image.BILINEAR)
            aug_img = aug(raw_256)

            raw_np = np.asarray(raw_256, dtype=np.float32) / 255.0
            mask, valid = extract_leaf_mask(raw_np)
            edge = mask ^ ndimage.binary_erosion(mask, iterations=2)
            raw_overlay = raw_np.copy()
            raw_overlay[edge] = [1.0, 0.2, 0.2]

            aug_np = np.asarray(aug_img, dtype=np.float32) / 255.0
            combined = np.concatenate([raw_overlay, aug_np], axis=1)

            ax.imshow(combined)
            mask_pct = float(mask.mean()) * 100.0
            status = f"{mask_pct:.0f}% leaf" if valid else f"fallback ({mask_pct:.0f}%)"
            short_lbl = label[:28]
            ax.set_title(f"{short_lbl}\n[Raw+Mask ({status}) | Field Composite]", fontsize=8.5)
        ax.axis("off")

    fig.suptitle(
        "Synthetic Agricultural Background Replacement Preview (4x3 Grid: 12 Training Samples)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(out_file, dpi=220)
    plt.close(fig)
    print(f"[INFO] Saved 4x3 synthetic background preview grid to {out_file}")
    return out_file


def main():
    parser = argparse.ArgumentParser(
        description="Preview and verify offline SyntheticBackgroundReplacement."
    )
    parser.add_argument("--pv_dir", "--pv-dir", type=str, default="data/PlantVillage", help="PlantVillage directory")
    parser.add_argument("--split_manifest", "--split-manifest", type=str, default="data/dataset_splits.json", help="PlantVillage split manifest")
    parser.add_argument("--output", type=str, default="experiments/aug_preview/synthetic_bg_samples.png", help="Preview PNG output path")
    parser.add_argument("--preview_augs", "--preview-augs", action="store_true", help="Generate 4x3 preview grid")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    generate_synthetic_bg_preview(
        pv_dir=args.pv_dir,
        split_manifest=args.split_manifest,
        output_path=args.output,
        num_samples=12,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
