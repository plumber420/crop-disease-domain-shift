# Master Experimental Results Summary

## 1. Cross-Domain & Field Adaptation Benchmark

| Experiment | Arch | Regime | PV Acc | PV F1 | PD Acc (N) | PD Macro F1 | F1 Retention | PD TTA Acc | PD TTA F1 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet50_baseline` | `resnet50` | Zero-Shot (Lab -> Field) | 99.86% | 99.86% | 35.29% (119) | **26.24%** | 26.28% | 35.29% | 26.07% |
| `resnet50_cutmix_mixup` | `resnet50` | Zero-Shot + CutMix/MixUp | 99.86% | 99.80% | 30.25% (119) | **22.40%** | 22.44% | 29.41% | 21.86% |
| `swin_t_baseline` | `swin_t` | Zero-Shot (Lab -> Field) | 99.72% | 99.66% | 33.61% (119) | **24.45%** | 24.54% | 34.45% | 25.03% |
| `swin_t_cutmix_mixup` | `swin_t` | Zero-Shot + CutMix/MixUp | 99.65% | 99.67% | 32.77% (119) | **26.01%** | 26.09% | 32.77% | 25.47% |
| `swin_t_bg_aug_cutmix` | `swin_t` | BG-Aug Zero-Shot (Lab+BG -> Field) | 99.79% | 99.78% | 36.97% (119) | **26.48%** | 26.54% | 36.13% | 25.99% |
| `resnet50_field_only` | `resnet50` | Field-Only (Field -> Field) | 40.45% | 30.16% | 56.30% (119) | **55.92%** | 185.39% | 57.14% | 57.38% |
| `swin_t_field_only` | `swin_t` | Field-Only (Field -> Field) | 39.33% | 33.81% | 57.98% (119) | **58.18%** | 172.07% | 59.66% | 59.99% |
| `swin_t_lab_to_field_ft` | `swin_t` | Fine-Tuned (Lab -> Field FT) | 98.82% | 98.69% | 52.10% (119) | **42.72%** | 43.29% | 52.10% | 43.81% |

## 2. Grad-CAM Shortcut Learning Quantitative Summary

| Experiment | PV Center Focus | PV Border Ratio | PV Focal Conc | PV Entropy | PD Center Focus | PD Border Ratio | PD Focal Conc | PD Entropy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet50_baseline` | 76.01% | 23.99% | 28.66% | 0.956 | 70.67% | 29.33% | 34.07% | 0.948 |
| `resnet50_cutmix_mixup` | 83.09% | 16.91% | 35.52% | 0.945 | 83.13% | 16.87% | 39.27% | 0.939 |
| `swin_t_baseline` | 65.18% | 34.82% | 18.54% | 0.980 | 61.45% | 38.55% | 23.11% | 0.974 |
| `swin_t_cutmix_mixup` | 85.93% | 14.07% | 32.63% | 0.939 | 79.48% | 20.52% | 33.87% | 0.942 |
| `swin_t_bg_aug_cutmix` | 88.63% | 11.37% | 33.90% | 0.934 | 79.34% | 20.66% | 36.62% | 0.934 |
| `resnet50_field_only` | 89.08% | 10.92% | 49.77% | 0.907 | 87.72% | 12.28% | 44.58% | 0.920 |
| `swin_t_field_only` | 65.01% | 34.99% | 23.29% | 0.972 | 67.67% | 32.33% | 22.85% | 0.972 |
| `swin_t_lab_to_field_ft` | 86.73% | 13.27% | 34.61% | 0.934 | 82.55% | 17.45% | 38.74% | 0.929 |

## 3. Per-Class PlantDoc F1 (%) Breakdown

| Canonical Class | Support | `resnet50_baseline` | `resnet50_cutmix_mixup` | `swin_t_baseline` | `swin_t_cutmix_mixup` | `swin_t_bg_aug_cutmix` | `resnet50_field_only` | `swin_t_field_only` | `swin_t_lab_to_field_ft` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bell_pepper_bacterial_spot` | 9 | 53.8% | 53.3% | 44.4% | 70.0% | 50.0% | 70.6% | 63.2% | 76.2% |
| `bell_pepper_healthy` | 8 | 70.0% | 41.2% | 51.6% | 60.0% | 59.3% | 88.9% | 80.0% | 73.7% |
| `potato_early_blight` | 14 | 42.1% | 22.2% | 33.3% | 35.3% | 31.6% | 41.4% | 22.2% | 30.0% |
| `potato_late_blight` | 8 | 18.2% | 0.0% | 0.0% | 20.0% | 12.5% | 31.6% | 30.8% | 32.0% |
| `tomato_bacterial_spot` | 9 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 31.6% | 50.0% | 0.0% |
| `tomato_early_blight` | 9 | 45.2% | 46.2% | 41.2% | 34.5% | 42.9% | 55.6% | 90.0% | 50.0% |
| `tomato_healthy` | 8 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 36.4% | 36.4% | 58.8% |
| `tomato_late_blight` | 10 | 25.0% | 23.5% | 27.8% | 23.1% | 40.0% | 52.6% | 69.6% | 47.6% |
| `tomato_leaf_mold` | 6 | 0.0% | 0.0% | 18.2% | 0.0% | 0.0% | 40.0% | 23.5% | 16.7% |
| `tomato_mosaic_virus` | 10 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 16.7% | 30.8% | 16.7% |
| `tomato_septoria_leaf_spot` | 12 | 41.4% | 57.1% | 59.3% | 38.1% | 44.4% | 71.4% | 66.7% | 71.0% |
| `tomato_spider_mites` | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| `tomato_yellow_leaf_curl_virus` | 15 | 45.5% | 47.6% | 42.1% | 57.1% | 63.6% | 90.3% | 93.3% | 82.8% |
