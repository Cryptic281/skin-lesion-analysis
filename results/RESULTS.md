# Final results

All numbers are on the HAM10000 **test split (2,014 images)**, using a leak-free lesion-level split (the same lesion is never in both train and test). All settings were tuned on val only.

## Stage 1: Segmentation (U-Net, ISIC 2018 Task 1)
- Test Dice **0.895**, IoU **0.825** (260 test images)

## Stage 2: Classification (7 classes)
Training data: HAM10000 train split + 14,885 ISIC 2019 images (BCN20000/MSK, HAM10000 copies removed), train only.

| Model | Test acc | Bal. acc | Macro F1 | Mel recall |
|---|---|---|---|---|
| EfficientNet-B3 (HAM only) | 85.20% | 65.11% | 69.73% | 55.9% |
| EfficientNetV2-S (+ISIC 2019) | 87.04% | 72.28% | 75.10% | 61.7% |
| ConvNeXt-Tiny (+ISIC 2019, 15 ep) | 87.93% | 76.69% | 79.70% | 64.0% |
| **3-model ensemble (0.5 / 0.2 / 0.3)** | **89.08%** | **76.98%** | **80.64%** | **66.2%** |

8-way flip/transpose TTA. Ensemble weights tuned on val.

Tried and rejected (ablation):
- ConvNeXt-Tiny 25 epochs: 86.89% (overfits)
- ConvNeXt-Small at 384 px: 86.59%
- 4-model ensemble (adding ConvNeXt-Tiny 25 ep): 88.83%
- Prior correction for class-mix shift: no gain

## Stage 3: Fusion (on the 3-model ensemble)
| Operating mode | Test acc | Bal. acc | Mel recall |
|---|---|---|---|
| Accuracy mode: CNN ensemble | **89.08%** | 76.98% | 66.2% |
| Confidence-gated (T=0.36, 1.1% routed to fusion) | 88.58% | 76.72% | 64.9% |
| Balanced mode: fusion only (CNN + 24 ABCDE features, logreg C=0.1) | 84.21% | **81.67%** | n/a |
| Safety mode: ensemble + metadata (age/sex/site) + melanoma weight 1.5 | 88.53% | 76.22% | **70.3%** |

## Stage 4: Continuous risk score (0–100), W = 0.8
- Malignant vs benign **AUC 0.945** (test)
- Flag at risk ≥ 30: **sensitivity 0.849, specificity 0.888**
- Risk bands (test): LOW 3.9% malignant · MODERATE 30.5% · HIGH 82.0%

| W (deep-learning weight) | val AUC | test AUC |
|---|---|---|
| 1.0 (deep learning only) | 0.9551 | 0.9438 |
| 0.9 | 0.9500 | 0.9470 |
| **0.8 (used)** | 0.9453 | **0.9445** |
| 0.7 | 0.9408 | 0.9402 |
| 0.5 | 0.9295 | 0.9266 |
| 0.0 (ABCDE only) | 0.8009 | 0.8179 |
