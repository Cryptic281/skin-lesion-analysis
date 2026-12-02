# Adaptive Multi-Stage Skin Lesion Analysis and Risk Assessment

**Morphology-aware deep learning for dermoscopic images**: U-Net segmentation → deep CNN ensemble + clinical ABCDE features → confidence-gated fusion → continuous 0–100 risk score, with Grad-CAM explanations and a Gradio demo.

**🔗 Live demo:** https://huggingface.co/spaces/Tycoon281/skin-lesion-analysis

> ⚠️ **Research prototype for a student project. Not a medical device and not a diagnosis.** Anyone with a skin concern should see a dermatologist.

![Demo screenshot](results/figures/demo_screenshot.png)

---

## Key results

All numbers are on a held-out **HAM10000 test set of 2,014 images**, using a **leak-free, lesion-level split**: every photo of the same lesion is in exactly one of train / val / test. All thresholds and weights were tuned on the validation split only.

| What | Result |
|---|---|
| Segmentation (U-Net) | **Dice 0.895, IoU 0.825** |
| 7-class classification (3-CNN ensemble) | **89.08% accuracy**, 76.98% balanced accuracy, 80.64% macro-F1 |
| Malignant vs benign risk score | **AUC 0.945**, sensitivity 0.849 / specificity 0.888 at risk ≥ 30 |
| Safety mode (melanoma-weighted) | **70.3% melanoma recall** at 88.53% accuracy |

> **Why not 95%+?** Many published HAM10000 results split *images* at random, so photos of the same lesion end up in both train and test. That leaks information and inflates accuracy. This project splits by `lesion_id`, which gives a lower but honest number.

---

## Pipeline

```mermaid
flowchart LR
    A[Dermoscopic image] --> B[Stage 1<br/>U-Net segmentation]
    A --> C[Stage 2a<br/>CNN ensemble<br/>ConvNeXt-T + EffNetV2-S + EffNet-B3]
    B --> D[Stage 2b<br/>ABCDE features<br/>24 handcrafted]
    C --> E[Stage 3<br/>Confidence-gated fusion]
    D --> E
    E --> F[Stage 4<br/>Risk score 0-100<br/>LOW / MODERATE / HIGH]
    D --> F
    C --> G[Grad-CAM]
```

| Stage | What it does | Notebook |
|---|---|---|
| 1 | U-Net (ResNet-34 encoder) trained on ISIC 2018 Task 1, then predicts a mask for every HAM10000 image | `01_segmentation_unet.ipynb` |
| 2a | Three CNN classifiers (7 HAM10000 classes) | `02_…`, `03_…`, `04_…` |
| 2b | ABCDE features from the predicted masks: asymmetry, border compactness, colour (6 dermoscopic reference colours in LAB), diameter | `05_abcde_features.ipynb` |
| 2c | 8-way flip/transpose test-time augmentation + weighted ensemble (weights tuned on val) | `06_tta_ensemble.ipynb` |
| 3 | If the ensemble is confident (top prob ≥ T), trust it. Otherwise use a logistic-regression model over CNN log-probs + ABCDE features. T is tuned on val with lesion-grouped CV | `07_confidence_gated_fusion.ipynb` |
| 4 | Risk = 100 × [0.8 × P(malignant) + 0.2 × ABCDE malignancy score], plus the Gradio demo (segmentation outline, class probabilities, Grad-CAM, ABCDE table) | `08_risk_score_and_demo.ipynb` |

---

## Detailed results

### Stage 2: classification (test set)

Training data: HAM10000 train split + **14,885 ISIC 2019 images** (BCN20000 / MSK; every HAM10000 copy removed, added to **train only**).

| Model | Accuracy | Balanced acc. | Macro-F1 | Melanoma recall |
|---|---|---|---|---|
| EfficientNet-B3 (HAM10000 only) | 85.20% | 65.11% | 69.73% | 55.9% |
| EfficientNetV2-S (+ISIC 2019) | 87.04% | 72.28% | 75.10% | 61.7% |
| ConvNeXt-Tiny (+ISIC 2019) | 87.93% | 76.69% | 79.70% | 64.0% |
| **Ensemble (0.5 / 0.2 / 0.3)** | **89.08%** | **76.98%** | **80.64%** | **66.2%** |

### Stage 3: operating modes (test set)

| Mode | Accuracy | Balanced acc. | Melanoma recall |
|---|---|---|---|
| Accuracy: CNN ensemble | **89.08%** | 76.98% | 66.2% |
| Confidence-gated fusion (T = 0.36, 1.1% routed to fusion) | 88.58% | 76.72% | 64.9% |
| Balanced: fusion model only (CNN + ABCDE) | 84.21% | **81.67%** | n/a |
| Safety: ensemble + metadata (age/sex/site) + melanoma weight 1.5 | 88.53% | 76.22% | **70.3%** |

Adding the ABCDE features lifts **balanced accuracy by +4.7 points**, which helps the rare classes, at some cost to overall accuracy.

### Stage 4: risk score (test set)

| Risk band | Images | Malignant cases | Malignant rate |
|---|---|---|---|
| LOW (< 30) | 1,501 | 59 | 3.9% |
| MODERATE (30–60) | 174 | 53 | 30.5% |
| HIGH (≥ 60) | 339 | 278 | 82.0% |

Risk weight ablation (test AUC): deep learning only 0.944 · **W = 0.8: 0.945** · ABCDE only 0.818.

### Ablations (tried, not used)

| Experiment | Test accuracy |
|---|---|
| ConvNeXt-Tiny, 25 epochs (instead of 15) | 86.89% |
| ConvNeXt-Small at 384 px | 86.59% |
| 4-model ensemble (+ ConvNeXt-Tiny 25 ep) | 88.83% |
| Class-prior correction for the ISIC 2019 class mix | no gain |

### Figures

| | |
|---|---|
| ![Segmentation](results/figures/segmentation_examples.png) | ![Confusion matrix](results/figures/confusion_gated_fusion.png) |
| ![Risk score](results/figures/risk_score_eval.png) | ![Gate threshold](results/figures/gate_threshold_curve.png) |

More in [`results/figures/`](results/figures). All numbers are collected in [`results/RESULTS.md`](results/RESULTS.md).

---

## How to run

The notebooks were written for **Kaggle** (GPU T4, Internet on) and read their inputs from `/kaggle/input`. Run them in order, using **Save & Run All (commit)**, and attach each earlier notebook's output as an input to the later ones:

1. `01_segmentation_unet`: inputs ISIC 2018 Task 1 + HAM10000 → `unet_best.pth`, `ham_masks/`
2. `02`, `03`, `04` classifiers: input HAM10000 (+ ISIC 2019 for 03/04) → `cnn_best.pth`, `splits.csv`
3. `05_abcde_features`: inputs HAM10000 + notebook 01 → `abcde_features.csv`
4. `06_tta_ensemble`: inputs 02–04 → `ensemble_tta_probs.csv`
5. `07_confidence_gated_fusion`: inputs 02, 05, 06 → `fusion_model.joblib`, `fusion_config.json`, `fused_predictions.csv`
6. `08_risk_score_and_demo`: inputs 01–04, 07 → risk evaluation. For a temporary demo on Kaggle, use **Run All in the editor** to get a `gradio.live` link. The permanent demo runs on [Hugging Face Spaces](https://huggingface.co/spaces/Tycoon281/skin-lesion-analysis).

`06_tta_ensemble` also loads a ConvNeXt-Tiny 25-epoch model that was only used for the ablation. The saved ensemble uses the three models above.

**Model weights are not stored in this repo.** The ConvNeXt checkpoint is about 111 MB, over GitHub's 100 MB file limit. They are the outputs of the Kaggle notebooks, and they are also in the [Hugging Face Space](https://huggingface.co/spaces/Tycoon281/skin-lesion-analysis/tree/main/models).

```bash
pip install -r requirements.txt
```

### Datasets
- [HAM10000](https://doi.org/10.7910/DVN/DBW86T) (Tschandl et al., 2018): 10,015 images, 7 classes
- [ISIC 2018 Task 1](https://challenge.isic-archive.com/data/#2018): lesion segmentation masks
- [ISIC 2019](https://challenge.isic-archive.com/data/#2019): extra training images (HAM10000 duplicates removed)

---

## Limitations

- **E (Evolution) is not computed.** It needs photos of the same lesion over time, which HAM10000 does not have.
- **Diameter is in pixels, not mm.** There is no scale calibration, so the classic "> 6 mm" rule cannot be applied.
- **ABCDE features come from predicted masks,** so segmentation errors carry through.
- **Melanoma recall is about 66–70%.** Melanoma vs benign nevus is still the hardest pair.
- **Evaluated on HAM10000 only.** Testing on outside data (e.g. PH2) is future work.

## References
- Tschandl P. et al., *The HAM10000 dataset*, Scientific Data, 2018
- Ronneberger O. et al., *U-Net*, MICCAI 2015
- Liu Z. et al., *A ConvNet for the 2020s* (ConvNeXt), CVPR 2022
- Tan M. & Le Q., *EfficientNetV2*, ICML 2021
- Nachbar F. et al., *The ABCD rule of dermatoscopy*, JAAD 1994
- Selvaraju R. et al., *Grad-CAM*, ICCV 2017

## Author
**Sai Naga Rajendra Ganji**, B.Tech CSE, Amrita Vishwa Vidyapeetham, Coimbatore · GitHub [@Cryptic281](https://github.com/Cryptic281)
