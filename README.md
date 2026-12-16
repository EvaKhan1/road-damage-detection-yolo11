# Road Damage Detection Using YOLO11

Automatic detection, classification and severity estimation of road damage on **Indian roads**, using the RDD2022 India dataset.

Given a road photo, the system decides whether the road is **damaged or not**. If it is damaged, it shows **where** the damage is, **what type** it is (linear crack, alligator crack or pothole), and **how severe** it is.

> M.Tech (Data Science) project, Department of Computer Engineering, Jamia Millia Islamia, New Delhi
> Supervisor: Dr. Sarfaraz Masood

---

## Pipeline

![Pipeline](images/pipeline.png)

1. **Road-ROI extraction**: SegFormer-B2 (Cityscapes) segments road, sidewalk and terrain. Everything else is greyed out (value 114) and the sky is cropped.
2. **Enhancement**: CLAHE on the L channel of LAB (clip 2.0, 8×8 tiles), followed by mild unsharp masking.
3. **Damaged / not-damaged decision**: a YOLO11m-cls classifier and a YOLO11m detector are fused:
   `S = 0.5 × p_classifier + 0.5 × max_box_confidence`, and the image is **damaged if S ≥ 0.425**. The weights and threshold were tuned on the validation set only.
4. **Localisation**: YOLO11m draws boxes for 3 classes (linear crack, alligator crack, pothole).
5. **Severity**: computed from the damaged area as a percentage of the image. Low < 5%, Medium 5–15%, High > 15%.

If the road is not damaged, the pipeline stops and outputs **ROAD OK**.

---

## Dataset

- **RDD2022 – India subset** (Arya et al., CRDDC 2022): 6,188 images (5,252 train / 446 val / 490 test).
- Classes D00 + D10 were merged into **Linear Crack**, D20 → **Alligator Crack**, D40 → **Pothole**. This reduced the class imbalance from 49:1 to 1.9:1.
- Detector training set: all 2,201 damaged images + 220 background images (≈9%).
- **RDD2022 – China_MotorBike** (1,977 images, 80/10/10 split) was used for comparison with the base paper.

The dataset is **not included** in this repository. Download it from
[RDD2022 on Figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547).

---

## Results

### Damaged / not-damaged decision (India test set, 490 images)

| Method | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Detector only (YOLO11m) | 80.8% | – | – | – |
| Classifier only (YOLO11m-cls) | 84.5% | – | – | – |
| Re-implemented classifiers (ResNet-18, MobileNetV2, EfficientNet-B0, ConvNeXt-Tiny) | 84.7 – 85.7% | – | – | – |
| **Fused system (ours)** | **86.9%** | **0.909** | **0.783** | **0.842** |

### Detection (India)

| Model | mAP50 | mAP50-95 |
|---|---|---|
| Baseline YOLO11s (original images) | 0.265 | 0.108 |
| **Ours: YOLO11m + ROI + CLAHE (test)** | **0.393** | **0.184** |

Class-wise AP50 (test): Alligator Crack 0.531 · Pothole 0.364 · Linear Crack 0.283

### Same pipeline on RDD2022 China_MotorBike (test, 199 images)

| Setting | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| With road ROI | 0.923 | 0.877 | 0.916 | 0.603 |
| Without road ROI | 0.944 | 0.854 | **0.937** | 0.615 |
| BSW-YOLO (base paper, Wang et al. 2026) | – | – | 0.905 | – |

Class-wise AP50 on China (without ROI): Linear 0.913 · Alligator 0.946 · Pothole 0.952

**Key finding:** On the Chinese subset, the same pipeline reaches 91.6–93.7% mAP50, which matches or beats the base paper. This shows that the lower Indian numbers come from the harder Indian images (wide street scenes, clutter, few labels), not from the method.

---

## Sample outputs

| Damaged | Not damaged |
|---|---|
| ![Detection](images/detection_1.jpg) | ![Road OK](images/road_ok.jpg) |

---

## Repository structure

```
road-damage-detection-yolo11/
├── 01_india_detection_yolo11.ipynb   # ROI pre-processing + YOLO11m detector
├── 02_damage_classifier.ipynb        # YOLO11m-cls, fusion and comparison
├── 03_china_experiment.ipynb         # China_MotorBike comparison
├── images/                           # figures used in this README
└── README.md
```

---

## How to run

1. Open the notebooks on **Kaggle** (GPU T4 recommended).
2. Add the RDD2022 dataset as a Kaggle input.
3. Run all cells in order.

Main libraries: `ultralytics` (YOLO11), `transformers` (SegFormer), `opencv-python`, `torch`.

```bash
pip install ultralytics transformers opencv-python
```

---

## Training settings

| | Detector | Classifier |
|---|---|---|
| Model | YOLO11m (COCO pre-trained) | YOLO11m-cls (ImageNet pre-trained) |
| Image size | 800 | 512 |
| Epochs | 50 | 30 (early stop, best at 13) |
| Batch | 16 | 32 |
| Optimiser | AdamW, lr 0.001, cosine | AdamW, lr 0.0005 |
| Augmentation | flip 0.5, scale 0.5, translate 0.1, mosaic, mixup 0.1, HSV | default |
| GPU | Tesla T4 (~1.65 h) | Tesla T4 |

---

## Limitations

- Road markings and zebra crossings are sometimes detected as cracks.
- Very thin, faint cracks can be missed.
- Severity is based on box area, not on crack width or depth.

## Future work

- Add attention modules / Wise-IoU loss to YOLO11
- Pre-train on other RDD2022 countries
- Higher resolution (1024 px) and sliced inference
- Web demo with video and GPS tagging

---

## Author

**Eva Khan**
M.Tech Data Science, Jamia Millia Islamia, New Delhi

## Acknowledgements

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- [SegFormer (NVIDIA)](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024)
- RDD2022 dataset by Arya et al.

## License

MIT
