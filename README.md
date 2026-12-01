# 🐦🚁 Birds vs Drones: Detection & Classification

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-MobileNetV2-FF6F00?logo=tensorflow&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

A computer-vision system that tells **birds** apart from **drones** in images, videos and live webcam streams. It is relevant to airspace security, airport bird-strike prevention and wildlife monitoring.

## Approach

A **two-stage pipeline**:

```
frame ─► YOLOv8n (COCO) ─► candidate flying objects (bird / airplane / kite …) ─► crop + letterbox 224×224
                                                                                   │
                                             MobileNetV2 transfer-learning classifier ◄┘ ─► Bird / Drone + confidence
            (fallback: if YOLO finds nothing, classify the whole frame)
```

1. **Localization:** a pre-trained YOLOv8n proposes boxes for flying-object classes.
2. **Classification:** each crop is classified by a **MobileNetV2** model fine-tuned on the drone-vs-bird dataset. Low-confidence predictions are marked *Uncertain*.

## Models & results

Dataset: Kaggle **"Drone vs Bird"** image dataset (`/kaggle/input/drone-vs-bird`).

| Notebook | Model | Reported result (saved output) |
|---|---|---|
| [`mobilenetv2_transfer_learning.ipynb`](notebooks/mobilenetv2_transfer_learning.ipynb) | ImageNet MobileNetV2 backbone + custom head, data augmentation | **Validation accuracy 0.923**, val loss 0.222 |
| [`custom_cnn_baseline.ipynb`](notebooks/custom_cnn_baseline.ipynb) | CNN trained from scratch (baseline) | train acc ≈ 0.91, **val acc ≈ 0.75** after 25 epochs (overfits) |

Transfer learning beats the from-scratch CNN by roughly 17 points of validation accuracy, which is why the app uses MobileNetV2.

<p align="center">
  <img src="assets/dataset_samples.png" width="45%" alt="Dataset samples"/>
  <img src="assets/mobilenetv2_training_curves.png" width="53%" alt="MobileNetV2 training curves"/>
</p>
<p align="center"><sub>Left: dataset samples. Right: MobileNetV2 training and validation accuracy and loss (from the notebook output).</sub></p>

## Streamlit app

Three modes: **image upload**, **video file** (with frame skipping) and **real-time webcam**. Sidebar controls set the YOLO confidence, the classifier threshold, flying-object filtering and the whole-image fallback.

```bash
git clone https://github.com/ahmedashrafabdeltawab/birds-vs-drones-detection.git
cd birds-vs-drones-detection
pip install -r requirements.txt
streamlit run app.py
```

On first run the app downloads the trained classifier (`birds_vs_drones_mobilenetv2.h5`, ~300 MB) from the [v1.0 release](https://github.com/ahmedashrafabdeltawab/birds-vs-drones-detection/releases/tag/v1.0). YOLOv8n weights are fetched automatically by Ultralytics.

## Project structure

```
├── app.py                                  # Streamlit detection app (image / video / webcam)
├── notebooks/
│   ├── mobilenetv2_transfer_learning.ipynb # main model
│   └── custom_cnn_baseline.ipynb           # from-scratch baseline
├── models/                                 # downloaded weights (git-ignored)
└── requirements.txt
```

## Future improvements

- Fine-tune YOLO directly on bird/drone boxes (single-stage detector)
- Report precision/recall per class and a confusion matrix on a held-out test set
- Export to TFLite / ONNX for edge devices

## Authors

**Ahmed Ashraf AbdelTawab** (with **Nouran Mahmoud** on the MobileNetV2 notebook)
[LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299)

MIT License.
