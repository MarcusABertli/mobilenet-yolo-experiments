# 🔬 MobileNet & YOLO — Computer Vision Experiments

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![MobileNetV2](https://img.shields.io/badge/MobileNetV2-4285F4?style=for-the-badge) ![YOLOv8](https://img.shields.io/badge/YOLOv8-111111?style=for-the-badge) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

A hands-on computer vision repository exploring image classification, transfer learning, and object detection using Python and PyTorch.

This repository documents my experiments with **MobileNetV2** and **YOLO**, focusing on understanding deep learning architectures, pretrained models, model inference, and practical computer vision workflows.

*Learning by building. Experimenting by implementing. Improving through evaluation.*

---

## 🚀 Experiments

### 1. MobileNetV2 — Transfer Learning

Exploring transfer learning using the pretrained MobileNetV2 architecture from PyTorch Torchvision.

**Implementation:**
- Loading MobileNetV2 with pretrained ImageNet weights.
- Understanding pretrained CNN architectures.
- Exploring feature extraction.
- Modifying the final classification layer for custom classes.
- Experimenting with freezing pretrained layers.
- Training and evaluating the modified model.

**Key concept:** Reusing knowledge learned from a large dataset to solve a new image classification task.

```python
from torchvision import models

model_ft = models.mobilenet_v2(weights='DEFAULT')
```

### 2. YOLO — Object Detection

Experimenting with YOLO (You Only Look Once) for object detection and understanding real-time computer vision pipelines.

**Implementation:**
- Exploring YOLO architecture.
- Detecting objects in images.
- Understanding bounding boxes and class predictions.
- Working with confidence scores.
- Visualizing detection results.

---

## 🛠️ Tech Stack

| Category | Technologies |
| :--- | :--- |
| Programming | Python |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Classification | MobileNetV2 |
| Object Detection | YOLO |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Environment | Jupyter Notebook, Google Colab |

---

## 📂 Repository Structure

```text
mobilenet-yolo-experiments/
├── classifier/
│   └── En_blsdv2.pth               # Fine-tuned MobileNetV2 classifier weights
├── detection/
│   ├── blsd8.pt                    # YOLOv8 object detection weights (Git LFS)
│   └── blsdseg8.pt                 # YOLOv8 segmentation weights (Git LFS)
├── Test/
│   ├── test/                       # Additional test images
│   └── ...                         # Sample leaf test images
├── Mobilenetv2_1.ipynb             # MobileNetV2 transfer learning & fine-tuning (BananaLSD)
├── Mobilenetv2_2.ipynb             # MobileNetV2 + YOLOv8 object detection pipeline
├── Mobilenetv2_3.ipynb             # Enhanced MobileNetV2 + YOLOv8 segmentation & heatmap visualization
├── .gitattributes                  # Git LFS tracking rules for .pt and .pth weights
├── .gitignore
├── requirements.txt
└── README.md
```

The structure may evolve as additional experiments are introduced.

> **Note:** The optional dataset archive (`bananalsd (optional) dataset.zip`) is excluded via `.gitignore` due to GitHub file size limits; the notebooks download datasets directly using `kagglehub` and `roboflow` (set `ROBOFLOW_API_KEY` in your environment before running the Roboflow cell in `Mobilenetv2_3.ipynb`).

---

## 🎯 Learning Objectives

- Understand CNN architectures and their applications.
- Explore transfer learning using pretrained models.
- Understand feature extraction and fine-tuning.
- Learn object detection fundamentals.
- Evaluate model predictions and performance.
- Build a foundation for practical computer vision applications.

---

## 📈 Future Experiments

- Compare MobileNetV2 with other lightweight CNN architectures.
- Experiment with feature extraction and fine-tuning.
- Explore different YOLO architectures.
- Experiment with image segmentation.
- Explore model optimization and ONNX deployment.
- Build real-time computer vision applications.
