<div align="center">

# 🫁 PneumoNet

<<<<<<< HEAD
###  Deep-Learning-Based Multi-Class Pneumonia Classification Using MobileNetV2 and Chest X-Ray Images
=======
### Multi-Class Pneumonia Detection from Chest X-Rays using Transfer Learning with MobileNetV2
>>>>>>> 8e4d3d22553bc506c26a64be1fd1de322f915926

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Evaluation-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<br/>

> **Automated detection of bacterial pneumonia, viral pneumonia, and normal lung conditions from pediatric chest X-ray images using MobileNetV2 transfer learning — achieving ~79% multi-class classification accuracy.**

<br/>

| 🧫 Bacterial Pneumonia | 🦠 Viral Pneumonia | ✅ Normal |
|:-:|:-:|:-:|
| High-density opacities, lobar consolidation | Diffuse bilateral interstitial patterns | Clear lung fields, no opacity |

</div>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Medical Significance](#medical-significance)
- [Features](#features)
- [Project Workflow](#project-workflow)
- [Dataset Information](#dataset-information)
- [Data Preprocessing](#data-preprocessing)
- [Data Augmentation](#data-augmentation)
- [Model Architecture](#model-architecture)
- [Why MobileNetV2 and Transfer Learning](#why-mobilenetv2-and-transfer-learning)
- [Training Pipeline](#training-pipeline)
- [Evaluation Metrics](#evaluation-metrics)
- [Results and Performance](#results-and-performance)
- [Visualizations](#visualizations)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Limitations and Challenges](#limitations-and-challenges)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

**PneumoNet** is a deep learning-based computer vision system designed for the automated classification of pediatric chest X-ray images into three clinically distinct categories:

- 🧫 **Bacterial Pneumonia** — bacterial infection causing lobar consolidation
- 🦠 **Viral Pneumonia** — viral infection causing diffuse bilateral interstitial patterns
- ✅ **Normal** — healthy lung condition with no radiographic abnormality

The system employs **transfer learning** with the pre-trained **MobileNetV2** architecture (pretrained on ImageNet) to leverage rich visual feature representations and adapt them efficiently to the domain of medical chest X-ray analysis. This approach significantly reduces training complexity and data requirements compared to training a convolutional neural network from scratch.

This project spans the full deep learning pipeline: dataset loading and class analysis, image preprocessing, data augmentation, model architecture design, multi-class training, comprehensive evaluation, and visualization of results — including misclassification analysis and heatmap-based attention visualization.

---

## Medical Significance

Pneumonia is one of the leading causes of child mortality worldwide. Accurate and early differentiation between bacterial and viral pneumonia is critical because:

| Factor | Bacterial Pneumonia | Viral Pneumonia |
|---|---|---|
| **Treatment** | Requires antibiotics | Antibiotics are ineffective |
| **Spread** | Localized consolidation | Diffuse bilateral patterns |
| **Urgency** | High — antibiotic resistance risk if mistreated | Moderate — supportive care |
| **Misdiagnosis risk** | Antibiotic overuse | Delayed antibiotic therapy |

Manual radiograph interpretation is time-consuming, requires specialist expertise, and is prone to inter-observer variability. An automated deep learning classification system can serve as a powerful decision-support tool for radiologists and clinicians, especially in resource-limited healthcare settings.

---

## Features

### 🔬 Classification
- Three-class chest X-ray classification: **NORMAL**, **BACTERIA**, **VIRUS**
- Filename-based multi-class label extraction from the raw Kaggle dataset structure
- Custom dataframe-based data generators for flexible dataset handling
- Categorical softmax output with per-class probability scoring

### 🏗️ Architecture
- Pre-trained **MobileNetV2** backbone (frozen during training)
- Custom classification head with `GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.5) → Dense(3, Softmax)`
- ImageNet weights for initialization; transfer learning for domain adaptation

### 📊 Evaluation
- Accuracy score, Precision, Recall, F1-score (class-wise and macro)
- Full classification report via `sklearn`
- Confusion matrix with seaborn heatmap
- Correct prediction visualization (6 sample images)
- Misclassification analysis (6 sample misclassified images)
- Gaussian blur–based attention heatmap overlay on X-ray images

### 🔄 Data Pipeline
- Image resizing to 224 × 224 pixels
- Pixel normalization to `[0, 1]` range
- Data augmentation: rotation, zoom, horizontal flip
- 80/20 train-validation split
- Separate test generator with shuffling disabled for reproducible evaluation

---

## Project Workflow

```mermaid
flowchart TD
    A([🗂️ Raw Chest X-ray Dataset]) --> B[Dataset Loading & Directory Analysis]
    B --> C[Class Distribution Analysis]
    C --> D[Multi-Class Label Extraction\nNORMAL · BACTERIA · VIRUS]
    D --> E[Image Preprocessing\n224×224 · Normalize 0–1]
    E --> F[Data Augmentation\nRotation · Zoom · Flip]
    F --> G[Dataframe-based Generators\nTrain · Validation · Test]
    G --> H[MobileNetV2 Backbone\nImageNet Weights · Frozen]
    H --> I[Custom Classification Head\nGAP → Dense 128 → Dropout → Softmax 3]
    I --> J[Model Training\nAdam · CategoricalCrossEntropy · 10 Epochs]
    J --> K[Performance Evaluation\nAccuracy · Precision · Recall · F1]
    K --> L[Confusion Matrix Analysis]
    L --> M[Visualization & Reporting\nCurves · Samples · Heatmap]
    M --> N([✅ Automated Pneumonia Classification System])
```

---

## Dataset Information

| Property | Details |
|---|---|
| **Source** | [Labeled Chest X-ray Images — Kaggle (tolgadincer)](https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images) |
| **Base Format** | Two top-level folders: `NORMAL` and `PNEUMONIA` |
| **Multi-class Extraction** | PNEUMONIA filenames prefixed with `BACTERIA` or `VIRUS` |
| **Final Classes** | `NORMAL`, `BACTERIA`, `VIRUS` |
| **Image Type** | Grayscale chest X-ray (JPEG) |
| **Split** | `train/` and `test/` directories |
| **Validation** | 20% of training data (validation_split=0.2) |
| **Input Resolution** | Variable originals — resized to 224 × 224 |

### Class Label Mapping

The raw dataset organizes images into two directories (`NORMAL` / `PNEUMONIA`). Multi-class labels are derived from filenames:

```
chest_xray/train/
├── NORMAL/
│   └── IM-0001-0001.jpeg          → Label: NORMAL
└── PNEUMONIA/
    ├── BACTERIA-1234-0001.jpeg    → Label: BACTERIA
    └── VIRUS-1234-0001.jpeg       → Label: VIRUS
```

### Class Imbalance

The dataset is **imbalanced**: BACTERIA images significantly outnumber both VIRUS and NORMAL samples. This imbalance poses a risk of biasing predictions toward the majority class and is a key challenge addressed in the model evaluation and analysis sections.

---

## Data Preprocessing

All images are preprocessed through a consistent pipeline before being fed into the neural network:

| Step | Details |
|---|---|
| **Resizing** | All images resized to `224 × 224` pixels (MobileNetV2 input requirement) |
| **Normalization** | Pixel values scaled from `[0, 255]` → `[0.0, 1.0]` via `rescale=1./255` |
| **Encoding** | Labels encoded as one-hot categorical vectors for three-class output |
| **Batch size** | `32` images per training step |
| **Shuffling** | Enabled for train/validation; **disabled** for test (to preserve evaluation order) |
| **Format** | Dataframe-based generators (`flow_from_dataframe`) for multi-class label control |

---

## Data Augmentation

Augmentation is applied **only to the training set** to artificially increase dataset diversity and reduce overfitting. The test set is only normalized — never augmented.

```python
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,      # Random rotations up to ±20°
    zoom_range=0.2,         # Random zoom up to 20%
    horizontal_flip=True,   # Random left-right mirror
    validation_split=0.2    # 80/20 train-validation split
)
```

| Augmentation Technique | Parameter | Purpose |
|---|---|---|
| **Rotation** | ±20° | Simulate patient positioning variation |
| **Zoom** | 20% | Handle scale differences in X-ray capture |
| **Horizontal Flip** | Enabled | Increase spatial invariance |
| **Pixel Normalization** | ÷255 | Stabilize gradient descent convergence |

> **No augmentation is applied to the test set** — only `rescale=1./255` normalization, ensuring unbiased evaluation.

---

## Model Architecture

The model follows a **transfer learning** paradigm: a frozen MobileNetV2 feature extractor feeds into a trainable custom classification head.

```mermaid
flowchart LR
    A["Input\n224×224×3"] --> B["MobileNetV2 Backbone\nImageNet Weights\ntrainable=False\n~2.3M params"]
    B --> C["GlobalAveragePooling2D\n1280-dim feature vector"]
    C --> D["Dense 128\nActivation: ReLU"]
    D --> E["Dropout 0.5\nRegularization"]
    E --> F["Dense 3\nActivation: Softmax"]
    F --> G["Output\nNORMAL · BACTERIA · VIRUS"]
```

### Layer-by-Layer Summary

| Layer | Output Shape | Parameters |
|---|---|---|
| `MobileNetV2` (frozen base) | `(None, 7, 7, 1280)` | ~2.26M (non-trainable) |
| `GlobalAveragePooling2D` | `(None, 1280)` | 0 |
| `Dense(128, activation='relu')` | `(None, 128)` | 163,968 |
| `Dropout(0.5)` | `(None, 128)` | 0 |
| `Dense(3, activation='softmax')` | `(None, 3)` | 387 |

### Compilation Configuration

```python
model.compile(
    optimizer='adam',                    # Adaptive Moment Estimation
    loss='categorical_crossentropy',     # Multi-class classification loss
    metrics=['accuracy']
)
```

---

## Why MobileNetV2 and Transfer Learning

### Transfer Learning

Training a deep convolutional neural network from scratch on medical imaging data is impractical for most research settings due to:

- **Limited labelled medical data** — annotated chest X-rays are scarce and expensive to obtain
- **Long training times** — deep CNNs require significant GPU compute hours
- **Overfitting risk** — small datasets relative to model capacity degrade generalization

**Transfer learning** solves this by reusing knowledge encoded in a network already trained on a massive dataset (ImageNet — 1.2 million images, 1000 classes). The network has already learned to detect low-level features (edges, textures, gradients) and mid-level features (shapes, patterns) that are directly transferable to the visual domain of chest X-rays.

### Why MobileNetV2 Specifically?

| Property | MobileNetV2 | Why it matters here |
|---|---|---|
| **Architecture** | Inverted residuals + linear bottlenecks | Efficient feature reuse |
| **Parameters** | ~3.4M total | Low memory footprint for Kaggle/Colab GPU |
| **FLOPs** | ~300M | Fast inference, suitable for clinical deployment |
| **Accuracy** | ~71.8% on ImageNet top-1 | Strong baseline features |
| **Input** | 224 × 224 × 3 | Matches chest X-ray preprocessing target |

MobileNetV2's lightweight architecture makes it ideal for medical imaging research where GPU memory is a constraint and inference speed matters for clinical application.

---

## Training Pipeline

```mermaid
sequenceDiagram
    participant D as Data Generator
    participant M as MobileNetV2 Base
    participant H as Classification Head
    participant L as Loss Function
    participant O as Adam Optimizer

    loop For each Epoch (1–10)
        D->>M: Augmented batch (32 × 224×224×3)
        M->>H: Feature maps (frozen weights)
        H->>L: Softmax predictions
        L->>O: Categorical CrossEntropy loss
        O->>H: Update head weights (base frozen)
    end
    H-->>D: Validation accuracy / loss logged
```

### Hyperparameter Configuration

| Hyperparameter | Value |
|---|---|
| **Image Size** | 224 × 224 |
| **Batch Size** | 32 |
| **Epochs** | 10 |
| **Optimizer** | Adam (default lr = 0.001) |
| **Loss Function** | Categorical CrossEntropy |
| **Validation Split** | 20% of training data |
| **Base Model Frozen** | Yes (`base_model.trainable = False`) |
| **Dropout Rate** | 0.5 |
| **Dense Units** | 128 |
| **Output Units** | 3 (BACTERIA, NORMAL, VIRUS) |

---

## Evaluation Metrics

The trained model is evaluated using the full suite of standard classification metrics:

### Accuracy

$$\text{Accuracy} = \frac{\text{True Positives} + \text{True Negatives}}{\text{Total Samples}}$$

### Precision (per class)

$$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}$$

### Recall (per class)

$$\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$$

### F1-Score (per class)

$$\text{F1}_c = 2 \cdot \frac{\text{Precision}_c \times \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

These are computed using `sklearn.metrics.classification_report` with `target_names=['BACTERIA', 'NORMAL', 'VIRUS']`.

---

## Results and Performance

### Overall Performance

| Metric | Score |
|---|---|
| **Test Accuracy** | ~79% |
| **Best-performing class** | BACTERIA (highest recall) |
| **Most challenging class** | VIRUS (lowest recall — visual overlap with BACTERIA) |

### Class-wise Observations

| Class | Performance | Notes |
|---|---|---|
| **BACTERIA** | ✅ High precision & recall | Distinct lobar patterns in X-rays |
| **NORMAL** | ✅ High precision & F1 | Clear visual distinction from infected cases |
| **VIRUS** | ⚠️ Lower recall | Radiographic similarity to bacterial patterns |

### Key Findings

- The MobileNetV2 transfer learning model achieved **~79% multi-class classification accuracy** on the test set.
- **Bacterial pneumonia** was detected with very high recall, making the model clinically viable for flagging likely bacterial infections.
- **Viral pneumonia** showed the highest misclassification rate, predominantly being confused with bacterial pneumonia — consistent with the known medical reality that bacterial and viral pneumonia share overlapping radiographic patterns.
- **Training and validation curves** demonstrated stable learning behavior with no evidence of catastrophic overfitting over 10 epochs.
- The **confusion matrix** revealed that most errors were inter-class (BACTERIA ↔ VIRUS), not NORMAL vs. PNEUMONIA, which is the more clinically critical boundary.

---

## Visualizations

The notebook generates the following visualizations:

### 1. Sample X-ray Images
Displays representative chest X-ray images from the NORMAL and PNEUMONIA categories side-by-side to illustrate visual differences.

### 2. Class Distribution Bar Chart
A seaborn bar plot showing the count of NORMAL vs. PNEUMONIA images in the training set, revealing the dataset imbalance.

### 3. Training & Validation Accuracy Curve
```
Accuracy
  |
1 |              ____________________
  |          __/
  |      ___/       ┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄  ← Val Accuracy
  |  ___/
  | /
  +-----------------------------------→ Epoch (1–10)
```
Plots `history.history['accuracy']` and `history.history['val_accuracy']` across all training epochs. Stable convergence indicates that the model generalized without severe overfitting.

### 4. Training & Validation Loss Curve
Plots `history.history['loss']` and `history.history['val_loss']` across all training epochs. Decreasing validation loss confirms that the model improved on unseen data.

### 5. Confusion Matrix Heatmap
A seaborn heatmap of the 3×3 confusion matrix, annotated with absolute counts:

```
              Predicted
              BACTERIA  NORMAL  VIRUS
Actual BACTERIA  [TP]    [FP]   [FP]
       NORMAL    [FN]    [TP]   [FP]
       VIRUS     [FN]    [FP]   [TP]
```

### 6. Correct Prediction Samples
A 2×3 grid of 6 randomly selected correctly classified X-ray images, each annotated with its true and predicted label.

### 7. Misclassification Analysis
A 2×3 grid of 6 randomly selected misclassified X-ray images with true vs. predicted labels, revealing where the model struggles.

### 8. Heatmap Attention Visualization
A Gaussian blur–based pixel intensity heatmap overlaid on a sample X-ray image using `cv2.COLORMAP_JET`, highlighting regions of prominence. While not a true Grad-CAM, this visualization enhances interpretability of the model's focus regions.

---

## Tech Stack

### Core Deep Learning

| Library | Version | Purpose |
|---|---|---|
| `TensorFlow` | 2.x | Model training, GPU acceleration |
| `Keras` (via TF) | 2.x | High-level model API, layers, generators |
| `MobileNetV2` | ImageNet pretrained | Transfer learning backbone |

### Data Processing

| Library | Purpose |
|---|---|
| `NumPy` | Numerical array operations |
| `Pandas` | DataFrame-based label management |
| `Pillow (PIL)` | Image loading and inspection |
| `OpenCV (cv2)` | Heatmap generation and image blending |

### Evaluation & Visualization

| Library | Purpose |
|---|---|
| `scikit-learn` | `classification_report`, `confusion_matrix`, `accuracy_score` |
| `Matplotlib` | Accuracy/loss curves, sample image grids |
| `Seaborn` | Confusion matrix heatmap, class distribution plots |

### Environment

| Tool | Details |
|---|---|
| **Platform** | Kaggle Notebook (GPU accelerator) |
| **GPU** | Kaggle-provided NVIDIA Tesla T4 / P100 |
| **Language** | Python 3.8+ |

---

## Project Structure

```
multi-class-pneumonia-mobilenetv2/
│
├── 📓 multi-class-pneumonia-using-mobilenetv2.ipynb   # Main Jupyter Notebook
│
├── 📁 chest_xray/                                      # Dataset root (Kaggle input)
│   ├── train/
│   │   ├── NORMAL/
│   │   │   └── IM-XXXX-XXXX.jpeg                      # Normal X-ray images
│   │   └── PNEUMONIA/
│   │       ├── BACTERIA-XXXX-XXXX.jpeg                # Bacterial pneumonia
│   │       └── VIRUS-XXXX-XXXX.jpeg                   # Viral pneumonia
│   └── test/
│       ├── NORMAL/
│       │   └── IM-XXXX-XXXX.jpeg
│       └── PNEUMONIA/
│           ├── BACTERIA-XXXX-XXXX.jpeg
│           └── VIRUS-XXXX-XXXX.jpeg
│
├── 📄 README.md                                        # Project documentation
└── 📄 LICENSE                                          # MIT License
```

### Notebook Section Breakdown

| Section | Description |
|---|---|
| `1. Project Objective` | Problem statement and goals |
| `2. Import Libraries` | All dependency imports |
| `3. Dataset Loading` | Directory verification, sample visualization, class distribution |
| `4. Image Preprocessing` | Resizing, normalization, augmentation, multi-class label extraction |
| `5. Model Implementation` | MobileNetV2 loading, classification head, compilation |
| `6. Evaluation Metrics` | Predictions, classification report, confusion matrix |
| `7. Visualization & Reporting` | Accuracy/loss curves, sample predictions, heatmap |
| `8. Conclusion` | Summary, key findings, limitations |

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip 21.0 or higher
- GPU recommended (NVIDIA CUDA-compatible) for training

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/multi-class-pneumonia-mobilenetv2.git
cd multi-class-pneumonia-mobilenetv2
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install tensorflow>=2.10.0
pip install numpy pandas matplotlib seaborn
pip install scikit-learn Pillow opencv-python
pip install jupyter notebook
```

### 4. Download the Dataset

Download the dataset from Kaggle and place it in the project root:

```bash
# Install Kaggle CLI
pip install kaggle

# Download dataset
kaggle datasets download -d tolgadincer/labeled-chest-xray-images
unzip labeled-chest-xray-images.zip -d chest_xray/
```

> **Note:** A Kaggle account and API key (`~/.kaggle/kaggle.json`) are required. See [Kaggle API documentation](https://www.kaggle.com/docs/api).

### `requirements.txt`

```
tensorflow>=2.10.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
Pillow>=8.3.0
opencv-python>=4.5.0
jupyterlab>=3.0.0
```

---

## Usage

### Running on Kaggle (Recommended)

1. Fork the notebook on Kaggle
2. Add the dataset: `tolgadincer/labeled-chest-xray-images`
3. Enable GPU Accelerator under **Settings → Accelerator → GPU**
4. Click **Run All**

### Running Locally

```bash
# Start Jupyter
jupyter notebook

# Open the notebook
# Navigate to: multi-class-pneumonia-using-mobilenetv2.ipynb
```

Update the `base_path` variable to point to your local dataset:

```python
# In Section 3 — Dataset Path Configuration
base_path = '/path/to/your/chest_xray'
```

### Key Configuration Variables

```python
IMAGE_SIZE = (224, 224)    # Input resolution for MobileNetV2
BATCH_SIZE = 32            # Training batch size
EPOCHS = 10                # Number of training epochs
VALIDATION_SPLIT = 0.2     # 80/20 train-validation split
```

---

## Limitations and Challenges

| Challenge | Description |
|---|---|
| **Class Imbalance** | Bacterial pneumonia images significantly outnumber viral and normal samples, potentially biasing the classifier |
| **Visual Overlap** | Bacterial and viral pneumonia share similar radiographic patterns, making them difficult to distinguish even for radiologists |
| **Small Dataset** | The dataset is relatively small for medical imaging AI, limiting achievable accuracy without transfer learning |
| **Limited Epochs** | Only 10 training epochs were used; fine-tuning the base model layers could improve performance |
| **No True Grad-CAM** | The Sequential model architecture restricted full Grad-CAM implementation; only a Gaussian blur approximation was used |
| **No Class Weighting** | No class weights were applied to counteract the imbalance during training |
| **Single Augmentation Pass** | Augmentation was not tuned extensively; more aggressive strategies could improve generalization |

---

## Future Improvements

- [ ] **Fine-tuning the MobileNetV2 base** — Unfreeze top layers and apply a low learning rate for domain-specific feature adaptation
- [ ] **Class imbalance handling** — Apply class weights or use oversampling (SMOTE) and undersampling strategies
- [ ] **Grad-CAM visualization** — Implement proper gradient-based class activation mapping using the Functional API to provide true clinical interpretability
- [ ] **EfficientNetB0/B3** — Benchmark against EfficientNet for potentially higher accuracy at similar model size
- [ ] **Ensemble learning** — Combine predictions from multiple architectures (MobileNetV2, EfficientNet, ResNet50) for improved robustness
- [ ] **Learning rate scheduling** — Apply cosine annealing or ReduceLROnPlateau to improve convergence
- [ ] **Early stopping** — Prevent unnecessary training beyond optimal validation accuracy
- [ ] **Cross-validation** — K-fold cross-validation for more reliable performance estimation
- [ ] **External dataset validation** — Test on the NIH ChestX-ray14 or CheXpert datasets to assess real-world generalization
- [ ] **Web deployment** — Package as a Flask/FastAPI microservice or Gradio/Streamlit demo for clinical demo purposes

---

## Contributing

Contributions are welcome! Here's how to get involved:

1. **Fork** the repository on GitHub
2. **Clone** your fork: `git clone https://github.com/your-username/multi-class-pneumonia-mobilenetv2.git`
3. **Create** a feature branch: `git checkout -b feature/your-improvement`
4. **Make** your changes and ensure the notebook runs end-to-end
5. **Commit** with a descriptive message: `git commit -m "feat: add Grad-CAM visualization"`
6. **Push** and open a Pull Request

### Contribution Guidelines

- Maintain reproducibility — set random seeds where applicable
- Document new sections with clear markdown headers
- Do not commit large binary dataset files; use `.gitignore`
- Test your changes on both CPU and GPU environments if possible

---

## License

This project is licensed under the **MIT License** — free to use, modify, and distribute for research and educational purposes.

---

<div align="center">

**Built with a commitment to accessible, explainable medical AI.**

*Automated pneumonia classification is a clinical decision-support tool — not a replacement for physician judgment.*

<<<<<<< HEAD
<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-View%20Repository-181717?style=for-the-badge&logo=github)](https://github.com/Erebo/multi-class-pneumonia-classification-using-mobilenetv2)

[![Kaggle](https://img.shields.io/badge/Kaggle-View%20Notebook-20BEFF?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/code/mahadirahmanjihad/multi-class-pneumonia-using-mobilenetv2)

</div>
=======
<br/>

[![GitHub](https://img.shields.io/badge/GitHub-View%20Repository-181717?style=for-the-badge&logo=github)](https://github.com/your-username/multi-class-pneumonia-mobilenetv2)
[![Kaggle](https://img.shields.io/badge/Kaggle-View%20Notebook-20BEFF?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/)

</div>
>>>>>>> 8e4d3d22553bc506c26a64be1fd1de322f915926
