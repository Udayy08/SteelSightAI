# SteelSight AI

**Explainable Steel Surface Defect Inspection with Confidence-Aware Human Review**

SteelSight AI is a deep-learning-based prototype for classifying steel surface defects using a Convolutional Neural Network (CNN).

The application integrates image-quality assessment, CNN-based defect classification, Grad-CAM explainability, and confidence-aware human-review routing into a single Streamlit application.

## 1. Project Objectives

- Classify steel surface images into six defect categories.
- Assess image brightness and sharpness before classification.
- Use Grad-CAM to visualize image regions influencing model predictions.
- Route low-confidence predictions for human review.
- Build an integrated and explainable steel surface inspection prototype.

## 2. Defect Categories

The model classifies images into six categories:

1. Crazing
2. Inclusion
3. Patches
4. Pitted Surface
5. Rolled-in Scale
6. Scratches

The class order in the application must remain identical to the order used during model training.

## 3. System Architecture

The application follows this pipeline:

1. Image Upload
2. Grayscale Conversion and Resizing
3. Image Quality Assessment
4. CNN-Based Defect Classification
5. Grad-CAM Visualization
6. Confidence-Based Decision
7. Prediction Acceptance or Human Review

### Image Quality Assessment

OpenCV is used to assess image quality before classification.

The application calculates:

- **Brightness:** Mean grayscale pixel intensity.
- **Sharpness:** Variance of the Laplacian, used as a blur indicator.

Provisional thresholds:

| Measurement | Threshold | Decision |
|---|---|---|
| Brightness | Below 40 | Too dark |
| Brightness | Above 220 | Too bright |
| Laplacian variance | Below 30 | Potentially blurry |

Images that fail the quality checks are flagged for review before CNN classification.

These thresholds are heuristic and have not been validated for industrial inspection equipment.

### Defect Classification

The selected model is **SteelSight AI V1**, a custom CNN implemented using TensorFlow and Keras.

Input preprocessing:

- Grayscale images.
- Image dimensions: 128 × 128.
- Pixel normalization: [0, 1].
- Input tensor shape: (1, 128, 128, 1).

CNN architecture:

```text
Input: 128 × 128 × 1
        |
Conv2D: 32 filters, 3 × 3
        |
MaxPooling2D
        |
Conv2D: 64 filters, 3 × 3
        |
MaxPooling2D
        |
Conv2D: 128 filters, 3 × 3
        |
MaxPooling2D
        |
GlobalAveragePooling2D
        |
Dense: 128 neurons
        |
Dropout: 0.4
        |
Dense: 6 neurons, Softmax
```

- Trainable parameters: 109,958
- Optimizer: Adam
- Loss function: Sparse Categorical Cross-Entropy
- Evaluation metric during training: Accuracy
- Early stopping: Monitors validation loss.

The CNN produces six class scores corresponding to the defect categories.

### Confidence-Aware Human Review

The prototype uses a provisional confidence threshold of **75%**.

- Maximum class score below 75%: Human review required.
- Maximum class score at or above 75%: Prediction accepted by the prototype.

This mechanism helps flag uncertain predictions for further inspection.

The model's softmax score is not a calibrated probability of correctness. Passing the threshold does not guarantee a correct prediction or certify the steel surface.

This is a screening mechanism, not a complete human approval or feedback workflow.

### Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) generates a heatmap highlighting image regions associated with the predicted class.

The application displays:

- Original grayscale image.
- Grad-CAM heatmap.
- Grad-CAM overlay.

Grad-CAM provides a visual explanation aid. It does not guarantee that the model has focused on the correct defect region or that its prediction is correct.

## 4. Dataset

The project uses the **NEU-DET steel surface defect dataset**.

| Dataset information | Details |
|---|---:|
| Total images | 1,800 |
| Number of classes | 6 |
| Images per class | 300 |
| Original training partition | 1,440 |
| Validation partition | 360 |

The original training partition was further divided using a stratified 80:20 split:

| Split | Images |
|---|---:|
| Training | 1,152 |
| Test | 288 |
| Validation | 360 |
| **Total** | **1,800** |

The dataset is not included in this repository. Obtain the NEU-DET dataset separately and use the appropriate folder structure when reproducing training and evaluation.

## 5. Model Experiments

Three versions of the CNN were experimented with:

| Model | Training configuration | Validation accuracy | Test accuracy |
|---|---|---:|---:|
| V1 | Baseline CNN | 78.06% | **90.63%** |
| V2 | Brightness, contrast and rotation augmentation | 78.33% | Not recorded |
| V3 | Brightness and contrast augmentation | **85.56%** | 89.93% |

V1 was selected for the application because it achieved higher recorded test accuracy and fewer test errors than V3.

- V1 test errors: 27
- V3 test errors: 29

V3 achieved higher validation accuracy, demonstrating that validation improvements did not necessarily translate into better test performance.

The test partition was examined during experimentation and model selection; therefore, these results should not be interpreted as an untouched independent external evaluation.

## 6. Final Model Evaluation

The selected V1 model was evaluated on 288 test images.

### Overall Performance

| Metric | Result |
|---|---:|
| Test accuracy | **90.62%** |
| Correct predictions | 261 |
| Incorrect predictions | 27 |
| Macro precision | 90.7% |
| Macro recall | 90.6% |
| Macro F1-score | 90.5% |

### Class-wise Performance

| Defect class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Crazing | 100.0% | 97.9% | 98.9% |
| Inclusion | 82.7% | 89.6% | 86.0% |
| Patches | 92.3% | 100.0% | 96.0% |
| Pitted Surface | 90.2% | 77.1% | 83.1% |
| Rolled-in Scale | 98.0% | 100.0% | 99.0% |
| Scratches | 80.9% | 79.2% | 80.0% |

### Confidence-Gate Evaluation

With the 75% confidence threshold:

| Metric | Result |
|---|---:|
| Accepted predictions | 232 |
| Sent for human review | 56 |
| Accepted prediction accuracy | 96.55% |
| Accepted coverage | 80.56% |
| Review rate | 19.44% |
| Error capture rate | 70.37% |

The accepted prediction accuracy measures correctness only among images that passed the confidence threshold.

The error capture rate measures the proportion of incorrect predictions that were flagged for review.

Eight incorrect predictions passed the confidence gate, demonstrating that the threshold does not guarantee correctness.

## 7. Technology Stack

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Image Processing:** OpenCV, NumPy
- **Explainable AI:** Grad-CAM
- **Application Interface:** Streamlit
- **Dataset:** NEU-DET

## 8. Project Structure

```text
SteelSight-AI/
│
├── app.py
├── steelsight_cnn.keras
├── requirements.txt
├── README.md
├── .gitignore
│
├── utils/
│   ├── __init__.py
│   ├── image_quality.py
│   └── gradcam.py
│
├── assets/
│   ├── app_screenshot.png
│   ├── architecture.png
│   └── confusion_matrix.png
│
└── notebooks/
    └── steelsight_model_training.ipynb
```

The `assets/` and `notebooks/` directories can be included when the corresponding files are available.

## 9. Installation and Execution

### Prerequisites

- Python environment compatible with the dependencies in `requirements.txt`.
- Git.
- Trained model file: `steelsight_cnn.keras`.

### Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd SteelSight-AI
```

### Create and Activate a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 10. Limitations

- Evaluation is based on the NEU-DET dataset and may not represent real factory conditions.
- Performance may vary under different lighting, camera and surface conditions.
- Confidence scores are not calibrated probabilities.
- Image-quality thresholds are provisional and require further validation.
- Grad-CAM may not consistently localize the actual defect region.
- The application does not implement a complete human-review and feedback workflow.
- The prototype performs image classification rather than object detection or pixel-level segmentation.

## 11. Future Improvements

- Compare the custom CNN with pretrained architectures such as MobileNetV2 and ResNet.
- Expand evaluation using real-world industrial steel images.
- Improve confidence calibration and threshold selection.
- Validate image-quality thresholds under different inspection conditions.
- Explore defect localization and segmentation.
- Implement human-review feedback and model monitoring.
- Evaluate generalization using a separate external test dataset.

## 12. Project Scope

SteelSight AI demonstrates an integrated approach to steel surface defect classification, image-quality assessment, explainability and confidence-aware review.

It is an academic research prototype and is not intended to replace professional industrial inspection or certify steel quality.