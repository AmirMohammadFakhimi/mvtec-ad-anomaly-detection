# Industrial Anomaly Detection and Localization on MVTec AD

This repository contains one of the final projects of the **Machine Learning course in Fall 2025 at Sharif University of Technology**, instructed by **Dr. Ali Sharifi-Zarchi**.

The project focuses on unsupervised industrial anomaly detection and pixel-level defect localization using the **MVTec Anomaly Detection dataset**. It includes the implementation of **PaDiM as the required baseline**, along with a general interface for students to design, implement, and evaluate their own anomaly-detection method.

The project covers:

* loading and preprocessing the MVTec AD dataset
* training methods using only normal images
* image-level anomaly detection
* pixel-level anomaly localization
* implementation and evaluation of the PaDiM baseline
* implementation of a student-designed anomaly-detection method
* quantitative evaluation using image- and pixel-level metrics
* qualitative visualization and comparison of anomaly maps
* per-category and aggregate reporting across all MVTec AD categories

## Project Overview

Industrial inspection systems must identify defective products even when defective training examples are rare or unavailable.

In this project, models are trained using only normal images from each MVTec AD category. At inference time, each method must produce:

1. an **image-level anomaly score**, indicating whether the complete image is anomalous
2. a **pixel-level anomaly map**, identifying the likely location of defects

The project is structured around two methods:

### 1. PaDiM Baseline

The required baseline uses **Patch Distribution Modeling**, or PaDiM.

PaDiM extracts multi-scale features from a pretrained convolutional neural network and models the distribution of normal features independently at each spatial position. Test-image anomalies are then measured using the Mahalanobis distance from the learned normal distributions.

### 2. Student-Designed Method

The starter notebook also provides a standard `StudentMethod` interface for implementing an independent anomaly-detection approach.

The custom method must:

* train exclusively on `train/good` images
* produce image-level anomaly scores
* produce pixel-level anomaly maps
* preserve the ordering of test-image paths
* support the same evaluation and visualization pipeline as PaDiM

This common interface makes it possible to compare PaDiM and the student-designed method under the same conditions.

## Repository Contents

```text
.
├── anomaly_detection_project_question.ipynb
├── anomaly_detection_project_solution.ipynb
├── ML_Project_FALL2025.pdf
└── README.md
```

### `anomaly_detection_project_question.ipynb`

The original starter notebook distributed to students.

It contains:

* dataset-loading utilities
* incomplete PaDiM components to implement
* the `StudentMethod` interface
* evaluation utilities
* reporting and comparison cells
* project TODOs and instructions

This file is intended to be completed by students and is not itself the finished implementation.

### `anomaly_detection_project_solution.ipynb`

The completed project notebook included in this repository.

It currently contains:

* the completed MVTec AD data pipeline
* the completed PaDiM implementation
* image- and pixel-level evaluation
* per-category result tables
* qualitative anomaly-map visualizations
* comparison and leaderboard-reporting infrastructure

The `StudentMethod` class remains an extension point in the current version. The notebook contains a synthetic fallback output so the comparison and reporting cells can be demonstrated before a custom method is implemented. These synthetic outputs are not valid experimental results.

### `ML_Project_FALL2025.pdf`

The original Fall 2025 Machine Learning course-projects specification.

## Dataset

This project uses the **MVTec Anomaly Detection dataset**, a benchmark for unsupervised industrial anomaly detection and localization.

It contains 15 industrial object and texture categories:

* bottle
* cable
* capsule
* carpet
* grid
* hazelnut
* leather
* metal nut
* pill
* screw
* tile
* toothbrush
* transistor
* wood
* zipper

Each category contains:

* normal training images under `train/good`
* normal and defective test images
* pixel-level ground-truth masks for defective test samples

The dataset is not included in this repository.

After downloading and extracting MVTec AD, the expected directory structure is:

```text
mvtec_anomaly_detection/
├── bottle/
│   ├── train/
│   │   └── good/
│   ├── test/
│   │   ├── good/
│   │   └── broken_large/
│   └── ground_truth/
├── cable/
├── capsule/
└── ...
```

## PaDiM Pipeline

The implemented PaDiM baseline follows these steps:

1. Load normal training images for one MVTec category.
2. Extract intermediate features from multiple ResNet layers.
3. Resize feature maps to a common spatial resolution.
4. Concatenate the aligned feature representations.
5. Select a reproducible subset of feature dimensions.
6. Fit a multivariate Gaussian distribution at every spatial position.
7. Calculate Mahalanobis distances for test-image patches.
8. Construct and smooth pixel-level anomaly maps.
9. Aggregate the most anomalous pixels into an image-level score.
10. Evaluate and visualize the results.

No test labels, anomalous images, or ground-truth masks are used during fitting.

## Custom Method Interface

A student-designed method should implement the provided interface:

```python
class StudentMethod:
    def fit(self, train_loader):
        """
        Fit the method using only normal training images.
        """
        raise NotImplementedError

    def predict(self, test_loader):
        """
        Return image-level scores and pixel-level anomaly maps.
        """
        raise NotImplementedError
```

The expected output from `predict` is:

```python
{
    'paths': list[str],
    'scores': list[float],
    'score_maps': np.ndarray,
    'runtime_sec': float,
}
```

The fields have the following meanings:

| Field         | Description                                     |
| ------------- | ----------------------------------------------- |
| `paths`       | Test-image paths in DataLoader order            |
| `scores`      | Image-level anomaly scores                      |
| `score_maps`  | Pixel-level anomaly maps with shape `(N, H, W)` |
| `runtime_sec` | Total prediction runtime                        |

Higher values must indicate greater abnormality for both `scores` and `score_maps`.

## Implemented Components

The repository includes implementations for:

* MVTec category and image discovery
* custom PyTorch dataset loading
* anomaly labels and ground-truth masks
* custom batch collation
* dataset sanity checks and statistics
* fixed qualitative sample selection
* ResNet intermediate-feature extraction
* multi-scale feature alignment
* reproducible channel selection
* spatial Gaussian fitting
* covariance regularization
* Mahalanobis anomaly scoring
* Gaussian anomaly-map smoothing
* image-level score aggregation
* metric calculation
* per-category reporting
* macro and pooled summaries
* qualitative overlays and ground-truth contours
* PaDiM-versus-custom-method comparison
* leaderboard-style score summaries

## Default PaDiM Configuration

| Parameter                 | Value                        |
| ------------------------- | ---------------------------- |
| Backbone                  | ResNet-18                    |
| Pretrained weights        | ImageNet                     |
| Feature layers            | `layer1`, `layer2`, `layer3` |
| Input resolution          | 224 × 224                    |
| Embedding resolution      | 28 × 28                      |
| Selected dimensions       | 100                          |
| Covariance regularization | `1e-3`                       |
| Gaussian smoothing sigma  | `2.0`                        |
| Image-score aggregation   | Mean of top anomalous pixels |
| Top-k fraction            | 0.1                          |
| Batch size                | 32                           |
| Random seed               | 42                           |

## Evaluation Metrics

### Image-Level Evaluation

* Area Under the Receiver Operating Characteristic curve, or AUROC
* Average Precision, or AP
* best F1 score
* balanced accuracy

### Pixel-Level Evaluation

* pixel AUROC
* best Dice score

Metrics are reported:

* for every MVTec category
* as macro averages across categories
* as pooled image-level results where applicable

## PaDiM Results

The saved PaDiM execution in the solution notebook produced the following macro-average results:

| Metric                    |       Result |
| ------------------------- | -----------: |
| Image AUROC               |       0.9446 |
| Average Precision         |       0.9741 |
| Best F1                   |       0.9489 |
| Balanced Accuracy         |       0.8905 |
| Pixel AUROC               |       0.9671 |
| Best Dice                 |       0.5486 |
| Mean runtime per category | 6.62 seconds |

The best image-level AUROC results were obtained for `bottle` and `leather`. The most difficult category in the saved execution was `screw`.

Results may vary depending on:

* hardware
* library versions
* pretrained model weights
* numerical precision
* random seeds

## Qualitative Analysis

The notebook visualizes:

* original test images
* predicted anomaly maps
* anomaly-map overlays
* ground-truth defect contours
* examples from strong, average, and weak categories
* aligned samples for method comparison

A typical qualitative output contains:

```text
Input image | Anomaly heatmap | Overlay and ground-truth contour
```

## Important Note About the Comparison Section

The project framework supports a real comparison between PaDiM and a student-designed method.

In the current solution notebook, however, the custom `StudentMethod` has not been implemented. A fallback function perturbs PaDiM outputs to create synthetic values so that the reporting pipeline can run from beginning to end.

Therefore:

* the PaDiM results are genuine model outputs
* the fallback student-method outputs are synthetic
* the synthetic comparison must not be treated as an experimental result
* a valid comparison requires implementing `StudentMethod.fit` and `StudentMethod.predict`

## Potential Custom Methods

The student-method interface could be used to implement approaches such as:

* convolutional autoencoders
* variational autoencoders
* PatchCore
* SPADE
* nearest-neighbor feature matching
* one-class classification
* student-teacher feature distillation
* reconstruction-based anomaly localization
* self-supervised representation learning

Any implementation must respect the project restriction that fitting uses only normal training images.
