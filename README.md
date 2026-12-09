Selected code samples from an ongoing TÜBİTAK-funded (1002) research project, associated with published scientific research. Includes image preprocessing, deep metric learning, image matching, model evaluation, and visualization workflows. Further publications are expected. Full codebase and datasets are withheld due to confidentiality restrictions.

# Image Matching and Deep Metric Learning

Selected code samples from an ongoing **TÜBİTAK-funded (1002) research project**, shared as a technical reference.

This repository demonstrates selected components of an image-based matching and analysis pipeline, including image preprocessing, data augmentation, deep metric learning, model training, evaluation, and visualization.

The complete research codebase, original dataset, and project-specific configurations are not included due to confidentiality restrictions.

## Overview

The project focuses on learning meaningful visual representations from related image samples and measuring their similarity in an embedding space.

Rather than treating the task solely as conventional image classification, the implemented approach uses deep metric learning to learn relationships between image samples.

The main workflow consists of:

1. Image preprocessing and normalization.
2. Data augmentation and sample preparation.
3. Construction of related image pairs and groups.
4. Deep feature extraction and embedding generation.
5. Contrastive and triplet-based metric learning.
6. Model evaluation and comparison.
7. Embedding and similarity visualization.
8. Optional human-assisted image-pair annotation.

## Technical Architecture

### 1. Image Preprocessing and Data Augmentation

The preprocessing pipeline prepares image samples for model training.

Implemented operations include:

- Image loading and multi-channel processing.
- Image normalization.
- Region-based cropping.
- Rotation and scaling.
- Translation and intensity augmentation.
- Mask-based image processing.
- Construction of augmented sample variations.
- Organization of related samples and image groups.

The augmentation pipeline supports offline preprocessing and configurable transformations.

### 2. Deep Metric Learning

The training pipeline learns an embedding representation for input images.

The objective is to map visually related samples closer together in the learned embedding space while separating unrelated samples.

Implemented components include:

- Convolutional neural network-based feature extraction.
- Image and metadata processing.
- Embedding generation.
- Contrastive loss.
- Triplet margin loss.
- L2 and cosine distance calculations.
- Negative sample selection and mining.
- Configurable training and optimization parameters.

The training configuration supports different experimental settings and loss regimes.

### 3. Dataset and Sample Management

The dataset pipeline organizes image samples and their relationships for metric learning.

It includes functionality for:

- Managing related image groups.
- Generating image-pair combinations.
- Creating training, validation, and test samples.
- Handling augmented and original image variations.
- Managing metadata associated with image samples.
- Supporting negative sample selection during training.

The original research dataset and its metadata are intentionally excluded from this repository.

### 4. Model Evaluation and Analysis

The analysis modules provide tools for examining trained models and their learned representations.

Selected functionality includes:

- Embedding extraction.
- Pairwise distance calculations.
- Similarity analysis.
- Model performance analysis.
- Training metric visualization.
- Comparison of multiple model configurations.
- Fold-based analysis utilities.

### 5. Visualization and Human-Assisted Annotation

The repository also contains supporting tools for inspecting model behavior and image relationships.

**Heatmap Viewer**

A local visualization interface for examining image-pair relationships, embedding similarities, and distance-based outputs.

**Manual Keypoint Marking**

A browser-based annotation interface for reviewing image pairs and recording corresponding keypoints, matching scores, rotation information, and annotation notes.

These tools support inspection and analysis alongside the automated learning pipeline.

### 6. Distributed Training Utilities

Selected code demonstrates distributed training workflows using PyTorch and `torchrun`.

The original implementation includes utilities for coordinating multiple compute nodes and managing training processes.

Laboratory-specific connection scripts, credentials, infrastructure configuration, and deployment details are not included in this public reference version.

## Repository Structure

```text
Balistik/
│
├── Im2Match/
│   ├── analysis/
│   ├── datasetanalysis/
│   ├── modelcompare/
│   ├── preprocess/
│   ├── preprocesssubset/
│   ├── train/
│   │   ├── models/
│   │   ├── procedures/
│   │   └── utils/
│   └── usetrainedmodel/
│
├── Im2Match_distributed/
│
├── ManualKeyPointMarking/
│
├── heatmap_viewer/
│
├── FileSpreader/
│
└── requirements.txt
```

*Note: The public repository may contain only selected modules from this structure. Research data, private configurations, and infrastructure-specific utilities are intentionally omitted.*

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Image Processing | OpenCV, NumPy |
| Data Processing | Pandas, SciPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Plotly |
| Web Interfaces | Flask, FastAPI |
| Distributed Training | PyTorch Distributed, torchrun |
| Data Augmentation | Custom Python pipeline |

## Installation

The provided code samples are intended as a reference and may require adaptation to a specific environment.

Create and activate a Python environment, then install the required dependencies:

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

For GPU-based training, install a PyTorch version compatible with the available CUDA environment.

Some modules require additional configuration and research data that are not included in this repository.

## Data and Configuration

The original research dataset, annotations, trained production models, and project-specific configurations are not publicly distributed.

To use or adapt individual components, provide your own:

- Image dataset.
- Dataset metadata and sample relationships.
- Image input configuration.
- Training and evaluation configuration.
- Output and checkpoint directories.
- Hardware and runtime settings.

No private research data or production credentials should be added to this repository.

## Project Scope and Limitations

This repository is a selected-code reference, not a complete reproduction package.

Some scripts depend on the original research environment, dataset structure, or infrastructure and may require modification before execution.

The absence of the original dataset and full experimental configurations means that the research results cannot be reproduced directly from this repository alone.

## Publications

This repository contains selected code samples associated with an ongoing research project. Parts of the research have resulted in peer-reviewed scientific publications.

### Published Work

- [View the published article on ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0379073826002483)

### Further Publications

Additional publications resulting from this research are expected. This section will be updated as new research findings are published.

> **Note:** The repository provides selected code samples for research and technical reference purposes. The complete codebase, datasets, and certain project-specific resources are not publicly available due to confidentiality restrictions.

## Research Context

This work is part of an ongoing TÜBİTAK 1002-funded research project.

The repository is published to demonstrate selected software engineering, image processing, deep learning, and model analysis implementations.

The original research materials and complete implementation remain subject to confidentiality restrictions.

## Disclaimer

This repository is provided for educational, technical reference, and portfolio purposes.

It does not contain the complete research implementation or original dataset. The included code samples should not be interpreted as a complete release of the underlying research project.
