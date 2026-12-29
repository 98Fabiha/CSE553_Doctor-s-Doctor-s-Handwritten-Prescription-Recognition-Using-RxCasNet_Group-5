Files

File
# Doctor's Handwritten Prescription Recognition Using RxCasNet

**A Cascaded Lightweight Network with Adaptive Attention**

CSE553, North South University, Group 5

## Problem

It is estimated that nearly 97.1% of Bangladeshi doctors prescribe medicines by hand and misreading the name may cause medication errors. RxCasNet identifies which of 78 medicine names a cropped image of one handwritten medicine name is.

## Contribution

- **Cascade:**  A small model (Stage A) for confident cases, and a larger model (Stage B) for low-confidence cases.
- **Adaptive attention:** Two gated channels and a spatial attention block in both stages.
- **Cost-sensitive training:** balanced class weights are used when training.
- **Small footprint:** Small footprint (4.5M parameters, 18.10 MB for both stages).

## Dataset

[Doctor's Handwritten Prescription BD dataset](https://www.kaggle.com/datasets/mamun1113/doctors-handwritten-prescription-bd-dataset) by Mia et al.: 4,680 images across 78 classes, split into 3,120 training, 780 validation and 780 test images.

Twelve offline augmentation techniques, including rotation, flips, blur, noise and brightness changes, increased the training set to 18,720 images.

## Models

| Model | Role | Input size |
|---|---|---|
| ResNet50V2 | Baseline | 224 × 224 |
| Swin Transformer | Comparison | 224 × 224 |
| **RxCasNet** | **Proposed** | 128 × 256 |

**RxCasNet settings**

| Setting | Stage A | Stage B |
|---|---|---|
| Alpha | 0.5 | 1.0 |
| Dropout | 0.24 | 0.2 |
| Dense units | 64 | 192 |
| Label smoothing | 0.05 | 0.05 |

Hyperparameters were tuned with Keras Tuner.

## Platform and tools

| Item | Used |
|---|---|
| Platform | Kaggle Notebooks |
| GPU | NVIDIA Tesla T4 |
| Language | Python 3.11 |
| RxCasNet and ResNet50V2 | TensorFlow / Keras |
| Swin Transformer | PyTorch |
| Hyperparameter tuning | Keras Tuner |
| Evaluation | scikit-learn |

## Results

Values from our project report, on the 780 test images after augmentation:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| ResNet50V2 | 82.69% | 85.63% | 82.69% | 82.34% |
| Swin Transformer | 85.13% | 87.13% | 85.13% | 84.65% |
| **RxCasNet** | **87.41%** | **88.95%** | **87.31%** | **87.02%** |

In `RxCasNet.ipynb`, the logged accuracy is 87.31% for Stage B and 87.44% for the best cascade.

| Model | Size | Parameters | Time per epoch |
|---|---|---|---|
| ResNet50V2 | 279.26 MB | 24,517,774 | 248.78 s |
| Swin Transformer | 105.80 MB | 27,579,336 | 132.62 s |
| **RxCasNet** | **18.10 MB** | **4,546,720** | **53.50 s** |

## Files

| File | Description |
|---|---|
| `RxCasNet.ipynb` | Main notebook: tuning, training and testing |
| `main file.ipynb` | A separate RxCasNet run, with the confusion matrix |
| `RestNet50V2.ipynb` | ResNet50V2 on the original images (83.46%) |
| `Swin Transformer.ipynb` | Swin Transformer testing |
| `augmentation-without-attention.ipynb` | Experiments without attention |
| `attention-with-cost-sensitive.ipynb` | Experiments with attention and class weights |
| `stageA_final.h5`, `stageB_final.h5` | Saved models from `main file.ipynb` |
| `label_encoder.pkl` | Maps class numbers to medicine names |
| `cascade_results.json` | Cascade results from an additional run |

## How to run

1. Open `RxCasNet.ipynb` on Kaggle and turn on a GPU.
2. Add the augmented dataset and update `DATA_ROOT` if needed.
3. Run all cells.

`CLHAA` in some file paths is the earlier name of RxCasNet.

## Team

| Member | ID | Contribution |
|---|---|---|
| Fabiha Tazri Okita | 2425385650 | Dataset, preprocessing and augmentation, ResNet50V2, GitHub repository |
| Sabiha Sofder | 2628123650 | RxCasNet design and implementation, tuning |
| Anika Hossain | 2616519650 | Swin Transformer, evaluation, ablation study, confusion matrix, Grad-CAM |
