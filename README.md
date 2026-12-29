# CMEN

This repository contains a single-file research implementation of the method described in:

**"CMEN: Convolution-Mamba Bidirectional Interaction Network with FA-ASP Prototype Knowledge Distillation for Robust Brain Tumor Segmentation under Missing MRI Modalities"**

## Overview

CMEN segments brain tumors from axial MRI slices. It predicts three nested regions: whole tumor (WT), tumor core (TC), and enhancing tumor (ET). The model combines four components:

1. **Convolution-Mamba Bidirectional Interaction (CMBI).** Parallel dilated convolutions extract local features. A visual state space block scans them in four directions. A learned gate feeds global context back into the convolutional features before residual fusion.
2. **Modality Enhancement Module (MEM).** Each skip connection compresses encoder and decoder features separately, aligns their spatial resolutions, and combines them with a pointwise convolution.
3. **Edge Enhancement Module (EEM).** Average pooling and Sobel filters extract boundary cues. Two convolutional layers refine these cues before adding them back to the decoder features.
4. **FA-ASP prototype distillation.** A frozen teacher processes all four sequences. A student learns with one or two sequences masked. Teacher features initialize four trainable prototypes for WT, TC, ET, and background. An ET pixel aligns with all three tumor prototypes, while background serves as a negative in the contrastive loss.

At inference, the student queries its own prototype library without running the teacher.

## Quick start

Train the teacher and then the student on a prepared patient split (see [Datasets](#datasets)):

```bash
python main.py train --data data/fold0 --output runs/fold0 --device cuda
```

Predict a volume with T1ce and FLAIR withheld:

```bash
python main.py predict --checkpoint runs/fold0/student.pt --input data/fold0/val/case002.pt --missing T1ce FLAIR --output runs/predictions
```

## Architecture configuration

| Component | Default setting in `main.py` |
|---|---|
| Input | 4 × 224 × 224 per slice, ordered T1, T1ce, T2, FLAIR |
| Encoder and bottleneck | 32, 64, 128, 256 channels |
| CMBI kernels | 7 × 7, 5 × 5, 3 × 3 with dilation 1, 2, 3 |
| Scan directions | Forward and reverse along rows and columns |
| SSM state dimension | 8 |
| MEM | Retains 3/4 of encoder channels and 1/2 of decoder channels |
| Decoder | Three MEM and EEM stages |
| Output | Four tissue probabilities combined into WT, TC, ET |
| Prototype alignment | Multi-positive InfoNCE at temperature 0.1 plus 0.2 × L3 distance |
| Training objective | Focal Tversky + 0.5 × attention + 0.3 × alignment + 0.1 × diversity |
| Teacher | AdamW, learning rate 1e-4, batch size 16, up to 200 epochs |
| Student | AdamW, learning rate 5e-5, batch size 8, 50 epochs |
| Default parameter count | 8,986,262 for CMEN and 8,988,502 for FA-ASP including the student |

## Datasets

The manuscript uses BraTS 2019, 2021, and 2023. Obtain the data from the dataset providers. Convert co-registered, normalized MRI volumes into PyTorch files before training. The loader expects one axial slice per training file and one complete volume per validation file.

```text
data/
└── fold0/
    ├── train/
    │   ├── case001_000.pt
    │   └── case001_001.pt
    └── val/
        └── case002.pt
```

Split by patient before extracting slices. Keep all slices from a patient in the same split. For cross-validation, prepare each fold separately and use a distinct output directory.

| File | `image` | `mask` |
|---|---|---|
| Training slice | `[4, H, W]` | `[H, W]` or `[3, H, W]` |
| Validation volume | `[D, 4, H, W]` | `[D, H, W]` or `[D, 3, H, W]` |
| Prediction volume | `[D, 4, H, W]` | Optional |

For integer masks, use 0 for background, 1 for non-enhancing or necrotic core, 2 for edema, and 3 or 4 for enhancing tumor. For binary region masks, use WT, TC, ET in that order. Each training split must contain pixels from all four prototype regions.

Example serialization for a patient assigned to the training split:

```python
from pathlib import Path
import torch

def save_training_slices(case_id, image, mask, folder="data/fold0/train"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(image.shape[0]):
        sample = {"image": image[i].float().clone(), "mask": mask[i].clone()}
        torch.save(sample, folder / f"{case_id}_{i:03d}.pt")
```

For validation, save the full patient dictionary with `torch.save({"image": image, "mask": mask}, path)`. The script stacks slice predictions and selects checkpoints by mean patient-level Dice across WT, TC, and ET.
