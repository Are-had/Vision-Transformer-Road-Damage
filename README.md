# Vision Transformer from Scratch – Road Damage Classification

A Vision Transformer (ViT) implemented **from scratch in PyTorch** and trained to classify 4 types of road damage from the **RDD2022** dataset, compared with a CNN baseline and with ImageNet pre-training.

**Highlights**
- Every block of the ViT is written by hand (no `timm` model, no `nn.MultiheadAttention`).
- The implementation is **validated against the official ViT-Tiny**: after loading the ImageNet weights into it, the outputs match `timm` up to **1.2e-5** (float32 precision).
- Best result: **91 % accuracy / 0.90 macro F1** on the validation set.

## Data

- **RDD2022**: 47k road images from 6 countries (car, motorbike and drone views), with bounding boxes for 4 classes: longitudinal crack, transverse crack, alligator crack, pothole.
- Each box is turned into a **square 128×128 crop** centered on the damage (boxes smaller than 20 px are skipped).
- **46,528 train crops / 8,300 validation crops.**

## Model

`img_to_patch` → `PatchEmbedding` → `MultiHeadAttention` → `TransformerBlock` → `ViT` (CLS token + position embedding + classification head)

| Model | Patch | Dim | Depth | Heads | Parameters |
|---|---|---|---|---|---|
| ViT from scratch | 16 or 8 | 192 | 6 | 3 | 2.8 M |
| ViT with ImageNet weights (ViT-Tiny) | 16 | 192 | 12 | 3 | 5.5 M |

The ImageNet weights are loaded **into this implementation** with a manual weight mapping (Conv2d patch projection → Linear, fused `qkv` → separate Q/K/V, position embedding resized from 14×14 to 8×8).

Training: AdamW, ReduceLROnPlateau, early stopping, augmentation (flips, brightness/contrast; no 90° rotation, which would swap longitudinal and transverse cracks), Kaggle T4 GPU.

## Results (validation set, best epoch)

| Run | Model | Params | Val accuracy | Macro F1 |
|---|---|---|---|---|
| 1 | ViT scratch, no augmentation | 2.8 M | 72 % | 0.69 |
| 2 | ViT scratch + augmentation | 2.8 M | 77 % | 0.75 |
| 3 | + class-weighted loss | 2.8 M | 74 % | 0.73 |
| 4 | ViT scratch + augmentation, patch 8 | 2.8 M | 79 % | 0.77 |
| 5 | ResNet-18 scratch | 11.2 M | 87 % | 0.86 |
| 6 | **ViT + ImageNet weights** | 5.5 M | **91 %** | **0.90** |

![Comparison of the 6 runs](figures/runs_comparison_curves.png)

![Confusion matrix of the best model](figures/run6_confusion.png)

## Key findings

- **A ViT trained from scratch lacks inductive bias**: on 46k images it reaches 79 % at best, while a ResNet-18 trained from scratch reaches 87 % on the same data and pipeline.
- **Pre-training closes the gap**: with ImageNet weights, the same ViT reaches 91 % and converges in a few epochs.
- **Augmentation and smaller patches help the scratch ViT**, while class weighting only moves the errors between classes without improving the overall result.
- **Most errors of the scratch ViT come from the model, not the data**: the transverse/longitudinal confusion (up to 36 % in Norway) almost disappears with the CNN and the pre-trained ViT. **Alligator cracks remain the hardest class** (80 % recall), as a crack network locally looks like single cracks.

## Structure

```
crop.py        # boxes -> 128x128 crops
dataset.py     # Dataset + DataLoader
model.py       # ViT from scratch + loading of the timm weights
train.py       # training loop
notebooks/     # exploration, crops, training, comparison of the runs
figures/
```

## References

- Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021
- Arya et al., *RDD2022: A multi-national image dataset for automatic road damage detection*, 2024 (data under CC BY-SA 4.0)
