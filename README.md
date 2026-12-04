# Vision Transformer from Scratch – Road Damage Classification

A Vision Transformer (ViT) implemented **from scratch in PyTorch** and trained to classify 4 types of road damage from the **RDD2022** dataset.

## Data

- **RDD2022**: 47k road images from 6 countries (car, motorbike and drone views), with bounding boxes for 4 classes: longitudinal crack, transverse crack, alligator crack, pothole.
- Each box is turned into a **square 128×128 crop** centered on the damage (boxes smaller than 20 px are skipped).
- **46,528 train crops / 8,300 validation crops.**

## Model

Every block is written by hand (no `timm`, no `nn.MultiheadAttention`):

`img_to_patch` → `PatchEmbedding` → `MultiHeadAttention` → `TransformerBlock` → `ViT` (CLS token + position embedding + classification head)

| Patch size | Dim | Depth | Heads | Parameters |
|---|---|---|---|---|
| 16 (64 tokens) | 192 | 6 | 3 | 2.8 M |

Training: AdamW (lr 3e-4), ReduceLROnPlateau, early stopping, Kaggle T4 GPU.

## Results (validation)

| Run | Change | Accuracy | Macro F1 |
|---|---|---|---|
| 1 | Baseline | 72 % | 0.69 |
| 2 | + data augmentation (flips, brightness/contrast) | **77 %** | **0.75** |
| 3 | + class-weighted loss | 74 % | 0.73 |
| 4 | Patch size 8 | TODO | TODO |
| 5 | ResNet-18 from scratch | TODO | TODO |
| 6 | Same ViT with ImageNet weights | TODO | TODO |

![Training curves](figures/run2_curves.png)

## Key findings

- **Augmentation** is the main lever: it delays overfitting from epoch ~8 to ~37.
- **Class weighting** rebalances predictions but does not improve the overall result: imbalance is not the limiting factor.
- **Errors depend on the country**: accuracy ranges from 63 % (Czech Republic) to 83 % (Norway). In Norway/US, transverse cracks are confused with longitudinal ones; in Japan, thin longitudinal cracks are confused with alligator cracks.

## Structure

```
crop.py        # boxes -> 128x128 crops
dataset.py     # Dataset + DataLoader
model.py       # ViT from scratch
train.py       # training loop
notebooks/     # exploration, crops, training
figures/
```

## Next steps

- ResNet-18 baseline and patch size 8
- Load pretrained ViT-Tiny weights into this implementation and fine-tune
- From classification to localization (per-token prediction on full images)

## References

- Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021
- Arya et al., *RDD2022: A multi-national image dataset for automatic road damage detection*, 2024 (data under CC BY-SA 4.0)
