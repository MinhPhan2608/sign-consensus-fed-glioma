# Pretrained Backbone Checkpoint

The pretrained result of the DenseUNet2D from the emperical can be found here, or you can run Stage 0A pretrained 8-channel `DenseUNet2DFoundation` and place the checkpoint here as:

```text
checkpoints/stage2_ft_best.pt
```

- **Architecture**: `DenseUNet2DFoundation(in_channels=8, num_classes=4, features=(48, 96, 192, 384), bottleneck=768)` (`44,145,080` parameters, ~168.4 MiB FP32).
- **Pretraining provenance**: Trained across 9 deduplicated public cohorts (`4,535` valid unique patients: `2,861` labeled train, `716` labeled val, `958` unlabeled) via Stage 1 self-supervised masked reconstruction (best Epoch 13, loss `0.0815`) followed by Stage 2 supervised training with random modality dropout (40 epochs, best Epoch 40, periodic val Dice `0.7242`).
- **Large-file note**: Binary `.pt` weights are excluded from Git via `.gitignore`. Reproduce from scratch via `notebooks/00_stage0a_pretraining_denseunet2d.ipynb` / `scripts/00_pretrain_stage0a.py` or download from your release storage.
