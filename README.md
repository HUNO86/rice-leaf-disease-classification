# Rice Leaf Disease Classification — FPTU Can Tho Olympic AI 2026

8-class rice leaf disease classification. Metric: Macro-F1. The test set contains injected noise and distortions; models are limited to 30M parameters and no external rice data.

## Results

| Run | Method | Score |
|---|---|---|
| Qualifier (04/2026, individual) | ConvNeXt-Tiny (27.8M params) + class-weighted Focal Loss | **Rank 16 / 79, Macro-F1 0.90217** ([leaderboard](https://www.kaggle.com/competitions/fptu-can-tho-olympic-ai-2026-vong-lo-i-warmup/leaderboard)) |

## Notebooks

| File | Content |
|---|---|
| `01_train_convnext_tiny.ipynb` | Stratified 80/20 split, ConvNeXt-Tiny training, early stopping on val Macro-F1 (best 0.9414) |
| `02_inference_warmup.ipynb` | Inference that produced the submission; reproduces `submissions/warmup_submission_original.csv` 300/300 |

The training notebook was rebuilt from the surviving code after the competition; retraining gives a similar model, not a bit-identical one. Inference with the released weights is exact.

## Weights

`convnext_tiny_8_224_0.9414 - Focal Trans 26.pth` (111 MB, above GitHub's file limit) is attached to the **Releases** page.
SHA-256: `0f00ff6a36dab4a0586cf8e2819db97a6535910c8dcefba9505cb06724632ad7`

## Run

```bash
pip install -r requirements.txt
# data/train/<class>/*.jpg and data/test_warmup/*.jpg from the competition; weights in weights/
jupyter notebook notebooks/02_inference_warmup.ipynb
python scripts/verify_submission.py outputs/submission.csv submissions/warmup_submission_original.csv
```

