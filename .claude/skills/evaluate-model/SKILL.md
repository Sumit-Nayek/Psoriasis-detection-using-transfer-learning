---
name: evaluate-model
description: Evaluate a saved psoriasis classifier checkpoint on a held-out image set and report sensitivity/specificity/F1/ROC-AUC. Use when the user asks to evaluate, score, or check metrics for a trained psoriasis model.
---

Evaluate a trained checkpoint from this repo.

## Steps

1. Ask the user for the path to the saved model (`.keras` or `.h5` file) if not given.
2. Run: `python -m src.evaluate <model_path> --disease-dir <disease_dir> --normal-dir <normal_dir>`
3. Report accuracy, sensitivity, specificity, precision, F1, and ROC-AUC from the output dict.
4. If sensitivity is notably lower than specificity (or vice versa), flag it — this is a medical diagnosis task where false negatives (missed disease) are typically more costly than false positives.
