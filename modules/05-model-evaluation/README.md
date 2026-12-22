# Module 05: Model evaluation

## Learning outcomes
- Compute precision, recall and F1
- Use stratified cross-validation
- Compare a model with a baseline

## Metrics
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = harmonic mean of precision and recall

## Cross-validation
Train on k-1 folds and score on the remaining one, k times. Stratification
keeps the class balance in every fold. Fit preprocessing inside each fold.

## Run
    python3 modules/05-model-evaluation/experiment.py
