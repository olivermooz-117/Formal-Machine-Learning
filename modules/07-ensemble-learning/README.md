# Module 07: Ensemble learning

## Learning outcomes
- Explain bagging and boosting
- Compare a tree, a random forest and XGBoost

## Bagging
Train trees on bootstrap samples and average them. This lowers variance.
Random forests also consider a random subset of features at each split.

## Boosting
Add shallow trees one at a time, each correcting the current errors.
This mainly lowers bias; too many rounds can overfit.

## Run
    python3 modules/07-ensemble-learning/experiment.py
