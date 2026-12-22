# Module 02: Data preprocessing

## Learning outcomes
- Clean duplicates, inconsistent labels and missing values
- Encode categories and scale numeric features
- Avoid data leakage

## Cleaning
Normalise text before removing duplicates. Median imputation resists
outliers better than the mean.

## Encoding
One-hot encoding gives each category its own column. Decide the categories
from the training data. Unseen values become all zeros.

## Scaling
Standardisation: `z = (x - mean) / std`

## Leakage
Split first. Learn medians, categories, means and standard deviations from
the training set only, then apply them to the test set.

## Run
    python modules/02-data-preprocessing/experiment.py
