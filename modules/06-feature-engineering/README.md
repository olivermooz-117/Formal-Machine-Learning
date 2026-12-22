# Module 06: Feature engineering

## Learning outcomes
- Transform skewed features
- Select informative features
- Extract new features with PCA

## Transformation
A log transform reduces right skew. `log1p` also handles zero.

## Selection
Filter methods score each feature, for example by mutual information.

## Extraction
PCA builds new features as combinations of old ones.

## Leakage
Fit every selector and transformer inside a pipeline, so each
cross-validation fold learns from its own training data only.

## Run
    python3 modules/06-feature-engineering/experiment.py
