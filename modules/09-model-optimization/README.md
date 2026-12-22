# Module 09: Model optimization

## Learning outcomes
- Tune hyperparameters with cross-validation
- Explain L1 and L2 regularisation

## Regularisation
L2 adds `λ Σ w²` and shrinks weights. L1 adds `λ Σ |w|` and can set them to
zero. In scikit-learn, a larger `alpha` means stronger regularisation.

## Tuning
Search on the training data only, then score the chosen model once on the
held-out test set.

## Run
    python3 modules/09-model-optimization/experiment.py
