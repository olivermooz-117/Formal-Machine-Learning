# Module 03: Supervised learning

## Learning outcomes
- Implement logistic regression with gradient descent
- Compare from-scratch models with scikit-learn
- Evaluate on data the model has not seen

## Regression and classification
Regression predicts a number. Classification predicts a class.

## Linear regression
Minimises mean squared error. See Module 01 for the gradient.

## Logistic regression
`p = sigmoid(Xw)`, where `sigmoid(z) = 1 / (1 + e^-z)`

Log loss: `-(1/n) Σ [y log p + (1 - y) log(1 - p)]`

Gradient: `(1/n) Xᵀ(p - y)`

## Run
    python3 modules/03-supervised-learning/experiment.py
