# Module 01: Mathematics for ML

## Learning outcomes
- Write linear regression in matrix form and derive its gradient
- Compare an exact solution with gradient descent
- Apply Bayes' theorem

## Linear algebra
For data `X` (n x d) and weights `w`, predictions are `Xw`.
The projection of `b` onto a nonzero vector `a` is `(a·b / a·a) a`.

## Calculus
Mean squared error: `L(w) = (1/n) ||Xw - y||²`

Gradient: `∇L = (2/n) Xᵀ(Xw - y)`

Setting it to zero gives the normal equations `XᵀXw = Xᵀy`.
Gradient descent instead repeats `w ← w - η∇L`.

## Probability
`P(A|B) = P(B|A) P(A) / P(B)`, where
`P(B) = P(B|A) P(A) + P(B|not A) P(not A)`

## Run
    python modules/01-mathematics-for-ml/experiment.py
