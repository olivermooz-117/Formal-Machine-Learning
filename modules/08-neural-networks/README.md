# Module 08: Neural networks

## Learning outcomes
- Train a perceptron
- Explain backpropagation
- Build a small network in PyTorch

## Perceptron
A linear threshold unit. On a mistake it updates
`w <- w + lr (y - prediction) x`. It cannot solve XOR.

## Backpropagation
Apply the chain rule from the loss back through each layer to obtain the
gradient for every weight.

## Run
    python3 modules/08-neural-networks/experiment.py
