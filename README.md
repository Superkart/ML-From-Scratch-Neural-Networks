# ML From Scratch: Neural Networks and Function Approximation

A collection of notebooks building neural network components and learning algorithms from the ground up, using only NumPy — no deep learning frameworks unless strictly used for validation.

## Repository Scope

This repository demonstrates an engineer's ability to understand what happens *inside* a neural network, not just what the API exposes:

- Implementing backpropagation manually with XOR as the canonical test case
- Building a two-layer fully-connected network class from scratch
- Fitting functions using linear models with polynomial and trigonometric bases
- Classifying handwritten digits using a multi-layer network on MNIST
- Approximating and modelling exponential functions with learned weights

## Technical Stack

- Language: Python 3
- Environment: Jupyter Notebook
- Libraries: NumPy (core), Matplotlib (visualization), TensorFlow/Keras (validation only)

## Notebook Index

| Notebook | Focus Area |
|---|---|
| `xor_backprop_from_scratch.ipynb` | Manual forward pass, loss computation, and backpropagation on XOR data |
| `two_layer_nn_from_scratch.ipynb` | Two-layer fully-connected network class: forward, backward, parameter updates |
| `linear_model_sine_approximation.ipynb` | Polynomial basis regression to approximate $\sin(x)$ using gradient descent |
| `quiz_6_exponential_modeling.ipynb` | Modelling $e^x$ with sinusoidal/polynomial linear features |
| `mnist_mln_classification.ipynb` | Multi-layer network for 10-class handwritten digit classification on MNIST |

## Key Concepts Implemented

- **Forward propagation**: Matrix multiplications, activation functions (ReLU, Sigmoid, Softmax)
- **Backpropagation**: Analytical gradient derivation, chain rule applied layer-by-layer
- **Parameter update rules**: Vanilla SGD, weight initialization strategies
- **Loss functions**: Cross-entropy loss, mean squared error
- **Function approximation**: Feature engineering with polynomial and Fourier bases, normal equations
- **Evaluation**: Accuracy computation, loss curves, confusion matrix interpretation

## Architecture Overview (Two-Layer Net)

```
Input (D) → Dense (H, ReLU) → Dense (C, Softmax) → Output
             ↑                   ↑
     Linear weights W1,b1    Linear weights W2,b2
```
Gradients computed analytically via backpropagation and verified against numerical gradients where applicable.

## Run Instructions

```bash
pip install jupyter numpy matplotlib
jupyter notebook
```

Open notebooks in this order for progressive understanding:

1. `xor_backprop_from_scratch.ipynb` — simplest backprop case
2. `two_layer_nn_from_scratch.ipynb` — generalized network implementation
3. `linear_model_sine_approximation.ipynb` — function fitting with linear models
4. `quiz_6_exponential_modeling.ipynb` — modelling with Fourier features
5. `mnist_mln_classification.ipynb` — full classification pipeline

## Portfolio Positioning

This is the technical core of a three-repo ML showcase. It demonstrates low-level ML intuition — the kind that separates engineers who understand gradient flow from those who only call `.fit()`.

Related repos:
- [ml-foundations-python-numpy](https://github.com/Superkart/ml-foundations-python-numpy) — Python and NumPy fundamentals
- `applied-ml-case-studies` — Real-world datasets and classifier experiments *(coming soon)*
