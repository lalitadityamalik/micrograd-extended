## Activation Function Comparison: tanh vs sigmoid vs leaky_relu

This experiment extends Karpathy's original `micrograd` by adding configurable activation functions (`sigmoid`, `leaky_relu`) on top of the original `tanh`, then compares all three on a binary classification task.

### What was added to `micrograd`

- **`engine.py`**: implemented `Value.sigmoid()` and `Value.leaky_relu()`, each with a correctly derived `_backward()` for gradient flow.
- **`nn.py`**: `Neuron`, `Layer`, and `MLP` now accept an `activation` argument (`'tanh'`, `'sigmoid'`, `'leaky_relu'`, `'relu'`, or `None`). The output layer is always linear (`activation=None`) regardless of the hidden-layer setting, since the SVM-style hinge loss used here expects an unbounded score rather than a squashed one.
- **`MLP.zero_grad()`**: added so gradients reset to zero before each backward pass instead of accumulating across training steps.

### Setup

- **Dataset**: `sklearn.datasets.make_moons(n_samples=100, noise=0.1, random_state=42)` — two interleaving, non-linearly-separable crescents. Labels converted from `{0, 1}` to `{-1, 1}` to match the hinge loss.
- **Model**: `MLP(2, [16, 16, 1])` — 2 hidden layers of 16 neurons each, 1 linear output neuron.
- **Loss**: SVM-style max-margin hinge loss, plus L2 regularization (`alpha = 1e-4`).
- **Training**: 100 steps of full-batch gradient descent, with a decaying learning rate (`1.0 → 0.1`).
- **Fairness control**: `numpy` and `random` seeds reset to `1337` immediately before constructing each model, so `model_tanh`, `model_sigmoid`, and `model_leaky_relu` all start from identical initial weights. The only thing that differs between runs is the activation function.

### Results

| Activation | Final loss (step 90) | Final accuracy |
|---|---|---|
| tanh | 0.0455 | 99% |
| leaky_relu | 0.0267 | 100% |
| sigmoid | 0.2959 | 87% |

**Loss curves:**

![Loss curves: tanh vs sigmoid vs leaky_relu](loss_curves.png)

**Decision boundaries:**

![Decision boundaries: tanh vs sigmoid vs leaky_relu](decision_boundaries.png)

### Findings

- **`tanh` and `leaky_relu`** both converged quickly and reached near-perfect accuracy, with sharp, well-fit decision boundaries around the two moon shapes.
- **`sigmoid`** converged much more slowly and plateaued early (loss stuck around `0.30` from step ~60 onward), ending at a visibly blunter, less accurate decision boundary with several misclassified points.
- This is a direct, hands-on demonstration of the **vanishing gradient problem**: `sigmoid`'s derivative (`s(1-s)`) maxes out at `0.25` and shrinks toward `0` as outputs approach `0` or `1`. Across two hidden layers, this repeatedly shrinks the gradient signal reaching earlier layers, slowing learning. `leaky_relu`'s derivative (`1` or `0.01`, never vanishing in the active region) and `tanh`'s steeper max derivative (`1.0`) both allow gradients to flow more effectively.
- The jagged spikes visible in the `tanh` and `leaky_relu` loss curves (but not in `sigmoid`'s) are a side effect of the same phenomenon: stronger gradients combined with a large early learning rate occasionally overshoot before correcting, while `sigmoid`'s much weaker gradients move too little to overshoot at all.

### Reproducing this

```python
np.random.seed(1337)
random.seed(1337)
model_tanh = MLP(2, [16, 16, 1], activation='tanh')
history_tanh = train(model_tanh, steps=100)

np.random.seed(1337)
random.seed(1337)
model_sigmoid = MLP(2, [16, 16, 1], activation='sigmoid')
history_sigmoid = train(model_sigmoid, steps=100)

np.random.seed(1337)
random.seed(1337)
model_leaky_relu = MLP(2, [16, 16, 1], activation='leaky_relu')
history_leaky_relu = train(model_leaky_relu, steps=100)
```

Full code: [`Notebooks/activations_comparison.ipynb`](Notebooks/activations_comparison.ipynb)