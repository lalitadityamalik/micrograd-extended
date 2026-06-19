import torch
import torch.nn.functional as F
from micrograd.engine import Value

def test_sigmoid():
    # --- engine ---
    x = Value(2.0)
    y = x.sigmoid()
    y.backward()
    xmg, ymg = x, y

    # --- pytorch ---
    x = torch.Tensor([2.0]).double()
    x.requires_grad = True
    y = torch.sigmoid(x)
    y.backward()

    # --- Forward pass should match ---
    assert abs(ymg.data - y.data.item()) < 1e-6

    # --- Backward pass should match ---
    assert abs(xmg.grad - x.grad.item()) < 1e-6

def test_relu():
    # --- engine ---
    x = Value(2.0)
    y = x.relu()
    y.backward()
    xmg, ymg = x, y

    # --- pytorch ---
    x = torch.Tensor([2.0]).double()
    x.requires_grad = True
    y = torch.relu(x)
    y.backward()

    # --- Forward pass should match ---
    assert abs(ymg.data - y.data.item()) < 1e-6

    # --- Backward pass should match ---
    assert abs(xmg.grad - x.grad.item()) < 1e-6

def  test_leaky_relu():
    # --- engine ---
    x = Value(2.0)
    y = x.leaky_relu()
    y.backward()
    xmg, ymg = x, y

    # --- pytorch ---
    x = torch.Tensor([2.0]).double()
    x.requires_grad = True
    y = F.leaky_relu(x)
    y.backward()

    # --- Forward pass should match ---
    assert abs(ymg.data - y.data.item()) < 1e-6

    # --- Backward pass should match ---
    assert abs(xmg.grad - x.grad.item()) < 1e-6

def test_leaky_relu_negative_input():
    x = Value(-3.0)
    y = x.leaky_relu()
    y.backward()
    # gradient should be 0.01 and not 0
    assert abs(x.grad - 0.01) < 1e-6

def test_tanh():
    # --- engine ---
    x = Value(2.0)
    y = x.tanh()
    y.backward()
    xmg, ymg = x, y

    # --- pytorch ---
    x = torch.Tensor([2.0]).double()
    x.requires_grad = True
    y = torch.tanh(x)
    y.backward()

    # --- Forward pass should match ---
    assert abs(ymg.data - y.data.item()) < 1e-6

    # --- Backward pass should match ---
    assert abs(xmg.grad - x.grad.item()) < 1e-6

