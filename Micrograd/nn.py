import random
from micrograd.engine import Value


class Neuron:

    def __init__(self, nin, activation='tanh'):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
        self.activation = activation

    def __call__(self, x):
        # w * x + b
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)

        if self.activation == 'tanh':
            out = act.tanh()
        elif self.activation == 'sigmoid':
            out = act.sigmoid()
        elif self.activation == 'leaky_relu':
            out = act.leaky_relu()
        elif self.activation == 'relu':
            out = act.relu()
        elif self.activation is None:
            out = act  # no activation, raw linear output
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

        return out

    def parameters(self):
        return self.w + [self.b]


class Layer:

    def __init__(self, nin, nout, activation='tanh'):
        # activation=None makes every neuron in this layer linear (no squashing)
        self.neurons = [Neuron(nin, activation=activation) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:
    def __init__(self, nin, nouts, activation='tanh'):
        sz = [nin] + nouts

        self.layers = [
            Layer(
                sz[i], sz[i + 1],
                activation=activation if i != len(nouts) - 1 else None
            )
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0