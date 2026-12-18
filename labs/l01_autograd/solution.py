"""
L01 reference solution: a scalar reverse-mode autograd engine.

Reverse-mode automatic differentiation records every operation in a graph
during the forward pass, then walks the graph backward in reverse topological
order, applying the chain rule at each node (Baydin et al., 2018,
"Automatic Differentiation in Machine Learning: a Survey",
https://arxiv.org/abs/1502.05767). The design follows Karpathy's micrograd
(https://github.com/karpathy/micrograd).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Sequence


class Value:
    """
    A scalar that remembers how it was computed, so it can backprop.

    Parameters
    ----------
    data : float
        The scalar value.
    children : tuple of Value, optional
        The inputs of the operation that produced this value.
    op : str, optional
        A label for the operation (for debugging and graph drawing).

    Attributes
    ----------
    data : float
        The forward value.
    grad : float
        d(output) / d(self), filled in by :meth:`backward`.

    Examples
    --------
    >>> a, b = Value(2.0), Value(-3.0)
    >>> c = a * b + a
    >>> c.backward()
    >>> c.data, a.grad, b.grad
    (-4.0, -2.0, 2.0)
    """

    def __init__(self, data: float, children: tuple[Value, ...] = (), op: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev = children
        self._op = op

    def __repr__(self) -> str:
        """Return a short readable form."""
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"

    # ---- primitive operations: each sets its own local backward rule ----

    def __add__(self, other: Value | float) -> Value:
        """Return ``self + other``; d/dself = d/dother = 1."""
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Value | float) -> Value:
        """Return ``self * other``; d/dself = other, d/dother = self."""
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> Value:
        """Return ``self ** exponent`` for a constant exponent; d/dx x^k = k x^(k-1)."""
        if not isinstance(exponent, int | float):
            raise TypeError("only int/float exponents are supported")
        out = Value(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        """Return ``tanh(self)``; d/dx tanh(x) = 1 - tanh(x)^2."""
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        """Return ``max(0, self)``; gradient is 1 where x > 0, else 0."""
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward() -> None:
            self.grad += (self.data > 0) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> Value:
        """Return ``exp(self)``; d/dx e^x = e^x."""
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward() -> None:
            self.grad += e * out.grad

        out._backward = _backward
        return out

    def log(self) -> Value:
        """Return the natural log of ``self``; d/dx ln x = 1 / x."""
        out = Value(math.log(self.data), (self,), "log")

        def _backward() -> None:
            self.grad += out.grad / self.data

        out._backward = _backward
        return out

    def backward(self) -> None:
        """
        Fill ``.grad`` of every node in the graph with d(self)/d(node).

        Seeds ``self.grad = 1`` and calls each node's local ``_backward`` in
        reverse topological order, so a node runs only after every node that
        uses it has pushed its gradient contribution.

        Unlike PyTorch's ``Tensor.backward``, which adds into ``.grad`` across
        calls until you zero it, this resets every ``.grad`` in the graph to 0
        first, so calling ``backward`` twice gives the same gradients.
        """
        order = topological_order(self)
        for v in order:
            v.grad = 0.0
        self.grad = 1.0
        for v in reversed(order):
            v._backward()

    # ---- derived operations, built from the primitives above ----

    def __neg__(self) -> Value:
        """Return ``-self``."""
        return self * -1.0

    def __radd__(self, other: float) -> Value:
        """Return ``other + self``."""
        return self + other

    def __sub__(self, other: Value | float) -> Value:
        """Return ``self - other``."""
        return self + (-other)

    def __rsub__(self, other: float) -> Value:
        """Return ``other - self``."""
        return Value(other) + (-self)

    def __rmul__(self, other: float) -> Value:
        """Return ``other * self``."""
        return self * other

    def __truediv__(self, other: Value | float) -> Value:
        """Return ``self / other``."""
        other = other if isinstance(other, Value) else Value(other)
        return self * other**-1

    def __rtruediv__(self, other: float) -> Value:
        """Return ``other / self``."""
        return Value(other) * self**-1


def topological_order(root: Value) -> list[Value]:
    """
    Return every node reachable from ``root``, inputs before outputs.

    Depth-first search: a node is appended only after all of its children,
    so each node appears exactly once and after everything it depends on.
    ``root`` is the last element.

    Parameters
    ----------
    root : Value
        The output node.

    Returns
    -------
    list of Value
        Nodes in topological order (leaves first, ``root`` last).

    Examples
    --------
    >>> a = Value(1.0)
    >>> b = a * a
    >>> [v.data for v in topological_order(b + a)]
    [1.0, 1.0, 2.0]
    """
    order: list[Value] = []
    seen: set[int] = set()
    stack: list[tuple[Value, bool]] = [(root, False)]
    # Iterative post-order DFS: deep graphs do not hit Python's recursion limit.
    while stack:
        node, children_done = stack.pop()
        if children_done:
            order.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.append((node, True))
        stack.extend((c, False) for c in reversed(node._prev) if id(c) not in seen)
    return order


class Neuron:
    """
    One unit: ``act(w . x + b)``.

    Parameters
    ----------
    nin : int
        Number of inputs.
    rng : random.Random
        Source of the initial weights, uniform in [-1, 1].
    nonlin : bool, optional
        Apply ``tanh`` if True; stay linear if False (use for the output layer).
    """

    def __init__(self, nin: int, rng: random.Random, nonlin: bool = True) -> None:
        self.w = [Value(rng.uniform(-1.0, 1.0)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x: Sequence[Value | float]) -> Value:
        """Return the activation for one input vector ``x``."""
        act = sum((wi * xi for wi, xi in zip(self.w, x, strict=True)), self.b)
        return act.tanh() if self.nonlin else act

    def parameters(self) -> list[Value]:
        """Return the weights then the bias."""
        return [*self.w, self.b]


class Layer:
    """
    A list of neurons that all read the same input.

    Parameters
    ----------
    nin : int
        Inputs per neuron.
    nout : int
        Number of neurons.
    rng : random.Random
        Weight initialiser.
    nonlin : bool, optional
        Passed to every :class:`Neuron`.
    """

    def __init__(self, nin: int, nout: int, rng: random.Random, nonlin: bool = True) -> None:
        self.neurons = [Neuron(nin, rng, nonlin) for _ in range(nout)]

    def __call__(self, x: Sequence[Value | float]) -> list[Value]:
        """Return one output per neuron."""
        return [n(x) for n in self.neurons]

    def parameters(self) -> list[Value]:
        """Return all parameters of all neurons."""
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    """
    A multi-layer perceptron with ``tanh`` hidden layers and a linear output.

    Parameters
    ----------
    nin : int
        Input dimension.
    nouts : list of int
        Width of each layer; the last entry is the output dimension.
    seed : int, optional
        Seed for weight initialisation.

    Examples
    --------
    >>> model = MLP(2, [4, 1], seed=0)
    >>> len(model.parameters())
    17
    """

    def __init__(self, nin: int, nouts: list[int], seed: int = 0) -> None:
        rng = random.Random(seed)
        sizes = [nin, *nouts]
        self.layers = [
            Layer(sizes[i], sizes[i + 1], rng, nonlin=i < len(nouts) - 1) for i in range(len(nouts))
        ]

    def __call__(self, x: Sequence[Value | float]) -> list[Value]:
        """Run the forward pass for one input vector."""
        out = self.layers[0](x)
        for layer in self.layers[1:]:
            out = layer(out)
        return out

    def parameters(self) -> list[Value]:
        """Return every trainable parameter."""
        return [p for layer in self.layers for p in layer.parameters()]


def make_toy_data(n: int = 40, seed: int = 0) -> tuple[list[list[float]], list[float]]:
    """
    Sample an XOR-style dataset: label is the sign of ``x0 * x1``.

    Points closer than 0.1 to an axis are dropped so the classes have a margin.
    A linear model cannot fit this; one hidden layer can.

    Parameters
    ----------
    n : int, optional
        Number of points.
    seed : int, optional
        Random seed.

    Returns
    -------
    xs : list of list of float
        Inputs, shape (n, 2), in [-1, 1].
    ys : list of float
        Targets in {-1.0, +1.0}.
    """
    rng = random.Random(seed)
    xs: list[list[float]] = []
    while len(xs) < n:
        p = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
        if min(abs(p[0]), abs(p[1])) > 0.1:
            xs.append(p)
    ys = [1.0 if a * b > 0 else -1.0 for a, b in xs]
    return xs, ys


def mse_loss(preds: Iterable[Value], targets: Iterable[float]) -> Value:
    """
    Mean squared error ``mean((p - y)^2)``.

    Parameters
    ----------
    preds : iterable of Value
        Model outputs.
    targets : iterable of float
        Desired outputs, same length.

    Returns
    -------
    Value
        Scalar loss that you can call ``.backward()`` on.

    Examples
    --------
    >>> mse_loss([Value(1.0), Value(3.0)], [0.0, 1.0]).data
    2.5
    """
    sq = [(p - y) ** 2 for p, y in zip(preds, targets, strict=True)]
    return sum(sq, Value(0.0)) / len(sq)


def train_mlp(
    model: MLP,
    xs: list[list[float]],
    ys: list[float],
    steps: int = 100,
    lr: float = 0.1,
) -> list[float]:
    """
    Full-batch gradient descent on MSE loss.

    Each step: forward on all points, ``loss.backward()``, then
    ``p.data -= lr * p.grad`` for every parameter. ``backward`` resets grads,
    so no separate zero-grad step is needed.

    Parameters
    ----------
    model : MLP
        Model with one output.
    xs : list of list of float
        Inputs.
    ys : list of float
        Targets.
    steps : int, optional
        Number of updates.
    lr : float, optional
        Learning rate.

    Returns
    -------
    list of float
        Loss before each update (length ``steps``).
    """
    history: list[float] = []
    params = model.parameters()
    for _ in range(steps):
        loss = mse_loss([model(x)[0] for x in xs], ys)
        loss.backward()
        for p in params:
            p.data -= lr * p.grad
        history.append(loss.data)
    return history


def accuracy(model: MLP, xs: list[list[float]], ys: list[float]) -> float:
    """
    Fraction of points where ``sign(model(x)) == y``.

    Parameters
    ----------
    model : MLP
        Model with one output.
    xs : list of list of float
        Inputs.
    ys : list of float
        Targets in {-1, +1}.

    Returns
    -------
    float
        Accuracy in [0, 1].
    """
    hits = sum((model(x)[0].data > 0) == (y > 0) for x, y in zip(xs, ys, strict=True))
    return hits / len(xs)


if __name__ == "__main__":
    xs, ys = make_toy_data()
    model = MLP(2, [8, 8, 1], seed=0)
    losses = train_mlp(model, xs, ys, steps=200, lr=0.1)
    print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}, accuracy {accuracy(model, xs, ys):.2f}")
