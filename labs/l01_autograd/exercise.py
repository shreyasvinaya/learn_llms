"""
L01 exercise: build a scalar reverse-mode autograd engine.

Reverse-mode automatic differentiation records every operation in a graph
during the forward pass, then walks the graph backward in reverse topological
order, applying the chain rule at each node (Baydin et al., 2018,
"Automatic Differentiation in Machine Learning: a Survey",
https://arxiv.org/abs/1502.05767). The design follows Karpathy's micrograd
(https://github.com/karpathy/micrograd).

Fill in every function that raises ``NotImplementedError``. Run the tests with
``LAB_TARGET=exercise uv run pytest tests/labs/test_l01_autograd.py``.
"""

from __future__ import annotations

import math  # noqa: F401  (you will need it)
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

    Notes
    -----
    Every primitive op follows the same recipe:

    1. Wrap a plain number in ``Value`` if needed.
    2. Compute the forward result ``out = Value(..., children, op)``.
    3. Define a closure ``_backward()`` that ADDS (``+=``) the local derivative
       times ``out.grad`` into each child's ``.grad``. Use ``+=``, not ``=``:
       a node used twice (``a * a``) gets two contributions.
    4. Attach it: ``out._backward = _backward``; return ``out``.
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
        """
        Return ``self + other``.

        Hint: the local derivative is 1 for both inputs, so each child just
        receives ``out.grad``.
        """
        raise NotImplementedError("TODO: out = Value(self.data + other.data, (self, other), '+')")

    def __mul__(self, other: Value | float) -> Value:
        """
        Return ``self * other``.

        Hint: d(xy)/dx = y and d(xy)/dy = x. Use the ``.data`` of the OTHER input.
        """
        raise NotImplementedError("TODO: self.grad += other.data * out.grad, and symmetric")

    def __pow__(self, exponent: float) -> Value:
        """
        Return ``self ** exponent`` for a constant int/float exponent.

        Hint: d/dx x^k = k * x^(k-1). Raise ``TypeError`` if ``exponent`` is a
        ``Value`` (only constant exponents are supported).
        """
        raise NotImplementedError("TODO: power rule k * x**(k-1) * out.grad")

    def tanh(self) -> Value:
        """
        Return ``tanh(self)``.

        Hint: d/dx tanh(x) = 1 - tanh(x)^2. Reuse the forward result.
        """
        raise NotImplementedError("TODO: t = math.tanh(x); grad += (1 - t*t) * out.grad")

    def relu(self) -> Value:
        """
        Return ``max(0, self)``.

        Hint: gradient is 1 where the input is > 0 and 0 otherwise (use 0 at
        exactly 0, like PyTorch).
        """
        raise NotImplementedError("TODO: pass out.grad through only where self.data > 0")

    def exp(self) -> Value:
        """
        Return ``exp(self)``.

        Hint: e^x is its own derivative.
        """
        raise NotImplementedError("TODO: e = math.exp(x); grad += e * out.grad")

    def log(self) -> Value:
        """
        Return the natural log of ``self``.

        Hint: d/dx ln x = 1 / x.
        """
        raise NotImplementedError("TODO: grad += out.grad / self.data")

    def backward(self) -> None:
        """
        Fill ``.grad`` of every node in the graph with d(self)/d(node).

        Notes
        -----
        1. Get the nodes with :func:`topological_order`.
        2. Reset every node's ``.grad`` to 0 (so calling backward twice does
           not double the gradients). PyTorch does not do this: there,
           ``.grad`` accumulates across calls until you zero it.
        3. Seed ``self.grad = 1.0`` (d self / d self).
        4. Call ``node._backward()`` for nodes in REVERSE topological order.
        """
        raise NotImplementedError("TODO: topo sort, zero grads, seed 1.0, run _backward in reverse")

    # ---- derived operations, built from the primitives above (given) ----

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

    Parameters
    ----------
    root : Value
        The output node.

    Returns
    -------
    list of Value
        Nodes in topological order (leaves first, ``root`` last). Each node
        appears exactly once, even if it is used many times.

    Notes
    -----
    Depth-first search over ``node._prev``: append a node only after all of
    its children are appended. Track visited nodes in a set (by ``id``) so
    shared nodes are not added twice. Use an explicit stack, not recursion:
    the tests build a 3000-node chain and Python's recursion limit is ~1000.
    One way: push ``(node, children_done)`` pairs; when a node is popped the
    second time (``children_done=True``), append it.
    """
    raise NotImplementedError("TODO: post-order DFS over node._prev with a visited set")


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
        """
        Return the activation for one input vector ``x``.

        Hint: start from ``self.b`` and add ``w_i * x_i``; apply ``tanh`` only
        if ``self.nonlin``.
        """
        raise NotImplementedError("TODO: act = b + sum(w_i * x_i); tanh if self.nonlin")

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

    Notes
    -----
    Build it only from ``Value`` operations (``-``, ``**``, ``+``, ``/``) so
    the gradient flows back to ``preds``.
    """
    raise NotImplementedError("TODO: sum((p - y) ** 2) / n using Value ops")


def train_mlp(
    model: MLP,
    xs: list[list[float]],
    ys: list[float],
    steps: int = 100,
    lr: float = 0.1,
) -> list[float]:
    """
    Full-batch gradient descent on MSE loss.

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

    Notes
    -----
    Each step: forward on all points (``model(x)[0]``), compute
    :func:`mse_loss`, call ``loss.backward()``, then ``p.data -= lr * p.grad``
    for every parameter. Record ``loss.data``.
    """
    raise NotImplementedError("TODO: loop: forward, mse_loss, backward, SGD update, record loss")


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
