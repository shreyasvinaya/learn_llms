# L01 · Build an Autograd Engine

**Goal:** write a tiny reverse-mode autograd engine for scalars, then train a small MLP with it. When you finish, `loss.backward()` in PyTorch is no longer magic: it is a topological sort and one chain-rule step per node.

**Read first:** M03 (Backpropagation and Autograd).

## Files

- `labs/l01_autograd/exercise.py` — your file. Fill in every function that raises `NotImplementedError`.
- `labs/l01_autograd/solution.py` — the reference. Look only after you try.
- `tests/labs/test_l01_autograd.py` — the tests (compared against PyTorch and finite differences).

## Steps

1. **`Value.__add__` and `Value.__mul__`.** Compute the forward value, keep the children, and attach a `_backward` closure. Use `+=` on `.grad`: a node used twice gets two contributions.
2. **`__pow__`, `tanh`, `relu`, `exp`, `log`.** One local derivative each. `__pow__` takes only a constant `int`/`float` exponent; raise `TypeError` for a `Value`. `relu` has gradient 0 at exactly 0 (same as PyTorch).
3. **`topological_order`.** Post-order depth-first search over `_prev` with a visited set. Use an explicit stack: a test builds a 3000-node chain.
4. **`Value.backward`.** Zero all grads, seed `self.grad = 1.0`, call `_backward` in reverse topological order. Now `-`, `/` and the reflected ops (`2 * x`, `1 / x`) work for free: they are built from your primitives.
5. **`Neuron.__call__`.** `tanh(w · x + b)`, or linear when `nonlin=False`.
6. **`mse_loss` and `train_mlp`.** Full-batch gradient descent on the XOR-style toy data from `make_toy_data`.

## Run

```bash
uv run pytest tests/labs/test_l01_autograd.py                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l01_autograd.py   # your attempt
uv run python -m labs.l01_autograd.exercise                         # train the MLP
```

Expected from the training script: loss falls from about 1.1 to under 0.1, accuracy 1.00.

## Stretch goals

- Add `sigmoid` and a numerically stable `log_softmax` over a list of `Value`s, then train with cross-entropy.
- Draw the graph with Graphviz (walk `_prev` and `_op`).
- Vectorise: make a `Tensor` class that holds a NumPy array and implements `matmul` with its backward (`dA = dC @ B.T`, `dB = A.T @ dC`). Time it against the scalar engine.
- Count how many `Value` nodes one training step creates. Why does PyTorch free the graph after `backward()`?
