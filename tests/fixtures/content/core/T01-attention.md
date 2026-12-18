# T01 · Attention Basics

> Attention is the core of every frontier LLM.

## Learning goals

- You can compute scaled dot-product attention.

## Scaled dot-product attention

Attention weights are $\mathrm{softmax}(QK^\top / \sqrt{d_k})$.

### Why scale by $\sqrt{d_k}$

Dot products of random vectors with $d_k$ dimensions have variance $d_k$.

```python
# ## not a heading inside code
scores = q @ k.T / d_k ** 0.5
```

## Common mistakes and misconceptions

- Scaling by $d_k$ → scaling by $\sqrt{d_k}$.

## Key terms

- **Query** — what a token looks for.
