# L14 · MinHash LSH Near-Dedup

## Goal

Build a near-duplicate detector of the type used for pretraining corpora (Lee et al., 2022; FineWeb; DCLM):

word shingles → MinHash signatures → LSH banding → candidate pairs → exact Jaccard check → union-find clusters → keep one document per cluster.

You will also check the theory: the MinHash estimate is unbiased with standard deviation `sqrt(J(1-J)/k)`, and the LSH candidate probability follows the S-curve `1 - (1 - s^r)^b`.

## Read first

- **D04** — exact and fuzzy deduplication.

References: Broder (1997) for MinHash; "Mining of Massive Datasets" (Leskovec, Rajaraman, Ullman), Chapter 3, for banding; Lee et al. (2022), arXiv:2107.06499.

## Steps

All work is in `labs/l14_minhash/exercise.py`. `shingle_hash` and `make_hash_params` (the universal hash family `(a x + b) mod (2^31 - 1)`) are given.

1. `shingles` and `jaccard`.
2. `minhash_signature`: vectorize with numpy broadcasting. Keep everything int64.
3. `estimate_jaccard`.
4. `lsh_collision_probability` and `lsh_threshold`. Plot the S-curve for `(b, r) = (20, 5)` and `(14, 8)` (FineWeb's 112 hashes) if you like.
5. `lsh_candidate_pairs`: one bucket dict per band.
6. `UnionFind.find` (with path compression), `UnionFind.union` (by size), and `cluster`.
7. `dedup`: chain everything; keep the smallest index of each cluster.

## Run

```bash
uv run pytest tests/labs/test_l14_minhash.py -q                       # reference solution
LAB_TARGET=exercise uv run pytest tests/labs/test_l14_minhash.py -q   # your attempt
```

## Stretch goals

- Pick `(b, r)` for a target threshold of 0.75 with `b * r = 112`, and measure the false-positive and false-negative rates on synthetic pairs.
- Replace the Python loop in `lsh_candidate_pairs` with a sort-based approach (`np.unique` on band rows) and time it on 1M signatures.
- Run dedup on a sharded corpus: compute signatures per shard, write `(band, bucket_hash, doc_id)` rows, and union across shards. This is how dedup works at 100 TB scale.
- Compare word shingles with character 5-grams on code documents.
- Remove only the duplicated spans instead of whole documents, with a suffix array (Lee et al., 2022, ExactSubstr).
