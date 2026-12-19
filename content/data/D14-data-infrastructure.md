# D14 · Data Infrastructure at Scale

> A 30-40B model needs 10-20T tokens (O02 plans 15T), which means reading petabytes of raw web data, running dozens of filters, deduplicating across billions of documents, and feeding 4M-token batches to thousands of GPUs without a stall or a repeated sample. The pipeline, formats and loaders in this lesson decide whether that is a two-week job or a two-month one, and whether you can reproduce or explain any of it later.

## Learning goals

- You can split a data pipeline into map stages and global stages, and pick a framework (datatrove, NeMo Curator, Spark, Ray, Dask) for each.
- You can choose storage formats for each stage (WARC, jsonl.zst, Parquet, WebDataset, MDS, flat token arrays) and size shards for object storage.
- You can tokenize a corpus in parallel and build globally shuffled token shards with a two-pass bucket shuffle.
- You can design a data loader that mixes sources by weight at load time and resumes deterministically, even when the number of GPUs changes.
- You can set up provenance, versioned manifests, lineage and a data card good enough for audits, takedowns and the EU training-data summary.
- You can estimate the cost and time to process about 100 TB of raw web data, stage by stage, and say which costs dominate.

## Watch first

- **Core:** [Creating a large dataset for pretraining LLMs by Guilherme Penedo](https://www.youtube.com/watch?v=dRT5Vf9_OYw) — Guilherme Penedo (Hugging Face), Data Makers Fest, ~24 min. The steps from raw crawl to a pretraining dataset, lessons from RefinedWeb, Dolma and Yi, and how open tools such as datatrove scale the processing.
- [How Ray Data Powers Scalable AI Workloads | Ray Summit 2025](https://www.youtube.com/watch?v=xUM8ZSyDdwE) — Balaji Veeramani, Anyscale, ~30 min. Streaming execution over mixed CPU and GPU stages, which is the pattern for model-based filtering and batch inference.
- [Stanford CS336 Language Modeling from Scratch | Spring 2025 | Lecture 13: Data 1](https://www.youtube.com/watch?v=WePxmeXU1xg) — Percy Liang, Stanford Online, ~79 min. Common Crawl, WARC/WET and the history of web datasets; the raw input this lesson's pipeline consumes.

## The shape of a data pipeline

### Map stages and global stages

Intuition: almost everything you do to pretraining data is one of two kinds of work.

- **Map stages** look at one document at a time: HTML extraction, language ID, heuristic filters, PII removal, quality classifiers, tokenization. They are embarrassingly parallel: split the input into shards, give each shard to a worker, done. Cost grows linearly with data, and adding machines gives a linear speed-up.
- **Global stages** need to see many documents together: deduplication (exact, MinHash, suffix arrays; D04), decontamination against a shared index (D13), global shuffling, and statistics (token counts per source, quality histograms). They move data between workers (a **shuffle** in the MapReduce sense) or need a shared index. They are where pipelines fail, run out of memory, and cost the most engineering time.

```mermaid
flowchart LR
  A[WARC shards<br/>object storage] --> B[Extract + lang ID<br/>map]
  B --> C[Heuristic filters<br/>map]
  C --> D[Quality classifier<br/>map, GPU]
  D --> E[MinHash signatures<br/>map]
  E --> F[Bucket + cluster<br/>global]
  F --> G[Filter duplicates<br/>map]
  G --> H[Decontaminate<br/>map + shared index]
  H --> I[Tokenize<br/>map]
  I --> J[Bucket shuffle<br/>global]
  J --> K[Token shards<br/>+ manifest]
```

The design rule: do as much as possible in map stages, keep global stages few and simple, and write the output of every stage to storage so you can restart from it.

### Design rules: idempotent tasks, shards, manifests

Five rules that every working pipeline follows:

1. **The unit of work is a shard, not a document.** A task reads one or a few input files and writes exactly one output file per stage. Thousands of tasks, each minutes to an hour long.
2. **Tasks are idempotent.** Running a task twice gives the same output (seeded randomness, no dependence on wall-clock time or worker id). Then a crashed or preempted task can simply be rerun, which lets you use cheap spot/preemptible machines.
3. **Completion markers.** A task writes its output to a temporary name, renames it when done, and records completion. On restart the executor skips completed tasks. datatrove does this with completion files in its logging directory.
4. **Every stage writes a manifest.** A manifest lists the output files with their sizes, checksums and document/token counts, plus the code version and config that produced them. The manifest, not a directory listing, defines the dataset version (see "Provenance, versioning, lineage, data cards").
5. **Keep removed data, with a reason.** Write filtered-out documents (or at least their ids) with the name of the filter that removed them. Without this you cannot debug a filter, measure its precision, or undo it.

## Processing frameworks

### datatrove

**datatrove** (Hugging Face) is a Python library built for exactly this job; it produced FineWeb, FineWeb2 and FinePDFs. A pipeline is a list of **blocks**:

- **readers** (WARC, JSONL, Parquet, CSV, Hugging Face datasets),
- **extractors** (HTML to text, for example with Trafilatura),
- **filters** (language, Gopher/C4/FineWeb heuristics, URL lists, sampling),
- **dedup** (exact, MinHash in several stages, sentence-level),
- **stats**, **tokens** (tokenize or count tokens) and **writers** (JSONL, Parquet, HF Hub).

The same pipeline runs on different **executors**: `LocalPipelineExecutor` (one machine), `SlurmPipelineExecutor` (Slurm job arrays, with dependencies between stages), `RayPipelineExecutor` (a Ray cluster) and, since v0.10 (Aug 2026, experimental), `JobsPipelineExecutor` on Hugging Face Jobs, with HF storage buckets usable as input and output folders. Each executor runs `tasks` copies of the pipeline, each on its slice of the input files.

```python
from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.readers import WarcReader
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import LanguageFilter, GopherQualityFilter
from datatrove.pipeline.writers import JsonlWriter

pipeline = [
    WarcReader("s3://commoncrawl/crawl-data/CC-MAIN-2025-51/segments/",
               glob_pattern="*/warc/*", limit=1000),
    Trafilatura(favour_precision=True),
    LanguageFilter(languages=["en"]),
    GopherQualityFilter(exclusion_writer=JsonlWriter("out/removed/gopher")),
    JsonlWriter("out/kept"),   # writes .jsonl.gz shards, one per task
]
LocalPipelineExecutor(pipeline=pipeline, tasks=64, workers=16,
                      logging_dir="logs/cc-2025-51").run()
```

Note the `exclusion_writer`: it keeps removed documents with the filter's name (rule 5). Global stages such as MinHash dedup are split into several map-like stages (signatures, buckets, clusters, filter) that exchange files on storage, so datatrove needs no shuffle service. Strength: simple, file-based, resumable, made for LLM text. Weakness: global operations are hand-built from file stages, and GPU stages are a newer, secondary feature (an inference block, which FinePDFs used to drive its GPU OCR).

### NeMo Curator

**NeMo Curator** (NVIDIA) is a GPU-first curation library for text, image, video and audio. It was rebuilt in 2025 on a **Ray-based** architecture (earlier versions used Dask), with RAPIDS (cuDF, cuML, cuGraph) for GPU dataframes, clustering and graph connected components. Its text pipeline includes exact, fuzzy (MinHash) and semantic deduplication, quality and domain classifier ensembles, and the Nemotron-CC recipe. In release 26.04 (May 2026) the Ray Data executor left experimental status and semantic dedup switched its default embedder to EmbeddingGemma-300M served by vLLM.

The case for GPUs is global stages and classifiers. The project's README reports fuzzy dedup on a RedPajama-v2 subset taking 0.65 h on 3 H100 nodes versus 10.7 h for a CPU-based alternative (about 16x faster), at about 40% lower total cost ($190 versus $315). Model-based filters (D05) also run on GPUs anyway, so a GPU cluster that already exists for training can do curation between runs.

### Spark

**Apache Spark** is the mature general-purpose engine: DataFrames, SQL, joins and shuffles that spill to disk, running on YARN or Kubernetes, and managed by every cloud. GPT-3 computed exact benchmark overlaps with Spark, and Llama 2's contamination analysis ran suffix arrays on PySpark (about seven hours on an estimated 1,500 cores, D13).

Strength: robust global operations (joins, group-bys over billions of rows, exact dedup by hash), and the best fit if you already run a data lake. Weakness: Python UDFs (user-defined functions) pay JVM-Python serialization costs, and calling GPU models or Trafilatura from Spark is awkward. Teams often use Spark for the global stages and something Python-native for the map stages.

### Ray and Ray Data

**Ray** is a Python-native distributed runtime: tasks, stateful actors and a shared object store. **Ray Data** builds streaming dataset processing on top: `read_parquet → map_batches → write_parquet`, where each stage can ask for CPUs or GPUs, and blocks stream through the stages without materializing the whole dataset. This fits the modern pipeline, where CPU stages (decompress, extract, filter) feed GPU stages (a classifier, an embedder, a VLM-OCR model, a rephraser) feed CPU stages again. DataComp-LM's reference pipeline ships Ray-based processing scripts, NeMo Curator now runs on Ray, and datatrove has a Ray executor.

```python
import ray

ds = ray.data.read_parquet("s3://bucket/extracted/")       # CPU, streaming
ds = ds.map_batches(QualityClassifier,                     # a class -> GPU actors
                    batch_size=256, num_gpus=1, concurrency=8)
ds = ds.filter(lambda row: row["quality"] > 0.5)
ds.write_parquet("s3://bucket/classified/")
```

Strength: heterogeneous CPU/GPU stages, Python everywhere. Weakness: very large shuffles and joins are less battle-tested than Spark's, and the object store needs memory tuning.

### Dask and others

- **Dask**: Python-native parallel DataFrames and bags; good for pandas-style work on a cluster. NeMo Curator used it before its Ray rewrite.
- **Dolma toolkit** (Ai2, Rust): taggers, a Bloom-filter deduper and a mixer; it built the Dolma corpora for OLMo. Ai2's newer tools (Duplodocus for dedup, `decon` for decontamination) follow the same "fast Rust binary on files" approach.
- **Data-Juicer** (Alibaba): a large library of configurable operators for LLM data, including multimodal data.
- **DuckDB and Polars**: single-machine columnar engines that are fast enough for statistics and for any dataset that fits on one big machine (often several terabytes of Parquet).

### Choosing a framework

| Need | Good default |
|---|---|
| Web text from WARC to filtered JSONL/Parquet, CPU cluster with Slurm | datatrove |
| GPU-heavy curation (classifiers, fuzzy/semantic dedup on GPUs) | NeMo Curator or Ray Data |
| Mixed CPU→GPU→CPU streaming stages, Python models | Ray Data |
| Huge joins, exact dedup by key, existing data lake | Spark |
| Ad-hoc statistics, quick audits | DuckDB or Polars |

For one person building a 30-40B model: datatrove (or Ray Data) for the map stages, the library's own MinHash for fuzzy dedup, DuckDB for statistics. Add Spark only if you need large joins you cannot express as file stages.

## Storage formats and object storage

### Raw input: WARC, WAT, WET

Common Crawl publishes each crawl in three formats. **WARC** holds full HTTP responses (headers plus raw HTML), **WAT** holds metadata and links as JSON, **WET** holds plain text that Common Crawl extracted. Numbers for the December 2025 crawl (CC-MAIN-2025-51), which the cost estimate uses: 2.16 billion pages, 364 TiB uncompressed; 100,000 WARC files totalling 79.09 TiB compressed (about 0.8 GiB each), 15.62 TiB of WAT and 6.48 TiB of WET. A year later the December 2026 crawl (CC-MAIN-2026-51) is 2.36 billion pages and 97.05 TiB of WARC, so per-crawl numbers drift; take them from the crawl you process. Every crawl since 2013 now also has a **Croissant** file (`croissant.json`, MLCommons JSON-LD; noted in the December 2026 announcement) that lists its files with sizes, checksums and license: a ready-made parent manifest.

Most quality pipelines read WARC and run their own extractor (FineWeb found Trafilatura on WARC better than the WET text). That choice multiplies the input by about 12x (79 TiB versus 6.5 TiB) and makes HTML extraction the most expensive stage (see the cost section).

### jsonl.zst

**JSON Lines** compressed with **Zstandard** is the working format for text in flight: one JSON object per line (`{"id", "text", "metadata"...}`), streaming reads and writes, human-readable with `zstdcat | head`, appendable, and any tool can read it. Zstandard is fast to decompress and compresses text well. On a 0.5 MB sample of English text wrapped in JSONL we measured a ratio of 2.9x at zstd level 3 and 3.4x at level 19 (gzip level 6: 2.9x); zstd decompresses much faster than gzip at similar ratios. Use it for intermediate stage outputs and for data exchange. Its weakness: to read one field (say, a quality score) you must parse every whole record.

### Parquet

**Parquet** is a columnar format. A file is divided into **row groups**, and inside each row group every column is stored and compressed separately, with min/max statistics per column chunk. Consequences:

- **Column projection**: reading only `url` and `quality` from a file with a large `text` column reads a small fraction of the bytes.
- **Predicate pushdown**: `WHERE quality > 0.8` can skip whole row groups using the statistics.
- **Better compression**: similar values sit together (all URLs, then all languages).

Parquet is the standard on the Hugging Face Hub and in every query engine (DuckDB, Spark, Polars, Arrow). Use it for curated, finished datasets and anything you will query or filter by metadata. Keep row groups large (tens to hundreds of MB) so reads from object storage are efficient. It is awkward to append to, so write whole files per task.

### WebDataset and MosaicML Streaming (MDS)

These formats serve the **training loader**, not the processing pipeline.

- **WebDataset**: samples stored as files inside **tar shards** (`000123.tar` containing `key.txt`, `key.json`, `key.jpg`, ...). Readers stream tar files sequentially, which is what object storage is good at. Shuffling is "shuffle the shard order, then shuffle within a buffer". Common for multimodal data.
- **MosaicML Streaming** (`StreamingDataset`, MDS format): shards plus an `index.json`, with random access to samples inside shards and local caching of downloaded shards. Its documented features match what a pretraining loader needs: **elastic determinism** ("samples are in the same order regardless of the number of GPUs, nodes, or CPU workers"), **mid-epoch resumption** in seconds, shuffle algorithms designed to limit downloads, and mixing several **streams** with `proportion`, `repeat` or `choose` per stream. It reads from S3, GCS, Azure, OCI and any S3-compatible store.

### Token formats: flat arrays and indexes

For text pretraining, most training stacks skip text formats entirely at training time and read **pre-tokenized flat arrays**:

- **Flat token array**: all token ids of a shard concatenated, each document followed by an end-of-document token, stored as raw integers and memory-mapped (`numpy.memmap`). nanoGPT stores GPT-2 tokens as `uint16`; OLMo stores `uint32` `.npy` files.
- **Megatron indexed dataset**: a `.bin` file with the tokens and an `.idx` file with each document's length and byte offset. At startup Megatron builds and caches index arrays (document order, sample boundaries, shuffle order) as `.npy` files.

Pick the integer width from the vocabulary size: `uint16` holds ids up to 65,535, so it works only for vocabularies of at most 65,536 entries. Modern tokenizers are larger (DeepSeek-V4 about 128K entries, Qwen3 about 150K, Qwen3.5 about 250K, Gemma 3/4 262K), so use `uint32`: 4 bytes per token. 15T tokens is then 60 TB of token files.

### Object storage: shard size, requests, egress

Training data lives in **object storage** (S3, GCS, Azure Blob, R2 or an on-prem S3-compatible system). Its properties shape the formats:

- **High throughput, high latency.** One request has tens of milliseconds of latency, but many parallel requests give huge aggregate bandwidth. Read large objects with many concurrent range requests.
- **Per-request prices.** At S3 Standard list prices (us-east-1), a PUT costs $0.005 and a GET $0.0004 per 1,000 requests. Storing 1 billion documents as 1 billion objects costs $5,000 in PUTs to write and $400 in GETs for every full read, plus listing pain. The same data in 10,000 shards of about 100 MB costs a few cents in requests. **Target shards of roughly 100 MB to 1 GB.**
- **Storage price.** About $0.021-0.023 per GB-month for S3 Standard (cheaper tiers for cold data). 100 TB for a month is about $2,100-2,300.
- **Egress.** Moving data out of a cloud region to the internet or another cloud costs about $0.05-0.09 per GB at list prices: 100 TB is $5,000-9,000. Common Crawl is hosted in AWS us-east-1; process it there and copy only the filtered output. Since May 2026 the crawls from April 2026 (CC-MAIN-2026-17) on are also mirrored in a Hugging Face storage bucket (`huggingface.co/buckets/commoncrawl/commoncrawl`, CDN pre-warmed for GCP US East, GCP EU West and AWS EU West); its README lists no older crawls. This gives GPU clusters outside us-east-1 a nearer copy; the announcement does not discuss fees, so check them. Check current prices before you budget; they change.
- **High-performance file systems.** Large labs put hot training data on parallel file systems close to the GPUs (Lustre, WEKA, VAST, or DeepSeek's open-source 3FS). DeepSeek reports a 240-node 3FS production cluster averaging 0.96 TiB/s of aggregate reads, with peaks of 4.67 TiB/s.

## Tokenizing at scale and shuffled token shards

### Parallel tokenization

Tokenization is a map stage. Each task reads a text shard, encodes every document, appends the end-of-document token, and writes a flat token array plus a small index (document lengths). Points that matter:

- **Use a compiled tokenizer.** tiktoken and Hugging Face `tokenizers` are Rust. On one Apple M4 Pro core, tiktoken's `o200k_base` encoded our English sample at about 19.5 MB/s, or about 5.2 million tokens/s (3.75 bytes per token). For cluster planning, budget about 1 million tokens/s per cloud vCPU to cover Python overhead, decompression, I/O and slower cores. Measure on your own data and machines.
- **Pin the tokenizer.** Store the tokenizer file's hash in every shard's metadata. A tokenizer change (even a new special token) silently invalidates every shard made with the old one.
- **Record per-source counts.** Write the number of documents and tokens per source and per shard. Mixing weights (D07) are in tokens, so you need exact token counts per source before training starts.
- **Do not pack yet.** Keep document boundaries. Packing into fixed-length sequences (and document masking) is the loader's job (M12, D09), so you can change sequence length between stages without re-tokenizing.

### Global shuffle with a two-pass bucket scatter

A model trained on data in crawl order sees one month of the web, then the next; one source, then another. Within a source you want documents in a **uniformly random order**. But a global shuffle of terabytes does not fit in memory.

The standard solution is a **two-pass external shuffle**:

1. **Scatter.** For every document, draw a bucket id uniformly at random from $\{0, \dots, B-1\}$ (seeded by the document id, so it is reproducible) and append the document to that bucket's file. Every task writes its own part of each bucket, so this is a map stage with $B$ outputs per task.
2. **Shuffle each bucket in memory.** Load one bucket (all its parts), shuffle it with a seeded permutation, write it out. Each bucket is $1/B$ of the data.

Why this is a uniform random permutation: step 1 gives every document an independent uniform bucket, and step 2 gives a uniform order inside each bucket. Concatenating the buckets is then equivalent to sorting documents by an independent uniform random key (bucket id first, then a random key within the bucket), which gives every ordering the same probability. Choose $B$ so a bucket fits in memory with room to spare.

```python
import numpy as np

def scatter(doc_ids: np.ndarray, n_buckets: int, seed: int) -> np.ndarray:
    """Reproducible bucket id per document: depends only on (seed, doc id)."""
    rng = np.random.default_rng([seed, 0])
    salt = rng.integers(1, 2**63 - 1)
    h = (doc_ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64(salt)
    return (h % np.uint64(n_buckets)).astype(np.int64)

def shuffle_bucket(docs: list, bucket: int, seed: int) -> list:
    perm = np.random.default_rng([seed, 1, bucket]).permutation(len(docs))
    return [docs[i] for i in perm]
```

(For production, use a real hash such as xxhash on the document id; the multiply-xor above is only to keep the example short.) A cheaper alternative used by many loaders is **index shuffling**: keep data in place and shuffle an index of (shard, offset) pairs, as Megatron does. It needs random reads, which is fine on a parallel file system or with locally cached shards, and expensive on raw object storage.

### Worked example: shuffled shards for 180B tokens

From the cost estimate at the end of this lesson: about 180B tokens of filtered English web text.

- **Size.** $1.8 \times 10^{11}$ tokens $\times$ 4 bytes (`uint32`) $= 720$ GB of token data.
- **Buckets.** With $B = 1{,}024$, each bucket is about 700 MB, so a worker with 16 GB of RAM shuffles one bucket at a time with ample headroom.
- **Shards.** Write each shuffled bucket as one shard of about 700 MB: inside the 100 MB-1 GB target for object storage.
- **Sequences.** At a sequence length of 8,192 tokens, the loader will cut about $1.8 \times 10^{11}/8{,}192 \approx 22$ million sequences from this source.
- **Tokenization time.** At the planning rate of $10^6$ tokens/s per vCPU: $1.8 \times 10^5$ vCPU-seconds $= 50$ vCPU-hours. On 200 vCPUs that is 15 minutes. Tokenizing is cheap; the time goes into reading and writing data.

## Data loaders

### What deterministic resumption needs

Training a 30-40B model takes weeks and will be interrupted: node failures, preemption, planned restarts. After a restart the loader must continue **exactly** where it stopped: no sample seen twice, none skipped. Otherwise you get silent epoch bugs (some data repeated, some never seen), and you cannot reproduce a loss spike by replaying its batch.

Deterministic resumption needs:

1. **A pure function from step to data.** Global sample $i$ (or batch $j$) must be a function of the seed, the dataset version and $i$ only, not of worker timing, file listing order or the number of workers.
2. **Small state.** Then the checkpoint needs only (seed, dataset manifest hash, number of samples consumed). Restoring is O(1): compute where sample $i$ lives and start there.
3. **No hidden randomness.** Every random choice (shuffles, mixing, sequence cropping) is seeded from (seed, epoch, index), never from a global RNG whose state depends on history.

Streaming loaders with internal buffers (shuffle buffers, prefetch queues) break rule 1 unless their state is saved too. PyTorch's `torchdata` `StatefulDataLoader` adds `state_dict()`/`load_state_dict()` to save that state; index-based loaders avoid the problem by design.

### Index-based sampling

The design used by Megatron-LM, OLMo-core and MosaicML Streaming: before training, compute an index array that maps each global sample number to where its tokens live.

1. List the source's documents in a fixed order (from the manifest).
2. Concatenate them logically and cut into sequences of length $L + 1$ tokens (inputs plus the shifted target); store (document, offset) for each sequence start.
3. Shuffle the sequence index with a seeded permutation per epoch.
4. Sample $i$ is `sequence_index[perm[i]]`. Reading it is a memory-mapped slice.

The index arrays are small (a few bytes per sequence: 22M sequences need well under 1 GB) and are cached to disk. Resuming at sample $i$ is free.

### Mixing by weights at load time

You will train on several sources (web, code, math, multilingual, synthetic, long documents) with weights that change between stages (D07). There are two ways to mix:

- **Mix offline**: write one big pre-mixed dataset. Simple, but every new mixture means rewriting terabytes.
- **Mix at load time**: keep one tokenized dataset per source, and let the loader interleave them by weight. A new mixture is a config change. This is the standard in 2025-2026 stacks (OLMo-core's mix files, Megatron's blended datasets, MosaicML streams).

Load-time mixing must hit the weights exactly *and* be deterministic. Random sampling of a source per sample hits the weights only on average, and its state is history-dependent. Megatron's **blended dataset** uses a deterministic greedy rule instead: for sample $i$, pick the source whose count is furthest below its target.

$$
k_i = \arg\max_k \big( w_k\,(i+1) - c_k(i) \big),
$$

where $w_k$ is source $k$'s weight (weights sum to 1) and $c_k(i)$ is the number of samples already taken from source $k$ before sample $i$. After any prefix of $n$ samples, every source is within about one sample of $w_k n$. (Megatron's C++ helper uses $\max(i, 1)$ where we write $i+1$; the order of the first few samples differs slightly, the guarantee is the same.)

```python
def blend(weights: list[float], n: int) -> list[tuple[int, int]]:
    """Megatron-style blending: (source, index within source) for samples 0..n-1."""
    counts = [0] * len(weights)
    out = []
    for i in range(n):
        k = max(range(len(weights)), key=lambda j: weights[j] * (i + 1) - counts[j])
        out.append((k, counts[k]))
        counts[k] += 1
    return out

order = blend([0.6, 0.3, 0.1], 10)
# sources: [0, 1, 0, 2, 0, 1, 0, 0, 1, 0] -> 6 / 3 / 1 after 10 samples
```

The pair (source $k$, index within source) then goes through that source's own index-based sampler, so the whole pipeline stays a pure function of $i$. Megatron computes the blending arrays once (in a C++ helper) and caches them.

### Epochs per source

The weight sets how many times each source repeats. If source $k$ has $S_k$ unique tokens, weight $w_k$, and the stage trains on $T$ tokens, the number of epochs over source $k$ is

$$
e_k = \frac{w_k\,T}{S_k}.
$$

**Worked example.** A 32B model trains on $T = 15$T tokens. A high-quality math source has $S = 150$B tokens and weight $w = 0.04$: $e = 0.04 \times 15\text{T}/150\text{B} = 4$ epochs. Data-constrained scaling results (D07) suggest about 4 epochs is close to the useful limit. If you raise the weight to 0.08 you get 8 epochs and should expect diminishing returns and more memorization. Compute $e_k$ for every source before each stage starts; a typo in a weight can mean 40 epochs of a small source. Kimi K2.5 reports capping epochs per source for this reason.

### Changing the number of GPUs mid-run

You may restart on a different number of nodes. If the global order depends only on $i$, each data-parallel rank $r$ of $R$ reads samples $\{jG + r\,G/R, \dots\}$ of global batch $j$ (with $G$ the global batch size in samples), and a change of $R$ changes only which rank reads which sample, not the sequence of global batches. That is MosaicML's "elastic determinism". If your global batch size changes too (batch-size warmup, M12), count consumed *samples*, not steps, in the checkpoint.

## Provenance, versioning, lineage, data cards

### Per-document metadata

Every document should carry, from the first stage to the token shards (as an id that can be looked up):

- a stable **document id** (for example a hash of URL plus crawl id, or of the content),
- the **source**: URL, crawl id, WARC file name and byte offset (so the original response can be re-fetched),
- **license** or terms where known (D02), and the date fetched,
- the site's **AI-use signals at crawl time**, with the snapshot date: robots.txt rules, any IETF AIPREF preference (draft vocabulary, revision 09 of Dec 2026: `train-ai`, `ai-use` and `search` set to `y` or `n`, where a `Disallow` names a crawler but `train-ai=n` names a use), and any RSL licence that a robots.txt `License:` line points to (RSL 1.0 terms such as `ai-train` or `ai-input`). AIPREF is still an Internet-Draft and RSL an industry specification, but you cannot recover past signals later,
- **scores and tags** from every filter and classifier (language and confidence, quality scores, PII flags, toxicity, duplicate-cluster id),
- the **pipeline version** that produced it.

Keep this metadata in Parquet next to the text; drop it only in the final token shards, which keep the document id in their index.

### Versioned manifests and lineage

A **dataset version** is a manifest: the list of files with their checksums (for example SHA-256), sizes, and document and token counts, plus the parent manifest(s), the code commit and the full config. The hash of the manifest is the version id. Training configs reference that id, never a directory path.

```json
{
  "name": "web-en-filtered",
  "version": "sha256:4be1...",
  "parents": ["sha256:91ac... (cc-2025-51 extracted)"],
  "code": "git:3f2c9e1",
  "config": {"lang": "en", "lang_min_score": 0.65, "minhash": {"ngram": 5, "bands": 14, "rows": 8}},
  "files": [{"path": "s3://bucket/web-en/00000.parquet", "sha256": "...", "docs": 102311, "tokens": 98114392}],
  "totals": {"docs": 182344101, "tokens": 179679538692}
}
```

**Lineage** is the graph of these manifests: which inputs, code and config produced which outputs. With it you can answer "which training runs used data from this domain?" and "which filter version produced the shard behind this loss spike?". Tools that help: object versioning or table formats (Apache Iceberg, Delta Lake), lakeFS or DVC for git-like dataset versions, Hugging Face Hub dataset revisions; a manifest file in object storage plus a git repo of configs is enough for one person. OLMo 3 publishes its mixes in OLMo-core as plain mix files (source label plus token-file path per line), a minimal version of this idea; add checksums and counts to make them true manifests.

### Data cards and the EU training-data summary

A **data card** (or datasheet) documents a dataset for people: motivation, sources and collection dates, processing steps and filter thresholds, composition (tokens per source and language), known biases and gaps, licensing, PII handling, intended and out-of-scope uses, and maintenance. The templates are Gebru et al.'s "Datasheets for Datasets" (2018) and Google's "Data Cards" (Pushkarna et al., 2022). If the manifests carry per-source counts, most of the composition section can be generated.

Regulation now asks for this. Under the EU AI Act, providers of general-purpose AI models must publish a summary of training content using the European Commission's template (published 24 July 2025); the obligation applies from 2 August 2025, models already on the market have until 2 August 2027, and from 2 August 2026 the AI Office can enforce it (request documentation, require fixes, fine). If you may release in the EU, keep provenance good enough to fill that template: sources by type, the main datasets, crawled domains, and how you handled opt-outs.

### Takedown requests

You will receive requests to remove data: a website opting out, a copyright claim, personal data. To act on them you need to find every document from a URL or domain in every dataset version, know which models were trained on those versions, and produce a new version without them. This is only possible with per-document source metadata and lineage. Keep an index from domain to document ids, and record removals as a filter with its own version, so the removal is reproducible.

## Infrastructure beyond text pipelines

Three kinds of infrastructure beyond CPU text filtering now sit in the data budget of a frontier-class model:

- **GPU OCR for PDFs** (D03, D06). DeepSeek-OCR reports over 200,000 pages per day on one A100-40G when used to generate training data. At that rate, 100 million PDF pages take $10^8 / 2 \times 10^5 = 500$ A100-days, about 12,000 GPU-hours. FinePDFs routes born-digital PDFs to a CPU extractor (Docling) and only scanned ones to a GPU OCR model, which cuts this cost a lot. OLMo 3 got 805B tokens (13.6% of its mix) from PDFs processed with olmOCR.
- **Sandboxes for RL environments** (D12, M17). Agentic RL needs thousands of isolated environments that install dependencies and run tests. DeepSeek-V4's DSec platform runs "hundreds of thousands of concurrent sandbox instances" on four substrates (function call, container, microVM, full VM); Kimi K2 reports more than 10,000 concurrent coding sandboxes. Environment images are data too: version them, record their build logs, and keep them out of reach of the eval sets (D13). Validate them like any other data before use. Prime Intellect (Jul 2026), assembling about 365,000 agentic tasks, ran two checks on a SWE dataset before making it a default: a **no-op** run (tests must fail with zero edits) and a **gold-patch** run (tests must pass with the reference fix; failures retried up to 10 times to separate flaky tasks from broken ones). The drops after validation and filtering are large: SWE-rebench-V2 went from 32,079 to 6,275 tasks and Multi-SWE from 4,703 to 2,232. Store the verdict per task in the manifest, like a filter's removals.
- **LLM rephrasing as a pipeline stage** (D08). Hugging Face's FinePhrase (Apr 2026, COLM 2026) rewrote each of about 339 million FineWeb-Edu documents (its 350B-token sample) four times, as an FAQ, a table, math problems and a tutorial, with SmolLM2-1.7B-Instruct: about 486B generated tokens, and the paper finds no gain from generators above 1B parameters. At about $2N$ FLOPs per token for an $N$-parameter model, the output costs $2 \times 1.7 \times 10^9 \times 4.86 \times 10^{11} \approx 1.7 \times 10^{21}$ FLOPs, and reading the inputs (about $4 \times 350$B tokens, before truncation) adds about $4.8 \times 10^{21}$ more: about 0.2% of the 32B pretraining budget below. The infrastructure is a batch-inference stage (datatrove's vLLM/SGLang inference block, Ray Data or Curator) with the same shards, idempotent tasks and manifests as the rest of the pipeline; record the generator, prompt and source document id for every output.

## Cost and time for ~100 TB of raw web data

### Inputs

Assume "100 TB of raw web data" means 100 TB (decimal) of compressed WARC files from Common Crawl, read in AWS us-east-1.

- One recent crawl (December 2025) is 79.09 TiB $= 87.0$ TB of WARC for 2.16 billion pages. So 100 TB is about 1.15 crawls, or about **2.48 billion pages**. The average page record is about 185 KB uncompressed.
- **Extraction cost, measured.** Trafilatura took about 47 ms per page on one Apple M4 Pro core, on a small sample of real pages averaging 232 KB of HTML. A cloud vCPU is a hyperthread on a slower server core, so plan with **100 ms per page per vCPU**.
- **Yield.** FineWeb (v1) got 15T tokens from 96 crawls, about 156B tokens per crawl after filtering and per-crawl dedup. So expect about $1.15 \times 156\text{B} \approx 180$B tokens.
- **Prices (assumptions, check current ones).** About $0.02 per vCPU-hour on spot or preemptible instances and $0.045 on-demand; $2-3 per H100-hour; S3 prices from the storage section.

### Stage by stage

| Stage | Work | Estimate |
|---|---|---|
| Read WARC | 100 TB in-region; ~115,000 objects of ~0.87 GB | about $0.05 in GET requests; no transfer cost in-region |
| Extract HTML to text | 2.48B pages × 100 ms | ~69,000 vCPU-hours |
| Language ID + heuristic filters | +20% of extraction (assumption) | ~14,000 vCPU-hours |
| MinHash signatures + bucketing | +10% (assumption); ~500M docs survive filters, 112 hashes × 4 B = 224 GB of signatures to shuffle | ~7,000 vCPU-hours |
| GPU quality classifier | ~500M docs; a ~100M-parameter encoder at 512 tokens is about $10^{11}$ FLOPs per doc, ~3,000 docs/s per H100 (assumption) | ~46 H100-hours |
| Decontamination scan | 180B tokens through a hash-set index (D13) | a few vCPU-hours |
| Tokenize + bucket shuffle | 180B tokens at $10^6$ tokens/s/vCPU | ~50 vCPU-hours |
| Store outputs | ~720 GB of `uint32` tokens, ~250 GB of zstd Parquet text and metadata, a few TB of intermediates | ~$100 per month |

### A cost model in code

```python
def web_cost(warc_tb: float = 100.0, ms_per_page: float = 100.0,
             vcpu_hour_usd: float = 0.02, gpu_hour_usd: float = 2.5,
             vcpus: int = 2000) -> dict[str, float]:
    tb_per_crawl = 79.09 * 2**40 / 1e12             # CC-MAIN-2025-51 WARC size in TB
    crawls = warc_tb / tb_per_crawl
    pages = 2.16e9 * crawls
    extract_h = pages * ms_per_page / 1000 / 3600
    cpu_h = extract_h * (1 + 0.20 + 0.10)            # + filters + MinHash (assumed)
    docs_kept = 0.2 * pages                          # survive heuristics (assumed)
    gpu_h = docs_kept / 3000 / 3600                  # classifier, docs/s per GPU (assumed)
    tokens = 15e12 / 96 * crawls                     # FineWeb v1 yield per crawl
    return {"pages_B": pages / 1e9, "tokens_B": tokens / 1e9,
            "cpu_hours": cpu_h, "gpu_hours": gpu_h,
            "usd": cpu_h * vcpu_hour_usd + gpu_h * gpu_hour_usd,
            "wall_hours": cpu_h / vcpus}

print(web_cost())
# pages_B 2.48, tokens_B 180, cpu_hours ~89,700, gpu_hours ~46, usd ~1,910, wall_hours ~45
```

So one pass over 100 TB of WARC costs on the order of **90,000 vCPU-hours and $2,000-4,000 in compute** (spot versus on-demand), and takes about **two days on 2,000 vCPUs**. Scaling linearly to the roughly 96 crawls behind a FineWeb-sized corpus gives about 7.5 million vCPU-hours, roughly $150,000 at spot prices. That is real money, but only about 2% of the GPU cost of pretraining a 32B dense model on 15T tokens ($6 \times 32\text{B} \times 15\text{T} \approx 2.9 \times 10^{24}$ FLOPs; at 37% MFU and goodput 0.8, about 2.7 million paid H100-hours or $7M; M12).

### What dominates

- **HTML extraction dominates compute**, by an order of magnitude over everything else. Choices that change it: extracting only pages that pass a cheap URL and language pre-filter, using a faster extractor, or starting from WET text (12x less input, lower quality).
- **Reruns dominate the real budget.** You will tune filters and rerun stages several times. Keep stage outputs so a change to a late filter does not rerun extraction.
- **Egress can exceed compute.** Copying the 100 TB raw input out of AWS would cost $5,000-9,000, more than processing it. Process where the data lives, move only the filtered output (about 1% of the input bytes).
- **Engineering time dominates everything.** Global stages (dedup, shuffle) and debugging of failed tasks take most of the calendar time. Idempotent tasks, completion markers and kept removals (the design rules) are what make the two-day estimate real.
- **GPU stages are small** at this scale unless you add VLM-OCR for PDFs, LLM rephrasing, or LLM-based annotation of every document (D05), which can each cost thousands of GPU-hours.

## How frontier labs do it

- **Hugging Face** built FineWeb (2024), FineWeb2 and FinePDFs (2025) with datatrove, mostly as CPU map stages; FinePDFs adds an XGBoost router that sends born-digital PDFs to CPU Docling and scanned PDFs to GPU OCR. In 2026 it generated FinePhrase (486B rephrased tokens) with datatrove's inference block, and datatrove gained an executor for HF Jobs that reads and writes HF storage buckets, the same storage that now mirrors the 2026 Common Crawl crawls.
- **NVIDIA** built Nemotron-CC with NeMo Curator and rebuilt Curator on Ray with GPU dedup and classifiers (2025). Its Dec 2026 catalog "Open Data Behind Nemotron Models" is a detailed public data inventory for a 2026 model family: 72 Hugging Face datasets behind seven Nemotron 3/3.5 models (3 Nano and Super trained on about 25T tokens, 3 Ultra on about 20T, of which Nemotron-CC is 9.1T). Each dataset card names the models it trained, its creation and license, and the generator model for synthetic chat data; images ship as annotations plus pointers. NVIDIA states the release is "a subset" of the training data, which is the honest way to publish a data card when not everything can be released.
- **Ai2** processed Dolma 3 for OLMo 3 (Nov-Dec 2025) with open tools: 38.7B to 9.7B documents through exact and MinHash dedup (Duplodocus, Rust) and suffix-array substring dedup (bsade, C++), decontamination with `decon` (Rust), PDFs with olmOCR, and published the training mixes as mix files in OLMo-core (one source label and token-file path per line).
- **DeepSeek** open-sourced the 3FS parallel file system (2025) that feeds its training and inference, and for V4 (2026) runs the DSec sandbox platform with hundreds of thousands of concurrent sandboxes for agentic RL. V4 trained on 32-33T tokens with a sequence-length schedule from 4K to 1M and sample-level attention masking across packed documents: loader features, not just data.
- **Meta** used PySpark on about 1,500 cores to run token-level contamination analysis for Llama 2 (2023), the clearest published example of a global stage on Spark.
- **Mixing at load time from per-source tokenized datasets** is the norm in open stacks: Megatron-LM blended datasets, OLMo-core mixes, MosaicML Streaming streams. Labs report exact token counts per source and stage (for example SmolLM3, OLMo 3), which is only possible with per-source manifests.
- **Provenance for regulation and consent** became concrete in 2025-2026: the EU's training-data summary template applies from August 2025 and the AI Office can enforce it from August 2026, while the IETF AIPREF draft and RSL 1.0 give sites machine-readable, per-use preferences and licence terms that crawlers should log per document.

## Common mistakes and misconceptions

- "Store each document as its own object; S3 scales." → Per-request prices and latency punish small objects: 1 billion objects cost $5,000 in PUTs and $400 per full read. Use 100 MB-1 GB shards.
- "Shuffle with a 10,000-document buffer while streaming; that is random enough." → A small buffer only reorders nearby documents, so the model still sees data in crawl or source order. Do a real global shuffle (bucket scatter or index shuffle) before training.
- "Save the step number; the loader will find its place." → Only if the global sample order is a pure function of (seed, dataset version, sample index). Buffers, worker timing and unseeded RNGs break it. Save consumed samples and the manifest hash, and use index-based sampling.
- "Pre-mix the corpus once to the target weights." → Each new mixture then rewrites terabytes, and you will change mixtures between stages. Tokenize per source and mix at load time with a deterministic blend.
- "`uint16` halves storage." → Only for vocabularies up to 65,536 entries. With 128K-262K vocabularies, ids above 65,535 wrap around silently and corrupt the data. Use `uint32`.
- "Compute is the main cost of data processing." → At 100 TB, compute is a few thousand dollars; egress out of the cloud region, reruns and engineering time are bigger. Process data where it lives and keep stage outputs.
- "We can document the data at release time." → Provenance not recorded during processing cannot be reconstructed. Carry source URL, crawl id, filter scores and pipeline version per document from the first stage.
- "Removed documents are garbage; delete them." → Keep removed ids with the reason. You need them to measure filter precision, undo a bad filter, and prove a takedown was applied.

## Read more

- [huggingface/datatrove](https://github.com/huggingface/datatrove) — the pipeline library behind FineWeb; read the examples folder for full CC processing and MinHash.
- [NVIDIA-NeMo/Curator](https://github.com/NVIDIA-NeMo/Curator) — GPU-accelerated curation on Ray, with the fuzzy-dedup benchmarks quoted here.
- [Penedo et al., 2024, "The FineWeb Datasets"](https://arxiv.org/abs/2406.17557) — the processing choices and ablations behind a 15T-token web corpus.
- [Soldaini et al., 2024, "Dolma: an Open Corpus of Three Trillion Tokens"](https://arxiv.org/abs/2402.00159) — the Dolma toolkit and an open end-to-end pipeline.
- [Li et al., 2024, "DataComp-LM"](https://arxiv.org/abs/2406.11794) — a reproducible data pipeline benchmark with Ray-based processing code.
- [MosaicML Streaming documentation](https://docs.mosaicml.com/projects/streaming/en/stable/) — elastic determinism, mid-epoch resumption and stream mixing.
- [Common Crawl: December 2025 crawl archive](https://commoncrawl.org/blog/december-2025-crawl-archive-now-available) — the WARC, WAT and WET sizes used in the cost estimate.
- [Common Crawl: December 2026 crawl archive](https://commoncrawl.org/blog/december-2026-crawl-archive-now-available) — the newest crawl's sizes and the per-crawl Croissant files with checksums and license.
- [NVIDIA, 2026, "Open Data Behind Nemotron Models"](https://huggingface.co/blog/nvidia/open-data-behind-nemotron-models) — a 2026 model family's public data inventory; a template for your own data card.
- [IETF AIPREF vocabulary draft](https://datatracker.ietf.org/doc/draft-ietf-aipref-vocab/) — the per-use `train-ai` / `ai-use` / `search` preferences your crawler should record.
- [deepseek-ai/3FS](https://github.com/deepseek-ai/3FS) — an open parallel file system for training data, with production throughput numbers.
- [European Commission: template for the public summary of training content](https://digital-strategy.ec.europa.eu/en/news/commission-presents-template-general-purpose-ai-model-providers-summarise-data-used-train-their) — what EU-released models must disclose about their data.

## Key terms

- **Map stage** — a processing step that handles each document independently; parallel by shard.
- **Global stage** — a step that needs many documents together (dedup, shuffle, statistics) and moves data between workers.
- **Shard** — one file of a dataset, sized for efficient storage and parallel work (about 100 MB-1 GB).
- **Idempotent task** — a task that gives the same output when rerun, so failed or preempted tasks can be retried safely.
- **Manifest** — a file listing a dataset version's files, checksums, counts, parents, code and config; its hash is the version id.
- **Lineage** — the graph of which inputs, code and configs produced which dataset versions and which models used them.
- **WARC / WAT / WET** — Common Crawl's raw HTTP responses / metadata and links / extracted plain text.
- **jsonl.zst** — JSON Lines compressed with Zstandard; the row-oriented working format for text.
- **Parquet** — a columnar file format with row groups, per-column compression and statistics.
- **WebDataset** — samples stored as files inside tar shards for sequential streaming.
- **MDS (MosaicML Streaming)** — a sharded format and loader with elastic determinism, mid-epoch resumption and stream mixing.
- **Flat token array** — concatenated token ids of many documents, memory-mapped at training time, with an index of document boundaries.
- **Two-pass bucket shuffle** — scatter documents to random buckets, then shuffle each bucket in memory, giving a uniform global permutation.
- **Elastic determinism** — the same global sample order regardless of the number of GPUs or workers.
- **Blended dataset** — load-time mixing that picks, for each sample, the source furthest below its target weight.
- **Data card** — human-readable documentation of a dataset's sources, processing, composition, licensing and limits.
- **Egress** — data transfer out of a cloud region, billed per GB.
