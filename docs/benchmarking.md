# Benchmarking

This page shows how to measure Jasper's construction throughput, query throughput (QPS) and recall. It covers two code lines:

- **`main`**: conventional beam search, RaBitQ-quantized search, and the update path (insert / delete / consolidate / compact).
- **[`directional-beam-search`](https://github.com/zikunw/jasper/tree/directional-beam-search)**: directional beam search (DBS), which scores graph edges with a cheap per-edge estimator (LSH, PQ or RaBitQ) before it computes exact distances.

All examples use **Deep** (96-dim `float32`, L2) at two scales: **deep10M**, which fits in GPU memory, and **deep1B**, which does not.

## Datasets

### File formats

Jasper reads the same binary layouts as [big-ann-benchmarks](https://github.com/harsha-simhadri/big-ann-benchmarks), so `.fbin` / `.u8bin` files and their ground truth work as-is.

| File | Layout (little-endian) |
|---|---|
| Vectors / queries | `[uint32 n][uint32 dim]`, then `n * dim` values (`float32` or `uint8`, row-major) |
| Ground truth | `[uint32 n_queries][uint32 k]`, then `n_queries * k` `uint32` ids, then `n_queries * k` `float32` distances |

The ground-truth file must hold at least as many neighbors as the `k` you search with. Searching with `-k 100` needs ground truth with `k >= 100`.

### Getting Deep

The big-ann-benchmarks tooling downloads Deep1B, its 10K public queries and ground truth. It also downloads a 10M crop of the base set together with that crop's ground truth:

```bash
git clone https://github.com/harsha-simhadri/big-ann-benchmarks
cd big-ann-benchmarks
python create_dataset.py --dataset deep-10M
python create_dataset.py --dataset deep-1B     # ~360 GB base file
```

If you have a base file but no ground truth, for example a crop of your own, generate the ground truth with Jasper. Exact k-NN runs on the GPU in batches:

```bash
python example/groundtruth.py $DEEP10M $QUERIES $GT10M -k 100 --dtype f32
```

The rest of this page uses these variables. Point them at your own files:

```bash
export DEEP10M=/data/deep/deep10M.fbin           # 10M x 96 float32
export DEEP1B=/data/deep/base.1B.fbin            # 1B  x 96 float32
export QUERIES=/data/deep/query.public.10K.fbin  # 10K x 96 float32
export GT10M=/data/deep/gt/deep-10M              # ground truth vs. deep10M
export GT1B=/data/deep/gt/deep-1B                # ground truth vs. deep1B
```

The following flags stay the same for every Deep command: `-t float` (on-disk dtype; vectors are stored as fp16 internally), `-d l2`, and `--dim 96`. The Python scripts take `--dtype f32` instead of `-t float`.

## Build the benchmark binaries

The command-line tools are built by default (`JASPER_BUILD_CMD=ON`) and land in `build/bin/`:

```bash
cmake -B build -DJASPER_BUILD_CMD=ON -DJASPER_BUILD_FFI=ON
cmake --build build -j
```

!!! warning "Compile for the GPU you benchmark on"
    On `main`, each CLI target sets its own architecture list in `CMakeLists.txt` (`sm_89`, `sm_90` and `sm_120`, plus `sm_80` for a few), and `-DCMAKE_CUDA_ARCHITECTURES` has no effect on it. For any other GPU, edit that target's `CUDA_ARCHITECTURES` property. On the `directional-beam-search` branch, the targets follow `-DCMAKE_CUDA_ARCHITECTURES=<arch>`, which defaults to `120`; pass `90` for H100/H200. A build that doesn't match your GPU may be JIT-compiled from PTX or fail to load, and its numbers will not be representative.

## Benchmarking on `main`

### deep10M: build, then sweep beam widths

Build a degree-64 index and save it:

```bash
./build/bin/create_index \
    -f $DEEP10M -t float -d l2 --dim 96 \
    -n 64 -a 1.2 -w 10GB \
    -i deep10M_r64.graph
```

`-n` is the graph degree R (32 or 64), `-a` the pruning factor alpha, and `-w` the device-memory budget for the construction workspace. `create_index` does not report timings. For construction throughput, use the `[INSERT]` line of [`bench_all`](#deep10m-updates-insert-delete-append), which times the build alone.

Load the index and sweep beam widths:

```bash
./build/bin/run_query \
    -i deep10M_r64.graph -q $QUERIES -g $GT10M \
    -t float -d l2 --dim 96 -n 64 -k 10 \
    -b 16:128 32:128 64:128 128:256 256:512
```

Each `-b` entry is a `beam_width:limit` pair, one benchmark round per pair. The default sweep uses limit 128 for widths up to 64 and twice the width above that. `run_query` does one untimed warmup round first. Each timed round covers one batched search over all queries, timed with CUDA events, and prints:

```text
  beam_width=64 limit=128 duration=...ms throughput=... QPS
  Recall@10: 0.9...
```

For 100@100 recall, pass `-k 100` with ground truth that has at least 100 neighbors. Use beam widths of at least 100 (for example `-b 128:256 256:512`).

**RaBitQ search.** Add `--rabitq_bits 4` (accepted values are 1, 2, 4 and 8). `run_query` quantizes the loaded graph's vectors, walks the graph using RaBitQ distance estimates, and reranks the final beam exactly. The timed region includes rotating the queries.

**From Python.** The same sweep, through the Python bindings:

```bash
# build + search in one pass (optionally save the index)
python example/graph.py --vectors $DEEP10M --queries $QUERIES --groundtruth $GT10M \
    --dtype f32 --n-neighbors 64 -k 10 --out_index deep10M_r64.graph

# load a saved index and sweep beam widths (add --rabitq-bits 4 for RaBitQ)
python example/query.py --graph deep10M_r64.graph --queries $QUERIES --groundtruth $GT10M \
    --dim 96 --dtype f32 --n-neighbors 64 -k 10 --beam-widths 16 32 64 128 256
```

Both scripts default to `-k 1`, so pass `-k` explicitly.

### deep10M: updates (insert, delete, append)

`bench_all` builds a graph and runs queries in one process. It then times each update operation on that live graph: `mark_deleted` on a random fraction of vectors, `consolidate`, `compact`, and an `append`. After each step it re-measures recall over the live vectors.

```bash
./build/bin/bench_all \
    -b $DEEP10M -q $QUERIES -g $GT10M \
    -t float --dim 96 -k 10 --beam_width 64 \
    --delete_fraction 0.05 --n_append 100000
```

`bench_all` is compiled for a single configuration (R = 64, L2). It prints one tagged line per step:

```text
[INSERT]  construct 10000000 vectors: ... ms  (... vec/s)
[QUERY ]  bw=64: ... ms, ... QPS, recall@10=...
[DELETE]  mark_deleted 500000 ids: ... ms | query ... QPS live_recall=... viol=0
[DELETE]  consolidate: ... ms
[DELETE]  compact 10000000->9500000: ... ms
[APPEND]  append 100000 vectors: ... ms  (... vec/s)
```

These are the numbers in the README's nightly results table. `viol` counts deleted ids that search still returned, and it should be 0.

### deep1B: sharded build, host-resident query

At 1B vectors, construction is split into partitions. `create_scale_index` builds each contiguous partition on the GPU in turn and moves it to pinned host memory. It then merges the partitions into one graph.

```bash
./build/bin/create_scale_index \
    -f $DEEP1B -t float -d l2 -n 64 -a 1.2 \
    --n_parts 16 -w 10GB \
    -i deep1B_r64.graph
```

- **`--n_parts`.** One partition (about `N / n_parts` vectors) plus the workspace has to fit in device memory. Start with 16 on a 96 GB card and raise it if construction runs out of memory.
- **Host RAM.** The build needs several hundred GB of host RAM. The fp16 vectors alone take 192 GB of pinned memory.
- **Smaller scales.** `--n_vector 100000000` builds from the first 100M vectors, which is useful for a scaling ladder. Each prefix needs its own ground truth.

A 1B index does not fit on the GPU, so query it from host memory. On `main`, the host-memory query path is exposed through Python:

```bash
python example/query.py --graph deep1B_r64.graph --queries $QUERIES --groundtruth $GT1B \
    --dim 96 --dtype f32 --n-neighbors 64 -k 10 \
    --beam-widths 16 32 64 128 256 --on_host
```

With `--on_host`, every graph hop crosses PCIe. Don't compare this QPS with a device-resident run.

## Benchmarking directional beam search (`directional-beam-search` branch)

Directional beam search lives on its own branch. Check it out in a separate worktree so that its build doesn't overwrite your `main` build:

```bash
git fetch origin directional-beam-search
git worktree add ../jasper-dbs directional-beam-search
cd ../jasper-dbs
cmake -B build -DJASPER_BUILD_CMD=ON -DCMAKE_CUDA_ARCHITECTURES=90   # your GPU
cmake --build build -j
```

The branch adds three things:

- `run_query` flags that select an edge estimator.
- A sharded builder, `create_diskann_index`, that can store the estimator codes inside the index.
- Slurm sweeps under `sbatch/`.

### Estimators and `--k_ranks`

| Flag | Estimator | What `--k_ranks` sets |
|---|---|---|
| `--lsh` | Cross-polytope LSH | Number of LSH ranks |
| `--pq` | Product quantization (ADC) | Number of PQ subquantizers M |
| `--rabitq` | 1-bit RaBitQ on a projection | Projected dimension `rq_dim = 8 * k_ranks` |
| *(none)* | Conventional beam search | n/a (the exact-distance baseline) |

`--k_ranks` sets the per-edge byte budget of all three estimators, so sweeping it over 4, 8 and 16 shows how each estimator uses extra bytes. For Deep (dim 96), all three values are valid for every estimator, with two caveats:

- PQ needs the padded dimension (96) to be divisible by M.
- RaBitQ at `k_ranks=16` gives `rq_dim = 128 > 96`, so it codes all 96 dimensions and the remaining bits stay unused. Expect the same recall as `k_ranks=8` at more bytes.

On this branch, the largest search width is 2048 and the beam width plus 64 must stay below it. That makes `1982:2048` the widest valid `-b` entry.

### deep10M: one plain graph, codes built at load

The fairest way to compare estimators is to search one graph with every estimator. When you run `run_query` without `--prepopulated`, it does the following at load time:

1. Rotates the stored vectors.
2. Trains the estimator (PQ codebooks, LSH calibration).
3. Fills in the per-edge codes.
4. Searches.

A single plain index therefore serves every (estimator, `k_ranks`) cell, and any recall difference comes from the estimator alone.

```bash
# plain graph, no estimator payload
./build/bin/create_index -f $DEEP10M -t float -d l2 --dim 96 -n 64 -a 1.2 -w 10GB \
    -i deep10M_r64.graph

B="16:128 32:128 64:128 128:256 256:512 512:1024 1024:2048 1982:2048"
COMMON="-i deep10M_r64.graph -q $QUERIES -g $GT10M -t float -d l2 --dim 96 -n 64 -k 10"

./build/bin/run_query $COMMON -b $B                          # conventional baseline
for k in 4 8 16; do
  ./build/bin/run_query $COMMON --lsh    --k_ranks $k -b $B
  ./build/bin/run_query $COMMON --pq     --k_ranks $k -b $B
  ./build/bin/run_query $COMMON --rabitq --k_ranks $k -b $B
done
```

The stored vectors and queries are rotated with seed 42 by default (`--rotate_seed`). The estimators rely on this rotation for their accuracy, so leave it on. `--no_rotate` exists for `--lsh` ablations. Each invocation reloads the index and rebuilds its codes, and at this scale that dominates the run time, not the search.

**Python.** The branch's `Graph.build` takes `build_lsh=True` / `build_pq=True` with `k_ranks=`. Search the result with `g.directional_search()` (LSH) or `g.pq_search()` (PQ). A graph built with either flag rejects plain `g.search()`.

### deep1B: codes stored in the index

At 1B, recomputing the codes for every run is too expensive. `create_diskann_index` builds a DiskANN-style shard-and-merge graph and stores the estimator codes in the index file:

1. Assigns every vector to `--n_dup` shards.
2. Builds each shard on the GPU at degree `--r_intermediate`.
3. Fills in each shard's codes as it goes.
4. Merges the shards to degree `--r_final`.

```bash
./build/bin/create_diskann_index \
    -f $DEEP1B -t float -d l2 --dim 96 \
    --r_intermediate 64 --r_final 64 --n_dup 2 -a 1.2 \
    --n_parts 32 -w 10GB \
    --pq --k_ranks 4 \
    -i deep1B_r64_pq4.graph
```

Query it with `--prepopulated` so that `run_query` reads the stored codes instead of rebuilding them. The index is too large for the card, so add `--on_host`:

```bash
for k in 10 100; do
  ./build/bin/run_query -i deep1B_r64_pq4.graph -q $QUERIES -g $GT1B \
      -t float -d l2 --dim 96 -n 64 -k $k \
      --pq --prepopulated --k_ranks 4 --on_host \
      -b 128:256 256:512 512:1024 1024:2048 1982:2048
done
```

Without an estimator flag, the same command runs the conventional baseline on the same graph. `run_query` reads the prerotation from the index and rotates the queries to match.

Things to check before launching a 1B build:

- **Host RAM is the binding constraint.** At 1B, R = 64 with PQ, the builder holds about 787 GiB, 178 GiB of it pinned. Adding LSH on top does not fit on a 1 TB node, so use R = 32 (`--r_intermediate 32 --r_final 32`) for LSH at this scale. RaBitQ has the largest per-edge payload of the three, so check its memory plan with `DRY_RUN=1` (see [Slurm sweeps](#slurm-sweeps)) first.
- **Shard size.** With `--n_dup 2`, each shard holds about `2N / n_parts` vectors. A shard plus the workspace must fit on the device. The `bench_deep_scaling.sbatch` script derives `--n_parts` from free device memory, and its `DRY_RUN=1` mode prints the value it would use.
- **Compiled configurations.** `create_diskann_index` is compiled for `k_ranks` 4, 8 and 16 at `--r_final 32`, but only 4 at `--r_final 64`.
- **Prerotation seed.** The seed (`--prerotate_seed`, default 42) is not stored in the index. If you change it, pass the same value to `run_query --rotate_seed`.
- **Scaling ladder.** `--n_vector N` builds from the first N vectors. Each prefix needs its own ground truth.

### Slurm sweeps

The branch's `sbatch/` scripts run the full experiments from the paper. Each script does three things:

- Builds the binaries it needs.
- Plans the shard count and the device or host placement of every cell from the memory actually available.
- Prints that plan without running anything when you set `DRY_RUN=1`. Always do that first.

```bash
# k_ranks sweep (lsh / pq / rabitq x 4 / 8 / 16) on one plain Deep graph
DRY_RUN=1 SCALE=10M ./sbatch/bench_deep_ksweep.sbatch
SCALE=10M sbatch sbatch/bench_deep_ksweep.sbatch
SCALE=1B R_INT=32 R_FIN=32 sbatch sbatch/bench_deep_ksweep.sbatch

# shard-and-merge scaling ladder, 10M -> 1B, querying every estimator that was built
DRY_RUN=1 SCALES="10M 1B" ./sbatch/bench_deep_scaling.sbatch
SCALES="10M 1B" ESTIMATORS=pq sbatch sbatch/bench_deep_scaling.sbatch
```

Every tunable is an environment variable documented in the script header. The ones you need most often:

| Variable | Default | Purpose |
|---|---|---|
| `SCALE` / `SCALES` | `100M` / `10M 100M 200M 1B` | Dataset size(s) |
| `METHODS` / `ESTIMATORS` | `lsh pq rq` / `pq` | Estimators to run / to build into the index |
| `K_LIST` / `K_RANKS` | `4 8 16` / `4` | Code sizes |
| `R_INT`, `R_FIN` | `64`, `64` | Shard degree and final graph degree |
| `K` | `10` / `10 100` | Search k |
| `ON_HOST` | `auto` | Force (`1`) or forbid (`0`) host-resident search |
| `RUN_POPS` | `0` | Also record nodes popped per query (`distortion_test --pops`); plot with `scripts/plot_pops.py` |

The scripts are written for the authors' cluster. Before you submit, edit the `#SBATCH` header (partition, node, memory) and the conda environment line. Then point the data variables at your files:

| Variable | Expected file |
|---|---|
| `DATA` | Directory holding `deep10M` and `base.1B.fbin` |
| `QUERIES` | Query file (default `$DATA/deep10kquery`) |
| `GT` | Directory holding `GT_10M/deep-10M` and `GT_1B/deep-1B` |
| `REPO` | Your checkout of the branch |
| `WORK` | Index scratch space (default node-local `/tmp`) |

## Reporting checklist

- **Placement.** Report whether the index was device-resident or `--on_host`. These QPS numbers are not comparable, and the sweep scripts flag cells that cross the line.
- **Query batch size.** QPS is the whole query batch divided by its wall time. The 10K Deep queries fill a large GPU. For small query sets, the branch's `scripts/tile_queries.py` repeats the batch without changing recall.
- **Recall definition.** Report recall as k@k, for example 10@10 and 100@100, together with the `beam_width:limit` pair that produced it.
- **Comparing estimators.** Use one graph for all estimators. That means a single plain index with codes built at load, or one `create_diskann_index` build that includes every estimator. Otherwise, graph differences get mixed into the comparison.
