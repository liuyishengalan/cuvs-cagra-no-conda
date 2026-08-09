# cuVS CAGRA without Conda

Minimal CAGRA dataset runner without Conda. CUDA and NCCL are provided by the cluster. cuVS is
downloaded locally; RMM and RAPIDS Logger shared libraries are extracted from wheels under `.deps`.

## Build

```bash
# module load cuda/13.2 nccl/2.29.7
./scripts/build.sh
```

## Run

```bash
./build/cagra_test \
  --base /path/to/base.fbin \
  --queries /path/to/query.fbin \
  --groundtruth /path/to/groundtruth.ibin
```

`--base` and `--queries` are required. Run `./build/cagra_test --help` for size limits and
other options.
