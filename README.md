# cuVS CAGRA without Conda

Minimal CAGRA dataset runner. CUDA, RMM, RAPIDS Logger, and NCCL are provided by the cluster;
cuVS is downloaded locally under `.deps`.

## Build

```bash
# module load cuda nccl rmm 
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
