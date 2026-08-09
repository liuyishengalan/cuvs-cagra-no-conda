# cuVS CAGRA without Conda

Minimal CAGRA dataset runner without Conda. CUDA and NCCL are provided by the cluster. cuVS is
downloaded locally; RMM and RAPIDS Logger shared libraries are extracted from wheels under `.deps`.

## Build

```bash
module load cuda/13.2
module load nccl/2.29.7

command -v nvcc
nvcc --version
module list

./scripts/build.sh
```

RMM and RAPIDS Logger were not provided by the Trillium cluster. `build.sh` downloads their wheels and extracts
only `librmm.so` and `librapids_logger.so`; Python is not used when running CAGRA.

```bash
readelf -d build/cagra_test | grep -E 'RPATH|RUNPATH'
ldd build/cagra_test | grep -E 'not found|cuvs|rmm|rapids_logger|nccl|cusolver'
```

```bash
rm -rf build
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
