# Phase Retrieval

CUDA implementation of a synthetic coded diffraction phase retrieval experiment.
The program generates a random complex signal, creates coded diffraction
measurements, and compares three recovery methods:

- `ILM1`: inexact Levenberg-Marquardt with a fixed CG forcing term
- `ILM2`: inexact Levenberg-Marquardt with an adaptive CG forcing term
- `WF`: Wirtinger Flow with backtracking line search

The executable writes convergence data to CSV and can optionally generate a
PNG plot of relative error versus wall-clock time.

## Requirements

- CMake 3.22 or newer
- A C++17/CUDA 17 capable compiler toolchain
- NVIDIA CUDA Toolkit with cuFFT and cuBLAS
- Python 3 with `matplotlib` for automatic plot generation

The current `CMakeLists.txt` sets `CMAKE_CUDA_ARCHITECTURES` to `89`. If your
GPU targets a different architecture, update that value before configuring.

## Build

```bash
cmake -S . -B build
cmake --build build -j
```

This produces the executable:

```bash
build/phase_retrieval
```

## Run

Run with the default synthetic problem:

```bash
./build/phase_retrieval
```

Run a smaller quick experiment:

```bash
./build/phase_retrieval --n 256 --L 8 --ilm-iters 5 --wf-iters 50
```

Run the full-size preset:

```bash
./build/phase_retrieval --full
```

Skip plot generation and only write the CSV:

```bash
./build/phase_retrieval --no-plot
```

## Command-Line Options

```text
--n N              Signal length, default 1024
--full             Use n = 601 * 541 = 325141
--L L              Number of coded masks, default 20
--ilm-iters K      ILM iterations, default 15
--wf-iters K       WF iterations, default 200
--cg-iters K       CG iterations per ILM step, default 50
--wf-step MU       Fixed initial WF step, default automatic
--init-noise S     Initial perturbation level, default 0.35
--seed S           Random seed, default 1234
--output-dir DIR   Output directory, default results
--no-plot          Only write convergence.csv
--help, -h         Show usage
```

## Outputs

By default, results are written under `results/`:

- `convergence.csv`: per-iteration metrics for all algorithms
- `convergence.png`: semilog plot of relative error over time

The CSV columns are:

```text
algorithm,iter,time_sec,relative_error,objective,grad_norm,cg_iters
```

If automatic plotting fails because `matplotlib` is missing, install it and run:

```bash
python3 plot.py --input results/convergence.csv --output results/convergence.png
```

## Project Layout

```text
include/phase_retrieval.h  Shared types and function declarations
src/main.cu               CLI, experiment setup, output handling
src/operators.cu          CUDA/cuFFT/cuBLAS operators and objective routines
src/ilm.cu                ILM1 and ILM2 solvers
src/wf.cu                 Wirtinger Flow solver
plot.py                   Convergence plot utility
CMakeLists.txt            Build configuration
```

## Notes

The experiment is fully synthetic. It samples a random complex ground-truth
signal, generates coded diffraction masks, computes intensity-only
measurements on the GPU, and measures reconstruction error up to a global phase.
