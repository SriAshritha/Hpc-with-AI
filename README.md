# AI-HPC Hybrid Solver V5

### Physics-Aware Machine Learning + OpenMP Sparse Computing

An AI-accelerated sparse linear system solver that combines classical High-Performance Computing (HPC) techniques with a physics-informed neural network to accelerate the convergence of iterative methods for solving large sparse linear systems:

```math
Ax = b
```

The project integrates an optimized OpenMP-based Jacobi solver with a lightweight neural network (**OmegaNet**) that predicts the optimal Successive Over-Relaxation (SOR) parameter, reducing the number of iterations required to reach highly accurate solutions.

---

## Highlights

* Sparse matrix representation using **Compressed Sparse Row (CSR)** format
* Multi-threaded **OpenMP Jacobi Solver**
* SIMD vectorization with OpenMP reductions
* Zero data-race double-buffer implementation
* Physics-informed feature engineering
* AI-guided convergence acceleration via **OmegaNet**
* Out-of-distribution (OOD) generalization testing
* Performance analysis using GFLOPs, memory bandwidth, and parallel speedup metrics

---

## Architecture

```text
Sparse Matrix Generation
           │
           ▼
 OpenMP Jacobi Solver
 (Checkpoint K Iterations)
           │
           ▼
   Feature Extraction
   (37 Physics Features)
           │
           ▼
       OmegaNet
 (Predict Optimal ω)
           │
           ▼
 Accelerated SOR Steps
           │
           ▼
      Final Solution
```

---

## Classical HPC Pipeline

```text
x(0)
 │
 ▼
308 Jacobi Iterations
 │
 ▼
Converged Solution
```

## Hybrid AI-HPC Pipeline

```text
x(0)
 │
 ▼
100 Jacobi Iterations
 │
 ▼
Feature Extraction
 │
 ▼
OmegaNet predicts ω
 │
 ▼
25 Accelerated SOR Steps
 │
 ▼
Final Solution
```

---

## Sparse System Construction

Matrices are generated as sparse, diagonally dominant systems:

* Matrix sizes: `N ∈ {100, 200, 500, 1000}`
* Half bandwidth: `bw ∈ {1, 3, 5}`
* Spectral radius: `ρ ∈ {0.88, 0.92, 0.96}`

The matrices are designed to guarantee convergence while maintaining high sparsity.

---

## HPC Optimizations

### Compiler Flags

```bash
gcc -O3 -march=native -ffast-math \
-fopenmp -funroll-loops \
-o jacobi_omp jacobi_omp.c -lm
```

### Performance Techniques

* CSR sparse storage
* Static OpenMP scheduling
* SIMD vectorization
* Parallel residual reduction
* Precomputed inverse diagonal (`D⁻¹`)
* Cache-friendly double buffering
* Performance counters for GFLOPs and bandwidth

---

## Dataset Generation

The solver first performs a full HPC run and records intermediate states.

### Dataset Statistics

| Metric              | Value  |
| ------------------- | ------ |
| Training Matrices   | 18     |
| OOD Test Matrices   | 12     |
| Total Samples       | 12,240 |
| Feature Dimension   | 37     |
| OmegaNet Parameters | 6,657  |

---

## Physics Feature Vector

Each training sample is represented using 37 physics-aware features:

### Residual Features

* Residual norm
* Infinity norm
* Step norm
* Step-residual cosine
* Optimal relaxation factor

### Iteration Features

* Iteration index
* Local convergence rate

### Matrix Fingerprints

* Diagonal statistics
* Condition proxy
* Matrix density

### PCA Projections

* Residual projections
* Update direction projections
* State projections

The feature representation remains fixed regardless of matrix size.

---

## OmegaNet

A compact neural network that predicts the optimal relaxation parameter:

```text
Input      : 37 Features
Hidden 1   : 64 Neurons
LayerNorm
ReLU

Hidden 2   : 64 Neurons
LayerNorm
ReLU

Output      : 1 Scalar (ω)
Parameters  : 6,657
```

The output is constrained to:

```math
ω ∈ (0.05, 1.99)
```

ensuring stable SOR convergence on diagonally dominant systems.

---

## Performance Results

### Iteration Reduction

| Metric                 | Value    |
| ---------------------- | -------- |
| Full Jacobi Iterations | 308      |
| Hybrid Iterations      | 100 + 25 |
| Iterations Saved       | 208      |
| Reduction              | 67.5%    |

### Residual Comparison

| Method             | Final Residual |
| ------------------ | -------------- |
| Full HPC           | 9.32 × 10⁻¹²   |
| OmegaNet Hybrid    | 1.04 × 10⁻¹⁵   |
| Bootstrap Ensemble | 8.99 × 10⁻¹⁶   |

The hybrid solver achieves residuals approximately **10,000× lower** than the baseline convergence tolerance.

---

## OpenMP Performance

Best observed performance:

```text
Matrix Size       : N = 500
Threads           : 2
Speedup           : 2.73×
Parallel Fraction : 0.99
GFLOPs            : 1.138
Bandwidth         : 3.593 GB/s
```

Peak throughput:

```text
1.264 GFLOP/s
3.888 GB/s Memory Bandwidth
```

---

## Repository Structure

```text
AI-HPC-Hybrid-Solver/
│
├── jacobi_omp.c
├── run_experiment.py
├── feature_engineering.py
├── hybrid_core.py
├── omega_net.py
├── models/
├── datasets/
├── results/
├── plots/
└── README.md
```

---

## Build and Run

### Compile

```bash
gcc -O3 -march=native -ffast-math \
-fopenmp -funroll-loops \
-o jacobi_omp jacobi_omp.c -lm
```

### Execute Solver

```bash
./jacobi_omp \
N max_iters tol checkpoint seed \
n_threads solver bench_runs bandwidth
```

Example:

```bash
./jacobi_omp 200 6000 1e-11 100 42 2 0 12 3
```

### Run Hybrid Experiments

```bash
python run_experiment.py
```

---

## Key Contributions

* Developed a hybrid AI-HPC framework for solving sparse linear systems.
* Designed **OmegaNet**, a physics-informed neural network for predicting optimal SOR relaxation parameters.
* Engineered a fixed-dimensional physics feature representation independent of matrix size.
* Reduced solver iterations by **67.5%** while improving numerical accuracy.
* Demonstrated strong out-of-distribution generalization on unseen sparse systems.
* Combined modern machine learning techniques with classical numerical methods and parallel computing.
