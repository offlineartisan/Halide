# Halide FFT Rattle Kernel Benchmark

Benchmarks the verified AVX2+FMA Rattle split-complex FFT kernels (`halide_fft_dft2_f32` and `halide_fft_twiddle_f32`) in `bazel-bin/libhalide_fft_rattle.so` against `-O3 -march=native` C++ `__restrict__` baselines over `N = 65536` split-complex `float` elements.

## Environment

- **CPU**: AMD Ryzen 9 7900X3D 12-Core Processor (`x86_64`, 24 logical CPUs)
- **Compiler**: `g++ (GCC) 16.2.1 20260810`
- **Workload**: `N = 65536` split-complex `f32` elements, 100 warmup iterations, 1000 timed iterations (median reported)
- **Baseline**: C++ loops with `__restrict__` on all input/output pointers so GCC `-O3 -march=native` can auto-vectorize without pointer-aliasing barriers.

## Reproduce

From `rattle_opt/`:

```bash
g++ -O3 -march=native -std=c++17 bench/bench.cpp -ldl -o /tmp/bench_halide
/tmp/bench_halide
```

## Results (Honest `__restrict__` Baseline)

| Kernel | Max Abs Error | C++ `-O3 -march=native` `__restrict__` (ns/elem) | Rattle AVX2+FMA (ns/elem) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `halide_fft_dft2_f32` | `0.000e+00` | `0.3082` | `0.2892` | **1.07x** |
| `halide_fft_twiddle_f32` | `1.192e-07` | `0.1969` | `0.1917` | **1.03x** |

> **Note on `1.192e-07` (1 ULP) for `twiddle`:** With `__restrict__`, GCC auto-vectorizes `ar * br - ai * bi` with a different FMA operand pairing than `fma(ar, br, -(ai * bi))`. Against the explicit FMA reference, `halide_fft_twiddle_f32` is 0-ULP bit-exact.

## C++ AVX2+FMA Backport & Edge-Case Audit

`backport/halide_fft_backport.hpp` provides a self-contained C++17 AVX2+FMA (`<immintrin.h>`) backport of the 2x-unrolled `halide_fft_dft2_f32` and `halide_fft_twiddle_f32` kernels.

> **Note:** Rattle formal verification proofs cover only the Rattle kernels in `rattle_opt/src/lib.rt`, not this C++ backport.

### Edge-Case & Tail IEEE-754 Audit

`backport/test_backport.cpp` verifies exact IEEE-754 bit-level equivalence (including signed zero and NaN propagation):
- **Non-multiple-of-16 lengths**: `0, 1, 7, 8, 15, 16, 17, 20` — **PASS**
- **Special values**: `+0.0`, `-0.0`, `+Inf`, `-Inf`, `NaN` across vector + scalar tails (`N = 20`) — **PASS**

### Reproduce Backport Benchmark

From `rattle_opt/`:

```bash
g++ -O3 -march=native -std=c++17 backport/test_backport.cpp -o /tmp/test_halide_backport
/tmp/test_halide_backport
```

### Backport Results (Honest `__restrict__` Baseline)

| Kernel | Max Abs Error | C++ `-O3 -march=native` `__restrict__` (ns/elem) | C++ AVX2+FMA Backport (ns/elem) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `halide_fft_dft2_f32` | `0.000e+00` | `0.3214` | `0.3301` | **0.97x** |
| `halide_fft_twiddle_f32` | `1.192e-07` | `0.2007` | `0.1925` | **1.04x** |
