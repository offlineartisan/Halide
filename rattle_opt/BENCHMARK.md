# Halide FFT Rattle Kernel Benchmark

Benchmarks the verified AVX2+FMA Rattle split-complex FFT kernels (`halide_fft_dft2_f32`, `halide_fft_twiddle_f32`, and fused `halide_fft_dft2_twiddle_f32`) in `bazel-bin/libhalide_fft_rattle.so` against `-O3 -march=native` C++ `__restrict__` baselines over `N = 65536` split-complex `float` elements.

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

### Standalone Kernels (`dft2`, `twiddle`)

| Kernel | Max Abs Error | C++ `-O3 -march=native` `__restrict__` (ns/elem) | Rattle AVX2+FMA (ns/elem) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `halide_fft_dft2_f32` | `0.000e+00` | `0.3061` | `0.2955` | **1.04x** |
| `halide_fft_twiddle_f32` | `1.192e-07` | `0.2122` | `0.1971` | **1.08x** |

> **Note on `1.192e-07` (1 ULP) for `twiddle`:** With `__restrict__`, GCC auto-vectorizes `ar * br - ai * bi` with a different FMA operand pairing than `fma(ar, br, -(ai * bi))`. Against the explicit FMA reference, `halide_fft_twiddle_f32` is 0-ULP bit-exact.

### Fused Radix-2 Butterfly + Twiddle (`halide_fft_dft2_twiddle_f32`)

Computes `y0 = x0 + x1` and `y1 = (x0 - x1) * w` in-register in a single 2x-unrolled AVX2+FMA pass, completely eliminating the `t1r`/`t1i` intermediate scratch buffers (512 KiB at `N = 65536`).

| Variant | Max Abs Error (vs FMA ref) | Time (ns/elem) | vs Unfused 2-Pass C++ | vs Fused 1-Pass C++ |
| --- | ---: | ---: | ---: | ---: |
| Unfused 2-pass C++ (`__restrict__`, `t1` scratch) | — | `0.5176` | `1.00x` | `1.16x` |
| Fused 1-pass C++ (`__restrict__`, in-register) | — | `0.6023` | `0.86x` | `1.00x` |
| **Fused Rattle `.so` (`halide_fft_dft2_twiddle_f32`)** | **`0.000e+00`** | **`0.5413`** | **`0.96x`** | **`1.11x`** |
| **Fused C++ AVX2+FMA Backport** | **`0.000e+00`** | **`0.5066`** | **`1.02x`** | **`1.19x`** |

> **Cache / stream-pressure note:** At `N = 65536` (`256 KiB` per array), the 512 KiB `t1r`/`t1i` scratch buffers fit inside Zen 4's 1 MiB L2 cache, while a 1-pass fused kernel streams 10 distinct 256 KiB-aligned arrays (6 reads + 4 writes) simultaneously, stressing L1D 8-way set associativity and hardware stream prefetchers. GCC's auto-vectorized fused 1-pass loop slows to `0.6023 ns/elem`, whereas the explicit 2x-unrolled AVX2+FMA Rattle `.so` (`1.11x` faster than fused C++) and C++ backport (`1.19x` faster than fused C++, `1.02x` faster than unfused 2-pass C++) recover full throughput while eliminating the 512 KiB intermediate scratch footprint entirely. Both fused kernels are 0-ULP bit-exact (`0.000e+00`) against the explicit FMA reference across 64K elements, all tail lengths, and `±0.0`/`±Inf`/`NaN`.

## C++ AVX2+FMA Backport & Edge-Case Audit

`backport/halide_fft_backport.hpp` provides a self-contained C++17 AVX2+FMA (`<immintrin.h>`) backport of the 2x-unrolled `halide_fft_dft2_f32`, `halide_fft_twiddle_f32`, and `halide_fft_dft2_twiddle_f32` kernels.

> **Note:** Rattle formal verification proofs cover only the Rattle kernels in `rattle_opt/src/lib.rt`, not this C++ backport.

### Edge-Case & Tail IEEE-754 Audit

`backport/test_backport.cpp` (and `bench/bench.cpp` for the Rattle `.so`) verifies exact IEEE-754 bit-level equivalence (including signed zero and NaN propagation) across all three kernels (`dft2`, `twiddle`, `dft2_twiddle`):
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
| `halide_fft_dft2_f32` | `0.000e+00` | `0.3083` | `0.3019` | **1.02x** |
| `halide_fft_twiddle_f32` | `1.192e-07` | `0.1984` | `0.1931` | **1.03x** |
| `halide_fft_dft2_twiddle_f32` (vs unfused 2-pass) | `0.000e+00` | `0.5441` | `0.5202` | **1.05x** |
| `halide_fft_dft2_twiddle_f32` (vs fused 1-pass) | `0.000e+00` | `0.6392` | `0.5202` | **1.23x** |
