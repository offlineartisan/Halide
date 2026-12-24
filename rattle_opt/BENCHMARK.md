# Halide FFT Rattle Kernel Benchmark

Benchmarks the verified AVX2+FMA Rattle split-complex FFT kernels (`halide_fft_dft2_f32` and `halide_fft_twiddle_f32`) in `bazel-bin/libhalide_fft_rattle.so` against `-O3 -march=native` C++ scalar loops over `N = 65536` split-complex `float` elements.

## Environment

- **CPU**: AMD Ryzen 9 7900X3D 12-Core Processor (`x86_64`, 24 logical CPUs)
- **Compiler**: `g++ (GCC) 16.2.1 20260810`
- **Workload**: `N = 65536` split-complex `f32` elements, 100 warmup iterations, 1000 timed iterations (median reported)

## Reproduce

From `rattle_opt/`:

```bash
g++ -O3 -march=native -std=c++17 bench/bench.cpp -ldl -o /tmp/bench_halide
/tmp/bench_halide
```

## Results

| Kernel | Max Abs Error | C++ `-O3 -march=native` (ns/elem) | Rattle AVX2+FMA (ns/elem) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `halide_fft_dft2_f32` | `0.000e+00` | `0.9055` | `0.2953` | **3.07x** |
| `halide_fft_twiddle_f32` | `0.000e+00` | `0.3093` | `0.2056` | **1.50x** |

## C++ AVX2+FMA Backport

`backport/halide_fft_backport.hpp` provides a self-contained C++17 AVX2+FMA (`<immintrin.h>`) backport of the 2x-unrolled `halide_fft_dft2_f32` and `halide_fft_twiddle_f32` kernels.

> **Note:** Rattle formal verification proofs cover only the Rattle kernels in `rattle_opt/src/lib.rt`, not this C++ backport.

### Reproduce Backport Benchmark

From `rattle_opt/`:

```bash
g++ -O3 -march=native -std=c++17 backport/test_backport.cpp -o /tmp/test_halide_backport
/tmp/test_halide_backport
```

### Backport Results

| Kernel | Max Abs Error | C++ `-O3 -march=native` (ns/elem) | C++ AVX2+FMA Backport (ns/elem) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `halide_fft_dft2_f32` | `0.000e+00` | `0.9137` | `0.2888` | **3.16x** |
| `halide_fft_twiddle_f32` | `0.000e+00` | `0.2819` | `0.1932` | **1.46x** |
