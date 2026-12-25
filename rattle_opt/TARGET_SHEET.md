# Target Sheet: Halide FFT (`rattle_opt`)

## Target Functions

- **Source file:** `apps/fft/fft.cpp` (lines 103–149)
  - `mul(ComplexExpr a, float re_b, float im_b)` (`apps/fft/fft.cpp:103-105`) — split-complex twiddle multiplication (`halide_fft_twiddle_f32`).
  - `dft2(ComplexFunc f, const string &prefix)` (`apps/fft/fft.cpp:109-122`) — radix-2 split-complex butterfly (`halide_fft_dft2_f32`).
  - `dft4(ComplexFunc f, int sign, const string &prefix)` (`apps/fft/fft.cpp:124-149`) — radix-4 split-complex butterfly composed from radix-2 butterflies.

## Example-Code Caveat (`apps/`)

`apps/fft/fft.cpp` lives under Halide's `apps/` example/application directory rather than the core Halide compiler (`src/`) or runtime (`src/runtime/`). In Halide, `apps/fft` builds a Halide IR `Func` graph that Halide's own JIT/AOT compiler schedules and vectorizes; `rattle_opt/` provides standalone verified AVX2+FMA split-complex `f32` kernels (`halide_fft_dft2_f32`, `halide_fft_twiddle_f32`) targeting the underlying radix-2 butterfly and twiddle-multiply math.

## Numerical Contract (Regime B — Exact 0-ULP IEEE-754)

- **`halide_fft_dft2_f32`**: Exact 0-ULP IEEE-754 bit-for-bit match against scalar `y0 = x0 + x1`, `y1 = x0 - x1` across all lanes (16-wide unrolled AVX2 loop, 8-wide AVX2 loop, and scalar tail) including `±0.0`, `±Inf`, and `NaN`.
- **`halide_fft_twiddle_f32`**: Exact 0-ULP IEEE-754 bit-for-bit match against the FMA-contracted scalar reference `re = fma(ar, br, -(ai * bi))`, `im = fma(ar, bi, ai * br)` across all lanes and edge cases (`±0.0`, `±Inf`, `NaN`). (Note: when compared against an auto-vectorized C++ `ar * br - ai * bi` loop with `-ffp-contract=fast`, GCC may choose a different FMA operand pairing, resulting in up to `1.192e-07` / 1 ULP difference on `f32`.)
- **Tail coverage**: Verified on non-multiple-of-16 lengths `0, 1, 7, 8, 15, 16, 17, 20`.

## Honest `__restrict__` Baseline

Without `__restrict__` on the C++ baseline pointers, GCC `-O3 -march=native` must conservatively assume potential aliasing across the 8 (`dft2`) or 6 (`twiddle`) float pointers, preventing auto-vectorization and artificially inflating speedup (`3.07x` / `1.50x`).

With `__restrict__` on all C++ baseline pointers (matching Rust/Rattle slice aliasing guarantees and `halide_fft_backport.hpp`), GCC auto-vectorizes both loops and both kernels are memory-bandwidth bound at `N = 65536`:
- `halide_fft_dft2_f32`: **1.07x** (Rattle `0.2892` ns/elem vs C++ `__restrict__` `0.3082` ns/elem); C++ AVX2+FMA backport **0.97x** (`0.3301` vs `0.3214` ns/elem).
- `halide_fft_twiddle_f32`: **1.03x** (Rattle `0.1917` ns/elem vs C++ `__restrict__` `0.1969` ns/elem); C++ AVX2+FMA backport **1.04x** (`0.1925` vs `0.2007` ns/elem).

## `dsp_core` Proof Reuse

`rattle_opt/src/lib.rt` builds directly on verified primitives from `@rattle_dsp_proofs//dsp_core`:
- `dsp_core::dft2_f32x8` and `dsp_core::dft2_32` for `halide_fft_dft2_f32`.
- `dsp_core::cmul_fma_f32x8` and `dsp_core::mul32` for `halide_fft_twiddle_f32`.
