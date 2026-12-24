#pragma once

// Self-contained C++17 AVX2+FMA backport of the 2x-unrolled split-complex FFT
// kernels (`halide_fft_dft2_f32` and `halide_fft_twiddle_f32`).
//
// NOTE: Rattle formal verification proofs cover ONLY `rattle_opt/src/lib.rt`,
// not this C++ backport.

#include <cmath>
#include <cstddef>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace halide_fft_backport {

inline void halide_fft_dft2_f32(
    const float* __restrict__ x0r,
    const float* __restrict__ x0i,
    const float* __restrict__ x1r,
    const float* __restrict__ x1i,
    float* __restrict__ y0r,
    float* __restrict__ y0i,
    float* __restrict__ y1r,
    float* __restrict__ y1i,
    std::size_t n) {
    std::size_t i = 0;

#if defined(__AVX2__) && defined(__FMA__)
    for (; i + 16 <= n; i += 16) {
        __m256 vx0r_a = _mm256_loadu_ps(x0r + i);
        __m256 vx0i_a = _mm256_loadu_ps(x0i + i);
        __m256 vx1r_a = _mm256_loadu_ps(x1r + i);
        __m256 vx1i_a = _mm256_loadu_ps(x1i + i);

        __m256 vx0r_b = _mm256_loadu_ps(x0r + i + 8);
        __m256 vx0i_b = _mm256_loadu_ps(x0i + i + 8);
        __m256 vx1r_b = _mm256_loadu_ps(x1r + i + 8);
        __m256 vx1i_b = _mm256_loadu_ps(x1i + i + 8);

        __m256 vy0r_a = _mm256_add_ps(vx0r_a, vx1r_a);
        __m256 vy0i_a = _mm256_add_ps(vx0i_a, vx1i_a);
        __m256 vy1r_a = _mm256_sub_ps(vx0r_a, vx1r_a);
        __m256 vy1i_a = _mm256_sub_ps(vx0i_a, vx1i_a);

        __m256 vy0r_b = _mm256_add_ps(vx0r_b, vx1r_b);
        __m256 vy0i_b = _mm256_add_ps(vx0i_b, vx1i_b);
        __m256 vy1r_b = _mm256_sub_ps(vx0r_b, vx1r_b);
        __m256 vy1i_b = _mm256_sub_ps(vx0i_b, vx1i_b);

        _mm256_storeu_ps(y0r + i, vy0r_a);
        _mm256_storeu_ps(y0i + i, vy0i_a);
        _mm256_storeu_ps(y1r + i, vy1r_a);
        _mm256_storeu_ps(y1i + i, vy1i_a);

        _mm256_storeu_ps(y0r + i + 8, vy0r_b);
        _mm256_storeu_ps(y0i + i + 8, vy0i_b);
        _mm256_storeu_ps(y1r + i + 8, vy1r_b);
        _mm256_storeu_ps(y1i + i + 8, vy1i_b);
    }

    for (; i + 8 <= n; i += 8) {
        __m256 vx0r = _mm256_loadu_ps(x0r + i);
        __m256 vx0i = _mm256_loadu_ps(x0i + i);
        __m256 vx1r = _mm256_loadu_ps(x1r + i);
        __m256 vx1i = _mm256_loadu_ps(x1i + i);

        _mm256_storeu_ps(y0r + i, _mm256_add_ps(vx0r, vx1r));
        _mm256_storeu_ps(y0i + i, _mm256_add_ps(vx0i, vx1i));
        _mm256_storeu_ps(y1r + i, _mm256_sub_ps(vx0r, vx1r));
        _mm256_storeu_ps(y1i + i, _mm256_sub_ps(vx0i, vx1i));
    }
#endif

    for (; i < n; ++i) {
        y0r[i] = x0r[i] + x1r[i];
        y0i[i] = x0i[i] + x1i[i];
        y1r[i] = x0r[i] - x1r[i];
        y1i[i] = x0i[i] - x1i[i];
    }
}

inline void halide_fft_twiddle_f32(
    const float* __restrict__ ar,
    const float* __restrict__ ai,
    const float* __restrict__ br,
    const float* __restrict__ bi,
    float* __restrict__ out_r,
    float* __restrict__ out_i,
    std::size_t n) {
    std::size_t i = 0;

#if defined(__AVX2__) && defined(__FMA__)
    for (; i + 16 <= n; i += 16) {
        __m256 var_a = _mm256_loadu_ps(ar + i);
        __m256 vai_a = _mm256_loadu_ps(ai + i);
        __m256 vbr_a = _mm256_loadu_ps(br + i);
        __m256 vbi_a = _mm256_loadu_ps(bi + i);

        __m256 var_b = _mm256_loadu_ps(ar + i + 8);
        __m256 vai_b = _mm256_loadu_ps(ai + i + 8);
        __m256 vbr_b = _mm256_loadu_ps(br + i + 8);
        __m256 vbi_b = _mm256_loadu_ps(bi + i + 8);

        __m256 aibi_a = _mm256_mul_ps(vai_a, vbi_a);
        __m256 aibr_a = _mm256_mul_ps(vai_a, vbr_a);
        __m256 vor_a = _mm256_fmsub_ps(var_a, vbr_a, aibi_a);
        __m256 voi_a = _mm256_fmadd_ps(var_a, vbi_a, aibr_a);

        __m256 aibi_b = _mm256_mul_ps(vai_b, vbi_b);
        __m256 aibr_b = _mm256_mul_ps(vai_b, vbr_b);
        __m256 vor_b = _mm256_fmsub_ps(var_b, vbr_b, aibi_b);
        __m256 voi_b = _mm256_fmadd_ps(var_b, vbi_b, aibr_b);

        _mm256_storeu_ps(out_r + i, vor_a);
        _mm256_storeu_ps(out_i + i, voi_a);
        _mm256_storeu_ps(out_r + i + 8, vor_b);
        _mm256_storeu_ps(out_i + i + 8, voi_b);
    }

    for (; i + 8 <= n; i += 8) {
        __m256 var = _mm256_loadu_ps(ar + i);
        __m256 vai = _mm256_loadu_ps(ai + i);
        __m256 vbr = _mm256_loadu_ps(br + i);
        __m256 vbi = _mm256_loadu_ps(bi + i);

        __m256 aibi = _mm256_mul_ps(vai, vbi);
        __m256 aibr = _mm256_mul_ps(vai, vbr);
        _mm256_storeu_ps(out_r + i, _mm256_fmsub_ps(var, vbr, aibi));
        _mm256_storeu_ps(out_i + i, _mm256_fmadd_ps(var, vbi, aibr));
    }
#endif

    for (; i < n; ++i) {
        float neg_aibi = -(ai[i] * bi[i]);
        out_r[i] = std::fma(ar[i], br[i], neg_aibi);
        float aibr = ai[i] * br[i];
        out_i[i] = std::fma(ar[i], bi[i], aibr);
    }
}

}  // namespace halide_fft_backport
