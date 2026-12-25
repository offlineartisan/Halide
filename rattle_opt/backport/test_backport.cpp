#include "halide_fft_backport.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

__attribute__((noinline)) void scalar_dft2_f32(
    const float* __restrict__ x0r,
    const float* __restrict__ x0i,
    const float* __restrict__ x1r,
    const float* __restrict__ x1i,
    float* __restrict__ y0r,
    float* __restrict__ y0i,
    float* __restrict__ y1r,
    float* __restrict__ y1i,
    std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        y0r[i] = x0r[i] + x1r[i];
        y0i[i] = x0i[i] + x1i[i];
        y1r[i] = x0r[i] - x1r[i];
        y1i[i] = x0i[i] - x1i[i];
    }
}

__attribute__((noinline)) void scalar_twiddle_f32(
    const float* __restrict__ ar,
    const float* __restrict__ ai,
    const float* __restrict__ br,
    const float* __restrict__ bi,
    float* __restrict__ out_r,
    float* __restrict__ out_i,
    std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        out_r[i] = ar[i] * br[i] - ai[i] * bi[i];
        out_i[i] = ar[i] * bi[i] + ai[i] * br[i];
    }
}

__attribute__((noinline)) void backport_dft2_f32(
    const float* x0r,
    const float* x0i,
    const float* x1r,
    const float* x1i,
    float* y0r,
    float* y0i,
    float* y1r,
    float* y1i,
    std::size_t n) {
    halide_fft_backport::halide_fft_dft2_f32(x0r, x0i, x1r, x1i, y0r, y0i, y1r, y1i, n);
}

__attribute__((noinline)) void backport_twiddle_f32(
    const float* ar,
    const float* ai,
    const float* br,
    const float* bi,
    float* out_r,
    float* out_i,
    std::size_t n) {
    halide_fft_backport::halide_fft_twiddle_f32(ar, ai, br, bi, out_r, out_i, n);
}

template <typename F>
double bench_median_ns_per_elem(F&& fn, std::size_t n, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        samples.push_back(ns / static_cast<double>(n));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) {
            m = d;
        }
    }
    return m;
}

bool ieee_equal(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    std::uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

bool vec_ieee_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!ieee_equal(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

inline void clobber(const void* p) {
    asm volatile("" : : "r"(p) : "memory");
}

}  // namespace

int main() {
    constexpr std::size_t N = 65536;
    constexpr int WARMUP = 100;
    constexpr int ITERS = 1000;

    std::vector<float> x0r(N), x0i(N), x1r(N), x1i(N);
    std::vector<float> br(N), bi(N);
    for (std::size_t i = 0; i < N; ++i) {
        float t = static_cast<float>(i) * 0.0012345f;
        x0r[i] = std::sin(t);
        x0i[i] = std::cos(t * 1.3f);
        x1r[i] = std::sin(t * 0.7f + 0.5f);
        x1i[i] = std::cos(t * 1.7f - 0.3f);
        float angle = -2.0f * 3.14159265358979323846f * static_cast<float>(i) / static_cast<float>(N);
        br[i] = std::cos(angle);
        bi[i] = std::sin(angle);
    }

    std::vector<float> sy0r(N), sy0i(N), sy1r(N), sy1i(N);
    std::vector<float> by0r(N), by0i(N), by1r(N), by1i(N);
    std::vector<float> sor(N), soi(N);
    std::vector<float> bor(N), boi(N);

    scalar_dft2_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                    sy0r.data(), sy0i.data(), sy1r.data(), sy1i.data(), N);
    backport_dft2_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                      by0r.data(), by0i.data(), by1r.data(), by1i.data(), N);

    float dft2_err = std::max({
        max_abs_diff(sy0r, by0r),
        max_abs_diff(sy0i, by0i),
        max_abs_diff(sy1r, by1r),
        max_abs_diff(sy1i, by1i),
    });

    scalar_twiddle_f32(x0r.data(), x0i.data(), br.data(), bi.data(), sor.data(), soi.data(), N);
    backport_twiddle_f32(x0r.data(), x0i.data(), br.data(), bi.data(), bor.data(), boi.data(), N);

    float twiddle_err = std::max(max_abs_diff(sor, bor), max_abs_diff(soi, boi));

    // Verify tail handling on non-multiple-of-16 lengths (0, 1, 7, 8, 15, 16, 17, 20).
    for (std::size_t tail_n : {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{8},
                               std::size_t{15}, std::size_t{16}, std::size_t{17}, std::size_t{20}}) {
        std::vector<float> ty0r_s(tail_n), ty0i_s(tail_n), ty1r_s(tail_n), ty1i_s(tail_n);
        std::vector<float> ty0r_b(tail_n), ty0i_b(tail_n), ty1r_b(tail_n), ty1i_b(tail_n);
        scalar_dft2_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                        ty0r_s.data(), ty0i_s.data(), ty1r_s.data(), ty1i_s.data(), tail_n);
        backport_dft2_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                          ty0r_b.data(), ty0i_b.data(), ty1r_b.data(), ty1i_b.data(), tail_n);
        bool ok_dft2 = vec_ieee_equal(ty0r_s, ty0r_b) && vec_ieee_equal(ty0i_s, ty0i_b) &&
                       vec_ieee_equal(ty1r_s, ty1r_b) && vec_ieee_equal(ty1i_s, ty1i_b);

        std::vector<float> tor_s(tail_n), toi_s(tail_n), tor_b(tail_n), toi_b(tail_n);
        scalar_twiddle_f32(x0r.data(), x0i.data(), br.data(), bi.data(), tor_s.data(), toi_s.data(), tail_n);
        backport_twiddle_f32(x0r.data(), x0i.data(), br.data(), bi.data(), tor_b.data(), toi_b.data(), tail_n);
        bool ok_tw = vec_ieee_equal(tor_s, tor_b) && vec_ieee_equal(toi_s, toi_b);
        if (!ok_dft2 || !ok_tw) {
            std::fprintf(stderr, "Tail IEEE-754 check failed for N=%zu (dft2=%d, twiddle=%d)\n",
                         tail_n, ok_dft2 ? 1 : 0, ok_tw ? 1 : 0);
            return 1;
        }
    }

    // Verify IEEE-754 edge cases: +0.0, -0.0, +Inf, -Inf, NaN across vector + scalar tails (N = 20).
    {
        constexpr float PZERO = +0.0f;
        constexpr float NZERO = -0.0f;
        constexpr float PINF = std::numeric_limits<float>::infinity();
        constexpr float NINF = -std::numeric_limits<float>::infinity();
        constexpr float QNAN = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> ex0r = {
            PZERO, NZERO, PZERO, NZERO, PINF, NINF, PINF, NINF,
            QNAN,  1.0f,  PZERO, NZERO, PINF, NINF, QNAN, -1.0f,
            PZERO, NZERO, PINF,  QNAN
        };
        const std::vector<float> ex0i = {
            NZERO, PZERO, NZERO, PZERO, NINF, PINF, PINF, NINF,
            1.0f,  QNAN,  NZERO, PZERO, NINF, PINF, -2.0f, QNAN,
            NZERO, PZERO, NINF,  QNAN
        };
        const std::vector<float> ex1r = {
            PZERO, NZERO, NZERO, PZERO, PINF, NINF, NINF, PINF,
            1.0f,  QNAN,  PINF,  NINF,  PZERO, NZERO, 2.0f, QNAN,
            NZERO, PZERO, NINF,  1.0f
        };
        const std::vector<float> ex1i = {
            NZERO, PZERO, PZERO, NZERO, NINF, PINF, PINF, NINF,
            QNAN,  1.0f,  NINF,  PINF,  NZERO, PZERO, QNAN, -2.0f,
            PZERO, NZERO, PINF,  -1.0f
        };
        const std::size_t en = ex0r.size();
        std::vector<float> ey0r_s(en), ey0i_s(en), ey1r_s(en), ey1i_s(en);
        std::vector<float> ey0r_b(en), ey0i_b(en), ey1r_b(en), ey1i_b(en);
        scalar_dft2_f32(ex0r.data(), ex0i.data(), ex1r.data(), ex1i.data(),
                        ey0r_s.data(), ey0i_s.data(), ey1r_s.data(), ey1i_s.data(), en);
        backport_dft2_f32(ex0r.data(), ex0i.data(), ex1r.data(), ex1i.data(),
                          ey0r_b.data(), ey0i_b.data(), ey1r_b.data(), ey1i_b.data(), en);
        if (!vec_ieee_equal(ey0r_s, ey0r_b) || !vec_ieee_equal(ey0i_s, ey0i_b) ||
            !vec_ieee_equal(ey1r_s, ey1r_b) || !vec_ieee_equal(ey1i_s, ey1i_b)) {
            std::fprintf(stderr, "Edge-case IEEE-754 check failed for dft2\n");
            return 1;
        }

        // For twiddle, compare against explicit FMA reference (matching Rattle & AVX2+FMA contract).
        std::vector<float> eor_s(en), eoi_s(en), eor_b(en), eoi_b(en);
        for (std::size_t i = 0; i < en; ++i) {
            float neg_aibi = -(ex0i[i] * ex1i[i]);
            eor_s[i] = std::fma(ex0r[i], ex1r[i], neg_aibi);
            float aibr = ex0i[i] * ex1r[i];
            eoi_s[i] = std::fma(ex0r[i], ex1i[i], aibr);
        }
        backport_twiddle_f32(ex0r.data(), ex0i.data(), ex1r.data(), ex1i.data(),
                             eor_b.data(), eoi_b.data(), en);
        if (!vec_ieee_equal(eor_s, eor_b) || !vec_ieee_equal(eoi_s, eoi_b)) {
            std::fprintf(stderr, "Edge-case IEEE-754 check failed for twiddle\n");
            return 1;
        }
        std::printf("Edge-case & tail IEEE-754 audit PASSED (lengths: 0,1,7,8,15,16,17,20; +/-0.0, +/-Inf, NaN)\n");
    }

    double scalar_dft2_ns = bench_median_ns_per_elem([&]() {
        scalar_dft2_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                        sy0r.data(), sy0i.data(), sy1r.data(), sy1i.data(), N);
        clobber(sy0r.data());
    }, N, WARMUP, ITERS);

    double backport_dft2_ns = bench_median_ns_per_elem([&]() {
        backport_dft2_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                          by0r.data(), by0i.data(), by1r.data(), by1i.data(), N);
        clobber(by0r.data());
    }, N, WARMUP, ITERS);

    double scalar_twiddle_ns = bench_median_ns_per_elem([&]() {
        scalar_twiddle_f32(x0r.data(), x0i.data(), br.data(), bi.data(), sor.data(), soi.data(), N);
        clobber(sor.data());
    }, N, WARMUP, ITERS);

    double backport_twiddle_ns = bench_median_ns_per_elem([&]() {
        backport_twiddle_f32(x0r.data(), x0i.data(), br.data(), bi.data(), bor.data(), boi.data(), N);
        clobber(bor.data());
    }, N, WARMUP, ITERS);

    std::printf("N = %zu, warmup = %d, iters = %d\n", N, WARMUP, ITERS);
    std::printf("halide_fft_dft2_f32:    max_abs_err = %.3e | C++ scalar = %.4f ns/elem | C++ AVX2+FMA backport = %.4f ns/elem | speedup = %.2fx\n",
                dft2_err, scalar_dft2_ns, backport_dft2_ns, scalar_dft2_ns / backport_dft2_ns);
    std::printf("halide_fft_twiddle_f32: max_abs_err = %.3e | C++ scalar = %.4f ns/elem | C++ AVX2+FMA backport = %.4f ns/elem | speedup = %.2fx\n",
                twiddle_err, scalar_twiddle_ns, backport_twiddle_ns, scalar_twiddle_ns / backport_twiddle_ns);

    if (dft2_err > 1e-6f || twiddle_err > 1e-6f) {
        std::fprintf(stderr, "Accuracy check failed!\n");
        return 1;
    }
    return 0;
}
