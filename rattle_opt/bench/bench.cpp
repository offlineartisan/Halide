#include "../backport/halide_fft_backport.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <vector>

namespace {

using dft2_fn = void (*)(
    const float* x0r, size_t x0r_len,
    const float* x0i, size_t x0i_len,
    const float* x1r, size_t x1r_len,
    const float* x1i, size_t x1i_len,
    float* y0r, size_t y0r_len,
    float* y0i, size_t y0i_len,
    float* y1r, size_t y1r_len,
    float* y1i, size_t y1i_len);

using twiddle_fn = void (*)(
    const float* ar, size_t ar_len,
    const float* ai, size_t ai_len,
    const float* br, size_t br_len,
    const float* bi, size_t bi_len,
    float* out_r, size_t out_r_len,
    float* out_i, size_t out_i_len);

using dft2_twiddle_fn = void (*)(
    const float* x0r, size_t x0r_len,
    const float* x0i, size_t x0i_len,
    const float* x1r, size_t x1r_len,
    const float* x1i, size_t x1i_len,
    const float* wr, size_t wr_len,
    const float* wi, size_t wi_len,
    float* y0r, size_t y0r_len,
    float* y0i, size_t y0i_len,
    float* y1r, size_t y1r_len,
    float* y1i, size_t y1i_len);

__attribute__((noinline)) void cpp_dft2_f32(
    const float* __restrict__ x0r,
    const float* __restrict__ x0i,
    const float* __restrict__ x1r,
    const float* __restrict__ x1i,
    float* __restrict__ y0r,
    float* __restrict__ y0i,
    float* __restrict__ y1r,
    float* __restrict__ y1i,
    size_t n) {
    for (size_t i = 0; i < n; ++i) {
        y0r[i] = x0r[i] + x1r[i];
        y0i[i] = x0i[i] + x1i[i];
        y1r[i] = x0r[i] - x1r[i];
        y1i[i] = x0i[i] - x1i[i];
    }
}

__attribute__((noinline)) void cpp_twiddle_f32(
    const float* __restrict__ ar,
    const float* __restrict__ ai,
    const float* __restrict__ br,
    const float* __restrict__ bi,
    float* __restrict__ out_r,
    float* __restrict__ out_i,
    size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out_r[i] = ar[i] * br[i] - ai[i] * bi[i];
        out_i[i] = ar[i] * bi[i] + ai[i] * br[i];
    }
}

__attribute__((noinline)) void cpp_fused_dft2_twiddle_f32(
    const float* __restrict__ x0r,
    const float* __restrict__ x0i,
    const float* __restrict__ x1r,
    const float* __restrict__ x1i,
    const float* __restrict__ wr,
    const float* __restrict__ wi,
    float* __restrict__ y0r,
    float* __restrict__ y0i,
    float* __restrict__ y1r,
    float* __restrict__ y1i,
    size_t n) {
    for (size_t i = 0; i < n; ++i) {
        y0r[i] = x0r[i] + x1r[i];
        y0i[i] = x0i[i] + x1i[i];
        float t1r = x0r[i] - x1r[i];
        float t1i = x0i[i] - x1i[i];
        y1r[i] = t1r * wr[i] - t1i * wi[i];
        y1i[i] = t1r * wi[i] + t1i * wr[i];
    }
}

__attribute__((noinline)) void backport_fused_dft2_twiddle_f32(
    const float* x0r,
    const float* x0i,
    const float* x1r,
    const float* x1i,
    const float* wr,
    const float* wi,
    float* y0r,
    float* y0i,
    float* y1r,
    float* y1i,
    size_t n) {
    halide_fft_backport::halide_fft_dft2_twiddle_f32(
        x0r, x0i, x1r, x1i, wr, wi, y0r, y0i, y1r, y1i, n);
}

void exact_fma_dft2_twiddle_f32(
    const float* x0r,
    const float* x0i,
    const float* x1r,
    const float* x1i,
    const float* wr,
    const float* wi,
    float* y0r,
    float* y0i,
    float* y1r,
    float* y1i,
    size_t n) {
    for (size_t i = 0; i < n; ++i) {
        y0r[i] = x0r[i] + x1r[i];
        y0i[i] = x0i[i] + x1i[i];
        float t1r = x0r[i] - x1r[i];
        float t1i = x0i[i] - x1i[i];
        float neg_t1iwi = -(t1i * wi[i]);
        y1r[i] = std::fma(t1r, wr[i], neg_t1iwi);
        float t1iwr = t1i * wr[i];
        y1i[i] = std::fma(t1r, wi[i], t1iwr);
    }
}

bool ieee_equal(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

bool vec_ieee_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!ieee_equal(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

template <typename F>
double bench_median_ns_per_elem(F&& fn, size_t n, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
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
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) {
            m = d;
        }
    }
    return m;
}

inline void clobber(const void* p) {
    asm volatile("" : : "r"(p) : "memory");
}

}  // namespace

int main(int argc, char** argv) {
    const char* so_path = (argc > 1) ? argv[1] : "bazel-bin/libhalide_fft_rattle.so";
    void* handle = dlopen(so_path, RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
        return 1;
    }

    auto rattle_dft2 = reinterpret_cast<dft2_fn>(dlsym(handle, "halide_fft_dft2_f32"));
    auto rattle_twiddle = reinterpret_cast<twiddle_fn>(dlsym(handle, "halide_fft_twiddle_f32"));
    auto rattle_dft2_twiddle =
        reinterpret_cast<dft2_twiddle_fn>(dlsym(handle, "halide_fft_dft2_twiddle_f32"));
    if (!rattle_dft2 || !rattle_twiddle || !rattle_dft2_twiddle) {
        std::fprintf(stderr, "dlsym failed: %s\n", dlerror());
        dlclose(handle);
        return 1;
    }

    constexpr size_t N = 65536;
    constexpr int WARMUP = 100;
    constexpr int ITERS = 1000;

    std::vector<float> x0r(N), x0i(N), x1r(N), x1i(N);
    std::vector<float> br(N), bi(N);
    for (size_t i = 0; i < N; ++i) {
        float t = static_cast<float>(i) * 0.0012345f;
        x0r[i] = std::sin(t);
        x0i[i] = std::cos(t * 1.3f);
        x1r[i] = std::sin(t * 0.7f + 0.5f);
        x1i[i] = std::cos(t * 1.7f - 0.3f);
        float angle = -2.0f * 3.14159265358979323846f * static_cast<float>(i) / static_cast<float>(N);
        br[i] = std::cos(angle);
        bi[i] = std::sin(angle);
    }

    std::vector<float> cy0r(N), cy0i(N), cy1r(N), cy1i(N);
    std::vector<float> ry0r(N), ry0i(N), ry1r(N), ry1i(N);
    std::vector<float> cor(N), coi(N);
    std::vector<float> ror(N), roi(N);

    cpp_dft2_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                 cy0r.data(), cy0i.data(), cy1r.data(), cy1i.data(), N);
    rattle_dft2(x0r.data(), N, x0i.data(), N, x1r.data(), N, x1i.data(), N,
                ry0r.data(), N, ry0i.data(), N, ry1r.data(), N, ry1i.data(), N);

    float dft2_err = std::max({
        max_abs_diff(cy0r, ry0r),
        max_abs_diff(cy0i, ry0i),
        max_abs_diff(cy1r, ry1r),
        max_abs_diff(cy1i, ry1i),
    });

    cpp_twiddle_f32(x0r.data(), x0i.data(), br.data(), bi.data(), cor.data(), coi.data(), N);
    rattle_twiddle(x0r.data(), N, x0i.data(), N, br.data(), N, bi.data(), N,
                   ror.data(), N, roi.data(), N);

    float twiddle_err = std::max(max_abs_diff(cor, ror), max_abs_diff(coi, roi));

    double cpp_dft2_ns = bench_median_ns_per_elem([&]() {
        cpp_dft2_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                     cy0r.data(), cy0i.data(), cy1r.data(), cy1i.data(), N);
        clobber(cy0r.data());
    }, N, WARMUP, ITERS);

    double rattle_dft2_ns = bench_median_ns_per_elem([&]() {
        rattle_dft2(x0r.data(), N, x0i.data(), N, x1r.data(), N, x1i.data(), N,
                    ry0r.data(), N, ry0i.data(), N, ry1r.data(), N, ry1i.data(), N);
        clobber(ry0r.data());
    }, N, WARMUP, ITERS);

    double cpp_twiddle_ns = bench_median_ns_per_elem([&]() {
        cpp_twiddle_f32(x0r.data(), x0i.data(), br.data(), bi.data(), cor.data(), coi.data(), N);
        clobber(cor.data());
    }, N, WARMUP, ITERS);

    double rattle_twiddle_ns = bench_median_ns_per_elem([&]() {
        rattle_twiddle(x0r.data(), N, x0i.data(), N, br.data(), N, bi.data(), N,
                       ror.data(), N, roi.data(), N);
        clobber(ror.data());
    }, N, WARMUP, ITERS);

    // Fused dft2 + twiddle accuracy (64K, tails, +/-0, +/-Inf, NaN) and 4-way benchmark.
    std::vector<float> t1r_scratch(N), t1i_scratch(N);
    std::vector<float> uy0r(N), uy0i(N), uy1r(N), uy1i(N);
    std::vector<float> fy0r(N), fy0i(N), fy1r(N), fy1i(N);
    std::vector<float> ref_y0r(N), ref_y0i(N), ref_y1r(N), ref_y1i(N);
    std::vector<float> rfy0r(N), rfy0i(N), rfy1r(N), rfy1i(N);
    std::vector<float> bfy0r(N), bfy0i(N), bfy1r(N), bfy1i(N);

    cpp_dft2_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                 uy0r.data(), uy0i.data(), t1r_scratch.data(), t1i_scratch.data(), N);
    cpp_twiddle_f32(t1r_scratch.data(), t1i_scratch.data(), br.data(), bi.data(),
                    uy1r.data(), uy1i.data(), N);
    cpp_fused_dft2_twiddle_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                               br.data(), bi.data(),
                               fy0r.data(), fy0i.data(), fy1r.data(), fy1i.data(), N);
    exact_fma_dft2_twiddle_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                               br.data(), bi.data(),
                               ref_y0r.data(), ref_y0i.data(), ref_y1r.data(), ref_y1i.data(), N);
    rattle_dft2_twiddle(x0r.data(), N, x0i.data(), N, x1r.data(), N, x1i.data(), N,
                        br.data(), N, bi.data(), N,
                        rfy0r.data(), N, rfy0i.data(), N, rfy1r.data(), N, rfy1i.data(), N);
    backport_fused_dft2_twiddle_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                                    br.data(), bi.data(),
                                    bfy0r.data(), bfy0i.data(), bfy1r.data(), bfy1i.data(), N);

    float rattle_fused_exact_err = std::max({
        max_abs_diff(ref_y0r, rfy0r),
        max_abs_diff(ref_y0i, rfy0i),
        max_abs_diff(ref_y1r, rfy1r),
        max_abs_diff(ref_y1i, rfy1i),
    });
    float backport_fused_exact_err = std::max({
        max_abs_diff(ref_y0r, bfy0r),
        max_abs_diff(ref_y0i, bfy0i),
        max_abs_diff(ref_y1r, bfy1r),
        max_abs_diff(ref_y1i, bfy1i),
    });
    bool rattle_64k_bitexact = vec_ieee_equal(ref_y0r, rfy0r) && vec_ieee_equal(ref_y0i, rfy0i) &&
                               vec_ieee_equal(ref_y1r, rfy1r) && vec_ieee_equal(ref_y1i, rfy1i);
    bool backport_64k_bitexact = vec_ieee_equal(ref_y0r, bfy0r) && vec_ieee_equal(ref_y0i, bfy0i) &&
                                 vec_ieee_equal(ref_y1r, bfy1r) && vec_ieee_equal(ref_y1i, bfy1i);

    // Tail lengths (0, 1, 7, 8, 15, 16, 17, 20) for Rattle .so and C++ backport.
    for (size_t tail_n : {size_t{0}, size_t{1}, size_t{7}, size_t{8},
                          size_t{15}, size_t{16}, size_t{17}, size_t{20}}) {
        std::vector<float> tr0(tail_n), ti0(tail_n), tr1(tail_n), ti1(tail_n);
        std::vector<float> rr0(tail_n), ri0(tail_n), rr1(tail_n), ri1(tail_n);
        std::vector<float> br0(tail_n), bi0(tail_n), br1(tail_n), bi1(tail_n);
        exact_fma_dft2_twiddle_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                                   br.data(), bi.data(),
                                   tr0.data(), ti0.data(), tr1.data(), ti1.data(), tail_n);
        rattle_dft2_twiddle(x0r.data(), tail_n, x0i.data(), tail_n,
                            x1r.data(), tail_n, x1i.data(), tail_n,
                            br.data(), tail_n, bi.data(), tail_n,
                            rr0.data(), tail_n, ri0.data(), tail_n,
                            rr1.data(), tail_n, ri1.data(), tail_n);
        backport_fused_dft2_twiddle_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                                        br.data(), bi.data(),
                                        br0.data(), bi0.data(), br1.data(), bi1.data(), tail_n);
        if (!vec_ieee_equal(tr0, rr0) || !vec_ieee_equal(ti0, ri0) ||
            !vec_ieee_equal(tr1, rr1) || !vec_ieee_equal(ti1, ri1) ||
            !vec_ieee_equal(tr0, br0) || !vec_ieee_equal(ti0, bi0) ||
            !vec_ieee_equal(tr1, br1) || !vec_ieee_equal(ti1, bi1)) {
            std::fprintf(stderr, "Fused tail IEEE-754 check failed for N=%zu\n", tail_n);
            dlclose(handle);
            return 1;
        }
    }

    // Special values (+/-0.0, +/-Inf, NaN) across vector + scalar tail (N = 20) for Rattle .so.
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
        const std::vector<float> ewr = {
            PZERO, NZERO, 1.0f, -1.0f, PINF, NINF, PZERO, NZERO,
            QNAN,  2.0f,  PZERO, NZERO, PINF, NINF, 0.5f, QNAN,
            1.0f,  -1.0f, PINF,  QNAN
        };
        const std::vector<float> ewi = {
            NZERO, PZERO, -1.0f, 1.0f, NINF, PINF, NZERO, PZERO,
            -2.0f, QNAN,  PINF,  NINF, PZERO, NZERO, QNAN, 0.5f,
            NZERO, PZERO, NINF,  -0.5f
        };
        const size_t en = ex0r.size();
        std::vector<float> er0(en), ei0(en), er1(en), ei1(en);
        std::vector<float> rr0(en), ri0(en), rr1(en), ri1(en);
        exact_fma_dft2_twiddle_f32(ex0r.data(), ex0i.data(), ex1r.data(), ex1i.data(),
                                   ewr.data(), ewi.data(),
                                   er0.data(), ei0.data(), er1.data(), ei1.data(), en);
        rattle_dft2_twiddle(ex0r.data(), en, ex0i.data(), en,
                            ex1r.data(), en, ex1i.data(), en,
                            ewr.data(), en, ewi.data(), en,
                            rr0.data(), en, ri0.data(), en,
                            rr1.data(), en, ri1.data(), en);
        if (!vec_ieee_equal(er0, rr0) || !vec_ieee_equal(ei0, ri0) ||
            !vec_ieee_equal(er1, rr1) || !vec_ieee_equal(ei1, ri1)) {
            std::fprintf(stderr, "Rattle fused edge-case IEEE-754 check failed\n");
            dlclose(handle);
            return 1;
        }
    }

    double unfused_cpp_ns = bench_median_ns_per_elem([&]() {
        cpp_dft2_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                     uy0r.data(), uy0i.data(), t1r_scratch.data(), t1i_scratch.data(), N);
        cpp_twiddle_f32(t1r_scratch.data(), t1i_scratch.data(), br.data(), bi.data(),
                        uy1r.data(), uy1i.data(), N);
        clobber(uy0r.data());
        clobber(uy1r.data());
    }, N, WARMUP, ITERS);

    double fused_cpp_ns = bench_median_ns_per_elem([&]() {
        cpp_fused_dft2_twiddle_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                                   br.data(), bi.data(),
                                   fy0r.data(), fy0i.data(), fy1r.data(), fy1i.data(), N);
        clobber(fy0r.data());
        clobber(fy1r.data());
    }, N, WARMUP, ITERS);

    double rattle_fused_ns = bench_median_ns_per_elem([&]() {
        rattle_dft2_twiddle(x0r.data(), N, x0i.data(), N, x1r.data(), N, x1i.data(), N,
                            br.data(), N, bi.data(), N,
                            rfy0r.data(), N, rfy0i.data(), N, rfy1r.data(), N, rfy1i.data(), N);
        clobber(rfy0r.data());
        clobber(rfy1r.data());
    }, N, WARMUP, ITERS);

    double backport_fused_ns = bench_median_ns_per_elem([&]() {
        backport_fused_dft2_twiddle_f32(x0r.data(), x0i.data(), x1r.data(), x1i.data(),
                                        br.data(), bi.data(),
                                        bfy0r.data(), bfy0i.data(), bfy1r.data(), bfy1i.data(), N);
        clobber(bfy0r.data());
        clobber(bfy1r.data());
    }, N, WARMUP, ITERS);

    std::printf("N = %zu, warmup = %d, iters = %d\n", N, WARMUP, ITERS);
    std::printf("halide_fft_dft2_f32:    max_abs_err = %.3e | C++ = %.4f ns/elem | Rattle = %.4f ns/elem | speedup = %.2fx\n",
                dft2_err, cpp_dft2_ns, rattle_dft2_ns, cpp_dft2_ns / rattle_dft2_ns);
    std::printf("halide_fft_twiddle_f32: max_abs_err = %.3e | C++ = %.4f ns/elem | Rattle = %.4f ns/elem | speedup = %.2fx\n",
                twiddle_err, cpp_twiddle_ns, rattle_twiddle_ns, cpp_twiddle_ns / rattle_twiddle_ns);
    std::printf("halide_fft_dft2_twiddle_f32 (64K + tails + +/-0/Inf/NaN bit-exact: rattle=%s, backport=%s):\n",
                rattle_64k_bitexact ? "PASS" : "FAIL", backport_64k_bitexact ? "PASS" : "FAIL");
    std::printf("  Unfused 2-pass C++ (__restrict__, t1 scratch): %.4f ns/elem (1.00x)\n", unfused_cpp_ns);
    std::printf("  Fused 1-pass C++ (__restrict__, in-register):  %.4f ns/elem (%.2fx vs unfused)\n",
                fused_cpp_ns, unfused_cpp_ns / fused_cpp_ns);
    std::printf("  Fused Rattle .so (max_abs_err = %.3e):    %.4f ns/elem (%.2fx vs unfused, %.2fx vs fused C++)\n",
                rattle_fused_exact_err, rattle_fused_ns,
                unfused_cpp_ns / rattle_fused_ns, fused_cpp_ns / rattle_fused_ns);
    std::printf("  Fused C++ Backport (max_abs_err = %.3e):  %.4f ns/elem (%.2fx vs unfused, %.2fx vs fused C++)\n",
                backport_fused_exact_err, backport_fused_ns,
                unfused_cpp_ns / backport_fused_ns, fused_cpp_ns / backport_fused_ns);

    dlclose(handle);
    if (dft2_err > 1e-6f || twiddle_err > 1e-6f ||
        !rattle_64k_bitexact || !backport_64k_bitexact ||
        rattle_fused_exact_err != 0.0f || backport_fused_exact_err != 0.0f) {
        std::fprintf(stderr, "Accuracy check failed!\n");
        return 1;
    }
    return 0;
}
