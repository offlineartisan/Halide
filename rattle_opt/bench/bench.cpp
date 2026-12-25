#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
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
    if (!rattle_dft2 || !rattle_twiddle) {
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

    std::printf("N = %zu, warmup = %d, iters = %d\n", N, WARMUP, ITERS);
    std::printf("halide_fft_dft2_f32:    max_abs_err = %.3e | C++ = %.4f ns/elem | Rattle = %.4f ns/elem | speedup = %.2fx\n",
                dft2_err, cpp_dft2_ns, rattle_dft2_ns, cpp_dft2_ns / rattle_dft2_ns);
    std::printf("halide_fft_twiddle_f32: max_abs_err = %.3e | C++ = %.4f ns/elem | Rattle = %.4f ns/elem | speedup = %.2fx\n",
                twiddle_err, cpp_twiddle_ns, rattle_twiddle_ns, cpp_twiddle_ns / rattle_twiddle_ns);

    dlclose(handle);
    if (dft2_err > 1e-6f || twiddle_err > 1e-6f) {
        std::fprintf(stderr, "Accuracy check failed!\n");
        return 1;
    }
    return 0;
}
