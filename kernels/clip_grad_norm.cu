// gradient clipping by the global norm, like macrograd's clip_grad_norm: all gradients
// as one long vector g, and if its length is over max_norm, every value is scaled by
// max_norm / |g| so the length becomes max_norm. the direction stays the same.
//
//    |g| = sqrt(sum of g_i^2),   g_i *= max_norm / |g|  when |g| > max_norm
//
// three launches and no wait for the CPU, so it can go in a CUDA graph:
//   1. PARTS blocks each add up the squares of a fixed stretch of g, in double, and write
//      one partial sum
//   2. one block adds the partial sums in a fixed order, and writes |g| and the scale
//   3. every value is multiplied by the scale, read from the GPU; with a scale of 1 the
//      threads return without writing
// the stretches and the order of the adds don't change from run to run, so neither does
// the answer. the squares are added in double, so the only error left is rounding |g| and
// the scale to float: |g| within 6e-8 of itself and each clipped value within 1.2e-7,
// which the test holds it to. added in float, |g| comes out further off than that.
//
// checked against a CPU version in double and against macrograd's clip_grad_norm on the
// same numbers (tests/clip_macrograd.txt, from tests/make_clip_fixture.py).
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/clip_grad_norm.cu -o build/clip_grad_norm && ./build/clip_grad_norm

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
#include "common.h"

const int CLIP_THREADS = 256, CLIP_PARTS = 224;

__device__ double block_sum_double(double x) {
    __shared__ double warp_sums[CLIP_THREADS / 32];
    for (int o = 16; o > 0; o /= 2) x += __shfl_down_sync(0xffffffffu, x, o);
    if (threadIdx.x % 32 == 0) warp_sums[threadIdx.x / 32] = x;
    __syncthreads();
    x = 0.0;
    if (threadIdx.x < 32) {
        x = threadIdx.x < CLIP_THREADS / 32 ? warp_sums[threadIdx.x] : 0.0;
        for (int o = 16; o > 0; o /= 2) x += __shfl_down_sync(0xffffffffu, x, o);
    }
    return x;  // in thread 0
}

// block b adds up the squares of g[b * chunk, (b + 1) * chunk)
__global__ void squares_kernel(const float *g, size_t n, size_t chunk, double *parts) {
    size_t begin = blockIdx.x * chunk, end = min(n, begin + chunk);
    double s = 0.0;
    for (size_t i = begin + threadIdx.x; i < end; i += blockDim.x) s += (double)g[i] * g[i];
    s = block_sum_double(s);
    if (threadIdx.x == 0) parts[blockIdx.x] = s;
}

// norm_scale[0] = |g| and norm_scale[1] = the factor for every value
__global__ void norm_kernel(const double *parts, int count, float max_norm, float *norm_scale) {
    double s = 0.0;
    for (int p = threadIdx.x; p < count; p += blockDim.x) s += parts[p];
    s = block_sum_double(s);
    if (threadIdx.x == 0) {
        double norm = sqrt(s);
        norm_scale[0] = (float)norm;
        norm_scale[1] = norm > max_norm ? (float)(max_norm / norm) : 1.0f;
    }
}

__global__ void scale_kernel(float *g, size_t n, const float *norm_scale) {
    float scale = norm_scale[1];
    if (scale == 1.0f) {
        return;
    }
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        g[i] *= scale;
    }
}

double *g_clip_parts = nullptr;

// norm_scale: 2 floats on the GPU, |g| from before clipping and the scale used
void clip_grad_norm(float *g, size_t n, float max_norm, float *norm_scale) {
    if (!g_clip_parts) {
        CUDA_CHECK(cudaMalloc(&g_clip_parts, CLIP_PARTS * sizeof(double)));
    }
    size_t chunk = std::max<size_t>(1, (n + CLIP_PARTS - 1) / CLIP_PARTS);
    int count = (int)((n + chunk - 1) / chunk);
    if (count > 0) {
        squares_kernel<<<count, CLIP_THREADS>>>(g, n, chunk, g_clip_parts);
    }
    norm_kernel<<<1, CLIP_THREADS>>>(g_clip_parts, count, max_norm, norm_scale);
    scale_kernel<<<CLIP_PARTS, CLIP_THREADS>>>(g, n, norm_scale);
}

#ifndef MACROGRAD_NO_MAIN
const size_t CAP = ((size_t)1 << 24) + 4096, PAST = 1024;

template <typename F>
float time_ms(F launch) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    launch();  // warmup
    CUDA_CHECK(cudaEventRecord(start));
    for (int it = 0; it < 50; it++) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / 50;
}

// one case against the CPU in double: the norm, and every clipped value. past the end the
// buffer holds a finite marker, which has to stay
bool check(const std::vector<float> &g0, float max_norm, float *d_g, float *d_ns, double *norm_err, double *val_err) {
    size_t n = g0.size();
    float marker;
    memset(&marker, 0x40, sizeof(float));
    std::vector<float> start(n + PAST, marker);
    std::copy(g0.begin(), g0.end(), start.begin());
    CUDA_CHECK(cudaMemcpy(d_g, start.data(), start.size() * sizeof(float), cudaMemcpyHostToDevice));
    clip_grad_norm(d_g, n, max_norm, d_ns);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> got(n + PAST);
    float ns[2];
    CUDA_CHECK(cudaMemcpy(got.data(), d_g, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ns, d_ns, sizeof(ns), cudaMemcpyDeviceToHost));
    double total = 0.0;
    for (float x : g0) total += (double)x * x;
    total = sqrt(total);
    double scale = total > max_norm ? max_norm / total : 1.0;
    *norm_err = fmax(*norm_err, fabs(ns[0] - total) / fmax(total, 1e-30));
    bool ok = !std::isnan(ns[0]);
    for (size_t i = 0; i < n; i++) {
        double want = g0[i] * scale, e = fabs(got[i] - want) / fmax(fabs(want), 1e-30);
        if (want == 0.0) e = got[i] == 0.0f ? 0.0 : INFINITY;
        *val_err = fmax(*val_err, std::isnan(e) ? INFINITY : e);
        // nothing to clip: the values have to be untouched, bit for bit
        if (scale == 1.0 && memcmp(&got[i], &g0[i], sizeof(float))) ok = false;
    }
    for (size_t i = n; i < got.size(); i++) ok = ok && got[i] == marker;
    return ok;
}

int main() {
    float *d_g, *d_ns, *d_copy;
    CUDA_CHECK(cudaMalloc(&d_g, CAP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_copy, CAP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ns, 2 * sizeof(float)));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("gpu: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    bool ok = true;

    // macrograd: a few gradient tensors, one max_norm under their norm and one over
    {
        std::ifstream f("tests/clip_macrograd.txt");
        size_t n;
        f >> n;
        std::vector<float> g(n);
        for (auto &x : g) f >> x;
        bool read = (bool)f;
        double worst = 0.0;
        for (int c = 0; c < 2 && read; c++) {
            double max_norm, norm;
            f >> max_norm >> norm;
            std::vector<double> want(n);
            for (auto &x : want) f >> x;
            if (!f) {
                read = false;
                break;
            }
            CUDA_CHECK(cudaMemcpy(d_g, g.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            clip_grad_norm(d_g, n, (float)max_norm, d_ns);
            std::vector<float> got(n);
            float ns[2];
            CUDA_CHECK(cudaMemcpy(got.data(), d_g, n * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ns, d_ns, sizeof(ns), cudaMemcpyDeviceToHost));
            worst = fmax(worst, fabs(ns[0] - norm) / norm);
            for (size_t i = 0; i < n; i++) worst = fmax(worst, fabs(got[i] - want[i]) / fmax(fabs(want[i]), 1e-30));
        }
        if (!read) {
            printf("macrograd: couldn't read tests/clip_macrograd.txt, run from the repo root\n");
            ok = false;
        } else {
            bool good = worst < 1.5e-7;
            printf("macrograd (%zu values, clipped and not): largest relative difference %.2e, %s\n", n, worst,
                   good ? "ok" : "WRONG");
            ok = ok && good;
        }
    }

    // sizes around the block and chunk sizes, small and big values, clipped and not
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    double norm_err = 0.0, val_err = 0.0;
    bool cases = true;
    for (size_t n : {(size_t)1, (size_t)7, (size_t)224, (size_t)225, (size_t)1000, (size_t)65537, (size_t)1 << 20,
                     ((size_t)1 << 24) + 3}) {
        std::vector<float> g(n);
        for (auto &x : g) x = u(rng);
        // a few huge values and some tiny ones, so the squares span a wide range
        for (size_t i = 0; i < std::min<size_t>(n, 3); i++) g[i * (n / 3 + 1) % n] = 1e3f * (i + 1);
        for (size_t i = 3; i < std::min<size_t>(n, 1000); i += 7) g[i] = 1e-12f;
        double total = 0.0;
        for (float x : g) total += (double)x * x;
        total = sqrt(total);
        for (double frac : {0.5, 2.0}) {
            if (!check(g, (float)(total * frac), d_g, d_ns, &norm_err, &val_err)) {
                printf("  n %zu, max_norm %.3g: WRONG\n", n, total * frac);
                cases = false;
            }
        }
    }
    cases = cases && norm_err < 1.5e-7 && val_err < 1.5e-7;
    printf("8 sizes, clipped and not: largest norm error %.2e, value error %.2e, %s\n", norm_err, val_err,
           cases ? "ok" : "WRONG");
    ok = ok && cases;
    // all zeros: norm 0, nothing clipped, no nan
    {
        std::vector<float> zeros(1000, 0.0f);
        double ne = 0.0, ve = 0.0;
        bool good = check(zeros, 1.0f, d_g, d_ns, &ne, &ve) && ne == 0.0 && ve == 0.0;
        printf("all zeros: %s\n", good ? "ok" : "WRONG");
        ok = ok && good;
    }
    // the same bits every run
    {
        size_t n = (size_t)1 << 24;
        std::vector<float> g(n);
        for (auto &x : g) x = u(rng);
        float a[2], b[2];
        for (float *out : {a, b}) {
            CUDA_CHECK(cudaMemcpy(d_g, g.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            clip_grad_norm(d_g, n, 1.0f, d_ns);
            CUDA_CHECK(cudaMemcpy(out, d_ns, sizeof(a), cudaMemcpyDeviceToHost));
        }
        bool same = memcmp(a, b, sizeof(a)) == 0;
        printf("twice on 2^24 values: %s\n", same ? "the same to the bit" : "DIFFERENT");
        ok = ok && same;
    }

    // 2^24 values: clipped (reads g twice, writes it once, 12 bytes a value) and not (4).
    // every clipped call halves the norm, so the next one has to clip again
    size_t n = (size_t)1 << 24;
    std::vector<float> h(n);
    for (auto &x : h) x = u(rng);
    CUDA_CHECK(cudaMemcpy(d_g, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    double norm0 = 0.0;
    for (float x : h) norm0 += (double)x * x;
    norm0 = sqrt(norm0);
    int calls = 0;
    float clipped = time_ms([&] { clip_grad_norm(d_g, n, (float)(norm0 / pow(2.0, ++calls)), d_ns); });
    float last[2];
    CUDA_CHECK(cudaMemcpy(last, d_ns, sizeof(last), cudaMemcpyDeviceToHost));
    bool halved = fabs(last[1] - 0.5f) < 1e-3f;
    printf("\nthe timed calls all clipped: %s\n", halved ? "yes" : "NO");
    ok = ok && halved;
    float kept = time_ms([&] { clip_grad_norm(d_g, n, 1e30f, d_ns); });
    float copy = time_ms([&] { CUDA_CHECK(cudaMemcpy(d_copy, d_g, n * sizeof(float), cudaMemcpyDeviceToDevice)); });
    printf("2^24 values: clipped %.3f ms %.1f GB/s, not clipped %.3f ms %.1f GB/s, memcpy %.3f ms %.1f GB/s\n",
           clipped, 12.0 * n / (clipped * 1e-3) / 1e9, kept, 4.0 * n / (kept * 1e-3) / 1e9, copy,
           8.0 * n / (copy * 1e-3) / 1e9);

    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_copy));
    CUDA_CHECK(cudaFree(d_ns));
    printf("\n%s\n", ok ? "all ok" : "SOMETHING IS WRONG");
    return ok ? 0 : 1;
}
#endif
