// the gate of swiglu, LLaMA's feed-forward (Shazeer, 2020), as macrograd's nn.swiglu
// computes it: out = down(silu(gate(x)) * up(x)). the three linear layers are matmuls, and
// between them sits one elementwise step, done here in one kernel:
//
//    out = silu(a) * b,   a = gate(x), b = up(x)
//
// and its backward, added into da and db:
//
//    da += dout * b * silu'(a),   db += dout * silu(a)
//
// silu and its slope are the Silu op from elementwise.cu. one thread per value.
//
// checked against a CPU version in double, the slope against finite differences there,
// and against macrograd's a.silu() * b on the same numbers (tests/swiglu_macrograd.txt,
// from tests/make_swiglu_fixture.py).
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/swiglu.cu -o build/swiglu && ./build/swiglu

#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
#include "common.h"

#ifndef MACROGRAD_NO_MAIN
#define MACROGRAD_NO_MAIN
#define SWIGLU_OWNS_MAIN
#endif
namespace ew {
#include "elementwise.cu"
}
#ifdef SWIGLU_OWNS_MAIN
#undef MACROGRAD_NO_MAIN
#endif

const int THREADS = 256;

__global__ void swiglu_gate_kernel(const float *a, const float *b, float *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ew::Silu::forward(a[i]) * b[i];
    }
}

__global__ void swiglu_gate_backward_kernel(const float *a, const float *b, const float *dout, float *da, float *db,
                                            size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = dout[i];
        da[i] += g * b[i] * ew::Silu::slope(a[i]);
        db[i] += g * ew::Silu::forward(a[i]);
    }
}

void swiglu_gate(const float *a, const float *b, float *out, size_t n) {
    swiglu_gate_kernel<<<(unsigned)((n + THREADS - 1) / THREADS), THREADS>>>(a, b, out, n);
}

void swiglu_gate_backward(const float *a, const float *b, const float *dout, float *da, float *db, size_t n) {
    swiglu_gate_backward_kernel<<<(unsigned)((n + THREADS - 1) / THREADS), THREADS>>>(a, b, dout, da, db, n);
}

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

#ifndef MACROGRAD_NO_MAIN
int main() {
    const size_t n = ((size_t)1 << 24) + 7, PAST = 4096;
    float *a, *b, *dout, *out, *da, *db;
    float **bufs[] = {&a, &b, &dout, &out, &da, &db};
    for (auto p : bufs) CUDA_CHECK(cudaMalloc(p, (n + PAST) * sizeof(float)));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("gpu: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    bool ok = true;

    // macrograd
    {
        std::ifstream f("tests/swiglu_macrograd.txt");
        size_t m;
        f >> m;
        std::vector<double> arr[6];
        for (int k = 0; k < 6; k++) {
            arr[k].resize(m);
            for (auto &v : arr[k]) f >> v;
        }
        if (!f) {
            printf("macrograd: couldn't read tests/swiglu_macrograd.txt, run from the repo root\n");
            ok = false;
        } else {
            float *dst[] = {a, b, dout};
            for (int k = 0; k < 3; k++) {
                std::vector<float> v(arr[k].begin(), arr[k].end());
                CUDA_CHECK(cudaMemcpy(dst[k], v.data(), m * sizeof(float), cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaMemset(da, 0, m * sizeof(float)));
            CUDA_CHECK(cudaMemset(db, 0, m * sizeof(float)));
            swiglu_gate(a, b, out, m);
            swiglu_gate_backward(a, b, dout, da, db, m);
            float *res[] = {out, da, db};
            double w = 0.0;
            for (int k = 0; k < 3; k++) {
                std::vector<float> got(m);
                CUDA_CHECK(cudaMemcpy(got.data(), res[k], m * sizeof(float), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < m; i++) w = fmax(w, std::isnan(got[i]) ? INFINITY : fabs(got[i] - arr[3 + k][i]));
            }
            bool good = w < 1e-6;
            printf("macrograd (%zu values): largest difference %.2e, %s\n", m, w, good ? "ok" : "WRONG");
            ok = ok && good;
        }
    }

    // the slope formula against finite differences, in double
    bool fd = ew::slopes_match_finite_differences(ew::silu_ref, ew::silu_slope_ref);
    printf("silu slope vs finite differences: %s\n", fd ? "ok" : "WRONG");
    ok = ok && fd;

    // 2^24 + 7 values, a in [-6, 6] plus edge values, b, dout and the gradients' starting
    // values in [-1, 1]; errors relative to 1 + |value|, as in elementwise.cu
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> wide(-6.0f, 6.0f), unit(-1.0f, 1.0f);
    std::vector<float> ha(n), hb(n), hd(n), da0(n), db0(n);
    for (size_t i = 0; i < n; i++) ha[i] = wide(rng), hb[i] = unit(rng), hd[i] = unit(rng), da0[i] = unit(rng), db0[i] = unit(rng);
    float special[] = {0.0f, -0.0f, 1e-7f, -1e-7f, 30.0f, -30.0f, 100.0f, -100.0f};
    for (int i = 0; i < 8; i++) ha[i] = special[i];
    float *src[] = {ha.data(), hb.data(), hd.data(), da0.data(), db0.data()};
    float *dst[] = {a, b, dout, da, db};
    for (int k = 0; k < 5; k++) {
        CUDA_CHECK(cudaMemset(dst[k], 0xff, (n + PAST) * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dst[k], src[k], n * sizeof(float), cudaMemcpyHostToDevice));
    }
    // past the end, a, b, dout, da and db hold 3.004 (bytes 0x40) instead of nan: a thread
    // that runs past the end then writes a number to out, or changes da and db, which the
    // check sees, where nan in would give nan out
    for (float *p : {a, b, dout, da, db}) CUDA_CHECK(cudaMemset(p + n, 0x40, PAST * sizeof(float)));
    CUDA_CHECK(cudaMemset(out, 0xff, (n + PAST) * sizeof(float)));
    swiglu_gate(a, b, out, n);
    swiglu_gate_backward(a, b, dout, da, db, n);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> g_out(n + PAST), g_da(n + PAST), g_db(n + PAST);
    CUDA_CHECK(cudaMemcpy(g_out.data(), out, g_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_da.data(), da, g_da.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_db.data(), db, g_db.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double e[3] = {0, 0, 0};
    for (size_t i = 0; i < n; i++) {
        double x = ha[i], s = ew::silu_ref(x);
        double want[3] = {s * hb[i], da0[i] + (double)hd[i] * hb[i] * ew::silu_slope_ref(x), db0[i] + (double)hd[i] * s};
        float got[3] = {g_out[i], g_da[i], g_db[i]};
        for (int k = 0; k < 3; k++) {
            double x_ = ew::err(got[k], want[k]);
            e[k] = fmax(e[k], std::isnan(x_) ? INFINITY : x_);
        }
    }
    bool past = true;
    float marker;
    memset(&marker, 0x40, sizeof(float));
    for (size_t i = n; i < n + PAST; i++) past = past && std::isnan(g_out[i]) && g_da[i] == marker && g_db[i] == marker;
    bool good = e[0] < 1e-6 && e[1] < 1e-6 && e[2] < 1e-6 && past;
    printf("%zu values: largest errors out %.2e, da %.2e, db %.2e%s, %s\n", n, e[0], e[1], e[2],
           past ? "" : ", wrote past the end", good ? "ok" : "WRONG");
    ok = ok && good;

    // forward reads a and b and writes out, 12 bytes a value; backward reads a, b, dout, da,
    // db and writes da and db, 28
    float f = time_ms([&] { swiglu_gate(a, b, out, n); });
    float bw = time_ms([&] { swiglu_gate_backward(a, b, dout, da, db, n); });
    float c = time_ms([&] { CUDA_CHECK(cudaMemcpy(out, a, n * sizeof(float), cudaMemcpyDeviceToDevice)); });
    printf("\nforward %.3f ms %.1f GB/s, backward %.3f ms %.1f GB/s, memcpy %.3f ms %.1f GB/s\n", f,
           12.0 * n / (f * 1e-3) / 1e9, bw, 28.0 * n / (bw * 1e-3) / 1e9, c, 8.0 * n / (c * 1e-3) / 1e9);

    for (auto p : bufs) CUDA_CHECK(cudaFree(*p));
    printf("\n%s\n", ok ? "all ok" : "SOMETHING IS WRONG");
    return ok ? 0 : 1;
}
#endif
