// attention and its backward for short sequences and small heads, every head in one
// launch: one block per head, with the head's q, k and v (and for the backward dO, P and
// dS) in shared memory. same maths, shapes and causal mask as attention.cu and
// attention_backward.cu:
//
//    out = P @ v,  P = softmax(q @ k^T * s + mask),  s = 1 / sqrt(d)
//    dv = P^T @ dO,  dS = P * (dO @ v^T - rowsum(dO @ v^T * P)) * s
//    dq = dS @ k,  dk = dS^T @ q
//
// the naive versions do two matmuls per head in the forward and six in the backward, each
// its own launch. with a char GPT's 32 heads of 16 x 16 scores, that's 256 tiny launches a
// step, and the GPU spends its time starting them. here the forward and the backward are
// one launch each.
//
// in the backward each thread first takes whole query rows: P and dS for the row into
// shared memory, and dq for it. then, after the whole block has done that, whole key rows:
// dk and dv are sums down a column of dS and P. nothing is added by two threads, so the
// result is the same every run. dq, dk and dv are added into, like the other backwards.
//
// grouped-query attention (macrograd's num_kv_heads) is the group argument: query heads
// h = j * group .. j * group + group - 1 all read key and value head j, so k, v, dk and dv
// have BH / group heads. the forward still has one block per query head. the backward has
// one block per key head, which takes its query heads one after another, so dk and dv are
// still never added to by two threads. group = 1 is ordinary attention.
//
// it needs (T_q d + T_k d + T_k dv + T_q T_k) floats of shared memory for the forward and
// (T_q d + T_k d + T_k dv + T_q dv + 2 T_q T_k) for the backward, at most 48 KB:
// attention_small_fits says whether a shape does. T = 64 with d = 16 takes exactly 48 KB,
// and d = 32 or T = 128 is too much.
//
// checked against the CPU versions in double from attention.cu and attention_backward.cu.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/attention_small.cu -lcublas -o build/attention_small && ./build/attention_small

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
#include <cublas_v2.h>
#include "common.h"

#ifndef MACROGRAD_NO_MAIN
#define MACROGRAD_NO_MAIN
#define SMALL_OWNS_MAIN
#endif
namespace ab {
#include "attention_backward.cu"
}
#ifdef SMALL_OWNS_MAIN
#undef MACROGRAD_NO_MAIN
#endif

const int SMALL_THREADS = 64, SMALL_SHARED = 48 * 1024;

size_t small_forward_bytes(int T_q, int T_k, int d, int dv) {
    return ((size_t)T_q * d + (size_t)T_k * d + (size_t)T_k * dv + (size_t)T_q * T_k) * sizeof(float);
}

size_t small_backward_bytes(int T_q, int T_k, int d, int dv) {
    return ((size_t)T_q * d + (size_t)T_k * d + (size_t)T_k * dv + (size_t)T_q * dv + 2 * (size_t)T_q * T_k) *
           sizeof(float);
}

bool attention_small_fits(int T_q, int T_k, int d, int dv) {
    return small_backward_bytes(T_q, T_k, d, dv) <= SMALL_SHARED;
}

// count floats from src to dst, all threads of the block together
__device__ void load(float *dst, const float *src, int count) {
    for (int i = threadIdx.x; i < count; i += blockDim.x) dst[i] = src[i];
}

// P's row i into p (T_k floats), masked keys 0. returns nothing; the row sums to 1
__device__ void softmax_row(const float *Q, const float *K, float *p, int i, int T_q, int T_k, int d, float scale,
                            bool causal) {
    int last = causal ? T_k - T_q + i : T_k - 1;
    float m = -INFINITY;
    for (int j = 0; j <= last; j++) {
        float s = 0.0f;
        for (int c = 0; c < d; c++) s += Q[i * d + c] * K[j * d + c];
        p[j] = s * scale;
        m = fmaxf(m, p[j]);
    }
    float total = 0.0f;
    for (int j = 0; j <= last; j++) total += (p[j] = expf(p[j] - m));
    float inv = 1.0f / total;
    for (int j = 0; j < T_k; j++) p[j] = j <= last ? p[j] * inv : 0.0f;
}

__global__ void small_forward_kernel(const float *q, const float *k, const float *v, float *out, int T_q, int T_k,
                                     int d, int dv, float scale, bool causal, int group) {
    extern __shared__ float sh[];
    float *Q = sh, *K = Q + T_q * d, *V = K + T_k * d, *P = V + T_k * dv;
    size_t h = blockIdx.x, hk = h / group;
    load(Q, q + h * T_q * d, T_q * d);
    load(K, k + hk * T_k * d, T_k * d);
    load(V, v + hk * T_k * dv, T_k * dv);
    __syncthreads();
    for (int i = threadIdx.x; i < T_q; i += blockDim.x) {
        float *p = P + (size_t)i * T_k;
        softmax_row(Q, K, p, i, T_q, T_k, d, scale, causal);
        for (int c = 0; c < dv; c++) {
            float acc = 0.0f;
            for (int j = 0; j < T_k; j++) acc += p[j] * V[j * dv + c];
            out[(h * T_q + i) * dv + c] = acc;
        }
    }
}

__global__ void small_backward_kernel(const float *q, const float *k, const float *v, const float *dO, float *dq,
                                      float *dk, float *dv_out, int T_q, int T_k, int d, int dv, float scale,
                                      bool causal, int group) {
    extern __shared__ float sh[];
    float *Q = sh, *K = Q + T_q * d, *V = K + T_k * d, *G = V + T_k * dv, *P = G + T_q * dv, *S = P + T_q * T_k;
    size_t hk = blockIdx.x;
    load(K, k + hk * T_k * d, T_k * d);
    load(V, v + hk * T_k * dv, T_k * dv);
    for (size_t h = hk * group; h < (hk + 1) * group; h++) {
        load(Q, q + h * T_q * d, T_q * d);
        load(G, dO + h * T_q * dv, T_q * dv);
        __syncthreads();
        // query rows: P, dP = dO_i . v_j, then dS, and dq_i = sum_j dS_ij k_j
        for (int i = threadIdx.x; i < T_q; i += blockDim.x) {
            float *p = P + (size_t)i * T_k, *ds = S + (size_t)i * T_k;
            softmax_row(Q, K, p, i, T_q, T_k, d, scale, causal);
            float dot = 0.0f;
            for (int j = 0; j < T_k; j++) {
                float dp = 0.0f;
                for (int c = 0; c < dv; c++) dp += G[i * dv + c] * V[j * dv + c];
                ds[j] = dp;
                dot += dp * p[j];
            }
            for (int j = 0; j < T_k; j++) ds[j] = p[j] * (ds[j] - dot) * scale;
            for (int c = 0; c < d; c++) {
                float acc = 0.0f;
                for (int j = 0; j < T_k; j++) acc += ds[j] * K[j * d + c];
                dq[(h * T_q + i) * d + c] += acc;
            }
        }
        __syncthreads();
        // key rows: dk_j = sum_i dS_ij q_i, dv_j = sum_i P_ij dO_i
        for (int j = threadIdx.x; j < T_k; j += blockDim.x) {
            for (int c = 0; c < d; c++) {
                float acc = 0.0f;
                for (int i = 0; i < T_q; i++) acc += S[(size_t)i * T_k + j] * Q[i * d + c];
                dk[(hk * T_k + j) * d + c] += acc;
            }
            for (int c = 0; c < dv; c++) {
                float acc = 0.0f;
                for (int i = 0; i < T_q; i++) acc += P[(size_t)i * T_k + j] * G[i * dv + c];
                dv_out[(hk * T_k + j) * dv + c] += acc;
            }
        }
        // the next query head overwrites Q, G, P and S
        __syncthreads();
    }
}

void check_fits(int T_q, int T_k, int d, int dv) {
    if (!attention_small_fits(T_q, T_k, d, dv)) {
        fprintf(stderr, "attention_small: %d x %d with d %d, dv %d needs %zu bytes of shared memory, more than %d\n",
                T_q, T_k, d, dv, small_backward_bytes(T_q, T_k, d, dv), SMALL_SHARED);
        exit(1);
    }
}

// same arguments as attention.cu's versions, and group; S isn't used. BH counts query heads
void attention_small(const float *q, const float *k, const float *v, float *, float *out, int BH, int T_q, int T_k,
                     int d, int dv, bool causal, int group = 1) {
    check_fits(T_q, T_k, d, dv);
    small_forward_kernel<<<BH, SMALL_THREADS, small_forward_bytes(T_q, T_k, d, dv)>>>(
        q, k, v, out, T_q, T_k, d, dv, 1.0f / sqrtf((float)d), causal, group);
}

void attention_small_backward(const float *q, const float *k, const float *v, const float *dO, float *dq, float *dk,
                              float *dv_out, int BH, int T_q, int T_k, int d, int dv, bool causal,
                              int group = 1) {
    check_fits(T_q, T_k, d, dv);
    small_backward_kernel<<<BH / group, SMALL_THREADS, small_backward_bytes(T_q, T_k, d, dv)>>>(
        q, k, v, dO, dq, dk, dv_out, T_q, T_k, d, dv, 1.0f / sqrtf((float)d), causal, group);
}

template <typename F>
float time_small(F launch) {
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
const size_t CAP = (size_t)1 << 22, PAST = 1024;

// fills shared memory on every SM with nan. shared memory isn't cleared between launches,
// so a kernel that forgets to load part of a buffer can find the right values left there
// by the launch before it, which used the same layout; this makes it find nan instead
__global__ void poison_shared_kernel() {
    extern __shared__ float sh[];
    for (int i = threadIdx.x; i < SMALL_SHARED / (int)sizeof(float); i += blockDim.x) sh[i] = NAN;
}

void poison_shared() {
    int sms;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    poison_shared_kernel<<<sms * 8, 256, SMALL_SHARED>>>();
}

struct Bufs {
    float *q, *k, *v, *dO, *out, *dq, *dk, *dv, *P, *dP;
};

std::vector<float> get(const float *d, size_t n) {
    std::vector<float> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

void put(float *d, const std::vector<float> &h) {
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
}

// largest |got - want| / size, nan counting as infinite
double rel_err(const std::vector<float> &got, const std::vector<double> &want, const std::vector<double> &size) {
    double e = 0.0;
    for (size_t i = 0; i < want.size(); i++) {
        double x = fabs(got[i] - want[i]) / fmax(size[i], 1e-30);
        e = fmax(e, std::isnan(x) ? INFINITY : x);
    }
    return e;
}

// forward and backward of one shape against the CPU in double. the inputs are nan past
// their end, out is nan past its end, and dq, dk, dv hold a finite marker past theirs,
// which has to be there afterwards. with groups, the CPU gets every key and value head
// written out once per query head, and its dk and dv added up over each group
bool check_shape(int BH, int T_q, int T_k, int d, int dv, bool causal, int group, Bufs b, std::mt19937 &rng, double *worst) {
    std::uniform_real_distribution<double> u(-1.0, 1.0), wide(-2.0, 2.0);
    size_t nq = (size_t)BH * T_q * d, nk = (size_t)BH / group * T_k * d, nv = (size_t)BH / group * T_k * dv, no = (size_t)BH * T_q * dv;
    std::vector<double> q(nq), k(nk), v(nv), dO(no);
    for (auto &x : q) x = (float)wide(rng);
    for (auto &x : k) x = (float)wide(rng);
    for (auto &x : v) x = (float)u(rng);
    for (auto &x : dO) x = (float)u(rng);
    std::vector<float> qf(q.begin(), q.end()), kf(k.begin(), k.end()), vf(v.begin(), v.end()), gf(dO.begin(), dO.end());
    float *in[] = {b.q, b.k, b.v, b.dO, b.out};
    for (float *p : in) CUDA_CHECK(cudaMemset(p, 0xff, CAP * sizeof(float)));
    put(b.q, qf), put(b.k, kf), put(b.v, vf), put(b.dO, gf);

    auto spread = [&](const std::vector<double> &x, size_t head) {
        std::vector<double> y;
        for (int h = 0; h < BH; h++) y.insert(y.end(), x.begin() + h / group * head, x.begin() + (h / group + 1) * head);
        return y;
    };
    auto add_up = [&](std::vector<double> &x, size_t head) {
        std::vector<double> y(x.size() / group, 0.0);
        for (size_t i = 0; i < x.size(); i++) y[i / head / group * head + i % head] += x[i];
        x = y;
    };
    size_t hk = (size_t)T_k * d, hv = (size_t)T_k * dv;
    k = spread(k, hk), v = spread(v, hv);
    kf.assign(k.begin(), k.end()), vf.assign(v.begin(), v.end());

    // forward
    std::vector<double> want_out, size_out;
    ab::naive::cpu_attention(qf, kf, vf, BH, T_q, T_k, d, dv, causal, want_out, size_out);
    poison_shared();
    attention_small(b.q, b.k, b.v, nullptr, b.out, BH, T_q, T_k, d, dv, causal, group);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> got_out = get(b.out, no + PAST);
    double ef = rel_err(got_out, want_out, size_out);
    bool past = true;
    for (size_t i = no; i < no + PAST; i++) past = past && std::isnan(got_out[i]);

    // backward, into gradients that start at random values
    std::vector<double> dq, dk, dvv, sq, sk, sv;
    ab::cpu_backward(q, k, v, dO, BH, T_q, T_k, d, dv, causal, dq, dk, dvv, sq, sk, sv);
    add_up(dk, hk), add_up(sk, hk), add_up(dvv, hv), add_up(sv, hv);
    std::vector<double> *grads[] = {&dq, &dk, &dvv}, *sizes[] = {&sq, &sk, &sv};
    float *outs[] = {b.dq, b.dk, b.dv};
    float marker;
    memset(&marker, 0x40, sizeof(float));
    for (int t = 0; t < 3; t++) {
        std::vector<float> start(grads[t]->size() + PAST, marker);
        for (size_t i = 0; i < grads[t]->size(); i++) {
            start[i] = (float)u(rng);
            (*grads[t])[i] += start[i];
            (*sizes[t])[i] += fabs(start[i]);
        }
        put(outs[t], start);
    }
    poison_shared();
    attention_small_backward(b.q, b.k, b.v, b.dO, b.dq, b.dk, b.dv, BH, T_q, T_k, d, dv, causal, group);
    CUDA_CHECK(cudaGetLastError());
    double eb = 0.0;
    for (int t = 0; t < 3; t++) {
        std::vector<float> got = get(outs[t], grads[t]->size() + PAST);
        eb = fmax(eb, rel_err(got, *grads[t], *sizes[t]));
        for (size_t i = grads[t]->size(); i < got.size(); i++) past = past && got[i] == marker;
    }
    *worst = fmax(*worst, fmax(ef, eb));
    double tol = 2e-6 * sqrt((double)d) + 1e-6 * sqrt((double)std::max(T_q, T_k));
    bool ok = ef < tol && eb < tol && past;
    if (!ok) {
        printf("  %d heads in groups of %d, %d x %d, d %d dv %d%s: forward %.2e, backward %.2e (tol %.2e)%s\n", BH, group, T_q, T_k, d, dv,
               causal ? ", causal" : "", ef, eb, tol, past ? "" : ", wrote past the end");
    }
    return ok;
}

int main() {
    Bufs b;
    float **all[] = {&b.q, &b.k, &b.v, &b.dO, &b.out, &b.dq, &b.dk, &b.dv};
    for (auto p : all) CUDA_CHECK(cudaMalloc(p, CAP * sizeof(float)));
    const size_t scores = (size_t)1 << 22;
    CUDA_CHECK(cudaMalloc(&b.P, scores * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&b.dP, scores * sizeof(float)));
    CUBLAS_CHECK(cublasCreate(&ab::lin::g_cublas));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("gpu: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    std::mt19937 rng(0);

    // more rows than threads (65, 70), more keys than queries, d != dv, one value
    int shapes[][5] = {{1, 1, 1, 1, 1},   {3, 7, 7, 8, 8},    {32, 16, 16, 8, 8}, {2, 5, 9, 4, 3},
                       {4, 33, 33, 16, 16}, {2, 64, 64, 8, 8}, {1, 40, 70, 6, 10}, {5, 65, 65, 4, 4},
                       {2, 70, 70, 2, 2}, {7, 16, 48, 32, 32}};
    bool ok = true;
    double worst = 0.0;
    for (auto &s : shapes) {
        if (!attention_small_fits(s[1], s[2], s[3], s[4])) {
            printf("  shape %d x %d, d %d doesn't fit, left out\n", s[1], s[2], s[3]);
            ok = false;
            continue;
        }
        for (bool causal : {false, true}) ok = check_shape(s[0], s[1], s[2], s[3], s[4], causal, 1, b, rng, &worst) && ok;
    }
    printf("10 shapes, causal and not, against the CPU in double: largest error %.2e, %s\n", worst,
           ok ? "ok" : "WRONG");
    // heads, group, T_q, T_k, d, dv: the last one is multi-query attention, one key head for all
    int grouped[][6] = {{32, 2, 16, 16, 8, 8}, {32, 4, 16, 16, 8, 8}, {6, 3, 5, 9, 4, 3}, {4, 2, 65, 65, 4, 4},
                        {8, 4, 40, 70, 6, 10}, {8, 8, 16, 48, 16, 16}};
    double worst_g = 0.0;
    bool ok_g = true;
    for (auto &s : grouped) {
        for (bool causal : {false, true}) ok_g = check_shape(s[0], s[2], s[3], s[4], s[5], causal, s[1], b, rng, &worst_g) && ok_g;
    }
    printf("6 shapes with grouped heads, causal and not: largest error %.2e, %s\n", worst_g, ok_g ? "ok" : "WRONG");
    ok = ok && ok_g;
    bool fits = attention_small_fits(64, 64, 8, 8) && attention_small_fits(16, 16, 8, 8) &&
                attention_small_fits(64, 64, 16, 16) && !attention_small_fits(64, 64, 32, 32) && !attention_small_fits(128, 128, 8, 8);
    printf("which shapes fit: %s\n", fits ? "as expected" : "WRONG");
    ok = ok && fits;

    // the same answer every run
    {
        int BH = 32, T = 16, d = 8;
        size_t n = (size_t)BH * T * d;
        CUDA_CHECK(cudaMemset(b.dq, 0, n * sizeof(float)));
        attention_small_backward(b.q, b.k, b.v, b.dO, b.dq, b.dk, b.dv, BH, T, T, d, d, true);
        std::vector<float> first = get(b.dq, n);
        CUDA_CHECK(cudaMemset(b.dq, 0, n * sizeof(float)));
        attention_small_backward(b.q, b.k, b.v, b.dO, b.dq, b.dk, b.dv, BH, T, T, d, d, true);
        bool same = memcmp(first.data(), get(b.dq, n).data(), n * sizeof(float)) == 0;
        printf("backward twice: %s\n", same ? "the same to the bit" : "DIFFERENT");
        ok = ok && same;
    }

    // time against the naive versions, which launch per head
    printf("\n| heads | T | d | causal | naive fwd | small fwd | naive bwd | small bwd |\n");
    int timed[][3] = {{32, 16, 8}, {256, 16, 8}, {32, 64, 8}, {256, 64, 8}, {64, 32, 16}};
    for (auto &t : timed) {
        int BH = t[0], T = t[1], d = t[2];
        float nf = time_small([&] { ab::naive::attention_naive(b.q, b.k, b.v, b.P, b.out, BH, T, T, d, d, true); });
        float sf = time_small([&] { attention_small(b.q, b.k, b.v, nullptr, b.out, BH, T, T, d, d, true); });
        float nb = time_small([&] {
            ab::attention_backward(b.q, b.k, b.v, b.dO, b.dq, b.dk, b.dv, b.P, b.dP, b.out, BH, T, T, d, d, true);
        });
        float sb = time_small([&] { attention_small_backward(b.q, b.k, b.v, b.dO, b.dq, b.dk, b.dv, BH, T, T, d, d, true); });
        printf("| %d | %d | %d | yes | %.1f us | %.1f us | %.1f us | %.1f us |\n", BH, T, d, nf * 1e3, sf * 1e3,
               nb * 1e3, sb * 1e3);
    }

    printf("\n| heads | key heads | T | d | forward | backward |\n");
    for (int T : {16, 64}) {
        for (int group : {1, 2, 4, 8}) {
            float f = time_small([&] { attention_small(b.q, b.k, b.v, nullptr, b.out, 256, T, T, 8, 8, true, group); });
            float w = time_small([&] {
                attention_small_backward(b.q, b.k, b.v, b.dO, b.dq, b.dk, b.dv, 256, T, T, 8, 8, true, group);
            });
            printf("| 256 | %d | %d | 8 | %.1f us | %.1f us |\n", 256 / group, T, f * 1e3, w * 1e3);
        }
    }

    CUBLAS_CHECK(cublasDestroy(ab::lin::g_cublas));
    for (auto p : all) CUDA_CHECK(cudaFree(*p));
    CUDA_CHECK(cudaFree(b.P));
    CUDA_CHECK(cudaFree(b.dP));
    printf("\n%s\n", ok ? "all ok" : "SOMETHING IS WRONG");
    return ok ? 0 : 1;
}
#endif
