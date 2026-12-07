// a linear layer, y = x @ W + b, and its backward, for x (R, I), W (I, O), b (O,) and
// y (R, O), all stored row by row (R rows of the batch, I inputs, O outputs).
//
// with dy = dL/dy, the gradient that arrives at y:
//   dx = dy @ W^T     each input feeds every output through its row of W
//   dW = x^T @ dy     W[i][o] meets x[r][i] once in every row r
//   db = sum of dy over the rows
// the backward adds into dx, dW and db instead of overwriting them, like the elementwise
// kernels, since a value used twice gets its gradient from both places.
//
// all three matmuls use the 2d register blocked kernel from matmul_blocked.cu, the fastest
// one here, with two changes:
// 1. TA and TB say that A or B is stored transposed. dx needs W^T and dW needs x^T, and
//    reading them in place saves writing a transposed copy first. the loads then step down
//    the stored matrix so that neighbouring threads still read neighbouring floats
// 2. at the end each value of C can add a bias (forward) or add into what C already holds
//    (backward)
// db is a column sum, done by its own kernel.
// linear_forward_many and linear_backward_many do several linears that read the same
// input, like q, k and v, with one launch per matmul for all of them (see Batch).
//
// the 2d kernel's 128 x 128 blocks are too big for a small batch: a batch of 64 with 128
// outputs is one block, so one SM does the whole forward. matmul() picks a layout by shape
// (see Plan): 64 x 64 blocks unless the matmul is big, and if those are still too few, K
// split into parts that separate blocks work out, then a second kernel adds the parts in a
// fixed order.
//
// checked against a CPU version in double and against macrograd's linear on the same
// numbers (tests/linear_macrograd.txt, from tests/make_linear_fixture.py), and timed
// against the same passes done with cublasSgemm.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native kernels/linear.cu -lcublas -o build/linear && ./build/linear

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <vector>
#include <cublas_v2.h>
#include "common.h"

#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t st = (call);                                             \
        if (st != CUBLAS_STATUS_SUCCESS) {                                      \
            fprintf(stderr, "%s:%d cublas error %d\n", __FILE__, __LINE__, (int)st); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ---- the matmul: C (M, N) = A (M, K) @ B (K, N) ----

// the tile sizes: a block makes a BM x BN piece of C, each thread a TM x TN square of it,
// walking along K BK at a time. Big is the kernel from matmul_blocked.cu. Small has a
// quarter of the area, for shapes where Big would leave SMs with nothing to do
template <int BM_, int BN_, int TM_, int TN_>
struct Tile {
    static constexpr int BM = BM_, BN = BN_, BK = 8, TM = TM_, TN = TN_;
    static constexpr int THREADS = (BM / TM) * (BN / TN);
};
using Big = Tile<128, 128, 8, 8>;
using Small = Tile<64, 64, 4, 4>;
const int THREADS = 256;  // both tiles use 256 threads, and so do the small kernels below

// A(r, c) is A[r * K + c], or A[c * M + r] when A is stored transposed, as a (K, M) matrix.
// B(r, c) is B[r * N + c], or B[c * K + r] when B is stored as (N, K).
// the tile index idx is split so that neighbouring threads load neighbouring floats of
// the stored matrix, down a row of it either way. k_end is where this block's part of K
// stops (K itself unless K is split), and everything from there on loads as 0
template <typename T, bool TA, bool TB>
__device__ void load_tiles(const float *A, const float *B, float *As, float *Bs, int M, int N, int K, int k_end,
                           int row0, int col0, int k0) {
    for (int idx = threadIdx.x; idx < T::BM * T::BK; idx += T::THREADS) {
        int r = TA ? idx % T::BM : idx / T::BK, c = TA ? idx / T::BM : idx % T::BK;
        int gr = row0 + r, gc = k0 + c;
        float v = 0.0f;
        if (gr < M && gc < k_end) {
            v = TA ? A[(size_t)gc * M + gr] : A[(size_t)gr * K + gc];
        }
        As[r * T::BK + c] = v;
    }
    for (int idx = threadIdx.x; idx < T::BK * T::BN; idx += T::THREADS) {
        int r = TB ? idx % T::BK : idx / T::BN, c = TB ? idx / T::BK : idx % T::BN;
        int gr = k0 + r, gc = col0 + c;
        float v = 0.0f;
        if (gr < k_end && gc < N) {
            v = TB ? B[(size_t)gc * K + gr] : B[(size_t)gr * N + gc];
        }
        Bs[r * T::BN + c] = v;
    }
}

// each thread makes a TM x TN square of C in registers, as in matmul_blocked.cu, from the
// part of K from blockIdx.z * k_chunk on. with one part (gridDim.z == 1):
//   C = A @ B + bias          when bias is given (one value per column)
//   C = C + A @ B             when accumulate is set
// with several, block z writes its partial sum to the z-th M x N slice of C, which is
// then a scratch buffer, and add_parts finishes the job.
// Finish can then fold an elementwise step into the same write, for a training loop that
// wants fewer kernels: relu(C), or C set to 0 wherever mask <= 0 (the backward of a relu,
// whose output is the mask). both come after the bias and the accumulate
struct Finish {
    bool relu = false;
    const float *mask = nullptr;  // M x N, like C
};

// several matmuls of the same shape in one launch: the g-th reads A + g * a_step and
// B + g * b_step and writes C + g * c_step, with bias + g * bias_step. with sum set they
// all add into the one C instead, in order g = 0, 1, ..., as count matmuls with accumulate
// would one after another. block z works on matmul z / splits, part z % splits of K, so
// each matmul is cut up and added up just as it would be alone, and the results are the
// same to the bit; only the number of launches changes. for linears that read the same
// input, like q, k and v
struct Batch {
    int count = 1;
    size_t a_step = 0, b_step = 0, c_step = 0, bias_step = 0;
    bool sum = false;
};

__device__ float finish(float v, Finish f, size_t i) {
    if (f.relu) {
        v = fmaxf(v, 0.0f);
    }
    if (f.mask && f.mask[i] <= 0.0f) {
        v = 0.0f;
    }
    return v;
}

template <typename T, bool TA, bool TB>
__global__ void matmul_2d(const float *A, const float *B, float *C, const float *bias, bool accumulate,
                          int M, int N, int K, int k_chunk, Finish fin, Batch bt) {
    constexpr int BM = T::BM, BN = T::BN, BK = T::BK, TM = T::TM, TN = T::TN;
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    int tcol = threadIdx.x % (BN / TN), trow = threadIdx.x / (BN / TN);
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    int splits = gridDim.z / bt.count, g = blockIdx.z / splits;
    A += g * bt.a_step, B += g * bt.b_step;
    int k_begin = blockIdx.z % splits * k_chunk, k_end = min(K, k_begin + k_chunk);
    float acc[TM][TN] = {};
    float a[TM], b[TN];
    for (int k0 = k_begin; k0 < k_end; k0 += BK) {
        load_tiles<T, TA, TB>(A, B, As, Bs, M, N, K, k_end, row0, col0, k0);
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            for (int i = 0; i < TM; i++) {
                a[i] = As[(trow * TM + i) * BK + k];
            }
            for (int j = 0; j < TN; j++) {
                b[j] = Bs[k * BN + tcol * TN + j];
            }
            for (int i = 0; i < TM; i++) {
                for (int j = 0; j < TN; j++) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }
        __syncthreads();
    }
    // straight into C, or into the z-th slice of the parts buffer that C then is
    bool direct = splits == 1 && !bt.sum;
    float *out = direct ? C + g * bt.c_step : C + (size_t)blockIdx.z * M * N;
    for (int i = 0; i < TM; i++) {
        for (int j = 0; j < TN; j++) {
            int r = row0 + trow * TM + i, c = col0 + tcol * TN + j;
            if (r < M && c < N) {
                float v = acc[i][j];
                if (direct) {
                    if (bias) {
                        v += bias[g * bt.bias_step + c];
                    }
                    if (accumulate) {
                        v += out[(size_t)r * N + c];
                    }
                    v = finish(v, fin, (size_t)r * N + c);
                }
                out[(size_t)r * N + c] = v;
            }
        }
    }
}

// adds the parts in order z = 0, 1, 2, ..., so the result is the same on every run, then
// the bias or what C held. in a batch, matmul g's parts are g * splits ... g * splits +
// splits - 1, and with sum each matmul's total is added to the ones before it, in order
__global__ void add_parts(const float *parts, int splits, float *C, const float *bias, bool accumulate, int M, int N,
                          Finish fin, Batch bt) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t MN = (size_t)M * N;
    if (i < (bt.sum ? 1 : bt.count) * MN) {
        int g = (int)(i / MN), first = bt.sum ? 0 : g, last = bt.sum ? bt.count : g + 1;
        size_t j = i % MN;
        float *c = C + g * bt.c_step;
        float total = 0.0f;
        for (int h = first; h < last; h++) {
            float v = 0.0f;
            for (int z = 0; z < splits; z++) {
                v += parts[((size_t)h * splits + z) * MN + j];
            }
            if (bias) {
                v += bias[h * bt.bias_step + j % N];
            }
            if (h > first) {
                v += total;
            } else if (accumulate) {
                v += c[j];
            }
            total = v;
        }
        c[j] = finish(total, fin, j);
    }
}

// scratch space for the parts, grown when a bigger matmul needs more. cudaMalloc waits for
// the GPU, so after the first step of a training loop it isn't called again
float *g_parts = nullptr;
size_t g_parts_size = 0;

float *parts_buffer(size_t n) {
    if (n > g_parts_size) {
        if (g_parts) {
            CUDA_CHECK(cudaFree(g_parts));
        }
        CUDA_CHECK(cudaMalloc(&g_parts, n * sizeof(float)));
        g_parts_size = n;
    }
    return g_parts;
}

int sm_count() {
    static int sms = 0;
    if (sms == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    }
    return sms;
}

template <typename T, bool TA, bool TB>
void run(const float *A, const float *B, float *C, const float *bias, bool accumulate, int M, int N, int K, int splits,
         Finish fin = {}, Batch bt = {}) {
    // parts of K a whole number of BK steps long, and no empty ones
    int k_chunk = ((K + splits - 1) / splits + T::BK - 1) / T::BK * T::BK;
    splits = (K + k_chunk - 1) / k_chunk;
    dim3 grid((N + T::BN - 1) / T::BN, (M + T::BM - 1) / T::BM, bt.count * splits);
    if (splits == 1 && !bt.sum) {
        matmul_2d<T, TA, TB><<<grid, T::THREADS>>>(A, B, C, bias, accumulate, M, N, K, k_chunk, fin, bt);
    } else {
        size_t MN = (size_t)M * N, outputs = bt.sum ? 1 : bt.count;
        float *parts = parts_buffer((size_t)bt.count * splits * MN);
        matmul_2d<T, TA, TB><<<grid, T::THREADS>>>(A, B, parts, nullptr, false, M, N, K, k_chunk, Finish{}, bt);
        add_parts<<<(unsigned)((outputs * MN + THREADS - 1) / THREADS), THREADS>>>(parts, splits, C, bias, accumulate,
                                                                                   M, N, fin, bt);
    }
}

// how a matmul is laid out on the GPU:
//   FIXED: Big tiles always, the kernel from before this change
//   AUTO: Big tiles only for big matmuls, at least 8 blocks per SM: 2 fit on an SM at once,
//         and with fewer rounds the last one leaves SMs idle (at 1024 x 1024 x 1024, 64 Big
//         blocks take 1.17 ms and 256 Small ones 0.87). otherwise Small tiles, and if those
//         give fewer than 2 blocks per SM, K is split into enough parts to make that many,
//         each part at least 32 long. the readme has the sweep these numbers came from
//   SPLIT: Small tiles and K in up to 4 parts, whatever the shape, so the test can check
//         the split path on every shape
// a batch gets the layout one of its matmuls would get alone
enum Plan { FIXED, AUTO, SPLIT };

template <bool TA, bool TB>
void matmul(const float *A, const float *B, float *C, const float *bias, bool accumulate, int M, int N, int K,
            Plan plan = AUTO, Finish fin = {}, Batch bt = {}) {
    if (plan == FIXED) {
        run<Big, TA, TB>(A, B, C, bias, accumulate, M, N, K, 1, fin, bt);
        return;
    }
    if (plan == SPLIT) {
        run<Small, TA, TB>(A, B, C, bias, accumulate, M, N, K, std::min(4, (K + 7) / 8), fin, bt);
        return;
    }
    long sms = sm_count();
    long big = (long)((M + 127) / 128) * ((N + 127) / 128);
    if (big >= 8 * sms) {
        run<Big, TA, TB>(A, B, C, bias, accumulate, M, N, K, 1, fin, bt);
        return;
    }
    long small = (long)((M + 63) / 64) * ((N + 63) / 64);
    int splits = 1;
    if (small < 2 * sms) {
        splits = (int)std::min<long>((2 * sms + small - 1) / small, std::max(1, K / 32));
    }
    run<Small, TA, TB>(A, B, C, bias, accumulate, M, N, K, splits, fin, bt);
}

// ---- db: column sums ----

// db[o] += sum over r of dy[r][o]. a block covers 32 columns with 32 x 8 threads: the 32
// threads of a warp take neighbouring columns, so each row is read in one go, and the 8
// warps take every 8th row. then the 8 partial sums of each column are added in shared
// memory, always in the same order, so the result doesn't change from run to run
// with add false it overwrites db instead. block row y does the y-th of several, at dy +
// y * dy_step and db + y * db_step
__global__ void column_sum(const float *dy, float *db, int R, int O, bool add, size_t dy_step, size_t db_step) {
    __shared__ float part[8][32];
    dy += blockIdx.y * dy_step, db += blockIdx.y * db_step;
    int c = blockIdx.x * 32 + threadIdx.x;
    float s = 0.0f;
    if (c < O) {
        for (int r = threadIdx.y; r < R; r += 8) {
            s += dy[(size_t)r * O + c];
        }
    }
    part[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0 && c < O) {
        float total = 0.0f;
        for (int w = 0; w < 8; w++) {
            total += part[w][threadIdx.x];
        }
        db[c] = (add ? db[c] : 0.0f) + total;
    }
}

void launch_column_sum(const float *dy, float *db, int R, int O, bool add = true, int count = 1, size_t dy_step = 0,
                       size_t db_step = 0) {
    column_sum<<<dim3((O + 31) / 32, count), dim3(32, 8)>>>(dy, db, R, O, add, dy_step, db_step);
}

// ---- the layer ----

// y = x @ W + b
template <Plan P>
void forward_with(const float *x, const float *W, const float *b, float *y, int R, int I, int O) {
    matmul<false, false>(x, W, y, b, false, R, O, I, P);
}

// dx += dy @ W^T, dW += x^T @ dy, db += column sums of dy. dx can be null when the
// input needs no gradient, like the images going into a first layer
template <Plan P>
void backward_with(const float *x, const float *W, const float *dy, float *dx, float *dW, float *db, int R, int I,
                   int O) {
    // dy is (R, O) and W^T is W (I, O) read as (O, I)
    if (dx) {
        matmul<false, true>(dy, W, dx, nullptr, true, R, I, O, P);
    }
    // x^T is x (R, I) read as (I, R), and dy is (R, O)
    matmul<true, false>(x, dy, dW, nullptr, true, I, O, R, P);
    launch_column_sum(dy, db, R, O);
}

// count linears that read the same x, like q, k and v, with one launch for each matmul
// instead of one per layer: layer g's weights are at W + g * p_step and its bias at
// b + g * p_step (in a model's weight buffer each layer's W and b come right before the
// next layer's, so both step the same), and its output at y + g * y_step. dy, dW and db
// step the same way. the results are the same to the bit as count calls of the above
template <Plan P>
void forward_many_with(const float *x, const float *W, const float *b, float *y, int count, size_t p_step,
                       size_t y_step, int R, int I, int O) {
    matmul<false, false>(x, W, y, b, false, R, O, I, P, {}, Batch{count, 0, p_step, y_step, p_step, false});
}

template <Plan P>
void backward_many_with(const float *x, const float *W, const float *dy, float *dx, float *dW, float *db, int count,
                        size_t p_step, size_t y_step, int R, int I, int O) {
    // every layer's dy @ W^T adds into the one dx, in order
    if (dx) {
        matmul<false, true>(dy, W, dx, nullptr, true, R, I, O, P, {}, Batch{count, y_step, p_step, 0, 0, true});
    }
    matmul<true, false>(x, dy, dW, nullptr, true, I, O, R, P, {}, Batch{count, 0, y_step, p_step, 0, false});
    launch_column_sum(dy, db, R, O, true, count, y_step, p_step);
}

// what other files use: the matmuls pick their layout by shape
void linear_forward(const float *x, const float *W, const float *b, float *y, int R, int I, int O) {
    forward_with<AUTO>(x, W, b, y, R, I, O);
}

void linear_backward(const float *x, const float *W, const float *dy, float *dx, float *dW, float *db, int R, int I,
                     int O) {
    backward_with<AUTO>(x, W, dy, dx, dW, db, R, I, O);
}

void linear_forward_many(const float *x, const float *W, const float *b, float *y, int count, size_t p_step,
                         size_t y_step, int R, int I, int O) {
    forward_many_with<AUTO>(x, W, b, y, count, p_step, y_step, R, I, O);
}

void linear_backward_many(const float *x, const float *W, const float *dy, float *dx, float *dW, float *db, int count,
                          size_t p_step, size_t y_step, int R, int I, int O) {
    backward_many_with<AUTO>(x, W, dy, dx, dW, db, count, p_step, y_step, R, I, O);
}

// the same with cublasSgemm. cuBLAS stores matrices column by column, so a row-major
// (m, n) matrix is the column-major (n, m) one, its transpose: ask for C^T = B^T @ A^T

cublasHandle_t g_cublas;

__global__ void add_bias(float *y, const float *b, int R, int O) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)R * O) {
        y[i] += b[i % O];
    }
}

void cublas_forward(const float *x, const float *W, const float *b, float *y, int R, int I, int O) {
    const float one = 1.0f, zero = 0.0f;
    // y^T (O, R) = W^T (O, I) @ x^T (I, R)
    CUBLAS_CHECK(cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, O, R, I, &one, W, O, x, I, &zero, y, O));
    add_bias<<<(unsigned)(((size_t)R * O + 255) / 256), 256>>>(y, b, R, O);
}

void cublas_backward(const float *x, const float *W, const float *dy, float *dx, float *dW, float *db,
                     int R, int I, int O) {
    const float one = 1.0f;
    // dx^T (I, R) += W (I, O) @ dy^T (O, R). the stored W is W^T in column-major, so transpose it
    if (dx) {
        CUBLAS_CHECK(cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, I, R, O, &one, W, O, dy, O, &one, dx, I));
    }
    // dW^T (O, I) += dy^T (O, R) @ x (R, I). the stored x is x^T in column-major, so transpose it
    CUBLAS_CHECK(cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, O, I, R, &one, dy, O, x, I, &one, dW, O));
    launch_column_sum(dy, db, R, O);
}

typedef void (*Forward)(const float *, const float *, const float *, float *, int, int, int);
typedef void (*Backward)(const float *, const float *, const float *, float *, float *, float *, int, int, int);
const int VERSIONS = 4;
const char *NAMES[] = {"fixed", "auto", "split", "cublas"};
const Forward FORWARDS[] = {forward_with<FIXED>, linear_forward, forward_with<SPLIT>, cublas_forward};
const Backward BACKWARDS[] = {backward_with<FIXED>, linear_backward, backward_with<SPLIT>, cublas_backward};

template <typename F>
float time_ms(F launch) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    launch();  // warmup
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    int iters = ms > 50.0f ? 3 : ms > 5.0f ? 10 : 100;
    CUDA_CHECK(cudaEventRecord(start));
    for (int it = 0; it < iters; it++) {
        launch();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / iters;
}

// ---- CPU side ----

// what the GPU should hold after a forward and a backward, in double, with the size of
// what went into each value: the sum of |term| over everything added. the error is
// measured against that, since a float sum is only as exact as its largest terms allow
struct Expected {
    std::vector<double> y, dx, dW, db, y_s, dx_s, dW_s, db_s;
};

Expected reference(const std::vector<float> &x, const std::vector<float> &W, const std::vector<float> &b,
                   const std::vector<float> &dy, const std::vector<float> &dx0, const std::vector<float> &dW0,
                   const std::vector<float> &db0, int R, int I, int O) {
    Expected e;
    e.y.assign((size_t)R * O, 0.0);
    e.y_s.assign((size_t)R * O, 0.0);
    e.dx.assign(dx0.begin(), dx0.end());
    e.dW.assign(dW0.begin(), dW0.end());
    e.db.assign(db0.begin(), db0.end());
    for (size_t n = 0; n < e.dx.size(); n++) e.dx_s.push_back(fabs(e.dx[n]));
    for (size_t n = 0; n < e.dW.size(); n++) e.dW_s.push_back(fabs(e.dW[n]));
    for (size_t n = 0; n < e.db.size(); n++) e.db_s.push_back(fabs(e.db[n]));
    for (int r = 0; r < R; r++) {
        for (int o = 0; o < O; o++) {
            size_t ro = (size_t)r * O + o;
            e.y[ro] = b[o];
            e.y_s[ro] = fabs(b[o]);
            e.db[o] += dy[ro];
            e.db_s[o] += fabs(dy[ro]);
            for (int i = 0; i < I; i++) {
                size_t ri = (size_t)r * I + i, io = (size_t)i * O + o;
                double fwd = (double)x[ri] * W[io];
                e.y[ro] += fwd;
                e.y_s[ro] += fabs(fwd);
                double gx = (double)dy[ro] * W[io];
                e.dx[ri] += gx;
                e.dx_s[ri] += fabs(gx);
                double gw = (double)x[ri] * dy[ro];
                e.dW[io] += gw;
                e.dW_s[io] += fabs(gw);
            }
        }
    }
    return e;
}

double max_error(const std::vector<float> &got, const std::vector<double> &want, const std::vector<double> &scale) {
    double worst = 0.0;
    for (size_t n = 0; n < got.size(); n++) {
        double e = fabs(got[n] - want[n]) / fmax(scale[n], 1e-30);
        worst = fmax(worst, std::isnan(e) ? INFINITY : e);
    }
    return worst;
}

const size_t CAP = (size_t)1 << 24;  // every buffer holds this many floats
const size_t PAST = 1024;            // floats after each output checked for stray writes

struct Buffers {
    float *x, *W, *b, *dy, *y, *dx, *dW, *db;
};

// fills the buffer with nan, then copies v to its start, so a read past the end of v
// gets nan and a write past it can be seen
void upload(float *d, const std::vector<float> &v) {
    CUDA_CHECK(cudaMemset(d, 0xff, CAP * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
}

// copies n floats back, and checks the PAST floats after them are still nan
std::vector<float> download(const float *d, size_t n, bool *untouched) {
    std::vector<float> v(n + PAST);
    CUDA_CHECK(cudaMemcpy(v.data(), d, v.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t k = n; k < v.size(); k++) {
        *untouched = *untouched && std::isnan(v[k]);
    }
    v.resize(n);
    return v;
}

std::vector<float> random_vector(size_t n, std::mt19937 &rng) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto &a : v) a = uniform(rng);
    return v;
}

// runs a forward and a backward with every version on one shape and checks all four
// outputs. the gradients start at random values, so the check sees that they're added to
bool check_shape(int R, int I, int O, Buffers d, std::mt19937 &rng) {
    auto x = random_vector((size_t)R * I, rng), W = random_vector((size_t)I * O, rng);
    auto b = random_vector(O, rng), dy = random_vector((size_t)R * O, rng);
    auto dx0 = random_vector((size_t)R * I, rng), dW0 = random_vector((size_t)I * O, rng);
    auto db0 = random_vector(O, rng);
    Expected e = reference(x, W, b, dy, dx0, dW0, db0, R, I, O);
    // the largest sum has max(I, O, R) terms, plus one for the bias or starting value
    double tol = 8.0 * sqrt((double)std::max({I, O, R}) + 1) * 6e-8;
    bool ok = true;
    for (int v = 0; v < VERSIONS; v++) {
        upload(d.x, x);
        upload(d.W, W);
        upload(d.b, b);
        upload(d.dy, dy);
        upload(d.dx, dx0);
        upload(d.dW, dW0);
        upload(d.db, db0);
        CUDA_CHECK(cudaMemset(d.y, 0xff, CAP * sizeof(float)));
        FORWARDS[v](d.x, d.W, d.b, d.y, R, I, O);
        BACKWARDS[v](d.x, d.W, d.dy, d.dx, d.dW, d.db, R, I, O);
        CUDA_CHECK(cudaGetLastError());
        bool untouched = true;
        double errs[4] = {
            max_error(download(d.y, (size_t)R * O, &untouched), e.y, e.y_s),
            max_error(download(d.dx, (size_t)R * I, &untouched), e.dx, e.dx_s),
            max_error(download(d.dW, (size_t)I * O, &untouched), e.dW, e.dW_s),
            max_error(download(d.db, O, &untouched), e.db, e.db_s),
        };
        const char *what[] = {"y", "dx", "dW", "db"};
        for (int k = 0; k < 4; k++) {
            if (!(errs[k] < tol)) {
                printf("  %d x %d -> %d, %s: %s error %.2e (tol %.2e)\n", R, I, O, NAMES[v], what[k], errs[k], tol);
                ok = false;
            }
        }
        if (!untouched) {
            printf("  %d x %d -> %d, %s: wrote past the end of an output\n", R, I, O, NAMES[v]);
            ok = false;
        }
    }
    return ok;
}

// the same numbers through macrograd's linear (pure python, in double): the GPU's float
// results should match them to float precision
bool check_macrograd(const char *path, Buffers d) {
    std::ifstream f(path);
    if (!f) {
        printf("macrograd: %s not found, run from the repo root\n", path);
        return false;
    }
    int R, I, O;
    f >> R >> I >> O;
    size_t sizes[] = {(size_t)R * I, (size_t)I * O, (size_t)O, (size_t)R * O,
                      (size_t)R * O, (size_t)R * I, (size_t)I * O, (size_t)O};
    std::vector<double> arr[8];
    for (int k = 0; k < 8; k++) {
        arr[k].resize(sizes[k]);
        for (auto &v : arr[k]) f >> v;
    }
    if (!f) {
        printf("macrograd: couldn't read %s\n", path);
        return false;
    }
    auto as_float = [](const std::vector<double> &v) { return std::vector<float>(v.begin(), v.end()); };
    bool ok = true;
    for (int v = 0; v < VERSIONS; v++) {
        upload(d.x, as_float(arr[0]));
        upload(d.W, as_float(arr[1]));
        upload(d.b, as_float(arr[2]));
        upload(d.dy, as_float(arr[3]));
        upload(d.dx, std::vector<float>(sizes[5], 0.0f));  // macrograd's grads start at 0
        upload(d.dW, std::vector<float>(sizes[6], 0.0f));
        upload(d.db, std::vector<float>(sizes[7], 0.0f));
        FORWARDS[v](d.x, d.W, d.b, d.y, R, I, O);
        BACKWARDS[v](d.x, d.W, d.dy, d.dx, d.dW, d.db, R, I, O);
        CUDA_CHECK(cudaGetLastError());
        float *outs[] = {d.y, d.dx, d.dW, d.db};
        double worst = 0.0;
        for (int k = 0; k < 4; k++) {
            bool untouched = true;
            std::vector<float> got = download(outs[k], sizes[4 + k], &untouched);
            for (size_t n = 0; n < got.size(); n++) {
                double e = fabs(got[n] - arr[4 + k][n]);
                worst = fmax(worst, std::isnan(e) ? INFINITY : e);
            }
        }
        // the inputs are about 1 and at most 10 terms are added, so a few float roundings
        bool good = worst < 1e-6;
        printf("macrograd (%d x %d -> %d), %s: largest difference %.2e, %s\n", R, I, O, NAMES[v], worst,
               good ? "ok" : "WRONG");
        ok = ok && good;
    }
    return ok;
}

// count linears on one shape through the batched path, laid out with gaps between them,
// against the same linears done one at a time with the same plan. the one-at-a-time path
// is checked above, so every output, gaps and the floats past the end included, has to
// come out the same to the bit
template <Plan P>
bool check_many(int count, int R, int I, int O, Buffers d, std::mt19937 &rng) {
    size_t p_step = (size_t)I * O + O + 3, y_step = (size_t)R * O + 5;
    size_t p_n = count * p_step, y_n = count * y_step;
    auto x = random_vector((size_t)R * I, rng), params = random_vector(p_n, rng), dy = random_vector(y_n, rng);
    auto dx0 = random_vector((size_t)R * I, rng), grads0 = random_vector(p_n, rng);
    for (size_t k = 0; k < p_n; k++) {
        if (k % p_step >= (size_t)I * O + O) grads0[k] = NAN;  // the gaps
    }
    std::vector<float> got[2][3];
    for (int way = 0; way < 2; way++) {
        upload(d.x, x);
        upload(d.W, params);
        upload(d.dy, dy);
        upload(d.dx, dx0);
        upload(d.dW, grads0);
        CUDA_CHECK(cudaMemset(d.y, 0xff, CAP * sizeof(float)));
        const float *b = d.W + (size_t)I * O;
        float *db = d.dW + (size_t)I * O;
        if (way == 0) {
            forward_many_with<P>(d.x, d.W, b, d.y, count, p_step, y_step, R, I, O);
            backward_many_with<P>(d.x, d.W, d.dy, d.dx, d.dW, db, count, p_step, y_step, R, I, O);
        } else {
            for (int g = 0; g < count; g++) {
                forward_with<P>(d.x, d.W + g * p_step, b + g * p_step, d.y + g * y_step, R, I, O);
            }
            for (int g = 0; g < count; g++) {
                backward_with<P>(d.x, d.W + g * p_step, d.dy + g * y_step, d.dx, d.dW + g * p_step, db + g * p_step,
                                 R, I, O);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        bool untouched = true;
        got[way][0] = download(d.y, y_n + PAST, &untouched);
        got[way][1] = download(d.dx, (size_t)R * I + PAST, &untouched);
        got[way][2] = download(d.dW, p_n + PAST, &untouched);
    }
    bool ok = true;
    const char *what[] = {"y", "dx", "dW and db"};
    auto bytes = [](const std::vector<float> &v) { return reinterpret_cast<const unsigned char *>(v.data()); };
    for (int k = 0; k < 3; k++) {
        size_t n = got[0][k].size() * sizeof(float);
        if (!std::equal(bytes(got[0][k]), bytes(got[0][k]) + n, bytes(got[1][k]))) {
            printf("  %d of %d x %d -> %d, %s: batched %s differs from one at a time\n", count, R, I, O, NAMES[P],
                   what[k]);
            ok = false;
        }
    }
    return ok;
}

// the test. a program that includes this file for its kernels defines
// MACROGRAD_NO_MAIN first, like mnist/train_mlp.cu
#ifndef MACROGRAD_NO_MAIN
int main() {
    Buffers d;
    float **all[] = {&d.x, &d.W, &d.b, &d.dy, &d.y, &d.dx, &d.dW, &d.db};
    for (auto p : all) {
        CUDA_CHECK(cudaMalloc(p, CAP * sizeof(float)));
    }
    CUBLAS_CHECK(cublasCreate(&g_cublas));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("gpu: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    std::mt19937 rng(0);

    bool ok = check_macrograd("tests/linear_macrograd.txt", d);

    // one row, one input or one output, shapes that don't fill a 128 block or an 8 step
    // of the inner dimension, and the mnist shapes. every value is checked
    // the last three split K in auto mode too
    int shapes[][3] = {{1, 1, 1}, {1, 5, 3}, {7, 1, 9}, {9, 7, 1}, {3, 100, 2}, {64, 784, 128},
                       {64, 128, 10}, {129, 127, 9}, {200, 33, 257}, {8, 8, 8}, {130, 17, 300},
                       {16, 5000, 16}, {1, 3001, 1}, {65, 999, 63}};
    bool shapes_ok = true;
    for (auto &s : shapes) {
        shapes_ok = check_shape(s[0], s[1], s[2], d, rng) && shapes_ok;
    }
    printf("shapes: %s\n", shapes_ok ? "ok" : "WRONG");
    ok = ok && shapes_ok;

    // batches: the gpt's q, k, v and gate, up shapes, and some that split K or don't fill a block
    int many[][3] = {{1, 1, 1}, {7, 1, 9}, {128, 32, 32}, {128, 32, 85}, {129, 127, 9}, {130, 17, 300},
                     {16, 5000, 16}, {65, 999, 63}};
    bool many_ok = true;
    for (auto &s : many) {
        for (int count : {2, 3}) {
            many_ok = check_many<FIXED>(count, s[0], s[1], s[2], d, rng) && many_ok;
            many_ok = check_many<AUTO>(count, s[0], s[1], s[2], d, rng) && many_ok;
            many_ok = check_many<SPLIT>(count, s[0], s[1], s[2], d, rng) && many_ok;
        }
    }
    printf("batches, the same to the bit as one at a time: %s\n", many_ok ? "ok" : "WRONG");
    ok = ok && many_ok;

    // timing. each pass is matmuls of 2 R I O flops: one forward, two backward
    printf("\n%-20s %-8s %-11s %-9s %-11s %-9s\n", "rows x in -> out", "version", "forward ms", "GFLOPS",
           "backward ms", "GFLOPS");
    int timed[][3] = {{64, 784, 128}, {64, 128, 10}, {1024, 784, 128}, {1024, 1024, 1024}, {4096, 4096, 4096}};
    for (auto &s : timed) {
        int R = s[0], I = s[1], O = s[2];
        double flops = 2.0 * R * I * O;
        for (int v = 0; v < VERSIONS; v++) {
            float f_ms = time_ms([&] { FORWARDS[v](d.x, d.W, d.b, d.y, R, I, O); });
            float b_ms = time_ms([&] { BACKWARDS[v](d.x, d.W, d.dy, d.dx, d.dW, d.db, R, I, O); });
            char shape[32];
            snprintf(shape, sizeof shape, "%d x %d -> %d", R, I, O);
            printf("%-20s %-8s %-11.4f %-9.1f %-11.4f %-9.1f\n", v == 0 ? shape : "", NAMES[v], f_ms,
                   flops / (f_ms * 1e-3) / 1e9, b_ms, 2 * flops / (b_ms * 1e-3) / 1e9);
        }
    }

    // a batch against one linear at a time, on the gpt's shapes: the default size's q, k, v
    // (3 of 128 x 32 -> 32) and gate and up (2 of 128 x 32 -> 85), and the same in the
    // 4-layer model with dim 128 and 32 x 64 characters
    printf("\n%-24s %-14s %-11s %-11s\n", "linears", "", "forward ms", "backward ms");
    int gpt_shapes[][4] = {{3, 128, 32, 32}, {2, 128, 32, 85}, {3, 2048, 128, 128}, {2, 2048, 128, 341}};
    for (auto &s : gpt_shapes) {
        int count = s[0], R = s[1], I = s[2], O = s[3];
        size_t p_step = (size_t)I * O + O, y_step = (size_t)R * O;
        float sep_f = time_ms([&] {
            for (int g = 0; g < count; g++) linear_forward(d.x, d.W + g * p_step, d.b, d.y + g * y_step, R, I, O);
        });
        float sep_b = time_ms([&] {
            for (int g = 0; g < count; g++) {
                linear_backward(d.x, d.W + g * p_step, d.dy + g * y_step, d.dx, d.dW + g * p_step, d.db, R, I, O);
            }
        });
        float many_f = time_ms([&] { linear_forward_many(d.x, d.W, d.b, d.y, count, p_step, y_step, R, I, O); });
        float many_b = time_ms(
            [&] { linear_backward_many(d.x, d.W, d.dy, d.dx, d.dW, d.db, count, p_step, y_step, R, I, O); });
        char shape[40];
        snprintf(shape, sizeof shape, "%d of %d x %d -> %d", count, R, I, O);
        printf("%-24s %-14s %-11.4f %-11.4f\n", shape, "one at a time", sep_f, sep_b);
        printf("%-24s %-14s %-11.4f %-11.4f\n", "", "batched", many_f, many_b);
    }

    CUBLAS_CHECK(cublasDestroy(g_cublas));
    for (auto p : all) {
        CUDA_CHECK(cudaFree(*p));
    }
    printf("\n%s\n", ok ? "all ok" : "SOMETHING IS WRONG");
    return ok ? 0 : 1;
}
#endif
