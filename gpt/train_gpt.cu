// trains macrograd's LLaMA-style char GPT on tiny shakespeare with the kernels from kernels/:
// train_gpt.py with POSITIONS = "rope", NORM = "rms" and MLP = "swiglu", one layer.
// ids (B, T) of characters, B = 8, T = 16, dim 32, 4 heads of 8, swiglu hidden 85:
//
//    x0 = tok[ids]
//    h1 = rms_norm(x0) * g1;  q, k, v = h1 @ Wq + bq, ...;  q, k turned by rope
//    x1 = x0 + attention(q, k, v, causal) @ Wo + bo
//    h2 = rms_norm(x1) * g2
//    x2 = x1 + (silu(h2 @ Wg + bg) * (h2 @ Wu + bu)) @ Wd + bd
//    logits = (rms_norm(x2) * gf) @ Wh + bh,  cross entropy with the next characters
//
// then AdamW (lr 0.01, weight decay 0.01) with the lr falling along a cosine over the 1500
// steps. the backward is written out by hand layer by layer, no autograd. all 16,907 weights
// sit in one buffer, as do their gradients and Adam's m and v, so one launch updates them.
//
// the weights and batches are the ones macrograd's run uses. it builds the model after
// random.seed(0) and draws batch starts from random.Random(2) (training) and Random(1) (the
// 16 val batches), so PyRandom below is python's random module: the same Mersenne twister,
// seeded the same way, and the same formulas for random(), uniform, gauss and randrange.
// the weights are made in double, as in macrograd, and rounded to float once.
//
// the kernel files are included whole, each inside its own namespace, with
// MACROGRAD_NO_MAIN so their tests are left out, as in mnist/train_mlp.cu.
//
//   ./build/train_gpt           trains for 1500 steps, printing the train loss and the loss
//                               on the 16 val batches every 100 steps, like train_gpt.py.
//                               it does this twice, with plain launches and with each step
//                               replayed from a CUDA graph, and checks the losses match.
//                               then it writes 300 characters after "ROMEO:", like
//                               train_gpt.py, with the same random draws
//   ./build/train_gpt --check   checks the batches, the starting weights, the first step's
//                               gradients and the first 10 losses against macrograd's
//                               (tests/gpt_macrograd.txt, from tests/make_gpt_fixture.py)
//   ./build/train_gpt --breakdown   the GPU time of each part of a step
//   --defaults                  train_gpt.py's default model instead: learned positions,
//                               layer norm and a gelu MLP (tests/gpt_defaults_macrograd.txt)
//   --naive-attention           uses the per-head matmuls of attention.cu and
//                               attention_backward.cu instead of attention_small.cu
//
// needs data/tinyshakespeare.txt (macrograd's datasets/tinyshakespeare.txt, or
// https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt).
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 --default-stream per-thread gpt/train_gpt.cu -lcublas -o build/train_gpt && ./build/train_gpt
//
// --default-stream per-thread is for the graph: only work on a stream other than the legacy
// default stream can be recorded, and with it every launch without a stream goes on the
// thread's own stream, as in mnist/train_mlp.cu

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include <cub/cub.cuh>
#include <cublas_v2.h>
#include "../kernels/common.h"

#define MACROGRAD_NO_MAIN
namespace emb {
#include "../kernels/embedding.cu"
}
namespace rms {
#include "../kernels/rms_norm.cu"
}
namespace rp {
#include "../kernels/rope.cu"
}
namespace lnorm {
#include "../kernels/layer_norm.cu"
}
namespace small {
#include "../kernels/attention_small.cu"
}
namespace attb = small::ab;
namespace sw {
#include "../kernels/swiglu.cu"
}
namespace xent {
#include "../kernels/cross_entropy.cu"
}
namespace opt {
#include "../kernels/optim.cu"
}
namespace lin = attb::naive::lin;

// --naive-attention uses attention.cu's and attention_backward.cu's per-head matmuls instead
bool g_naive_attention = false;
// --defaults trains train_gpt.py's default model instead of the LLaMA-style one: learned
// positions added to the input, layer norm, and a gelu MLP 4 * D wide
bool g_llama = true;

// F is swiglu's hidden size, HID the gelu MLP's, FH the bigger of the two for the buffers
const int T = 16, D = 32, H = 4, HD = D / H, F = 8 * D / 3, HID = 4 * D, FH = F > HID ? F : HID, B = 8, N = B * T;
const int STEPS = 1500, VAL_BATCHES = 16, CHECK_STEPS = 10;
const double LR = 0.01, WEIGHT_DECAY = 0.01;
const int THREADS = 256;

// ---- python's random module ----

struct PyRandom {
    uint32_t mt[624];
    int idx = 624;
    bool has_gauss = false;
    double gauss_next = 0.0;

    // random.seed(n) for an int n below 2^32: init_by_array with the one-word key [n]
    explicit PyRandom(uint32_t n) {
        mt[0] = 19650218u;
        for (int i = 1; i < 624; i++) mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i;
        int i = 1;
        for (int k = 624; k; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + n;
            if (++i >= 624) mt[0] = mt[623], i = 1;
        }
        for (int k = 623; k; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - i;
            if (++i >= 624) mt[0] = mt[623], i = 1;
        }
        mt[0] = 0x80000000u;
    }

    uint32_t next() {
        if (idx >= 624) {
            for (int k = 0; k < 624; k++) {
                uint32_t y = (mt[k] & 0x80000000u) | (mt[(k + 1) % 624] & 0x7fffffffu);
                mt[k] = mt[(k + 397) % 624] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0u);
            }
            idx = 0;
        }
        uint32_t y = mt[idx++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        return y ^ (y >> 18);
    }

    // 53 random bits from two numbers
    double random() {
        uint32_t a = next() >> 5, b = next() >> 6;
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }

    double uniform(double a, double b) { return a + (b - a) * random(); }

    // Box-Muller, two values at a time, the second kept for the next call
    double gauss(double mu, double sigma) {
        double z;
        if (has_gauss) {
            z = gauss_next, has_gauss = false;
        } else {
            double x2pi = random() * 2.0 * M_PI, g2rad = sqrt(-2.0 * log(1.0 - random()));
            z = cos(x2pi) * g2rad;
            gauss_next = sin(x2pi) * g2rad, has_gauss = true;
        }
        return mu + z * sigma;
    }

    // randrange(n), n < 2^32: the top bit_length(n) bits of a number, again until below n
    uint32_t randrange(uint32_t n) {
        int k = 0;
        while (k < 32 && (n >> k)) k++;
        uint32_t r;
        do r = next() >> (32 - k);
        while (r >= n);
        return r;
    }
};

// ---- data ----

struct Text {
    std::vector<int> train, val;
    int vocab;
    std::string chars;  // the character of each id
};

Text load_text(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "can't open %s, see the top of gpt/train_gpt.cu\n", path.c_str());
        exit(1);
    }
    std::string s((std::istreambuf_iterator<char>(f)), {});
    for (unsigned char c : s) {
        if (c >= 128) {
            fprintf(stderr, "%s isn't plain ascii, so bytes and python's characters would differ\n", path.c_str());
            exit(1);
        }
    }
    // sorted(set(text)): ids in byte order
    int id[128];
    bool used[128] = {};
    for (unsigned char c : s) used[c] = true;
    Text t;
    t.vocab = 0;
    for (int c = 0; c < 128; c++) {
        id[c] = used[c] ? t.vocab++ : -1;
        if (used[c]) t.chars += (char)c;
    }
    size_t split = (size_t)(0.9 * s.size());
    for (size_t i = 0; i < s.size(); i++) (i < split ? t.train : t.val).push_back(id[(unsigned char)s[i]]);
    return t;
}

// get_batch: B random windows, the inputs and the character after each position
void batch(const std::vector<int> &data, PyRandom &rng, int *inputs, int *targets, uint32_t *starts = nullptr) {
    for (int b = 0; b < B; b++) {
        uint32_t s = rng.randrange((uint32_t)(data.size() - T));
        if (starts) starts[b] = s;
        for (int t = 0; t < T; t++) inputs[b * T + t] = data[s + t], targets[b * T + t] = data[s + t + 1];
    }
}

// ---- weights ----

// the tensors in the order macrograd makes them, so the random numbers go to the same places
struct Tensor {
    const char *name;
    int rows, cols;
    char init;  // 'g' gauss(0, 1), 'u' uniform(-rows^-0.5, rows^-0.5), '1' ones, '0' zeros
    size_t offset;
    size_t size() const { return (size_t)rows * cols; }
};

struct Model {
    std::vector<Tensor> t;
    size_t total = 0;
    void add(const char *name, int rows, int cols, char init) {
        t.push_back({name, rows, cols, init, total});
        total += (size_t)rows * cols;
    }
    explicit Model(int V) {
        add("tok", V, D, 'g');
        if (!g_llama) add("pos", T, D, 'g');
        add("ln1", 1, D, '1');
        if (!g_llama) add("ln1b", 1, D, '0');
        add("wq", D, D, 'u'), add("bq", 1, D, '0');
        add("wk", D, D, 'u'), add("bk", 1, D, '0');
        add("wv", D, D, 'u'), add("bv", 1, D, '0');
        add("wo", D, D, 'u'), add("bo", 1, D, '0');
        add("ln2", 1, D, '1');
        if (g_llama) {
            add("wg", D, F, 'u'), add("bg", 1, F, '0');
            add("wu", D, F, 'u'), add("bu", 1, F, '0');
            add("wd", F, D, 'u'), add("bd", 1, D, '0');
        } else {
            add("ln2b", 1, D, '0');
            add("w1", D, HID, 'u'), add("b1", 1, HID, '0');
            add("w2", HID, D, 'u'), add("b2", 1, D, '0');
        }
        add("lnf", 1, D, '1');
        if (!g_llama) add("lnfb", 1, D, '0');
        add("wh", D, V, 'u'), add("bh", 1, V, '0');
    }
    const Tensor &operator[](const char *name) const {
        for (auto &x : t)
            if (!strcmp(x.name, name)) return x;
        fprintf(stderr, "no tensor %s\n", name);
        exit(1);
    }
    // random.seed(0), then each tensor in turn, in double. rest gets the generator as it is
    // afterwards: train_gpt.py's generate draws from there, nothing else uses it in between
    std::vector<double> init(PyRandom *rest = nullptr) const {
        PyRandom rng(0);
        std::vector<double> w(total);
        for (auto &x : t) {
            double bound = pow((double)x.rows, -0.5);
            for (size_t i = 0; i < x.size(); i++) {
                double &v = w[x.offset + i];
                v = x.init == 'g' ? rng.gauss(0.0, 1.0) : x.init == 'u' ? rng.uniform(-bound, bound) : x.init == '1' ? 1.0 : 0.0;
            }
        }
        if (rest) *rest = rng;
        return w;
    }
};

// ---- kernels of its own: heads apart and back together ----

// (B, T, H, HD), which is (N, D), to (B, H, T, HD) for SPLIT, and back for !SPLIT
template <bool SPLIT>
__global__ void heads_kernel(const float *in, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * D) {
        return;
    }
    int c = i % HD, h = (i / HD) % H, t = (i / D) % T, b = i / (T * D);
    int j = ((b * H + h) * T + t) * HD + c;
    if (SPLIT) {
        out[j] = in[i];
    } else {
        out[i] = in[j];
    }
}

// the default model's learned positions: row n of x gets pos[n % T] added, and backward
// adds up each position's rows over the batch, in a fixed order
__global__ void add_positions(float *x, const float *pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N * D) {
        x[i] += pos[i % (T * D)];
    }
}

__global__ void positions_backward(const float *dx, float *dpos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * D) {
        float s = 0.0f;
        for (int b = 0; b < B; b++) s += dx[b * T * D + i];
        dpos[i] += s;
    }
}

void split_heads(const float *in, float *out) { heads_kernel<true><<<(N * D + THREADS - 1) / THREADS, THREADS>>>(in, out); }
void merge_heads(const float *in, float *out) { heads_kernel<false><<<(N * D + THREADS - 1) / THREADS, THREADS>>>(in, out); }

// the lr of step 1, 2, ..., STEPS: the cosine schedule, which moves on after each step
double lr_at(int step) { return LR * (1.0 + cos(M_PI * (step - 1) / STEPS)) / 2.0; }

// ---- timing the parts of a step ----

// with --breakdown, a step records a CUDA event at the start of each named part, and the
// time to the next event is added to that part's total. parts with the same name, like
// the three rms norms, add up together
struct Parts {
    std::vector<std::string> names, order;
    std::vector<cudaEvent_t> events;
    std::vector<double> totals;
    size_t used = 0;
    void mark(const char *name) {
        if (used == events.size()) {
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreate(&e));
            events.push_back(e);
            names.push_back("");
        }
        names[used] = name;
        CUDA_CHECK(cudaEventRecord(events[used++]));
    }
    // after a step: the last mark ends it
    void add_step() {
        CUDA_CHECK(cudaEventSynchronize(events[used - 1]));
        for (size_t k = 0; k + 1 < used; k++) {
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, events[k], events[k + 1]));
            auto at = std::find(order.begin(), order.end(), names[k]);
            if (at == order.end()) {
                order.push_back(names[k]);
                totals.push_back(0.0);
                at = order.end() - 1;
            }
            totals[at - order.begin()] += ms;
        }
        used = 0;
    }
};

// ---- the GPU side ----

float *alloc(size_t n) {
    float *p;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(float)));
    return p;
}

struct Gpt {
    const Model &m;
    int V;
    float *w, *dw, *adam_m, *adam_v;
    const float *W(const char *name) const { return w + m[name].offset; }
    float *dW(const char *name) const { return dw + m[name].offset; }
    float2 *rope;
    // activations, N rows each, and what the backward needs of them
    float *mean1, *mean2, *mean3;  // layer norm's, for the default model
    float *x0, *h1, *r1, *q, *k, *v, *qh, *kh, *vh, *qr, *kr, *S, *att, *o, *x1, *h2, *r2, *gp, *up, *s, *x2, *h3,
        *r3, *logits, *row_loss, *loss, *one;
    float2 *stats;
    // their gradients, in one buffer zeroed every step
    float *g, *dlogits, *dh3, *dx2, *ds, *dgp, *dup, *dh2, *dx1, *dO, *datt, *dqr, *dkr, *dqh, *dkh, *dvh, *dq, *dk,
        *dv, *dh1, *dx0, *P, *dP, *scratch;
    size_t g_size;
    opt::AdamW adam{LR, 0.9, 0.999, 1e-8, WEIGHT_DECAY};
    Parts *parts = nullptr;
    void mark(const char *name) {
        if (parts) parts->mark(name);
    }

    Gpt(const Model &model, int vocab, const std::vector<double> &w0) : m(model), V(vocab) {
        w = alloc(m.total), dw = alloc(m.total), adam_m = alloc(m.total), adam_v = alloc(m.total);
        std::vector<float> wf(w0.begin(), w0.end());
        CUDA_CHECK(cudaMemcpy(w, wf.data(), m.total * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(adam_m, 0, m.total * sizeof(float)));
        CUDA_CHECK(cudaMemset(adam_v, 0, m.total * sizeof(float)));
        std::vector<float2> table = rp::rope_table(T, HD, 10000.0, 0);
        CUDA_CHECK(cudaMalloc(&rope, table.size() * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(rope, table.data(), table.size() * sizeof(float2), cudaMemcpyHostToDevice));
        float **nd[] = {&x0, &h1, &q, &k, &v, &qh, &kh, &vh, &qr, &kr, &att, &o, &x1, &h2, &x2, &h3};
        for (auto p : nd) *p = alloc(N * D);
        float **nf[] = {&gp, &up, &s};
        for (auto p : nf) *p = alloc((size_t)N * FH);
        mean1 = alloc(N), mean2 = alloc(N), mean3 = alloc(N);
        r1 = alloc(N), r2 = alloc(N), r3 = alloc(N), logits = alloc((size_t)N * V), row_loss = alloc(N);
        S = alloc((size_t)B * H * T * T), loss = alloc(1), one = alloc(1);
        CUDA_CHECK(cudaMalloc(&stats, N * sizeof(float2)));
        float h_one = 1.0f;
        CUDA_CHECK(cudaMemcpy(one, &h_one, sizeof(float), cudaMemcpyHostToDevice));
        // the gradients that get added into, one after another in g
        size_t sizes[] = {(size_t)N * V, N * D, N * D, (size_t)N * FH, (size_t)N * FH, (size_t)N * FH, N * D,
                          N * D, N * D, N * D, N * D, N * D, N * D, N * D, N * D, N * D, N * D, N * D, N * D, N * D,
                          (size_t)B * H * T * T, (size_t)B * H * T * T, N * D};
        float **gs[] = {&dlogits, &dh3, &dx2, &ds, &dgp, &dup, &dh2, &dx1, &dO, &datt, &dqr, &dkr, &dqh, &dkh,
                        &dvh, &dq, &dk, &dv, &dh1, &dx0, &P, &dP, &scratch};
        g_size = 0;
        for (size_t x : sizes) g_size += x;
        g = alloc(g_size);
        size_t at = 0;
        for (int i = 0; i < 23; i++) *gs[i] = g + at, at += sizes[i];
    }

    // rms norm with gamma name, or layer norm with gamma name and beta name + "b"
    void norm_forward(const float *x, const char *name, float *y, float *mean, float *rstd) {
        if (g_llama) {
            rms::rms_norm_forward(x, W(name), y, rstd, N, D);
        } else {
            lnorm::layer_norm_forward(x, W(name), W((std::string(name) + "b").c_str()), y, mean, rstd, N, D);
        }
    }
    void norm_backward(const float *x, const char *name, const float *dy, const float *mean, const float *rstd,
                       float *dx) {
        if (g_llama) {
            rms::rms_norm_backward(x, W(name), dy, rstd, dx, dW(name), N, D);
        } else {
            lnorm::layer_norm_backward(x, W(name), dy, mean, rstd, dx, dW(name), dW((std::string(name) + "b").c_str()),
                                       N, D);
        }
    }
    static int blocks(size_t n) { return (int)((n + THREADS - 1) / THREADS); }

    // the loss of one batch into *loss; ids and targets on the GPU
    void forward(const int *ids, const int *targets) {
        mark("embedding");
        emb::embedding_forward(W("tok"), ids, x0, V, D, N);
        if (!g_llama) {
            add_positions<<<blocks(N * D), THREADS>>>(x0, W("pos"));
        }
        mark("norm");
        norm_forward(x0, "ln1", h1, mean1, r1);
        mark("q, k, v linear");
        lin::linear_forward(h1, W("wq"), W("bq"), q, N, D, D);
        lin::linear_forward(h1, W("wk"), W("bk"), k, N, D, D);
        lin::linear_forward(h1, W("wv"), W("bv"), v, N, D, D);
        mark("heads apart and together, rope");
        split_heads(q, qh), split_heads(k, kh), split_heads(v, vh);
        // the default model has no rope: attention gets the heads as they are
        const float *qa = g_llama ? qr : qh, *ka = g_llama ? kr : kh;
        if (g_llama) {
            rp::rope_forward(qh, qr, rope, (size_t)B * H * T, T, HD);
            rp::rope_forward(kh, kr, rope, (size_t)B * H * T, T, HD);
        }
        mark("attention");
        if (g_naive_attention) {
            attb::naive::attention_naive(qa, ka, vh, S, att, B * H, T, T, HD, HD, true);
        } else {
            small::attention_small(qa, ka, vh, nullptr, att, B * H, T, T, HD, HD, true);
        }
        mark("heads apart and together, rope");
        merge_heads(att, o);
        mark("out linear and residual");
        // x1 = x0 + o @ Wo + bo: the matmul adds into a copy of x0
        CUDA_CHECK(cudaMemcpyAsync(x1, x0, N * D * sizeof(float), cudaMemcpyDeviceToDevice));
        lin::matmul<false, false>(o, W("wo"), x1, W("bo"), true, N, D, D);
        mark("norm");
        norm_forward(x1, "ln2", h2, mean2, r2);
        if (g_llama) {
            mark("gate and up linear");
            lin::linear_forward(h2, W("wg"), W("bg"), gp, N, D, F);
            lin::linear_forward(h2, W("wu"), W("bu"), up, N, D, F);
            mark("swiglu gate");
            sw::swiglu_gate(gp, up, s, (size_t)N * F);
            mark("down linear and residual");
            CUDA_CHECK(cudaMemcpyAsync(x2, x1, N * D * sizeof(float), cudaMemcpyDeviceToDevice));
            lin::matmul<false, false>(s, W("wd"), x2, W("bd"), true, N, D, F);
        } else {
            // x2 = x1 + gelu(h2 @ W1 + b1) @ W2 + b2
            mark("mlp first linear");
            lin::linear_forward(h2, W("w1"), W("b1"), gp, N, D, HID);
            mark("gelu");
            sw::ew::launch_forward<sw::ew::Gelu>(gp, nullptr, s, N * HID, blocks(N * HID));
            mark("mlp second linear and residual");
            CUDA_CHECK(cudaMemcpyAsync(x2, x1, N * D * sizeof(float), cudaMemcpyDeviceToDevice));
            lin::matmul<false, false>(s, W("w2"), x2, W("b2"), true, N, D, HID);
        }
        mark("norm");
        norm_forward(x2, "lnf", h3, mean3, r3);
        mark("head linear");
        lin::linear_forward(h3, W("wh"), W("bh"), logits, N, D, V);
        mark("cross entropy");
        xent::cross_entropy(logits, targets, row_loss, stats, loss, N, V);
    }

    // the gradients of *loss into dw, in the reverse order of forward
    void backward(const int *ids, const int *targets) {
        mark("zero the gradients");
        CUDA_CHECK(cudaMemsetAsync(g, 0, g_size * sizeof(float)));
        CUDA_CHECK(cudaMemsetAsync(dw, 0, m.total * sizeof(float)));
        mark("cross entropy");
        xent::cross_entropy_backward(logits, targets, stats, one, dlogits, N, V);
        mark("head linear");
        lin::linear_backward(h3, W("wh"), dlogits, dh3, dW("wh"), dW("bh"), N, D, V);
        mark("norm");
        norm_backward(x2, "lnf", dh3, mean3, r3, dx2);
        // x2 = x1 + mlp: dx2 goes to both, the mlp's output and x1
        if (g_llama) {
            mark("down linear and residual");
            CUDA_CHECK(cudaMemcpyAsync(dx1, dx2, N * D * sizeof(float), cudaMemcpyDeviceToDevice));
            lin::linear_backward(s, W("wd"), dx2, ds, dW("wd"), dW("bd"), N, F, D);
            mark("swiglu gate");
            sw::swiglu_gate_backward(gp, up, ds, dgp, dup, (size_t)N * F);
            mark("gate and up linear");
            lin::linear_backward(h2, W("wg"), dgp, dh2, dW("wg"), dW("bg"), N, D, F);
            lin::linear_backward(h2, W("wu"), dup, dh2, dW("wu"), dW("bu"), N, D, F);
        } else {
            mark("mlp second linear and residual");
            CUDA_CHECK(cudaMemcpyAsync(dx1, dx2, N * D * sizeof(float), cudaMemcpyDeviceToDevice));
            lin::linear_backward(s, W("w2"), dx2, ds, dW("w2"), dW("b2"), N, HID, D);
            mark("gelu");
            sw::ew::launch_backward<sw::ew::Gelu>(gp, ds, dgp, N * HID, blocks(N * HID));
            mark("mlp first linear");
            lin::linear_backward(h2, W("w1"), dgp, dh2, dW("w1"), dW("b1"), N, D, HID);
        }
        mark("norm");
        norm_backward(x1, "ln2", dh2, mean2, r2, dx1);
        mark("out linear and residual");
        // x1 = x0 + attention: the same
        CUDA_CHECK(cudaMemcpyAsync(dx0, dx1, N * D * sizeof(float), cudaMemcpyDeviceToDevice));
        lin::linear_backward(o, W("wo"), dx1, dO, dW("wo"), dW("bo"), N, D, D);
        mark("heads apart and together, rope");
        split_heads(dO, datt);
        mark("attention");
        // without rope, the grads of q and k go straight to the heads' grads
        const float *qa = g_llama ? qr : qh, *ka = g_llama ? kr : kh;
        float *dqa = g_llama ? dqr : dqh, *dka = g_llama ? dkr : dkh;
        if (g_naive_attention) {
            attb::attention_backward(qa, ka, vh, datt, dqa, dka, dvh, P, dP, scratch, B * H, T, T, HD, HD, true);
        } else {
            small::attention_small_backward(qa, ka, vh, datt, dqa, dka, dvh, B * H, T, T, HD, HD, true);
        }
        mark("heads apart and together, rope");
        if (g_llama) {
            rp::rope_backward(dqr, dqh, rope, (size_t)B * H * T, T, HD);
            rp::rope_backward(dkr, dkh, rope, (size_t)B * H * T, T, HD);
        }
        merge_heads(dqh, dq), merge_heads(dkh, dk), merge_heads(dvh, dv);
        mark("q, k, v linear");
        lin::linear_backward(h1, W("wq"), dq, dh1, dW("wq"), dW("bq"), N, D, D);
        lin::linear_backward(h1, W("wk"), dk, dh1, dW("wk"), dW("bk"), N, D, D);
        lin::linear_backward(h1, W("wv"), dv, dh1, dW("wv"), dW("bv"), N, D, D);
        mark("norm");
        norm_backward(x0, "ln1", dh1, mean1, r1, dx0);
        mark("embedding");
        emb::embedding_backward_sorted(ids, dx0, dW("tok"), V, D, N);
        if (!g_llama) {
            positions_backward<<<blocks(T * D), THREADS>>>(dx0, dW("pos"));
        }
    }

    void update(int step) {
        adam.lr = lr_at(step);
        adam.t = step;
        mark("adamw");
        adam.launch(w, dw, adam_m, adam_v, m.total);
        mark("end");
    }
};

// ---- the run ----

double hash_mix(size_t i) { return (double)(uint32_t)(i * 2654435761ull) / 4294967296.0 - 0.5; }

std::vector<std::string> fixture_lines(const char *key) {
    const char *path = g_llama ? "tests/gpt_macrograd.txt" : "tests/gpt_defaults_macrograd.txt";
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "can't open %s, run from the repo root\n", path);
        exit(1);
    }
    std::vector<std::string> out;
    for (std::string line; std::getline(f, line);) {
        if (line.rfind(std::string(key) + " ", 0) == 0) out.push_back(line.substr(strlen(key) + 1));
    }
    return out;
}

int check(const Text &text, const Model &model) {
    bool ok = true;
    // the first batch starts
    for (auto [key, data, seed] : {std::tuple{"train_starts", &text.train, 2u}, std::tuple{"val_starts", &text.val, 1u}}) {
        PyRandom rng(seed);
        int in[N], tg[N];
        uint32_t starts[B];
        batch(*data, rng, in, tg, starts);
        std::istringstream want(fixture_lines(key).at(0));
        bool same = true;
        for (int b = 0; b < B; b++) {
            uint32_t x;
            want >> x;
            same = same && x == starts[b];
        }
        printf("%s: %s\n", key, same ? "same as macrograd" : "DIFFERENT");
        ok = ok && same;
    }
    // the starting weights, in double
    std::vector<double> w0 = model.init();
    double worst = 0.0;
    for (auto &line : fixture_lines("weights")) {
        std::istringstream in(line);
        std::string name;
        size_t n;
        double sum, sq, first[3];
        in >> name >> n >> sum >> sq >> first[0] >> first[1] >> first[2];
        const Tensor &t = model[name.c_str()];
        double s = 0.0, s2 = 0.0;
        for (size_t i = 0; i < t.size(); i++) s += w0[t.offset + i], s2 += w0[t.offset + i] * w0[t.offset + i];
        double e = std::max(fabs(s - sum) / (1.0 + fabs(sum)), fabs(s2 - sq) / (1.0 + sq));
        for (int i = 0; i < 3; i++) e = std::max(e, fabs(w0[t.offset + i] - first[i]));
        if (n != t.size()) e = INFINITY;
        worst = std::max(worst, e);
    }
    bool good = worst < 1e-12;
    printf("starting weights, largest difference from macrograd's: %.2e, %s\n", worst, good ? "ok" : "WRONG");
    ok = ok && good;

    // the lr schedule
    double lr_diff = 0.0;
    for (auto &line : fixture_lines("lr")) {
        std::istringstream in(line);
        int step;
        double want;
        in >> step >> want;
        lr_diff = std::max(lr_diff, fabs(lr_at(step) - want) / LR);
    }
    good = lr_diff < 1e-12;
    printf("lr schedule, largest difference from macrograd's: %.2e of the lr, %s\n", lr_diff, good ? "ok" : "WRONG");
    ok = ok && good;

    // the first steps, on the first batches
    Gpt gpt(model, text.vocab, w0);
    PyRandom rng(2);
    int *d_ids, *d_tg;
    CUDA_CHECK(cudaMalloc(&d_ids, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tg, N * sizeof(int)));
    std::vector<std::string> steps = fixture_lines("step");
    double loss_diff = 0.0;
    for (int step = 1; step <= CHECK_STEPS; step++) {
        int in[N], tg[N];
        batch(text.train, rng, in, tg);
        CUDA_CHECK(cudaMemcpy(d_ids, in, sizeof(in), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tg, tg, sizeof(tg), cudaMemcpyHostToDevice));
        gpt.forward(d_ids, d_tg);
        gpt.backward(d_ids, d_tg);
        if (step == 1) {
            std::vector<float> grads(model.total);
            CUDA_CHECK(cudaMemcpy(grads.data(), gpt.dw, model.total * sizeof(float), cudaMemcpyDeviceToHost));
            double worst_g = 0.0;
            printf("\nfirst step's gradients, relative to macrograd's (size, mix):\n");
            for (auto &line : fixture_lines("grads")) {
                std::istringstream in(line);
                std::string name;
                double norm, mix;
                in >> name >> norm >> mix;
                const Tensor &t = model[name.c_str()];
                double n2 = 0.0, mx = 0.0, scale = 0.0;
                for (size_t i = 0; i < t.size(); i++) {
                    double x = grads[t.offset + i];
                    n2 += x * x, mx += x * hash_mix(i), scale += fabs(x);
                }
                // the mix is a sum of terms of both signs, so it's compared to the size of its
                // terms. both are compared to at least 1e-5: in the default model bk's gradient is
                // exactly 0 (the same bias on every key moves a whole row of scores together,
                // which softmax ignores), so macrograd gets 5e-19 of rounding and float 3e-10
                double en = fabs(sqrt(n2) - norm) / fmax(norm, 1e-5), em = fabs(mx - mix) / fmax(0.5 * scale, 1e-5);
                printf("  %-4s %.1e %.1e\n", name.c_str(), en, em);
                worst_g = std::max({worst_g, en, em});
            }
            bool good_g = worst_g < 1e-4;
            printf("largest %.2e, %s\n\n", worst_g, good_g ? "ok" : "WRONG");
            ok = ok && good_g;
        }
        gpt.update(step);
        float got;
        CUDA_CHECK(cudaMemcpy(&got, gpt.loss, sizeof(float), cudaMemcpyDeviceToHost));
        std::istringstream line(steps.at(step - 1));
        int s;
        double want;
        line >> s >> want;
        printf("step %2d: loss %.6f, macrograd %.6f, difference %.1e\n", step, got, want, got - want);
        loss_diff = std::max(loss_diff, fabs(got - want));
    }
    good = loss_diff < 1e-4;
    printf("largest loss difference %.2e, %s\n", loss_diff, good ? "ok" : "WRONG");
    ok = ok && good;
    printf("\n%s\n", ok ? "all ok" : "SOMETHING IS WRONG");
    return ok ? 0 : 1;
}

// ---- a step as a CUDA graph ----
//
// a recorded graph replays the same launches with the same arguments, so what changes from
// step to step lives on the GPU: the step number, which picks the batch, the AdamW
// constants (worked out for every step up front by the same code as AdamW::launch) and
// where the loss goes. a one-thread kernel moves the step on at the end

__global__ void gather_batch(const int *all_ids, const int *all_tg, const int *step, int *ids, int *tg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        size_t at = (size_t)(*step - 1) * N + i;
        ids[i] = all_ids[at], tg[i] = all_tg[at];
    }
}

__global__ void adamw_from_table(float *w, const float *grad, float *m, float *v, const opt::AdamConsts *table,
                                 const int *step, size_t n) {
    opt::AdamConsts k = table[*step - 1];
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        opt::adamw_one(i, w, grad, m, v, k);
    }
}

__global__ void save_loss_and_count(const float *loss, float *losses, int *step) {
    losses[*step - 1] = *loss;
    *step += 1;
}

struct Run {
    std::vector<float> losses;
    float ms_per_step;
};

// ---- writing text ----

// train_gpt.py's generate: the model reads the last T characters (fewer at first) and
// macrograd's sample picks the next one from its scores at the last of them, with
// temperature, from rng. the window goes in row 0 of a normal batch at positions 0 .. L-1;
// attention is causal, so what's after it in the row doesn't change those scores. the
// draw is sample's, on the CPU in double: the 65 probabilities laid end to end and the one
// a uniform u lands in. with rope, macrograd keeps a cache of keys and values instead of
// reading the window again, which with one layer is the same computation
std::string generate(Gpt &gpt, const Text &text, PyRandom &rng, const std::string &prompt, int length,
                     double temperature, double *ms) {
    std::vector<int> ids;
    for (char c : prompt) ids.push_back((int)text.chars.find(c));
    int *d_in, *d_tg;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tg, N * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_tg, 0, N * sizeof(int)));
    int V = text.vocab;
    std::vector<int> in(N, 0);
    std::vector<float> scores(V);
    std::vector<double> p(V);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int n = 0; n < length; n++) {
        int L = std::min<int>(T, ids.size());
        for (int t = 0; t < L; t++) in[t] = ids[ids.size() - L + t];
        CUDA_CHECK(cudaMemcpy(d_in, in.data(), N * sizeof(int), cudaMemcpyHostToDevice));
        gpt.forward(d_in, d_tg);
        CUDA_CHECK(cudaMemcpy(scores.data(), gpt.logits + (size_t)(L - 1) * V, V * sizeof(float),
                              cudaMemcpyDeviceToHost));
        // softmax(z / temperature), then the draw
        double m = -INFINITY, total = 0.0;
        for (int i = 0; i < V; i++) m = std::max(m, scores[i] / temperature);
        for (int i = 0; i < V; i++) total += (p[i] = exp(scores[i] / temperature - m));
        for (int i = 0; i < V; i++) p[i] /= total;
        double u = rng.random(), end = 0.0;
        int pick = -1;
        for (int i = 0; i < V && pick < 0; i++) {
            end += p[i];
            if (u < end) pick = i;
        }
        if (pick < 0) {
            for (int i = 0; i < V; i++)
                if (p[i] > 0) pick = i;
        }
        ids.push_back(pick);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float elapsed;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
    *ms = elapsed;
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_tg));
    std::string out;
    for (int id : ids) out += text.chars[id];
    return out;
}

// trains for STEPS steps, with plain launches or (after a plain first step, which makes the
// scratch buffers the kernels allocate on first use) with each step replayed from a graph
Run run(const Text &text, const Model &model, bool graph) {
    // every batch up front: the 1500 training batches and the 16 val ones
    std::vector<int> ids((size_t)STEPS * N), tg((size_t)STEPS * N), vids(VAL_BATCHES * N), vtg(VAL_BATCHES * N);
    PyRandom val_rng(1), rng(2);
    for (int i = 0; i < VAL_BATCHES; i++) batch(text.val, val_rng, &vids[i * N], &vtg[i * N]);
    for (int i = 0; i < STEPS; i++) batch(text.train, rng, &ids[(size_t)i * N], &tg[(size_t)i * N]);
    int *d_ids, *d_tg, *d_vids, *d_vtg, *cur_ids, *cur_tg, *d_step;
    int **dst[] = {&d_ids, &d_tg, &d_vids, &d_vtg};
    std::vector<int> *src[] = {&ids, &tg, &vids, &vtg};
    for (int i = 0; i < 4; i++) {
        CUDA_CHECK(cudaMalloc(dst[i], src[i]->size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(*dst[i], src[i]->data(), src[i]->size() * sizeof(int), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&cur_ids, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&cur_tg, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_step, sizeof(int)));
    PyRandom gen_rng(0);
    Gpt gpt(model, text.vocab, model.init(&gen_rng));
    float *losses = alloc(STEPS);

    std::vector<opt::AdamConsts> consts(STEPS);
    for (int step = 1; step <= STEPS; step++) {
        gpt.adam.lr = lr_at(step), gpt.adam.t = step;
        consts[step - 1] = gpt.adam.consts();
    }
    opt::AdamConsts *d_consts;
    CUDA_CHECK(cudaMalloc(&d_consts, STEPS * sizeof(opt::AdamConsts)));
    CUDA_CHECK(cudaMemcpy(d_consts, consts.data(), STEPS * sizeof(opt::AdamConsts), cudaMemcpyHostToDevice));

    auto plain_step = [&](int step) {
        const int *in = d_ids + (size_t)(step - 1) * N, *t = d_tg + (size_t)(step - 1) * N;
        gpt.forward(in, t);
        gpt.backward(in, t);
        gpt.update(step);
        CUDA_CHECK(cudaMemcpyAsync(losses + step - 1, gpt.loss, sizeof(float), cudaMemcpyDeviceToDevice));
    };
    cudaGraphExec_t exec = nullptr;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float train_ms = 0.0f;
    printf("\n%s\n", graph ? "each step a CUDA graph" : "plain launches");
    for (int step = 1; step <= STEPS; step++) {
        if (step % 100 == 1) {
            CUDA_CHECK(cudaEventRecord(start));
        }
        if (!graph || step == 1) {
            plain_step(step);
        } else {
            if (!exec) {
                int two = 2;
                CUDA_CHECK(cudaMemcpy(d_step, &two, sizeof(int), cudaMemcpyHostToDevice));
                cudaGraph_t g;
                CUDA_CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal));
                gather_batch<<<(N + THREADS - 1) / THREADS, THREADS>>>(d_ids, d_tg, d_step, cur_ids, cur_tg);
                gpt.forward(cur_ids, cur_tg);
                gpt.backward(cur_ids, cur_tg);
                adamw_from_table<<<opt::blocks_for(model.total), THREADS>>>(gpt.w, gpt.dw, gpt.adam_m, gpt.adam_v,
                                                                           d_consts, d_step, model.total);
                save_loss_and_count<<<1, 1>>>(gpt.loss, losses, d_step);
                CUDA_CHECK(cudaStreamEndCapture(cudaStreamPerThread, &g));
                CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            CUDA_CHECK(cudaGraphLaunch(exec, cudaStreamPerThread));
        }
        if (step % 100 == 0) {
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaGetLastError());
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            train_ms += ms;
            std::vector<float> l(100);
            CUDA_CHECK(cudaMemcpy(l.data(), losses + step - 100, 100 * sizeof(float), cudaMemcpyDeviceToHost));
            double running = 0.0, val = 0.0;
            for (float x : l) running += x;
            for (int i = 0; i < VAL_BATCHES; i++) {
                gpt.forward(d_vids + i * N, d_vtg + i * N);
                float x;
                CUDA_CHECK(cudaMemcpy(&x, gpt.loss, sizeof(float), cudaMemcpyDeviceToHost));
                val += x;
            }
            printf("step %d | train loss %.3f | val loss %.3f | %.2fs\n", step, running / 100, val / VAL_BATCHES,
                   train_ms / 1e3);
        }
    }
    printf("%.3f ms per training step\n", train_ms / STEPS);
    if (graph) {
        double ms;
        std::string written = generate(gpt, text, gen_rng, "ROMEO:\n", 300, 0.8, &ms);
        printf("\n%s\n\n300 characters in %.1f ms\n", written.c_str(), ms);
    }
    Run r{std::vector<float>(STEPS), train_ms / STEPS};
    CUDA_CHECK(cudaMemcpy(r.losses.data(), losses, STEPS * sizeof(float), cudaMemcpyDeviceToHost));
    if (exec) {
        CUDA_CHECK(cudaGraphExecDestroy(exec));
    }
    return r;
}

// --breakdown: the GPU time of each part of a step, over 200 steps after 10 to warm up.
// the parts are timed with plain launches and an event between every two, so they add up
// to a bit more than a step without the events, which is timed too
int breakdown(const Text &text, const Model &model) {
    std::vector<int> ids((size_t)STEPS * N), tg((size_t)STEPS * N);
    PyRandom rng(2);
    for (int i = 0; i < STEPS; i++) batch(text.train, rng, &ids[(size_t)i * N], &tg[(size_t)i * N]);
    int *d_ids, *d_tg;
    CUDA_CHECK(cudaMalloc(&d_ids, ids.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tg, tg.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tg, tg.data(), tg.size() * sizeof(int), cudaMemcpyHostToDevice));
    Gpt gpt(model, text.vocab, model.init());
    auto step = [&](int s) {
        const int *in = d_ids + (size_t)(s - 1) * N, *t = d_tg + (size_t)(s - 1) * N;
        gpt.forward(in, t);
        gpt.backward(in, t);
        gpt.update(s);
    };
    const int WARM = 10, TIMED = 200;
    for (int s = 1; s <= WARM; s++) step(s);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int s = WARM + 1; s <= WARM + TIMED; s++) step(s);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float whole;
    CUDA_CHECK(cudaEventElapsedTime(&whole, start, stop));
    Parts parts;
    gpt.parts = &parts;
    for (int s = WARM + TIMED + 1; s <= WARM + 2 * TIMED; s++) {
        step(s);
        parts.add_step();
    }
    gpt.parts = nullptr;
    double sum = 0.0;
    for (double t : parts.totals) sum += t;
    printf("\n| Part (forward and backward) | us per step | share |\n|---|---|---|\n");
    std::vector<size_t> by(parts.order.size());
    for (size_t i = 0; i < by.size(); i++) by[i] = i;
    std::sort(by.begin(), by.end(), [&](size_t a, size_t b) { return parts.totals[a] > parts.totals[b]; });
    for (size_t i : by) {
        printf("| %s | %.1f | %.0f%% |\n", parts.order[i].c_str(), parts.totals[i] * 1e3 / TIMED,
               100.0 * parts.totals[i] / sum);
    }
    printf("| sum | %.1f | |\n", sum * 1e3 / TIMED);
    printf("\na step without the events: %.1f us\n", whole * 1e3 / TIMED);
    return 0;
}

// trains twice, with plain launches and with a graph, which run the same kernels in the
// same order, so every loss has to come out the same to the bit
int train(const Text &text, const Model &model) {
    printf("%d parameters\n", (int)model.total);
    Run plain = run(text, model, false), graphed = run(text, model, true);
    bool same = memcmp(plain.losses.data(), graphed.losses.data(), STEPS * sizeof(float)) == 0;
    printf("\nthe graph's %d losses are the same as plain launches': %s\n", STEPS, same ? "yes, to the bit" : "NO");
    for (int i = 0; i < STEPS && !same; i++) {
        if (memcmp(&plain.losses[i], &graphed.losses[i], sizeof(float))) {
            printf("first difference at step %d: %.9g and %.9g\n", i + 1, plain.losses[i], graphed.losses[i]);
            break;
        }
    }
    printf("%.3f ms per step with plain launches, %.3f with the graph\n", plain.ms_per_step, graphed.ms_per_step);
    return same ? 0 : 1;
}

int main(int argc, char **argv) {
    bool checking = false, parts = false;
    for (int i = 1; i < argc; i++) {
        checking = checking || !strcmp(argv[i], "--check");
        parts = parts || !strcmp(argv[i], "--breakdown");
        g_naive_attention = g_naive_attention || !strcmp(argv[i], "--naive-attention");
        g_llama = g_llama && strcmp(argv[i], "--defaults");
    }
    printf("model: %s\n", g_llama ? "LLaMA-style (rope, rms norm, swiglu)" : "train_gpt.py's defaults (learned positions, layer norm, gelu MLP)");
    printf("attention: %s\n", g_naive_attention ? "naive, per head" : "attention_small, all heads at once");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("gpu: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    Text text = load_text("data/tinyshakespeare.txt");
    printf("%zu characters, %d different\n", text.train.size() + text.val.size(), text.vocab);
    Model model(text.vocab);
    return checking ? check(text, model) : parts ? breakdown(text, model) : train(text, model);
}
