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
//   --layers n                  n blocks instead of 1 (the check has a fixture for 2,
//                               LLaMA-style: tests/gpt_2layers_macrograd.txt)
//   --kv-heads n                grouped-query attention, macrograd's num_kv_heads: n key and
//                               value heads, each shared by H / n query heads (the check has
//                               a fixture for 2: tests/gpt_2kvheads_macrograd.txt)
//   --top-k k, --top-p p        when writing, only pick from the k likeliest characters, or the
//                               fewest that add up to p, like macrograd's sample
//   -DGPT_T=64 -DGPT_D=128 ...  other sizes, when building: T, D, H (heads) and B
//   --naive-attention           uses the per-head matmuls of attention.cu and
//                               attention_backward.cu instead of attention_small.cu
//   --separate-linears          one launch per linear for q, k and v (and gate and up)
//                               instead of one for all three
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
#include <map>
#include <numeric>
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
namespace smp {
#include "../kernels/sample.cu"
}
namespace lin = attb::naive::lin;

// --naive-attention uses attention.cu's and attention_backward.cu's per-head matmuls instead
bool g_naive_attention = false;
// --separate-linears launches q, k and v's linears (and gate and up's) one at a time, as
// before they were batched
bool g_separate_linears = false;
// --defaults trains train_gpt.py's default model instead of the LLaMA-style one: learned
// positions added to the input, layer norm, and a gelu MLP 4 * D wide
bool g_llama = true;

// the sizes are train_gpt.py's, and can be changed when building, like -DGPT_D=128. F is
// swiglu's hidden size, HID the gelu MLP's, FH the bigger of the two for the buffers
#ifndef GPT_T
#define GPT_T 16
#endif
#ifndef GPT_D
#define GPT_D 32
#endif
#ifndef GPT_H
#define GPT_H 4
#endif
#ifndef GPT_B
#define GPT_B 8
#endif
const int T = GPT_T, D = GPT_D, H = GPT_H, HD = D / H, F = 8 * D / 3, HID = 4 * D, FH = F > HID ? F : HID,
          B = GPT_B, N = B * T;
// --layers n stacks n blocks; train_gpt.py has 1
int g_layers = 1;
// --kv-heads n has n key and value heads, each shared by H / n query heads
int g_kv_heads = H;
int kv_dim() { return g_kv_heads * HD; }
// --top-k and --top-p, for writing; 0 and 1 are off
int g_top_k = 0;
double g_top_p = 1.0;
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
    std::string name;
    int rows, cols;
    char init;  // 'g' gauss(0, 1), 'u' uniform(-rows^-0.5, rows^-0.5), '1' ones, '0' zeros
    size_t offset;
    size_t size() const { return (size_t)rows * cols; }
};

struct Model {
    std::vector<Tensor> t;
    size_t total = 0;
    void add(const std::string &name, int rows, int cols, char init) {
        t.push_back({name, rows, cols, init, total});
        total += (size_t)rows * cols;
    }
    // a block's tensors are named "wq" and so on with one layer, and "0.wq", "1.wq", ... with more
    static std::string in_layer(int l, const char *name) {
        return g_layers == 1 ? std::string(name) : std::to_string(l) + "." + name;
    }
    explicit Model(int V) {
        add("tok", V, D, 'g');
        if (!g_llama) add("pos", T, D, 'g');
        for (int l = 0; l < g_layers; l++) {
            auto a = [&](const char *name, int rows, int cols, char init) { add(in_layer(l, name), rows, cols, init); };
            a("ln1", 1, D, '1');
            if (!g_llama) a("ln1b", 1, D, '0');
            a("wq", D, D, 'u'), a("bq", 1, D, '0');
            a("wk", D, kv_dim(), 'u'), a("bk", 1, kv_dim(), '0');
            a("wv", D, kv_dim(), 'u'), a("bv", 1, kv_dim(), '0');
            a("wo", D, D, 'u'), a("bo", 1, D, '0');
            a("ln2", 1, D, '1');
            if (g_llama) {
                a("wg", D, F, 'u'), a("bg", 1, F, '0');
                a("wu", D, F, 'u'), a("bu", 1, F, '0');
                a("wd", F, D, 'u'), a("bd", 1, D, '0');
            } else {
                a("ln2b", 1, D, '0');
                a("w1", D, HID, 'u'), a("b1", 1, HID, '0');
                a("w2", HID, D, 'u'), a("b2", 1, D, '0');
            }
        }
        add("lnf", 1, D, '1');
        if (!g_llama) add("lnfb", 1, D, '0');
        add("wh", D, V, 'u'), add("bh", 1, V, '0');
    }
    const Tensor &operator[](const std::string &name) const {
        for (auto &x : t)
            if (x.name == name) return x;
        fprintf(stderr, "no tensor %s\n", name.c_str());
        exit(1);
    }
    bool has(const std::string &name) const {
        for (auto &x : t)
            if (x.name == name) return true;
        return false;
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

// (B, T, heads, HD) to (B, heads, T, HD) for SPLIT, and back for !SPLIT. heads is H, or
// g_kv_heads for keys and values. n is N * heads * HD, or less when fewer sequences go through
template <bool SPLIT>
__global__ void heads_kernel(const float *in, float *out, int n, int heads) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int dim = heads * HD, c = i % HD, h = (i / HD) % heads, t = (i / dim) % T, b = i / (T * dim);
    int j = ((b * heads + h) * T + t) * HD + c;
    if (SPLIT) {
        out[j] = in[i];
    } else {
        out[i] = in[j];
    }
}

// the default model's learned positions: row n of x gets pos[n % T] added, and backward
// adds up each position's rows over the batch, in a fixed order
__global__ void add_positions(float *x, const float *pos, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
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

void split_heads(const float *in, float *out, int rows = N, int heads = H) {
    int n = rows * heads * HD;
    heads_kernel<true><<<(n + THREADS - 1) / THREADS, THREADS>>>(in, out, n, heads);
}
void merge_heads(const float *in, float *out, int rows = N, int heads = H) {
    int n = rows * heads * HD;
    heads_kernel<false><<<(n + THREADS - 1) / THREADS, THREADS>>>(in, out, n, heads);
}

// writing with cached keys and values: the newest character's query, one per head, against
// the cached keys and values of positions lo .. p, which are (H / group, cap, HD). the
// arithmetic goes in the same order as a row of attention_small's. one block per query head
__global__ void attend_cached(const float *q, const float *kc, const float *vc, float *out, int lo, int p, int cap,
                              int group) {
    __shared__ float w[T];
    int h = blockIdx.x, hk = h / group, n = p - lo + 1;
    const float *qh = q + h * HD, *k = kc + ((size_t)hk * cap + lo) * HD, *v = vc + ((size_t)hk * cap + lo) * HD;
    float scale = 1.0f / sqrtf((float)HD);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float s = 0.0f;
        for (int c = 0; c < HD; c++) s += qh[c] * k[j * HD + c];
        w[j] = s * scale;
    }
    __syncthreads();
    // every thread works out the max and the total itself, then the weights replace the scores
    float m = -INFINITY, total = 0.0f;
    for (int j = 0; j < n; j++) m = fmaxf(m, w[j]);
    for (int j = 0; j < n; j++) total += expf(w[j] - m);
    float inv = 1.0f / total;
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += blockDim.x) w[j] = expf(w[j] - m) * inv;
    __syncthreads();
    for (int c = threadIdx.x; c < HD; c += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < n; j++) acc += w[j] * v[j * HD + c];
        out[h * HD + c] = acc;
    }
}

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

// one block's weights, as offsets into the weight buffer, looked up once by name
struct BlockW {
    size_t ln1, ln1b, wq, bq, wk, bk, wv, bv, wo, bo, ln2, ln2b, wg, bg, wu, bu, wd, bd, w1, b1, w2, b2;
};

// one block's activations, N rows each, and what its backward needs of them. x_mid is the
// input plus attention, out is x_mid plus the MLP: the block's output
struct BlockA {
    float *mean1, *r1, *h1, *q, *k, *v, *qh, *kh, *vh, *qr, *kr, *att, *o, *x_mid, *mean2, *r2, *h2, *gp, *up, *s,
        *out;
};

// one block's gradients, in the buffer zeroed every step. din, the gradient at the block's
// input, is the next block down's dout
struct BlockG {
    float *dh1, *dq, *dk, *dv, *dqh, *dkh, *dvh, *dqr, *dkr, *datt, *dO, *dmid, *dh2, *dgp, *dup, *ds;
};

struct Gpt {
    const Model &m;
    int V;
    float *w, *dw, *adam_m, *adam_v;
    const float *W(const char *name) const { return w + m[name].offset; }
    float *dW(const char *name) const { return dw + m[name].offset; }
    const float *W(size_t at) const { return w + at; }
    float *dW(size_t at) const { return dw + at; }
    float2 *rope;
    std::vector<BlockW> bw;
    std::vector<BlockA> ba;
    std::vector<BlockG> bg;
    std::vector<float *> dx;  // dx[l]: the gradient at block l's input; dx[layers]: at the last output
    float *x0, *S, *mean3, *r3, *h3, *logits, *row_loss, *loss, *one;
    float2 *stats;
    float *g, *dlogits, *dh3, *P, *dP, *scratch;
    size_t g_size;
    opt::AdamW adam{LR, 0.9, 0.999, 1e-8, WEIGHT_DECAY};
    Parts *parts = nullptr;
    // q, k and v read the same input, so their linears go through linear.cu's batched path,
    // one launch per matmul for all three, as do gate and up's. that needs each group evenly
    // spaced. the weights are, since Model lays them out as wq bq wk bk wv bv (and wg bg wu
    // bu), and so are their gradients in dw. the activations and their gradients are
    // allocated next to each other below. with fewer key heads q's linear is wider than k's
    // and v's, so it goes alone and those two together
    bool batched = !g_separate_linears;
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
        x0 = alloc(N * D), h3 = alloc(N * D), mean3 = alloc(N), r3 = alloc(N);
        logits = alloc((size_t)N * V), row_loss = alloc(N);
        S = alloc((size_t)B * H * T * T), loss = alloc(1), one = alloc(1);
        CUDA_CHECK(cudaMalloc(&stats, N * sizeof(float2)));
        float h_one = 1.0f;
        CUDA_CHECK(cudaMemcpy(one, &h_one, sizeof(float), cudaMemcpyHostToDevice));
        for (int l = 0; l < g_layers; l++) {
            auto at = [&](const char *name) {
                std::string full = Model::in_layer(l, name);
                return m.has(full) ? m[full].offset : (size_t)-1;
            };
            bw.push_back({at("ln1"), at("ln1b"), at("wq"), at("bq"), at("wk"), at("bk"), at("wv"), at("bv"), at("wo"),
                          at("bo"), at("ln2"), at("ln2b"), at("wg"), at("bg"), at("wu"), at("bu"), at("wd"), at("bd"),
                          at("w1"), at("b1"), at("w2"), at("b2")});
            BlockA a;
            float **nd[] = {&a.h1, &a.qh, &a.kh, &a.vh, &a.qr, &a.kr, &a.att, &a.o, &a.x_mid, &a.h2, &a.out};
            for (auto p : nd) *p = alloc(N * D);
            a.q = alloc(3 * N * D), a.k = a.q + N * D, a.v = a.k + N * D;
            a.gp = alloc(2 * (size_t)N * FH), a.up = a.gp + (size_t)N * FH, a.s = alloc((size_t)N * FH);
            a.mean1 = alloc(N), a.r1 = alloc(N), a.mean2 = alloc(N), a.r2 = alloc(N);
            ba.push_back(a);
        }
        // the gradients that get added into, one after another in g
        std::vector<std::pair<float **, size_t>> parts_of_g = {
            {&dlogits, (size_t)N * V}, {&dh3, N * D}, {&P, (size_t)B * H * T * T}, {&dP, (size_t)B * H * T * T},
            {&scratch, N * D}};
        bg.resize(g_layers);
        dx.resize(g_layers + 1);
        for (int l = 0; l <= g_layers; l++) parts_of_g.push_back({&dx[l], N * D});
        // dq, dk, dv one after another, and dgp, dup
        for (auto &G : bg) {
            float **nd[] = {&G.dh1, &G.dq, &G.dk, &G.dv, &G.dqh, &G.dkh, &G.dvh, &G.dqr, &G.dkr, &G.datt, &G.dO, &G.dmid, &G.dh2};
            for (auto p : nd) parts_of_g.push_back({p, N * D});
            float **nf[] = {&G.dgp, &G.dup, &G.ds};
            for (auto p : nf) parts_of_g.push_back({p, (size_t)N * FH});
        }
        g_size = 0;
        for (auto &x : parts_of_g) g_size += x.second;
        g = alloc(g_size);
        size_t at = 0;
        for (auto &x : parts_of_g) *x.first = g + at, at += x.second;
    }

    // rms norm with gamma, or layer norm with gamma and beta
    void norm_forward(const float *x, size_t gamma, size_t beta, float *y, float *mean, float *rstd, int rows) {
        if (g_llama) {
            rms::rms_norm_forward(x, W(gamma), y, rstd, rows, D);
        } else {
            lnorm::layer_norm_forward(x, W(gamma), W(beta), y, mean, rstd, rows, D);
        }
    }
    void norm_backward(const float *x, size_t gamma, size_t beta, const float *dy, const float *mean,
                       const float *rstd, float *dxo) {
        if (g_llama) {
            rms::rms_norm_backward(x, W(gamma), dy, rstd, dxo, dW(gamma), N, D);
        } else {
            lnorm::layer_norm_backward(x, W(gamma), dy, mean, rstd, dxo, dW(gamma), dW(beta), N, D);
        }
    }
    static int blocks(size_t n) { return (int)((n + THREADS - 1) / THREADS); }
    const float *block_input(int l) const { return l == 0 ? x0 : ba[l - 1].out; }

    // norm and the q, k, v linears of block l, for R rows
    void qkv_forward(int l, int R) {
        const BlockW &p = bw[l];
        BlockA &a = ba[l];
        const float *x = block_input(l);
        mark("norm");
        norm_forward(x, p.ln1, p.ln1b, a.h1, a.mean1, a.r1, R);
        mark("q, k, v linear");
        int K = kv_dim();
        if (batched && K != D) {
            lin::linear_forward(a.h1, W(p.wq), W(p.bq), a.q, R, D, D);
            lin::linear_forward_many(a.h1, W(p.wk), W(p.bk), a.k, 2, p.wv - p.wk, N * D, R, D, K);
        } else if (batched) {
            // the step from q's output to k's is the buffers' gap, N * D, however many rows run
            lin::linear_forward_many(a.h1, W(p.wq), W(p.bq), a.q, 3, p.wk - p.wq, N * D, R, D, D);
        } else {
            lin::linear_forward(a.h1, W(p.wq), W(p.bq), a.q, R, D, D);
            lin::linear_forward(a.h1, W(p.wk), W(p.bk), a.k, R, D, K);
            lin::linear_forward(a.h1, W(p.wv), W(p.bv), a.v, R, D, K);
        }
    }

    // from the attention's output, a.o: the out linear and residual, the norm and the MLP
    void finish_block(int l, int R) {
        const BlockW &p = bw[l];
        BlockA &a = ba[l];
        const float *x = block_input(l);
        mark("out linear and residual");
        // x_mid = x + o @ Wo + bo: the matmul adds into a copy of x
        CUDA_CHECK(cudaMemcpyAsync(a.x_mid, x, R * D * sizeof(float), cudaMemcpyDeviceToDevice));
        lin::matmul<false, false>(a.o, W(p.wo), a.x_mid, W(p.bo), true, R, D, D);
        mark("norm");
        norm_forward(a.x_mid, p.ln2, p.ln2b, a.h2, a.mean2, a.r2, R);
        if (g_llama) {
            mark("gate and up linear");
            if (batched) {
                lin::linear_forward_many(a.h2, W(p.wg), W(p.bg), a.gp, 2, p.wu - p.wg, (size_t)N * FH, R, D, F);
            } else {
                lin::linear_forward(a.h2, W(p.wg), W(p.bg), a.gp, R, D, F);
                lin::linear_forward(a.h2, W(p.wu), W(p.bu), a.up, R, D, F);
            }
            mark("swiglu gate");
            sw::swiglu_gate(a.gp, a.up, a.s, (size_t)R * F);
            mark("down linear and residual");
            CUDA_CHECK(cudaMemcpyAsync(a.out, a.x_mid, R * D * sizeof(float), cudaMemcpyDeviceToDevice));
            lin::matmul<false, false>(a.s, W(p.wd), a.out, W(p.bd), true, R, D, F);
        } else {
            // out = x_mid + gelu(h2 @ W1 + b1) @ W2 + b2
            mark("mlp first linear");
            lin::linear_forward(a.h2, W(p.w1), W(p.b1), a.gp, R, D, HID);
            mark("gelu");
            sw::ew::launch_forward<sw::ew::Gelu>(a.gp, nullptr, a.s, R * HID, blocks(R * HID));
            mark("mlp second linear and residual");
            CUDA_CHECK(cudaMemcpyAsync(a.out, a.x_mid, R * D * sizeof(float), cudaMemcpyDeviceToDevice));
            lin::matmul<false, false>(a.s, W(p.w2), a.out, W(p.b2), true, R, D, HID);
        }
    }

    // the first seqs sequences of the batch, R = seqs * T rows
    void block_forward(int l, int seqs) {
        int R = seqs * T;
        BlockA &a = ba[l];
        qkv_forward(l, R);
        mark("heads apart and together, rope");
        split_heads(a.q, a.qh, R), split_heads(a.k, a.kh, R, g_kv_heads), split_heads(a.v, a.vh, R, g_kv_heads);
        // the default model has no rope: attention gets the heads as they are
        const float *qa = g_llama ? a.qr : a.qh, *ka = g_llama ? a.kr : a.kh;
        if (g_llama) {
            rp::rope_forward(a.qh, a.qr, rope, (size_t)seqs * H * T, T, HD);
            rp::rope_forward(a.kh, a.kr, rope, (size_t)seqs * g_kv_heads * T, T, HD);
        }
        mark("attention");
        if (g_naive_attention) {
            attb::naive::attention_naive(qa, ka, a.vh, S, a.att, seqs * H, T, T, HD, HD, true);
        } else {
            small::attention_small(qa, ka, a.vh, nullptr, a.att, seqs * H, T, T, HD, HD, true, H / g_kv_heads);
        }
        mark("heads apart and together, rope");
        merge_heads(a.att, a.o, R);
        finish_block(l, R);
    }

    // ---- writing with cached keys and values, for the LLaMA-style model ----
    // each block keeps every position's keys (after rope) and values, (g_kv_heads, cap, HD), so a new
    // character goes through the model alone, as one row, at its own position. rope_long
    // turns positions 0 .. cap - 1
    int cap = 0;
    std::vector<float *> kc, vc;
    float2 *rope_long = nullptr;

    void make_cache(int capacity) {
        if (capacity <= cap) {
            return;
        }
        for (float *x : kc) CUDA_CHECK(cudaFree(x));
        for (float *x : vc) CUDA_CHECK(cudaFree(x));
        CUDA_CHECK(cudaFree(rope_long));
        cap = capacity;
        kc.assign(g_layers, nullptr), vc.assign(g_layers, nullptr);
        for (int l = 0; l < g_layers; l++) kc[l] = alloc((size_t)cap * kv_dim()), vc[l] = alloc((size_t)cap * kv_dim());
        std::vector<float2> table = rp::rope_table(cap, HD, 10000.0, 0);
        CUDA_CHECK(cudaMalloc(&rope_long, table.size() * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(rope_long, table.data(), table.size() * sizeof(float2), cudaMemcpyHostToDevice));
    }

    // after forward(ids, targets, 1) on a prompt of L characters: each block's keys and
    // values of positions 0 .. L - 1, which are (g_kv_heads, T, HD) there, into the cache
    void cache_prompt(int L) {
        for (int l = 0; l < g_layers; l++) {
            size_t row = HD * sizeof(float);
            CUDA_CHECK(cudaMemcpy2DAsync(kc[l], cap * row, ba[l].kr, T * row, L * row, g_kv_heads, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy2DAsync(vc[l], cap * row, ba[l].vh, T * row, L * row, g_kv_heads, cudaMemcpyDeviceToDevice));
        }
    }

    // the character *id (on the GPU) at position p, alone, with the cache holding positions
    // up to p - 1: its scores go to the first row of logits. it attends to positions
    // p - T + 1 .. p, the same window of T characters as reading the text again would give
    void forward_one(const int *id, int p) {
        int lo = std::max(0, p - T + 1);
        size_t row = HD * sizeof(float);
        emb::embedding_forward(W("tok"), id, x0, V, D, 1);
        for (int l = 0; l < g_layers; l++) {
            BlockA &a = ba[l];
            qkv_forward(l, 1);
            // one row of q is the H heads side by side, so each head is a row for rope
            rp::rope_forward(a.q, a.qr, rope_long + (size_t)p * HD / 2, H, 1, HD);
            rp::rope_forward(a.k, a.kr, rope_long + (size_t)p * HD / 2, g_kv_heads, 1, HD);
            CUDA_CHECK(cudaMemcpy2DAsync(kc[l] + (size_t)p * HD, cap * row, a.kr, row, row, g_kv_heads, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy2DAsync(vc[l] + (size_t)p * HD, cap * row, a.v, row, row, g_kv_heads, cudaMemcpyDeviceToDevice));
            attend_cached<<<H, 64>>>(a.qr, kc[l], vc[l], a.o, lo, p, cap, H / g_kv_heads);
            finish_block(l, 1);
        }
        norm_forward(ba.back().out, m["lnf"].offset, 0, h3, mean3, r3, 1);
        lin::linear_forward(h3, W("wh"), W("bh"), logits, 1, D, V);
    }

    // dx[l + 1], the gradient at the block's output, into dx[l] at its input
    void block_backward(int l) {
        const BlockW &p = bw[l];
        BlockA &a = ba[l];
        BlockG &G = bg[l];
        const float *x = block_input(l);
        float *dout = dx[l + 1], *din = dx[l];
        // out = x_mid + mlp: dout goes to both, the mlp's output and x_mid
        if (g_llama) {
            mark("down linear and residual");
            CUDA_CHECK(cudaMemcpyAsync(G.dmid, dout, N * D * sizeof(float), cudaMemcpyDeviceToDevice));
            lin::linear_backward(a.s, W(p.wd), dout, G.ds, dW(p.wd), dW(p.bd), N, F, D);
            mark("swiglu gate");
            sw::swiglu_gate_backward(a.gp, a.up, G.ds, G.dgp, G.dup, (size_t)N * F);
            mark("gate and up linear");
            if (batched) {
                lin::linear_backward_many(a.h2, W(p.wg), G.dgp, G.dh2, dW(p.wg), dW(p.bg), 2, p.wu - p.wg,
                                          (size_t)N * FH, N, D, F);
            } else {
                lin::linear_backward(a.h2, W(p.wg), G.dgp, G.dh2, dW(p.wg), dW(p.bg), N, D, F);
                lin::linear_backward(a.h2, W(p.wu), G.dup, G.dh2, dW(p.wu), dW(p.bu), N, D, F);
            }
        } else {
            mark("mlp second linear and residual");
            CUDA_CHECK(cudaMemcpyAsync(G.dmid, dout, N * D * sizeof(float), cudaMemcpyDeviceToDevice));
            lin::linear_backward(a.s, W(p.w2), dout, G.ds, dW(p.w2), dW(p.b2), N, HID, D);
            mark("gelu");
            sw::ew::launch_backward<sw::ew::Gelu>(a.gp, G.ds, G.dgp, N * HID, blocks(N * HID));
            mark("mlp first linear");
            lin::linear_backward(a.h2, W(p.w1), G.dgp, G.dh2, dW(p.w1), dW(p.b1), N, D, HID);
        }
        mark("norm");
        norm_backward(a.x_mid, p.ln2, p.ln2b, G.dh2, a.mean2, a.r2, G.dmid);
        mark("out linear and residual");
        // x_mid = x + attention: the same
        CUDA_CHECK(cudaMemcpyAsync(din, G.dmid, N * D * sizeof(float), cudaMemcpyDeviceToDevice));
        lin::linear_backward(a.o, W(p.wo), G.dmid, G.dO, dW(p.wo), dW(p.bo), N, D, D);
        mark("heads apart and together, rope");
        split_heads(G.dO, G.datt);
        mark("attention");
        // without rope, the grads of q and k go straight to the heads' grads
        const float *qa = g_llama ? a.qr : a.qh, *ka = g_llama ? a.kr : a.kh;
        float *dqa = g_llama ? G.dqr : G.dqh, *dka = g_llama ? G.dkr : G.dkh;
        if (g_naive_attention) {
            attb::attention_backward(qa, ka, a.vh, G.datt, dqa, dka, G.dvh, P, dP, scratch, B * H, T, T, HD, HD, true);
        } else {
            small::attention_small_backward(qa, ka, a.vh, G.datt, dqa, dka, G.dvh, B * H, T, T, HD, HD, true,
                                            H / g_kv_heads);
        }
        mark("heads apart and together, rope");
        if (g_llama) {
            rp::rope_backward(G.dqr, G.dqh, rope, (size_t)B * H * T, T, HD);
            rp::rope_backward(G.dkr, G.dkh, rope, (size_t)B * g_kv_heads * T, T, HD);
        }
        merge_heads(G.dqh, G.dq), merge_heads(G.dkh, G.dk, N, g_kv_heads), merge_heads(G.dvh, G.dv, N, g_kv_heads);
        mark("q, k, v linear");
        int K = kv_dim();
        if (batched && K != D) {
            lin::linear_backward(a.h1, W(p.wq), G.dq, G.dh1, dW(p.wq), dW(p.bq), N, D, D);
            lin::linear_backward_many(a.h1, W(p.wk), G.dk, G.dh1, dW(p.wk), dW(p.bk), 2, p.wv - p.wk, N * D, N, D, K);
        } else if (batched) {
            lin::linear_backward_many(a.h1, W(p.wq), G.dq, G.dh1, dW(p.wq), dW(p.bq), 3, p.wk - p.wq, N * D, N, D, D);
        } else {
            lin::linear_backward(a.h1, W(p.wq), G.dq, G.dh1, dW(p.wq), dW(p.bq), N, D, D);
            lin::linear_backward(a.h1, W(p.wk), G.dk, G.dh1, dW(p.wk), dW(p.bk), N, D, K);
            lin::linear_backward(a.h1, W(p.wv), G.dv, G.dh1, dW(p.wv), dW(p.bv), N, D, K);
        }
        mark("norm");
        norm_backward(x, p.ln1, p.ln1b, G.dh1, a.mean1, a.r1, din);
    }

    // the loss of one batch into *loss; ids and targets on the GPU. seqs < B runs only the
    // first seqs sequences, which is all writing text needs: no row reads another sequence's
    void forward(const int *ids, const int *targets, int seqs = B) {
        int R = seqs * T;
        mark("embedding");
        emb::embedding_forward(W("tok"), ids, x0, V, D, R);
        if (!g_llama) {
            add_positions<<<blocks(R * D), THREADS>>>(x0, W("pos"), R * D);
        }
        for (int l = 0; l < g_layers; l++) block_forward(l, seqs);
        mark("norm");
        norm_forward(ba.back().out, m["lnf"].offset, g_llama ? 0 : m["lnfb"].offset, h3, mean3, r3, R);
        mark("head linear");
        lin::linear_forward(h3, W("wh"), W("bh"), logits, R, D, V);
        mark("cross entropy");
        xent::cross_entropy(logits, targets, row_loss, stats, loss, R, V);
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
        norm_backward(ba.back().out, m["lnf"].offset, g_llama ? 0 : m["lnfb"].offset, dh3, mean3, r3, dx[g_layers]);
        for (int l = g_layers - 1; l >= 0; l--) block_backward(l);
        mark("embedding");
        emb::embedding_backward_sorted(ids, dx[0], dW("tok"), V, D, N);
        if (!g_llama) {
            positions_backward<<<blocks(T * D), THREADS>>>(dx[0], dW("pos"));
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
    if (T != 16 || D != 32 || H != 4 || B != 8) {
        fprintf(stderr, "the fixtures are for train_gpt.py's sizes, T 16, D 32, 4 heads, B 8\n");
        exit(1);
    }
    std::string name = g_llama ? (g_layers == 1 ? "gpt" : "gpt_" + std::to_string(g_layers) + "layers") : "gpt_defaults";
    if (!g_llama && g_layers != 1) {
        fprintf(stderr, "there's no fixture for the default model with %d layers\n", g_layers);
        exit(1);
    }
    if (g_kv_heads != H) {
        if (g_kv_heads != 2 || !g_llama || g_layers != 1) {
            fprintf(stderr, "the only fixture with fewer key heads is the 1-layer LLaMA-style model with 2\n");
            exit(1);
        }
        name = "gpt_2kvheads";
    }
    std::string full = "tests/" + name + "_macrograd.txt";
    const char *path = full.c_str();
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

// what writing text runs, the way train_gpt.py's generate runs it. the LLaMA-style model
// reads the prompt once (its last T characters, at positions 0 .. L - 1) and then each new
// character alone at the next position, with cached keys and values. the default model has
// learned positions for 0 .. T - 1 only, so it reads the last T characters (fewer at first)
// again for every new one, as one sequence; attention is causal, so what's after them in
// the sequence doesn't change their scores. room is how many characters feed will get
struct Writer {
    Gpt &gpt;
    std::vector<int> ids;
    int first;        // ids[first] is at position 0
    int *d_in, *d_tg;
    const float *at;  // the scores, on the GPU

    Writer(Gpt &g, const std::vector<int> &prompt, int room) : gpt(g), ids(prompt) {
        CUDA_CHECK(cudaMalloc(&d_in, T * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tg, T * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_tg, 0, T * sizeof(int)));
        int L = std::min<int>(T, ids.size());
        first = (int)ids.size() - L;
        window();
        if (g_llama) {
            gpt.make_cache(L + room);
            gpt.cache_prompt(L);
        }
    }
    ~Writer() {
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_tg));
    }
    void window() {
        int L = std::min<int>(T, ids.size());
        std::vector<int> in(T, 0);
        for (int t = 0; t < L; t++) in[t] = ids[ids.size() - L + t];
        CUDA_CHECK(cudaMemcpy(d_in, in.data(), T * sizeof(int), cudaMemcpyHostToDevice));
        gpt.forward(d_in, d_tg, 1);
        at = gpt.logits + (size_t)(L - 1) * gpt.V;
    }
    void feed(int id) {
        ids.push_back(id);
        if (!g_llama) {
            window();
            return;
        }
        CUDA_CHECK(cudaMemcpy(d_in, &id, sizeof(int), cudaMemcpyHostToDevice));
        gpt.forward_one(d_in, (int)ids.size() - 1 - first);
        at = gpt.logits;
    }
    // the scores for the character after the ones so far
    void scores(float *out) const { CUDA_CHECK(cudaMemcpy(out, at, gpt.V * sizeof(float), cudaMemcpyDeviceToHost)); }
};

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
        const Tensor &t = model[name];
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

    // the first steps, on the first batches. a second copy runs the linears one at a time
    // alongside: the batched ones do the same arithmetic, so its gradients and losses have
    // to be the same to the bit
    Gpt gpt(model, text.vocab, w0), sep(model, text.vocab, w0);
    gpt.batched = true, sep.batched = false;
    bool same_bits = true;
    std::vector<float> g_batched(model.total), g_sep(model.total);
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
        sep.forward(d_ids, d_tg);
        sep.backward(d_ids, d_tg);
        CUDA_CHECK(cudaMemcpy(g_batched.data(), gpt.dw, model.total * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_sep.data(), sep.dw, model.total * sizeof(float), cudaMemcpyDeviceToHost));
        same_bits = same_bits && !memcmp(g_batched.data(), g_sep.data(), model.total * sizeof(float));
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
                const Tensor &t = model[name];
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
        sep.update(step);
        float got, got_sep;
        CUDA_CHECK(cudaMemcpy(&got, gpt.loss, sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_sep, sep.loss, sizeof(float), cudaMemcpyDeviceToHost));
        same_bits = same_bits && !memcmp(&got, &got_sep, sizeof(float));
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
    printf("\nbatched linears against one at a time, %d steps of gradients and losses: %s\n", CHECK_STEPS,
           same_bits ? "the same to the bit" : "DIFFERENT");
    ok = ok && same_bits;

    // the default model writes with one sequence alone, and the LLaMA-style one reads its
    // prompt that way. each sequence of the last batch, run alone, has to give the scores it
    // got in the batch; matmuls with fewer rows may add up in another order, so the same to
    // rounding
    int V = text.vocab;
    std::vector<float> all((size_t)N * V), alone((size_t)T * V);
    gpt.forward(d_ids, d_tg);
    CUDA_CHECK(cudaMemcpy(all.data(), gpt.logits, all.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double worst_alone = 0.0;
    bool alone_bits = true;
    for (int b = 0; b < B; b++) {
        gpt.forward(d_ids + b * T, d_tg + b * T, 1);
        CUDA_CHECK(cudaMemcpy(alone.data(), gpt.logits, alone.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const float *in_batch = all.data() + (size_t)b * T * V;
        alone_bits = alone_bits && !memcmp(alone.data(), in_batch, alone.size() * sizeof(float));
        for (size_t i = 0; i < alone.size(); i++) worst_alone = std::max(worst_alone, (double)fabs(alone[i] - in_batch[i]));
    }
    good = worst_alone < 1e-5;
    printf("each sequence alone against the batch, largest score difference %.1e%s, %s\n", worst_alone,
           alone_bits ? " (the same to the bit)" : "", good ? "ok" : "WRONG");
    ok = ok && good;

    // writing: the val text fed in from its start, and the scores after each character
    // against macrograd's generate given the same characters (size and mix, as for the
    // gradients). the LLaMA-style models' cache starts sliding T - 7 characters in
    std::vector<std::string> writes = fixture_lines("write");
    int prompt = std::stoi(writes.at(0));
    Writer writer(gpt, std::vector<int>(text.val.begin(), text.val.begin() + prompt), (int)writes.size());
    std::vector<float> sc(V);
    double worst_w = 0.0;
    for (size_t k = 0; k < writes.size(); k++) {
        std::istringstream line(writes[k]);
        int known;
        double norm, mix;
        line >> known >> norm >> mix;
        if (k > 0) writer.feed(text.val[known - 1]);
        writer.scores(sc.data());
        double n2 = 0.0, mx = 0.0, scale = 0.0;
        for (int i = 0; i < V; i++) n2 += (double)sc[i] * sc[i], mx += sc[i] * hash_mix(i), scale += fabs(sc[i]);
        worst_w = std::max({worst_w, fabs(sqrt(n2) - norm) / norm, fabs(mx - mix) / (0.5 * scale)});
    }
    good = worst_w < 1e-4;
    printf("writing, the scores after %zu characters fed in, relative to macrograd's: largest %.2e, %s\n",
           writes.size(), worst_w, good ? "ok" : "WRONG");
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

// train_gpt.py's generate: Writer gives the scores for the next character, and macrograd's
// sample picks it with temperature, --top-k and --top-p, from rng. that's cpu_sample from
// sample.cu: for one row of 65 scores a launch would take longer than the draw does
std::string generate(Gpt &gpt, const Text &text, PyRandom &rng, const std::string &prompt, int length,
                     double temperature, double *ms) {
    std::vector<int> ids;
    for (char c : prompt) ids.push_back((int)text.chars.find(c));
    int V = text.vocab;
    std::vector<float> scores(V);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    Writer writer(gpt, ids, length);
    for (int n = 0; n < length; n++) {
        if (n > 0) {
            writer.feed(ids.back());
        }
        writer.scores(scores.data());
        ids.push_back(smp::cpu_sample(scores.data(), rng.random(), V, temperature, g_top_k, g_top_p));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float elapsed;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
    *ms = elapsed;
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
        g_separate_linears = g_separate_linears || !strcmp(argv[i], "--separate-linears");
        g_llama = g_llama && strcmp(argv[i], "--defaults");
        if (!strcmp(argv[i], "--layers") && i + 1 < argc) g_layers = atoi(argv[++i]);
        if (!strcmp(argv[i], "--kv-heads") && i + 1 < argc) g_kv_heads = atoi(argv[++i]);
        if (!strcmp(argv[i], "--top-k") && i + 1 < argc) g_top_k = atoi(argv[++i]);
        if (!strcmp(argv[i], "--top-p") && i + 1 < argc) g_top_p = atof(argv[++i]);
    }
    if (g_layers < 1) {
        fprintf(stderr, "--layers needs a number >= 1\n");
        return 1;
    }
    if (g_kv_heads < 1 || H % g_kv_heads) {
        fprintf(stderr, "--kv-heads needs a number that divides the %d heads\n", H);
        return 1;
    }
    if (g_top_k < 0 || !(g_top_p > 0.0 && g_top_p <= 1.0)) {
        fprintf(stderr, "--top-k needs a number >= 0 (0 is off), --top-p one above 0 and up to 1\n");
        return 1;
    }
    if (g_naive_attention && g_kv_heads != H) {
        fprintf(stderr, "--naive-attention has no shared key heads, leave out --kv-heads\n");
        return 1;
    }
    if (T * HD > 0 && !small::attention_small_fits(T, T, HD, HD) && !g_naive_attention) {
        fprintf(stderr, "T %d with heads of %d doesn't fit attention_small, use --naive-attention\n", T, HD);
        return 1;
    }
    printf("%d x %d characters, dim %d, %d heads, %d layer%s\n", B, T, D, H, g_layers, g_layers > 1 ? "s" : "");
    if (g_kv_heads != H) printf("%d key and value head%s\n", g_kv_heads, g_kv_heads > 1 ? "s" : "");
    printf("model: %s\n", g_llama ? "LLaMA-style (rope, rms norm, swiglu)" : "train_gpt.py's defaults (learned positions, layer norm, gelu MLP)");
    printf("attention: %s\n", g_naive_attention ? "naive, per head" : "attention_small, all heads at once");
    printf("linears: %s\n", g_separate_linears ? "one launch each" : "q, k, v (and gate, up) batched");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("gpu: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    Text text = load_text("data/tinyshakespeare.txt");
    printf("%zu characters, %d different\n", text.train.size() + text.val.size(), text.vocab);
    Model model(text.vocab);
    return checking ? check(text, model) : parts ? breakdown(text, model) : train(text, model);
}
