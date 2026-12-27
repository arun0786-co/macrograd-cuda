// one step of macrograd's recurrent cells, rnn_cell, lstm_cell and gru_cell, forward and
// backward. x is (N, I) and the state h is (N, H). every cell is two parts:
//   1. matmuls with the weights, by linear.cu: a = x @ Wx + h @ Wh + b, with G * H columns,
//      G = 1, 4 and 3 for the rnn, lstm and gru. the gru keeps x's and h's halves apart,
//      since its reset gate multiplies part of h's
//   2. the gates, one thread per value of h: it reads its G numbers and works out the new
//      state, or going back, all of its grads
//
//   rnn    h' = tanh(a)
//   lstm   i, f, o = sigmoid, g = tanh of a's four parts, in the order i, f, g, o
//          c' = f * c + i * g,   h' = o * tanh(c')
//   gru    r = sigmoid(xr + hr),  z = sigmoid(xz + hz),  n = tanh(xn + r * hn)
//          h' = (1 - z) * n + z * h
//
// backward takes the grads of the new state and adds into the grads of x, the old state and
// the weights. for a sequence, call it once per step from the last to the first, handing the
// old state's grad to the step before: the weights' grads add up over the steps.
//
// checked against macrograd, a single step and a sequence of 3 (tests/recurrent_macrograd.txt,
// from tests/make_recurrent_fixture.py), and on a bigger step against finite differences of a
// CPU version in double.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/recurrent.cu -lcublas -o build/recurrent && ./build/recurrent

#include <cublas_v2.h>
#include "check.h"

// linear.cu's kernels without its test. when another file includes this one, it has set
// MACROGRAD_NO_MAIN itself and keeps it
#ifndef MACROGRAD_NO_MAIN
#define MACROGRAD_NO_MAIN
#define RECURRENT_OWNS_MAIN
#endif
namespace lin {
#include "linear.cu"
}
#ifdef RECURRENT_OWNS_MAIN
#undef MACROGRAD_NO_MAIN
#endif

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- the gates. value i of h is row i / H, column i % H, and its numbers in a row of a are
// H apart ----

__global__ void rnn_gates(const float *a, float *h, size_t n) {
    GRID_STRIDE(i, n) {
        h[i] = tanhf(a[i]);
    }
}

__global__ void rnn_gates_backward(const float *h, const float *dh, float *da, size_t n) {
    GRID_STRIDE(i, n) {
        da[i] = dh[i] * (1.0f - h[i] * h[i]);
    }
}

__global__ void lstm_gates(const float *a, const float *c, float *h_new, float *c_new, int H, size_t n) {
    GRID_STRIDE(k, n) {
        const float *p = a + k / H * 4 * H + k % H;
        float i = sigmoid(p[0]), f = sigmoid(p[H]), g = tanhf(p[2 * H]), o = sigmoid(p[3 * H]);
        float cell = f * c[k] + i * g;
        c_new[k] = cell;
        h_new[k] = o * tanhf(cell);
    }
}

// dh and dc are the grads of h' and c'
__global__ void lstm_gates_backward(const float *a, const float *c, const float *c_new, const float *dh,
                                    const float *dc, float *da, float *dc_old, int H, size_t n) {
    GRID_STRIDE(k, n) {
        size_t at = k / H * 4 * H + k % H;
        const float *p = a + at;
        float *d = da + at;
        float i = sigmoid(p[0]), f = sigmoid(p[H]), g = tanhf(p[2 * H]), o = sigmoid(p[3 * H]);
        float t = tanhf(c_new[k]);
        float cell = dc[k] + dh[k] * o * (1.0f - t * t);  // c' is used directly and through h'
        d[0] = cell * g * i * (1.0f - i);
        d[H] = cell * c[k] * f * (1.0f - f);
        d[2 * H] = cell * i * (1.0f - g * g);
        d[3 * H] = dh[k] * t * o * (1.0f - o);
        dc_old[k] += cell * f;
    }
}

// ax = x @ Wx + bx and ah = h @ Wh + bh
__global__ void gru_gates(const float *ax, const float *ah, const float *h, float *h_new, int H, size_t n) {
    GRID_STRIDE(k, n) {
        size_t at = k / H * 3 * H + k % H;
        const float *p = ax + at, *q = ah + at;
        float r = sigmoid(p[0] + q[0]), z = sigmoid(p[H] + q[H]), c = tanhf(p[2 * H] + r * q[2 * H]);
        h_new[k] = (1.0f - z) * c + z * h[k];
    }
}

__global__ void gru_gates_backward(const float *ax, const float *ah, const float *h, const float *dh, float *dax,
                                   float *dah, float *dh_old, int H, size_t n) {
    GRID_STRIDE(k, n) {
        size_t at = k / H * 3 * H + k % H;
        const float *p = ax + at, *q = ah + at;
        float *dp = dax + at, *dq = dah + at;
        float r = sigmoid(p[0] + q[0]), z = sigmoid(p[H] + q[H]), c = tanhf(p[2 * H] + r * q[2 * H]);
        float dc = dh[k] * (1.0f - z) * (1.0f - c * c);
        dp[0] = dq[0] = dc * q[2 * H] * r * (1.0f - r);
        dp[H] = dq[H] = dh[k] * (h[k] - c) * z * (1.0f - z);
        dp[2 * H] = dc;
        dq[2 * H] = dc * r;
        dh_old[k] += dh[k] * z;
    }
}

// ---- the cells ----

struct Weights {
    float *wx, *wh, *b, *bh;  // (I, G * H), (H, G * H), (G * H,) and for the gru h's own bias
};

// the matmuls and their backward for the cells with one a
void mix(const float *x, const float *h, const Weights &w, float *a, int N, int I, int H, int O) {
    lin::linear_forward(x, w.wx, w.b, a, N, I, O);
    lin::matmul<false, false>(h, w.wh, a, nullptr, true, N, O, H);
}

// dx can be null when x needs no grad
void mix_backward(const float *x, const float *h, const Weights &w, const float *da, float *dx, float *dh,
                  const Weights &dw, int N, int I, int H, int O) {
    lin::linear_backward(x, w.wx, da, dx, dw.wx, dw.b, N, I, O);
    lin::matmul<false, true>(da, w.wh, dh, nullptr, true, N, H, O);
    lin::matmul<true, false>(h, da, dw.wh, nullptr, true, H, O, N);
}

// a is scratch of (N, H), and da too
void rnn_forward(const float *x, const float *h, const Weights &w, float *a, float *h_new, int N, int I, int H) {
    size_t n = (size_t)N * H;
    mix(x, h, w, a, N, I, H, H);
    rnn_gates<<<blocks_for(n), THREADS>>>(a, h_new, n);
}
void rnn_backward(const float *x, const float *h, const Weights &w, const float *h_new, const float *dh_new, float *da,
                  float *dx, float *dh, const Weights &dw, int N, int I, int H) {
    size_t n = (size_t)N * H;
    rnn_gates_backward<<<blocks_for(n), THREADS>>>(h_new, dh_new, da, n);
    mix_backward(x, h, w, da, dx, dh, dw, N, I, H, H);
}

// a (N, 4H) is kept for backward
void lstm_forward(const float *x, const float *h, const float *c, const Weights &w, float *a, float *h_new,
                  float *c_new, int N, int I, int H) {
    size_t n = (size_t)N * H;
    mix(x, h, w, a, N, I, H, 4 * H);
    lstm_gates<<<blocks_for(n), THREADS>>>(a, c, h_new, c_new, H, n);
}
void lstm_backward(const float *x, const float *h, const float *c, const Weights &w, const float *a,
                   const float *c_new, const float *dh_new, const float *dc_new, float *da, float *dx, float *dh,
                   float *dc, const Weights &dw, int N, int I, int H) {
    size_t n = (size_t)N * H;
    lstm_gates_backward<<<blocks_for(n), THREADS>>>(a, c, c_new, dh_new, dc_new, da, dc, H, n);
    mix_backward(x, h, w, da, dx, dh, dw, N, I, H, 4 * H);
}

// ax and ah (N, 3H) are kept for backward
void gru_forward(const float *x, const float *h, const Weights &w, float *ax, float *ah, float *h_new, int N, int I,
                 int H) {
    size_t n = (size_t)N * H;
    lin::linear_forward(x, w.wx, w.b, ax, N, I, 3 * H);
    lin::linear_forward(h, w.wh, w.bh, ah, N, H, 3 * H);
    gru_gates<<<blocks_for(n), THREADS>>>(ax, ah, h, h_new, H, n);
}
void gru_backward(const float *x, const float *h, const Weights &w, const float *ax, const float *ah,
                  const float *dh_new, float *dax, float *dah, float *dx, float *dh, const Weights &dw, int N, int I,
                  int H) {
    size_t n = (size_t)N * H;
    gru_gates_backward<<<blocks_for(n), THREADS>>>(ax, ah, h, dh_new, dax, dah, dh, H, n);
    lin::linear_backward(x, w.wx, dax, dx, dw.wx, dw.b, N, I, 3 * H);
    lin::linear_backward(h, w.wh, dah, dh, dw.wh, dw.bh, N, H, 3 * H);
}

#ifndef MACROGRAD_NO_MAIN
enum Kind { RNN, LSTM, GRU };
const char *NAMES[] = {"rnn", "lstm", "gru"};
const int GATES[] = {1, 4, 3};

struct In {
    Kind kind;
    int N, I, H, T;             // T steps
    Vec x, h, c, wx, wh, b, bh;  // x is (T, N, I). c is all zeros but for the lstm
    Vec dh, dc;                  // the grads of the last h and c
};
struct Out { Vec h, c, dx, dh, dc, dwx, dwh, db, dbh; };

// T steps on the GPU, forward and back
Out run(const In &in, float *ms = nullptr) {
    int N = in.N, I = in.I, H = in.H, T = in.T, G = GATES[in.kind];
    size_t n = (size_t)N * H, nx = (size_t)N * I;
    Gpu x(in.x), wx(in.wx), wh(in.wh), b(in.b), bh(in.bh), dx(ones(in.x.size()));
    Gpu dwx(ones(wx.n)), dwh(ones(wh.n)), db(ones(b.n)), dbh(ones(bh.n));
    // the states before step 0, 1, ..., T and their grads
    auto states = [&](const Vec &v, bool first) {
        Vec all(n * (T + 1), 0.0f);
        if (!first) std::fill(all.begin(), all.begin() + n, 1.0f);  // the oldest state's grad starts at 1
        std::copy(v.begin(), v.end(), all.begin() + (first ? 0 : n * T));
        return all;
    };
    Gpu h(states(in.h, true)), c(states(in.c, true)), dh(states(in.dh, false)), dc(states(in.dc, false));
    Gpu a(n * G * T), a2(n * G * T), da(n * G), da2(n * G);
    Weights w = {wx, wh, b, bh}, dw = {dwx, dwh, db, dbh};
    auto forward = [&](int t) {
        float *xt = x + t * nx, *ht = h + t * n, *ct = c + t * n, *at = a + t * n * G;
        if (in.kind == RNN) rnn_forward(xt, ht, w, at, ht + n, N, I, H);
        if (in.kind == LSTM) lstm_forward(xt, ht, ct, w, at, ht + n, ct + n, N, I, H);
        if (in.kind == GRU) gru_forward(xt, ht, w, at, a2 + t * n * G, ht + n, N, I, H);
    };
    auto backward = [&](int t) {
        float *xt = x + t * nx, *ht = h + t * n, *ct = c + t * n, *at = a + t * n * G;
        float *dxt = dx + t * nx, *dht = dh + t * n, *dct = dc + t * n;
        if (in.kind == RNN) rnn_backward(xt, ht, w, ht + n, dht + n, da, dxt, dht, dw, N, I, H);
        if (in.kind == LSTM) lstm_backward(xt, ht, ct, w, at, ct + n, dht + n, dct + n, da, dxt, dht, dct, dw, N, I, H);
        if (in.kind == GRU) gru_backward(xt, ht, w, at, a2 + t * n * G, dht + n, da, da2, dxt, dht, dw, N, I, H);
    };
    for (int t = 0; t < T; t++) forward(t);
    for (int t = T - 1; t >= 0; t--) backward(t);
    auto part = [&](const Gpu &g, size_t from) {
        Vec v = g.get();
        return Vec(v.begin() + from, v.begin() + from + n);
    };
    Out out = {part(h, n * T), part(c, n * T), minus_one(dx.get()), minus_one(part(dh, 0)), minus_one(part(dc, 0)),
               minus_one(dwx.get()), minus_one(dwh.get()), minus_one(db.get()), minus_one(dbh.get())};
    if (ms) {
        ms[0] = time_ms([&] { forward(0); });
        ms[1] = time_ms([&] { backward(0); });
    }
    return out;
}

// sum(h' * dh) + sum(c' * dc) after one step in double, from the cells' formulas
double ref_loss(const In &in, const Ref &x, const Ref &h, const Ref &c, const Ref &wx, const Ref &wh, const Ref &b,
                const Ref &bh, Ref *h_out) {
    int H = in.H, G = GATES[in.kind], O = G * H;
    auto s = [](double v) { return 1 / (1 + exp(-v)); };
    double total = 0;
    for (int r = 0; r < in.N; r++) {
        Ref ax(b.begin(), b.end()), ah(O, 0.0);
        if (in.kind == GRU) ah.assign(bh.begin(), bh.end());
        for (int i = 0; i < in.I; i++) for (int o = 0; o < O; o++) ax[o] += x[r * in.I + i] * wx[i * O + o];
        for (int i = 0; i < H; i++) for (int o = 0; o < O; o++) ah[o] += h[r * H + i] * wh[i * O + o];
        for (int j = 0; j < H; j++) {
            int k = r * H + j;
            double hn, cn = 0;
            auto at = [&](int g) { return ax[g * H + j] + ah[g * H + j]; };
            if (in.kind == RNN) {
                hn = tanh(at(0));
            } else if (in.kind == LSTM) {
                cn = s(at(1)) * c[k] + s(at(0)) * tanh(at(2));
                hn = s(at(3)) * tanh(cn);
            } else {
                double z = s(at(1));
                hn = (1 - z) * tanh(ax[2 * H + j] + s(at(0)) * ah[2 * H + j]) + z * h[k];
            }
            if (h_out) (*h_out)[k] = hn;
            total += hn * in.dh[k] + cn * in.dc[k];
        }
    }
    return total;
}

int main() {
    print_gpu();
    CUBLAS_CHECK(cublasCreate(&lin::g_cublas));
    Fixture fx("tests/recurrent_macrograd.txt");
    printf("times for one step, N 256, I 256, H 512\n%-6s %-12s %-12s %-10s %-8s %-8s\n", "cell", "mg 1 step", "mg 3 steps", "cpu err", "fwd ms", "bwd ms");
    bool ok = true;
    for (Kind kind : {RNN, LSTM, GRU}) {
        double fix[2];
        for (int T : {1, 3}) {
            std::string k = std::string(NAMES[kind]) + std::to_string(T) + ".";
            In in = {kind, 4, 3, 5, T, fx.vec(k + "x"), fx.vec(k + "h"), fx.vec(k + "c"), fx.vec(k + "wx"), fx.vec(k + "wh"),
                     fx.vec(k + "b"), fx.vec(k + "bh"), fx.vec(k + "gh"), fx.vec(k + "gc")};
            Out o = run(in);
            double e = std::max({worst(o.h, fx.ref(k + "hT")), worst(o.dx, fx.ref(k + "dx")), worst(o.dh, fx.ref(k + "dh")),
                                 worst(o.dwx, fx.ref(k + "dwx")), worst(o.dwh, fx.ref(k + "dwh")), worst(o.db, fx.ref(k + "db"))});
            if (kind == LSTM) e = std::max({e, worst(o.c, fx.ref(k + "cT")), worst(o.dc, fx.ref(k + "dc"))});
            if (kind == GRU) e = std::max(e, worst(o.dbh, fx.ref(k + "dbh")));
            fix[T == 3] = e;
        }

        // a step with more rows and columns than a matmul tile. every value of h', and 12
        // values of each grad against central differences
        int N = 70, I = 67, H = 90, O = GATES[kind] * H;
        size_t n = (size_t)N * H;
        float s = 0.1f;
        In in = {kind, N, I, H, 1, uniform(N * I, -1, 1, 1), uniform(n, -1, 1, 2), kind == LSTM ? uniform(n, -1, 1, 3) : Vec(n, 0.0f),
                 uniform(I * O, -s, s, 4), uniform(H * O, -s, s, 5), uniform(O, -1, 1, 6), uniform(O, -1, 1, 7),
                 uniform(n, -1, 1, 8), kind == LSTM ? uniform(n, -1, 1, 9) : Vec(n, 0.0f)};
        Out o = run(in);
        Ref v[7];
        const Vec *from[7] = {&in.x, &in.h, &in.c, &in.wx, &in.wh, &in.b, &in.bh};
        const Vec *grad[7] = {&o.dx, &o.dh, &o.dc, &o.dwx, &o.dwh, &o.db, &o.dbh};
        for (int i = 0; i < 7; i++) v[i].assign(from[i]->begin(), from[i]->end());
        Ref h_ref(n);
        auto loss = [&](Ref *h) { return ref_loss(in, v[0], v[1], v[2], v[3], v[4], v[5], v[6], h); };
        loss(&h_ref);
        double err = worst(o.h, h_ref);
        std::mt19937 rng(10);
        for (int i = 0; i < 7; i++) {
            if ((i == 2 && kind != LSTM) || (i == 6 && kind != GRU)) continue;
            for (int q = 0; q < 12; q++) {
                size_t p = q == 0 ? v[i].size() - 1 : rng() % v[i].size();
                double keep = v[i][p], step = 1e-5;
                v[i][p] = keep + step;
                double up = loss(nullptr);
                v[i][p] = keep - step;
                double down = loss(nullptr);
                v[i][p] = keep;
                double want = (up - down) / (2 * step);
                double e = std::fabs((*grad[i])[p] - want) / (1 + std::fabs(want));
                err = e >= 0 ? std::max(err, e) : INFINITY;
            }
        }

        N = 256, I = 256, H = 512, O = GATES[kind] * H, n = (size_t)N * H;
        In big = {kind, N, I, H, 1, uniform(N * I, -1, 1, 1), uniform(n, -1, 1, 2), uniform(n, -1, 1, 3), uniform(I * O, -s, s, 4),
                  uniform(H * O, -s, s, 5), Vec(O, 0.0f), Vec(O, 0.0f), uniform(n, -1, 1, 8), uniform(n, -1, 1, 9)};
        float ms[2];
        run(big, ms);
        bool good = fix[0] < 2e-6 && fix[1] < 2e-6 && err < 5e-6;
        printf("%-6s %-12.1e %-12.1e %-10.1e %-8.3f %-8.3f %s\n", NAMES[kind], fix[0], fix[1], err, ms[0], ms[1], good ? "" : "MISMATCH");
        ok &= good;
    }
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
