// batch norm on (N, C) and group norm on (N, C, L), with L the positions of a channel (H * W
// for images), as in macrograd's nn.py. both do the same thing to different sets of values:
//   m = mean of the set, v = mean of (x - m)^2, r = 1 / sqrt(v + eps)
//   z = (x - m) * r,   y = z * gamma[c] + beta[c]
// batch norm's sets are the columns, group norm's are the L * C / G values of one example's
// group of channels, which sit next to each other in memory.
//
// backward, with g = dy * gamma[c] and means over the set:
//   dx += r * (g - mean(g) - z * mean(g * z))
//   dgamma[c] += sum of dy * z,   dbeta[c] += sum of dy
// mean(g) is there because x moves the mean, mean(g * z) because it moves the variance.
//
// batch norm: one thread per column walks down the rows three times (mean, variance, write),
// and neighbouring threads read neighbouring columns. training also moves the running mean
// and variance, the variance with n - 1, and eval mode uses those instead of the batch's.
// group norm: one block per group, whose threads share the set out between them and add up
// their parts in shared memory. dgamma and dbeta then need a sum over the examples, one
// thread-block per channel.
//
// checked against macrograd (tests/batch_group_norm_macrograd.txt, from
// tests/make_batch_group_norm_fixture.py) and on bigger shapes against a CPU version in double.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/batch_group_norm.cu -o build/batch_group_norm && ./build/batch_group_norm

#include "check.h"

const float EPS = 1e-5f;

// ---- batch norm ----

// keeps z and r for backward
__global__ void batch_norm_forward(const float *x, const float *gamma, const float *beta, float *running_mean,
                                   float *running_var, float *y, float *z, float *r, int N, int C, float momentum) {
    GRID_STRIDE(c, (size_t)C) {
        // the distance from the first value, so a big common offset doesn't eat the digits
        float x0 = x[c], s = 0.0f, s2 = 0.0f;
        for (int i = 0; i < N; i++) {
            s += x[(size_t)i * C + c] - x0;
        }
        float m = s / N;  // minus x0
        for (int i = 0; i < N; i++) {
            float d = x[(size_t)i * C + c] - x0 - m;
            s2 += d * d;
        }
        float v = s2 / N, inv = 1.0f / sqrtf(v + EPS);
        running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * (x0 + m);
        running_var[c] = (1.0f - momentum) * running_var[c] + momentum * (s2 / (N - 1));
        r[c] = inv;
        for (int i = 0; i < N; i++) {
            size_t p = (size_t)i * C + c;
            float t = (x[p] - x0 - m) * inv;
            z[p] = t;
            y[p] = t * gamma[c] + beta[c];
        }
    }
}

__global__ void batch_norm_backward(const float *dy, const float *z, const float *r, const float *gamma, float *dx,
                                    float *dgamma, float *dbeta, int N, int C) {
    GRID_STRIDE(c, (size_t)C) {
        float s = 0.0f, sz = 0.0f;
        for (int i = 0; i < N; i++) {
            size_t p = (size_t)i * C + c;
            s += dy[p];
            sz += dy[p] * z[p];
        }
        dbeta[c] += s;
        dgamma[c] += sz;
        // gamma is the same for the whole column, so it comes out of the means
        float k = r[c] * gamma[c], mean = s / N, mean_z = sz / N;
        for (int i = 0; i < N; i++) {
            size_t p = (size_t)i * C + c;
            dx[p] += k * (dy[p] - mean - z[p] * mean_z);
        }
    }
}

__global__ void batch_norm_eval(const float *x, const float *gamma, const float *beta, const float *running_mean,
                                const float *running_var, float *y, float *z, int C, size_t n) {
    GRID_STRIDE(p, n) {
        int c = p % C;
        z[p] = (x[p] - running_mean[c]) / sqrtf(running_var[c] + EPS);
        y[p] = z[p] * gamma[c] + beta[c];
    }
}

// the running stats are constants here, so x's grad is just scaled
__global__ void batch_norm_eval_dx(const float *dy, const float *gamma, const float *running_var, float *dx, int C,
                                   size_t n) {
    GRID_STRIDE(p, n) {
        int c = p % C;
        dx[p] += dy[p] * gamma[c] / sqrtf(running_var[c] + EPS);
    }
}

// ---- group norm ----

// adds up one value per thread over the block. every thread gets the total
__device__ float block_sum(float v, float *shared) {
    __syncthreads();
    shared[threadIdx.x] = v;
    for (int half = THREADS / 2; half > 0; half /= 2) {
        __syncthreads();
        if (threadIdx.x < half) {
            shared[threadIdx.x] += shared[threadIdx.x + half];
        }
    }
    __syncthreads();
    return shared[0];
}

// S = L * C / G values per group. keeps z and r, one per group
__global__ void group_norm_forward(const float *x, const float *gamma, const float *beta, float *y, float *z, float *r,
                                   int C, int G, int L) {
    __shared__ float shared[THREADS];
    size_t set = blockIdx.x;
    int S = C / G * L, first = set % G * (C / G);  // the group's first channel
    const float *in = x + set * S;
    float x0 = in[0], s = 0.0f;
    for (int i = threadIdx.x; i < S; i += THREADS) {
        s += in[i] - x0;
    }
    float m = block_sum(s, shared) / S;
    s = 0.0f;
    for (int i = threadIdx.x; i < S; i += THREADS) {
        float d = in[i] - x0 - m;
        s += d * d;
    }
    float inv = 1.0f / sqrtf(block_sum(s, shared) / S + EPS);
    for (int i = threadIdx.x; i < S; i += THREADS) {
        float t = (in[i] - x0 - m) * inv;
        int c = first + i / L;
        z[set * S + i] = t;
        y[set * S + i] = t * gamma[c] + beta[c];
    }
    if (threadIdx.x == 0) {
        r[set] = inv;
    }
}

__global__ void group_norm_backward(const float *dy, const float *z, const float *r, const float *gamma, float *dx,
                                    int C, int G, int L) {
    __shared__ float shared[THREADS];
    size_t set = blockIdx.x;
    int S = C / G * L, first = set % G * (C / G);
    const float *g = dy + set * S, *t = z + set * S;
    float s = 0.0f, sz = 0.0f;
    for (int i = threadIdx.x; i < S; i += THREADS) {
        float v = g[i] * gamma[first + i / L];
        s += v;
        sz += v * t[i];
    }
    float mean = block_sum(s, shared) / S, mean_z = block_sum(sz, shared) / S;
    for (int i = threadIdx.x; i < S; i += THREADS) {
        dx[set * S + i] += r[set] * (g[i] * gamma[first + i / L] - mean - t[i] * mean_z);
    }
}

// dgamma and dbeta of channel blockIdx.x, over its N * L values
__global__ void channel_grads(const float *dy, const float *z, float *dgamma, float *dbeta, int N, int C, int L) {
    __shared__ float shared[THREADS];
    int c = blockIdx.x;
    float s = 0.0f, sz = 0.0f;
    for (size_t i = threadIdx.x; i < (size_t)N * L; i += THREADS) {
        size_t p = (i / L * C + c) * L + i % L;
        s += dy[p];
        sz += dy[p] * z[p];
    }
    s = block_sum(s, shared);
    sz = block_sum(sz, shared);
    if (threadIdx.x == 0) {
        dbeta[c] += s;
        dgamma[c] += sz;
    }
}

struct GroupNorm {
    int N, C, G, L;
    size_t n() const { return (size_t)N * C * L; }
    void forward(const float *x, const float *gamma, const float *beta, float *y, float *z, float *r) const {
        group_norm_forward<<<N * G, THREADS>>>(x, gamma, beta, y, z, r, C, G, L);
    }
    void backward(const float *dy, const float *z, const float *r, const float *gamma, float *dx, float *dgamma,
                  float *dbeta) const {
        group_norm_backward<<<N * G, THREADS>>>(dy, z, r, gamma, dx, C, G, L);
        channel_grads<<<C, THREADS>>>(dy, z, dgamma, dbeta, N, C, L);
    }
};

struct BatchNorm {
    int N, C;
    float momentum;
    size_t n() const { return (size_t)N * C; }
    void forward(const float *x, const float *gamma, const float *beta, float *mean, float *var, float *y, float *z,
                 float *r) const {
        batch_norm_forward<<<blocks_for(C), THREADS>>>(x, gamma, beta, mean, var, y, z, r, N, C, momentum);
    }
    void backward(const float *dy, const float *z, const float *r, const float *gamma, float *dx, float *dgamma,
                  float *dbeta) const {
        batch_norm_backward<<<blocks_for(C), THREADS>>>(dy, z, r, gamma, dx, dgamma, dbeta, N, C);
    }
    void eval(const float *x, const float *gamma, const float *beta, const float *mean, const float *var, float *y,
              float *z) const {
        batch_norm_eval<<<blocks_for(n()), THREADS>>>(x, gamma, beta, mean, var, y, z, C, n());
    }
    void eval_backward(const float *dy, const float *z, const float *gamma, const float *var, float *dx, float *dgamma,
                       float *dbeta) const {
        batch_norm_eval_dx<<<blocks_for(n()), THREADS>>>(dy, gamma, var, dx, C, n());
        channel_grads<<<C, THREADS>>>(dy, z, dgamma, dbeta, N, C, 1);
    }
};

#ifndef MACROGRAD_NO_MAIN
struct Want { Ref y, dx, dgamma, dbeta; };
struct Inputs { Vec x, dy, gamma, beta; };

// normalizes the values listed by at(0) .. at(S - 1) in double, forward and backward
template <typename At, typename Channel>
void ref_set(const Inputs &in, Want &w, int S, At at, Channel channel, double *mean, double *var) {
    double m = 0, v = 0, mg = 0, mgz = 0;
    for (int i = 0; i < S; i++) m += in.x[at(i)];
    m /= S;
    for (int i = 0; i < S; i++) v += (in.x[at(i)] - m) * (in.x[at(i)] - m);
    v /= S;
    double r = 1 / sqrt(v + EPS);
    for (int i = 0; i < S; i++) {
        size_t p = at(i);
        int c = channel(i);
        double z = (in.x[p] - m) * r, g = (double)in.dy[p] * in.gamma[c];
        w.y[p] = z * in.gamma[c] + in.beta[c];
        w.dgamma[c] += in.dy[p] * z;
        w.dbeta[c] += in.dy[p];
        mg += g / S;
        mgz += g * z / S;
    }
    for (int i = 0; i < S; i++) {
        size_t p = at(i);
        w.dx[p] += r * ((double)in.dy[p] * in.gamma[channel(i)] - mg - (in.x[p] - m) * r * mgz);
    }
    *mean = m;
    *var = v;
}

double run_batch(const Inputs &in, BatchNorm b, const Want &w, const Ref &mean, const Ref &var, bool eval, const Vec &mean0, const Vec &var0) {
    Gpu x(in.x), dy(in.dy), gamma(in.gamma), beta(in.beta), y(b.n()), z(b.n()), r((size_t)b.C), dx(ones(b.n()));
    Gpu dg(ones(b.C)), db(ones(b.C)), rm(mean0), rv(var0);
    if (eval) {
        b.eval(x, gamma, beta, rm, rv, y, z);
        b.eval_backward(dy, z, gamma, rv, dx, dg, db);
    } else {
        b.forward(x, gamma, beta, rm, rv, y, z, r);
        b.backward(dy, z, r, gamma, dx, dg, db);
    }
    return std::max({worst(y.get(), w.y), worst(minus_one(dx.get()), w.dx), worst(minus_one(dg.get()), w.dgamma),
                     worst(minus_one(db.get()), w.dbeta),
                     worst(rm.get(), mean), worst(rv.get(), var)});
}

double run_group(const Inputs &in, GroupNorm g, const Want &w) {
    Gpu x(in.x), dy(in.dy), gamma(in.gamma), beta(in.beta), y(g.n()), z(g.n()), r((size_t)g.N * g.G), dx(ones(g.n()));
    Gpu dg(ones(g.C)), db(ones(g.C));
    g.forward(x, gamma, beta, y, z, r);
    g.backward(dy, z, r, gamma, dx, dg, db);
    return std::max({worst(y.get(), w.y), worst(minus_one(dx.get()), w.dx), worst(minus_one(dg.get()), w.dgamma),
                     worst(minus_one(db.get()), w.dbeta)});
}

int main() {
    print_gpu();
    Fixture fx("tests/batch_group_norm_macrograd.txt");
    bool ok = true;
    auto report = [&](const std::string &name, double e, double tol) {
        printf("%-34s %.1e %s\n", name.c_str(), e, e < tol ? "" : "MISMATCH");
        ok &= e < tol;
    };
    auto inputs = [&](const std::string &k) { return Inputs{fx.vec(k + ".x"), fx.vec(k + ".dy"), fx.vec(k + ".gamma"), fx.vec(k + ".beta")}; };
    auto want = [&](const std::string &k) { return Want{fx.ref(k + ".y"), fx.ref(k + ".dx"), fx.ref(k + ".dgamma"), fx.ref(k + ".dbeta")}; };

    BatchNorm small = {6, 5, 0.1f};
    // a training step, then eval with the running stats that step left
    report("batch norm, macrograd", run_batch(inputs("batch"), small, want("batch"), fx.ref("batch.mean"), fx.ref("batch.var"),
                                              false, Vec(5, 0.0f), Vec(5, 1.0f)), 2e-6);
    report("batch norm eval, macrograd", run_batch(inputs("eval"), small, want("eval"), fx.ref("batch.mean"), fx.ref("batch.var"),
                                                   true, fx.vec("batch.mean"), fx.vec("batch.var")), 2e-6);
    for (int G : {1, 2, 4}) {
        std::string k = "group" + std::to_string(G);
        report("group norm G " + std::to_string(G) + ", macrograd", run_group(inputs(k), {3, 4, G, 6}, want(k)), 2e-6);
    }

    const BatchNorm bs[] = {{257, 1000, 0.1f}, {2, 3, 0.3f}, {1000, 1, 0.1f}};
    for (BatchNorm b : bs) {
        // far from 0, where a sum of squares would lose the variance
        Inputs in = {uniform(b.n(), 99, 101, 1), uniform(b.n(), -1, 1, 2), uniform(b.C, 0.5f, 2, 3), uniform(b.C, -1, 1, 4)};
        Want w = {Ref(b.n()), Ref(b.n()), Ref(b.C), Ref(b.C)};
        Ref mean(b.C), var(b.C);
        for (int c = 0; c < b.C; c++) {
            double m, v;
            ref_set(in, w, b.N, [&](int i) { return (size_t)i * b.C + c; }, [&](int) { return c; }, &m, &v);
            mean[c] = (1 - (double)b.momentum) * 0.5 + b.momentum * m;
            var[c] = (1 - (double)b.momentum) * 2.0 + b.momentum * v * b.N / (b.N - 1);
        }
        report("batch norm (" + std::to_string(b.N) + ", " + std::to_string(b.C) + "), cpu",
               run_batch(in, b, w, mean, var, false, Vec(b.C, 0.5f), Vec(b.C, 2.0f)), 2e-5);
    }
    const GroupNorm gs[] = {{33, 64, 8, 100}, {5, 6, 6, 1000}, {5, 6, 1, 3}, {2, 32, 2, 1}};
    for (GroupNorm g : gs) {
        Inputs in = {uniform(g.n(), 99, 101, 1), uniform(g.n(), -1, 1, 2), uniform(g.C, 0.5f, 2, 3), uniform(g.C, -1, 1, 4)};
        Want w = {Ref(g.n()), Ref(g.n()), Ref(g.C), Ref(g.C)};
        int S = g.C / g.G * g.L;
        for (int s = 0; s < g.N * g.G; s++) {
            double m, v;
            ref_set(in, w, S, [&](int i) { return (size_t)s * S + i; }, [&](int i) { return s % g.G * (g.C / g.G) + i / g.L; }, &m, &v);
        }
        report("group norm (" + std::to_string(g.N) + ", " + std::to_string(g.C) + ", " + std::to_string(g.L) + ") G " + std::to_string(g.G) + ", cpu",
               run_group(in, g, w), 2e-5);
    }

    {
        BatchNorm b = {4096, 4096, 0.1f};
        GroupNorm g = {64, 64, 8, 4096};
        size_t n = b.n();
        Gpu x(uniform(n, -1, 1, 1)), dy(uniform(n, -1, 1, 2)), y(n), z(n), dx(Vec(n, 0.0f));
        Gpu gamma(Vec(4096, 1.0f)), beta(Vec(4096, 0.0f)), a(Vec(4096, 0.0f)), c(Vec(4096, 0.0f)), r(Vec(4096, 0.0f));
        printf("\n%-34s fwd %.3f ms, bwd %.3f ms\n", "batch norm (4096, 4096)", time_ms([&] { b.forward(x, gamma, beta, a, c, y, z, r); }, 20),
               time_ms([&] { b.backward(dy, z, r, gamma, dx, a, c); }, 20));
        printf("%-34s fwd %.3f ms, bwd %.3f ms\n", "group norm (64, 64, 64, 64) G 8", time_ms([&] { g.forward(x, gamma, beta, y, z, r); }, 20),
               time_ms([&] { g.backward(dy, z, r, gamma, dx, a, c); }, 20));
    }
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
