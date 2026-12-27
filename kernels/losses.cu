// the rest of macrograd's losses: mse, l1, huber and binary cross entropy with logits over
// single values, nll (with label smoothing) and kl_div over rows of log probabilities,
// log_softmax, which those two usually come after, cosine_similarity and accuracy.
// cross_entropy.cu has the softmax and the loss in one kernel.
//
// each loss is a mean, so forward gives every value's (or row's) part and adds them up, and
// backward is one thread per value. the sum is done in double, by blocks of a fixed size whose
// sums are added on the CPU in order, so it comes out the same every run.
//
// backward takes g, the grad of the loss itself (1 when training on it), and adds into dx.
// as in macrograd, the target gets a grad from l1 only, which is minus x's.
//
// checked against macrograd (tests/losses_macrograd.txt, from tests/make_losses_fixture.py)
// and on bigger inputs against a CPU version in double.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/losses.cu -o build/losses && ./build/losses

#include "check.h"

// ---- losses of single values, x against a target t ----

struct Mse {
    __device__ float loss(float x, float t) const { return (x - t) * (x - t); }
    __device__ float slope(float x, float t) const { return 2.0f * (x - t); }
};

struct L1 {
    __device__ float loss(float x, float t) const { return fabsf(x - t); }
    __device__ float slope(float x, float t) const { return (float)((x > t) - (x < t)); }
};

struct Huber {
    float delta;
    __device__ float loss(float x, float t) const {
        float d = fabsf(x - t);
        return d <= delta ? 0.5f * d * d : delta * (d - 0.5f * delta);
    }
    __device__ float slope(float x, float t) const { return fmaxf(-delta, fminf(delta, x - t)); }
};

struct Bce {
    // -t log(s) - (1 - t) log(1 - s) with s = sigmoid(x), written without a log of a tiny number
    __device__ float loss(float x, float t) const { return fmaxf(x, 0.0f) - x * t + log1pf(expf(-fabsf(x))); }
    __device__ float slope(float x, float t) const { return 1.0f / (1.0f + expf(-x)) - t; }
};

struct KlDiv {
    // x is log q and t is p. p = 0 adds nothing, even where log q is -inf. the mean is over rows
    __device__ float loss(float x, float t) const { return t > 0.0f ? t * (logf(t) - x) : 0.0f; }
    __device__ float slope(float, float t) const { return -t; }
};

// block b sums values b * CHUNK .. + CHUNK - 1
const int CHUNK = 65536;

__device__ double block_sum(double v, double *shared) {
    shared[threadIdx.x] = v;
    for (int half = THREADS / 2; half > 0; half /= 2) {
        __syncthreads();
        if (threadIdx.x < half) {
            shared[threadIdx.x] += shared[threadIdx.x + half];
        }
    }
    return shared[0];  // right in thread 0
}

template <typename Op>
__global__ void loss_kernel(const float *x, const float *t, double *sums, size_t n, Op op) {
    __shared__ double shared[THREADS];
    size_t first = (size_t)blockIdx.x * CHUNK, end = min(n, first + CHUNK);
    double s = 0.0;
    for (size_t i = first + threadIdx.x; i < end; i += THREADS) {
        s += op.loss(x[i], t[i]);
    }
    s = block_sum(s, shared);
    if (threadIdx.x == 0) {
        sums[blockIdx.x] = s;
    }
}

template <typename Op>
__global__ void loss_backward_kernel(const float *x, const float *t, float *dx, float scale, size_t n, Op op) {
    GRID_STRIDE(i, n) {
        dx[i] += scale * op.slope(x[i], t[i]);
    }
}

// a buffer for the blocks' sums, and their total
struct Sums {
    double *p = nullptr;
    int blocks;
    explicit Sums(size_t n) : blocks((n + CHUNK - 1) / CHUNK) { CUDA_CHECK(cudaMalloc(&p, blocks * sizeof(double))); }
    Sums(const Sums &) = delete;
    ~Sums() { cudaFree(p); }
    double total() const {
        std::vector<double> v(blocks);
        CUDA_CHECK(cudaMemcpy(v.data(), p, blocks * sizeof(double), cudaMemcpyDeviceToHost));
        double s = 0.0;
        for (double x : v) s += x;
        return s;
    }
};

// divided by count: the number of values, or of rows for KlDiv
template <typename Op>
double loss(const float *x, const float *t, size_t n, size_t count, const Sums &sums, Op op) {
    loss_kernel<<<sums.blocks, THREADS>>>(x, t, sums.p, n, op);
    return sums.total() / count;
}

template <typename Op>
void loss_backward(const float *x, const float *t, float *dx, float g, size_t n, size_t count, Op op) {
    loss_backward_kernel<<<blocks_for(n), THREADS>>>(x, t, dx, g / count, n, op);
}

// ---- rows of R x C ----

// x_j - m - log(sum of e^(x_k - m)), m the row's maximum. a block per row
__global__ void log_softmax_kernel(const float *x, float *y, int C) {
    __shared__ float shared[THREADS];
    const float *in = x + (size_t)blockIdx.x * C;
    float *out = y + (size_t)blockIdx.x * C;
    float m = -INFINITY, s = 0.0f;
    for (int j = threadIdx.x; j < C; j += THREADS) {
        m = fmaxf(m, in[j]);
    }
    shared[threadIdx.x] = m;
    for (int half = THREADS / 2; half > 0; half /= 2) {
        __syncthreads();
        if (threadIdx.x < half) shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + half]);
    }
    __syncthreads();
    m = shared[0];
    __syncthreads();
    for (int j = threadIdx.x; j < C; j += THREADS) {
        s += expf(in[j] - m);
    }
    shared[threadIdx.x] = s;
    for (int half = THREADS / 2; half > 0; half /= 2) {
        __syncthreads();
        if (threadIdx.x < half) shared[threadIdx.x] += shared[threadIdx.x + half];
    }
    __syncthreads();
    float log_sum = logf(shared[0]);
    for (int j = threadIdx.x; j < C; j += THREADS) {
        out[j] = in[j] - m - log_sum;
    }
}

// dx_j += dy_j - e^y_j * (sum of dy over the row). e^y is the softmax
__global__ void log_softmax_backward_kernel(const float *y, const float *dy, float *dx, int C) {
    __shared__ float shared[THREADS];
    size_t row = (size_t)blockIdx.x * C;
    float s = 0.0f;
    for (int j = threadIdx.x; j < C; j += THREADS) {
        s += dy[row + j];
    }
    shared[threadIdx.x] = s;
    for (int half = THREADS / 2; half > 0; half /= 2) {
        __syncthreads();
        if (threadIdx.x < half) shared[threadIdx.x] += shared[threadIdx.x + half];
    }
    __syncthreads();
    s = shared[0];
    for (int j = threadIdx.x; j < C; j += THREADS) {
        dx[row + j] += dy[row + j] - expf(y[row + j]) * s;
    }
}

void log_softmax(const float *x, float *y, int R, int C) { log_softmax_kernel<<<R, THREADS>>>(x, y, C); }
void log_softmax_backward(const float *y, const float *dy, float *dx, int R, int C) {
    log_softmax_backward_kernel<<<R, THREADS>>>(y, dy, dx, C);
}

// nll with label smoothing e: the target is 1 - e + e / C for the label and e / C for the
// others. seen as a loss of single values, -target * x, like the ones above. a target of 0 is
// skipped, since 0 * -inf is nan
__device__ float nll_target(size_t i, const int *labels, int C, float e) {
    return e / C + (labels[i / C] == (int)(i % C) ? 1.0f - e : 0.0f);
}

__global__ void nll_kernel(const float *x, const int *labels, double *sums, int C, float e, size_t n) {
    __shared__ double shared[THREADS];
    size_t first = (size_t)blockIdx.x * CHUNK, end = min(n, first + CHUNK);
    double s = 0.0;
    for (size_t i = first + threadIdx.x; i < end; i += THREADS) {
        float t = nll_target(i, labels, C, e);
        if (t != 0.0f) s -= t * x[i];
    }
    s = block_sum(s, shared);
    if (threadIdx.x == 0) {
        sums[blockIdx.x] = s;
    }
}

__global__ void nll_backward_kernel(const int *labels, float *dx, int C, float e, float scale, size_t n) {
    GRID_STRIDE(i, n) {
        dx[i] -= scale * nll_target(i, labels, C, e);
    }
}

double nll(const float *x, const int *labels, int R, int C, float e, const Sums &sums) {
    nll_kernel<<<sums.blocks, THREADS>>>(x, labels, sums.p, C, e, (size_t)R * C);
    return sums.total() / R;
}
void nll_backward(const int *labels, float *dx, float g, int R, int C, float e) {
    size_t n = (size_t)R * C;
    nll_backward_kernel<<<blocks_for(n), THREADS>>>(labels, dx, C, e, g / R, n);
}

// a . b / sqrt(max(|a|^2 |b|^2, eps^2)) per row, a thread per row. keeps the three sums
__global__ void cosine_kernel(const float *a, const float *b, float *y, float *ab, float *aa, float *bb, int R, int C,
                              float eps) {
    GRID_STRIDE(r, (size_t)R) {
        float s = 0.0f, sa = 0.0f, sb = 0.0f;
        for (size_t p = r * C; p < (r + 1) * C; p++) {
            s += a[p] * b[p];
            sa += a[p] * a[p];
            sb += b[p] * b[p];
        }
        ab[r] = s;
        aa[r] = sa;
        bb[r] = sb;
        y[r] = s / sqrtf(fmaxf(sa * sb, eps * eps));
    }
}

// dy/da = (b - a * ab / aa) / (|a| |b|), and where eps took over the lengths count as constant
__global__ void cosine_backward_kernel(const float *a, const float *b, const float *ab, const float *aa,
                                       const float *bb, const float *dy, float *da, float *db, int C, float eps, size_t n) {
    GRID_STRIDE(p, n) {
        size_t r = p / C;
        float l2 = aa[r] * bb[r], g = dy[r] / sqrtf(fmaxf(l2, eps * eps));
        bool lengths = l2 >= eps * eps;
        da[p] += g * (b[p] - (lengths ? a[p] * (ab[r] / aa[r]) : 0.0f));
        db[p] += g * (a[p] - (lengths ? b[p] * (ab[r] / bb[r]) : 0.0f));
    }
}

// how many rows have their highest score (the first one on ties) at the label
__global__ void accuracy_kernel(const float *x, const int *labels, int *correct, int R, int C) {
    GRID_STRIDE(r, (size_t)R) {
        const float *row = x + r * C;
        int best = 0;
        for (int j = 1; j < C; j++) {
            if (row[j] > row[best]) best = j;
        }
        if (best == labels[r]) atomicAdd(correct, 1);
    }
}

double accuracy(const float *x, const int *labels, int R, int C) {
    int *correct, count = 0;
    CUDA_CHECK(cudaMalloc(&correct, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(correct, &count, sizeof(int), cudaMemcpyHostToDevice));
    accuracy_kernel<<<blocks_for(R), THREADS>>>(x, labels, correct, R, C);
    CUDA_CHECK(cudaMemcpy(&count, correct, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(correct));
    return (double)count / R;
}

#ifndef MACROGRAD_NO_MAIN
int *to_gpu(const std::vector<int> &v) {
    int *p;
    CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice));
    return p;
}

double off(double got, double want) { return std::fabs(got - want) / (1 + std::fabs(want)); }

bool all_ok = true;
void report(const char *name, double f, double e, float fms, float bms) {
    bool ok = f < 2e-6 && e < 2e-6;
    printf("%-18s %-10.1e %-9.1e %-8.3f %-8.3f %s\n", name, f, e, fms, bms, ok ? "" : "MISMATCH");
    all_ok &= ok;
}

const float DELTA = 0.75f;

// f gives the loss of one value and its slope, in double
template <typename Op, typename F>
void check(const Fixture &fx, const std::string &name, Op op, F f) {
    size_t rows_of = name == "kl_div" ? 6 : 1;  // the mean is over rows there
    double fix;
    {
        Gpu x(fx.vec(name + ".x")), t(fx.vec(name + ".t")), dx(Vec(x.n, 0.0f));
        Sums sums(x.n);
        double l = loss(x, t, x.n, x.n / rows_of, sums, op);
        loss_backward(x, t, dx, fx.vec(name + ".dy")[0], x.n, x.n / rows_of, op);
        fix = std::max(off(l, fx.ref(name + ".y")[0]), worst(dx.get(), fx.ref(name + ".dx")));
    }
    size_t n = 3000000, count = n / rows_of;
    Vec x = uniform(n, -6, 6, 1), t = uniform(n, 0, 1, 2), dx0 = uniform(n, -1, 1, 3);
    x[0] = 200, x[1] = -200, x[2] = t[2], t[3] = 0, x[3] = name == "kl_div" ? -INFINITY : 0.0f;
    float g = 3e5f;  // big, so the grads aren't lost next to dx0
    double total = 0.0;
    Ref dx(n);
    for (size_t i = 0; i < n; i++) {
        double slope;
        total += f(x[i], t[i], slope);
        dx[i] = dx0[i] + (double)g / count * slope;
    }
    Gpu gx(x), gt(t), gdx(dx0);
    Sums sums(n);
    double l = loss(gx, gt, n, count, sums, op);
    loss_backward(gx, gt, gdx, g, n, count, op);
    double e = std::max(off(l, total / count), worst(gdx.get(), dx));
    report(name.c_str(), fix, e, time_ms([&] { loss_kernel<<<sums.blocks, THREADS>>>(gx, gt, sums.p, n, op); }),
           time_ms([&] { loss_backward(gx, gt, gdx, g, n, count, op); }));
}

int main() {
    print_gpu();
    Fixture fx("tests/losses_macrograd.txt");
    printf("times for 3M values, ms\n%-18s %-10s %-9s %-8s %-8s\n", "loss", "macrograd", "cpu err", "fwd", "bwd");
    check(fx, "mse", Mse{}, [](double x, double t, double &s) { s = 2 * (x - t); return (x - t) * (x - t); });
    check(fx, "l1", L1{}, [](double x, double t, double &s) { s = x > t ? 1 : x < t ? -1 : 0; return std::fabs(x - t); });
    check(fx, "huber", Huber{DELTA}, [](double x, double t, double &s) {
        double d = x - t;
        s = d > DELTA ? DELTA : d < -DELTA ? -DELTA : d;
        return std::fabs(d) <= DELTA ? d * d / 2 : DELTA * (std::fabs(d) - DELTA / 2);
    });
    check(fx, "bce", Bce{}, [](double x, double t, double &s) {
        s = 1 / (1 + exp(-x)) - t;
        return std::max(x, 0.0) - x * t + log1p(exp(-std::fabs(x)));
    });
    check(fx, "kl_div", KlDiv{}, [](double x, double t, double &s) { s = -t; return t > 0 ? t * (log(t) - x) : 0.0; });

    // rows. big: 3000 x 1000
    const int r = 5, c = 6, R = 3000, C = 1000;
    size_t n = (size_t)R * C;
    Vec x = uniform(n, -9, 9, 1), dy = uniform(n, -1, 1, 2), dx0 = uniform(n, -1, 1, 3);
    for (int j = 0; j < C; j++) x[j] *= 50;  // a row with huge scores
    std::vector<int> labels(R);
    std::mt19937 rng(4);
    for (int &v : labels) v = rng() % C;
    labels[1] = 0, labels[2] = C - 1;
    Ref y(n);
    {
        Gpu sx(fx.vec("log_softmax.x")), sdy(fx.vec("log_softmax.dy")), sy(sx.n), sdx(Vec(sx.n, 0.0f));
        log_softmax(sx, sy, r, c);
        log_softmax_backward(sy, sdy, sdx, r, c);
        double f = std::max(worst(sy.get(), fx.ref("log_softmax.y")), worst(sdx.get(), fx.ref("log_softmax.dx")));
        Ref dx(dx0.begin(), dx0.end());
        for (int i = 0; i < R; i++) {
            size_t p = (size_t)i * C;
            double m = *std::max_element(&x[p], &x[p] + C), s = 0, g = 0;
            for (int j = 0; j < C; j++) s += exp(x[p + j] - m), g += dy[p + j];
            for (int j = 0; j < C; j++) {
                y[p + j] = x[p + j] - m - log(s);
                dx[p + j] += dy[p + j] - exp(y[p + j]) * g;
            }
        }
        Gpu gx(x), gdy(dy), gy(n), gdx(dx0);
        log_softmax(gx, gy, R, C);
        log_softmax_backward(gy, gdy, gdx, R, C);
        double e = std::max(worst(gy.get(), y), worst(gdx.get(), dx));  // before the timing adds more into dx
        report("log_softmax", f, e, time_ms([&] { log_softmax(gx, gy, R, C); }),
               time_ms([&] { log_softmax_backward(gy, gdy, gdx, R, C); }));
    }
    std::vector<int> small_labels(fx.ref("labels").begin(), fx.ref("labels").end());
    int *gl = to_gpu(labels), *sl = to_gpu(small_labels);
    for (bool smooth : {false, true}) {
        std::string k = smooth ? "nll_smooth" : "nll";
        float e = smooth ? 0.1f : 0.0f, g = 3e3f;
        Gpu sx(fx.vec(k + ".x")), sdx(Vec(sx.n, 0.0f));
        Sums ss(sx.n), sums(n);
        double l = nll(sx, sl, r, c, e, ss);
        nll_backward(sl, sdx, fx.vec(k + ".dy")[0], r, c, e);
        double f = std::max(off(l, fx.ref(k + ".y")[0]), worst(sdx.get(), fx.ref(k + ".dx")));
        Vec v(x);
        if (!smooth) v[(size_t)5 * C + (labels[5] + 1) % C] = -INFINITY;  // not the label, so it doesn't count
        double total = 0.0;
        Ref dx(dx0.begin(), dx0.end());
        for (size_t i = 0; i < n; i++) {
            double t = (smooth ? (double)e / C : 0.0) + (labels[i / C] == (int)(i % C) ? 1 - (double)e : 0.0);
            if (t > 0) total -= t * v[i];
            dx[i] -= (double)g / R * t;
        }
        Gpu gx(v), gdx(dx0);
        l = nll(gx, gl, R, C, e, sums);
        nll_backward(gl, gdx, g, R, C, e);
        double err = std::max(off(l, total / R), worst(gdx.get(), dx));
        report(k.c_str(), f, err,
               time_ms([&] { nll_kernel<<<sums.blocks, THREADS>>>(gx, gl, sums.p, C, e, n); }),
               time_ms([&] { nll_backward(gl, gdx, g, R, C, e); }));
    }
    {
        const float eps = 1e-8f;
        auto run = [&](const Vec &a, const Vec &b, const Vec &g, int R, int C, const Ref &y, const Ref &da, const Ref &db, float *ms) {
            Gpu ga(a), gb(b), gy((size_t)R), ab((size_t)R), aa((size_t)R), bb((size_t)R), gdy(g), gda(ones(a.size())), gdb(ones(a.size()));
            auto fwd = [&] { cosine_kernel<<<blocks_for(R), THREADS>>>(ga, gb, gy, ab, aa, bb, R, C, eps); };
            auto bwd = [&] { cosine_backward_kernel<<<blocks_for(a.size()), THREADS>>>(ga, gb, ab, aa, bb, gdy, gda, gdb, C, eps, a.size()); };
            fwd();
            bwd();
            double e = std::max({worst(gy.get(), y), worst(minus_one(gda.get()), da), worst(minus_one(gdb.get()), db)});
            if (ms) ms[0] = time_ms(fwd), ms[1] = time_ms(bwd);
            return e;
        };
        std::string k = "cosine";
        double f = run(fx.vec(k + ".a"), fx.vec(k + ".b"), fx.vec(k + ".dy"), r, c, fx.ref(k + ".y"), fx.ref(k + ".da"), fx.ref(k + ".db"), nullptr);
        Vec a = uniform(n, -1, 1, 5), b = uniform(n, -1, 1, 6), g = uniform(R, -1, 1, 7);
        std::fill(a.begin(), a.begin() + C, 0.0f);  // a zero vector: 0, and no nan in the grads
        g[0] = 1e-8f;                               // its grad is b / eps
        Ref cy(R), da(n), db(n);
        for (int i = 0; i < R; i++) {
            double s = 0, sa = 0, sb = 0;
            size_t p = (size_t)i * C;
            for (int j = 0; j < C; j++) s += (double)a[p + j] * b[p + j], sa += (double)a[p + j] * a[p + j], sb += (double)b[p + j] * b[p + j];
            double len = std::max(sqrt(sa * sb), (double)eps);
            cy[i] = s / len;
            for (int j = 0; j < C; j++) {
                da[p + j] = g[i] * (b[p + j] / len - (sa > 0 ? cy[i] * a[p + j] / sa : 0.0));
                db[p + j] = g[i] * (a[p + j] / len - (sa > 0 ? cy[i] * b[p + j] / sb : 0.0));
            }
        }
        float ms[2];
        double e = run(a, b, g, R, C, cy, da, db, ms);
        report("cosine_similarity", f, e, ms[0], ms[1]);
    }
    {
        Gpu sx(fx.vec("accuracy.x"));
        double f = off(accuracy(sx, sl, r, c), fx.ref("accuracy.y")[0]);
        // every third row gets its best score at the label, with a tie after it that must lose
        int right = 0;
        for (int i = 0; i < R; i++) {
            size_t p = (size_t)i * C;
            if (i % 3 == 0) {
                x[p + labels[i]] = 1000;
                x[p + C - 1] = 1000;
            }
            right += std::max_element(&x[p], &x[p] + C) - &x[p] == labels[i];
        }
        Gpu gx(x);
        report("accuracy", f, off(accuracy(gx, gl, R, C), (double)right / R), 0, 0);
    }
    CUDA_CHECK(cudaFree(gl));
    CUDA_CHECK(cudaFree(sl));
    printf("%s\n", all_ok ? "all match" : "MISMATCH");
    return all_ok ? 0 : 1;
}
#endif
