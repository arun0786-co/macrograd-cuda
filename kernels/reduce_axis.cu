// reductions over one axis, with macrograd's list: sum, mean, var, std, norm, logsumexp, max
// and min (which also give argmax and argmin). an array is seen as [outer][size][inner],
// where size is the axis that goes away, so every axis of every shape is one of these.
// reducing everything is outer = inner = 1.
//
// each op keeps a small state per output and says how to add a value to it and how to merge
// two of them, so one kernel can split the work any way it likes:
//   var         count, mean and the sum of squared distances from it (Chan et al., 1979).
//               subtracting the mean of the squares instead loses all digits when the mean
//               is big compared to the spread
//   logsumexp   the biggest value so far, m, and the sum of e^(x - m). when m grows to m',
//               the sum is multiplied by e^(m - m'). that takes one pass, and no exp is > 1
//   max, min    the value and its index. on ties the lower index wins, as in macrograd
//
// two kernels:
// 1. columns: a thread per output walks down the axis. neighbouring threads read
//    neighbouring values, which is what the memory likes, as long as inner is big
// 2. rows: a block per output, for inner = 1, where the axis is contiguous. each of the 256
//    threads takes every 256th value and the states are merged in shared memory, halving
//    their number each round
// reduce() takes rows for a small inner and columns otherwise. reducing one long row keeps a
// single block busy: kernels/reduction.cu has the fast version of a full sum.
//
// backward is one thread per input: dx[i] += dy[j] * slope, where j is i's output. it needs x,
// y and, for var and std, the mean, for max and min the index: the forward saves those in aux.
//
// checked against macrograd (tests/reduce_axis_macrograd.txt, from
// tests/make_reduce_axis_fixture.py) and on bigger shapes against a CPU version in double.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/reduce_axis.cu -o build/reduce_axis && ./build/reduce_axis

#include "check.h"

struct Layout {
    int outer, size, inner;
    size_t in() const { return (size_t)outer * size * inner; }
    size_t out() const { return (size_t)outer * inner; }
};

// value(), aux() read the result off a state. slope() gets x, its index k along the axis, the
// output y, aux and the size of the axis
struct Sum {
    struct State { float s; };
    __device__ static State zero() { return {0.0f}; }
    __device__ static void add(State &a, float x, int) { a.s += x; }
    __device__ static void merge(State &a, const State &b) { a.s += b.s; }
    __device__ static float value(const State &a, int) { return a.s; }
    __device__ static float aux(const State &) { return 0.0f; }
    __device__ static float slope(float, int, float, float, int) { return 1.0f; }
};

struct Mean : Sum {
    __device__ static float value(const State &a, int n) { return a.s / n; }
    __device__ static float slope(float, int, float, float, int n) { return 1.0f / n; }
};

struct Norm : Sum {
    // the length, sqrt(sum x^2). a vector of zeros gets a grad of 0
    __device__ static void add(State &a, float x, int) { a.s += x * x; }
    __device__ static float value(const State &a, int) { return sqrtf(a.s); }
    __device__ static float slope(float x, int, float y, float, int) { return y == 0.0f ? 0.0f : x / y; }
};

struct Var {
    struct State { float n, mean, m2; };
    __device__ static State zero() { return {0.0f, 0.0f, 0.0f}; }
    __device__ static void add(State &a, float x, int) {
        a.n += 1.0f;
        float d = x - a.mean;
        a.mean += d / a.n;
        a.m2 += d * (x - a.mean);
    }
    __device__ static void merge(State &a, const State &b) {
        if (b.n == 0.0f) return;
        float n = a.n + b.n, d = b.mean - a.mean;
        a.m2 += b.m2 + d * d * (a.n * b.n / n);
        a.mean += d * (b.n / n);
        a.n = n;
    }
    // divided by n, not n - 1, as in macrograd
    __device__ static float value(const State &a, int n) { return a.m2 / n; }
    __device__ static float aux(const State &a) { return a.mean; }
    __device__ static float slope(float x, int, float, float mean, int n) { return 2.0f * (x - mean) / n; }
};

struct Std : Var {
    __device__ static float value(const State &a, int n) { return sqrtf(a.m2 / n); }
    __device__ static float slope(float x, int, float y, float mean, int n) {
        return y == 0.0f ? 0.0f : (x - mean) / (n * y);
    }
};

struct LogSumExp {
    struct State { float m, s; };
    __device__ static State zero() { return {-INFINITY, 0.0f}; }
    __device__ static void add(State &a, float x, int) { merge(a, {x, 1.0f}); }
    __device__ static void merge(State &a, const State &b) {
        if (b.m == -INFINITY) return;
        if (a.m == INFINITY || b.m == INFINITY) {
            a = {INFINITY, 1.0f};
        } else if (b.m > a.m) {
            a = {b.m, b.s + a.s * expf(a.m - b.m)};
        } else {
            a.s += b.s * expf(b.m - a.m);
        }
    }
    __device__ static float value(const State &a, int) { return isinf(a.m) ? a.m : a.m + logf(a.s); }
    __device__ static float aux(const State &) { return 0.0f; }
    // the softmax. an infinite output sends nothing back, as in macrograd
    __device__ static float slope(float x, int, float y, float, int) { return isinf(y) ? 0.0f : expf(x - y); }
};

template <bool MAX>
struct Extreme {
    struct State { float v; int k; };
    __device__ static State zero() { return {0.0f, -1}; }
    __device__ static void add(State &a, float x, int k) { merge(a, {x, k}); }
    __device__ static void merge(State &a, const State &b) {
        if (b.k < 0) return;
        if (a.k < 0 || (MAX ? b.v > a.v : b.v < a.v) || (b.v == a.v && b.k < a.k)) a = b;
    }
    __device__ static float value(const State &a, int) { return a.v; }
    // the index, exact in a float up to 2^24
    __device__ static float aux(const State &a) { return (float)a.k; }
    __device__ static float slope(float, int k, float, float arg, int) { return k == (int)arg ? 1.0f : 0.0f; }
};
typedef Extreme<true> Max;
typedef Extreme<false> Min;

template <typename Op>
__global__ void reduce_columns(const float *x, float *y, float *aux, Layout l) {
    GRID_STRIDE(j, (size_t)l.outer * l.inner) {
        size_t o = j / l.inner, r = j % l.inner;
        const float *p = x + o * l.size * l.inner + r;
        auto s = Op::zero();
        for (int k = 0; k < l.size; k++) {
            Op::add(s, p[(size_t)k * l.inner], k);
        }
        y[j] = Op::value(s, l.size);
        aux[j] = Op::aux(s);
    }
}

template <typename Op>
__global__ void reduce_rows(const float *x, float *y, float *aux, Layout l) {
    __shared__ typename Op::State states[THREADS];
    size_t j = blockIdx.x;
    const float *p = x + j / l.inner * l.size * l.inner + j % l.inner;
    int t = threadIdx.x;
    auto s = Op::zero();
    for (int k = t; k < l.size; k += THREADS) {
        Op::add(s, p[(size_t)k * l.inner], k);
    }
    states[t] = s;
    // after the round with half = 128, threads 0..127 hold everything, then 0..63, ...
    for (int half = THREADS / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) {
            Op::merge(states[t], states[t + half]);
        }
    }
    if (t == 0) {
        y[j] = Op::value(states[0], l.size);
        aux[j] = Op::aux(states[0]);
    }
}

template <typename Op>
__global__ void reduce_backward(const float *x, const float *y, const float *aux, const float *dy, float *dx,
                                Layout l) {
    GRID_STRIDE(i, (size_t)l.outer * l.size * l.inner) {
        size_t r = i % l.inner, rest = i / l.inner;
        int k = rest % l.size;
        size_t j = rest / l.size * l.inner + r;
        dx[i] += dy[j] * Op::slope(x[i], k, y[j], aux[j], l.size);
    }
}

template <typename Op>
void columns(const float *x, float *y, float *aux, Layout l) {
    reduce_columns<Op><<<blocks_for(l.out()), THREADS>>>(x, y, aux, l);
}

template <typename Op>
void rows(const float *x, float *y, float *aux, Layout l) {
    reduce_rows<Op><<<l.out(), THREADS>>>(x, y, aux, l);
}

template <typename Op>
void reduce(const float *x, float *y, float *aux, Layout l) {
    if (l.inner < 8) {
        rows<Op>(x, y, aux, l);
    } else {
        columns<Op>(x, y, aux, l);
    }
}

template <typename Op>
void backward(const float *x, const float *y, const float *aux, const float *dy, float *dx, Layout l) {
    reduce_backward<Op><<<blocks_for(l.in()), THREADS>>>(x, y, aux, dy, dx, l);
}

#ifndef MACROGRAD_NO_MAIN
// one group's values in double -> its output, the slope of each value, and argmax or argmin
typedef double (*RefFn)(const Ref &v, Ref &slope, int &arg);

double ref_sum(const Ref &v, Ref &d, int &) {
    double s = 0;
    for (size_t i = 0; i < v.size(); i++) s += v[i], d[i] = 1;
    return s;
}
double ref_mean(const Ref &v, Ref &d, int &a) {
    double s = ref_sum(v, d, a);
    for (double &g : d) g /= v.size();
    return s / v.size();
}
double ref_norm(const Ref &v, Ref &d, int &) {
    double s = 0;
    for (double x : v) s += x * x;
    s = sqrt(s);
    for (size_t i = 0; i < v.size(); i++) d[i] = s == 0 ? 0 : v[i] / s;
    return s;
}
double ref_var(const Ref &v, Ref &d, int &a) {
    double m = ref_mean(v, d, a), s = 0;
    for (size_t i = 0; i < v.size(); i++) s += (v[i] - m) * (v[i] - m), d[i] = 2 * (v[i] - m) / v.size();
    return s / v.size();
}
double ref_std(const Ref &v, Ref &d, int &a) {
    double s = sqrt(ref_var(v, d, a));
    for (double &g : d) g = s == 0 ? 0 : g / (2 * s);
    return s;
}
double ref_lse(const Ref &v, Ref &d, int &) {
    double m = *std::max_element(v.begin(), v.end()), s = 0;
    if (std::isinf(m)) {
        std::fill(d.begin(), d.end(), 0.0);
        return m;
    }
    for (double x : v) s += exp(x - m);
    for (size_t i = 0; i < v.size(); i++) d[i] = exp(v[i] - m) / s;
    return m + log(s);
}
double ref_max(const Ref &v, Ref &d, int &a) {
    a = std::max_element(v.begin(), v.end()) - v.begin();  // the first one on ties
    for (size_t i = 0; i < v.size(); i++) d[i] = (int)i == a;
    return v[a];
}
double ref_min(const Ref &v, Ref &d, int &a) {
    a = std::min_element(v.begin(), v.end()) - v.begin();
    for (size_t i = 0; i < v.size(); i++) d[i] = (int)i == a;
    return v[a];
}

template <typename Op>
bool check(const Fixture &fx, const std::string &name, RefFn f, bool has_index) {
    double fixture = 0.0;
    // (2, 3, 4) over each axis, and over everything
    const Layout ls[] = {{1, 2, 12}, {2, 3, 4}, {6, 4, 1}, {1, 24, 1}};
    const char *suffix[] = {"_0", "_1", "_2", "_all"};
    for (int c = 0; c < 4; c++) {
        std::string k = name + suffix[c];
        if (name == "std" && c < 3) continue;  // macrograd's std reduces everything
        Gpu x(fx.vec(k + ".x")), dy(fx.vec(k + ".dy")), y(dy.n), aux(dy.n);
        for (auto run : {rows<Op>, columns<Op>}) {
            Gpu dx(Vec(x.n, 0.0f));
            run(x, y, aux, ls[c]);
            backward<Op>(x, y, aux, dy, dx, ls[c]);
            fixture = std::max({fixture, worst(y.get(), fx.ref(k + ".y")), worst(dx.get(), fx.ref(k + ".dx"))});
            if (has_index) fixture = std::max(fixture, worst(aux.get(), fx.ref(k + ".arg")));
        }
    }

    double err = 0.0;
    const Layout big[] = {{3, 1000, 257}, {300, 1025, 1}, {5, 1, 300}, {40, 257, 3}, {1, 100003, 1}, {2, 100, 9}};
    for (Layout l : big) {
        Vec x = uniform(l.in(), -3, 3, 1), dy = uniform(l.out(), -1, 1, 2), dx0 = uniform(l.in(), -1, 1, 3);
        if (has_index || name == "sum") {
            // ties for max and min, and for sum every partial sum is exact in float
            for (float &v : x) v = roundf(v * 8) / 8;
        }
        if (name == "norm" || name == "std" || name == "logsumexp") {
            // the first group all the same: zeros, or -inf for logsumexp
            for (int k = 0; k < l.size; k++) x[(size_t)k * l.inner] = name == "logsumexp" ? -INFINITY : 0.0f;
        }
        Ref y(l.out()), dx(dx0.begin(), dx0.end()), arg(l.out(), 0.0);
        for (size_t j = 0; j < l.out(); j++) {
            size_t base = j / l.inner * l.size * l.inner + j % l.inner;
            Ref v(l.size), d(l.size);
            for (int k = 0; k < l.size; k++) v[k] = x[base + (size_t)k * l.inner];
            int a = 0;
            y[j] = f(v, d, a);
            arg[j] = a;
            for (int k = 0; k < l.size; k++) dx[base + (size_t)k * l.inner] += dy[j] * d[k];
        }
        for (auto run : {rows<Op>, columns<Op>}) {
            Gpu gx(x), gdy(dy), gy(l.out()), gaux(l.out()), gdx(dx0);
            run(gx, gy, gaux, l);
            backward<Op>(gx, gy, gaux, gdy, gdx, l);
            err = std::max({err, worst(gy.get(), y), worst(gdx.get(), dx)});
            if (has_index) err = std::max(err, worst(gaux.get(), arg));
        }
    }

    const Layout last = {4096, 4096, 1}, first = {1, 4096, 4096};
    Gpu x(uniform(last.in(), -3, 3, 1)), y(4096), aux(4096), dy(uniform(4096, -1, 1, 2)), dx(Vec(last.in(), 0.0f));
    float t[] = {time_ms([&] { rows<Op>(x, y, aux, last); }), time_ms([&] { columns<Op>(x, y, aux, last); }, 10),
                 time_ms([&] { rows<Op>(x, y, aux, first); }, 10), time_ms([&] { columns<Op>(x, y, aux, first); }),
                 time_ms([&] { backward<Op>(x, y, aux, dy, dx, last); })};
    bool ok = fixture < 2e-6 && err < 2e-5;
    printf("%-10s %-10.1e %-9.1e %-9.3f %-9.3f %-9.3f %-9.3f %-8.3f %s\n", name.c_str(), fixture, err, t[0], t[1], t[2],
           t[3], t[4], ok ? "" : "MISMATCH");
    return ok;
}

// var of values around 10000 with a spread of 1: mean of squares minus square of mean would
// be off by whole units in float
bool check_far_from_zero() {
    Layout l = {64, 4096, 1};
    Vec x = uniform(l.in(), 9999, 10001, 1);
    Ref y(l.out());
    for (int j = 0; j < l.outer; j++) {
        Ref v(x.begin() + (size_t)j * l.size, x.begin() + (size_t)(j + 1) * l.size), d(l.size);
        int a;
        y[j] = ref_var(v, d, a);
    }
    double e = 0.0;
    for (auto run : {rows<Var>, columns<Var>}) {
        Gpu gx(x), gy(l.out()), aux(l.out());
        run(gx, gy, aux, l);
        e = std::max(e, worst(gy.get(), y));
    }
    printf("\nvar of values around 10000: err %.1e\n", e);
    return e < 1e-3;
}

int main() {
    print_gpu();
    Fixture fx("tests/reduce_axis_macrograd.txt");
    printf("times for (4096, 4096), ms: over the last axis and over the first, by rows and by columns\n");
    printf("%-10s %-10s %-9s %-9s %-9s %-9s %-9s %-8s\n", "op", "macrograd", "cpu err", "last/rows", "last/cols",
           "1st/rows", "1st/cols", "bwd");
    bool ok = true;
    ok &= check<Sum>(fx, "sum", ref_sum, false);
    ok &= check<Mean>(fx, "mean", ref_mean, false);
    ok &= check<Var>(fx, "var", ref_var, false);
    ok &= check<Std>(fx, "std", ref_std, false);
    ok &= check<Norm>(fx, "norm", ref_norm, false);
    ok &= check<LogSumExp>(fx, "logsumexp", ref_lse, false);
    ok &= check<Max>(fx, "max", ref_max, true);
    ok &= check<Min>(fx, "min", ref_min, true);
    ok &= check_far_from_zero();
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
