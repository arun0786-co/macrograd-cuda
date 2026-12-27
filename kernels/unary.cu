// the rest of macrograd's one-input ops, one thread per value like elementwise.cu:
// exp, log, sin, cos, abs, pow, leaky_relu, elu, softplus and clamp.
//   forward:  y[i] = f(x[i])
//   backward: dx[i] += dy[i] * f'(x[i], y[i])
// some of them have settings (pow's exponent, elu's alpha, clamp's bounds), so an op here is
// a small struct that is passed to the kernel by value, settings included. backward gets both
// x and y, and each slope uses whichever makes it cheaper. the compiler drops the load of the
// one a slope doesn't use.
//
// checked against macrograd (tests/unary_macrograd.txt, from tests/make_unary_fixture.py)
// and on 2^24 values against a CPU version in double, whose slopes are checked against
// finite differences.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/unary.cu -o build/unary && ./build/unary

#include "check.h"

struct Exp {
    __device__ float forward(float x) const { return expf(x); }
    __device__ float slope(float, float y) const { return y; }
};

struct Log {
    __device__ float forward(float x) const { return logf(x); }
    __device__ float slope(float x, float) const { return 1.0f / x; }
};

struct Sin {
    __device__ float forward(float x) const { return sinf(x); }
    __device__ float slope(float x, float) const { return cosf(x); }
};

struct Cos {
    __device__ float forward(float x) const { return cosf(x); }
    __device__ float slope(float x, float) const { return -sinf(x); }
};

struct Abs {
    // slope 0 at exactly 0, as in macrograd
    __device__ float forward(float x) const { return fabsf(x); }
    __device__ float slope(float x, float) const { return (float)((x > 0.0f) - (x < 0.0f)); }
};

struct Pow {
    float e;
    __device__ float forward(float x) const { return powf(x, e); }
    // not e * y / x, which is 0 / 0 at x = 0
    __device__ float slope(float x, float) const { return e * powf(x, e - 1.0f); }
};

struct LeakyRelu {
    float alpha;
    __device__ float forward(float x) const { return x > 0.0f ? x : alpha * x; }
    __device__ float slope(float x, float) const { return x > 0.0f ? 1.0f : alpha; }
};

struct Elu {
    // expm1f(x) is e^x - 1 without losing the digits of a small x to the 1
    float alpha;
    __device__ float forward(float x) const { return x > 0.0f ? x : alpha * expm1f(x); }
    __device__ float slope(float x, float) const { return x > 0.0f ? 1.0f : alpha * expf(x); }
};

struct Softplus {
    // log(1 + e^x) as max(x, 0) + log(1 + e^-|x|), where the exp can't overflow
    __device__ float forward(float x) const { return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))); }
    __device__ float slope(float x, float) const { return 1.0f / (1.0f + expf(-x)); }
};

struct Clamp {
    // a value exactly on a bound counts as inside and keeps its grad. no bound is +-INFINITY
    float lo, hi;
    __device__ float forward(float x) const { return x < lo ? lo : x > hi ? hi : x; }
    __device__ float slope(float x, float) const { return x >= lo && x <= hi ? 1.0f : 0.0f; }
};

template <typename Op>
__global__ void unary_forward(const float *x, float *y, size_t n, Op op) {
    GRID_STRIDE(i, n) {
        y[i] = op.forward(x[i]);
    }
}

template <typename Op>
__global__ void unary_backward(const float *x, const float *y, const float *dy, float *dx, size_t n, Op op) {
    GRID_STRIDE(i, n) {
        dx[i] += dy[i] * op.slope(x[i], y[i]);
    }
}

template <typename Op>
void forward(const float *x, float *y, size_t n, Op op) {
    unary_forward<<<blocks_for(n), THREADS>>>(x, y, n, op);
}

template <typename Op>
void backward(const float *x, const float *y, const float *dy, float *dx, size_t n, Op op) {
    unary_backward<<<blocks_for(n), THREADS>>>(x, y, dy, dx, n, op);
}

#ifndef MACROGRAD_NO_MAIN
// f and its slope in double, from the formulas. kinks lists where f has no slope
struct Case {
    double (*f)(double), (*slope)(double);
    float low, high;
    std::vector<float> special;
};

const double ALPHA = 0.7, LO = -0.5, HI = 1.25;

template <typename Op>
bool check(const Fixture &fx, const std::string &name, Op op, const Case &c) {
    // macrograd's numbers
    Vec x = fx.vec(name + ".x"), dy = fx.vec(name + ".dy");
    double fixture = 0.0;
    {
        Gpu gx(x), gy(x.size()), gdy(dy), gdx(Vec(x.size(), 0.0f));
        forward(gx, gy, x.size(), op);
        backward(gx, gy, gdy, gdx, x.size(), op);
        fixture = std::max(worst(gy.get(), fx.ref(name + ".y")), worst(gdx.get(), fx.ref(name + ".dx")));
    }

    // the CPU version's slopes against central differences
    bool fd = true;
    for (int i = 1; i < 400; i++) {
        double h = 1e-5, v = c.low + (c.high - c.low) * (i + 0.37) / 400.4;
        fd &= std::fabs((c.f(v + h) - c.f(v - h)) / (2 * h) - c.slope(v)) < 1e-5 * (1 + std::fabs(c.slope(v)));
    }

    // many values, not a multiple of the block size, dx starting from something
    size_t n = (1 << 24) + 7;
    x = uniform(n, c.low, c.high, 1);
    std::copy(c.special.begin(), c.special.end(), x.begin());
    dy = uniform(n, -1, 1, 2);
    Vec dx0 = uniform(n, -1, 1, 3);
    Gpu gx(x), gy(n), gdy(dy), gdx(dx0);
    forward(gx, gy, n, op);
    backward(gx, gy, gdy, gdx, n, op);
    Ref y(n), dx(n);
    for (size_t i = 0; i < n; i++) {
        y[i] = c.f(x[i]);
        dx[i] = dx0[i] + (double)dy[i] * c.slope(x[i]);
    }
    double fwd = worst(gy.get(), y), bwd = worst(gdx.get(), dx);
    float fms = time_ms([&] { forward(gx, gy, n, op); });
    float bms = time_ms([&] { backward(gx, gy, gdy, gdx, n, op); });
    bool ok = fd && fixture < 2e-6 && fwd < 2e-6 && bwd < 2e-6;
    printf("%-11s %-10.1e %-9s %-9.1e %-9.1e %-8.4f %-8.4f %s\n", name.c_str(), fixture, fd ? "ok" : "WRONG", fwd,
           bwd, fms, bms, ok ? "" : "MISMATCH");
    return ok;
}

int main() {
    print_gpu();
    Fixture fx("tests/unary_macrograd.txt");
    printf("%-11s %-10s %-9s %-9s %-9s %-8s %-8s\n", "op", "macrograd", "fd check", "fwd err", "bwd err", "fwd ms",
           "bwd ms");
    bool ok = true;
    ok &= check(fx, "exp", Exp{}, {[](double x) { return exp(x); }, [](double x) { return exp(x); }, -8, 8, {0, -100}});
    ok &= check(fx, "log", Log{}, {[](double x) { return log(x); }, [](double x) { return 1 / x; }, 0.01f, 20, {1, 1e-6f, 1e6f}});
    ok &= check(fx, "sin", Sin{}, {[](double x) { return sin(x); }, [](double x) { return cos(x); }, -20, 20, {0, 1e4f}});
    ok &= check(fx, "cos", Cos{}, {[](double x) { return cos(x); }, [](double x) { return -sin(x); }, -20, 20, {0, 1e4f}});
    ok &= check(fx, "abs", Abs{}, {[](double x) { return fabs(x); },
                                   [](double x) { return x > 0 ? 1.0 : x < 0 ? -1.0 : 0.0; }, -5, 5, {0, -0.0f}});
    ok &= check(fx, "pow", Pow{3}, {[](double x) { return x * x * x; }, [](double x) { return 3 * x * x; }, -4, 4, {0, 1}});
    ok &= check(fx, "pow_half", Pow{-0.5f}, {[](double x) { return 1 / sqrt(x); },
                                             [](double x) { return -0.5 / (x * sqrt(x)); }, 0.1f, 9, {1, 4}});
    ok &= check(fx, "leaky_relu", LeakyRelu{(float)ALPHA}, {[](double x) { return x > 0 ? x : (float)ALPHA * x; },
                                                     [](double x) { return x > 0 ? 1.0 : (float)ALPHA; }, -5, 5, {0, 100, -100}});
    ok &= check(fx, "elu", Elu{(float)ALPHA}, {[](double x) { return x > 0 ? x : (float)ALPHA * expm1(x); },
                                        [](double x) { return x > 0 ? 1.0 : (float)ALPHA * exp(x); }, -6, 6, {0, 1e-6f, -1e-6f, -100}});
    ok &= check(fx, "softplus", Softplus{}, {[](double x) { return std::max(x, 0.0) + log1p(exp(-fabs(x))); },
                                             [](double x) { return 1 / (1 + exp(-x)); }, -9, 9, {0, 200, -200}});
    ok &= check(fx, "clamp", Clamp{(float)LO, (float)HI}, {[](double x) { return std::min(std::max(x, LO), HI); },
                                             [](double x) { return x >= LO && x <= HI ? 1.0 : 0.0; }, -3, 3, {-0.5f, 1.25f, 0}});
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
