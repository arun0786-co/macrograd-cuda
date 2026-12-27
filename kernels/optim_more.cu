// the other optimizers in macrograd's optim.py, one thread per weight like optim.cu: SGD with
// nesterov momentum, Adagrad, RMSprop, Lion, and the EMA of the weights.
//
//   nesterov  g = grad + weight_decay * w,  v = momentum * v + g,  w -= lr * (g + momentum * v)
//   adagrad   s += grad^2,                              w -= lr * grad / (sqrt(s) + eps)
//   rmsprop   s = alpha * s + (1 - alpha) * grad^2,     w -= lr * grad / (sqrt(s) + eps)
//   lion      u = beta1 * m + (1 - beta1) * grad,  w = w * (1 - lr * weight_decay) - lr * sign(u),
//             m = beta2 * m + (1 - beta2) * grad
//   ema       average = decay * average + (1 - decay) * w
//
// all of them keep one extra float per weight, starting at 0 (ema's average starts as a copy
// of the weights). so an update here is a struct with the settings and a function of one
// weight, its grad and its state, and one kernel runs any of them. numbers like 1 - 0.999 are
// worked out in double on the CPU, since 1.0f - 0.999f is 1.3e-5 off (see optim.cu).
//
// checked against macrograd over five steps (tests/optim_more_macrograd.txt, from
// tests/make_optim_more_fixture.py) and on many weights against a CPU version in double.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/optim_more.cu -o build/optim_more && ./build/optim_more

#include "check.h"

struct Nesterov {
    float lr, momentum, weight_decay;
    __device__ void operator()(float &w, float grad, float &v) const {
        float g = grad + weight_decay * w;
        v = momentum * v + g;
        w -= lr * (g + momentum * v);
    }
};

struct Adagrad {
    float lr, eps;
    __device__ void operator()(float &w, float g, float &s) const {
        s += g * g;
        w -= lr * g / (sqrtf(s) + eps);
    }
};

struct RMSprop {
    float lr, alpha, one_minus_alpha, eps;
    RMSprop(double lr, double alpha, double eps) : lr(lr), alpha(alpha), one_minus_alpha(1.0 - alpha), eps(eps) {}
    __device__ void operator()(float &w, float g, float &s) const {
        s = alpha * s + one_minus_alpha * g * g;
        w -= lr * g / (sqrtf(s) + eps);
    }
};

struct Lion {
    float lr, beta1, one_minus_beta1, beta2, one_minus_beta2, shrink;
    Lion(double lr, double beta1, double beta2, double weight_decay)
        : lr(lr), beta1(beta1), one_minus_beta1(1.0 - beta1), beta2(beta2), one_minus_beta2(1.0 - beta2),
          shrink(1.0 - lr * weight_decay) {}
    __device__ void operator()(float &w, float g, float &m) const {
        float u = beta1 * m + one_minus_beta1 * g;
        // a weight with u = 0 only decays
        w = w * shrink - lr * ((u > 0.0f) - (u < 0.0f));
        m = beta2 * m + one_minus_beta2 * g;
    }
};

struct Ema {
    // here the state is the average, and the grad isn't used
    float decay, one_minus_decay;
    explicit Ema(double decay) : decay(decay), one_minus_decay(1.0 - decay) {}
    __device__ void operator()(float &w, float, float &average) const {
        average = decay * average + one_minus_decay * w;
    }
};

template <typename Update>
__global__ void update_kernel(float *w, const float *grad, float *state, size_t n, Update update) {
    GRID_STRIDE(i, n) {
        update(w[i], grad[i], state[i]);
    }
}

template <typename Update>
void step(float *w, const float *grad, float *state, size_t n, Update update) {
    update_kernel<<<blocks_for(n), THREADS>>>(w, grad, state, n, update);
}

#ifndef MACROGRAD_NO_MAIN
// one weight in double
typedef void (*RefStep)(double &w, double g, double &s);

template <typename Update>
bool check(const Fixture &fx, const std::string &name, Update update, RefStep ref) {
    const int STEPS = 5;
    bool ema = name == "ema";
    // macrograd's weights after every step. for ema the weights are the fixture's grads,
    // a new set each step, and the average is what gets compared
    double fix = 0.0;
    {
        Vec w0 = fx.vec("w");
        Gpu w(w0), state(ema ? w0 : Vec(w0.size(), 0.0f));
        for (int t = 1; t <= STEPS; t++) {
            Gpu g(fx.vec("grad" + std::to_string(t)));
            step(ema ? g : w, g, state, w0.size(), update);
            fix = std::max(fix, worst((ema ? state : w).get(), fx.ref(name + std::to_string(t))));
        }
    }
    size_t n = (1 << 22) + 3;
    Vec w = uniform(n, -1, 1, 1), g = uniform(n, -1, 1, 2), s = uniform(n, 0, 1, 3);
    for (size_t i = 0; i < 40; i++) g[i] = 0.0f, s[i] = i % 2 ? 0.0f : s[i];  // 0 / 0 and sign(0)
    Ref rw(w.begin(), w.end()), rs(s.begin(), s.end());
    for (size_t i = 0; i < n; i++) ref(rw[i], g[i], rs[i]);
    Gpu gw(w), gg(g), gs(s);
    step(gw, gg, gs, n, update);
    double err = std::max(worst(gw.get(), rw), worst(gs.get(), rs));
    float ms = time_ms([&] { step(gw, gg, gs, n, update); });
    bool ok = fix < 1e-6 && err < 1e-6;
    // reads w, grad and state and writes w and state: 20 bytes per weight (ema: 12)
    printf("%-9s %-10.1e %-9.1e %-8.4f %-6.1f %s\n", name.c_str(), fix, err, ms, gbs((ema ? 12.0 : 20.0) * n, ms), ok ? "" : "MISMATCH");
    return ok;
}

int main() {
    print_gpu();
    Fixture fx("tests/optim_more_macrograd.txt");
    printf("times for 4M weights\n%-9s %-10s %-9s %-8s %-6s\n", "update", "macrograd", "cpu err", "ms", "GB/s");
    bool ok = true;
    ok &= check(fx, "nesterov", Nesterov{0.1f, 0.9f, 0.01f}, [](double &w, double g, double &v) {
        g += 0.01 * w;
        v = 0.9 * v + g;
        w -= 0.1 * (g + 0.9 * v);
    });
    ok &= check(fx, "adagrad", Adagrad{0.1f, 1e-10f}, [](double &w, double g, double &s) {
        s += g * g;
        w -= 0.1 * g / (sqrt(s) + 1e-10);
    });
    ok &= check(fx, "rmsprop", RMSprop(0.01, 0.99, 1e-8), [](double &w, double g, double &s) {
        s = 0.99 * s + (1 - 0.99) * g * g;
        w -= 0.01 * g / (sqrt(s) + 1e-8);
    });
    ok &= check(fx, "lion", Lion(0.01, 0.9, 0.99, 0.1), [](double &w, double g, double &m) {
        double u = 0.9 * m + (1 - 0.9) * g;
        w = w * (1 - 0.01 * 0.1) - 0.01 * ((u > 0) - (u < 0));
        m = 0.99 * m + (1 - 0.99) * g;
    });
    ok &= check(fx, "ema", Ema(0.9), [](double &w, double, double &a) { a = 0.9 * a + (1 - 0.9) * w; });
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
