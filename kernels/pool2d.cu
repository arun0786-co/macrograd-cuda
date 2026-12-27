// max_pool2d and avg_pool2d on (N, C, H, W) images, K x K windows, stride S, no padding, as
// in macrograd. the output is OH = (H - K) / S + 1 high and OW = (W - K) / S + 1 wide. one
// thread per output value reads its window.
//
// max: the forward also writes where each maximum was (the first one on ties), and backward
// sends each output's grad there. when S < K the windows overlap and two outputs can have the
// same maximum, so it uses atomicAdd.
//
// avg: every value of a window gets dy / K^2. backward turns that around: one thread per input
// value adds up the dy of the windows it is in, which are a small rectangle of outputs. no two
// threads write to the same place, so there are no atomics and the result is the same every run.
//
// checked against macrograd (tests/pool2d_macrograd.txt, from tests/make_pool2d_fixture.py)
// and on bigger images against a CPU version in double.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/pool2d.cu -o build/pool2d && ./build/pool2d

#include "check.h"

struct Pool {
    int images, H, W, K, S;  // images is N * C
    __host__ __device__ int OH() const { return (H - K) / S + 1; }
    __host__ __device__ int OW() const { return (W - K) / S + 1; }
    size_t in() const { return (size_t)images * H * W; }
    size_t out() const { return (size_t)images * OH() * OW(); }
};

__global__ void max_pool_forward(const float *x, float *y, int *from, Pool p, size_t n) {
    int OH = p.OH(), OW = p.OW();
    GRID_STRIDE(i, n) {
        size_t image = i / OW / OH;
        int r = i / OW % OH * p.S, c = i % OW * p.S;
        const float *im = x + image * p.H * p.W;
        int best = r * p.W + c;
        float top = im[best];
        for (int a = 0; a < p.K; a++) {
            for (int b = 0; b < p.K; b++) {
                int at = (r + a) * p.W + c + b;
                float v = im[at];
                if (v > top) {
                    top = v;
                    best = at;
                }
            }
        }
        y[i] = top;
        from[i] = best;  // within its image
    }
}

__global__ void max_pool_backward(const float *dy, const int *from, float *dx, Pool p, size_t n) {
    size_t per_image = (size_t)p.OH() * p.OW();
    GRID_STRIDE(i, n) {
        atomicAdd(dx + i / per_image * p.H * p.W + from[i], dy[i]);
    }
}

__global__ void avg_pool_forward(const float *x, float *y, Pool p, size_t n) {
    int OH = p.OH(), OW = p.OW();
    float scale = 1.0f / (p.K * p.K);
    GRID_STRIDE(i, n) {
        size_t image = i / OW / OH;
        int r = i / OW % OH * p.S, c = i % OW * p.S;
        const float *im = x + image * p.H * p.W;
        float s = 0.0f;
        for (int a = 0; a < p.K; a++) {
            for (int b = 0; b < p.K; b++) {
                s += im[(size_t)(r + a) * p.W + c + b];
            }
        }
        y[i] = s * scale;
    }
}

// window w covers rows w * S .. w * S + K - 1, so row r is in the windows from
// ceil((r - K + 1) / S) to floor(r / S), as far as they exist. between windows that's none
__global__ void avg_pool_backward(const float *dy, float *dx, Pool p, size_t n) {
    int OH = p.OH(), OW = p.OW();
    float scale = 1.0f / (p.K * p.K);
    GRID_STRIDE(i, n) {
        size_t image = i / p.W / p.H;
        int r = i / p.W % p.H, c = i % p.W;
        int r0 = r < p.K ? 0 : (r - p.K) / p.S + 1, r1 = min(r / p.S, OH - 1);
        int c0 = c < p.K ? 0 : (c - p.K) / p.S + 1, c1 = min(c / p.S, OW - 1);
        const float *g = dy + image * OH * OW;
        float s = 0.0f;
        for (int a = r0; a <= r1; a++) {
            for (int b = c0; b <= c1; b++) {
                s += g[(size_t)a * OW + b];
            }
        }
        dx[i] += s * scale;
    }
}

void max_pool(const float *x, float *y, int *from, Pool p) {
    max_pool_forward<<<blocks_for(p.out()), THREADS>>>(x, y, from, p, p.out());
}
void max_pool_back(const float *dy, const int *from, float *dx, Pool p) {
    max_pool_backward<<<blocks_for(p.out()), THREADS>>>(dy, from, dx, p, p.out());
}
void avg_pool(const float *x, float *y, Pool p) {
    avg_pool_forward<<<blocks_for(p.out()), THREADS>>>(x, y, p, p.out());
}
void avg_pool_back(const float *dy, float *dx, Pool p) {
    avg_pool_backward<<<blocks_for(p.in()), THREADS>>>(dy, dx, p, p.in());
}

#ifndef MACROGRAD_NO_MAIN
struct Result { double max_err, avg_err; };

Result run(const Vec &x, const Vec &dy, const Vec &dx0, Pool p, const Ref &my, const Ref &mdx, const Ref &ay, const Ref &adx) {
    Gpu gx(x), gdy(dy), y(p.out()), dx(dx0), y2(p.out()), dx2(dx0);
    int *from;
    CUDA_CHECK(cudaMalloc(&from, p.out() * sizeof(int)));
    max_pool(gx, y, from, p);
    max_pool_back(gdy, from, dx, p);
    avg_pool(gx, y2, p);
    avg_pool_back(gdy, dx2, p);
    Result r = {std::max(worst(y.get(), my), worst(dx.get(), mdx)), std::max(worst(y2.get(), ay), worst(dx2.get(), adx))};
    CUDA_CHECK(cudaFree(from));
    return r;
}

int main() {
    print_gpu();
    Fixture fx("tests/pool2d_macrograd.txt");
    bool ok = true;
    printf("%-22s %-10s %-10s\n", "images, K, S", "max err", "avg err");
    auto report = [&](const char *what, Pool p, Result r, double tol) {
        bool good = r.max_err < tol && r.avg_err < tol;
        printf("%dx%dx%d K%d S%d %-9s %-10.1e %-10.1e %s\n", p.images, p.H, p.W, p.K, p.S, what, r.max_err, r.avg_err, good ? "" : "MISMATCH");
        ok &= good;
    };
    // side by side, overlapping, and with gaps
    const Pool small[] = {{4, 6, 7, 2, 2}, {4, 6, 7, 3, 1}, {4, 6, 7, 2, 3}};
    for (Pool p : small) {
        std::string k = "_k" + std::to_string(p.K) + "s" + std::to_string(p.S);
        // both ops ran on the same x and dy in the fixture
        report("macrograd", p, run(fx.vec("max" + k + ".x"), fx.vec("max" + k + ".dy"), Vec(p.in(), 0.0f), p, fx.ref("max" + k + ".y"),
                            fx.ref("max" + k + ".dx"), fx.ref("avg" + k + ".y"), fx.ref("avg" + k + ".dx")), 1e-6);
    }
    const Pool big[] = {{96, 65, 83, 2, 2}, {96, 65, 83, 3, 2}, {96, 65, 83, 5, 1}, {96, 65, 83, 2, 5}, {7, 9, 9, 9, 1}};
    for (Pool p : big) {
        Vec x = uniform(p.in(), -9, 9, 1), dy = uniform(p.out(), -1, 1, 2), dx0 = uniform(p.in(), -1, 1, 3);
        for (float &v : x) v = roundf(v);  // ties
        Ref my(p.out()), ay(p.out()), mdx(dx0.begin(), dx0.end()), adx(mdx);
        size_t i = 0;
        for (int im = 0; im < p.images; im++)
            for (int r = 0; r + p.K <= p.H; r += p.S)
                for (int c = 0; c + p.K <= p.W; c += p.S, i++) {
                    size_t best = 0;
                    double top = -INFINITY, sum = 0;
                    for (int a = r; a < r + p.K; a++)
                        for (int b = c; b < c + p.K; b++) {
                            size_t at = ((size_t)im * p.H + a) * p.W + b;
                            sum += x[at];
                            adx[at] += (double)dy[i] / (p.K * p.K);
                            if (x[at] > top) top = x[at], best = at;
                        }
                    my[i] = top;
                    ay[i] = sum / (p.K * p.K);
                    mdx[best] += dy[i];
                }
        report("cpu", p, run(x, dy, dx0, p, my, mdx, ay, adx), 2e-6);
    }

    printf("\n%-24s %-8s %-8s %-8s %-8s\n", "(64, 64, 64, 64), ms", "max fwd", "max bwd", "avg fwd", "avg bwd");
    const Pool timed[] = {{4096, 64, 64, 2, 2}, {4096, 64, 64, 3, 1}};
    for (Pool p : timed) {
        Gpu x(uniform(p.in(), -1, 1, 1)), y(p.out()), dy(uniform(p.out(), -1, 1, 2)), dx(Vec(p.in(), 0.0f));
        int *from;
        CUDA_CHECK(cudaMalloc(&from, p.out() * sizeof(int)));
        float a = time_ms([&] { max_pool(x, y, from, p); }), b = time_ms([&] { max_pool_back(dy, from, dx, p); });
        float c = time_ms([&] { avg_pool(x, y, p); }), d = time_ms([&] { avg_pool_back(dy, dx, p); });
        printf("K %d, stride %-13d %-8.3f %-8.3f %-8.3f %-8.3f\n", p.K, p.S, a, b, c, d);
        CUDA_CHECK(cudaFree(from));
    }
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
