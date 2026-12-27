// running products: cumprod over an axis, and prod, whose backward needs them too. an array
// is seen as [outer][size][inner], where size is the axis, and one thread walks each of the
// outer * inner lines along it.
//
// cumprod: out[k] = x[0] * ... * x[k]. x[j] is in every out[k] with k >= j, and there its
// slope is the product of the others, x[0] ... x[j-1] (which is out[j-1]) times
// x[j+1] ... x[k]. so
//   dx[j] += out[j-1] * rest[j],   rest[j] = dy[j] + x[j+1] * rest[j+1]
// one pass from the far end, with no division, so zeros in x are fine.
//
// prod: the slope of x[j] is the product of all the others, out[j-1] * x[j+1] ... x[n-1] with
// out the cumprod. prod's forward writes the running products to scratch, and backward
// multiplies up the other half on its way back.
//
// a line is walked in order, so it takes as long as the axis. with many lines (a big outer *
// inner) the GPU is full anyway. the walk is fast when neighbouring threads read neighbouring
// values, so when inner is big; over the last axis every thread reads its own row.
//
// checked against macrograd (tests/cumprod_macrograd.txt, from tests/make_cumprod_fixture.py)
// and on bigger shapes against a CPU version in double.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/cumprod.cu -o build/cumprod && ./build/cumprod

#include "check.h"

struct Layout {
    int outer, size, inner;
    size_t lines() const { return (size_t)outer * inner; }
    size_t in() const { return lines() * size; }
    // where line j starts. its values are inner apart
    __host__ __device__ size_t start(size_t j) const { return j / inner * size * inner + j % inner; }
};

// prod can be null
__global__ void cumprod_kernel(const float *x, float *out, float *prod, Layout l, size_t lines) {
    GRID_STRIDE(j, lines) {
        size_t p = l.start(j);
        float total = 1.0f;
        for (int k = 0; k < l.size; k++, p += l.inner) {
            total *= x[p];
            out[p] = total;
        }
        if (prod) {
            prod[j] = total;
        }
    }
}

__global__ void cumprod_backward_kernel(const float *x, const float *out, const float *dy, float *dx, Layout l,
                                        size_t lines) {
    GRID_STRIDE(j, lines) {
        size_t p = l.start(j) + (size_t)(l.size - 1) * l.inner;
        float rest = 0.0f, next = 0.0f;  // next is x[k + 1]
        for (int k = l.size - 1; k >= 0; k--, p -= l.inner) {
            rest = dy[p] + next * rest;
            next = x[p];
            dx[p] += (k > 0 ? out[p - l.inner] : 1.0f) * rest;
        }
    }
}

__global__ void prod_backward_kernel(const float *x, const float *out, const float *dy, float *dx, Layout l,
                                     size_t lines) {
    GRID_STRIDE(j, lines) {
        size_t p = l.start(j) + (size_t)(l.size - 1) * l.inner;
        float after = dy[j];
        for (int k = l.size - 1; k >= 0; k--, p -= l.inner) {
            dx[p] += (k > 0 ? out[p - l.inner] : 1.0f) * after;
            after *= x[p];
        }
    }
}

void cumprod(const float *x, float *out, Layout l) {
    cumprod_kernel<<<blocks_for(l.lines()), THREADS>>>(x, out, nullptr, l, l.lines());
}

void cumprod_backward(const float *x, const float *out, const float *dy, float *dx, Layout l) {
    cumprod_backward_kernel<<<blocks_for(l.lines()), THREADS>>>(x, out, dy, dx, l, l.lines());
}

// running is as big as x and is what backward needs
void prod(const float *x, float *y, float *running, Layout l) {
    cumprod_kernel<<<blocks_for(l.lines()), THREADS>>>(x, running, y, l, l.lines());
}

void prod_backward(const float *x, const float *running, const float *dy, float *dx, Layout l) {
    prod_backward_kernel<<<blocks_for(l.lines()), THREADS>>>(x, running, dy, dx, l, l.lines());
}

#ifndef MACROGRAD_NO_MAIN
int main() {
    print_gpu();
    Fixture fx("tests/cumprod_macrograd.txt");
    double f1 = 0.0, f2 = 0.0, e1 = 0.0, e2 = 0.0;
    const Layout ls[] = {{1, 2, 12}, {2, 3, 4}, {6, 4, 1}};
    for (int axis = 0; axis < 3; axis++) {
        // z has zeros in it
        for (std::string z : {"", "z"}) {
            std::string k = "cumprod" + z + "_" + std::to_string(axis);
            Gpu x(fx.vec(k + ".x")), dy(fx.vec(k + ".dy")), y(x.n), dx(Vec(x.n, 0.0f));
            cumprod(x, y, ls[axis]);
            cumprod_backward(x, y, dy, dx, ls[axis]);
            f1 = std::max({f1, worst(y.get(), fx.ref(k + ".y")), worst(dx.get(), fx.ref(k + ".dx"))});
            k = "prod" + z + "_" + std::to_string(axis);
            Gpu px(fx.vec(k + ".x")), pdy(fx.vec(k + ".dy")), py(pdy.n), run(px.n), pdx(Vec(px.n, 0.0f));
            prod(px, py, run, ls[axis]);
            prod_backward(px, run, pdy, pdx, ls[axis]);
            f2 = std::max({f2, worst(py.get(), fx.ref(k + ".y")), worst(pdx.get(), fx.ref(k + ".dx"))});
        }
    }

    const Layout big[] = {{3, 100, 257}, {1000, 65, 1}, {5, 1, 300}, {1, 40, 10007}};
    for (Layout l : big) {
        // close to 1 in size, so the products stay in range, with both signs and some zeros
        Vec x = uniform(l.in(), 0.8f, 1.2f, 1), dx0 = uniform(l.in(), -1, 1, 2);
        Vec dy = uniform(l.in(), -1, 1, 3), pdy = uniform(l.lines(), -1, 1, 4);
        for (size_t i = 0; i < x.size(); i++) {
            if (i % 7 == 0) x[i] = -x[i];
            if (i % 301 == 0) x[i] = 0.0f;
        }
        Ref y(l.in()), dx(dx0.begin(), dx0.end()), py(l.lines()), pdx(dx);
        for (size_t j = 0; j < l.lines(); j++) {
            auto at = [&](int k) { return l.start(j) + (size_t)k * l.inner; };
            // straight from the definition: x[i]'s slope in out[k] is the product of the others
            for (int i = 0; i < l.size; i++) {
                double others = 1.0;
                for (int k = 0; k < i; k++) others *= x[at(k)];
                y[at(i)] = others * x[at(i)];
                for (int k = i; k < l.size; k++) {
                    if (k > i) others *= x[at(k)];
                    dx[at(i)] += others * dy[at(k)];
                }
                pdx[at(i)] += others * pdy[j];
            }
            py[j] = y[at(l.size - 1)];
        }
        Gpu gx(x), gdy(dy), gy(l.in()), gdx(dx0), gpdy(pdy), gpy(l.lines()), run(l.in()), gpdx(dx0);
        cumprod(gx, gy, l);
        cumprod_backward(gx, gy, gdy, gdx, l);
        prod(gx, gpy, run, l);
        prod_backward(gx, run, gpdy, gpdx, l);
        e1 = std::max({e1, worst(gy.get(), y), worst(gdx.get(), dx)});
        e2 = std::max({e2, worst(gpy.get(), py), worst(gpdx.get(), pdx)});
    }
    bool ok = f1 < 2e-6 && f2 < 2e-6 && e1 < 2e-5 && e2 < 2e-5;
    printf("%-9s macrograd %.1e, cpu %.1e\n%-9s macrograd %.1e, cpu %.1e\n\n", "cumprod", f1, e1, "prod", f2, e2);

    printf("(4096, 4096)   cumprod ms  bwd ms   prod ms  bwd ms\n");
    size_t n = 4096 * 4096;
    Gpu x(uniform(n, 0.99f, 1.01f, 1)), dy(uniform(n, -1, 1, 2)), y(n), dx(Vec(n, 0.0f)), p(4096);
    const Layout timed[] = {{1, 4096, 4096}, {4096, 4096, 1}};
    for (Layout l : timed) {
        printf("%-14s %-11.3f %-8.3f %-8.3f %-8.3f\n", l.inner == 1 ? "last axis" : "first axis",
               time_ms([&] { cumprod(x, y, l); }, 10), time_ms([&] { cumprod_backward(x, y, dy, dx, l); }, 10),
               time_ms([&] { prod(x, p, y, l); }, 10), time_ms([&] { prod_backward(x, y, dy, dx, l); }, 10));
    }
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
