// ops that pick or place values by index: gather, scatter_add, one_hot, sort, argsort and
// topk. an array is seen as [outer][size][inner], where size is the axis, as in
// reduce_axis.cu.
//
// gather      out[o][k][r] = x[o][index[o][k][r]][r]. one thread per output. its backward sends
//             each output's grad to the value it picked, which is a scatter_add of dy into dx
// scatter_add out[o][index[o][k][r]][r] += src[o][k][r], on top of a copy of x. several values
//             can go to one spot, so it uses atomicAdd. src's backward is a gather of dy
// sort        a bitonic sorting network on (value, index) pairs. it's a fixed list of
//             compare-and-swap steps, about log2(size)^2 / 2 of them, and in each step every
//             pair can run at the same time, so it's one launch per step for all lines
//             together. bitonic sort isn't stable, but breaking ties by index makes it so:
//             equal values keep their order, as in macrograd
// topk        the first k of a sort. backward of both is a scatter_add of dy at the indices
//
// the network needs a power of two. here every merge starts by comparing position i of the
// first half with the mirrored position of the second, so all swaps put the smaller value
// first, and a missing partner past the end acts like +infinity, which would never move: the
// step just skips it.
//
// indices are ints. checked against macrograd (tests/indexing_macrograd.txt, from
// tests/make_indexing_fixture.py) and on bigger shapes against std::stable_sort and plain
// loops.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/indexing.cu -o build/indexing && ./build/indexing

#include <numeric>
#include <cub/cub.cuh>
#include "check.h"

struct Layout {
    int outer, size, inner;
    size_t lines() const { return (size_t)outer * inner; }
    size_t all() const { return lines() * size; }
};

// index has count values along the axis where x has size
__global__ void gather_kernel(const float *x, const int *index, float *out, int size, int count, int inner,
                              size_t n, bool add) {
    GRID_STRIDE(i, n) {
        size_t r = i % inner, o = i / inner / count;
        float v = x[(o * size + index[i]) * inner + r];
        out[i] = add ? out[i] + v : v;
    }
}

__global__ void scatter_add_kernel(const float *src, const int *index, float *out, int size, int count, int inner,
                                   size_t n) {
    GRID_STRIDE(i, n) {
        size_t r = i % inner, o = i / inner / count;
        atomicAdd(out + (o * size + index[i]) * inner + r, src[i]);
    }
}

__global__ void one_hot_kernel(const int *ids, float *out, int classes, size_t n) {
    GRID_STRIDE(i, n) {
        out[i] = ids[i / classes] == (int)(i % classes) ? 1.0f : 0.0f;
    }
}

void gather(const float *x, const int *index, float *out, Layout l, int count, bool add = false) {
    size_t n = l.lines() * count;
    gather_kernel<<<blocks_for(n), THREADS>>>(x, index, out, l.size, count, l.inner, n, add);
}

// adds into out, which starts as a copy of x (or as dx, when this is gather's backward)
void scatter_add(const float *src, const int *index, float *out, Layout l, int count) {
    size_t n = l.lines() * count;
    scatter_add_kernel<<<blocks_for(n), THREADS>>>(src, index, out, l.size, count, l.inner, n);
}

void one_hot(const int *ids, float *out, int rows, int classes) {
    size_t n = (size_t)rows * classes;
    one_hot_kernel<<<blocks_for(n), THREADS>>>(ids, out, classes, n);
}

__global__ void sort_start(const float *x, float *v, int *index, int size, int inner, size_t n) {
    GRID_STRIDE(i, n) {
        v[i] = x[i];
        index[i] = i / inner % size;
    }
}

// one step for all pairs. the pairs are (a, b) with a < b along the axis:
//   the first step of a merge of 2 * half values pairs a with its mirror image, 2 * half - 1 - a
//   the later ones pair a with a + half
// pair number q of a line has a's bit for half cut out, so q runs over 0, 1, 2, ...
template <bool DESC>
__global__ void sort_step(float *v, int *index, int size, int inner, int half, bool mirror, int pairs, size_t n) {
    GRID_STRIDE(i, n) {
        size_t r = i % inner, rest = i / inner;
        int q = rest % pairs;
        size_t o = rest / pairs;
        int low = q % half, base = q / half * 2 * half;
        int a = base + low, b = mirror ? base + 2 * half - 1 - low : a + half;
        if (b < size) {
            size_t pa = (o * size + a) * inner + r, pb = (o * size + b) * inner + r;
            float x = v[pa], y = v[pb];
            int ix = index[pa], iy = index[pb];
            bool swap = x == y ? iy < ix : (DESC ? y > x : y < x);
            if (swap) {
                v[pa] = y;
                v[pb] = x;
                index[pa] = iy;
                index[pb] = ix;
            }
        }
    }
}

// v and index get x sorted along the axis and where each value came from
template <bool DESC>
void sort(const float *x, float *v, int *index, Layout l) {
    sort_start<<<blocks_for(l.all()), THREADS>>>(x, v, index, l.size, l.inner, l.all());
    int full = 1;
    while (full < l.size) full *= 2;
    size_t n = l.lines() * (full / 2);
    for (int merge = 1; merge < full; merge *= 2) {
        for (int half = merge; half > 0; half /= 2) {
            sort_step<DESC><<<blocks_for(n), THREADS>>>(v, index, l.size, l.inner, half, half == merge, full / 2, n);
        }
    }
}

// the first k along the axis of a sorted array
template <typename T>
__global__ void take_kernel(const T *sorted, T *out, int size, int k, int inner, size_t n) {
    GRID_STRIDE(i, n) {
        size_t r = i % inner, rest = i / inner;
        out[i] = sorted[(rest / k * size + rest % k) * inner + r];
    }
}

// v and index are scratch as big as x
template <bool LARGEST>
void topk(const float *x, int k, float *values, int *indices, float *v, int *index, Layout l) {
    sort<LARGEST>(x, v, index, l);
    size_t n = l.lines() * k;
    take_kernel<<<blocks_for(n), THREADS>>>(v, values, l.size, k, l.inner, n);
    take_kernel<<<blocks_for(n), THREADS>>>(index, indices, l.size, k, l.inner, n);
}

#ifndef MACROGRAD_NO_MAIN
typedef std::vector<int> Ints;

// an int array on the GPU. ints up to 2^24 fit in the floats of Gpu's checks
struct GpuInts {
    static constexpr int GUARD = 64, MARK = -77;
    int *p;
    size_t n;
    explicit GpuInts(const Ints &v) : n(v.size()) {
        Ints all(v);
        all.resize(n + GUARD, MARK);
        CUDA_CHECK(cudaMalloc(&p, all.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(p, all.data(), all.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
    explicit GpuInts(size_t n) : GpuInts(Ints(n, -1)) {}
    GpuInts(const GpuInts &) = delete;
    ~GpuInts() { cudaFree(p); }
    operator int *() const { return p; }
    Vec get() const {
        Ints all(n + GUARD);
        CUDA_CHECK(cudaMemcpy(all.data(), p, all.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (size_t i = n; i < all.size(); i++) {
            if (all[i] != MARK) {
                printf("a kernel wrote past the end of an int array\n");
                exit(1);
            }
        }
        return Vec(all.begin(), all.begin() + n);
    }
};

Vec whole(size_t n, float low, float high, unsigned seed) {
    Vec v = uniform(n, low, high, seed);
    for (float &x : v) x = roundf(x);
    return v;
}

int main() {
    print_gpu();
    Fixture fx("tests/indexing_macrograd.txt");
    bool ok = true;
    auto report = [&](const char *name, double f, double e) {
        bool good = f < 1e-6 && e == 0.0;
        printf("%-12s macrograd %.1e, cpu %.1e %s\n", name, f, e, good ? "" : "MISMATCH");
        ok &= good;
    };
    auto ints = [&](const std::string &k) { return Ints(fx.ref(k).begin(), fx.ref(k).end()); };
    const Layout mid = {2, 3, 4};  // axis 1 of (2, 3, 4)
    const Layout big = {13, 1000, 37};

    // gather and scatter_add with 5 indices along an axis of 3, then 700 along one of 1000
    // where many indices repeat. whole numbers, so sums are exact in any order
    {
        Gpu x(fx.vec("gather.x")), dy(fx.vec("gather.dy")), y(dy.n), dx(Vec(x.n, 0.0f));
        GpuInts index(ints("gather.index"));
        gather(x, index, y, mid, 5);
        scatter_add(dy, index, dx, mid, 5);
        double f = std::max(worst(y.get(), fx.ref("gather.y")), worst(dx.get(), fx.ref("gather.dx")));

        const int count = 700;
        size_t n = big.lines() * count;
        Vec v = whole(big.all(), -99, 99, 1), g = whole(n, -9, 9, 2), pick = uniform(n, 0, 1, 3);
        Ints at(n);
        for (size_t i = 0; i < n; i++) at[i] = i % 3 ? std::min(999, (int)(pick[i] * 1000)) : 999;
        Ref want(n), added(v.begin(), v.end());
        for (size_t i = 0; i < n; i++) {
            size_t p = (i / big.inner / count * big.size + at[i]) * big.inner + i % big.inner;
            want[i] = v[p];
            added[p] += g[i];
        }
        Gpu gv(v), gg(g), gy(n), out(v);
        GpuInts gi(at);
        gather(gv, gi, gy, big, count);
        // and once more on top of what is there, as scatter_add's backward does
        Ref twice(want);
        for (double &w : twice) w *= 2;
        double e = worst(gy.get(), want);
        gather(gv, gi, gy, big, count, true);
        report("gather", f, std::max(e, worst(gy.get(), twice)));

        Gpu sx(fx.vec("scatter.x")), src(fx.vec("scatter.src")), sdy(fx.vec("scatter.dy")), sdsrc(Vec(src.n, 0.0f));
        GpuInts si(ints("scatter.index"));
        scatter_add(src, si, sx, mid, 5);
        gather(sdy, si, sdsrc, mid, 5, true);
        f = std::max(worst(sx.get(), fx.ref("scatter.y")), worst(sdsrc.get(), fx.ref("scatter.dsrc")));
        scatter_add(gg, gi, out, big, count);
        report("scatter_add", f, worst(out.get(), added));
    }

    {
        Ints ids = ints("one_hot.ids");
        GpuInts gi(ids);
        Gpu y(ids.size() * 5);
        one_hot(gi, y, ids.size(), 5);
        report("one_hot", worst(y.get(), fx.ref("one_hot.y")), 0.0);
    }

    // sort both ways and topk, along the middle axis, with ties
    for (bool desc : {false, true}) {
        std::string k = desc ? "sort_desc" : "sort";
        auto run = [&](const float *x, float *v, int *i, Layout l) { desc ? sort<true>(x, v, i, l) : sort<false>(x, v, i, l); };
        const Layout seven = {2, 7, 3};
        Gpu x(fx.vec(k + ".x")), v(x.n), dy(fx.vec(k + ".dy")), dx(Vec(x.n, 0.0f));
        GpuInts index(x.n);
        run(x, v, index, seven);
        scatter_add(dy, index, dx, seven, 7);
        double f = std::max({worst(v.get(), fx.ref(k + ".y")), worst(index.get(), fx.ref(k + ".index")),
                             worst(dx.get(), fx.ref(k + ".dx"))});
        double e = 0.0;
        const Layout shapes[] = {big, {500, 1024, 1}, {1, 1025, 3}, {4, 1, 5}, {1, 100003, 1}};
        for (Layout l : shapes) {
            Vec a = whole(l.all(), -300, 300, 5);
            Ref want(l.all()), from(l.all());
            for (size_t j = 0; j < l.lines(); j++) {
                size_t start = j / l.inner * l.size * l.inner + j % l.inner;
                Ints order(l.size);
                std::iota(order.begin(), order.end(), 0);
                auto at = [&](int i) { return a[start + (size_t)i * l.inner]; };
                std::stable_sort(order.begin(), order.end(), [&](int p, int q) { return desc ? at(p) > at(q) : at(p) < at(q); });
                for (int i = 0; i < l.size; i++) {
                    want[start + (size_t)i * l.inner] = at(order[i]);
                    from[start + (size_t)i * l.inner] = order[i];
                }
            }
            Gpu ga(a), gv(a.size());
            GpuInts gi(a.size());
            run(ga, gv, gi, l);
            e = std::max({e, worst(gv.get(), want), worst(gi.get(), from)});
        }
        report(desc ? "sort desc" : "sort", f, e);

        k = desc ? "topk" : "topk_smallest";
        Gpu tx(fx.vec(k + ".x")), tdy(fx.vec(k + ".dy")), values(tdy.n), sv(tx.n), tdx(Vec(tx.n, 0.0f));
        GpuInts ti(tdy.n), si(tx.n);
        if (desc) topk<true>(tx, 3, values, ti, sv, si, seven);
        else topk<false>(tx, 3, values, ti, sv, si, seven);
        scatter_add(tdy, ti, tdx, seven, 3);
        report(k.c_str(), std::max({worst(values.get(), fx.ref(k + ".y")), worst(ti.get(), fx.ref(k + ".index")),
                                    worst(tdx.get(), fx.ref(k + ".dx"))}), 0.0);
    }

    printf("\n%-14s %-10s %-16s\n", "sort", "bitonic ms", "cub radix sort ms");
    const Layout timed[] = {{16384, 64, 1}, {1024, 1024, 1}, {1, 1 << 20, 1}, {1, 1024, 1024}};
    for (Layout l : timed) {
        size_t n = l.all();
        Gpu x(uniform(n, -1, 1, 1)), v(n);
        GpuInts i(n), from(n);
        printf("%6d x %-7d %-10.3f ", (int)l.lines(), l.size, time_ms([&] { sort<false>(x, v, i, l); }, 5));
        if (l.outer == 1 && l.inner == 1) {
            // cub sorts one array of pairs
            size_t bytes = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, bytes, (float *)x, (float *)v, (int *)from, (int *)i, (int)n);
            void *temp;
            CUDA_CHECK(cudaMalloc(&temp, bytes));
            printf("%-10.3f", time_ms([&] { cub::DeviceRadixSort::SortPairs(temp, bytes, (float *)x, (float *)v, (int *)from, (int *)i, (int)n); }, 5));
            CUDA_CHECK(cudaFree(temp));
        }
        printf("%s\n", l.inner > 1 ? "first axis" : "");
    }
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
