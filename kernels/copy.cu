// the ops that only move values around: permute, transpose, flip, slices (split, chunk),
// concat, stack, pad, roll, expand, repeat, tril and triu. reshape, squeeze, unsqueeze and
// flatten don't touch the values, so they need no kernel.
//
// all of them but the triangles are the same loop. each side is described by where it starts
// and a stride per dim, and the kernel copies
//   to[to.start + sum i_k * to.stride_k] = from[from.start + sum i_k * from.stride_k]
// for every index (i_0, i_1, ...) of some box:
//   permute        the strides of x in another order
//   flip           a negative stride, starting from the other end
//   slice          a start, and a stride times the step
//   concat, stack  one copy per input, each with its own start in the output
//   pad            fill the output, then one copy to the middle
//   roll           two copies, the part that moves up and the part that wraps around
//   expand         a stride of 0 in x
//   repeat         a dim for the copies next to every dim, with a stride of 0 in x
//
// backward is the same kernel with the sides swapped, adding instead of writing: every
// value's grad goes back the way the value came. where x's stride is 0 many grads land on one
// spot, so those go through atomicAdd.
//
// checked against macrograd (tests/copy_macrograd.txt, from tests/make_copy_fixture.py) and on
// bigger shapes against plain loops on the CPU, where the values must match to the bit.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/copy.cu -o build/copy && ./build/copy

#include "check.h"

const int DIMS = 6;

// one side of a copy
struct Side {
    long long start = 0;
    long long stride[DIMS] = {0, 0, 0, 0, 0, 0};
};

struct Copy {
    int nd = 0;
    int size[DIMS];
    Side in, out;
    size_t count() const {
        size_t n = 1;
        for (int k = 0; k < nd; k++) n *= size[k];
        return n;
    }
    // whether several positions of the box share one value of x
    bool repeats() const {
        for (int k = 0; k < nd; k++) {
            if (size[k] > 1 && in.stride[k] == 0) return true;
        }
        return false;
    }
};

// BACK swaps the sides and adds
template <bool BACK, bool ATOMIC>
__global__ void copy_kernel(const float *from, float *to, Copy c, size_t n) {
    GRID_STRIDE(i, n) {
        long long p = c.in.start, q = c.out.start;
        size_t rest = i;
        for (int k = c.nd - 1; k >= 0; k--) {
            // the first dim is what's left, no division needed
            size_t at = k > 0 ? rest % c.size[k] : rest;
            if (k > 0) rest /= c.size[k];
            p += (long long)at * c.in.stride[k];
            q += (long long)at * c.out.stride[k];
        }
        if (!BACK) {
            to[q] = from[p];
        } else if (ATOMIC) {
            atomicAdd(to + p, from[q]);
        } else {
            to[p] += from[q];
        }
    }
}

__global__ void fill_kernel(float *y, float value, size_t n) {
    GRID_STRIDE(i, n) {
        y[i] = value;
    }
}

typedef std::vector<int> Dims;

size_t size_of(const Dims &d) {
    size_t n = 1;
    for (int v : d) n *= v;
    return n;
}

std::vector<long long> strides(const Dims &d) {
    std::vector<long long> s(d.size());
    long long n = 1;
    for (int k = (int)d.size() - 1; k >= 0; k--) {
        s[k] = n;
        n *= d[k];
    }
    return s;
}

// an op is the list of copies that builds its output from one input
typedef std::vector<Copy> Plan;

void forward(const float *x, float *y, const Plan &plan) {
    for (const Copy &c : plan) {
        size_t n = c.count();
        if (n) copy_kernel<false, false><<<blocks_for(n), THREADS>>>(x, y, c, n);
    }
}

void backward(const float *dy, float *dx, const Plan &plan) {
    for (const Copy &c : plan) {
        size_t n = c.count();
        if (n == 0) continue;
        if (c.repeats()) {
            copy_kernel<true, true><<<blocks_for(n), THREADS>>>(dy, dx, c, n);
        } else {
            copy_kernel<true, false><<<blocks_for(n), THREADS>>>(dy, dx, c, n);
        }
    }
}

// a copy of a box where both sides are laid out row by row
Copy whole(const Dims &box, const Dims &in, const Dims &out) {
    if (box.size() > DIMS) {
        fprintf(stderr, "at most %d dims\n", DIMS);
        exit(1);
    }
    Copy c;
    c.nd = box.size();
    auto si = strides(in), so = strides(out);
    for (int k = 0; k < c.nd; k++) {
        c.size[k] = box[k];
        c.in.stride[k] = si[k];
        c.out.stride[k] = so[k];
    }
    return c;
}

// output dim k is dim dims[k] of x
Plan permute(const Dims &x, const Dims &dims) {
    Dims out;
    for (int d : dims) out.push_back(x[d]);
    Copy c = whole(out, out, out);
    auto s = strides(x);
    for (size_t k = 0; k < dims.size(); k++) c.in.stride[k] = s[dims[k]];
    return {c};
}

Plan flip(const Dims &x, const Dims &dims) {
    Copy c = whole(x, x, x);
    for (int d : dims) {
        c.in.start += (x[d] - 1) * c.in.stride[d];
        c.in.stride[d] = -c.in.stride[d];
    }
    return {c};
}

// count values along an axis from start, step apart, as x[start::step]. split and chunk are
// slices with step 1
Plan slice(const Dims &x, int axis, int start, int count, int step) {
    Dims out = x;
    out[axis] = count;
    Copy c = whole(out, x, out);
    c.in.start = start * c.in.stride[axis];
    c.in.stride[axis] *= step;
    return {c};
}

// one input of a concat: x goes to position at along the axis of an output of size total.
// stack is a concat of inputs with an extra dim of 1
Plan concat_part(const Dims &x, int axis, int at, int total) {
    Dims out = x;
    out[axis] = total;
    Copy c = whole(x, x, out);
    c.out.start = at * c.out.stride[axis];
    return {c};
}

// before[k] values in front of dim k. the caller fills the output with the border's value first
Plan pad(const Dims &x, const Dims &before, const Dims &after) {
    Dims out = x;
    for (size_t k = 0; k < x.size(); k++) out[k] += before[k] + after[k];
    Copy c = whole(x, x, out);
    for (size_t k = 0; k < x.size(); k++) c.out.start += before[k] * c.out.stride[k];
    return {c};
}

void fill(float *y, float value, size_t n) { fill_kernel<<<blocks_for(n), THREADS>>>(y, value, n); }

// value k along the axis goes to (k + shift) mod size
Plan roll(const Dims &x, int shift, int axis) {
    int n = x[axis];
    shift = (shift % n + n) % n;
    Dims stay = x, wrap = x;
    stay[axis] = n - shift;
    wrap[axis] = shift;
    Copy a = whole(stay, x, x), b = whole(wrap, x, x);
    a.out.start = shift * a.out.stride[axis];
    b.in.start = (n - shift) * b.in.stride[axis];
    return {a, b};
}

// x has as many dims as out, with 1 where it repeats
Plan expand(const Dims &x, const Dims &out) {
    Copy c = whole(out, x, out);
    for (size_t k = 0; k < x.size(); k++) {
        if (x[k] == 1) c.in.stride[k] = 0;
    }
    return {c};
}

// times[k] copies of x along dim k, one after another
Plan repeat(const Dims &x, const Dims &times) {
    Dims box, in, out;
    for (size_t k = 0; k < x.size(); k++) {
        box.insert(box.end(), {times[k], x[k]});
    }
    Copy c = whole(box, box, box);
    auto s = strides(x);
    for (size_t k = 0; k < x.size(); k++) {
        c.in.stride[2 * k] = 0;
        c.in.stride[2 * k + 1] = s[k];
    }
    return {c};
}

// ---- tril and triu ----

// keeps row r, column c of the last two dims where c - r <= k (LOWER) or >= k, 0 elsewhere.
// backward keeps the same ones of dy
template <bool LOWER, bool ADD>
__global__ void triangle_kernel(const float *x, float *y, int R, int C, int k, size_t n) {
    GRID_STRIDE(i, n) {
        int c = i % C, r = i / C % R;
        bool keep = LOWER ? c - r <= k : c - r >= k;
        if (ADD) {
            if (keep) y[i] += x[i];
        } else {
            y[i] = keep ? x[i] : 0.0f;
        }
    }
}

template <bool LOWER>
void triangle(const float *x, float *y, int R, int C, int k, size_t n) {
    triangle_kernel<LOWER, false><<<blocks_for(n), THREADS>>>(x, y, R, C, k, n);
}

template <bool LOWER>
void triangle_backward(const float *dy, float *dx, int R, int C, int k, size_t n) {
    triangle_kernel<LOWER, true><<<blocks_for(n), THREADS>>>(dy, dx, R, C, k, n);
}

#ifndef MACROGRAD_NO_MAIN
const float BORDER = 0.5f;

// y and dx of a plan on the GPU against wanted ones
double run(const Vec &x, const Vec &dy, const Vec &dx0, const Plan &plan, const Ref &y, const Ref &dx) {
    Gpu gx(x), gdy(dy), gy(dy.size()), gdx(dx0);
    fill(gy, BORDER, gy.n);
    forward(gx, gy, plan);
    backward(gdy, gdx, plan);
    return std::max(worst(gy.get(), y), worst(gdx.get(), dx));
}

double fixture_case(const Fixture &fx, const std::string &k, const Plan &plan) {
    Vec x = fx.vec(k + ".x");
    return run(x, fx.vec(k + ".dy"), Vec(x.size(), 0.0f), plan, fx.ref(k + ".y"), fx.ref(k + ".dx"));
}

// big shapes: source(position in the output, as an index per dim) says where in x the value
// comes from, or -1 for the border. the values are whole numbers, so sums are exact
template <typename F>
double big_case(const Dims &x, const Dims &out, const Plan &plan, F source) {
    size_t n = size_of(x), m = size_of(out);
    Vec v = uniform(n, -99, 99, 1), dy = uniform(m, -9, 9, 2), dx0 = uniform(n, -9, 9, 3);
    for (Vec *a : {&v, &dy, &dx0}) {
        for (float &f : *a) f = roundf(f);
    }
    Ref y(m), dx(dx0.begin(), dx0.end());
    Dims at(out.size(), 0);
    for (size_t i = 0; i < m; i++) {
        long long p = source(at);
        y[i] = p < 0 ? BORDER : v[p];
        if (p >= 0) dx[p] += dy[i];
        for (int k = (int)out.size() - 1; k >= 0 && ++at[k] == out[k]; k--) at[k] = 0;
    }
    return run(v, dy, dx0, plan, y, dx);
}

int main() {
    print_gpu();
    Fixture fx("tests/copy_macrograd.txt");
    const Dims s = {2, 3, 4}, b = {37, 65, 129}, bs = {65 * 129, 129, 1};
    auto pos = [&](long long i, long long j, long long k) { return i * bs[0] + j * bs[1] + k; };
    bool ok = true;
    printf("%-10s %-10s %-9s\n", "op", "macrograd", "cpu err");
    auto report = [&](const char *name, double f, double e) {
        // macrograd's sums of repeated grads can round, copies can't
        bool good = f < 1e-6 && e == 0.0;
        printf("%-10s %-10.1e %-9.1e %s\n", name, f, e, good ? "" : "MISMATCH");
        ok &= good;
    };

    report("permute", fixture_case(fx, "permute", permute(s, {2, 0, 1})),
           big_case(b, {129, 37, 65}, permute(b, {2, 0, 1}), [&](const Dims &i) { return pos(i[1], i[2], i[0]); }));
    report("transpose", fixture_case(fx, "transpose", permute(s, {0, 2, 1})),
           big_case(b, {37, 129, 65}, permute(b, {0, 2, 1}), [&](const Dims &i) { return pos(i[0], i[2], i[1]); }));
    report("flip", fixture_case(fx, "flip", flip(s, {0, 2})),
           big_case(b, b, flip(b, {0, 2}), [&](const Dims &i) { return pos(36 - i[0], i[1], 128 - i[2]); }));
    report("slice", fixture_case(fx, "slice", slice(s, 2, 1, 2, 2)),
           big_case(b, {37, 21, 129}, slice(b, 1, 2, 21, 3), [&](const Dims &i) { return pos(i[0], 2 + 3 * i[1], i[2]); }));
    report("roll", fixture_case(fx, "roll", roll(s, -5, 1)),
           big_case(b, b, roll(b, 40, 2), [&](const Dims &i) { return pos(i[0], i[1], (i[2] + 129 - 40) % 129); }));
    report("expand", fixture_case(fx, "expand", expand({1, 3, 1}, s)),
           big_case({1, 65, 1}, b, expand({1, 65, 1}, b), [&](const Dims &i) { return (long long)i[1]; }));
    report("repeat", fixture_case(fx, "repeat", repeat(s, {2, 1, 3})),
           big_case(b, {74, 65, 387}, repeat(b, {2, 1, 3}), [&](const Dims &i) { return pos(i[0] % 37, i[1], i[2] % 129); }));

    // the border is BORDER in the fixture too
    report("pad", fixture_case(fx, "pad", pad(s, {0, 1, 2}, {0, 0, 1})),
           big_case(b, {37, 70, 132}, pad(b, {0, 2, 3}, {0, 3, 0}), [&](const Dims &i) {
               bool in = i[1] >= 2 && i[1] < 67 && i[2] >= 3;
               return in ? pos(i[0], i[1] - 2, i[2] - 3) : -1LL;
           }));

    // concat of (2, 3, 4) and (2, 2, 4) along dim 1, and a stack of two (3, 4) along dim 1
    {
        double e = 0.0;
        struct { const char *k; Dims a, b; int axis, at, total; } cs[] = {
            {"concat", {2, 3, 4}, {2, 2, 4}, 1, 3, 5}, {"stack", {3, 1, 4}, {3, 1, 4}, 1, 1, 2}};
        for (auto &c : cs) {
            std::string k = c.k;
            Gpu a(fx.vec(k + ".a")), v(fx.vec(k + ".b")), dy(fx.vec(k + ".dy")), y(dy.n);
            Gpu da(Vec(a.n, 0.0f)), db(Vec(v.n, 0.0f));
            Plan pa = concat_part(c.a, c.axis, 0, c.total), pb = concat_part(c.b, c.axis, c.at, c.total);
            forward(a, y, pa);
            forward(v, y, pb);
            backward(dy, da, pa);
            backward(dy, db, pb);
            e = std::max({worst(y.get(), fx.ref(k + ".y")), worst(da.get(), fx.ref(k + ".da")),
                          worst(db.get(), fx.ref(k + ".db"))});
            report(c.k, e, 0.0);
        }
    }

    auto tri = [&](const char *name, auto fwd, auto bwd, bool lower) {
        std::string k = name;
        Gpu x(fx.vec(k + ".x")), dy(fx.vec(k + ".dy")), y(x.n), dx(Vec(x.n, 0.0f));
        fwd(x, y, 3, 4, -1, x.n);
        bwd(dy, dx, 3, 4, -1, x.n);
        double f = std::max(worst(y.get(), fx.ref(k + ".y")), worst(dx.get(), fx.ref(k + ".dx")));
        size_t n = size_of(b);
        Vec v = uniform(n, -1, 1, 1), g = uniform(n, -1, 1, 2);
        Ref want(n), dwant(n);
        for (size_t i = 0; i < n; i++) {
            int c = i % 129, r = i / 129 % 65;
            bool keep = lower ? c <= r + 7 : c >= r + 7;
            want[i] = keep ? v[i] : 0.0;
            dwant[i] = keep ? 1.0f + g[i] : 1.0;
        }
        Gpu gv(v), gg(g), gy(n), gdx(Vec(n, 1.0f));
        fwd(gv, gy, 65, 129, 7, n);
        bwd(gg, gdx, 65, 129, 7, n);
        report(name, f, std::max(worst(gy.get(), want), worst(gdx.get(), dwant)));
    };
    tri("tril", triangle<true>, triangle_backward<true>, true);
    tri("triu", triangle<false>, triangle_backward<false>, false);

    printf("\n(256, 256, 256), %.0f MB in\n%-22s %-8s %-9s %-8s\n", 4.0 * (1 << 24) / 1e6, "op", "fwd ms", "fwd GB/s", "bwd ms");
    const Dims t = {256, 256, 256}, row = {1, 1, 256};
    size_t n = size_of(t);
    Gpu x(uniform(n, -1, 1, 1)), y(n), dx(Vec(n, 0.0f));
    auto timing = [&](const char *name, const Plan &p) {
        float f = time_ms([&] { forward(x, y, p); }), bw = time_ms([&] { backward(x, dx, p); }, 5);
        printf("%-22s %-8.3f %-9.1f %-8.3f\n", name, f, gbs(8.0 * n, f), bw);
    };
    timing("flip the last dim", flip(t, {2}));
    timing("roll the last dim", roll(t, 5, 2));
    timing("permute (2, 0, 1)", permute(t, {2, 0, 1}));
    timing("permute (0, 2, 1)", permute(t, {0, 2, 1}));
    timing("expand (1, 1, 256)", expand(row, t));
    float ms = time_ms([&] { CUDA_CHECK(cudaMemcpyAsync(y, x, n * 4, cudaMemcpyDeviceToDevice)); });
    printf("%-22s %-8.3f %-9.1f\n", "cudaMemcpy", ms, gbs(8.0 * n, ms));
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
