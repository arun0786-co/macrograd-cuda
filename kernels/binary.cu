// two-input ops with broadcasting, as in macrograd: add, sub, mul, div, maximum, minimum
// and where.
//   forward:  y[i] = f(a[i], b[i])
//   backward: da[i] += dy[i] * df/da,  db[i] += dy[i] * df/db
// a and b can have different shapes, lined up from the right: a dim of size 1 is repeated.
// no copies are made for that. each input gets a stride per dim, 0 where it is repeated, and
// the position in a or b is the sum of index * stride over the dims (up to 4).
//
// backward has to add up the grads of all the outputs a repeated value went into. those are
// in different threads, so that input's grad is added with atomicAdd. an input that isn't
// repeated has one output per value and gets a plain add. the order in which atomics run
// changes the rounding, so grads of a repeated input can differ in the last bits from run to
// run.
//
// when both shapes are equal the position is just i, and the kernels skip the index
// arithmetic (SAME = true).
//
// checked against macrograd (tests/binary_macrograd.txt, from tests/make_binary_fixture.py)
// and on bigger shapes against a CPU version in double.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/binary.cu -o build/binary && ./build/binary

#include "check.h"

struct Add {
    __device__ static float forward(float a, float b) { return a + b; }
    __device__ static float da(float, float) { return 1.0f; }
    __device__ static float db(float, float) { return 1.0f; }
};

struct Sub {
    __device__ static float forward(float a, float b) { return a - b; }
    __device__ static float da(float, float) { return 1.0f; }
    __device__ static float db(float, float) { return -1.0f; }
};

struct Mul {
    __device__ static float forward(float a, float b) { return a * b; }
    __device__ static float da(float, float b) { return b; }
    __device__ static float db(float a, float) { return a; }
};

struct Div {
    __device__ static float forward(float a, float b) { return a / b; }
    __device__ static float da(float, float b) { return 1.0f / b; }
    __device__ static float db(float a, float b) { return -a / b / b; }  // b * b could overflow
};

// the kept side gets the grad, and on a tie each side gets half
struct Maximum {
    __device__ static float forward(float a, float b) { return a > b ? a : b; }
    __device__ static float da(float a, float b) { return a > b ? 1.0f : a == b ? 0.5f : 0.0f; }
    __device__ static float db(float a, float b) { return 1.0f - da(a, b); }
};

struct Minimum {
    __device__ static float forward(float a, float b) { return a < b ? a : b; }
    __device__ static float da(float a, float b) { return a < b ? 1.0f : a == b ? 0.5f : 0.0f; }
    __device__ static float db(float a, float b) { return 1.0f - da(a, b); }
};

const int DIMS = 4;

struct Shape {
    int d[DIMS];  // shorter shapes have 1s in front
    size_t size() const { return (size_t)d[0] * d[1] * d[2] * d[3]; }
    bool operator==(const Shape &o) const { return std::equal(d, d + DIMS, o.d); }
};

// the output's dims, and the strides of an input over them
struct Layout {
    int d[DIMS];
    size_t stride[DIMS];
    __host__ __device__ size_t at(size_t i) const {
        size_t p = 0;
        for (int k = DIMS - 1; k > 0; k--) {
            p += i % d[k] * stride[k];
            i /= d[k];
        }
        return p + i * stride[0];
    }
};

Layout layout(const Shape &in, const Shape &out) {
    Layout l;
    size_t stride = 1;
    for (int k = DIMS - 1; k >= 0; k--) {
        l.d[k] = out.d[k];
        l.stride[k] = in.d[k] == 1 ? 0 : stride;
        stride *= in.d[k];
    }
    return l;
}

Shape broadcast(const Shape &a, const Shape &b) {
    Shape out;
    for (int k = 0; k < DIMS; k++) {
        if (a.d[k] != b.d[k] && a.d[k] != 1 && b.d[k] != 1) {
            fprintf(stderr, "shapes don't broadcast: %d and %d in dim %d\n", a.d[k], b.d[k], k);
            exit(1);
        }
        out.d[k] = a.d[k] == 1 ? b.d[k] : a.d[k];
    }
    return out;
}

template <typename Op, bool SAME>
__global__ void binary_forward(const float *a, const float *b, float *y, Layout la, Layout lb, size_t n) {
    GRID_STRIDE(i, n) {
        y[i] = Op::forward(a[SAME ? i : la.at(i)], b[SAME ? i : lb.at(i)]);
    }
}

__device__ void add_to(float *p, float v, bool shared) {
    if (shared) {
        atomicAdd(p, v);
    } else {
        *p += v;
    }
}

// a_shared says several outputs use the same value of a, so its grad needs atomics
template <typename Op, bool SAME>
__global__ void binary_backward(const float *a, const float *b, const float *dy, float *da, float *db, Layout la,
                                Layout lb, bool a_shared, bool b_shared, size_t n) {
    GRID_STRIDE(i, n) {
        size_t pa = SAME ? i : la.at(i), pb = SAME ? i : lb.at(i);
        float x = a[pa], z = b[pb], g = dy[i];
        add_to(da + pa, g * Op::da(x, z), !SAME && a_shared);
        add_to(db + pb, g * Op::db(x, z), !SAME && b_shared);
    }
}

template <typename Op>
void forward(const float *a, const float *b, float *y, const Shape &sa, const Shape &sb) {
    Shape out = broadcast(sa, sb);
    size_t n = out.size();
    if (sa == sb) {
        binary_forward<Op, true><<<blocks_for(n), THREADS>>>(a, b, y, {}, {}, n);
    } else {
        binary_forward<Op, false><<<blocks_for(n), THREADS>>>(a, b, y, layout(sa, out), layout(sb, out), n);
    }
}

template <typename Op>
void backward(const float *a, const float *b, const float *dy, float *da, float *db, const Shape &sa,
              const Shape &sb) {
    Shape out = broadcast(sa, sb);
    size_t n = out.size();
    if (sa == sb) {
        binary_backward<Op, true><<<blocks_for(n), THREADS>>>(a, b, dy, da, db, {}, {}, false, false, n);
    } else {
        binary_backward<Op, false><<<blocks_for(n), THREADS>>>(a, b, dy, da, db, layout(sa, out), layout(sb, out),
                                                               sa.size() != n, sb.size() != n, n);
    }
}

// where(cond, a, b): a where cond isn't 0, b elsewhere. each output comes from one side, and
// that side gets the grad. all three broadcast. cond gets no grad
__global__ void where_forward(const float *c, const float *a, const float *b, float *y, Layout lc, Layout la,
                              Layout lb, size_t n) {
    GRID_STRIDE(i, n) {
        y[i] = c[lc.at(i)] != 0.0f ? a[la.at(i)] : b[lb.at(i)];
    }
}

__global__ void where_backward(const float *c, const float *dy, float *da, float *db, Layout lc, Layout la,
                               Layout lb, bool a_shared, bool b_shared, size_t n) {
    GRID_STRIDE(i, n) {
        if (c[lc.at(i)] != 0.0f) {
            add_to(da + la.at(i), dy[i], a_shared);
        } else {
            add_to(db + lb.at(i), dy[i], b_shared);
        }
    }
}

void where(const float *c, const float *a, const float *b, float *y, const Shape &sc, const Shape &sa,
           const Shape &sb) {
    Shape out = broadcast(broadcast(sc, sa), sb);
    size_t n = out.size();
    where_forward<<<blocks_for(n), THREADS>>>(c, a, b, y, layout(sc, out), layout(sa, out), layout(sb, out), n);
}

void where_back(const float *c, const float *dy, float *da, float *db, const Shape &sc, const Shape &sa,
                const Shape &sb) {
    Shape out = broadcast(broadcast(sc, sa), sb);
    size_t n = out.size();
    where_backward<<<blocks_for(n), THREADS>>>(c, dy, da, db, layout(sc, out), layout(sa, out), layout(sb, out),
                                               sa.size() != n, sb.size() != n, n);
}

#ifndef MACROGRAD_NO_MAIN
// the CPU version walks the output with one loop per dim and finds each input's value by
// clamping the index to the input's own dims
size_t clamped(const Shape &s, const int *at) {
    size_t p = 0;
    for (int k = 0; k < DIMS; k++) p = p * s.d[k] + std::min(at[k], s.d[k] - 1);
    return p;
}

template <typename F>
void each(const Shape &out, F f) {
    int at[DIMS];
    size_t i = 0;
    for (at[0] = 0; at[0] < out.d[0]; at[0]++)
        for (at[1] = 0; at[1] < out.d[1]; at[1]++)
            for (at[2] = 0; at[2] < out.d[2]; at[2]++)
                for (at[3] = 0; at[3] < out.d[3]; at[3]++) f(i++, at);
}

Vec whole(size_t n, unsigned seed) {
    Vec v = uniform(n, -9, 9, seed);
    for (float &x : v) x = roundf(x);
    return v;
}

struct Case {
    double (*f)(double, double), (*da)(double, double), (*db)(double, double);
};

const Shape FA = {1, 2, 3, 4}, FB = {1, 1, 3, 1}, FC = {1, 2, 1, 4};  // the fixture's shapes

template <typename Op>
bool check(const Fixture &fx, const std::string &name, const Case &c) {
    double fixture = 0.0;
    // same shapes, then b repeated, then a repeated
    struct { const char *suffix; Shape a, b; } runs[] = {{"", FA, FA}, {"_b", FA, FB}, {"_a", FB, FC}};
    for (auto &r : runs) {
        std::string k = name + r.suffix;
        Gpu a(fx.vec(k + ".a")), b(fx.vec(k + ".b")), dy(fx.vec(k + ".dy")), y(dy.n);
        Gpu da(Vec(a.n, 0.0f)), db(Vec(b.n, 0.0f));
        forward<Op>(a, b, y, r.a, r.b);
        backward<Op>(a, b, dy, da, db, r.a, r.b);
        fixture = std::max({fixture, worst(y.get(), fx.ref(k + ".y")), worst(da.get(), fx.ref(k + ".da")),
                            worst(db.get(), fx.ref(k + ".db"))});
    }

    struct { Shape a, b; } big[] = {{{1, 1, 1, 1000003}, {1, 1, 1, 1000003}},
                                    {{7, 31, 65, 129}, {1, 31, 1, 129}},
                                    {{7, 1, 65, 1}, {1, 31, 1, 129}},
                                    {{1, 1, 1, 1}, {3, 1, 1, 70001}}};
    double err = 0.0;
    for (auto &r : big) {
        Shape out = broadcast(r.a, r.b);
        // a in quarters, b from 1/2, 1, 2 and 4, and whole numbers for dy: maximum and minimum
        // see ties, and every product, quotient and sum is exact in float, so the results have
        // to match to the bit and a single lost update in a sum of 200000 shows
        Vec a = uniform(r.a.size(), 0.5f, 4, 1), b = uniform(r.b.size(), -1.5f, 2.5f, 2);
        for (float &v : a) v = roundf(v * 4) / 4;
        for (float &v : b) v = exp2f(roundf(v));
        Vec dy = whole(out.size(), 3), da0 = whole(a.size(), 4), db0 = whole(b.size(), 5);
        Ref y(out.size()), da(da0.begin(), da0.end()), db(db0.begin(), db0.end());
        each(out, [&](size_t i, const int *at) {
            size_t p = clamped(r.a, at), q = clamped(r.b, at);
            y[i] = c.f(a[p], b[q]);
            da[p] += dy[i] * c.da(a[p], b[q]);
            db[q] += dy[i] * c.db(a[p], b[q]);
        });
        Gpu ga(a), gb(b), gdy(dy), gy(out.size()), gda(da0), gdb(db0);
        forward<Op>(ga, gb, gy, r.a, r.b);
        backward<Op>(ga, gb, gdy, gda, gdb, r.a, r.b);
        err = std::max({err, worst(gy.get(), y), worst(gda.get(), da), worst(gdb.get(), db)});
    }

    // times: equal shapes, and an (R, C) with a (C,) repeated over the rows
    Shape s = {1, 1, 4096, 4096}, row = {1, 1, 1, 4096};
    size_t n = s.size();
    Gpu a(uniform(n, 1, 2, 1)), b(uniform(n, 1, 2, 2)), y(n), dy(uniform(n, -1, 1, 3)), da(Vec(n, 0.0f)), db(Vec(n, 0.0f));
    float t[] = {time_ms([&] { forward<Op>(a, b, y, s, s); }), time_ms([&] { backward<Op>(a, b, dy, da, db, s, s); }),
                 time_ms([&] { forward<Op>(a, b, y, s, row); }), time_ms([&] { backward<Op>(a, b, dy, da, db, s, row); }, 5)};
    bool ok = fixture < 2e-6 && err == 0.0;
    printf("%-9s %-10.1e %-9.1e %-8.3f %-8.3f %-9.3f %-9.3f %s\n", name.c_str(), fixture, err, t[0], t[1], t[2], t[3],
           ok ? "" : "MISMATCH");
    return ok;
}

bool check_where(const Fixture &fx) {
    double fixture = 0.0;
    {
        Gpu c(fx.vec("where.c")), a(fx.vec("where.a")), b(fx.vec("where.b")), dy(fx.vec("where.dy")), y(dy.n);
        Gpu da(Vec(a.n, 0.0f)), db(Vec(b.n, 0.0f));
        where(c, a, b, y, FC, FA, FB);
        where_back(c, dy, da, db, FC, FA, FB);
        fixture = std::max({worst(y.get(), fx.ref("where.y")), worst(da.get(), fx.ref("where.da")),
                            worst(db.get(), fx.ref("where.db"))});
    }
    Shape sc = {7, 1, 65, 129}, sa = {7, 31, 65, 129}, sb = {1, 31, 1, 1}, out = sa;
    Vec c = uniform(sc.size(), -1, 1, 1), a = uniform(sa.size(), -1, 1, 2), b = uniform(sb.size(), -1, 1, 3);
    for (float &v : c) v = v > 0.2f ? 0.0f : v;  // nonzero, negative too, counts as true
    Vec dy = whole(out.size(), 4), da0 = whole(a.size(), 5), db0 = whole(b.size(), 6);
    Ref y(out.size()), da(da0.begin(), da0.end()), db(db0.begin(), db0.end());
    each(out, [&](size_t i, const int *at) {
        size_t p = clamped(sa, at), q = clamped(sb, at);
        bool pick = c[clamped(sc, at)] != 0.0f;
        y[i] = pick ? a[p] : b[q];
        (pick ? da[p] : db[q]) += dy[i];
    });
    Gpu gc(c), ga(a), gb(b), gdy(dy), gy(out.size()), gda(da0), gdb(db0);
    where(gc, ga, gb, gy, sc, sa, sb);
    where_back(gc, gdy, gda, gdb, sc, sa, sb);
    double err = std::max({worst(gy.get(), y), worst(gda.get(), da), worst(gdb.get(), db)});
    bool ok = fixture < 2e-6 && err == 0.0;
    printf("%-9s %-10.1e %-9.1e %s\n", "where", fixture, err, ok ? "" : "MISMATCH");
    return ok;
}

int main() {
    print_gpu();
    Fixture fx("tests/binary_macrograd.txt");
    printf("times for (4096, 4096) with an equal shape and with a (4096,) row, ms\n");
    printf("%-9s %-10s %-9s %-8s %-8s %-9s %-9s\n", "op", "macrograd", "cpu err", "fwd", "bwd", "fwd row", "bwd row");
    bool ok = true;
    auto one = [](double, double) { return 1.0; };
    ok &= check<Add>(fx, "add", {[](double a, double b) { return a + b; }, one, one});
    ok &= check<Sub>(fx, "sub", {[](double a, double b) { return a - b; }, one, [](double, double) { return -1.0; }});
    ok &= check<Mul>(fx, "mul", {[](double a, double b) { return a * b; }, [](double, double b) { return b; },
                                 [](double a, double) { return a; }});
    ok &= check<Div>(fx, "div", {[](double a, double b) { return a / b; }, [](double, double b) { return 1 / b; },
                                 [](double a, double b) { return -a / (b * b); }});
    ok &= check<Maximum>(fx, "maximum", {[](double a, double b) { return std::max(a, b); },
                                         [](double a, double b) { return a == b ? 0.5 : (double)(a > b); },
                                         [](double a, double b) { return a == b ? 0.5 : (double)(a < b); }});
    ok &= check<Minimum>(fx, "minimum", {[](double a, double b) { return std::min(a, b); },
                                         [](double a, double b) { return a == b ? 0.5 : (double)(a < b); },
                                         [](double a, double b) { return a == b ? 0.5 : (double)(a > b); }});
    ok &= check_where(fx);
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
