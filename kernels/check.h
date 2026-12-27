// what the tests of the newer kernel files share: arrays on the GPU that notice writes past
// their end, macrograd's numbers from tests/*.txt, error measures and a timer.
#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "common.h"

typedef std::vector<float> Vec;
typedef std::vector<double> Ref;

// a float array on the GPU with 64 marked values behind it. get() copies it back and stops
// if a kernel wrote over the marks. reads past the end see the mark, which is far off any
// real value, so they show up as a wrong result
struct Gpu {
    static constexpr float MARK = 1.5e7f;
    static constexpr int GUARD = 64;
    float *p;
    size_t n;
    explicit Gpu(const Vec &v) : n(v.size()) {
        CUDA_CHECK(cudaMalloc(&p, (n + GUARD) * sizeof(float)));
        Vec all(v);
        all.resize(n + GUARD, MARK);
        CUDA_CHECK(cudaMemcpy(p, all.data(), all.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    // filled with nan, for outputs: a value the kernel never writes can't pass
    explicit Gpu(size_t n) : Gpu(Vec(n, NAN)) {}
    Gpu(const Gpu &) = delete;
    ~Gpu() { cudaFree(p); }
    operator float *() const { return p; }
    Vec get() const {
        CUDA_CHECK(cudaGetLastError());
        Vec all(n + GUARD);
        CUDA_CHECK(cudaMemcpy(all.data(), p, all.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = n; i < all.size(); i++) {
            if (all[i] != MARK) {
                printf("a kernel wrote %zu values past the end of an array of %zu\n", i - n + 1, n);
                exit(1);
            }
        }
        all.resize(n);
        return all;
    }
};

// the largest error, relative for big values and absolute for small ones. nan and a wrong
// size count as infinitely wrong
inline double worst(const Vec &got, const Ref &want) {
    if (got.size() != want.size()) return INFINITY;
    double w = 0.0;
    for (size_t i = 0; i < got.size(); i++) {
        if ((double)got[i] == want[i]) continue;  // equal infinities too
        double e = std::fabs(got[i] - want[i]) / (1.0 + std::fabs(want[i]));
        w = e >= 0.0 ? std::max(w, e) : INFINITY;
    }
    return w;
}

// macrograd's numbers: one array per line, its name and then its values
struct Fixture {
    std::string path;
    std::map<std::string, Ref> arrays;
    explicit Fixture(const std::string &path) : path(path) {
        std::ifstream f(path);
        std::string line, name, word;
        while (std::getline(f, line)) {
            std::istringstream s(line);
            s >> name;
            Ref &a = arrays[name];
            while (s >> word) a.push_back(strtod(word.c_str(), nullptr));
        }
        if (arrays.empty()) {
            printf("can't read %s, run this from the repo root\n", path.c_str());
            exit(1);
        }
    }
    const Ref &ref(const std::string &name) const {
        auto it = arrays.find(name);
        if (it == arrays.end()) {
            printf("no %s in %s\n", name.c_str(), path.c_str());
            exit(1);
        }
        return it->second;
    }
    Vec vec(const std::string &name) const { return Vec(ref(name).begin(), ref(name).end()); }
};

// backward adds into grads, so tests start them at 1 and take the 1 off again: a kernel that
// overwrites them is then off by 1
inline Vec ones(size_t n) { return Vec(n, 1.0f); }
inline Vec minus_one(Vec v) {
    for (float &x : v) x -= 1.0f;
    return v;
}

inline Vec uniform(size_t n, float low, float high, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(low, high);
    Vec v(n);
    for (float &x : v) x = d(rng);
    return v;
}

// milliseconds per launch, after one launch to warm up
template <typename F>
float time_ms(F launch, int iters = 50) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    launch();
    CUDA_CHECK(cudaEventRecord(start));
    for (int it = 0; it < iters; it++) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / iters;
}

inline double gbs(double bytes, float ms) { return bytes / (ms * 1e-3) / 1e9; }

inline void print_gpu() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("gpu: %s\n", prop.name);
}

const int THREADS = 256;

// blocks for a grid-stride loop over n values: enough to fill the GPU several times over,
// and no more than the values need
inline int blocks_for(size_t n) {
    static int sms = 0;
    if (sms == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    }
    return (int)std::max((size_t)1, std::min((n + THREADS - 1) / THREADS, (size_t)sms * 8));
}

// the loop itself: every thread walks over positions i = its own, + all threads, ...
#define GRID_STRIDE(i, n) \
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (size_t)gridDim.x * blockDim.x)
