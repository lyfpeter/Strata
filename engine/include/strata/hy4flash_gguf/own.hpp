// Strata's own device kernels for the Hy4-Flash GGUF engine (clean-room: written from the model's maths and the
// block-format spec, not from llama.cpp / ggml code). Namespace strata::hy4_flash::own.
#pragma once

#include <cstdint>

// A pause inside a single-thread doorbell wait. __nanosleep exists from sm_70; on sm_6x the loop simply spins (correct,
// merely busier), which keeps the cuda12 package that serves Pascal buildable.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_HY4_NAP(ns) ((void) 0)
#else
#define STRATA_HY4_NAP(ns) __nanosleep(ns)
#endif

#include <atomic>
#include <stdexcept>
#include "strata/gguf_common/own/kernels.hpp"
#include "strata/gguf_common/own/device.hpp"
#include "strata/gguf_common/own/act_quant.cuh"


namespace strata::hy4_flash::own {

/// Acquire load / release store of a flag word shared with another thread or a device (host code; MSVC has no
/// __atomic_* builtins, and its volatile accesses are ordered by the fences here).
template <class T> inline T load_acquire(const volatile T* p) {
#if defined(_MSC_VER)
    const T v = *p;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}
template <class T> inline void store_release(volatile T* p, T x) {
#if defined(_MSC_VER)
    std::atomic_thread_fence(std::memory_order_release);
    *p = x;
#else
    __atomic_store_n(p, x, __ATOMIC_RELEASE);
#endif
}

// The shared `own` implementations (kernels, quantisers, format traits, device helpers) live in
// gguf_common::own; importing that namespace keeps every family call site (own::ActBlock, own::quantize_act,
// own::compute_major, ...) resolving unchanged.
using namespace strata::gguf_common::own;

// rms_norm_block / rms_norm_weighted_wide: shared implementations (src/gguf_common/own/rms_norm.cu),
// brought in by gguf_common/own/kernels.hpp and re-exported here for the family's own:: call sites.

// router_sigmoid_supported / router_sigmoid: shared implementations (src/gguf_common/own/router.cu,
// k a kernel argument so top-4 and top-16 families share one binary). The shared contract accepts any
// 1 <= k <= 16; the Hy4-Flash family's model is top-16 (k == 16), so the family keeps that stricter
// contract here (other k values belong to the softmax path, a different contract).
inline bool router_sigmoid_supported(int n_expert, int k) { return k == 16 && n_expert >= k && n_expert <= 4096; }

inline void router_sigmoid(const float* logits, const float* bias, std::int32_t* ids, float* weights, int n_expert, int k,
                           int n_tok, float scale, void* stream) {
    if (!router_sigmoid_supported(n_expert, k))
        throw std::invalid_argument("router_sigmoid: the Hy4-Flash router contract is k == 16 and 16 <= n_expert <= 4096");
    ::strata::gguf_common::own::router_sigmoid(logits, bias, ids, weights, n_expert, k, n_tok, scale, stream);
}


}  // namespace strata::hy4_flash::own
