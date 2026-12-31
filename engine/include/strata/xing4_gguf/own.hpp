// Strata's own device kernels for the Xing4.0-29B-A4B GGUF engine (clean-room: written from the model's maths and the
// block-format spec, not from llama.cpp / ggml code). Namespace strata::xing4_0::own.
#pragma once

#include <cstdint>

// A pause inside a single-thread doorbell wait. __nanosleep exists from sm_70; on sm_6x the loop simply spins (correct,
// merely busier), which keeps the cuda12 package that serves Pascal buildable.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_XING4_NAP(ns) ((void) 0)
#else
#define STRATA_XING4_NAP(ns) __nanosleep(ns)
#endif

#include <atomic>
#include "strata/gguf_common/own/kernels.hpp"
#include "strata/gguf_common/own/device.hpp"   // compute_major/compute_minor/sm_count
#include "strata/gguf_common/own/act_quant.cuh"  // quantize_act
#include "strata/gguf_common/own/iq4_xs.cuh"     // the codebook/lookups (below's alias needs it defined)


namespace strata::xing4_0::own {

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
namespace iq4_xs = strata::gguf_common::own::iq4_xs;   // the codebook/lookups (include/strata/gguf_common/own/iq4_xs.cuh)

// router_sigmoid_supported / router_sigmoid: shared implementations (src/gguf_common/own/router.cu,
// k a kernel argument so top-4 and top-16 families share one binary).


}  // namespace strata::xing4_0::own
