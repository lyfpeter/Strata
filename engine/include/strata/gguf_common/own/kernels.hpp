// The kernel contracts of the GGUF engine families' shared `own` primitives (rms_norm, router).
// Both xing4_gguf and hy4flash_gguf declared these in their own families' `own.hpp`; the
// implementations now live here, so the shared contract lives here too. The family headers
// keep their copies of everything family-specific (the NAP macro, the topology guards).
#pragma once

#include <cstdint>

namespace strata::gguf_common::own {

/// out[r][c] = x[r][c] * rsqrt(mean_c(x[r][c]^2) + eps) * (w ? w[c] : 1) for `rows` rows of `cols` floats.
/// `out` may be `x` (in place). fp32 throughout; the sum of squares is a fixed-shape reduction (one block a row), so a
/// row's bits do not depend on `rows` or on the launch.
void rms_norm_block(const float* x, const float* w, float* out, std::int64_t rows, std::int64_t cols, float eps,
                    void* stream);

/// In place, weighted: `rms_norm_block(x, w, x, ...)`. (Kept as the name the call sites already use.)
void rms_norm_weighted_wide(float* x, const float* w, std::int64_t rows, std::int64_t cols, float eps, void* stream);

/// The sigmoid-gated router with a selection bias.  Defined by the model, not by any implementation:
///   p_e = 1 / (1 + exp(-logit_e));   rank experts by p_e + bias_e (bias == nullptr: 0), larger first, an exact tie in
///   float32 going to the LOWER expert index;   the k best, best first, are ids[t*k + r];
///   weights[t*k + r] = p_{id_r} / max(sum_r p_{id_r}, 2^-14) * scale   (the UNBIASED p; scale 0 behaves as 1).
/// True for 1 <= k <= 16 and k <= n_expert <= 4096 (the shared kernel takes k as an argument, so it serves
/// top-4 families and top-16 families alike).
bool router_sigmoid_supported(int n_expert, int k);

/// `logits` [n_tok, n_expert] F32; outputs `ids` int32 [n_tok, k], `weights` F32 [n_tok, k]. One block a row: a row's
/// result does not depend on the other rows or the launch. No allocation, no synchronisation; invalid use throws
/// std::invalid_argument.
void router_sigmoid(const float* logits, const float* bias, std::int32_t* ids, float* weights, int n_expert, int k,
                    int n_tok, float scale, void* stream);

}  // namespace strata::gguf_common::own
