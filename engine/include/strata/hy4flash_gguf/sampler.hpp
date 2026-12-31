// Host sampler for a single row of logits - the shared GGUF-family implementation.
// Forwarding header: keep the strata/hy4flash_gguf include paths working for the engine
// sources and their patch seams (docs/XING4_CODE_REUSE_ANALYSIS.md).
#pragma once

#include "strata/gguf_common/sampler.hpp"

namespace strata::hy4_flash {
using SamplerConfig = gguf_common::SamplerConfig;
using Sampler = gguf_common::Sampler;
using gguf_common::sampler_config_from_args;   // the implementation lives in gguf_common (src/gguf_common/sampler.cpp)
using gguf_common::sampler_describe;
}  // namespace strata::hy4_flash
