// The SwiGLU exponential lives in gguf_common now; family include path kept.
#pragma once
#include "strata/gguf_common/own/swiglu_math.hpp"

namespace strata::hy4_flash::own { using namespace ::strata::gguf_common::own; }
   // the shared primitives live in gguf_common; the family own namespace re-exports them for its call sites
