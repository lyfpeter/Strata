// The quantisation primitives live in gguf_common now; keeping the family include path
// working for the engine sources and their patch seams.
#pragma once
#include "strata/gguf_common/own/act_quant.cuh"

namespace strata::hy4_flash::own { using namespace ::strata::gguf_common::own; }
   // the shared primitives live in gguf_common; the family own namespace re-exports them for its call sites
