// The IQ4_XS codebook and packed lookups live in gguf_common now; family include path kept.
#pragma once
#include "strata/gguf_common/own/iq4_xs.cuh"

namespace strata::xing4_0::own { using namespace ::strata::gguf_common::own; }
   // the shared primitives live in gguf_common; the family own namespace re-exports them for its call sites
