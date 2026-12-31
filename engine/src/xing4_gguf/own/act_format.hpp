// The activation-block format lives in gguf_common now; family include path kept for the
// engine sources and their patch seams.
#pragma once
#include "strata/gguf_common/own/act_format.hpp"

namespace strata::xing4_0::own { using namespace ::strata::gguf_common::own; }
   // the shared primitives live in gguf_common; the family own namespace re-exports them for its call sites
