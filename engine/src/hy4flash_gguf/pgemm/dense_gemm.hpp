// The dense dequant->cuBLAS GEMM lives in gguf_common now (Xing4's IQ4_XS branch included);
// family include path kept for the engine sources and their patch seams.
#pragma once
#include "strata/gguf_common/pgemm/dense_gemm.hpp"

namespace strata::hy4_flash {
namespace pgemm { using namespace strata::gguf_common::pgemm; }
using namespace strata::gguf_common::pgemm;
}
