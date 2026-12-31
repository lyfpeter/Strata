// Device selection / guard / memory budget live in gguf_common now; family include path kept.
#pragma once
#include "strata/gguf_common/own/device.hpp"

namespace strata::hy4_flash::own { using namespace ::strata::gguf_common::own; }
   // device helpers (mem_info, DeviceGuard, compute_major/minor, sm_count, the budget) live in gguf_common;
   // a TU that includes only this forwarding header still resolves own::mem_info etc.
