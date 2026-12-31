# The primitives the GGUF engine families grew identical (see docs/XING4_CODE_REUSE_ANALYSIS.md):
# host sampler, rms_norm / sigmoid router, activation-quantisation and device helpers, dense dequant->GEMM.
# The family directories keep forwarding headers and namespace re-exports, so their sources and
# patch seams still compile unchanged.
add_library(strata_gguf_common STATIC src/gguf_common/sampler.cpp src/gguf_common/own/rms_norm.cu
    src/gguf_common/own/router.cu src/gguf_common/pgemm/dense_gemm.cu)
target_include_directories(strata_gguf_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
                           PRIVATE ${_strata_gpu_include_directories})
target_compile_options(strata_gguf_common PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(strata_gguf_common PUBLIC strata_warnings CUDA::cudart CUDA::cublas ${_strata_gpu_runtime_target})
# IQ4_XS codebook and lookups are shared too (include/strata/gguf_common/own/iq4_xs.cuh): Xing4 keeps a
# forwarding header for its decode kernels, the shared dense GEMM uses it for the kIQ4_XS branch.
