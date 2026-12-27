cmake_minimum_required(VERSION 3.24)
project(dory2-cuda LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(D2C_CUDA "Build with NVIDIA CUDA backend (Ada SM89 / Blackwell SM120a)" ON)
option(D2C_BUILD_TESTS "Build unit and integration tests" ON)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(D2C_CPU_ARCH "x86-64-v3" CACHE STRING "Host CPU -march= target (x86-64-v3 default on Linux)")
else()
    set(D2C_CPU_ARCH "" CACHE STRING "Host CPU -march= target")
endif()

set(D2C_CXX_ARCH_FLAGS "")
set(D2C_NVCC_HOST_FLAGS "-O3")
if(D2C_CPU_ARCH)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" OR NOT D2C_CPU_ARCH MATCHES "^x86-64")
        set(D2C_CXX_ARCH_FLAGS "-march=${D2C_CPU_ARCH}")
        set(D2C_NVCC_HOST_FLAGS "-O3,-march=${D2C_CPU_ARCH}")
    endif()
endif()

if(D2C_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
            set(CMAKE_CUDA_ARCHITECTURES "89;120a")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "89")
        endif()
    endif()
    find_package(CUDAToolkit REQUIRED)
endif()

find_package(Threads REQUIRED)

set(D2C_CORE_SOURCES
    src/config.cpp
    src/safetensors.cpp
    src/tokenizer.cpp
    src/kv_cache.cpp
    src/lora.cpp
    src/scheduler.cpp
    src/engine_mock.cpp
    src/http_server.cpp
)

if(D2C_CUDA)
    list(APPEND D2C_CORE_SOURCES
        kernels/loop_ops.cu
        kernels/gdp_bf16.cu
        kernels/gdp_chunk_prefill.cu
        kernels/attention_nope.cu
        kernels/gemv_bf16.cu
        kernels/gemv_fp8.cu
        kernels/gemv_nvfp4_mxfp8.cu
        kernels/gemv_q5h.cu
        kernels/sparse_mlp.cu
        kernels/marlin_wmma.cu
        kernels/int8_prefill.cu
        kernels/lora_sgmv.cu
        src/weights_cuda.cu
        src/engine_cuda.cu
    )
endif()

add_library(d2c_core STATIC ${D2C_CORE_SOURCES})
target_include_directories(d2c_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(d2c_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

if(D2C_CUDA)
    target_compile_definitions(d2c_core PUBLIC D2C_USE_CUDA=1)
    target_link_libraries(d2c_core PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt)
    target_compile_options(d2c_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr -Xcompiler=${D2C_NVCC_HOST_FLAGS}>
        $<$<COMPILE_LANGUAGE:CXX>:-O3 ${D2C_CXX_ARCH_FLAGS} -Wall -Wextra -Wno-unused-parameter>
    )
else()
    target_compile_definitions(d2c_core PUBLIC D2C_USE_CUDA=0)
    target_compile_options(d2c_core PRIVATE -O2 ${D2C_CXX_ARCH_FLAGS} -Wall -Wextra -Wno-unused-parameter)
endif()

add_executable(d2c-server src/main.cpp)
target_link_libraries(d2c-server PRIVATE d2c_core)
install(TARGETS d2c-server RUNTIME DESTINATION bin)

# Dory 2.0 QLoRA SFT / DPO Training Library
set(D2C_TRAIN_SOURCES
    src/train/train_config.cpp
    src/train/adapter.cpp
    src/train/dataset.cpp
    src/train/math_ref.cpp
)

if(D2C_CUDA)
    list(APPEND D2C_TRAIN_SOURCES
        kernels/train/backward_ops.cu
        kernels/train/fused_ce_dpo.cu
        kernels/train/attn_nope_bwd.cu
        kernels/train/gdp_bwd.cu
        src/train/trainer_cuda.cu
    )
endif()

add_library(d2c_train_core STATIC ${D2C_TRAIN_SOURCES})
target_link_libraries(d2c_train_core PUBLIC d2c_core)
if(D2C_CUDA)
    target_compile_options(d2c_train_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr -Xcompiler=${D2C_NVCC_HOST_FLAGS}>
        $<$<COMPILE_LANGUAGE:CXX>:-O3 ${D2C_CXX_ARCH_FLAGS} -Wall -Wextra -Wno-unused-parameter>
    )
else()
    target_compile_options(d2c_train_core PRIVATE -O2 ${D2C_CXX_ARCH_FLAGS} -Wall -Wextra -Wno-unused-parameter)
endif()

add_executable(d2c-train src/train/main_train.cpp)
target_link_libraries(d2c-train PRIVATE d2c_train_core)

if(D2C_BUILD_TESTS)
    enable_testing()
    add_executable(d2c-tests tests/test_main.cpp)
    target_link_libraries(d2c-tests PRIVATE d2c_core)
    add_test(NAME d2c_unit_tests COMMAND d2c-tests)

    set_tests_properties(d2c_unit_tests PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

    add_executable(d2c-train-tests tests/test_train.cpp)
    target_link_libraries(d2c-train-tests PRIVATE d2c_train_core)
    add_test(NAME d2c_train_unit_tests COMMAND d2c-train-tests)
endif()
install(TARGETS d2c-train RUNTIME DESTINATION bin)
