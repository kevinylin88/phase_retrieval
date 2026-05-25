cmake_minimum_required(VERSION 3.22)

project(phase_retrieval LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 89)

find_package(CUDAToolkit REQUIRED)

add_executable(phase_retrieval
    src/main.cu
    src/operators.cu
    src/ilm.cu
    src/wf.cu
)

target_include_directories(phase_retrieval PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(phase_retrieval PRIVATE
    PR_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

target_compile_options(phase_retrieval PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

target_link_libraries(phase_retrieval PRIVATE
    CUDA::cufft
    CUDA::cublas
)

set_target_properties(phase_retrieval PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
