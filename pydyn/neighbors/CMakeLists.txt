cmake_minimum_required(VERSION 3.20)
project(pydyn_neighbors LANGUAGES CXX CUDA)

# ------------------------------
# 1. 自动检测 Python
# ------------------------------
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../pybind11/CMakeLists.txt")
    add_subdirectory(../../pybind11 pybind11_binary)
else()
    # Source archives may omit the git submodule. Use the build environment's wheel.
    execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    find_package(pybind11 CONFIG REQUIRED)
endif()

# ------------------------------
# 2. 自动检测 CUDA Toolkit
# ------------------------------
find_package(CUDAToolkit REQUIRED)

message(STATUS "CUDA version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA toolkit include: ${CUDAToolkit_INCLUDE_DIRS}")

# ------------------------------
# 3. 自动检测 GPU 架构（sm80/sm90/…）
# ------------------------------
if (NOT CUDA_ARCHES)
    message(WARNING "CUDA_ARCHES missing, auto detecting...")
    find_program(NVIDIA_SMI nvidia-smi)

    if (NVIDIA_SMI)
        execute_process(
            COMMAND ${NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
            OUTPUT_VARIABLE GPU_CC
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )

        string(REGEX MATCHALL "[0-9]+[.][0-9]+" GPU_CC "${GPU_CC}")
        if (GPU_CC)
            string(REPLACE "." "" CUDA_ARCHES "${GPU_CC}")
            list(REMOVE_DUPLICATES CUDA_ARCHES)
            message(STATUS "Detected CUDA architectures: ${CUDA_ARCHES}")
        else()
            message(WARNING "Failed to detect compute capability, defaulting to sm_80")
            set(CUDA_ARCHES 80)
        endif()

    else()
        message(WARNING "nvidia-smi not found; defaulting to sm_80")
        set(CUDA_ARCHES 80)
    endif()
endif()
set(CMAKE_CUDA_ARCHITECTURES "${CUDA_ARCHES}")
# ------------------------------
# 4. 编译CUDA部分
# ------------------------------
add_library(neighbor_cuda STATIC
    neighbor.cu
    box.cu
)

set_target_properties(neighbor_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(neighbor_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(neighbor_cuda
    PUBLIC CUDA::cudart
)


# ------------------------------
# 5. Build Python extension
# ------------------------------
# pybind11's implicit LTO can discard fatbinData from the CUDA device link.
pybind11_add_module(libneighbor NO_EXTRAS binding.cpp)

target_link_libraries(libneighbor PRIVATE
    neighbor_cuda
    CUDA::cudart
)

target_include_directories(libneighbor PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# ------------------------------
# 6. Let setuptools decide where the extension is emitted
# ------------------------------
if(CMAKE_LIBRARY_OUTPUT_DIRECTORY)
    set_target_properties(libneighbor PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}
    )
endif()
