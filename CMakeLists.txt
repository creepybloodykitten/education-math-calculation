cmake_minimum_required(VERSION 3.10.0)
project(lab6 VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED)

add_executable(lab6 main.cpp)
target_link_libraries(lab6 PRIVATE OpenMP::OpenMP_CXX)

add_executable(lab6_mpi mpi.cpp)
target_link_libraries(lab6_mpi PRIVATE MPI::MPI_CXX)


if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(lab6 PRIVATE -O1 -Wall -Wextra)
    target_compile_options(lab6_mpi PRIVATE -O1 -Wall -Wextra)
elseif(MSVC)
    target_compile_options(lab6 PRIVATE /O1 /W4)
    target_compile_options(lab6_mpi PRIVATE /O1 /W4)
endif()

# Отдельная сборка CUDA-версии через nvcc (на Windows использует MSVC cl.exe).
find_program(NVCC_EXECUTABLE nvcc
    HINTS "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.4/bin"
)
if(NVCC_EXECUTABLE)
    set(CUDA_HOST_BINDIR "C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.50.35717/bin/Hostx64/x64")
    if(EXISTS "${CUDA_HOST_BINDIR}/cl.exe")
        set(NVCC_CCBIN_OPT -ccbin "${CUDA_HOST_BINDIR}")
    else()
        set(NVCC_CCBIN_OPT "")
    endif()

    add_custom_command(
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/lab6_cuda.exe"
        COMMAND "${NVCC_EXECUTABLE}" -std=c++17 -O1 -arch=sm_89
                ${NVCC_CCBIN_OPT}
                -Xcompiler "/O1 /Zc:preprocessor"
                -I "${CMAKE_CURRENT_SOURCE_DIR}"
                "${CMAKE_CURRENT_SOURCE_DIR}/gpu.cu"
                -o "${CMAKE_CURRENT_BINARY_DIR}/lab6_cuda.exe"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/gpu.cu" "${CMAKE_CURRENT_SOURCE_DIR}/laplace_common.hpp"
        COMMENT "Building CUDA target lab6_cuda.exe with nvcc"
        VERBATIM
    )
    add_custom_target(lab6_cuda ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/lab6_cuda.exe")
endif()
