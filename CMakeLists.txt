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

# По требованиям лабораторной №6 все алгоритмы компилируются с оптимизацией -O1.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(lab6 PRIVATE -O1 -Wall -Wextra)
    target_compile_options(lab6_mpi PRIVATE -O1 -Wall -Wextra)
elseif(MSVC)
    target_compile_options(lab6 PRIVATE /O1 /W4)
    target_compile_options(lab6_mpi PRIVATE /O1 /W4)
endif()
