cmake_minimum_required(VERSION 3.15)
project(symphonyqg_experiment LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(SYMQG_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include/symqglib")

find_package(OpenMP REQUIRED)

# AVX2 only (no AVX-512/AMX, no -march=native).
if(MSVC)
  set(SIMD_FLAGS "/arch:AVX2")
else()
  set(SIMD_FLAGS
      "-mavx2"
      "-mfma"
      "-msse2"
      "-mno-avx512f"
      "-mno-avx512cd"
      "-mno-avx512dq"
      "-mno-avx512bw"
      "-mno-avx512vl")
  string(REPLACE ";" " " SIMD_FLAGS "${SIMD_FLAGS}")
endif()

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "${SIMD_FLAGS}")
check_cxx_source_compiles("
#include <immintrin.h>
int main() {
    __m256 a = _mm256_set1_ps(1.0f);
    __m256 b = _mm256_fmadd_ps(a, a, a);
    (void)b;
    return 0;
}
" AVX2_COMPILES)
unset(CMAKE_REQUIRED_FLAGS)

if(NOT AVX2_COMPILES)
  message(FATAL_ERROR "AVX2 is required for this build but the compiler/toolchain does not support it.")
endif()

if(NOT MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3 ${SIMD_FLAGS} -ftree-vectorize -fexceptions")
  # Disable Eigen's own threading so it does not fight OpenMP in QGBuilder.
  add_compile_definitions(EIGEN_DONT_PARALLELIZE)
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /O2 ${SIMD_FLAGS} /DEIGEN_DONT_PARALLELIZE")
endif()

add_executable(main symphonyqg.cpp)
target_include_directories(main PRIVATE ${SYMQG_INCLUDE_DIR})
# Avoids a ~6% slowdown from the Skylake JCC erratum after the qg.hpp edits.
target_compile_options(main PRIVATE -Wa,-mbranches-within-32B-boundaries)
target_link_libraries(main PRIVATE OpenMP::OpenMP_CXX)

install(TARGETS main DESTINATION bin)

message(STATUS "========================================")
message(STATUS "SymphonyQG Test Configuration Summary")
message(STATUS "========================================")
message(STATUS "C++ Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "SymphonyQG Include: ${SYMQG_INCLUDE_DIR}")
message(STATUS "SIMD: AVX2 only (AVX512 explicitly disabled)")
message(STATUS "SIMD Flags: ${SIMD_FLAGS}")
message(STATUS "========================================")
