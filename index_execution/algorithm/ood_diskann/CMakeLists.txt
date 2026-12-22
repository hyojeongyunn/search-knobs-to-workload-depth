cmake_minimum_required(VERSION 3.15)
project(ood_diskann_experiment)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(OOD_DISKANN_ROOT        "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(OOD_DISKANN_INCLUDE_DIR "${OOD_DISKANN_ROOT}/include")
set(OOD_DISKANN_SRC_DIR     "${OOD_DISKANN_ROOT}/src")

find_package(OpenMP REQUIRED)

find_package(Boost REQUIRED COMPONENTS program_options)

if(NOT MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-builtin-malloc -fno-builtin-calloc -fno-builtin-realloc -fno-builtin-free")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp-simd -funroll-loops")
  add_compile_definitions(USE_AVX2)
endif()

# MKL ILP64, as upstream (cblas calls use MKL_INT).
set(POSSIBLE_MKL_INCLUDE_PATHS
    "/opt/intel/oneapi/mkl/latest/include" "/usr/include/mkl" "/opt/intel/mkl/include")
set(POSSIBLE_MKL_LIB_PATHS
    "/opt/intel/oneapi/mkl/latest/lib/intel64" "/usr/lib/x86_64-linux-gnu" "/opt/intel/mkl/lib/intel64")

foreach(POSSIBLE_MKL_INCLUDE_PATH ${POSSIBLE_MKL_INCLUDE_PATHS})
  if(EXISTS ${POSSIBLE_MKL_INCLUDE_PATH})
    set(MKL_INCLUDE_PATH ${POSSIBLE_MKL_INCLUDE_PATH})
    break()
  endif()
endforeach()

foreach(POSSIBLE_MKL_LIB_PATH ${POSSIBLE_MKL_LIB_PATHS})
  if(EXISTS ${POSSIBLE_MKL_LIB_PATH})
    set(MKL_LIB_PATH ${POSSIBLE_MKL_LIB_PATH})
    break()
  endif()
endforeach()

if(MKL_INCLUDE_PATH AND MKL_LIB_PATH)
  message(STATUS "Found MKL at: ${MKL_LIB_PATH}")
  include_directories(${MKL_INCLUDE_PATH})
  link_directories(${MKL_LIB_PATH})
  add_compile_definitions(MKL_ILP64)
  # libgomp: needs MKL_THREADING_LAYER=GNU at runtime (set by the scripts).
  set(MKL_LIBS mkl_intel_ilp64 mkl_gnu_thread mkl_core gomp pthread m dl)
else()
  message(FATAL_ERROR "MKL not found. OOD-DiskANN requires Intel MKL (ILP64).")
endif()

# tcmalloc is required: with glibc malloc the build crashes (munmap_chunk), as in upstream.
find_library(TCMALLOC_LIB
             NAMES tcmalloc_minimal tcmalloc
             PATHS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
if(TCMALLOC_LIB)
  message(STATUS "Found tcmalloc: ${TCMALLOC_LIB}")
  list(APPEND MKL_LIBS ${TCMALLOC_LIB})
else()
  message(FATAL_ERROR "tcmalloc not found. Install libtcmalloc-minimal4 (or gperftools).")
endif()

set(OOD_DISKANN_SOURCES
    ${OOD_DISKANN_SRC_DIR}/ann_exception.cpp
    ${OOD_DISKANN_SRC_DIR}/aux_utils.cpp
    ${OOD_DISKANN_SRC_DIR}/distance.cpp
    ${OOD_DISKANN_SRC_DIR}/index.cpp
    ${OOD_DISKANN_SRC_DIR}/linux_aligned_file_reader.cpp
    ${OOD_DISKANN_SRC_DIR}/math_utils.cpp
    ${OOD_DISKANN_SRC_DIR}/memory_mapper.cpp
    ${OOD_DISKANN_SRC_DIR}/partition_and_pq.cpp
    ${OOD_DISKANN_SRC_DIR}/pq_flash_index.cpp
    ${OOD_DISKANN_SRC_DIR}/logger.cpp
    ${OOD_DISKANN_SRC_DIR}/utils.cpp)

add_library(ood_diskann_lib STATIC ${OOD_DISKANN_SOURCES})
target_include_directories(ood_diskann_lib PUBLIC ${OOD_DISKANN_INCLUDE_DIR})
target_link_libraries(ood_diskann_lib PUBLIC OpenMP::OpenMP_CXX ${MKL_LIBS})

add_executable(main ood_diskann.cpp)
target_link_libraries(main ood_diskann_lib OpenMP::OpenMP_CXX ${MKL_LIBS})

add_executable(main_decoupled ood_diskann_decoupled.cpp)
target_link_libraries(main_decoupled ood_diskann_lib OpenMP::OpenMP_CXX ${MKL_LIBS})

install(TARGETS main main_decoupled DESTINATION bin)

message(STATUS "========================================")
message(STATUS "OOD-DiskANN Test Configuration Summary")
message(STATUS "========================================")
message(STATUS "C++ Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "OOD-DiskANN Include: ${OOD_DISKANN_INCLUDE_DIR}")
message(STATUS "OOD-DiskANN Source: ${OOD_DISKANN_SRC_DIR}")
message(STATUS "MKL Include: ${MKL_INCLUDE_PATH}")
message(STATUS "MKL Library: ${MKL_LIB_PATH} (mkl_intel_ilp64)")
message(STATUS "========================================")
