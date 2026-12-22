cmake_minimum_required(VERSION 3.15)
project(rabitq_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

set(RABITQ_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(RABITQ_INCLUDE_DIR "${RABITQ_ROOT_DIR}/include")
set(FAISS_ROOT_DIR "${RABITQ_ROOT_DIR}/thrid_party/faiss")

if(NOT MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
  # AVX2 only (no AVX-512/AMX, no -march=native).
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mno-avx512f")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unknown-pragmas -Wno-unused-function -Wno-unused-parameter")
endif()

include_directories(${RABITQ_INCLUDE_DIR})
include_directories(${FAISS_ROOT_DIR})

set(POSSIBLE_FAISS_LIB_PATHS
    "${FAISS_ROOT_DIR}/build/faiss"
    "${FAISS_ROOT_DIR}/build"
    "${FAISS_ROOT_DIR}/lib"
)
set(FAISS_LIB_FOUND FALSE)
foreach(POSSIBLE_PATH ${POSSIBLE_FAISS_LIB_PATHS})
  if(EXISTS "${POSSIBLE_PATH}/libfaiss_avx2.so" OR EXISTS "${POSSIBLE_PATH}/libfaiss_avx2.a")
    set(FAISS_LIB_PATH ${POSSIBLE_PATH})
    set(FAISS_LIB_FOUND TRUE)
    message(STATUS "Found FAISS AVX2 library at: ${FAISS_LIB_PATH}")
    break()
  endif()
endforeach()
if(NOT FAISS_LIB_FOUND)
  message(FATAL_ERROR "FAISS AVX2 library not found. Build it under ${FAISS_ROOT_DIR}.")
endif()
link_directories(${FAISS_LIB_PATH})
set(FAISS_LIB faiss_avx2)

set(POSSIBLE_MKL_LIB_PATHS
    "/opt/intel/oneapi/mkl/latest/lib/intel64" "/usr/lib/x86_64-linux-gnu" "/opt/intel/mkl/lib/intel64")
foreach(POSSIBLE_MKL_LIB_PATH ${POSSIBLE_MKL_LIB_PATHS})
  if(EXISTS ${POSSIBLE_MKL_LIB_PATH})
    set(MKL_LIB_PATH ${POSSIBLE_MKL_LIB_PATH})
    message(STATUS "Found MKL library at: ${MKL_LIB_PATH}")
    break()
  endif()
endforeach()
if(MKL_LIB_PATH)
  link_directories(${MKL_LIB_PATH})
  set(MKL_LIBS mkl_rt)
else()
  message(WARNING "MKL not found. Linking may fail.")
  set(MKL_LIBS "")
endif()

add_executable(rabitq rabitq.cpp)
target_compile_definitions(rabitq PRIVATE NDEBUG)
target_link_libraries(rabitq ${FAISS_LIB} ${MKL_LIBS} OpenMP::OpenMP_CXX pthread dl)

add_executable(hnsw_rabitq hnsw_rabitq.cpp)
target_compile_definitions(hnsw_rabitq PRIVATE NDEBUG)
target_link_libraries(hnsw_rabitq ${FAISS_LIB} ${MKL_LIBS} OpenMP::OpenMP_CXX pthread dl)

install(TARGETS rabitq hnsw_rabitq DESTINATION bin)

message(STATUS "=================================")
message(STATUS "RaBitQ Test Configuration Summary")
message(STATUS "=================================")
message(STATUS "C++ Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build Type:   ${CMAKE_BUILD_TYPE}")
message(STATUS "RaBitQ Root:    ${RABITQ_ROOT_DIR}")
message(STATUS "RaBitQ Include: ${RABITQ_INCLUDE_DIR}")
message(STATUS "FAISS Root:     ${FAISS_ROOT_DIR}")
message(STATUS "FAISS Library:  ${FAISS_LIB_PATH} (faiss_avx2)")
if(MKL_LIB_PATH)
  message(STATUS "MKL Library:    ${MKL_LIB_PATH} (mkl_rt)")
endif()
message(STATUS "=================================")
