cmake_minimum_required(VERSION 3.15)
project(saq_test)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)
find_package(Glog REQUIRED)
find_package(Fmt REQUIRED)
find_package(GFlags REQUIRED)

set(SAQ_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(SAQ_INCLUDE_DIR "${SAQ_ROOT_DIR}/saqlib")
set(FAISS_ROOT_DIR "${SAQ_ROOT_DIR}/thrid_party/faiss")

if(NOT MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
  # AVX2 only (no AVX-512/AMX, no -march=native).
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mno-avx512f")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffp-contract=off -fno-finite-math-only")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unknown-pragmas -Wno-unused-function -Wno-unused-parameter")
endif()

include_directories(${SAQ_INCLUDE_DIR})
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
  message(FATAL_ERROR "FAISS AVX2 library not found under ${FAISS_ROOT_DIR}.")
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

add_executable(main saq.cpp)
target_compile_definitions(main PRIVATE NDEBUG)
target_link_libraries(main
  ${FAISS_LIB} ${MKL_LIBS}
  glog::glog fmt::fmt ${GFLAGS_LIBRARIES}
  OpenMP::OpenMP_CXX pthread dl)

install(TARGETS main DESTINATION bin)

message(STATUS "=================================")
message(STATUS "SAQ Test Configuration Summary")
message(STATUS "=================================")
message(STATUS "C++ Compiler:   ${CMAKE_CXX_COMPILER}")
message(STATUS "C++ Standard:   ${CMAKE_CXX_STANDARD}")
message(STATUS "Build Type:     ${CMAKE_BUILD_TYPE}")
message(STATUS "SAQ Root:       ${SAQ_ROOT_DIR}")
message(STATUS "SAQ Include:    ${SAQ_INCLUDE_DIR}")
message(STATUS "FAISS Root:     ${FAISS_ROOT_DIR}")
message(STATUS "FAISS Library:  ${FAISS_LIB_PATH} (faiss_avx2)")
if(MKL_LIB_PATH)
  message(STATUS "MKL Library:    ${MKL_LIB_PATH} (mkl_rt)")
endif()
message(STATUS "=================================")
