cmake_minimum_required(VERSION 3.15)
project(faiss_ivfpq_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(FAISS_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
find_package(OpenMP REQUIRED)

if(NOT MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize")
endif()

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
  message(FATAL_ERROR "FAISS AVX2 library not found. Please build FAISS with -DFAISS_OPT_LEVEL=avx2 and make -C build faiss_avx2")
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

add_executable(flat flat.cpp)
add_executable(ivf ivf.cpp)
add_executable(ivfsq ivfsq.cpp)
add_executable(ivfpqfs ivfpqfs.cpp)

foreach(tgt IN ITEMS flat ivf ivfsq ivfpqfs)
  target_link_libraries(${tgt} ${FAISS_LIB} ${MKL_LIBS} pthread dl)
  target_link_libraries(${tgt} OpenMP::OpenMP_CXX)
endforeach()

install(TARGETS flat ivf ivfsq ivfpqfs DESTINATION bin)

message(STATUS "=================================")
message(STATUS "FAISS Test Configuration Summary")
message(STATUS "=================================")
message(STATUS "C++ Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "FAISS Root: ${FAISS_ROOT_DIR}")
message(STATUS "FAISS Library: ${FAISS_LIB_PATH} (faiss_avx2)")
if(MKL_LIB_PATH)
  message(STATUS "MKL Library: ${MKL_LIB_PATH} (mkl_rt / LP64)")
endif()
message(STATUS "=================================")
