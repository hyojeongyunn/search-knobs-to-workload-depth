cmake_minimum_required(VERSION 3.15)
project(diskann_experiment)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(DISKANN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include/include")
set(DISKANN_SRC_DIR     "${CMAKE_CURRENT_SOURCE_DIR}/include/src")
set(DISKANN_UTILS_DIR   "${CMAKE_CURRENT_SOURCE_DIR}/include/apps/utils")

find_package(OpenMP REQUIRED)

find_package(Boost REQUIRED COMPONENTS program_options)

if(NOT MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize")

  add_compile_definitions(USE_AVX2)
endif()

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
  set(MKL_LIBS mkl_rt pthread m dl)
else()
  message(WARNING "MKL not found. On Ubuntu/Debian: sudo apt-get install intel-mkl")
  set(MKL_LIBS pthread m dl)
endif()

file(GLOB DISKANN_SOURCES "${DISKANN_SRC_DIR}/*.cpp")
list(FILTER DISKANN_SOURCES EXCLUDE REGEX ".*main\\.cpp$")

add_library(diskann_lib STATIC ${DISKANN_SOURCES})
target_include_directories(diskann_lib PUBLIC ${DISKANN_INCLUDE_DIR})
target_link_libraries(diskann_lib PUBLIC OpenMP::OpenMP_CXX ${MKL_LIBS})

add_executable(main diskann.cpp)
add_executable(main_decoupled diskann_decoupled.cpp)
add_executable(compute_groundtruth ${DISKANN_UTILS_DIR}/compute_groundtruth.cpp)

target_link_libraries(main diskann_lib OpenMP::OpenMP_CXX ${MKL_LIBS})
target_link_libraries(main_decoupled diskann_lib OpenMP::OpenMP_CXX ${MKL_LIBS})
target_link_libraries(compute_groundtruth diskann_lib OpenMP::OpenMP_CXX ${MKL_LIBS} Boost::program_options)

install(TARGETS main compute_groundtruth DESTINATION bin)

message(STATUS "========================================")
message(STATUS "DiskANN Test Configuration Summary")
message(STATUS "========================================")
message(STATUS "C++ Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "DiskANN Include: ${DISKANN_INCLUDE_DIR}")
message(STATUS "DiskANN Source: ${DISKANN_SRC_DIR}")
if(MKL_INCLUDE_PATH)
  message(STATUS "MKL Include: ${MKL_INCLUDE_PATH}")
  message(STATUS "MKL Library: ${MKL_LIB_PATH} (mkl_rt / LP64)")
endif()
message(STATUS "========================================")
