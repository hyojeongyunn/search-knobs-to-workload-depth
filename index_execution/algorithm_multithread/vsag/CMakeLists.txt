cmake_minimum_required(VERSION 3.18)

project(vsag_experiment LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

# AVX2 only (no AVX-512/AMX, no -march=native).
if(NOT MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize")
endif()

set(VSAG_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    CACHE PATH "Path to the bundled vsag source tree")
set(VSAG_BUILD_DIR "${VSAG_SRC_DIR}/build-release"
    CACHE PATH "Path to the pre-built vsag library directory")

set(VSAG_INCLUDE_DIR "${VSAG_SRC_DIR}/include")
set(VSAG_LIBRARY_PATH "${VSAG_BUILD_DIR}/src/libvsag.so")

if(NOT EXISTS "${VSAG_LIBRARY_PATH}")
    message(FATAL_ERROR
        "vsag shared library not found at ${VSAG_LIBRARY_PATH}.\n"
        "Build vsag first with AVX-512 / AMX disabled:\n"
        "  cd ${VSAG_SRC_DIR}\n"
        "  cmake -B build-release -DCMAKE_BUILD_TYPE=Release "
        "-DDISABLE_AVX512_FORCE=ON -DDISABLE_AVX512VPOPCNTDQ_FORCE=ON "
        "-DDISABLE_AMX_FORCE=ON\n"
        "  cmake --build build-release --parallel")
endif()

add_library(vsag SHARED IMPORTED)
set_target_properties(vsag PROPERTIES
    IMPORTED_LOCATION "${VSAG_LIBRARY_PATH}"
    INTERFACE_INCLUDE_DIRECTORIES "${VSAG_INCLUDE_DIR}")

add_executable(main vsag.cpp)
target_link_libraries(main PRIVATE vsag OpenMP::OpenMP_CXX)

set_target_properties(main PROPERTIES
    BUILD_RPATH "${VSAG_BUILD_DIR}/src"
    INSTALL_RPATH "${VSAG_BUILD_DIR}/src")

message(STATUS "========================================")
message(STATUS "vsag Configuration Summary")
message(STATUS "========================================")
message(STATUS "C++ Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "vsag Include: ${VSAG_INCLUDE_DIR}")
message(STATUS "vsag Library: ${VSAG_LIBRARY_PATH}")
message(STATUS "========================================")
