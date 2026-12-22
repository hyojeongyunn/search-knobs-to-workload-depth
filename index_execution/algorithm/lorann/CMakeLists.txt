cmake_minimum_required(VERSION 3.15)
project(lorann_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

set(LORANN_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(LORANN_INCLUDE_DIR "${LORANN_ROOT_DIR}/lorann")

if(NOT MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unknown-pragmas -Wno-unused-function -Wno-unused-parameter")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -flax-vector-conversions")
endif()

include_directories(${LORANN_INCLUDE_DIR})

add_executable(main lorann.cpp)
target_compile_definitions(main PRIVATE NDEBUG)
target_link_libraries(main OpenMP::OpenMP_CXX pthread)

install(TARGETS main DESTINATION bin)

message(STATUS "=================================")
message(STATUS "LoRANN Test Configuration Summary")
message(STATUS "=================================")
message(STATUS "C++ Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "LoRANN Root: ${LORANN_ROOT_DIR}")
message(STATUS "LoRANN Include: ${LORANN_INCLUDE_DIR}")
message(STATUS "=================================")
