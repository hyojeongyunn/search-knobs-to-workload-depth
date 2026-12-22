cmake_minimum_required(VERSION 3.5)

project(hnsw_experiment LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /O2 -DHAVE_CXX0X /W1 /EHsc")
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(OpenMP REQUIRED)

add_executable(main hnsw.cpp)
target_link_libraries(main PRIVATE OpenMP::OpenMP_CXX)
add_executable(main_decoupled hnsw_decoupled.cpp)
target_link_libraries(main_decoupled PRIVATE OpenMP::OpenMP_CXX)
