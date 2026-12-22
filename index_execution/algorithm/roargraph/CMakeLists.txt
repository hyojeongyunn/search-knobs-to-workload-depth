cmake_minimum_required(VERSION 3.17)

project(roargraph_experiment)

if(POLICY CMP0167)
    cmake_policy(SET CMP0167 NEW)
endif()

find_package(OpenMP)
if (OPENMP_FOUND)
    set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
else()
    message(FATAL_ERROR "no OpenMP support")
endif()

set(Boost_INCLUDEDIRS "/usr/include/boost")
set(Boost_ROOT "/usr/include")
set(Boost_DIR "/usr/include/boost")
find_package(Boost COMPONENTS program_options REQUIRED)
message(STATUS "Boost_INCLUDE_DIRS: ${Boost_INCLUDE_DIRS}")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize")

add_subdirectory(include)

set(CMAKE_CXX_STANDARD 17)

set(ROARGRAPH_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/thirdparty/robin-map/include
    ${Boost_INCLUDE_DIRS}
)

set(ROARGRAPH_LIBS
    efanna2e
    ${Boost_LIBRARIES}
    pthread
)

add_executable(main roargraph.cpp)
target_include_directories(main PRIVATE ${ROARGRAPH_INCLUDES})
target_link_libraries(main ${ROARGRAPH_LIBS})

add_executable(main_decoupled roargraph_decoupled.cpp)
target_include_directories(main_decoupled PRIVATE ${ROARGRAPH_INCLUDES})
target_link_libraries(main_decoupled ${ROARGRAPH_LIBS})
