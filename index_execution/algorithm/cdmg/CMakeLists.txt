cmake_minimum_required(VERSION 3.17)

project(cdmg_experiment)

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

# AVX2 only (no AVX-512/AMX, no -march=native).
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize")

add_subdirectory(include)

set(CMAKE_CXX_STANDARD 17)

set(CDMG_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/thirdparty/robin-map/include
    ${Boost_INCLUDE_DIRS}
)

set(CDMG_LIBS
    efanna2e
    ${Boost_LIBRARIES}
    pthread
)

add_executable(main cdmg.cpp)
target_include_directories(main PRIVATE ${CDMG_INCLUDES})
target_link_libraries(main ${CDMG_LIBS})

add_executable(main_decoupled cdmg_decoupled.cpp)
target_include_directories(main_decoupled PRIVATE ${CDMG_INCLUDES})
target_link_libraries(main_decoupled ${CDMG_LIBS})
