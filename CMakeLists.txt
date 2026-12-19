cmake_minimum_required(VERSION 3.16)
project(navier_stokes_cpu VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(NSCPU_OPENMP "Parallelize loops with OpenMP" ON)
option(NSCPU_TESTS "Build the tests" ON)
option(NSCPU_APPS "Build the example programs" ON)

add_library(nscpu
    src/advection1d.cpp
    src/burgers1d.cpp
    src/cavity.cpp
    src/fft.cpp
    src/field.cpp
    src/heat1d.cpp
    src/io.cpp
    src/lbm2d.cpp
    src/poisson.cpp
    src/spectral2d.cpp
    src/stable_fluids3d.cpp
    src/tridiagonal.cpp
)
target_include_directories(nscpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nscpu PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(NSCPU_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(nscpu PUBLIC OpenMP::OpenMP_CXX)
        message(STATUS "nscpu: OpenMP enabled")
    else()
        message(STATUS "nscpu: OpenMP not found, building serial")
    endif()
endif()

if(NSCPU_APPS)
    foreach(app cavity spectral lbm stable_fluids solvers_bench schemes1d)
        add_executable(${app} apps/${app}.cpp)
        target_link_libraries(${app} PRIVATE nscpu)
    endforeach()
endif()

if(NSCPU_TESTS)
    enable_testing()
    set(NSCPU_TEST_NAMES
        test_field
        test_tridiagonal
        test_heat1d
        test_advection1d
        test_burgers1d
        test_poisson
        test_fft
        test_spectral2d
        test_cavity
        test_lbm2d
        test_stable_fluids3d
    )
    foreach(name ${NSCPU_TEST_NAMES})
        add_executable(${name} tests/${name}.cpp tests/test_main.cpp)
        target_include_directories(${name} PRIVATE tests)
        target_link_libraries(${name} PRIVATE nscpu)
        add_test(NAME ${name} COMMAND ${name})
    endforeach()
endif()
