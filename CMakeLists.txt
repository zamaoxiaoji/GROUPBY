cmake_minimum_required(VERSION 3.16)
project(groupby_lagrange LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenFHE CONFIG REQUIRED)
find_package(Eigen3 QUIET NO_MODULE)
if(Eigen3_FOUND)
    set(EIGEN3_INCLUDE_DIR ${EIGEN3_INCLUDE_DIRS})
else()
    find_path(EIGEN3_INCLUDE_DIR Eigen/Dense PATHS /usr/include/eigen3)
    if(NOT EIGEN3_INCLUDE_DIR)
        message(FATAL_ERROR "Eigen3 headers not found. Please install Eigen or set EIGEN3_INCLUDE_DIR.")
    endif()
endif()
find_package(OpenMP REQUIRED)

function(link_eigen target)
    if(TARGET Eigen3::Eigen)
        target_link_libraries(${target} PRIVATE Eigen3::Eigen)
    else()
        target_include_directories(${target} PRIVATE ${EIGEN3_INCLUDE_DIR})
    endif()
endfunction()

add_executable(groupby_lagrange
    groupby_lagrange.cpp
)
add_executable(groupby_lagrange_omp
    groupby_lagrange_omp.cpp
)
add_executable(group_sum
    group+sum.cpp
)
add_executable(group_sum_omp
    group+sum_omp.cpp
)
add_executable(tpch_groupby_ckks
    tpch_groupby_ckks.cpp
)

target_link_libraries(groupby_lagrange
    PRIVATE
        OpenFHE::pke
        OpenFHE::core
)

link_eigen(groupby_lagrange)
target_compile_features(groupby_lagrange PRIVATE cxx_std_17)

target_link_libraries(groupby_lagrange_omp
    PRIVATE
        OpenFHE::pke
        OpenFHE::core
        OpenMP::OpenMP_CXX
)
link_eigen(groupby_lagrange_omp)
target_compile_features(groupby_lagrange_omp PRIVATE cxx_std_17)

target_link_libraries(group_sum
    PRIVATE
        OpenFHE::pke
        OpenFHE::core
)
link_eigen(group_sum)
target_compile_features(group_sum PRIVATE cxx_std_17)

target_link_libraries(group_sum_omp
    PRIVATE
        OpenFHE::pke
        OpenFHE::core
        OpenMP::OpenMP_CXX
)
link_eigen(group_sum_omp)
target_compile_features(group_sum_omp PRIVATE cxx_std_17)

target_link_libraries(tpch_groupby_ckks
    PRIVATE
        OpenFHE::pke
        OpenFHE::core
)
link_eigen(tpch_groupby_ckks)
target_compile_features(tpch_groupby_ckks PRIVATE cxx_std_17)
