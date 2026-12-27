cmake_minimum_required(VERSION 3.20)
project(spike-engine LANGUAGES CXX)

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "This project is dedicated to the LLVM Clang++ compiler. Currently. now compiler: ${CMAKE_CXX_COMPILER_ID}")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

add_library(spike-engine INTERFACE)

target_include_directories(spike-engine INTERFACE include src)

target_compile_options(spike-engine INTERFACE
    -stdlib=libc++
    -O3
    -fopenmp
    -fvectorize
    -fslp-vectorize
    -Wall -Wextra -Wpedantic
)

target_link_options(spike-engine INTERFACE 
    -stdlib=libc++
    -fopenmp
)

file(GLOB_RECURSE APP_SOURCES CONFIGURE_DEPENDS "src/*.cpp")

foreach(src_file ${APP_SOURCES})
    get_filename_component(target_name ${src_file} NAME_WE)
    add_executable(${target_name} ${src_file})
    target_link_libraries(${target_name} PRIVATE spike-engine)
endforeach()