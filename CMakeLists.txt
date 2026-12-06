cmake_minimum_required(VERSION 3.20)
project(NeuraliX VERSION 0.1.0 LANGUAGES CXX)

# Build identity for the M5.6 dashboard InfoModule (falls back to the
# project version when not in a git checkout).
execute_process(
    COMMAND git describe --tags --always --dirty
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE NEURALIX_GIT_VERSION
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
if(NOT NEURALIX_GIT_VERSION)
    set(NEURALIX_GIT_VERSION "${PROJECT_VERSION}")
endif()
add_compile_definitions(NEURALIX_VERSION="${NEURALIX_GIT_VERSION}")

# C++20 standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ROCm paths (for future HIP kernel work)
set(ROCM_PATH /opt/rocm)
set(ROCM_INCLUDE_DIR ${ROCM_PATH}/include)
set(ROCM_LIB_DIR ${ROCM_PATH}/lib)

# Compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror -Wall -Wextra")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/src
    ${ROCM_INCLUDE_DIR}
)

# Link directories
link_directories(
    ${ROCM_LIB_DIR}
)

# Source files (Milestone 1: CPU-only, no HIP yet)
file(GLOB_RECURSE SOURCES
    "src/*.cpp"
)

# Header files
file(GLOB_RECURSE HEADERS
    "src/*.hpp"
)

# Create library
add_library(neuralix_core STATIC ${SOURCES} ${HEADERS})

target_include_directories(neuralix_core PUBLIC
    ${CMAKE_SOURCE_DIR}/src
    ${ROCM_INCLUDE_DIR}
)

# Testing
enable_testing()

file(GLOB TEST_SOURCES "tests/*.cpp")

foreach(test_source ${TEST_SOURCES})
    get_filename_component(test_name ${test_source} NAME_WE)
    add_executable(${test_name} ${test_source})
    target_link_libraries(${test_name} PRIVATE neuralix_core)
    target_include_directories(${test_name} PRIVATE ${CMAKE_SOURCE_DIR}/src)
    if(${test_name} STREQUAL "test_chat_template")
        # Golden files live in the source tree; pass the absolute path
        # (ctest runs from the build dir).
        add_test(NAME ${test_name} COMMAND ${test_name} ${CMAKE_SOURCE_DIR}/tests/golden)
    else()
        add_test(NAME ${test_name} COMMAND ${test_name})
    endif()
    # Real-weight tests dequantize GBs on CPU — they need a longer timeout
    # than the ctest default.
    if(${test_name} MATCHES "real_forward|gguf_integration")
        set_tests_properties(${test_name} PROPERTIES TIMEOUT 900)
    endif()
endforeach()

# Tools
file(GLOB TOOL_SOURCES "tools/*.cpp")
# neuralix_golden_dequant is a standalone comparison tool (needs prebuilt
# libggml.a from llama.cpp) — compiled manually, not part of the CMake build.
# tok_golden needs libcurl + a running llama-server — also manual.
list(FILTER TOOL_SOURCES EXCLUDE REGEX "neuralix_golden_dequant.cpp$")
list(FILTER TOOL_SOURCES EXCLUDE REGEX "tok_golden.cpp$")
foreach(tool_source ${TOOL_SOURCES})
    get_filename_component(tool_name ${tool_source} NAME_WE)
    add_executable(${tool_name} ${tool_source})
    target_link_libraries(${tool_name} PRIVATE neuralix_core)
endforeach()

# Installation
install(TARGETS neuralix_core
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
)

install(DIRECTORY src/
    DESTINATION include/neuralix
    FILES_MATCHING PATTERN "*.hpp"
)

# Print configuration
message(STATUS "NeuraliX Configuration:")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "  ROCm path: ${ROCM_PATH}")
message(STATUS "  Note: HIP kernels will be added in Milestone 3")