cmake_minimum_required(VERSION 3.14)
project(nacrith-cpp C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

# ---- llama.cpp as subdirectory ----
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_SOURCE_DIR}/../llama.cpp ${CMAKE_BINARY_DIR}/llama.cpp)

# ---- nacrith library ----
add_library(nacrith STATIC
    src/arithmetic_coder.c
    src/ngram_model.c
    src/adaptive_head.c
    src/context_mixer.c
    src/cdf_convert.c
    src/compressor.cpp
)

target_include_directories(nacrith PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/../llama.cpp/include
    ${CMAKE_SOURCE_DIR}/../llama.cpp/ggml/include
)

target_link_libraries(nacrith PUBLIC llama ggml m)

# ---- CLI tool ----
add_executable(nacrith-cli tools/nacrith-cli.cpp)
target_link_libraries(nacrith-cli nacrith)
# iconv is needed for encoding conversion on macOS
find_library(ICONV_LIB iconv)
if(ICONV_LIB)
    target_link_libraries(nacrith-cli ${ICONV_LIB})
endif()

# ---- Test program ----
add_executable(nacrith-test test/test_main.cpp)
target_link_libraries(nacrith-test nacrith)
