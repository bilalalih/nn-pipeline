cmake_minimum_required(VERSION 3.16)
project(NeuralNetworks VERSION 2.0 LANGUAGES CXX)

# ── C++ standard ──────────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Build type ────────────────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
message(STATUS "Build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "Compiler   : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")

# ── Compiler flags ────────────────────────────────────────────────────────────
add_compile_options(
    $<$<CONFIG:Release>:-O2>
    $<$<CONFIG:Debug>:-O0 -g -DDEBUG>
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
    # Silence a few pedantic warnings that don't affect correctness
    $<$<CXX_COMPILER_ID:GNU>:-Wno-unused-parameter>
    $<$<CXX_COMPILER_ID:Clang>:-Wno-unused-parameter>
)

# ── Math library (required on some Linux distros) ─────────────────────────────
find_library(MATH_LIB m)

# ── Interface library: dense NN headers (from original project) ──────────────
# If you keep both projects in the same tree, this lets cnn include the
# shared activations without copying files.
add_library(nn_headers INTERFACE)
target_include_directories(nn_headers INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}       # root: neural_network.cpp lives here
)

# ── Interface library: CNN headers ───────────────────────────────────────────
add_library(cnn_headers INTERFACE)
target_include_directories(cnn_headers INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/cnn   # tensor3d, conv_layer, pool_layer, cnn, …
)

# ── Executable 1: original dense neural network ───────────────────────────────
add_executable(nn neural_network.cpp)
target_link_libraries(nn PRIVATE nn_headers)
if(MATH_LIB)
    target_link_libraries(nn PRIVATE ${MATH_LIB})
endif()

# ── Executable 2: pipeline (CSV → train) ──────────────────────────────────────
add_executable(pipeline main_pipeline.cpp)
target_link_libraries(pipeline PRIVATE nn_headers)
if(MATH_LIB)
    target_link_libraries(pipeline PRIVATE ${MATH_LIB})
endif()

# ── Executable 3: CNN ─────────────────────────────────────────────────────────
add_executable(cnn cnn/main_cnn.cpp)
target_link_libraries(cnn PRIVATE cnn_headers)
if(MATH_LIB)
    target_link_libraries(cnn PRIVATE ${MATH_LIB})
endif()

# ── Install ───────────────────────────────────────────────────────────────────
install(TARGETS nn pipeline cnn DESTINATION bin)

# ── Summary ───────────────────────────────────────────────────────────────────
message(STATUS "Targets    : nn  |  pipeline  |  cnn")
message(STATUS "Install to : ${CMAKE_INSTALL_PREFIX}/bin")
