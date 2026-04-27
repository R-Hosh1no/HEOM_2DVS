cmake_minimum_required(VERSION 3.16)

# ===============================
# Options
# ===============================
option(HEOM_ENABLE_GPU "Enable GPU backend (stub for now)" OFF)
option(DEBUG_BUILD "Enable debug build" OFF)


if(HEOM_ENABLE_GPU)
    project(heom_module LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_HOST_COMPILER /usr/bin/g++)
else()
    project(heom_module LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 REQUIRED)



# ===============================
# Source collection
# ===============================

# ---- common ----
file(GLOB_RECURSE HEOM_COMMON_SOURCES
    "src/common/*.cpp"
)
file(GLOB_RECURSE HEOM_COMMON_BINDINGS
    "bindings/common/*.cpp"
    #"bindings/*.cpp"
)
# ---- cpu ----
file(GLOB_RECURSE HEOM_CPU_SOURCES
    "src/cpu/*.cpp"
)
file(GLOB_RECURSE HEOM_CPU_BINDINGS
    "bindings/cpu/*.cpp"
)

# ---- gpu (may be empty) ----
if(HEOM_ENABLE_GPU)
    file(GLOB_RECURSE HEOM_GPU_SOURCES
        "src/gpu/*.cpp"
        "src/gpu/*.cu"
    )
    file(GLOB_RECURSE HEOM_GPU_BINDINGS
        "bindings/gpu/*.cu"
    )
endif()

# ---- headers (for IDE only) ----
file(GLOB_RECURSE HEOM_HEADERS
    "include/common/*.h" "include/common/*.hpp"
    "include/cpu/*.h"    "include/cpu/*.hpp"
    "include/gpu/*.h"  "include/gpu/*.cuh"  "include/gpu/*.hpp"
)


message(STATUS "HEOM headers: ${HEOM_HEADERS}")
message(STATUS "Common sources: ${HEOM_COMMON_SOURCES}")
message(STATUS "Common bindings: ${HEOM_COMMON_BINDINGS}")
message(STATUS "CPU sources: ${HEOM_CPU_SOURCES}")
message(STATUS "CPU bindings: ${HEOM_CPU_BINDINGS}")
if(HEOM_ENABLE_GPU)
    message(STATUS "GPU sources: ${HEOM_GPU_SOURCES}")
endif()

# ===============================
# Pybind11 module
# ===============================
pybind11_add_module(heom_module
    bindings/cpu/common_binding_cpu.cpp

    ${HEOM_COMMON_SOURCES}
    ${HEOM_COMMON_BINDINGS}
    ${HEOM_CPU_SOURCES}
    ${HEOM_CPU_BINDINGS}
    ${HEOM_HEADERS}
)

if(HEOM_ENABLE_GPU)
    target_sources(heom_module PRIVATE
        bindings/gpu/common_binding_gpu.cu
        ${HEOM_GPU_SOURCES}
        ${HEOM_GPU_BINDINGS}
    )
    target_compile_definitions(heom_module PRIVATE HEOM_ENABLE_GPU)
endif()


if(HEOM_ENABLE_GPU)
    set_target_properties(heom_module PROPERTIES
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "$ORIGIN/../heom_2dvs_gpu.libs"
    )

else()
    set_target_properties(heom_module PROPERTIES
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "$ORIGIN/../heom_2dvs.libs"
    )
endif()


# ===============================
# Include directories
# ===============================
target_include_directories(heom_module PRIVATE
    ${CMAKE_SOURCE_DIR}/bindings/common
    ${CMAKE_SOURCE_DIR}/include/common
    ${CMAKE_SOURCE_DIR}/include/cpu
)

if(HEOM_ENABLE_GPU)
    target_include_directories(heom_module PRIVATE
        ${CMAKE_SOURCE_DIR}/include/gpu
    )
endif()

# ===============================
# Compiler compatibility
# ===============================
if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0)
    target_link_libraries(heom_module PRIVATE stdc++fs)
endif()

# ===============================
# External libraries
# ===============================
find_package(HDF5 REQUIRED COMPONENTS C CXX)

message(STATUS "HDF5_LIBRARIES=${HDF5_LIBRARIES}")
message(STATUS "HDF5_CXX_LIBRARIES=${HDF5_CXX_LIBRARIES}")

target_link_libraries(heom_module
  PRIVATE
    ${HDF5_CXX_LIBRARIES}
    ${HDF5_LIBRARIES}
)

# ===============================
# CUDA
# ===============================
if(HEOM_ENABLE_GPU)
    find_package(CUDAToolkit REQUIRED)
    include_directories(${CUDAToolkit_INCLUDE_DIRS})

    target_link_libraries(heom_module PRIVATE
        CUDA::cudart
        CUDA::cublas
        CUDA::cusparse
    )
endif()

# ===============================
# Build type handling
# ===============================
find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found")
    target_link_libraries(heom_module PRIVATE OpenMP::OpenMP_CXX)
endif()

if(DEBUG_BUILD)
  message(STATUS "Debug build enabled")
  target_compile_definitions(heom_module PRIVATE DEBUG_BUILD)
  target_compile_options(heom_module PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O0 -g>
  )
  set(CMAKE_VERBOSE_MAKEFILE ON)
else()
  message(STATUS "Release build (default)")
  target_compile_definitions(heom_module PRIVATE RELEASE_BUILD)
  target_compile_options(heom_module PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-fPIC>)
endif()

if(HEOM_ENABLE_GPU)
  if(DEBUG_BUILD)
    target_compile_options(heom_module PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-G>)
  else()
    target_compile_options(heom_module PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
      $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  endif()
endif()

# ===============================
# Diagnostics
# ===============================
get_target_property(LINK_LIBS heom_module LINK_LIBRARIES)
message(STATUS "Linked Libraries: ${LINK_LIBS}")



# ===============================
# Install
# ===============================
set(CMAKE_INSTALL_PREFIX
    "${CMAKE_SOURCE_DIR}"
    CACHE PATH "Install path for development" FORCE
)

install(TARGETS heom_module
        LIBRARY DESTINATION HEOM_2DVS)