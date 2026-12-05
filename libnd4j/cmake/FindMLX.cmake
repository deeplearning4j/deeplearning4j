# FindMLX.cmake — Locate a pre-installed MLX C++ library (ml-explore/mlx).
#
# Cross-platform: MLX ships a Metal backend (macOS arm64), a CPU backend, and
# a CUDA backend (Linux/other). The library name is the same on every
# platform ("mlx" -> libmlx.dylib/libmlx.so/libmlx.a); find_library()'s
# standard prefix/suffix rules resolve the right file per platform.
#
# Search paths: MLX_ROOT, ENV{MLX_ROOT}, CMAKE_BINARY_DIR/mlx_install,
#               /usr/local, /usr, /opt/homebrew
#
# Output variables:
#   MLX_FOUND         — TRUE if header + library located
#   MLX_INCLUDE_DIRS  — Path to mlx/ headers
#   MLX_LIBRARIES     — Full path to libmlx library

if(MLX_FOUND)
    return()
endif()

set(_mlx_search_paths
    ${MLX_ROOT}
    $ENV{MLX_ROOT}
    "${CMAKE_BINARY_DIR}/mlx_install"
    /usr/local
    /usr
    /opt/homebrew
)

# Find header
find_path(MLX_INCLUDE_DIR
    NAMES mlx/mlx.h
    PATHS ${_mlx_search_paths}
    PATH_SUFFIXES include
    NO_DEFAULT_PATH
)

# Find library (shared or static; libmlx.dylib / libmlx.so / libmlx.a)
find_library(MLX_LIBRARY
    NAMES mlx
    PATHS ${_mlx_search_paths}
    PATH_SUFFIXES lib lib64
    NO_DEFAULT_PATH
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(MLX
    REQUIRED_VARS MLX_LIBRARY MLX_INCLUDE_DIR
)

if(MLX_FOUND)
    set(MLX_INCLUDE_DIRS ${MLX_INCLUDE_DIR})
    set(MLX_LIBRARIES ${MLX_LIBRARY})
    mark_as_advanced(MLX_INCLUDE_DIR MLX_LIBRARY)
endif()
