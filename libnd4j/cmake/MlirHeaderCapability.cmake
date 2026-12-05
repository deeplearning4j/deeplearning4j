# MlirHeaderCapability.cmake
#
# The ONE definition of the header-capability probe shared by every producer of
# LLVM/MLIR capability macros:
#   - FindMLIR.cmake (the MLIR helper's own package discovery), and
#   - sd_triton_host_capability_produce() in Dependencies.cmake (the capability
#     producer owned by the install that setup_triton provisions).
#
# _sd_mlir_header_capability(<definition> <relative_header>)
#   Sets <definition> to TRUE when <relative_header> exists under one of the
#   directories listed in MLIR_INCLUDE_DIRS (the caller scopes that variable to
#   the include dirs whose headers the consumers will actually compile against),
#   FALSE otherwise. Every TRUE result is appended to
#   _sd_mlir_capability_definitions as "<definition>=1" for callers that publish
#   compile definitions from that list.
#
# This file defines only a macro (macros are global), so including it from a
# function scope and again from another leaks no variables and re-runs no
# package discovery. INC-triton-cpu-mlir-gap: including the whole finder from
# the Triton producer ran find_package twice and, with include_guard on the
# finder, left setup_mlir() without MLIR_FOUND in its own function scope.
include_guard(GLOBAL)

macro(_sd_mlir_header_capability definition relative_header)
    set(${definition} FALSE)
    foreach(_mlir_include_dir IN LISTS MLIR_INCLUDE_DIRS)
        if(EXISTS "${_mlir_include_dir}/${relative_header}")
            set(${definition} TRUE)
            list(APPEND _sd_mlir_capability_definitions "${definition}=1")
            break()
        endif()
    endforeach()
endmacro()
