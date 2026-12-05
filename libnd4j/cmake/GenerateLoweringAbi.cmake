# cmake/GenerateLoweringAbi.cmake  (ADR-0115, INC-e19c86da9f8a)
# Invoked as a CMake -P script by the custom command sd_lowering_add_abi_command wires for one consumer
# (cmake/LoweringAbiConsumers.cmake). Writes ${OUT_FILE} defining <MACRO>_ABI: a deterministic SHA-256 over
# everything that decides the binary the consumer's lowering emits for a given pre-lowering text:
#   - the row's DIGEST_PREAMBLE lines (the consumer identity and its constant gate record);
#   - the lowering configuration (LOWERING_CONFIG_FILE): resolved build-time values the closure references
#     (type availability, selective types, default engine, ...) and, per consumer, resolved toolchain values
#     (Triton: compiler version/commit, recipe revisions, patch flags, CUDA toolkit version);
#   - the source text of every file in the hashed set (resolved at configure into LOWERING_SOURCES_FILE).
#     CheckLoweringAbiClosure.cmake proves at configure that this set contains the whole #include closure
#     of the consumer's lowering TUs, and that the row's TOOLCHAIN_FILES (pins and patch scripts) are in it.
#
# The consumer's cache key hashes the PRE-lowering text, so a change in the lowering would otherwise leave
# every key unchanged. Unlike LIBND4J_BUILD_STAMP the fingerprint is content-derived and nothing in it is
# machine-local, so an artifact produced on one host is loadable by any runtime built from the same lowering
# inputs (another PC, a CI bundle, a separately built Android runtime). Line endings are normalized so CRLF
# and LF checkouts of identical sources agree.
#
# Called with:
#   cmake -DCONSUMER=<row> -DOUT_FILE=<path/to/<stem>_abi.h> -DSOURCE_ROOT=<dir>
#         -DLOWERING_SOURCES_FILE=<one relative path per line>
#         -DLOWERING_CONFIG_FILE=<canonical name=value lines>
#         -P GenerateLoweringAbi.cmake

cmake_minimum_required(VERSION 3.15)

foreach(_required CONSUMER OUT_FILE SOURCE_ROOT LOWERING_SOURCES_FILE LOWERING_CONFIG_FILE)
    if(NOT DEFINED ${_required} OR "${${_required}}" STREQUAL "")
        message(FATAL_ERROR "GenerateLoweringAbi.cmake: ${_required} must be set via -D${_required}=...")
    endif()
endforeach()
foreach(_input_file LOWERING_SOURCES_FILE LOWERING_CONFIG_FILE)
    if(NOT EXISTS "${${_input_file}}")
        message(FATAL_ERROR "GenerateLoweringAbi.cmake: ${_input_file} is missing: ${${_input_file}}")
    endif()
endforeach()

include("${CMAKE_CURRENT_LIST_DIR}/LoweringAbiSourceSet.cmake")
sd_lowering_abi_field("${CONSUMER}" MACRO _macro)
sd_lowering_abi_field("${CONSUMER}" DIGEST_PREAMBLE _preamble)
sd_lowering_abi_field("${CONSUMER}" TOOLCHAIN_FILES _toolchain_files)
sd_lowering_abi_field("${CONSUMER}" TOOLCHAIN_EXTRA _toolchain_extra)

file(STRINGS "${LOWERING_SOURCES_FILE}" _lowering_sources)
list(FILTER _lowering_sources EXCLUDE REGEX "^[ \t]*$")
list(SORT _lowering_sources)
foreach(_required_member IN LISTS _toolchain_files)
    if(NOT _required_member IN_LIST _lowering_sources)
        message(FATAL_ERROR "GenerateLoweringAbi.cmake (${CONSUMER}): toolchain identity input is not hashed: ${_required_member}")
    endif()
endforeach()

file(READ "${LOWERING_CONFIG_FILE}" _lowering_config)
string(REPLACE "\r\n" "\n" _lowering_config "${_lowering_config}")

# Toolchain pins: fail closed on a missing or empty pin. Hashed below as file text. The pin the informational
# toolchain string names is the one the consumer's compiler is built against: a config line
# loweringLlvmPinVariable=<ManagedLlvmPins.cmake variable> selects it (the Triton CPU compiler uses the CPU pin);
# without one it is the GPU/Vulkan pin.
set(_pin_variable SD_MANAGED_LLVM_COMMIT_GPU)
if(_lowering_config MATCHES "(^|\n)loweringLlvmPinVariable=([A-Za-z0-9_]+)(\n|$)")
    set(_pin_variable "${CMAKE_MATCH_2}")
endif()
unset(${_pin_variable})
include("${SOURCE_ROOT}/cmake/ManagedLlvmPins.cmake")
if(NOT "${${_pin_variable}}" MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "GenerateLoweringAbi.cmake (${CONSUMER}): ${_pin_variable} is empty or malformed")
endif()

set(_digest_input "")
foreach(_preamble_line IN LISTS _preamble)
    string(APPEND _digest_input "${_preamble_line}\n")
endforeach()
string(APPEND _digest_input "loweringConfig\n${_lowering_config}\n")
foreach(_relative IN LISTS _lowering_sources)
    set(_path "${SOURCE_ROOT}/${_relative}")
    if(NOT EXISTS "${_path}")
        message(FATAL_ERROR "GenerateLoweringAbi.cmake (${CONSUMER}): lowering source is missing: ${_path}")
    endif()
    file(READ "${_path}" _content)
    string(REPLACE "\r\n" "\n" _content "${_content}")
    string(SHA256 _content_hash "${_content}")
    string(APPEND _digest_input "${_relative}\n${_content_hash}\n")
endforeach()
string(SHA256 _fingerprint "${_digest_input}")

file(SHA256 "${SOURCE_ROOT}/cmake/patch_external_llvm_coexistence.cmake" _patch_hash)
set(_toolchain "llvm=${${_pin_variable}};patches=${_patch_hash}${_toolchain_extra}")

# Built with string(APPEND), never as a CMake list: _toolchain holds ';' separators, which a list would split
# and an unquoted re-expansion would drop.
set(_header "/* Auto-generated by cmake/GenerateLoweringAbi.cmake (consumer ${CONSUMER}) -- do NOT edit. */\n")
string(APPEND _header "#ifndef ${_macro}_ABI_H\n")
string(APPEND _header "#define ${_macro}_ABI_H\n")
string(APPEND _header "#define ${_macro}_ABI \"${_fingerprint}\"\n")
string(APPEND _header "/* Informational only (recorded in .meta as loweringToolchain=); the identity is the ABI above. */\n")
string(APPEND _header "#define ${_macro}_TOOLCHAIN \"${_toolchain}\"\n")
string(APPEND _header "#endif /* ${_macro}_ABI_H */\n")

# Rewrite only on change so an unchanged lowering does not recompile the cache.
set(_existing "")
if(EXISTS "${OUT_FILE}")
    file(READ "${OUT_FILE}" _existing)
endif()
if(NOT _existing STREQUAL _header)
    file(WRITE "${OUT_FILE}" "${_header}")
endif()
