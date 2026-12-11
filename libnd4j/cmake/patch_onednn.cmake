# patch_onednn.cmake — libnd4j's source contract for the pinned oneDNN (ADR-0197)
#
# Called as PATCH_COMMAND from ExternalProject_Add(onednn_external) (Dependencies.cmake). All variables are passed
# via -D flags from the parent cmake.
#
# Required variables:
#   SOURCE_DIR          — oneDNN source tree root
#   ONEDNN_PATCH_DIGEST — SHA256 of this file at configure time (also part of the dependency-cache key)
#
# The anchors belong to the archive pinned in Dependencies.cmake (3.8.1 + SHA256). Unknown versions, missing anchors
# and partly modified anchors fail closed.
#
# src/common/cache_utils.hpp: cache_t::get_or_create publishes the creator's promise (get_or_add) before create()
# runs. A create() that throws -- a dnnl::error from a C++ primitive_desc a Graph backend compile builds -- unwound
# past that promise unfulfilled, so every waiter and every later lookup of the same key read std::future_error
# "Broken promise" instead of the library's error, and the poisoned entry stayed in the cache (remove_if_invalidated
# would itself throw from value.get()). Upstream main has the same code. The patch delivers the creator's exception
# to every waiter (set_exception), drops the entry, and rethrows the original exception; remove_if_invalidated treats
# a future that holds an exception as invalidated. OneDnnGraphCompileFailureDeliveryTest (platform-tests) is the
# witness.

if(NOT SOURCE_DIR OR NOT EXISTS "${SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "patch_onednn: SOURCE_DIR not set or invalid: '${SOURCE_DIR}'")
endif()
if(NOT ONEDNN_PATCH_DIGEST)
    message(FATAL_ERROR "patch_onednn: ONEDNN_PATCH_DIGEST not set")
endif()
file(SHA256 "${CMAKE_CURRENT_LIST_FILE}" _dnnl_actual_patch_digest)
if(NOT _dnnl_actual_patch_digest STREQUAL ONEDNN_PATCH_DIGEST)
    message(FATAL_ERROR "oneDNN source patch changed after configure; reconfigure before building")
endif()
file(READ "${SOURCE_DIR}/CMakeLists.txt" _dnnl_project)
if(NOT _dnnl_project MATCHES "set\\(PROJECT_VERSION \"3\\.8\\.1\"\\)")
    message(FATAL_ERROR "oneDNN source patch requires pinned 3.8.1")
endif()

# Keep an integrity-checked baseline for files this patch owns. Each invocation derives the COMPLETE replacement in
# memory from that baseline, so a later revision can change an old replacement without failing against its own prior
# edits, and an identical rerun never changes source timestamps. External edits after publication are rejected rather
# than overwritten. No download/update stamps, build trees or compiler caches are deleted.
function(_dnnl_contract_replace relative before after)
    set(_path "${SOURCE_DIR}/${relative}")
    set(_original "${SOURCE_DIR}/.libnd4j-source-patch/${relative}.original")
    string(MD5 _key "${relative}")
    get_property(_prepared GLOBAL PROPERTY "_dnnl_contract_path_${_key}" SET)
    if(NOT _prepared)
        if(NOT EXISTS "${_path}")
            message(FATAL_ERROR "oneDNN source patch: missing ${relative}")
        endif()
        file(READ "${_path}" _current)
        file(SHA256 "${_path}" _current_hash)
        if(EXISTS "${_original}")
            file(READ "${_original}" _text)
            file(SHA256 "${_original}" _original_hash)
            file(READ "${_original}.sha256" _original_receipt)
            if(NOT _original_hash STREQUAL _original_receipt)
                message(FATAL_ERROR "oneDNN source patch: corrupt baseline for ${relative}")
            endif()
            set(_last_hash "${_original_hash}")
            if(EXISTS "${_original}.published")
                file(READ "${_original}.published" _last_hash)
            endif()
            if(NOT _current_hash STREQUAL _last_hash AND NOT _current_hash STREQUAL _original_hash)
                message(FATAL_ERROR "oneDNN source patch: external edits in ${relative}; refusing overwrite")
            endif()
        else()
            get_filename_component(_original_dir "${_original}" DIRECTORY)
            file(MAKE_DIRECTORY "${_original_dir}")
            set(_text "${_current}")
            file(WRITE "${_original}" "${_text}")
            file(WRITE "${_original}.sha256" "${_current_hash}")
        endif()
        set_property(GLOBAL PROPERTY "_dnnl_contract_path_${_key}" "${relative}")
        set_property(GLOBAL PROPERTY "_dnnl_contract_text_${_key}" "${_text}")
        set_property(GLOBAL APPEND PROPERTY _dnnl_contract_files "${_key}")
    endif()
    get_property(_text GLOBAL PROPERTY "_dnnl_contract_text_${_key}")
    string(FIND "${_text}" "${before}" _at)
    if(_at EQUAL -1)
        message(FATAL_ERROR "oneDNN source patch: unknown anchor in ${relative}")
    endif()
    string(LENGTH "${before}" _len)
    math(EXPR _rest_start "${_at} + ${_len}")
    string(SUBSTRING "${_text}" ${_rest_start} -1 _rest)
    string(FIND "${_rest}" "${before}" _duplicate)
    if(NOT _duplicate EQUAL -1)
        message(FATAL_ERROR "oneDNN source patch: ambiguous anchor in ${relative}")
    endif()
    string(REPLACE "${before}" "${after}" _text "${_text}")
    set_property(GLOBAL PROPERTY "_dnnl_contract_text_${_key}" "${_text}")
endfunction()

function(_dnnl_contract_publish)
    get_property(_files GLOBAL PROPERTY _dnnl_contract_files)
    foreach(_key IN LISTS _files)
        get_property(_relative GLOBAL PROPERTY "_dnnl_contract_path_${_key}")
        get_property(_text GLOBAL PROPERTY "_dnnl_contract_text_${_key}")
        set(_path "${SOURCE_DIR}/${_relative}")
        file(READ "${_path}" _current)
        if(NOT _current STREQUAL _text)
            file(WRITE "${_path}" "${_text}")
        endif()
        file(SHA256 "${_path}" _published_hash)
        file(WRITE "${SOURCE_DIR}/.libnd4j-source-patch/${_relative}.original.published" "${_published_hash}")
    endforeach()
endfunction()

# std::current_exception / std::exception_ptr for the create() guard below.
_dnnl_contract_replace("src/common/cache_utils.hpp"
    "#include <future>\n"
    "#include <exception>\n#include <future>\n")

# get_or_create: a create() that throws delivers that exception to every waiter of this key and leaves no entry
# behind, then the creator rethrows it.
_dnnl_contract_replace("src/common/cache_utils.hpp"
    [=[
            cache_object_t cv = create(create_context);
            if (cv.status != status::success) {]=]
    [=[
            // libnd4j (patch_onednn.cmake): a create() that throws delivers its exception to every waiter and
            // leaves no entry behind. Unpatched, the promise was destroyed unfulfilled, so every waiter and every
            // later lookup of this key read std::future_error "Broken promise" instead of the original error.
            cache_object_t cv = [&]() -> cache_object_t {
                try {
                    return create(create_context);
                } catch (...) {
                    p_promise.set_exception(std::current_exception());
                    remove_if_invalidated(key);
                    throw;
                }
            }();
            if (cv.status != status::success) {]=])

# remove_if_invalidated: a future holding the creator's exception is invalidated too (get() rethrows it, so it never
# reaches is_empty()).
_dnnl_contract_replace("src/common/cache_utils.hpp"
    [=[
        const auto &value = it->second.value_;
        // If the entry is not invalidated
        if (!value.get().is_empty()) { return; }]=]
    [=[
        const auto &value = it->second.value_;
        // If the entry is not invalidated. libnd4j (patch_onednn.cmake): a future holding the creator's exception
        // is invalidated too; get() rethrows that exception, so it never reaches is_empty().
        bool invalidated = false;
        try {
            invalidated = value.get().is_empty();
        } catch (...) {
            invalidated = true;
        }
        if (!invalidated) { return; }]=])

# cpu_pooling_list.cpp (D-F32): oneDNN's jit_uni_pooling_bwd_t folds overlapping
# pooling windows in descending ow order (x64/jit_uni_pool_kernel.cpp:892-918),
# producing a 1-ULP rounding discrepancy against native's ascending window fold.
# Eager pooling skips jit:* via next_impl() (onednnPrimitives.cpp), but oneDNN
# Graph (op_executable.cpp pool_bwd_executable_t) takes the first matching entry
# in cpu_pooling_list.cpp. Restricting the CPU backward list to the ascending
# implementations (nchw_pooling_bwd_t, nhwc_pooling_bwd_t, ref_pooling_bwd_t)
# guarantees ascending window fold across both the primitive and Graph APIs.
_dnnl_contract_replace("src/cpu/cpu_pooling_list.cpp"
    [=[        {{backward}, REG_BWD_PK({
            CPU_INSTANCE_X64(jit_uni_pooling_bwd_t<avx512_core_fp16, f16>)
            CPU_INSTANCE_X64(jit_uni_pooling_bwd_t<avx512_core, bf16>)
            CPU_INSTANCE_X64(jit_uni_pooling_bwd_t<avx512_core, f32>)
            CPU_INSTANCE_X64(jit_uni_pooling_bwd_t<avx2, f32>)
            CPU_INSTANCE_X64(jit_uni_pooling_bwd_t<avx, f32>)
            CPU_INSTANCE_X64(jit_uni_pooling_bwd_t<sse41, f32>)
            CPU_INSTANCE_AARCH64(jit_uni_pooling_bwd_t<sve_512, f32>)
            CPU_INSTANCE_AARCH64(jit_uni_pooling_bwd_t<sve_256, f32>)
            CPU_INSTANCE(nchw_pooling_bwd_t<bf16>)]=]
    [=[        {{backward}, REG_BWD_PK({
            // libnd4j (patch_onednn.cmake, D-F32): skip descending-ow jit_uni_pooling_bwd_t
            // so both primitive and Graph APIs fold overlapping windows in ascending order.
            CPU_INSTANCE(nchw_pooling_bwd_t<bf16>)]=])

# Publish only after EVERY pinned anchor has validated successfully.
_dnnl_contract_publish()

message(STATUS "patch_onednn: oneDNN 3.8.1 source contract ready")
