# =============================================================================
# TypeAvailability.cmake - the single per-type availability table (ADR type-list unit)
#
# One record per DataType storage value. Two attributes are resolved from ONE
# table and consumed by every producer (resolved record, SD_SINGLE_TYPE_<n>_COMPILED
# flags, HAS_ defs, config.h, carrier macros):
#
#   AVAILABLE : the type exists in this build (HAS_ family derives from it).
#   RENDERED  : the type is instantiated in the template matrix.
#   CARRIER   : the type is the ABI carrier of a scalar argument (DOUBLE: Context
#               T-args, INT64: I-args/index, BOOL: B-args). A carrier is its OWN
#               axis: it does not make the type AVAILABLE and does not touch HAS_X.
#
# Invariant: RENDERED is a subset of AVAILABLE. INSTANTIATED = RENDERED + CARRIER.
# Unknown type names are FATAL at configure time (no fallback, no silent mapping).
# =============================================================================

# ALL-mode sets (file scope so they exist before any lookup is made).
# AVAILABLE = every storage enum (QINT8/16, both FP8 formats, HALF2, UTF16/32 included).
# RENDERED  = the instantiated set: 14 historical types + both FP8 formats + UTF16/32.
#             HALF2 and QINT8/16 are AVAILABLE but not RENDERED.
set(SD_TYPE_AVAIL_ALL_AVAILABLE
    "BOOL;FLOAT8;FLOAT8_E5M2;HALF;HALF2;FLOAT32;DOUBLE;INT8;INT16;INT32;INT64;UINT8;UINT16;UINT32;UINT64;QINT8;QINT16;BFLOAT16;UTF8;UTF16;UTF32"
    CACHE INTERNAL "ALL-mode AVAILABLE type set" FORCE)
set(SD_TYPE_AVAIL_ALL_RENDERED
    "BOOL;FLOAT8;FLOAT8_E5M2;HALF;FLOAT32;DOUBLE;INT8;INT16;INT32;INT64;UINT8;UINT16;UINT32;UINT64;BFLOAT16;UTF8;UTF16;UTF32"
    CACHE INTERNAL "ALL-mode RENDERED type set" FORCE)

# enum number -> canonical name (source: array/DataType.h). INHERIT=0 / ANY=100 / AUTO=200 are not
# storage types and deliberately absent: callers must reject them before reaching the table layer.
set(SD_TYPE_ENUM_MAP
    "1:BOOL;2:FLOAT8;3:HALF;4:HALF2;5:FLOAT32;6:DOUBLE;7:INT8;8:INT16;9:INT32;10:INT64;11:UINT8;12:UINT16;13:UINT32;14:UINT64;15:QINT8;16:QINT16;17:BFLOAT16;19:FLOAT8_E5M2;50:UTF8;51:UTF16;52:UTF32"
    CACHE INTERNAL "enum number -> canonical name (type availability table)" FORCE)

# sd_type_table_lookup(<user-or-canonical-name> <out_available> <out_rendered> <out_has> [<out_carrier>])
#   out_available : canonical enum name(s) if the name resolves, else ""
#   out_rendered  : canonical enum name(s) if this type renders in SELECTIVE lists, else ""
#   out_has       : the HAS_ family for the type (list)
#   out_carrier   : (optional) 1 if the record is an ABI carrier, else 0
function(sd_type_table_lookup input_type out_available out_rendered out_has)
    # Case-insensitive: every existing consumer lower-cases before matching.
    string(TOLOWER "${input_type}" _t)

    set(_avail "")
    set(_rend  "")
    set(_has   "")
    set(_carrier 0)

    if(_t STREQUAL "bool")
        set(_avail BOOL)
        set(_rend BOOL)
        set(_has HAS_BOOL)
        set(_carrier 1)

    # FLOAT8 family: ONE availability unit; naming either format selects both.
    elseif(_t STREQUAL "float8" OR _t STREQUAL "float8_e4m3" OR _t STREQUAL "e4m3"
           OR _t STREQUAL "float8_e5m2" OR _t STREQUAL "e5m2")
        set(_avail FLOAT8;FLOAT8_E5M2)
        set(_rend  FLOAT8;FLOAT8_E5M2)
        set(_has HAS_FLOAT8)

    elseif(_t STREQUAL "half" OR _t STREQUAL "float16")
        set(_avail HALF)
        set(_rend HALF)
        set(_has HAS_HALF;HAS_FLOAT16)

    # HALF2: AVAILABLE=yes RENDERED=no.
    elseif(_t STREQUAL "half2")
        set(_avail HALF2)
        set(_rend  "")
        set(_has HAS_HALF2)

    elseif(_t STREQUAL "float32" OR _t STREQUAL "float")
        set(_avail FLOAT32)
        set(_rend FLOAT32)
        set(_has HAS_FLOAT32;HAS_FLOAT)

    elseif(_t STREQUAL "double" OR _t STREQUAL "float64")
        set(_avail DOUBLE)
        set(_rend DOUBLE)
        set(_has HAS_DOUBLE;HAS_FLOAT64)
        set(_carrier 1)

    elseif(_t STREQUAL "bfloat16" OR _t STREQUAL "bfloat")
        set(_avail BFLOAT16)
        set(_rend BFLOAT16)
        set(_has HAS_BFLOAT16;HAS_BFLOAT)

    elseif(_t STREQUAL "int8" OR _t STREQUAL "int8_t" OR _t STREQUAL "signedchar")
        set(_avail INT8)
        set(_rend INT8)
        set(_has HAS_INT8;HAS_INT8_T)
    elseif(_t STREQUAL "int16" OR _t STREQUAL "int16_t" OR _t STREQUAL "int16type")
        set(_avail INT16)
        set(_rend INT16)
        set(_has HAS_INT16;HAS_INT16_T)
    elseif(_t STREQUAL "int32" OR _t STREQUAL "int32_t" OR _t STREQUAL "int"
           OR _t STREQUAL "int32type")
        set(_avail INT32)
        set(_rend INT32)
        set(_has HAS_INT32;HAS_INT32_T;HAS_INT)
    elseif(_t STREQUAL "int64" OR _t STREQUAL "int64_t" OR _t STREQUAL "long"
           OR _t STREQUAL "longtype")
        set(_avail INT64)
        set(_rend INT64)
        set(_has HAS_INT64;HAS_INT64_T;HAS_LONG)
        set(_carrier 1)

    elseif(_t STREQUAL "uint8" OR _t STREQUAL "uint8_t" OR _t STREQUAL "unsignedchar")
        set(_avail UINT8)
        set(_rend UINT8)
        set(_has HAS_UINT8;HAS_UINT8_T)
    elseif(_t STREQUAL "uint16" OR _t STREQUAL "uint16_t" OR _t STREQUAL "uint16type")
        set(_avail UINT16)
        set(_rend UINT16)
        set(_has HAS_UINT16;HAS_UINT16_T)
    elseif(_t STREQUAL "uint32" OR _t STREQUAL "uint32_t" OR _t STREQUAL "uint32type")
        set(_avail UINT32)
        set(_rend UINT32)
        set(_has HAS_UINT32;HAS_UINT32_T)
    elseif(_t STREQUAL "uint64" OR _t STREQUAL "uint64_t" OR _t STREQUAL "unsignedlong")
        set(_avail UINT64)
        set(_rend UINT64)
        set(_has HAS_UINT64;HAS_UINT64_T;HAS_UNSIGNEDLONG)

    # Quantized types are first-class names of QINT8/QINT16 (not their carrier ints).
    # AVAILABLE=yes, RENDERED=no: no generator rows instantiate them.
    elseif(_t STREQUAL "qint8")
        set(_avail QINT8)
        set(_rend "")
        set(_has HAS_QINT8)
    elseif(_t STREQUAL "qint16")
        set(_avail QINT16)
        set(_rend "")
        set(_has HAS_QINT16)

    elseif(_t STREQUAL "utf8" OR _t STREQUAL "std::string")
        set(_avail UTF8)
        set(_rend UTF8)
        set(_has HAS_UTF8;HAS_STD_STRING)
    elseif(_t STREQUAL "utf16" OR _t STREQUAL "std::u16string")
        set(_avail UTF16)
        set(_rend UTF16)
        set(_has HAS_UTF16;HAS_STD_U16STRING)
    elseif(_t STREQUAL "utf32" OR _t STREQUAL "std::u32string")
        set(_avail UTF32)
        set(_rend UTF32)
        set(_has HAS_UTF32;HAS_STD_U32STRING)

    # quint8/quint16 (and any other spelling) are NOT resolved: no DataType exists for them, so the
    # lookup returns empty and the caller's FATAL fires.
    endif()

    set(${out_available} "${_avail}" PARENT_SCOPE)
    set(${out_rendered}  "${_rend}"  PARENT_SCOPE)
    set(${out_has}       "${_has}"   PARENT_SCOPE)
    if(ARGC GREATER 4)
        set(${ARGV4} "${_carrier}" PARENT_SCOPE)
    endif()
endfunction()

# sd_type_table_enum_lookup(<enum number> <out_available> <out_rendered>)
# Reverse map from the SAME records the by-name lookup serves. FATAL on a number with no record.
function(sd_type_table_enum_lookup input_num out_available out_rendered)
    foreach(_pair IN LISTS SD_TYPE_ENUM_MAP)
        if(_pair MATCHES "^${input_num}:(.+)$")
            sd_type_table_lookup("${CMAKE_MATCH_1}" _a _r _h)
            set(${out_available} "${_a}" PARENT_SCOPE)
            set(${out_rendered}  "${_r}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
    message(FATAL_ERROR "sd_type_table_enum_lookup: enum ${input_num} has no record in the availability table. If this is INHERIT(0)/ANY(100)/AUTO(200), the caller must guard it before calling the table layer.")
endfunction()

# sd_type_table_enum_name(<enum number> <out_name>): canonical name for an enum number ("" if none).
function(sd_type_table_enum_name input_num out_name)
    set(${out_name} "" PARENT_SCOPE)
    foreach(_pair IN LISTS SD_TYPE_ENUM_MAP)
        if(_pair MATCHES "^${input_num}:(.+)$")
            set(${out_name} "${CMAKE_MATCH_1}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

# sd_type_table_name_enum(<canonical name> <out_number>): enum number for a canonical name ("" if none).
function(sd_type_table_name_enum input_name out_num)
    set(${out_num} "" PARENT_SCOPE)
    foreach(_pair IN LISTS SD_TYPE_ENUM_MAP)
        if(_pair MATCHES "^([0-9]+):${input_name}$")
            set(${out_num} "${CMAKE_MATCH_1}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

# sd_resolve_type_availability(MODE <ALL-flag> REQUESTED <verbatim list> SELECTIVE_LIST <list> OUT_FILE <path>)
# Called ONCE from validate_and_process_types() after the mode decision is final. Configure-time by
# construction: every FATAL here surfaces in the configure log, never as a mid-compile death.
function(sd_resolve_type_availability)
    cmake_parse_arguments(ARG "" "OUT_FILE" "MODE;REQUESTED;SELECTIVE_LIST" ${ARGN})
    if(NOT ARG_OUT_FILE)
        message(FATAL_ERROR "sd_resolve_type_availability: OUT_FILE is required")
    endif()
    if(ARG_MODE)
        set(_mode ALL)
        set(_requested "${ARG_REQUESTED}")
        set(_available "${SD_TYPE_AVAIL_ALL_AVAILABLE}")
        set(_rendered  "${SD_TYPE_AVAIL_ALL_RENDERED}")
        if(NOT _available)
            message(FATAL_ERROR "sd_resolve_type_availability: ALL-mode AVAILABLE set is EMPTY; the type table is broken - refusing (no fallback).")
        endif()
        if(NOT _rendered)
            message(FATAL_ERROR "sd_resolve_type_availability: ALL-mode RENDERED set is EMPTY; the type table is broken - refusing (no fallback).")
        endif()
    else()
        set(_mode SELECTIVE)
        set(_requested "${ARG_REQUESTED}")
        set(_available "")
        set(_rendered  "")
        foreach(_t IN LISTS ARG_SELECTIVE_LIST)
            sd_type_table_lookup("${_t}" _avail _rend _haslist)
            if(NOT _avail)
                message(FATAL_ERROR "sd_resolve_type_availability: requested type '${_t}' is not in the availability table. Unknown names are FATAL (quint8/quint16 have no DataType; use qint8/qint16 for the quantized types).")
            endif()
            list(APPEND _available ${_avail})
            if(_rend)
                list(APPEND _rendered ${_rend})
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _available)
        list(REMOVE_DUPLICATES _rendered)
        if(NOT _rendered)
            message(FATAL_ERROR "sd_resolve_type_availability: selective list '${ARG_SELECTIVE_LIST}' renders ZERO types; refusing (no fallback).")
        endif()
    endif()

    # CARRIER axis: derived from the table records, never named here.
    set(_carriers "")
    foreach(_t IN LISTS SD_TYPE_AVAIL_ALL_AVAILABLE)
        sd_type_table_lookup("${_t}" _ca _cr _ch _cc)
        if(_cc)
            list(APPEND _carriers ${_ca})
        endif()
    endforeach()
    # INSTANTIATED = RENDERED + CARRIER (the set the scalar-API explicit instantiations emit).
    set(_instantiated ${_rendered})
    foreach(_c IN LISTS _carriers)
        if(NOT "${_c}" IN_LIST _instantiated)
            list(APPEND _instantiated ${_c})
        endif()
    endforeach()
    foreach(_r IN LISTS _rendered)
        if(NOT "${_r}" IN_LIST _available)
            message(FATAL_ERROR "sd_resolve_type_availability: RENDERED type ${_r} is not AVAILABLE (RENDERED subset of AVAILABLE violated).")
        endif()
    endforeach()

    # FP8 pairing: naming either format selects both.
    if("FLOAT8" IN_LIST _available AND NOT "FLOAT8_E5M2" IN_LIST _available)
        message(FATAL_ERROR "sd_resolve_type_availability: FLOAT8 present without FLOAT8_E5M2 (FP8 pairing broken)")
    endif()

    # HAS family = union of per-type HAS aliases of AVAILABLE, sorted, deduplicated.
    set(_has "")
    foreach(_t IN LISTS _available)
        sd_type_table_lookup("${_t}" _avail _rend _haslist)
        list(APPEND _has ${_haslist})
    endforeach()
    list(REMOVE_DUPLICATES _has)
    list(SORT _has)

    list(LENGTH _available _n_avail)
    list(LENGTH _rendered  _n_rend)

    # The resolved record. The lane (native_build.sh selective_verify) reads MODE=, REQUESTED= (whole
    # line, verbatim) and HAS= (the only whitespace-split key). AVAILABLE/RENDERED/CARRIER/INSTANTIATED
    # keep CMake list form (';').
    string(REPLACE ";" " " _has_spaced "${_has}")
    file(WRITE  "${ARG_OUT_FILE}" "MODE=${_mode}\n")
    file(APPEND "${ARG_OUT_FILE}" "REQUESTED=${_requested}\n")
    file(APPEND "${ARG_OUT_FILE}" "AVAILABLE=${_available}\n")
    file(APPEND "${ARG_OUT_FILE}" "RENDERED=${_rendered}\n")
    file(APPEND "${ARG_OUT_FILE}" "CARRIER=${_carriers}\n")
    file(APPEND "${ARG_OUT_FILE}" "INSTANTIATED=${_instantiated}\n")
    file(APPEND "${ARG_OUT_FILE}" "HAS=${_has_spaced}\n")

    set(SD_TYPE_AVAIL_MODE            "${_mode}"         CACHE INTERNAL "resolved type availability mode" FORCE)
    set(SD_TYPE_AVAIL_REQUESTED       "${_requested}"    CACHE INTERNAL "user type list, verbatim" FORCE)
    set(SD_TYPE_AVAIL_AVAILABLE       "${_available}"    CACHE INTERNAL "" FORCE)
    set(SD_TYPE_AVAIL_RENDERED        "${_rendered}"     CACHE INTERNAL "" FORCE)
    set(SD_TYPE_AVAIL_CARRIER         "${_carriers}"     CACHE INTERNAL "" FORCE)
    set(SD_TYPE_AVAIL_INSTANTIATED    "${_instantiated}" CACHE INTERNAL "" FORCE)
    set(SD_TYPE_AVAIL_HAS             "${_has}"          CACHE INTERNAL "" FORCE)
    set(SD_TYPE_AVAIL_AVAILABLE_COUNT ${_n_avail}        CACHE INTERNAL "" FORCE)
    set(SD_TYPE_AVAIL_RENDERED_COUNT  ${_n_rend}         CACHE INTERNAL "" FORCE)
    set(SD_TYPE_AVAIL_FILE            "${ARG_OUT_FILE}"  CACHE INTERNAL "" FORCE)
endfunction()

# sd_type_avail_carrier_header_text(<out_var>)
# The carrier-axis macros written ONCE into the aggregate generated header (system/selective_rendering.h):
#   SD_CARRIER_<X> 1                 for each carrier record (no define for non-carriers), every mode
#   SD_CARRIER_ONLY_TYPES_L / _TYPES carriers that are NOT rendered, ascending enum order, literals
#                                    byte-identical to the TTYPE_* rows. EMPTY means a truly empty define.
function(sd_type_avail_carrier_header_text out_var)
    if(NOT DEFINED SD_TYPE_AVAIL_MODE)
        message(FATAL_ERROR "sd_type_avail_carrier_header_text: sd_resolve_type_availability has not run; include order broken.")
    endif()
    set(_text "// ----------------------------------------------------------------------------\n")
    string(APPEND _text "// CARRIER axis (type availability table): ABI carriers of scalar arguments.\n")
    string(APPEND _text "// A carrier is NOT a rendered kernel type; HAS_<X> keeps its RENDERED meaning.\n")
    string(APPEND _text "// ----------------------------------------------------------------------------\n")
    set(_only_l "")
    set(_only "")
    # Ascending enum-number order (the SD_COMMON_TYPES_L order).
    foreach(_n IN ITEMS 1 6 10)
        sd_type_table_enum_name(${_n} _name)
        if(_name AND "${_name}" IN_LIST SD_TYPE_AVAIL_CARRIER)
            string(APPEND _text "#define SD_CARRIER_${_name} 1\n")
            if(NOT "${_name}" IN_LIST SD_TYPE_AVAIL_RENDERED)
                if(_name STREQUAL "BOOL")
                    set(_elem "(BOOL, bool)")
                elseif(_name STREQUAL "DOUBLE")
                    set(_elem "(DOUBLE, double)")
                elseif(_name STREQUAL "INT64")
                    set(_elem "(INT64, LongType)")
                endif()
                string(APPEND _only_l " , ${_elem}")
                if(_only STREQUAL "")
                    set(_only "${_elem}")
                else()
                    string(APPEND _only " , ${_elem}")
                endif()
            endif()
        endif()
    endforeach()
    # Every carrier record must be one of the three literal rows above; a new carrier needs a row here.
    foreach(_c IN LISTS SD_TYPE_AVAIL_CARRIER)
        if(NOT "${_c}" STREQUAL "BOOL" AND NOT "${_c}" STREQUAL "DOUBLE" AND NOT "${_c}" STREQUAL "INT64")
            message(FATAL_ERROR "sd_type_avail_carrier_header_text: carrier ${_c} has no SD_CARRIER_ONLY_TYPES element literal; add its row.")
        endif()
    endforeach()
    string(APPEND _text "#define SD_CARRIER_ONLY_TYPES_L${_only_l}\n")
    string(APPEND _text "#define SD_CARRIER_ONLY_TYPES ${_only}\n\n")
    set(${out_var} "${_text}" PARENT_SCOPE)
endfunction()

# sd_type_avail_instantiated_flag(<enum number> <out_value>): 1 iff the type is INSTANTIATED
# (RENDERED or CARRIER), else 0. A literal computed from the one table.
function(sd_type_avail_instantiated_flag input_num out_value)
    sd_type_table_enum_name(${input_num} _name)
    if(NOT _name)
        message(FATAL_ERROR "sd_type_avail_instantiated_flag: enum ${input_num} has no record in the availability table.")
    endif()
    if("${_name}" IN_LIST SD_TYPE_AVAIL_INSTANTIATED)
        set(${out_value} 1 PARENT_SCOPE)
    else()
        set(${out_value} 0 PARENT_SCOPE)
    endif()
endfunction()

# sd_type_avail_config_defines(<out_var>): the `#define HAS_<X> 1` lines of config.h, from the resolved record.
# The same list drives the target compile definitions (apply_type_definitions_to_target), so config.h, the
# compile definitions and type_availability.resolved cannot disagree. Used by every config.h producer.
function(sd_type_avail_config_defines out_var)
    if(NOT DEFINED SD_TYPE_AVAIL_MODE)
        message(FATAL_ERROR "sd_type_avail_config_defines: sd_resolve_type_availability has not run; include order broken.")
    endif()
    set(_text "")
    foreach(_h IN LISTS SD_TYPE_AVAIL_HAS)
        string(APPEND _text "#define ${_h} 1\n")
    endforeach()
    set(${out_var} "${_text}" PARENT_SCOPE)
endfunction()
