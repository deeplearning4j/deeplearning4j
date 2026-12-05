# patch_openvino.cmake — Download and populate ALL OpenVINO dependencies
#
# Called as PATCH_COMMAND from ExternalProject_Add. All variables are passed
# via -D flags from the parent cmake.
#
# Required variables:
#   SOURCE_DIR   — OpenVINO source tree root
#   DOWNLOAD_DIR — Shared download cache directory
#   TBB_INSTALL_DIR — Where to build/install TBB (passed back to OV cmake as TBBROOT)
#   *_URL / *_COMMIT — Download URL + commit for each submodule tarball
#
# This script:
# 1. Downloads each submodule tarball (if not cached)
# 2. Extracts into the correct path in the OpenVINO source tree
# 3. Downloads and builds TBB from source (so OpenVINO never hits its wget path)
# 4. Patches OpenVINO's cmake to use our TBB

if(NOT SOURCE_DIR OR NOT EXISTS "${SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "patch_openvino: SOURCE_DIR not set or invalid: '${SOURCE_DIR}'")
endif()

# Compiler semantics are patched BEFORE dependency acquisition. These exact
# anchors belong to the archive pinned by setup_openvino (2026.0.0 + SHA256).
# Unknown versions, missing anchors and partly modified anchors fail closed.
if(COMPILER_PATCH_DIGEST)
    file(SHA256 "${CMAKE_CURRENT_LIST_FILE}" _ov_actual_patch_digest)
    if(NOT _ov_actual_patch_digest STREQUAL COMPILER_PATCH_DIGEST)
        message(FATAL_ERROR "OpenVINO compiler patch changed after configure; reconfigure before building")
    endif()
endif()
file(READ "${SOURCE_DIR}/src/core/include/openvino/core/version.hpp" _ov_version_header)
foreach(_name MAJOR MINOR PATCH)
    set(_value 0)
    if(_name STREQUAL "MAJOR")
        set(_value 2026)
    endif()
    if(NOT _ov_version_header MATCHES "#define OPENVINO_VERSION_${_name}[ \t]+${_value}([\r\n]|$)")
        message(FATAL_ERROR "OpenVINO no-contraction patch requires pinned 2026.0.0 (${_name})")
    endif()
endforeach()

# Keep an integrity-checked baseline for files this patch owns. Each invocation
# derives the COMPLETE replacement in memory from that baseline. Thus a later
# revision can change an old replacement without failing against its own prior
# edits, and an identical rerun never changes source timestamps. External edits
# after publication are rejected rather than overwritten. No download/update
# stamps, vendor dependencies or compiler caches are deleted.
function(_ov_contract_replace relative before after)
    set(_path "${SOURCE_DIR}/${relative}")
    set(_original "${SOURCE_DIR}/.libnd4j-compiler-patch/${relative}.original")
    string(MD5 _key "${relative}")
    get_property(_prepared GLOBAL PROPERTY "_ov_contract_path_${_key}" SET)
    if(NOT _prepared)
        if(NOT EXISTS "${_path}")
            message(FATAL_ERROR "OpenVINO compiler patch: missing ${relative}")
        endif()
        file(READ "${_path}" _current)
        file(SHA256 "${_path}" _current_hash)
        if(EXISTS "${_original}")
            file(READ "${_original}" _text)
            file(SHA256 "${_original}" _original_hash)
            file(READ "${_original}.sha256" _original_receipt)
            if(NOT _original_hash STREQUAL _original_receipt)
                message(FATAL_ERROR "OpenVINO compiler patch: corrupt baseline for ${relative}")
            endif()
            set(_last_hash "${_original_hash}")
            if(EXISTS "${_original}.published")
                file(READ "${_original}.published" _last_hash)
            endif()
            if(NOT _current_hash STREQUAL _last_hash AND NOT _current_hash STREQUAL _original_hash)
                message(FATAL_ERROR "OpenVINO compiler patch: external edits in ${relative}; refusing overwrite")
            endif()
        else()
            get_filename_component(_original_dir "${_original}" DIRECTORY)
            file(MAKE_DIRECTORY "${_original_dir}")
            set(_text "${_current}")
            file(WRITE "${_original}" "${_text}")
            file(WRITE "${_original}.sha256" "${_current_hash}")
        endif()
        set_property(GLOBAL PROPERTY "_ov_contract_path_${_key}" "${relative}")
        set_property(GLOBAL PROPERTY "_ov_contract_text_${_key}" "${_text}")
        set_property(GLOBAL APPEND PROPERTY _ov_contract_files "${_key}")
    endif()
    get_property(_text GLOBAL PROPERTY "_ov_contract_text_${_key}")
    string(FIND "${_text}" "${before}" _at)
    if(_at EQUAL -1)
        message(FATAL_ERROR "OpenVINO compiler patch: unknown anchor in ${relative}")
    endif()
    string(LENGTH "${before}" _len)
    math(EXPR _rest_start "${_at} + ${_len}")
    string(SUBSTRING "${_text}" ${_rest_start} -1 _rest)
    string(FIND "${_rest}" "${before}" _duplicate)
    if(NOT _duplicate EQUAL -1)
        message(FATAL_ERROR "OpenVINO compiler patch: ambiguous anchor in ${relative}")
    endif()
    string(REPLACE "${before}" "${after}" _text "${_text}")
    set_property(GLOBAL PROPERTY "_ov_contract_text_${_key}" "${_text}")
endfunction()

function(_ov_contract_publish)
    get_property(_files GLOBAL PROPERTY _ov_contract_files)
    foreach(_key IN LISTS _files)
        get_property(_relative GLOBAL PROPERTY "_ov_contract_path_${_key}")
        get_property(_text GLOBAL PROPERTY "_ov_contract_text_${_key}")
        set(_path "${SOURCE_DIR}/${_relative}")
        file(READ "${_path}" _current)
        if(NOT _current STREQUAL _text)
            file(WRITE "${_path}" "${_text}")
        endif()
        file(SHA256 "${_path}" _published_hash)
        file(WRITE "${SOURCE_DIR}/.libnd4j-compiler-patch/${_relative}.original.published" "${_published_hash}")
    endforeach()
endfunction()

# A real copyable, mergeable RuntimeAttribute, not an inert rt_info boolean.
# Its presence is OR-merged by copy_runtime_info, survives Model/LIR cloning,
# participates in deterministic cache hashing and round-trips CPU cached IR.
set(_ov_no_contract_header [=[// Generated by libnd4j/cmake/patch_openvino.cmake; Apache-2.0.
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>

#include "openvino/core/any.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/runtime_attribute.hpp"
#include "openvino/op/select.hpp"
namespace ov {
// NoContraction protects the primitive's input operation(s) AND its result.
// FpRoundingBoundary protects only the already-rounded result: a store after
// Add does not forbid an otherwise allowed FMA *inside* that Add's body.
class NoContraction : public RuntimeAttribute {
public:
    OPENVINO_RTTI("NoContraction", "0", RuntimeAttribute);
    Any merge(const NodeVector&) const override { return NoContraction{}; }
    Any merge(const OutputVector&) const override { return NoContraction{}; }
    // Presence is the complete value; returning true retains the zero-state
    // marker in XML/model-cache serialization and deterministic graph hashes.
    bool visit_attributes(AttributeVisitor&) override { return true; }
    std::string to_string() const override { return "true"; }
};
class FpRoundingBoundary : public RuntimeAttribute {
public:
    OPENVINO_RTTI("FpRoundingBoundary", "0", RuntimeAttribute);
    Any merge(const NodeVector&) const override { return FpRoundingBoundary{}; }
    Any merge(const OutputVector&) const override { return FpRoundingBoundary{}; }
    // Presence is the complete value; returning true retains the zero-state
    // marker in XML/model-cache serialization and deterministic graph hashes.
    bool visit_attributes(AttributeVisitor&) override { return true; }
    std::string to_string() const override { return "true"; }
};
// A data-movement primitive copies opaque storage, not values in f32.
// Keep its declared precision through compiler retargeting (Gather/Reshape/
// Concat support every byte width without arithmetic conversions).
// It is never copied onto a node with a boolean output. ConvertPrecision
// skips an exact node whole, and it re-types a boolean to u8 only on a node it
// visits, so a held boolean keeps an element type the CPU plugin's Eltwise
// cannot load ("unsupported src_prc: boolean"). ConstantFolding merges the
// attributes of every input onto the node it folds
// (copy_runtime_info_from_input_values), which made a comparison folded over
// a held constant a held boolean Constant (CompareAndSet at HALF/BFLOAT16:
// compare >= 0 over its storage-rounded compare). The KernelExpr lane already
// keeps the mark off the boolean clones it makes (cloneRuntimeInfo); this
// keeps it off every boolean node a pass derives.
// It is never copied onto a Select either. No Select is held (the lane never
// marks one; OpenVinoGraphBackend's requireNoStorageExactSelect fails closed on
// one), because ConvertPrecision skips a held node whole, condition included:
// its boolean producer is re-typed to u8 while the Select is never relaxed to
// read it (extend_select_type), and validation refuses the u8 condition.
// NopElimination's identity-Reshape removal (replace_output_update_name ->
// copy_runtime_info({select, reshape}, select)) copied a held Reshape's mark
// onto the Select it read (clipbynorm HALF: Select_1022, fused_names
// "Reshape_1040, Select_1022").
class StorageExact : public RuntimeAttribute {
public:
    OPENVINO_RTTI("StorageExact", "0", RuntimeAttribute);
    Any merge(const NodeVector&) const override { return StorageExact{}; }
    Any merge(const OutputVector&) const override { return StorageExact{}; }
    using RuntimeAttribute::is_copyable;
    bool is_copyable(const std::shared_ptr<Node>& to) const override {
        if (to) {
            if (ov::is_type<op::v1::Select>(to)) return false;
            for (const auto& output : to->outputs()) {
                if (output.get_element_type() == element::boolean) return false;
            }
        }
        return true;
    }
    bool visit_attributes(AttributeVisitor&) override { return true; }
    std::string to_string() const override { return "true"; }
};
inline bool storage_is_exact(const std::shared_ptr<const Node>& node) {
    return node->get_rt_info().count(StorageExact::get_type_info_static()) != 0;
}
inline void disable_fp_contract(const std::shared_ptr<Node>& node) {
    node->get_rt_info()[NoContraction::get_type_info_static()] = NoContraction{};
}
inline void mark_fp_rounding_boundary(const std::shared_ptr<Node>& node) {
    node->get_rt_info()[FpRoundingBoundary::get_type_info_static()] = FpRoundingBoundary{};
}
inline bool fp_contract_inputs_are_disabled(const std::shared_ptr<const Node>& node) {
    return node->get_rt_info().count(NoContraction::get_type_info_static()) != 0;
}
inline bool fp_contract_is_disabled(const std::shared_ptr<const Node>& node) {
    return fp_contract_inputs_are_disabled(node) ||
           node->get_rt_info().count(FpRoundingBoundary::get_type_info_static()) != 0;
}
// The Snippets fusion group of a node. tokenize_node merges a node into an
// input Subgraph only when both carry the same group (or either carries
// none). The KernelExpr lane gives the slots of an island groups whose
// fused bodies fit the vector-register pool: two slots that each fit can
// overflow it once Snippets fuses them into one body. A node that merges
// nodes of several groups (a MOC fusion across slots) takes the largest id,
// the downstream slot's group.
class SnippetsFusionGroup : public RuntimeAttribute {
public:
    OPENVINO_RTTI("SnippetsFusionGroup", "0", RuntimeAttribute);
    SnippetsFusionGroup() = default;
    explicit SnippetsFusionGroup(int64_t group) : id(group) {}
    Any merge(const NodeVector& nodes) const override {
        int64_t merged = id;
        for (const auto& node : nodes) {
            const auto& rt = node->get_rt_info();
            auto it = rt.find(get_type_info_static());
            if (it != rt.end()) merged = std::max(merged, it->second.as<SnippetsFusionGroup>().id);
        }
        return SnippetsFusionGroup{merged};
    }
    Any merge(const OutputVector& outputs) const override {
        int64_t merged = id;
        for (const auto& output : outputs) {
            const auto& rt = output.get_rt_info();
            auto it = rt.find(get_type_info_static());
            if (it != rt.end()) merged = std::max(merged, it->second.as<SnippetsFusionGroup>().id);
        }
        return SnippetsFusionGroup{merged};
    }
    bool visit_attributes(AttributeVisitor& visitor) override {
        visitor.on_attribute("id", id);
        return true;
    }
    std::string to_string() const override { return std::to_string(id); }
    int64_t id = 0;
};
inline void set_snippets_fusion_group(const std::shared_ptr<Node>& node, int64_t group) {
    node->get_rt_info()[SnippetsFusionGroup::get_type_info_static()] = SnippetsFusionGroup{group};
}
// True when `node` carries a fusion group; `group` receives it.
inline bool snippets_fusion_group(const Node& node, int64_t& group) {
    const auto& rt = node.get_rt_info();
    auto it = rt.find(SnippetsFusionGroup::get_type_info_static());
    if (it == rt.end()) return false;
    group = it->second.as<SnippetsFusionGroup>().id;
    return true;
}
// Defined in src/common/snippets/src/pass/tokenization.cpp (patched in by
// this same script's _ov_contract_replace call for that file below), not
// here: the implementation needs ov::snippets::pass::SetSnippetsNodeType
// and SnippetsNodeType::SkippedByPlugin, declared in the Snippets-internal
// header snippets/pass/tokenization.hpp, which Dependencies.cmake's
// openvino_interface target never exposes outside OpenVINO's own build (its
// SYSTEM INTERFACE include dirs are OPENVINO_INSTALL_DIR's runtime/include
// and include only -- Snippets/intel_cpu-plugin headers are
// implementation-private and never installed). Marking a node with this
// excludes it from Snippets' tokenizer fusing it into ANY Subgraph
// (SetSnippetsNodeType(node, SkippedByPlugin); collapse_subgraph.cpp's own
// AppropriateForSubgraph check respects it), splitting the surrounding
// nodes into separate, independently register-allocated Subgraphs instead
// of letting one oversized fused Subgraph overflow the JIT's physical
// vector-register pool (assign_registers.cpp's own hard assert).
void mark_snippets_fusion_boundary(const std::shared_ptr<Node>& node);
// Declared here only -- unlike mark_snippets_fusion_boundary above, this one
// needs no body injected anywhere: ov::disable_divide_conversion already has
// a real, exported TRANSFORMATIONS_API definition upstream
// (src/common/transformations/src/transformations/rt_info/
// nonconvertible_divide.cpp, part of the transformations component this
// backend already links through openvino_interface), which ConvertDivide's
// own convert_divide() already checks via ov::divide_is_nonconvertible
// before rewriting a Divide into Power(-1)+Multiply (two roundings instead
// of one, and a different result for operands outside exact reciprocal
// range). Its declaring header, transformations/rt_info/
// nonconvertible_divide.hpp, is -- like Snippets' tokenization.hpp above --
// a transformations-component-private header Dependencies.cmake's
// openvino_interface never exposes (its SYSTEM INTERFACE include dirs are
// OPENVINO_INSTALL_DIR's runtime/include only), so a matching extern
// declaration here is what makes the already-compiled, already-linked
// symbol callable from our own lane code instead of reinventing it.
void disable_divide_conversion(const std::shared_ptr<Node>& node);
}  // namespace ov
]=])
# Upstream's SDK version is unchanged by this compiler extension. Publish the
# same digest used by Dependencies.cmake so persistent compiled-model blobs
# cannot cross compiler-policy revisions. Do not delete either cache namespace.
file(SHA256 "${CMAKE_CURRENT_LIST_FILE}" _ov_compiler_patch_digest)
string(APPEND _ov_no_contract_header
    "\n#define SD_OPENVINO_COMPILER_PATCH_ID \"${_ov_compiler_patch_digest}\"\n")
set(_ov_no_contract_path "${SOURCE_DIR}/src/core/include/openvino/core/no_contraction.hpp")
if(EXISTS "${_ov_no_contract_path}")
    file(READ "${_ov_no_contract_path}" _existing_contract)
    if(NOT _existing_contract MATCHES "^// Generated by libnd4j/cmake/patch_openvino.cmake;")
        message(FATAL_ERROR "OpenVINO compiler patch: unmanaged no_contraction.hpp")
    endif()
else()
    set(_existing_contract "")
endif()
if(NOT _existing_contract STREQUAL _ov_no_contract_header)
    file(WRITE "${_ov_no_contract_path}" "${_ov_no_contract_header}")
endif()

_ov_contract_replace("src/common/transformations/src/transformations/rt_info/attributes.cpp"
    "#include \"transformations/rt_info/attributes.hpp\""
    "#include \"transformations/rt_info/attributes.hpp\"\n#include \"openvino/core/no_contraction.hpp\"")
_ov_contract_replace("src/common/transformations/src/transformations/rt_info/attributes.cpp"
    "ov::pass::Attributes::Attributes() {"
    "ov::pass::Attributes::Attributes() {\n    register_factory<ov::NoContraction>();\n    register_factory<ov::FpRoundingBoundary>();\n    register_factory<ov::StorageExact>();\n    register_factory<ov::SnippetsFusionGroup>();")

# wrap_node_as_subgraph uses clone_with_new_inputs directly, which unlike
# Model::clone does not copy runtime attributes onto the body primitive.
_ov_contract_replace("src/common/snippets/src/op/subgraph.cpp"
    "    auto body_node = node->clone_with_new_inputs(body_inputs);"
    "    auto body_node = node->clone_with_new_inputs(body_inputs);\n    ov::copy_runtime_info(node, body_node);")

# tokenize_node attaches every later node of a Subgraph through
# Node::copy_with_new_inputs, which copies tensor names and control
# dependencies but no runtime attribute either. Without this the marks above
# survive only on a Subgraph's first node: a Multiply and an Add that both
# joined an existing Subgraph reach MulAddToFMA unmarked and contract
# (a*b*c1+c2 differed from native in 1 bit on 5% of elements, while every
# two-node pair was exact because one of its nodes was the first).
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
    "    auto body_node = node->copy_with_new_inputs(internal_inputs);"
    "    auto body_node = node->copy_with_new_inputs(internal_inputs);\n    ov::copy_runtime_info(node, body_node);")

# Defines ov::mark_snippets_fusion_boundary (declared, not defined, in the
# no_contraction.hpp literal above): reopens ov::snippets::pass's own TU
# after it closes so the body can reach SetSnippetsNodeType/SnippetsNodeType
# without this patch needing to expose the Snippets-internal tokenization.hpp
# outside OpenVINO's own build. Anchored on this file's own namespace-closing
# comment, which this vendored 2026.0.0 source has exactly once.
_ov_contract_replace("src/common/snippets/src/pass/tokenization.cpp"
    "}  // namespace ov::snippets::pass"
    "}  // namespace ov::snippets::pass\n\nnamespace ov {\n// See no_contraction.hpp's declaration of this function for why the\n// definition lives here instead.\nvoid mark_snippets_fusion_boundary(const std::shared_ptr<ov::Node>& node) {\n    ov::snippets::pass::SetSnippetsNodeType(node, ov::snippets::pass::SnippetsNodeType::SkippedByPlugin);\n}\n}  // namespace ov")

# Fusion groups (ov::SnippetsFusionGroup, in the no_contraction.hpp literal
# above). Snippets fuses a node into its producers' Subgraphs, so adjacent
# KernelExpr slots of an island fuse into one body; two slots that each fit
# the vector-register pool overflowed it together, and compile_model refused
# the island ("not enough registers"). The lane groups slots whose fused body
# it simulated to fit (assignOpenVinoFusionGroup); tokenize_node merges a node
# only into input Subgraphs of one group. A node without a group takes its
# first grouped input Subgraph's, so it never joins two groups into one body.
# The merged Subgraph keeps the group through build_subgraph and
# copy_runtime_info over the replaced nodes.
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
    "#include \"snippets/utils/tokenization_utils.hpp\"\n"
    "#include \"snippets/utils/tokenization_utils.hpp\"\n#include \"openvino/core/no_contraction.hpp\"\n")
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
    "    for (const auto& input_node : ov::as_node_vector(input_values)) {\n        if (auto subgraph = ov::as_type_ptr<op::Subgraph>(input_node)) {\n"
    "    // The KernelExpr lane's fusion groups (ov::SnippetsFusionGroup): the node joins the input Subgraphs of one group\n    // only, its own or, when it carries none, the first grouped input Subgraph's, so an ungrouped node never joins\n    // two groups into one body. An input Subgraph without a group joins freely; one of another group stays an\n    // external input.\n    int64_t fusion_group = 0;\n    bool has_fusion_group = ov::snippets_fusion_group(*node, fusion_group);\n    for (const auto& input_node : ov::as_node_vector(input_values)) {\n        if (!has_fusion_group && ov::is_type<op::Subgraph>(input_node)) {\n            has_fusion_group = ov::snippets_fusion_group(*input_node, fusion_group);\n        }\n    }\n    const auto same_fusion_group = [&](const std::shared_ptr<Node>& other) {\n        int64_t theirs = 0;\n        return !has_fusion_group || !ov::snippets_fusion_group(*other, theirs) || theirs == fusion_group;\n    };\n    for (const auto& input_node : ov::as_node_vector(input_values)) {\n        if (auto subgraph = ov::as_type_ptr<op::Subgraph>(input_node); subgraph && same_fusion_group(subgraph)) {\n")
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
    "        if (ov::is_type<op::Subgraph>(input_node) && !cyclicDependencyIsIntoduced(input_node, currentTopoBounds)) {\n"
    "        if (ov::is_type<op::Subgraph>(input_node) && same_fusion_group(input_node) &&\n            !cyclicDependencyIsIntoduced(input_node, currentTopoBounds)) {\n")
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
    "                        if (auto to_replace_with =\n                                ov::as_type_ptr<op::Subgraph>(subgraph->get_input_node_shared_ptr(i))) {\n"
    "                        if (auto to_replace_with =\n                                ov::as_type_ptr<op::Subgraph>(subgraph->get_input_node_shared_ptr(i));\n                            to_replace_with && same_fusion_group(to_replace_with)) {\n")

# tokenize_node's cycle test (cyclicDependencyIsIntoduced, tokenization_utils.cpp:168-203; called at :225-228 for
# the node, :231 per input Subgraph, :287 for the ternary merge's Subgraph) compared the largest TopologicalOrder of
# the candidate's parents with the smallest of its other children. That proxy is sound only while the order rises
# along every edge, and a merged Subgraph keeps only one order, so it both refused merges that close no cycle (a
# Subgraph whose side reader is ordered below another parent of the node: the KernelExpr lane's fusion groups then
# fragmented into extra Subgraphs) and, unpatched, accepted merges that did ("Loop detected during topological
# sort", graph_util.hpp). The test is now exact: merging closes a cycle exactly when a path leaves the merged nodes
# and comes back through a node outside them. The merged nodes have no such path among themselves, so the walk goes
# producer-ward (inputs and control dependencies, which topological_sort also follows) from the producers that stay
# outside, and a merged node it reaches is the cycle. It reads no TopologicalOrder, so EnumerateNodes' orders and the
# merged Subgraph's order are unused (GetTopologicalOrder has no other reader in the vendored tree) and the earlier
# order-spacing and placement hunks are gone with the proxy. A refusal stands for the rest of the merge, as the
# bounds only narrowed: the refused input is already an external input of the node, so accepting it on a later
# visit would feed the merged Subgraph from itself.
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
[=[    /*
     * Checks if the passed node introduces loop dependency for given topological bounds (pair of maxParentOrder,
     * minChildOrder). The bounds are presumed to be without dependency. The bounds are updated if no dependency is
     * introduced by the node.
     */
    const auto cyclicDependencyIsIntoduced = [&node](const std::shared_ptr<Node>& nodeToExamine,
                                                     std::pair<int64_t, int64_t>& currentBounds) -> bool {
        assert(currentBounds.first < currentBounds.second && "Invalid currentBounds passed");
        const auto& parentNodes = ov::as_node_vector(nodeToExamine->input_values());
        const int64_t maxParentOrder =
            std::accumulate(parentNodes.begin(),
                            parentNodes.end(),
                            currentBounds.first,
                            [](int64_t maxOrder, const std::shared_ptr<Node>& n) {
                                if (ov::is_type_any_of<ov::op::v0::Constant, ov::op::v0::Parameter>(n)) {
                                    return maxOrder;
                                }
                                return std::max(maxOrder, GetTopologicalOrder(n));
                            });
        const auto& childNodes = nodeToExamine->get_users();
        // Skip the node being attached, since it will be a part of subgraph and can't introduce loop dependency
        const int64_t minChildOrder = std::accumulate(childNodes.begin(),
                                                      childNodes.end(),
                                                      currentBounds.second,
                                                      [&node](int64_t minOrder, const std::shared_ptr<Node>& n) {
                                                          if (ov::is_type<ov::op::v0::Result>(n) || n == node) {
                                                              return minOrder;
                                                          }
                                                          return std::min(minOrder, GetTopologicalOrder(n));
                                                      });
        if (maxParentOrder < minChildOrder) {
            currentBounds = std::pair<int64_t, int64_t>(maxParentOrder, minChildOrder);
            return false;
        }
        return true;
    };
]=]
[=[    /*
     * Whether merging nodeToExamine into the Subgraph being built (the node and the input Subgraphs merged so far)
     * closes a cycle: a path that leaves the merged nodes and returns to them through a node outside them. The
     * merged nodes have no such path among themselves, so the walk follows producers (inputs and control
     * dependencies) from those that stay outside, and a merged node it reaches is the cycle. A refusal stands for the
     * rest of this merge: the refused input already is an external input of the node.
     */
    std::unordered_set<const Node*> merged_nodes{node.get()};
    std::unordered_set<const Node*> refused_nodes;
    const auto producers_of = [](const Node* consumer) {
        std::vector<const Node*> producers;
        for (const auto& input : consumer->inputs()) {
            producers.push_back(input.get_source_output().get_node());
        }
        for (const auto& dependency : consumer->get_control_dependencies()) {
            producers.push_back(dependency.get());
        }
        return producers;
    };
    const auto cyclicDependencyIsIntoduced = [&](const std::shared_ptr<Node>& nodeToExamine) -> bool {
        if (merged_nodes.count(nodeToExamine.get()) != 0U) {
            return false;
        }
        if (refused_nodes.count(nodeToExamine.get()) != 0U) {
            return true;
        }
        merged_nodes.insert(nodeToExamine.get());
        std::unordered_set<const Node*> visited;
        std::vector<const Node*> pending;
        for (const Node* member : merged_nodes) {
            for (const Node* producer : producers_of(member)) {
                if (merged_nodes.count(producer) == 0U && visited.insert(producer).second) {
                    pending.push_back(producer);
                }
            }
        }
        bool cycle = false;
        while (!pending.empty() && !cycle) {
            const Node* current = pending.back();
            pending.pop_back();
            for (const Node* producer : producers_of(current)) {
                if (merged_nodes.count(producer) != 0U) {
                    cycle = true;
                    break;
                }
                if (visited.insert(producer).second) {
                    pending.push_back(producer);
                }
            }
        }
        if (cycle) {
            merged_nodes.erase(nodeToExamine.get());
            refused_nodes.insert(nodeToExamine.get());
        }
        return cycle;
    };
]=])
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
[=[    std::pair<int64_t, int64_t> currentTopoBounds{-1, LONG_MAX};
    cyclicDependencyIsIntoduced(node, currentTopoBounds);
    assert(!cyclicDependencyIsIntoduced(node, currentTopoBounds) &&
           "Cyclic dependency is introduced by the node itself");
]=] "")
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
    "!cyclicDependencyIsIntoduced(input_node, currentTopoBounds)) {\n"
    "!cyclicDependencyIsIntoduced(input_node)) {\n")
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
    "if (cyclicDependencyIsIntoduced(to_replace_with, currentTopoBounds)) {"
    "if (cyclicDependencyIsIntoduced(to_replace_with)) {")

# The reachability test above treats every edge between two merged nodes as internal, but tokenize_node stitched
# one only when the node itself read the same value (the ternary merge, is_recurrent). An input Subgraph S' reading
# output k of another input Subgraph S, while the node reads only S's output j, kept S.out_k as an external input of
# the new Subgraph (:339-341). So the replaced S survived as that input's producer, and S's copy of the ops behind
# out_k reached no body Result (S' is merged, so out_k gets no side Result at :417-444). Model::get_ordered_ops walks
# producers from the Results, so those ops and any Parameter only they read are not in the LinearIR. A body
# Parameter with no consumer is what OptimizeDomain::run dereferences (optimize_domain.cpp:116-118, an empty
# consumer set's begin()) -- the census SIGSEGV in Expression::get_node. The order proxy never reached this: the
# node's largest parent order (S') was at least S's smallest other child (S'), so it refused S.
# Every such edge is now stitched to the producer's body Result: when the input's producer is a Subgraph the node
# reads (on any output) of the node's fusion group with a cloned body, the cycle test decides it as for any input
# Subgraph, and an accepted producer is merged by the loop's own visit. A refused one stays outside: the merge
# without it is cycle-free (the reader was admitted with it outside), so the edge stays external, except in the
# ternary case, which aborts as before. The stitch reads the producer body's Result at the edge's own output index;
# the ternary merge read Result 0 (consumer.get_source_output() is the Parameter's output 0) and rebound through
# replace_source_output(Node), output 0 of the Result's producer, so a ternary merge on another output of a
# multi-output Subgraph stitched the wrong value.
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
[=[                    } else if (is_recurrent(subgraph->input_value(i))) {
                        remark(13) << "ternary merge is conducted " << subgraph->input_value(i).get_node_shared_ptr()
                                   << '\n';

                        auto internal = input_body_parameters[i];
                        auto internal_consumers = internal->outputs();
                        if (auto to_replace_with =
                                ov::as_type_ptr<op::Subgraph>(subgraph->get_input_node_shared_ptr(i));
                            to_replace_with && same_fusion_group(to_replace_with)) {
                            // todo: In principle, we can still attach the node to the subgraph if cyclic dependency is
                            // introduced during ternary merge.
                            //  Need to support.
                            if (cyclicDependencyIsIntoduced(to_replace_with)) {
                                return abort(
                                    "Attempt to perform recurrent merge for cyclic-dependent subgraphs. Aborting.");
                            }
                            for (const auto& output : internal_consumers) {
                                for (auto consumer : output.get_target_inputs()) {
                                    auto other_body = clones[subgraph->get_input_node_shared_ptr(i)];
                                    auto other_body_result =
                                        other_body->get_results()[consumer.get_source_output().get_index()];
                                    auto result_producer = other_body_result->input(0).get_source_output();

                                    consumer.replace_source_output(result_producer.get_node_shared_ptr());
                                }
                            }
                        } else {
                            external_inputs.push_back(subgraph->input_value(i));
                            body_parameters.push_back(input_body_parameters[i]);
                        }
                    } else {
]=]
[=[                    } else if (const auto producer =
                                   ov::as_type_ptr<op::Subgraph>(subgraph->get_input_node_shared_ptr(i));
                               producer && same_fusion_group(producer) && clones.count(producer) != 0U &&
                               std::any_of(input_values.begin(),
                                           input_values.end(),
                                           [&](const ov::Output<ov::Node>& in) {
                                               return in.get_node() == producer.get();
                                           })) {
                        // An edge between two input Subgraphs of this merge: stitched inside the merged body when the
                        // producer joins the merge (the cycle test's decision, as for any input Subgraph; the loop's
                        // own visit to it then merges it). A refused producer stays outside, so its edge stays an
                        // external input, except when the node reads the same value (the ternary merge).
                        if (cyclicDependencyIsIntoduced(producer)) {
                            if (is_recurrent(subgraph->input_value(i))) {
                                return abort(
                                    "Attempt to perform recurrent merge for cyclic-dependent subgraphs. Aborting.");
                            }
                            external_inputs.push_back(subgraph->input_value(i));
                            body_parameters.push_back(input_body_parameters[i]);
                        } else {
                            remark(13) << "internal edge is stitched " << subgraph->input_value(i) << '\n';
                            const auto& producer_result =
                                clones[producer]->get_results()[subgraph->input_value(i).get_index()];
                            input_body_parameters[i]->output(0).replace(producer_result->input_value(0));
                        }
                    } else {
]=])

# The stitch and the cycle walk must agree, so a later edit to either cannot drift silently again: the walk merged
# exactly the node and the input Subgraphs the merge took (a producer the stitch accepted is one of them), and no
# external input of the new Subgraph is produced inside the merge. A disagreement is a tokenizer defect, thrown by name
# from compile_model instead of leaving a consumerless body Parameter for OptimizeDomain to dereference.
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
[=[    fusedNames += node->get_friendly_name();
]=]
[=[    if (merged_nodes.size() != input_subgraphs.size() + 1U) {
        OPENVINO_THROW("tokenize_node at ",
                       node->get_friendly_name(),
                       ": the cycle walk merged ",
                       merged_nodes.size() - 1U,
                       " input Subgraphs but the merge took ",
                       input_subgraphs.size());
    }
    for (const auto& input_subgraph : input_subgraphs) {
        if (merged_nodes.count(input_subgraph.get()) == 0U) {
            OPENVINO_THROW("tokenize_node at ",
                           node->get_friendly_name(),
                           ": input Subgraph ",
                           input_subgraph->get_friendly_name(),
                           " was merged without the cycle walk accepting it");
        }
    }
    for (const auto& external_input : external_inputs) {
        if (merged_nodes.count(external_input.get_node()) != 0U) {
            OPENVINO_THROW("tokenize_node at ",
                           node->get_friendly_name(),
                           ": external input ",
                           external_input,
                           " is produced inside the merge; the stitch and the cycle walk disagree");
        }
    }
    fusedNames += node->get_friendly_name();
]=])

set(_ov_fma "src/plugins/intel_cpu/src/transformations/snippets/common/pass/mul_add_to_fma.cpp")
_ov_contract_replace("${_ov_fma}" "#include \"mul_add_to_fma.hpp\""
    "#include \"mul_add_to_fma.hpp\"\n#include \"openvino/core/no_contraction.hpp\"")
_ov_contract_replace("${_ov_fma}" "        if (transformation_callback(add)) {"
    "        if (transformation_callback(add) || ov::fp_contract_is_disabled(multiply) ||\n            ov::fp_contract_inputs_are_disabled(add)) {")

_ov_contract_replace("${_ov_fma}"
    "        ov::copy_runtime_info({a.get_node_shared_ptr(), b.get_node_shared_ptr(), c.get_node_shared_ptr()}, fma);"
    "        ov::copy_runtime_info({multiply, add}, fma);")

# Snippets orders an expression's consumers (std::set<ExpressionPort>) by port
# index, then by the Expression's heap ADDRESS (expression_port.cpp:73-77), and
# FuseLoops fuses the first qualifying lower loop in that order and stops
# (fuse_loops.cpp:317-364). Which loop run moves next to which -- the LinearIR
# order, hence every live range and the register count assign_registers.cpp:190
# checks -- was a function of the allocator's history, not of the model: the
# same HALF transform_strict/RationalTanhDerivative body (227 nodes at the 16
# register pool) compiled fresh in two clean processes and was refused, fresh,
# in a third that had imported other models first (INC-bf9c95e8cda8). Each
# Expression takes an immutable creation order (a copy -- Expression::clone --
# draws its own) and consumers are ordered by it: the LinearIR's construction
# order, which the libnd4j register sweep (OpenVinoKernelExprLane.cpp,
# simulate) models. The address remains the key only for an expired
# expression, which no live consumer set holds. Snippets is a static library of
# the CPU plugin, so the one counter is that plugin's.
# tokenize_node keeps the Subgraphs a merge absorbs in a std::unordered_set (tokenization_utils.cpp:143) and builds
# the merged body's Results by iterating it (:425-466): each absorbed Subgraph's outputs read outside the merge, then
# the node's own. An unordered_set's iteration order is unspecified (libstdc++: bucket placement of the shared_ptr's
# address, and rehashing), so a merge of two or more input Subgraphs ordered its Results by heap address. The
# LinearIR is built from that order (lowered/linear_ir.cpp:147-156 visits the Results in list order), so it set
# every live range assign_registers checks, the same class as the FuseLoops consumer order below
# (INC-bf9c95e8cda8). The merge now iterates the absorbed Subgraphs in the order it met them, the node's input
# order: the order the libnd4j register sweep's tokenizer replay (OpenVinoKernelExprLane.cpp, TokenizerReplay)
# models. The set stays for membership.
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
    "    // inputs that are already subgraphs\n    std::unordered_set<std::shared_ptr<Node>> input_subgraphs;\n"
    "    // inputs that are already subgraphs\n    std::unordered_set<std::shared_ptr<Node>> input_subgraphs;\n    // the same Subgraphs in the order the merge meets them (the node's input order), for every order-dependent walk\n    std::vector<std::shared_ptr<Node>> input_subgraph_order;\n")
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
    "            if (!input_subgraphs.count(input_node)) {\n                input_subgraphs.insert(input_node);\n"
    "            if (!input_subgraphs.count(input_node)) {\n                input_subgraphs.insert(input_node);\n                input_subgraph_order.push_back(input_node);\n")
_ov_contract_replace("src/common/snippets/src/utils/tokenization_utils.cpp"
    "    for (const auto& subgraph : input_subgraphs) {\n        // we should summurize"
    "    for (const auto& subgraph : input_subgraph_order) {\n        // we should summurize")

set(_ov_expr_hpp "src/common/snippets/include/snippets/lowered/expression.hpp")
_ov_contract_replace("${_ov_expr_hpp}"
    "#include <cstddef>\n#include <memory>\n#include <openvino/core/node.hpp>"
    "#include <cstddef>\n#include <cstdint>\n#include <memory>\n#include <openvino/core/node.hpp>")
_ov_contract_replace("${_ov_expr_hpp}"
    "class Expression : public std::enable_shared_from_this<Expression> {\n    friend class LinearIR;"
    "// An Expression's immutable creation order (libnd4j compiler patch): drawn once per construction; a copy draws\n// its own and assignment keeps the target's.\nclass ExpressionCreationOrder {\npublic:\n    ExpressionCreationOrder() : m_value(next()) {}\n    ExpressionCreationOrder(const ExpressionCreationOrder&) : m_value(next()) {}\n    ExpressionCreationOrder& operator=(const ExpressionCreationOrder&) {\n        return *this;\n    }\n    uint64_t value() const {\n        return m_value;\n    }\n\nprivate:\n    static uint64_t next();\n    uint64_t m_value;\n};\n\nclass Expression : public std::enable_shared_from_this<Expression> {\n    friend class LinearIR;")
_ov_contract_replace("${_ov_expr_hpp}"
    "    double get_exec_num() const {\n        return m_exec_num;\n    }\n"
    "    double get_exec_num() const {\n        return m_exec_num;\n    }\n    uint64_t get_creation_order() const {\n        return m_creation_order.value();\n    }\n")
_ov_contract_replace("${_ov_expr_hpp}"
    "    double m_exec_num = 0;\n    std::set<Reg> m_live_regs;\n};"
    "    double m_exec_num = 0;\n    std::set<Reg> m_live_regs;\n    ExpressionCreationOrder m_creation_order;\n};")
set(_ov_expr_cpp "src/common/snippets/src/lowered/expression.cpp")
_ov_contract_replace("${_ov_expr_cpp}"
    "#include <cassert>\n#include <cstddef>\n#include <exception>"
    "#include <atomic>\n#include <cassert>\n#include <cstddef>\n#include <cstdint>\n#include <exception>")
_ov_contract_replace("${_ov_expr_cpp}"
    "namespace ov::snippets::lowered {\n\nExpression::Expression(const std::shared_ptr<Node>& n,"
    "namespace ov::snippets::lowered {\n\nuint64_t ExpressionCreationOrder::next() {\n    static std::atomic<uint64_t> counter{0};\n    return counter.fetch_add(1, std::memory_order_relaxed);\n}\n\nExpression::Expression(const std::shared_ptr<Node>& n,")
_ov_contract_replace("src/common/snippets/src/lowered/expression_port.cpp"
    "    return (lhs.get_index() < rhs.get_index()) ||\n           (lhs.get_index() == rhs.get_index() && lhs.get_expr() < rhs.get_expr());"
    "    if (lhs.get_index() != rhs.get_index()) {\n        return lhs.get_index() < rhs.get_index();\n    }\n    const auto l = lhs.get_expr();\n    const auto r = rhs.get_expr();\n    if (l && r && l->get_creation_order() != r->get_creation_order()) {\n        return l->get_creation_order() < r->get_creation_order();\n    }\n    return l < r;")

# A marked conversion is an explicit typed rounding barrier. The CPU f32
# inference preference must not retarget f32->f16/bf16->f32 to f32->f32.
_ov_contract_replace("src/common/transformations/src/transformations/convert_precision.cpp"
    "#include \"transformations/convert_precision.hpp\""
    "#include \"transformations/convert_precision.hpp\"\n#include \"openvino/core/no_contraction.hpp\"")
_ov_contract_replace("src/common/transformations/src/transformations/convert_precision.cpp"
    "bool fuse_type_to_convert(const std::shared_ptr<ov::Node>& node, const precisions_map& precisions) {"
    "bool fuse_type_to_convert(const std::shared_ptr<ov::Node>& node, const precisions_map& precisions) {\n    if (ov::fp_contract_is_disabled(node)) return false;")
_ov_contract_replace("src/common/transformations/src/transformations/common_optimizations/nop_elimination.cpp"
    "#include \"transformations/common_optimizations/nop_elimination.hpp\""
    "#include \"transformations/common_optimizations/nop_elimination.hpp\"\n#include \"openvino/core/no_contraction.hpp\"")
_ov_contract_replace("src/common/transformations/src/transformations/common_optimizations/nop_elimination.cpp"
    "        if (convert_begin->get_input_element_type(0) == convert_end->get_element_type()) {"
    "        if (ov::fp_contract_is_disabled(convert_begin) || ov::fp_contract_is_disabled(convert_end)) return false;\n        if (convert_begin->get_input_element_type(0) == convert_end->get_element_type()) {")

# A declared storage-only region must not be converted f64->f32, i64->i32,
# f16->f32, etc. This is precision legality, not a fusion or backend switch.
# Its primitive descriptors execute the original element byte width directly.
set(_ov_convert_precision "src/common/transformations/src/transformations/convert_precision.cpp")
_ov_contract_replace("${_ov_convert_precision}"
    "    bool node_changed = false;\n    // Handle case with Constants"
    "    if (ov::storage_is_exact(node)) return false;\n    bool node_changed = false;\n    // Handle case with Constants")
_ov_contract_replace("${_ov_convert_precision}"
    "    // For some operations we need to extend their input types to support new type"
    "    if (ov::storage_is_exact(node)) return false;\n    // For some operations we need to extend their input types to support new type")
_ov_contract_replace("${_ov_convert_precision}"
    "    // Parameter marked with is_keep_const_precision should be kept in their own precision until they reach the plugin"
    "    if (ov::storage_is_exact(node)) return false;\n    // Parameter marked with is_keep_const_precision should be kept in their own precision until they reach the plugin")

# In IEEE arithmetic +0 is not an identity on -0. Keep explicit rounded
# primitives instead of deleting them using real-number algebra; true constant
# evaluation remains enabled (including typed inf*0 -> NaN for beta epilogues).
_ov_contract_replace("src/common/transformations/src/transformations/common_optimizations/nop_elimination.cpp"
    "        if (!op_util::can_eliminate_eltwise_node(eltwise, constant, non_const_input)) {"
    "        if (ov::fp_contract_is_disabled(eltwise) ||\n            !op_util::can_eliminate_eltwise_node(eltwise, constant, non_const_input)) {")

# EliminateConvert (single-node, same-type Convert) is a SEPARATE matcher from
# EliminateIdentityConvert's Convert->Identity->Convert triple patched above --
# its own anchor ("convert", not "convert_begin"/"convert_end") never matched
# that replacement, so a same-type (e.g. f32 -> f32) Convert kept only to mark
# a rounding boundary (KernelExprEmitter's NARROW, OpenVinoKernelExprLane's
# tokenNarrow) was still deleted here, silently dropping the FpRoundingBoundary
# RT info it carried and re-exposing its producer to mul_add_to_fma/
# MatMulMultiplyFusion fusion with whatever consumes the now-direct edge.
_ov_contract_replace("src/common/transformations/src/transformations/common_optimizations/nop_elimination.cpp"
    "        if (convert->get_input_element_type(0) == convert->get_element_type()) {"
    "        if (ov::fp_contract_is_disabled(convert)) return false;\n        if (convert->get_input_element_type(0) == convert->get_element_type()) {")

# PowerStatic is algebraic scale*x+shift, not an IEEE Add/Multiply:
# it elides a zero shift and may contract scale*x+shift. A marked primitive
# must keep its binary identity, so existing binary post-op fusion preserves
# both signed-zero/NaN behavior and its intermediate rounding.
set(_ov_power_static "src/plugins/intel_cpu/src/transformations/cpu_opset/common/pass/convert_to_power_static.cpp")
_ov_contract_replace("${_ov_power_static}" "#include \"convert_to_power_static.hpp\""
    "#include \"convert_to_power_static.hpp\"\n#include \"openvino/core/no_contraction.hpp\"")
_ov_contract_replace("${_ov_power_static}"
    "        auto node = m.get_match_root();"
    "        auto node = m.get_match_root();\n        if (ov::fp_contract_is_disabled(node)) return false;")

# The non-snippets CPU optimizer has an independent Multiply+Add -> MulAdd
# route. Retain multi-emitter eltwise fusion; only prohibit its contraction.
_ov_contract_replace("src/plugins/intel_cpu/src/node.h"
    "    Algorithm getAlgorithm() const {"
    "    bool isFpContractDisabled() const { return noFpContract; }\n    bool areFpContractInputsDisabled() const { return noFpContractInputs; }\n    void inheritFpContract(const Node& node) {\n        noFpContract = noFpContract || node.noFpContract;\n        noFpContractInputs = noFpContractInputs || node.noFpContractInputs;\n    }\n\n    Algorithm getAlgorithm() const {")
_ov_contract_replace("src/plugins/intel_cpu/src/node.h"
    "    bool canFuseSimpleOperation(const NodePtr& node) const;"
    "    bool noFpContract = false;\n    bool noFpContractInputs = false;\n\n    bool canFuseSimpleOperation(const NodePtr& node) const;")
_ov_contract_replace("src/plugins/intel_cpu/src/node.cpp" "#include \"node.h\""
    "#include \"node.h\"\n#include \"openvino/core/no_contraction.hpp\"")
_ov_contract_replace("src/plugins/intel_cpu/src/node.cpp"
    "    const auto& rtInfo = op->get_rt_info();"
    "    noFpContract = ov::fp_contract_is_disabled(op);\n    noFpContractInputs = ov::fp_contract_inputs_are_disabled(op);\n    const auto& rtInfo = op->get_rt_info();")
_ov_contract_replace("src/plugins/intel_cpu/src/graph_optimizer.cpp"
    "        CPU_GRAPH_OPTIMIZER_SCOPE(FuseMultiplyAndAdd_ChildNode);"
    "        if (parentNode->isFpContractDisabled() || childNode->areFpContractInputsDisabled()) {\n            parent++;\n            continue;\n        }\n\n        CPU_GRAPH_OPTIMIZER_SCOPE(FuseMultiplyAndAdd_ChildNode);")

_ov_contract_replace("src/plugins/intel_cpu/src/graph_optimizer.cpp"
    "        parentNode->setAlgorithm(Algorithm::EltwiseMulAdd);"
    "        parentNode->inheritFpContract(*childNode);\n        parentNode->setAlgorithm(Algorithm::EltwiseMulAdd);")

# Removing a same-type Convert is still legal, but its already-rounded
# result policy belongs to the surviving producer. Do not drop that policy
# before later CPU fusion passes decide whether contraction is permitted.
_ov_contract_replace("src/plugins/intel_cpu/src/graph_optimizer.cpp"
    [=[        if (!isSuitableParentNode(parentNode)) {
            continue;
        }
        graph.DropNode(parentNode);]=]
    [=[        if (!isSuitableParentNode(parentNode)) {
            continue;
        }
        if (parentNode->isFpContractDisabled()) {
            parentNode->getParentEdgeAt(0)->getParent()->inheritFpContract(*parentNode);
        }
        graph.DropNode(parentNode);]=])

# The modern post-op carrier must keep the contract when CPU Nodes disappear.
_ov_contract_replace("src/plugins/intel_cpu/src/post_ops.hpp" [=[    ScaleShiftPostOp(const Type m_type, std::vector<float> _scales, std::vector<float> _shifts)
        : m_type(m_type),
          m_scales(std::move(_scales)),
          m_shifts(std::move(_shifts)) {}]=] [=[    ScaleShiftPostOp(const Type m_type, std::vector<float> _scales, std::vector<float> _shifts,
                     bool noContraction = false)
        : m_type(m_type),
          m_scales(std::move(_scales)),
          m_shifts(std::move(_shifts)),
          m_noContraction(noContraction) {}

    bool noContraction() const { return m_noContraction; }]=])
_ov_contract_replace("src/plugins/intel_cpu/src/post_ops.hpp"
    "    const std::vector<float> m_shifts;"
    "    const std::vector<float> m_shifts;\n    const bool m_noContraction;")
_ov_contract_replace("src/plugins/intel_cpu/src/post_ops.cpp"
    "                                               eltwise->getShifts());"
    "                                               eltwise->getShifts(),\n                                               eltwise->isFpContractDisabled());")

# Scalar scale/shift otherwise uses eltwise_linear (including implicit +0),
# or folds the scale into GEMM weights. Exact primitives remain fused binary
# post-ops, retaining the intermediate f32 rounding and signed-zero behavior.
_ov_contract_replace("src/plugins/intel_cpu/src/dnnl_postops_composer.cpp"
    "bool DnnlPostOpsComposer::appendAttrPostOps(const ScaleShiftPostOp& postOp, bool isLastPostOp, bool allowBinary) {"
    [=[bool DnnlPostOpsComposer::appendAttrPostOps(const ScaleShiftPostOp& postOp, bool isLastPostOp, bool allowBinary) {
    if (postOp.noContraction() && (postOp.type() == ScaleShiftPostOp::Type::multiply ||
                                    postOp.type() == ScaleShiftPostOp::Type::add)) {
        if (!allowBinary) return false;
        const bool multiply = postOp.type() == ScaleShiftPostOp::Type::multiply;
        appendBinary(multiply ? dnnl::algorithm::binary_mul : dnnl::algorithm::binary_add,
                     multiply ? postOp.scales() : postOp.shifts());
        return true;
    }]=])
_ov_contract_replace("src/plugins/intel_cpu/src/dnnl_postops_composer.cpp"
    "void DnnlPostOpsComposer::appendAttrPostOpsLegacy(const ScaleShiftPostOp& postOp) {"
    [=[void DnnlPostOpsComposer::appendAttrPostOpsLegacy(const ScaleShiftPostOp& postOp) {
    if (postOp.noContraction() && (postOp.type() == ScaleShiftPostOp::Type::multiply ||
                                    postOp.type() == ScaleShiftPostOp::Type::add)) {
        OPENVINO_ASSERT(appendAttrPostOps(postOp, false, true));
        return;
    }]=])
_ov_contract_replace("src/plugins/intel_cpu/src/nodes/eltwise.cpp" [=[bool Eltwise::appendAttrPostOps(DnnlPostOpsComposerLegacy& dnnlpoc,
                                bool isLastPostOp,
                                [[maybe_unused]] dnnl::memory::data_type outDataType,
                                bool allowBinary) {]=] [=[bool Eltwise::appendAttrPostOps(DnnlPostOpsComposerLegacy& dnnlpoc,
                                bool isLastPostOp,
                                [[maybe_unused]] dnnl::memory::data_type outDataType,
                                bool allowBinary) {
    if (isFpContractDisabled() && (getAlgorithm() == Algorithm::EltwiseMultiply ||
                                   getAlgorithm() == Algorithm::EltwiseAdd)) {
        if (!allowBinary) return false;
        const bool multiply = getAlgorithm() == Algorithm::EltwiseMultiply;
        dnnlpoc.appendBinary(multiply ? dnnl::algorithm::binary_mul : dnnl::algorithm::binary_add,
                            multiply ? getScales() : getShifts());
        return true;
    }]=])

# Old callers use the memory-vector post-op API directly. A marked primitive
# still contributes one fused post-op and one immutable constant buffer; it
# must not become depthwise_scale_shift (which adds an implicit +0 to MUL).
_ov_contract_replace("src/plugins/intel_cpu/src/nodes/eltwise.cpp"
    "#include \"eltwise.h\"" "#include \"eltwise.h\"\n#include <type_traits>")
_ov_contract_replace("src/plugins/intel_cpu/src/nodes/eltwise.cpp" [=[void Eltwise::appendPostOpsImpl(dnnl::post_ops& ops,
                                const VectorDims& postOpDims,
                                std::vector<T>& postOpsMem,
                                const int channelAxis) {]=] [=[void Eltwise::appendPostOpsImpl(dnnl::post_ops& ops,
                                const VectorDims& postOpDims,
                                std::vector<T>& postOpsMem,
                                const int channelAxis) {
    if (isFpContractDisabled() && (getAlgorithm() == Algorithm::EltwiseMultiply ||
                                   getAlgorithm() == Algorithm::EltwiseAdd)) {
        const bool multiply = getAlgorithm() == Algorithm::EltwiseMultiply;
        const auto& data = multiply ? getScales() : getShifts();
        VectorDims dims(postOpDims.size(), 1);
        if (dims.empty()) dims.push_back(1);
        if (data.size() > 1) {
            CPU_NODE_ASSERT(channelAxis >= 0 && static_cast<size_t>(channelAxis) < dims.size(),
                            "No-contraction binary post-op channel axis ", channelAxis,
                            " is outside output rank ", dims.size());
            dims[channelAxis] = data.size();
        }
        DnnlBlockedMemoryDesc desc(ov::element::f32, Shape(dims));
        ops.append_binary(multiply ? dnnl::algorithm::binary_mul : dnnl::algorithm::binary_add,
                          desc.getDnnlDesc());
        if constexpr (std::is_same<T, MemoryPtr>::value) {
            if (!m_depthwiseMemory || m_depthwiseMemory->getStaticDims() != dims)
                m_depthwiseMemory = std::make_shared<Memory>(getEngine(), desc, data.data());
            postOpsMem.push_back(m_depthwiseMemory);
        } else {
            postOpsMem.push_back(data.data());
        }
        return;
    }]=])

# Weight/bias folding would cross the rounded producer boundary; ordinary
# binary post-op fusion remains available and keeps the same graph island.
_ov_contract_replace("src/plugins/intel_cpu/src/graph_optimizer.cpp"
    "        CPU_GRAPH_OPTIMIZER_SCOPE(FuseConvMatmulFCDeconvAndDQScales);"
    "        if (mul->isFpContractDisabled()) continue;\n\n        CPU_GRAPH_OPTIMIZER_SCOPE(FuseConvMatmulFCDeconvAndDQScales);")
_ov_contract_replace("src/plugins/intel_cpu/src/graph_optimizer.cpp"
    "        CPU_GRAPH_OPTIMIZER_SCOPE(FuseConvolutionMatMulDeconvAndBias_ChildNode);"
    "        if (parentNode->isFpContractDisabled() || childNode->isFpContractDisabled()) continue;\n\n        CPU_GRAPH_OPTIMIZER_SCOPE(FuseConvolutionMatMulDeconvAndBias_ChildNode);")

# ngraph-level MatMulMultiplyFusion reassociates alpha*(x . w) into x . (alpha*w)
# for non-constant weights by inserting a new Multiply on the weights and
# renaming the new MatMul to take over the old Multiply's identity -- a
# summation-order/operand-identity change across both the MatMul's own rounded
# boundary and the Multiply's rounded boundary. This is unlike the intel_cpu
# plugin's binary post-op fusion guarded above, which keeps the original
# MatMul and Multiply nodes (and their rounding) intact and only changes how
# the unmodified math is scheduled. Block the fold only when either node's own
# contract forbids reassociation; every other MatMul+Multiply pair (unmarked
# nodes) still fuses, so this is not a blanket fusion disable.
_ov_contract_replace("src/common/transformations/src/transformations/common_optimizations/matmul_multiply_fusion.cpp"
    "#include \"openvino/core/graph_util.hpp\""
    "#include \"openvino/core/graph_util.hpp\"\n#include \"openvino/core/no_contraction.hpp\"")
_ov_contract_replace("src/common/transformations/src/transformations/common_optimizations/matmul_multiply_fusion.cpp"
    "        auto new_weights = fuse_const_to_weights(matmul, weights, mul_const);"
    "        if (ov::fp_contract_is_disabled(mul) || ov::fp_contract_is_disabled(matmul)) {\n            return false;\n        }\n\n        auto new_weights = fuse_const_to_weights(matmul, weights, mul_const);")

# LinOpSequenceFusion (CommonOptimizations registers it unconditionally, and
# the CPU plugin runs CommonOptimizations) folds two constant operations into
# one: (x + a) * b becomes x * b + a * b, (x * a) * b becomes x * (a * b) and
# (x + a) + b becomes x + (a + b). Each form rounds differently from the two
# operations it replaces. Measured at f32 through this lane
# (KernelPrimitiveValueTest RANGE/ADD.MUL.const and RANGE/MUL.MUL.const):
# 26 and 29 of 64 elements differ from native; random_normal's Box-Muller
# angle is (draw * (1 - eps) + eps) * 2 pi, and its cosine/sine pair moved with
# it. Decline the fold when either operation carries the lane's contract;
# unmarked pairs still fuse.
set(_ov_lin_op "src/common/transformations/src/transformations/common_optimizations/lin_op_sequence_fusion.cpp")
_ov_contract_replace("${_ov_lin_op}"
    "#include \"openvino/core/graph_util.hpp\""
    "#include \"openvino/core/graph_util.hpp\"\n#include \"openvino/core/no_contraction.hpp\"")
_ov_contract_replace("${_ov_lin_op}"
    "        if (transformation_callback(mul)) {"
    "        if (transformation_callback(mul) || ov::fp_contract_is_disabled(add) || ov::fp_contract_is_disabled(mul)) {")
_ov_contract_replace("${_ov_lin_op}"
    "        // Replace Add->Add with single Add"
    "        if (ov::fp_contract_is_disabled(add1) || ov::fp_contract_is_disabled(add2)) {\n            return false;\n        }\n\n        // Replace Add->Add with single Add")
_ov_contract_replace("${_ov_lin_op}"
    "        // Replace Multiply->Multiply with single Multiply"
    "        if (ov::fp_contract_is_disabled(mul1) || ov::fp_contract_is_disabled(mul2)) {\n            return false;\n        }\n\n        // Replace Multiply->Multiply with single Multiply")

# The CPU plugin's Gather creates its JIT kernel for every element size when
# the gather is elementwise (afterAxisSize == 1) or the node is dynamic, and
# execute() runs it whenever isSupportedConfiguration() accepts. The kernel
# (jitUniGatherKernel) emits a body for 1-, 2- and 4-byte elements only: its
# generate() calls process32b / process16b / process8b by size and nothing
# otherwise, and the tail loop runs 4 / dataTypeSize cycles. An 8-byte gather
# (i64 / u64 / f64 storage) therefore returns without writing its output, which
# keeps whatever the buffer held before. Measured: OPENVINO broadcast_to / fill
# / slice / tile at INT64 and UINT64 returned the previous call's values in
# 251 of 256 elements. Keep the JIT to the sizes it implements; every other
# size runs execReference, which copies afterAxisSizeInBytes per element.
_ov_contract_replace("src/plugins/intel_cpu/src/nodes/gather.cpp"
    "        (isDynamicNode() || afterAxisSize == 1 ||"
    "        (dataTypeSize == 1 || dataTypeSize == 2 || dataTypeSize == 4) &&\n        (isDynamicNode() || afterAxisSize == 1 ||")

# The CPU plugin converts the i64 / u64 output of every node it has no type of
# its own for (an extension op) to i32 before each consumer that is not a
# Result (InsertConvertAfterExtension), just ahead of ConvertPrecision. A
# declared storage-only node is exempt here for the reason it is exempt there:
# its output is 64 bits of storage, and the plugin evaluates the node at that
# width. Measured on pad at UINT64, a bitcast's i64 output narrowed beside a
# held one: "BitwiseXor (Convert:i32[4,64], Constant StorageBitcast:i64[4,64])"
# in compile_model.
set(_ov_insert_convert "src/plugins/intel_cpu/src/transformations/cpu_opset/common/pass/insert_convert_after_extension.cpp")
_ov_contract_replace("${_ov_insert_convert}" "#include \"insert_convert_after_extension.hpp\""
    "#include \"insert_convert_after_extension.hpp\"\n#include \"openvino/core/no_contraction.hpp\"")
_ov_contract_replace("${_ov_insert_convert}"
    "        const auto ref = m.get_match_root();"
    "        const auto ref = m.get_match_root();\n        if (ov::storage_is_exact(ref)) {\n            return false;\n        }")

# A node on a constant path is executed once, when the graph is built, and its
# output memory is what every later inference reads. Node::canBeInPlace
# (node.cpp) therefore refuses to run a non-constant node in place over a
# constant parent. The Eltwise and Snippets Subgraph overrides replace that
# rule with their own and refuse only a Type::Input parent at port 0, so a
# constant-path node that is not itself an Input (a Broadcast of a Reshape the
# folding passes kept) is overwritten by the first inference. Measured on
# rgb_to_hsv / rgb_to_yiq / rgb_to_yuv / yiq_to_rgb / yuv_to_rgb at FLOAT: the
# first inference is bit-exact and every later one reads its channel coordinate
# (Constant -> Reshape -> Broadcast to the output shape, port 0 of the fused
# Subgraph) from the previous output -- each wrong element took component 0
# where the buffer held exactly 0, component 1 where it held exactly 1, and
# component 2 elsewhere, on every later execution. Both overrides state the
# base rule for their port-0 parent.
_ov_contract_replace("src/plugins/intel_cpu/src/nodes/eltwise.cpp"
    "bool Eltwise::canBeInPlace() const {\n    if (getParentEdgeAt(0)->getParent()->getType() == Type::Input) {"
    "bool Eltwise::canBeInPlace() const {\n    if (getParentEdgeAt(0)->getParent()->getType() == Type::Input ||\n        (getParentEdgeAt(0)->getParent()->isConstant() && !getParentEdgeAt(0)->getChild()->isConstant())) {")
_ov_contract_replace("src/plugins/intel_cpu/src/nodes/subgraph.cpp"
    "    if (isDynamic || getParentEdgeAt(0)->getParent()->getType() == Type::Input) {"
    "    if (isDynamic || getParentEdgeAt(0)->getParent()->getType() == Type::Input ||\n        (getParentEdgeAt(0)->getParent()->isConstant() && !getParentEdgeAt(0)->getChild()->isConstant())) {")

# ov::ICompiledModel's destructor calls malloc_trim(0) for every compiled model
# it destroys (src/inference/src/dev/icompiled_model.cpp). malloc_trim walks
# every glibc arena, consolidates every fastbin into the unsorted bin (which the
# next allocations then sort chunk by chunk) and madvises the free pages back:
# whole-process work paid once per destroyed model, whatever the model's size.
# libnd4j destroys a compiled model for every distinct emission probe
# (OpenVinoKernelExprLane.cpp probeEmission: a few thousand per catalog census)
# and for every island a plan tears down. Measured on the CPU catalog census
# (2026-11-16, perf + eu-stack on the census thread): 3 of 3 stack samples in
# vendor probe emission, 2 of them in this teardown (one inside malloc_trim ->
# madvise); _int_malloc / _int_free / unlink_chunk took ~45% of user cycles. The
# census ran past 30 minutes. The trim returns nothing the process cannot reuse
# itself; libnd4j's own Triton compile path removed the same call after
# measuring it a no-op (TritonGraphBackend_compile.cu, the compile-batch sample).
_ov_contract_replace("src/inference/src/dev/icompiled_model.cpp"
    "ov::ICompiledModel::~ICompiledModel() {\n#if defined(OPENVINO_GNU_LIBC) && !defined(__ANDROID__)\n    // Linux memory margent doesn't return system memory immediate after release.\n    // It depends on memory chunk size and allocation history.\n    // Try return memory from a process to system now to reduce memory usage and not wait to the end of the process.\n    malloc_trim(0);\n#endif\n}"
    "ov::ICompiledModel::~ICompiledModel() {\n    // libnd4j (patch_openvino.cmake): no whole-heap malloc_trim per destroyed model.\n}")

# The register allocator's refusal names what it holds (diagnostic only). The
# x64 Snippets allocator (lowered/pass/assign_registers.cpp:167-203) is a
# non-spilling linear scan that refuses a body with "Can't allocate registers
# for a snippet: not enough registers" and nothing else: not the pool (vec or
# gpr), not its size, not which values were live. The libnd4j register sweep
# (OpenVinoKernelExprLane.cpp, simulate) mirrors that scan; when it admits a
# body the plugin then refuses (rationaltanh_bp -> HALF: the sweep counts 16 of
# the 16-register AVX2 pool on its fusion group 0), the difference is a value
# the sweep does not model, and with ENABLE_SNIPPETS_DEBUG_CAPS off
# (Dependencies.cmake) no LinearIR dump shows it. The refusal now states the
# pool, its size, the interval being allocated and every active interval with
# the expression at its start and stop. Only the throw path changes. An
# expression is named by its LinearIR position (#k): exec_num spreads the
# expressions evenly over +-DBL_MAX/6 (linear_ir.cpp:558-573) and reads as
# ~1e306. A Convert* also names its LinearIR source, since the plugin's own
# converts carry generated names; the sweep's peak dump (COMPILE) names its
# values the same way, so the two lists diff by node name.
set(_ov_assign_registers "src/common/snippets/src/lowered/pass/assign_registers.cpp")
_ov_contract_replace("${_ov_assign_registers}"
    "#include <set>\n#include <stack>\n"
    "#include <set>\n#include <sstream>\n#include <stack>\n#include <string>\n")
_ov_contract_replace("${_ov_assign_registers}"
    "    auto assign_registers = [](const decltype(live_intervals_vec)& live_intervals, const std::set<Reg>& reg_pool) {"
    "    auto assign_registers = [&exprs](const decltype(live_intervals_vec)& live_intervals,\n                                     const std::set<Reg>& reg_pool,\n                                     const char* pool_name) {")
_ov_contract_replace("${_ov_assign_registers}" [=[        for (const auto& interval_reg : live_intervals) {
            auto [interval, unique_reg] = interval_reg;
            // Remove expired intervals from active set - O(log k) where k is number of active intervals
            while (!active.empty() && active.top().first < interval.first) {
                bank.push(active.top().second);
                active.pop();
            }
            // allocate
            OPENVINO_ASSERT(active.size() != reg_pool.size(),
                            "Can't allocate registers for a snippet: not enough registers");
            register_map[unique_reg] = bank.top();
            bank.pop();

            // Add current interval to active set - O(log k)
            active.emplace(interval.second, register_map[unique_reg]);
        }]=]
    [=[        // libnd4j (patch_openvino.cmake): the interval each active register holds, so a refusal names them.
        std::map<Reg, LiveInterval> active_intervals;
        for (const auto& interval_reg : live_intervals) {
            auto [interval, unique_reg] = interval_reg;
            // Remove expired intervals from active set - O(log k) where k is number of active intervals
            while (!active.empty() && active.top().first < interval.first) {
                active_intervals.erase(active.top().second);
                bank.push(active.top().second);
                active.pop();
            }
            // allocate
            if (active.size() == reg_pool.size()) {
                // An expression by its LinearIR position: exec_num spreads the expressions over +-DBL_MAX/6
                // (linear_ir.cpp:558-573). A convert also names its source.
                std::map<double, std::pair<size_t, ExpressionPtr>> by_exec_num;
                size_t ordinal = 0;
                for (const auto& expr : exprs) {
                    by_exec_num.emplace(expr->get_exec_num(), std::make_pair(ordinal++, expr));
                }
                const auto name_of = [](const ExpressionPtr& expr) {
                    const auto& node = expr->get_node();
                    return std::string(node->get_type_name()) + "/" + node->get_friendly_name();
                };
                const auto describe = [&by_exec_num, &name_of](double exec_num) {
                    const auto found = by_exec_num.find(exec_num);
                    if (found == by_exec_num.end()) {
                        return std::string("#? ?");
                    }
                    const ExpressionPtr& expr = found->second.second;
                    std::string text = "#" + std::to_string(found->second.first) + " " + name_of(expr);
                    if (std::string(expr->get_node()->get_type_name()).rfind("Convert", 0) == 0 &&
                        expr->get_input_count() == 1) {
                        text += " (of " + name_of(expr->get_input_port_connector(0)->get_source().get_expr()) + ")";
                    }
                    return text;
                };
                std::vector<LiveInterval> held;
                held.reserve(active_intervals.size());
                for (const auto& entry : active_intervals) {
                    held.push_back(entry.second);
                }
                std::sort(held.begin(), held.end());
                std::ostringstream live;
                for (const auto& active_interval : held) {
                    live << " " << describe(active_interval.first) << " -> " << describe(active_interval.second) << ";";
                }
                OPENVINO_THROW("Can't allocate registers for a snippet: not enough registers (",
                               pool_name,
                               " pool of ",
                               reg_pool.size(),
                               " over ",
                               exprs.size(),
                               " expressions; allocating ",
                               describe(interval.first),
                               " -> ",
                               describe(interval.second),
                               "; ",
                               held.size(),
                               " live:",
                               live.str(),
                               ")");
            }
            register_map[unique_reg] = bank.top();
            bank.pop();

            // Add current interval to active set - O(log k)
            active.emplace(interval.second, register_map[unique_reg]);
            active_intervals[register_map[unique_reg]] = interval;
        }]=])
_ov_contract_replace("${_ov_assign_registers}"
    "    const auto& map_vec = assign_registers(live_intervals_vec, vec_pool);\n    assigned_reg_map.insert(map_vec.begin(), map_vec.end());\n    const auto& map_gpr = assign_registers(live_intervals_gpr, gpr_pool);"
    "    const auto& map_vec = assign_registers(live_intervals_vec, vec_pool, \"vec\");\n    assigned_reg_map.insert(map_vec.begin(), map_vec.end());\n    const auto& map_gpr = assign_registers(live_intervals_gpr, gpr_pool, \"gpr\");")

# Publish only after EVERY pinned anchor has validated successfully.
_ov_contract_publish()

if(COMPILER_PATCH_ONLY)
    message(STATUS "OpenVINO 2026.0.0 selective no-contraction compiler patch ready")
    return()
endif()

message(STATUS "patch_openvino: populating dependencies for ${SOURCE_DIR}")

# ── Helper function: download and extract a dependency ──
# Args: name url dest_path [sha256_hash]
function(_ov_populate_dep name url dest_path)
    set(_full_dest "${SOURCE_DIR}/${dest_path}")
    set(_expected_hash "${ARGN}")  # Optional 4th argument: SHA256 hash

    # Skip if already populated (idempotent)
    if(EXISTS "${_full_dest}/CMakeLists.txt" OR EXISTS "${_full_dest}/include")
        message(STATUS "  [skip] ${name}: already populated")
        return()
    endif()

    get_filename_component(_tarball_name "${url}" NAME)
    set(_tarball "${DOWNLOAD_DIR}/${_tarball_name}")

    if(NOT EXISTS "${_tarball}")
        message(STATUS "  [download] ${name}: ${_tarball_name}")
        set(_dl_args "${url}" "${_tarball}" STATUS _dl_status TIMEOUT 300 SHOW_PROGRESS TLS_VERIFY OFF)
        if(_expected_hash)
            list(APPEND _dl_args EXPECTED_HASH "SHA256=${_expected_hash}")
        endif()
        file(DOWNLOAD ${_dl_args})
        list(GET _dl_status 0 _dl_code)
        if(NOT _dl_code EQUAL 0)
            list(GET _dl_status 1 _dl_msg)
            message(FATAL_ERROR "  ${name}: download FAILED: ${_dl_msg}")
        endif()
    else()
        # Verify cached tarball integrity if hash provided
        if(_expected_hash)
            file(SHA256 "${_tarball}" _actual_hash)
            if(NOT _actual_hash STREQUAL _expected_hash)
                message(STATUS "  [redownload] ${name}: hash mismatch, redownloading")
                file(REMOVE "${_tarball}")
                file(DOWNLOAD "${url}" "${_tarball}"
                     STATUS _dl_status TIMEOUT 300 SHOW_PROGRESS
                     TLS_VERIFY OFF EXPECTED_HASH "SHA256=${_expected_hash}")
                list(GET _dl_status 0 _dl_code)
                if(NOT _dl_code EQUAL 0)
                    list(GET _dl_status 1 _dl_msg)
                    message(FATAL_ERROR "  ${name}: redownload FAILED: ${_dl_msg}")
                endif()
            endif()
        endif()
        message(STATUS "  [cached] ${name}: ${_tarball_name}")
    endif()

    set(_extract_tmp "${SOURCE_DIR}/_extract_tmp_${name}")
    file(MAKE_DIRECTORY "${_extract_tmp}")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E tar xzf "${_tarball}"
        WORKING_DIRECTORY "${_extract_tmp}"
        RESULT_VARIABLE _rc)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "  ${name}: extraction FAILED")
    endif()

    # GitHub tarballs extract to <repo>-<hash>/ — find it
    file(GLOB _extracted_dirs "${_extract_tmp}/*")
    list(LENGTH _extracted_dirs _n)
    if(_n EQUAL 0)
        message(FATAL_ERROR "  ${name}: empty extraction")
    endif()
    list(GET _extracted_dirs 0 _extracted_dir)

    get_filename_component(_dest_parent "${_full_dest}" DIRECTORY)
    file(MAKE_DIRECTORY "${_dest_parent}")
    if(EXISTS "${_full_dest}")
        file(REMOVE_RECURSE "${_full_dest}")
    endif()
    file(RENAME "${_extracted_dir}" "${_full_dest}")
    file(REMOVE_RECURSE "${_extract_tmp}")
    message(STATUS "  [done] ${name} -> ${dest_path}")
endfunction()

# ══════════════════════════════════════════════════════════════════════════
# 1. Populate submodule sources into OpenVINO source tree
# ══════════════════════════════════════════════════════════════════════════

_ov_populate_dep("oneDNN"        "${ONEDNN_URL}"   "src/plugins/intel_cpu/thirdparty/onednn"
    "c6825a7aad5bc83686da759aeb89cf979bd820ba4795b55241fde0d6b093f4d6")
_ov_populate_dep("xbyak"         "${XBYAK_URL}"    "thirdparty/xbyak"
    "18aa05ac8e4bd5f5cb52c5481b86ba02cac395ad8cdbec6fe5acac94ad546dc8")
_ov_populate_dep("pugixml"       "${PUGIXML_URL}"  "thirdparty/pugixml"
    "51c102d4187fac99daa38af281b0772c5e6c586f65004cdc63f8f2e011a21492")
_ov_populate_dep("flatbuffers"   "${FLATBUF_URL}"  "thirdparty/flatbuffers/flatbuffers"
    "987300083ec1f1b095d5596ef8fb657ba46c45d786bc866a5e9029d7590a5e48")
_ov_populate_dep("ittapi"        "${ITTAPI_URL}"   "thirdparty/ittapi/ittapi"
    "62a0802b8680c2dbd6947bf7f020290ea9a7f0b523a846eb189759db956cd44a")
_ov_populate_dep("nlohmann_json" "${JSON_URL}"     "thirdparty/json/nlohmann_json"
    "0dbc5e40a01ff142e7e68c03e85247a4dcede2f592d12d3677dee3664d17975a")
_ov_populate_dep("zlib"          "${ZLIB_URL}"     "thirdparty/zlib/zlib"
    "d9e270d46252734aa49770fbc544125391617956266f220bd63216c834f3a522")

# ══════════════════════════════════════════════════════════════════════════
# 2. Build TBB from source so OpenVINO never tries its wget-based download
# ══════════════════════════════════════════════════════════════════════════

if(NOT TBB_INSTALL_DIR)
    set(TBB_INSTALL_DIR "${SOURCE_DIR}/_tbb_install")
endif()

if(EXISTS "${TBB_INSTALL_DIR}/include/tbb/tbb.h" OR
   EXISTS "${TBB_INSTALL_DIR}/include/oneapi/tbb.h" OR
   EXISTS "${TBB_INSTALL_DIR}/include/tbb/parallel_for.h")
    message(STATUS "  [skip] TBB: already built at ${TBB_INSTALL_DIR}")
else()
    set(_TBB_VERSION "${TBB_VERSION}")
    if(NOT _TBB_VERSION)
        set(_TBB_VERSION "2021.13.1")
    endif()
    set(_TBB_URL "https://github.com/uxlfoundation/oneTBB/archive/refs/tags/v${_TBB_VERSION}.tar.gz")
    set(_TBB_SHA256 "414db3c84c96c05353eb02d4699599fd156d76458283e528805754e45219314b")
    get_filename_component(_tbb_tarball_name "${_TBB_URL}" NAME)
    set(_tbb_tarball "${DOWNLOAD_DIR}/${_tbb_tarball_name}")

    if(NOT EXISTS "${_tbb_tarball}")
        message(STATUS "  [download] TBB ${_TBB_VERSION}")
        file(DOWNLOAD "${_TBB_URL}" "${_tbb_tarball}"
             STATUS _dl_status TIMEOUT 300 SHOW_PROGRESS
             TLS_VERIFY OFF
             EXPECTED_HASH SHA256=${_TBB_SHA256})
        list(GET _dl_status 0 _dl_code)
        if(NOT _dl_code EQUAL 0)
            list(GET _dl_status 1 _dl_msg)
            message(FATAL_ERROR "  TBB: download FAILED: ${_dl_msg}")
        endif()
    else()
        # Verify cached tarball integrity
        file(SHA256 "${_tbb_tarball}" _tbb_actual_hash)
        if(NOT _tbb_actual_hash STREQUAL _TBB_SHA256)
            message(STATUS "  [redownload] TBB: cached tarball hash mismatch, redownloading")
            file(REMOVE "${_tbb_tarball}")
            file(DOWNLOAD "${_TBB_URL}" "${_tbb_tarball}"
                 STATUS _dl_status TIMEOUT 300 SHOW_PROGRESS
                 TLS_VERIFY OFF
                 EXPECTED_HASH SHA256=${_TBB_SHA256})
        endif()
        message(STATUS "  [cached] TBB ${_TBB_VERSION}")
    endif()

    # Extract
    set(_tbb_extract "${SOURCE_DIR}/_tbb_build_src")
    if(EXISTS "${_tbb_extract}")
        file(REMOVE_RECURSE "${_tbb_extract}")
    endif()
    file(MAKE_DIRECTORY "${_tbb_extract}")
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E tar xzf "${_tbb_tarball}"
        WORKING_DIRECTORY "${_tbb_extract}"
        RESULT_VARIABLE _rc)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "  TBB: extraction FAILED")
    endif()

    file(GLOB _tbb_src_dirs "${_tbb_extract}/*")
    list(GET _tbb_src_dirs 0 _tbb_src)

    # Patch TBB to disable LTO — GCC 12.x has ICE bugs with -flto on TBB code.
    # TBB's cmake/compilers/GNU.cmake sets TBB_IPO_COMPILE_FLAGS to -flto which
    # overrides any CMAKE_*_FLAGS we pass. Patch it to empty.
    set(_tbb_gnu_cmake "${_tbb_src}/cmake/compilers/GNU.cmake")
    if(EXISTS "${_tbb_gnu_cmake}")
        file(READ "${_tbb_gnu_cmake}" _tbb_gnu_content)
        string(REPLACE
            "set(TBB_IPO_COMPILE_FLAGS $<$<NOT:$<CONFIG:Debug>>:-flto>)"
            "set(TBB_IPO_COMPILE_FLAGS \"\")"
            _tbb_gnu_content "${_tbb_gnu_content}")
        string(REPLACE
            "set(TBB_IPO_LINK_FLAGS $<$<NOT:$<CONFIG:Debug>>:-flto>)"
            "set(TBB_IPO_LINK_FLAGS \"\")"
            _tbb_gnu_content "${_tbb_gnu_content}")
        file(WRITE "${_tbb_gnu_cmake}" "${_tbb_gnu_content}")
        message(STATUS "  [patch] Disabled LTO in TBB cmake/compilers/GNU.cmake")
    endif()

    # Build TBB
    set(_tbb_build "${SOURCE_DIR}/_tbb_build")
    file(MAKE_DIRECTORY "${_tbb_build}")

    # Build ccache args if available
    set(_tbb_ccache_args "")
    if(CCACHE_PATH AND EXISTS "${CCACHE_PATH}")
        list(APPEND _tbb_ccache_args "-DCMAKE_C_COMPILER_LAUNCHER:FILEPATH=${CCACHE_PATH}")
        list(APPEND _tbb_ccache_args "-DCMAKE_CXX_COMPILER_LAUNCHER:FILEPATH=${CCACHE_PATH}")
        message(STATUS "  [ccache] TBB using ccache: ${CCACHE_PATH}")
    endif()

    message(STATUS "  [build] TBB ${_TBB_VERSION} (cmake configure)...")
    execute_process(
        COMMAND ${CMAKE_COMMAND}
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_INSTALL_PREFIX=${TBB_INSTALL_DIR}
            -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
            "-DCMAKE_C_FLAGS=-fno-lto -fno-fat-lto-objects"
            "-DCMAKE_CXX_FLAGS=-fno-lto -fno-fat-lto-objects"
            "-DCMAKE_EXE_LINKER_FLAGS=-fno-lto"
            "-DCMAKE_SHARED_LINKER_FLAGS=-fno-lto"
            ${_tbb_ccache_args}
            -DTBB_TEST=OFF
            -DTBB_EXAMPLES=OFF
            -DTBB_BENCH=OFF
            -DTBB_STRICT=OFF
            -DTBB_ENABLE_IPO=OFF
            -DBUILD_SHARED_LIBS=ON
            "${_tbb_src}"
        WORKING_DIRECTORY "${_tbb_build}"
        RESULT_VARIABLE _rc
        OUTPUT_VARIABLE _out
        ERROR_VARIABLE _err)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "  TBB cmake configure FAILED:\n${_err}")
    endif()

    # Use PARALLEL_JOBS from parent build (DEP_PARALLEL_JOBS), fall back to ProcessorCount
    if(PARALLEL_JOBS AND PARALLEL_JOBS GREATER 0)
        set(_nproc ${PARALLEL_JOBS})
    else()
        include(ProcessorCount)
        ProcessorCount(_nproc)
        if(_nproc EQUAL 0)
            set(_nproc 4)
        endif()
    endif()

    message(STATUS "  [build] TBB ${_TBB_VERSION} (compiling with ${_nproc} jobs)...")
    execute_process(
        COMMAND ${CMAKE_COMMAND} --build . --config Release --parallel ${_nproc}
        WORKING_DIRECTORY "${_tbb_build}"
        RESULT_VARIABLE _rc
        OUTPUT_VARIABLE _out
        ERROR_VARIABLE _err)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "  TBB build FAILED:\n${_err}")
    endif()

    message(STATUS "  [build] TBB ${_TBB_VERSION} (installing)...")
    execute_process(
        COMMAND ${CMAKE_COMMAND} --install . --config Release
        WORKING_DIRECTORY "${_tbb_build}"
        RESULT_VARIABLE _rc
        OUTPUT_VARIABLE _out
        ERROR_VARIABLE _err)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "  TBB install FAILED:\n${_err}")
    endif()

    # Cleanup build artifacts (keep install)
    file(REMOVE_RECURSE "${_tbb_extract}")
    file(REMOVE_RECURSE "${_tbb_build}")

    message(STATUS "  [done] TBB ${_TBB_VERSION} installed at ${TBB_INSTALL_DIR}")
endif()

# ══════════════════════════════════════════════════════════════════════════
# 3. Patch OpenVINO cmake to use our TBB instead of downloading
# ══════════════════════════════════════════════════════════════════════════
# OpenVINO checks TBBROOT first. If set, it skips ov_download_tbb() entirely.
# We write a small cmake snippet that sets TBBROOT before dependencies.cmake runs.
# The cleanest way: prepend a set(TBBROOT ...) to cmake/dependencies.cmake.

set(_deps_cmake "${SOURCE_DIR}/cmake/dependencies.cmake")
if(EXISTS "${_deps_cmake}")
    file(READ "${_deps_cmake}" _deps_content)
    # Only patch once (idempotent)
    string(FIND "${_deps_content}" "# PATCHED_BY_LIBND4J" _patch_pos)
    if(_patch_pos EQUAL -1)
        set(_tbb_patch "# PATCHED_BY_LIBND4J: use locally-built TBB\nset(TBBROOT \"${TBB_INSTALL_DIR}\" CACHE PATH \"\" FORCE)\nset(ENV{TBBROOT} \"${TBB_INSTALL_DIR}\")\n\n")
        string(PREPEND _deps_content "${_tbb_patch}")
        file(WRITE "${_deps_cmake}" "${_deps_content}")
        message(STATUS "  [patch] Set TBBROOT=${TBB_INSTALL_DIR} in cmake/dependencies.cmake")
    else()
        message(STATUS "  [skip] cmake/dependencies.cmake already patched")
    endif()
endif()

# ══════════════════════════════════════════════════════════════════════════
# 4. Patch src/bindings/CMakeLists.txt to skip Python when ENABLE_PYTHON=OFF
# ══════════════════════════════════════════════════════════════════════════
# OpenVINO 2026.0.0 unconditionally does add_subdirectory(python) in
# src/bindings/CMakeLists.txt, which triggers ov_find_python3() and a
# Python >= 3.13 GIL check even when ENABLE_PYTHON=OFF.
# We patch the file to guard the python subdirectory inclusion.

set(_bindings_cmake "${SOURCE_DIR}/src/bindings/CMakeLists.txt")
if(EXISTS "${_bindings_cmake}")
    file(READ "${_bindings_cmake}" _bindings_content)
    string(FIND "${_bindings_content}" "# PATCHED_BY_LIBND4J_PYTHON" _patch_pos)
    if(_patch_pos EQUAL -1)
        # Replace unconditional add_subdirectory(python) with guarded version
        string(REPLACE
            "add_subdirectory(python)"
            "# PATCHED_BY_LIBND4J_PYTHON: guard python bindings\nif(ENABLE_PYTHON)\n    add_subdirectory(python)\nendif()"
            _bindings_content "${_bindings_content}")
        file(WRITE "${_bindings_cmake}" "${_bindings_content}")
        message(STATUS "  [patch] Guarded add_subdirectory(python) in src/bindings/CMakeLists.txt")
    else()
        message(STATUS "  [skip] src/bindings/CMakeLists.txt already patched")
    endif()
else()
    message(STATUS "  [skip] src/bindings/CMakeLists.txt not found (OK for older OpenVINO)")
endif()

message(STATUS "patch_openvino: all dependencies ready")
