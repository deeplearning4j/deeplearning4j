/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_PROGRAM_API_MAPPING_CHECK_H
#define LIBND4J_KERNELSPEC_PROGRAM_API_MAPPING_CHECK_H

// A ProgramApiMapping is matched against a region when a call arrives
// (resolveProgramRegionMapping, RowDispatch.cpp). Some defects in a mapping
// make that match fail for EVERY region, whatever the call: an operand order
// that is not a permutation, a projection target named twice, a constraint
// stated twice with two values. Such a mapping declines every call it is tried
// for, the op runs native, and nothing says why until someone reads a decline
// line for one op.
//
// programApiMappingDefect() states those call-independent rules once, beside
// the resolver they come from, so a mapping table is checked when it is
// registered (DerivedDelegationHelper.cpp records a DELEGATION_MAPPING_MALFORMED
// registration defect) instead of on the first real call of each op.

//
// What a mapping needs from a region -- the attribute names it constrains or
// projects from, and their kinds -- is a second vocabulary nothing declares:
// the names are strings in the region projectors and strings again in every
// vendor table. The region vocabulary below is that vocabulary as the central
// projections actually produce it, recorded from the registration samples, so
// a mapping that names an attribute (or a region key) no projection produces
// is listed by the catalog report instead of found as a decline on one op.

#include <graph/kernelspec/KernelLaneTables.h>

#include <map>
#include <string>

namespace sd {
namespace kernelspec {

// Region key -> attribute name -> the kinds it was projected with (bit
// 1 << ProgramAttribute::Kind).
using RegionVocabulary = std::map<std::string, std::map<std::string, unsigned>>;

// While one is alive on a thread, every region resolveProgramRegionMapping is
// asked about on that thread is added to the region vocabulary. Held by the
// registration sample probe (DerivedDelegationHelper.cpp sampleResolvesMapping)
// only: a real call never records. Defined in impl/RowDispatch.cpp.
class RegionVocabularyRecordingScope {
 public:
  RegionVocabularyRecordingScope();
  ~RegionVocabularyRecordingScope();
  RegionVocabularyRecordingScope(const RegionVocabularyRecordingScope&) = delete;
  RegionVocabularyRecordingScope& operator=(const RegionVocabularyRecordingScope&) = delete;
};

// A copy of everything recorded so far in this process.
RegionVocabulary regionVocabularySnapshot();

// The region vocabulary and every registered vendor mapping checked against
// it, as report lines (never catalog issues: the vocabulary holds what this
// process's registration samples projected, so a region only a real call
// produces is reported as unseen):
//   REGION_VOCABULARY <regionKey> <name>:<KIND>[|<KIND>],...
//   DELEGATION_MAPPING_SEMANTIC_UNSEEN <engine> <api>/<entry> <regionKey>
//   DELEGATION_MAPPING_ATTRIBUTE_UNSEEN <engine> <api>/<entry> <regionKey> constraint|source <name>
//   DELEGATION_MAPPING_ATTRIBUTE_KIND <engine> <api>/<entry> <regionKey> constraint <name> states <KIND> projected <KINDS>
//   DELEGATION_MAPPING_ATTRIBUTE_CALL_CARRIED <engine> <api>/<entry> <regionKey> <name>
//   DELEGATION_MAPPING_UNREACHED <engine> <api>/<entry> <regionKey> compute=<types> storage=<types>
//   DELEGATION_MAPPING_VOCABULARY_TOTAL regionKeys=<n> mappings=<m> semanticUnseen=<a> attributeUnseen=<b> kindMismatch=<c> attributeCallCarried=<d> unreached=<e> sampleErrors=<f>
// An unseen constraint or source name makes the mapping decline every region
// of that key (resolveProgramRegionMapping requires the attribute); a kind
// mismatch does the same for a constraint. A call-carried name is one of the
// projection's common-tail attributes (programCallCarriesAttribute below) the
// mapping neither constrains nor projects: the resolved call holds the fact
// itself, so the vendor primitive's own capability check is the only thing
// that reads that operand's strides, order or storage type. An unreached
// mapping is one no catalog row's own sample resolves, at any dtype the row
// declares, on the table's device: either nothing can reach it (a type pair
// or an attribute value no region states) or only a call the samples do not
// make does (another argument value, a step of a composition). Defined in
// impl/DerivedDelegationHelper.cpp, which holds the registered tables.
std::string formatDelegationMappingVocabularyReport();

// Whether `name` is an attribute of dispatchProgramMetadata's common tail:
// compute_type, storage_type, or the shape, strides, order or storage of
// input or output <i> of a fixed-arity side. Each restates a fact the resolved
// call holds first-class -- ResolvedProgramCall::operands / results carry
// every bound operand's shape, strides, order, type and quant format, and the
// region's compute and storage types are matched against the mapping's
// declared sets -- so resolveProgramRegionMapping does not require a mapping
// to consume one. Defined in impl/RowDispatch.cpp, beside the tail.
bool programCallCarriesAttribute(const std::string& name);

// "" when `mapping` can resolve some region; otherwise the first reason it can
// resolve none. Only rules that hold for every region are checked here: what a
// mapping needs from one particular region (the attributes that region
// projects, its operand count) is decided per call. Defined in
// impl/RowDispatch.cpp.
std::string programApiMappingDefect(const ProgramApiMapping& mapping);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_PROGRAM_API_MAPPING_CHECK_H
