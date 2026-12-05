/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_DELEGATION_VENDOR_OP_LIST_H
#define LIBND4J_KERNELSPEC_DELEGATION_VENDOR_OP_LIST_H

// The vendor op list of a DELEGATION backend (LaneKind.h, ADR-0184): the ops the vendor implements and the central
// translation of an op call onto them, and nothing else. Two kinds of backend are delegation backends:
//
//  - a graph lane registered with LaneKind::DELEGATION (oneDNN Graph, OpenVINO, ACL, NNAPI): its ExprLaneTable and
//    TensorLaneTable, sealed with delegatingVendorOps(), state for every token whether the vendor implements it,
//    which vendor op a mapped / emitted token translates to, and (reject) what the vendor lacks; its
//    ProgramApiMapping rows name the vendor ops a whole region translates to;
//  - an eager vendor helper family (oneDNN, ACL, cuDNN, MIOpen, Accelerate, MPS, cuSOLVER): its registered
//    ProgramApiMapping rows, one per vendor entry point it takes a region to; the rows of every mapping table
//    registered under one engine name are one backend.
//
// formatDelegationVendorOpListReport prints both from registration data alone (the registered lane tables and the
// registered mapping tables); it never admits, probes or dispatches an op. The graph lanes reported are the
// planner-visible registrations (registeredLaneTables) and, for a delegation backend this build does not compile (ACL
// and NNAPI on a host with no SDK), the SDK-free checkable projection (RowDispatch.h section 6b; never planner-visible,
// reported all the same: it expands the one list the real lane's tables expand, so it states the same vendor op list).
// An engine registered in both registries is printed once, from the registered lane, and its projection is held to it:
// the report throws when the two print different lines, so a projection that drifts from the real tables is caught on
// the one host that has both. A DELEGATION lane whose tables are not sealed as a vendor op list is reported from the
// tables it has: a composed or supplied token is listed as such, never as a vendor op.
//
// Line grammar. One block per backend, the blocks sorted by (layer, engine), a block's lines in table order (the
// ExprOps by ordinal, the TensorOps by ordinal, the lane-wide supplies, then the mapping rows sorted by text):
//
//   DELEGATION_BACKEND <engine> layer=GRAPH|EAGER kind=<laneKindName> apis=<api@revision,...|->
//   DELEGATION_VENDOR_OP <engine> <vendorOp|api/entry@revision> covers=<token> route=<route> dtypes=<dtypes>
//   DELEGATION_VENDOR_OP_UNNAMED <engine> <token>
//   DELEGATION_COMPOSED <engine> <token> route=COMPOSE|EXPAND|PRESENTATION
//   DELEGATION_REJECT <engine> <token> <reason>
//   DELEGATION_SUPPLY <engine> <token>
//   DELEGATION_BACKEND_END <engine> vendorOps=<n> unnamed=<n> rejects=<n> supplies=<n>
//   DELEGATION_OPLIST_END backends=<n>
//
//  - <token> is "ExprOp:<name>", "TensorOp:<name>", "Reduce:<monoid>", "DataType:<name>", "Precision:UNCOMPUTABLE"
//    or "Conversion:UNCOMPUTABLE"; covers= also takes "REGION:<semantic>" (a
//    ProgramApiMapping's central region key). A field holds no whitespace: a space in a name prints as '_'.
//  - <route> is MAP / EMIT, the lane's own statement for an ExprOp / TensorOp, or TRANSLATE / DELEGATE, the
//    ProgramRoute of a ProgramApiMapping. A line that several mapping rows produce identically is printed once.
//  - <dtypes> is "<compute types>/<storage types>". A mapping row constrains each side or, left empty, does not:
//    each side is a comma-separated list or "*" (unconstrained). A table token states the types its dtype domains
//    and covers declare: each side a list or "-" (none stated), and "-" alone when it states no type at all.
//  - UNNAMED: a mapped / emitted token whose table names no vendor op. It is listed, never omitted, and is not
//    counted in vendorOps.
//  - COMPOSED: a token the lane does not take as a vendor op but realizes from other tokens (an ExprOp the walk
//    expands into the ops the lane maps, a TensorOp the template expands from the lane's other tokens, a TensorOp the
//    lane's presentation route realizes). It is neither a vendor op nor counted.
//  - REJECT: the vendor does not implement the token; <reason> is the table's text on one line.
//  - SUPPLY: a native kernel runs the token on this lane. It is listed separately and is never a vendor op.
//  - The counters of DELEGATION_BACKEND_END equal the number of DELEGATION_VENDOR_OP, DELEGATION_VENDOR_OP_UNNAMED,
//    DELEGATION_REJECT and DELEGATION_SUPPLY lines of the block.
//
// An empty report is "DELEGATION_OPLIST_END backends=0". An error is reported by the export
// (delegationVendorOpListReport, NativeOpsDsp.h) as one "DELEGATION_OPLIST_ERROR <what>" line.

#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/LaneKind.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// What one sealed lane table states for one token (LaneVendorOpEntry::outcome).
enum class VendorOpOutcome : uint8_t {
  MAP = 0,       // an ExprOp the lane maps to its own statement
  EMIT,          // a TensorOp the lane emits through its own statement
  COMPOSE,       // an ExprOp the walk expands into ops the lane maps
  EXPAND,        // a TensorOp the template builds from the lane's other tokens
  PRESENTATION,  // a TensorOp the lane's presentation route realizes
  REJECT,        // the vendor does not implement it
  SUPPLY         // a native kernel runs it
};

// One token outcome of a registered lane's tables, as plain data.
struct LaneVendorOpEntry {
  VendorOpOutcome outcome = VendorOpOutcome::MAP;
  // "ExprOp:<name>" / "TensorOp:<name>", or the token of a lane-wide supply ("Reduce:SUM", "DataType:DOUBLE",
  // "Precision:UNCOMPUTABLE", ...).
  std::string token;
  // MAP / EMIT: the vendor op the table named for the statement; empty when it named none.
  std::string vendorOp;
  // REJECT: the table's reason.
  std::string reason;
  // MAP / EMIT: the types the table declares the statement computes in / holds (dtypeDomain, covers); both empty
  // when it declares none.
  std::vector<DataType> computeTypes;
  std::vector<DataType> storageTypes;
};

// The type-erased vendor op list of one registered lane (RegisteredLaneTables::vendorOpList), read from its sealed
// tables and registration alone.
struct LaneVendorOpList {
  // The ExprOps in ordinal order (a leaf the lane binds is mapped like any other op), then the TensorOps in ordinal
  // order, then the lane-wide supplies. An op the framework resolves before any lane walks it is not a lane
  // outcome and is absent.
  std::vector<LaneVendorOpEntry> entries;
  // The lane's whole-region ProgramApiMapping rows.
  std::vector<ProgramApiMapping> mappings;
};

// One mapping table an eager vendor registered derived helpers from (DerivedDelegationHelper.cpp).
struct EagerVendorMappingTable {
  std::string engine;  // the vendor's DeviceProfile::engine ("oneDNN", "acl", "cudnn_delegation_eager", ...)
  std::vector<ProgramApiMapping> mappings;
  std::vector<DeviceApi> apis;  // the ABI the vendor's device enumerates
};

// The element types a dtype domain and a lane-wide type supply are read over: every element storage
// (ElementTypeTable.h) and the quantized storages dtypeClassOf classifies.
const std::vector<DataType>& vendorOpListTypes();

// The spelling of `type` in a report line: the element table's name (ElementTypeTable.h), which does not depend on
// the types a build renders; QINT8 and QINT16 by their enumerator, any other value by "DATATYPE_<ordinal>".
std::string vendorOpListTypeName(DataType type);

// Records in `entry` what `domain`, a table's declaration for `type`, states: NATIVE computes and holds `type`,
// PROMOTE holds `type` and computes in domain.promoteTo, STORAGE_ONLY holds `type` without computing on it; REJECT
// and UNDECLARED state nothing. A type is recorded once per side.
void noteVendorOpDomainTypes(LaneVendorOpEntry& entry, DataType type, const DtypeDomainEntry& domain);

// A copy of every mapping table registered so far, in registration order, after the deferred helper providers have
// run (a vendor registers its table the first time its provider runs).
std::vector<EagerVendorMappingTable> eagerDelegationMappingTables();

// The vendor op list report of every delegation backend of this process, grammar above: the registered lane tables
// of LaneKind::DELEGATION, the checkable projections (RowDispatch.h section 6b) of the delegation lanes this build
// does not register, then every eager vendor table. Throws on a registration that cannot be read, and on a checkable
// projection that prints other lines than the registered lane of its engine.
std::string formatDelegationVendorOpListReport();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DELEGATION_VENDOR_OP_LIST_H
