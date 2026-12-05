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

#ifndef LIBND4J_KERNELSPEC_SCANFILLREGIONMAPPING_H
#define LIBND4J_KERNELSPEC_SCANFILLREGIONMAPPING_H

#include <graph/kernelspec/RowDispatch.h>

#include <string>

// PREFIX_SCAN/1 and FILL/1 (RowDispatch.cpp's dispatchProgramMetadata
// RowProgramKind::SCAN / RowProgramKind::FILL cases) have no dedicated
// convenience builder in RowDispatch.h the way REDUCE/NORM/WINDOW/ELEMENTWISE
// do (ADR-0159 Section 1: "wired" but never given one) -- each vendor backend
// that registers a PREFIX_SCAN/1 or FILL/1 row had its own hand-built
// ProgramApiMapping literally duplicating the other's shape (ADR-0159 Section
// 5 item 5; this header closes that duplication): accelerateOps.cpp's
// `scanPrefixMapping`/`fillMapping` plus a private intsAttr/realsAttr/
// textAttr/passThrough family mirroring RowDispatch.cpp's own file-internal
// helpers, and aclOps.cpp's `aclFillMapping` using the public
// programInts/programReals/programText builders (RowDispatch.h) directly.
// Both constructed the exact same FILL/1 shape; `scanRegionMapping` had only
// one caller (Accelerate) but is centralized here too so the next backend
// that registers a cumsum/cumprod-style row has one implementation to call
// instead of a third copy.
//
// These builders use ONLY RowDispatch.h's own public programInts/programReals
// attribute constructors -- never a second copy -- and the exact pass-through
// convention (name, name, no literal value) every other region mapping in
// this directory uses for an attribute the primitive itself decodes at run
// time via callInts/callReals/callText (DelegationBackend.h).
namespace sd {
namespace kernelspec {

// PREFIX_SCAN/1: pins `monoid` (SUM for cumsum, PROD for cumprod) and the
// dtype; "axes", "scan" (exclusive/reverse/...) and "scalars" pass through for
// the primitive's own runtime decode. "association" is constrained to
// "native_scan_block/1": every vendor primitive that has registered against
// this builder runs a sequential loop that IS native's own association,
// never a reassociated vendor fold -- a caller needing a different
// association is a reason to add a parameter here, not to hand-rebuild this
// mapping.
ProgramApiMapping scanRegionMapping(const std::string& api, const std::string& entry, int revision,
                                     DataType storage, ReduceMonoid monoid,
                                     ProgramRoute route = ProgramRoute::DELEGATE);

// FILL/1: no inputs, one output, a single "value" real attribute the
// primitive reads via callReals(call, "value") (it varies per call, so it
// passes through rather than becoming a constraint), plus the common
// output_*/compute_type/storage_type tail every RowProgramKind::FILL call
// carries.
ProgramApiMapping fillRegionMapping(const std::string& api, const std::string& entry, int revision,
                                     DataType storage, ProgramRoute route = ProgramRoute::DELEGATE);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SCANFILLREGIONMAPPING_H
