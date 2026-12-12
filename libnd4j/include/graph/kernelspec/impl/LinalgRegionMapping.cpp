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

#include <graph/kernelspec/ProgramCallAttributes.h>
#include <graph/kernelspec/LinalgRegionMapping.h>

namespace sd {
namespace kernelspec {

namespace {
void passThroughAttribute(ProgramApiMapping& mapping, const char* name) {
  mapping.attributes.push_back(ProgramAttributeMap{name, name, ProgramAttribute{}});
}

// A required integer attribute of exactly `count` values; false (and `reason` set) otherwise. Reads
// through callAttribute, not callInts, so an incomplete call is a decline reason rather than a throw.
bool requiredInts(const ResolvedProgramCall& call, const char* name, size_t count, std::vector<LongType>& out,
                  std::string& reason) {
  const ProgramAttribute* attribute = callAttribute(call, name);
  if (attribute != nullptr && attribute->kind == ProgramAttribute::Kind::INTEGERS &&
      attribute->integers.size() == count) {
    out = attribute->integers;
    return true;
  }
  reason = std::string("LINALG/1: ") + name + " must carry exactly " + std::to_string(count) + " integers";
  return false;
}
}  // namespace

ProgramApiMapping linalgRegionMapping(const std::string& api, const std::string& entry, int revision,
                                      DataType storage, LinalgOpKind op, ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "LINALG/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.variadicOperands = true;
  mapping.variadicResults = true;
  const DataType work = linalgWorkType(storage);
  mapping.computeTypes = {work};
  mapping.storageTypes = {storage};
  mapping.constraints = {programInts("linalg_op", {static_cast<LongType>(op)}),
                         programInts("compute_type", {static_cast<LongType>(work)}),
                         programInts("storage_type", {static_cast<LongType>(storage)})};
  // Resolution only CHECKS a constraint; it does not put it on the call. Every name decodeLinalgRegion reads --
  // the three constrained ones included -- is therefore also projected, or the decoder would find nothing.
  // Operands/results are variadic, so the per-index input_/output_ attributes are never part of this region.
  for (const char* name : {"linalg_op", "compute_type", "storage_type", "linalg_extents", "linalg_flags",
                           "linalg_least_squares", "linalg_pivot", "linalg_layout"})
    passThroughAttribute(mapping, name);
  return mapping;
}

LinalgContract decodeLinalgRegion(const ResolvedProgramCall& call) {
  LinalgContract c;
  std::vector<LongType> values;
  if (!requiredInts(call, "linalg_op", 1, values, c.reason)) return c;
  c.op = static_cast<LinalgOpKind>(values[0]);

  if (!requiredInts(call, "storage_type", 1, values, c.reason)) return c;
  c.storage = static_cast<DataType>(values[0]);
  if (!requiredInts(call, "compute_type", 1, values, c.reason)) return c;
  c.work = static_cast<DataType>(values[0]);
  if (c.work != linalgWorkType(c.storage)) {
    c.reason = "LINALG/1: compute_type is not the region's work type for this storage";
    return c;
  }

  if (!requiredInts(call, "linalg_extents", 8, values, c.reason)) return c;
  c.batch = values[0];
  c.m = values[1];
  c.n = values[2];
  c.k = values[3];
  c.nrhs = values[4];
  c.matrixStride = values[5];
  c.uCols = values[6];
  c.vCols = values[7];

  if (!requiredInts(call, "linalg_flags", 3, values, c.reason)) return c;
  c.flags.fullMatrices = values[0] != 0;
  c.flags.computeUV = values[1] != 0;
  c.flags.adjoint = values[2] != 0;

  const ProgramAttribute* leastSquares = callAttribute(call, "linalg_least_squares");
  if (leastSquares == nullptr || leastSquares->kind != ProgramAttribute::Kind::REALS ||
      leastSquares->reals.size() != 2) {
    c.reason = "LINALG/1: linalg_least_squares must carry exactly 2 reals";
    return c;
  }
  c.flags.fast = leastSquares->reals[0] != 0.0;
  c.flags.l2 = leastSquares->reals[1];

  if (!requiredInts(call, "linalg_pivot", 2, values, c.reason)) return c;
  c.pivotOutput = static_cast<PivotEncoding>(values[0]);
  c.pivotType = static_cast<DataType>(values[1]);

  if (!requiredInts(call, "linalg_layout", 5, values, c.reason)) return c;
  c.factorRawBuffer = values[0] != 0;
  c.vendorUplo = static_cast<char>(values[1]);
  c.swapUV = values[2] != 0;
  c.normalizeRSigns = values[3] != 0;
  c.batchPolicy = static_cast<LinalgBatchPolicy>(values[4]);
  return c;
}

}  // namespace kernelspec
}  // namespace sd
