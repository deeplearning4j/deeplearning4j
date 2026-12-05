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
#include <graph/kernelspec/SpatialTransformRegionMapping.h>

namespace sd {
namespace kernelspec {

namespace {
void passThroughAttribute(ProgramApiMapping& mapping, const std::string& name) {
  mapping.attributes.push_back(ProgramAttributeMap{name, name, ProgramAttribute{}});
}

// A required integer attribute of exactly `count` values; false (and `reason` set) otherwise. Reads through
// callAttribute, so an incomplete call is a decline reason rather than a throw.
bool requiredInts(const ResolvedProgramCall& call, const char* name, size_t count, std::vector<LongType>& out,
                  std::string& reason) {
  const ProgramAttribute* attribute = callAttribute(call, name);
  if (attribute != nullptr && attribute->kind == ProgramAttribute::Kind::INTEGERS &&
      attribute->integers.size() == count) {
    out = attribute->integers;
    return true;
  }
  reason = std::string("SPATIAL_TRANSFORM/1: ") + name + " must carry exactly " + std::to_string(count) + " integers";
  return false;
}
}  // namespace

ProgramApiMapping spatialTransformRegionMapping(const std::string& api, const std::string& entry, int revision,
                                                DataType storage, SpatialTransformerKind op, ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "SPATIAL_TRANSFORM/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  // affine_grid: theta -> grid. grid_sample: input, grid -> output.
  const int inputs = op == SpatialTransformerKind::GRID_SAMPLE ? 2 : 1;
  for (int i = 0; i < inputs; ++i) mapping.operands.push_back(i);
  mapping.results = {0};
  mapping.computeTypes = {storage};
  mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  mapping.constraints = {programInts("spatial_transform_op", {static_cast<LongType>(op)}),
                         programInts("compute_type", {stored}), programInts("storage_type", {stored})};
  // Resolution only CHECKS a constraint; every name decodeSpatialTransformRegion reads is also projected, and the
  // shared dispatch tail's per-operand descriptors are consumed so a primitive can read the operand layouts.
  for (const char* name : {"spatial_transform_op", "compute_type", "storage_type", "spatial_transform_extents",
                           "spatial_transform_input", "spatial_transform_output", "spatial_transform_sampling"})
    passThroughAttribute(mapping, name);
  for (int i = 0; i < inputs; ++i)
    for (const char* field : {"input_shape_", "input_strides_", "input_order_", "input_storage_"})
      passThroughAttribute(mapping, field + std::to_string(i));
  for (const char* field : {"output_shape_", "output_strides_", "output_order_", "output_storage_"})
    passThroughAttribute(mapping, std::string(field) + "0");
  return mapping;
}

SpatialTransformerContract decodeSpatialTransformRegion(const ResolvedProgramCall& call) {
  SpatialTransformerContract c;
  std::vector<LongType> values;
  if (!requiredInts(call, "spatial_transform_op", 1, values, c.reason)) return c;
  c.kind = static_cast<SpatialTransformerKind>(values[0]);
  if (c.kind != SpatialTransformerKind::AFFINE_GRID && c.kind != SpatialTransformerKind::GRID_SAMPLE) {
    c.reason = "SPATIAL_TRANSFORM/1: the call names no spatial-transform op";
    return c;
  }
  const bool affine = c.kind == SpatialTransformerKind::AFFINE_GRID;
  // The region's own operand order (the mapping's operands), not the native op's input ordinals.
  if (affine) {
    c.thetaInput = 0;
  } else {
    c.dataInput = 0;
    c.gridInput = 1;
  }
  c.numInputs = affine ? 1 : 2;

  if (!requiredInts(call, "storage_type", 1, values, c.reason)) return c;
  c.storage = static_cast<DataType>(values[0]);

  if (!requiredInts(call, "spatial_transform_extents", 3, values, c.reason)) return c;
  c.spatialRank = static_cast<int>(values[0]);
  c.batch = values[1];
  c.channels = values[2];
  if (c.spatialRank != 2 && c.spatialRank != 3) {
    c.reason = "SPATIAL_TRANSFORM/1: the spatial rank is 2 or 3";
    return c;
  }
  const size_t rank = static_cast<size_t>(c.spatialRank);
  if (!requiredInts(call, "spatial_transform_input", affine ? 0 : rank, c.inputSpatial, c.reason)) return c;
  if (!requiredInts(call, "spatial_transform_output", rank, c.outputSpatial, c.reason)) return c;

  if (!requiredInts(call, "spatial_transform_sampling", 3, values, c.reason)) return c;
  c.mode = static_cast<int>(values[0]);
  c.paddingMode = static_cast<int>(values[1]);
  c.alignCorners = values[2] != 0;
  return c;
}

}  // namespace kernelspec
}  // namespace sd
