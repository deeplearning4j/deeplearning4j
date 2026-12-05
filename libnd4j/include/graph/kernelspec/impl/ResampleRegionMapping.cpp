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

#include <graph/kernelspec/ResampleRegionMapping.h>

namespace sd {
namespace kernelspec {

namespace {
void passThroughAttribute(ProgramApiMapping& mapping, const char* name) {
  mapping.attributes.push_back(ProgramAttributeMap{name, name, ProgramAttribute{}});
}

// The one construction both public builders share. A NEAREST call carries nearest_index_rule (RowDispatch.cpp);
// no other method does, so only a NEAREST mapping states it: `nearestIndexRule` null projects it through
// unconstrained, otherwise it is constrained to that exact value.
ProgramApiMapping buildResampleRegionMapping(const std::string& api, const std::string& entry, int revision,
                                             DataType inputStorage, DataType storage, ResizeProgramKind method,
                                             const std::string* nearestIndexRule, ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "RESAMPLE/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  mapping.computeTypes = mapping.storageTypes = {storage};
  // {type, quant format}: the image's own storage pair, as the region's tail states it.
  mapping.constraints = {programInts("method", {static_cast<LongType>(method)}),
                         programText("data_layout", "NHWC"),
                         programInts("input_storage_0", {static_cast<LongType>(inputStorage),
                                                         static_cast<LongType>(QuantFormat::NONE)})};
  // input_shape/output_shape/coordinate_transform/spatial_scales/index_rounding/
  // arithmetic/types all vary per call (RowDispatch.cpp's RESAMPLE/1 dispatch
  // computes them from this call's own ResizeProgram) and are read by the
  // vendor primitive itself at runtime, exactly like scanRegionMapping's
  // pass-through geometry attributes.
  for (const char* name : {"input_shape", "output_shape", "coordinate_transform", "spatial_scales",
                           "index_rounding", "arithmetic", "types"})
    passThroughAttribute(mapping, name);
  // nearest_index_rule: one name is constrained or projected, never both (RowDispatch.cpp's
  // resolveAgainstMapping consumes it once), and the region omits it for every method but NEAREST.
  if (method == ResizeProgramKind::NEAREST) {
    if (nearestIndexRule == nullptr)
      passThroughAttribute(mapping, "nearest_index_rule");
    else
      mapping.constraints.push_back(programText("nearest_index_rule", *nearestIndexRule));
  }
  return mapping;
}
}  // namespace

ProgramApiMapping resampleRegionMapping(const std::string& api, const std::string& entry, int revision,
                                        DataType inputStorage, DataType storage, ResizeProgramKind method,
                                        ProgramRoute route) {
  return buildResampleRegionMapping(api, entry, revision, inputStorage, storage, method, nullptr, route);
}

ProgramApiMapping resampleNearestRegionMapping(const std::string& api, const std::string& entry, int revision,
                                               DataType inputStorage, DataType storage,
                                               const std::string& nearestIndexRule, ProgramRoute route) {
  return buildResampleRegionMapping(api, entry, revision, inputStorage, storage, ResizeProgramKind::NEAREST,
                                    &nearestIndexRule, route);
}

}  // namespace kernelspec
}  // namespace sd
