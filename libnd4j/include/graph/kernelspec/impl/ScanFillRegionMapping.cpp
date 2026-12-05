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

#include <graph/kernelspec/ScanFillRegionMapping.h>
#include <graph/kernelspec/DeviceProfile.h>

namespace sd {
namespace kernelspec {

namespace {
void passThroughAttribute(ProgramApiMapping& mapping, const char* name) {
  mapping.attributes.push_back(ProgramAttributeMap{name, name, ProgramAttribute{}});
}
}  // namespace

ProgramApiMapping scanRegionMapping(const std::string& api, const std::string& entry, int revision,
                                     DataType storage, ReduceMonoid monoid, ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "PREFIX_SCAN/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  mapping.computeTypes = mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(kernelspec::QuantFormat::NONE);
  mapping.constraints = {programInts("monoid", {static_cast<LongType>(monoid)}),
                         programInts("compute_type", {stored}), programInts("storage_type", {stored}),
                         programInts("input_storage_0", {stored, plain}), programInts("output_storage_0", {stored}),
                         programText("association", "native_scan_block/1")};
  // "monoid" (read by Accelerate's scan primitive) is a matched constraint on
  // the call (ResolvedProgramCall::constraints), not a projection.
  for (const char* name : {"axes", "scan", "scalars", "input_shape_0", "input_strides_0", "input_order_0",
                           "output_shape_0", "output_strides_0", "output_order_0"})
    passThroughAttribute(mapping, name);
  return mapping;
}

ProgramApiMapping fillRegionMapping(const std::string& api, const std::string& entry, int revision,
                                     DataType storage, ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "FILL/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.results = {0};
  mapping.computeTypes = mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  mapping.constraints = {programInts("compute_type", {stored}), programInts("storage_type", {stored}),
                         programInts("output_storage_0", {stored})};
  for (const char* name : {"value", "output_shape_0", "output_strides_0", "output_order_0"})
    passThroughAttribute(mapping, name);
  return mapping;
}

}  // namespace kernelspec
}  // namespace sd
