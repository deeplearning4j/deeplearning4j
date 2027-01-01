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

// Generic DeclarableOp adapter for side-loaded custom ops (ADR-0141 extension).
// Drives OpDescriptor metadata, DECLARE_TYPES, declarative shape inference, and
// eager/slot-by-slot execution directly from the op's side-loaded KernelSpec.

#ifndef LIBND4J_OPS_DECLARABLE_SIDELOADEDDECLARABLEOP_H
#define LIBND4J_OPS_DECLARABLE_SIDELOADEDDECLARABLEOP_H

#include <array/DataType.h>
#include <graph/kernelspec/KernelSpec.h>
#include <ops/declarable/DeclarableOp.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

enum class SideLoadedShapeRule : uint8_t {
  AUTO = 0,
  SAME_AS_INPUT0,
  BROADCAST_INPUTS,
  REDUCE,
  ROW_GRAPH_PROPAGATE,
  LAST_AXIS_HALVES,
  LOSS_REDUCTION,
  MULTI_OUTPUT_LIKE_INPUTS,
  MATMUL,
  LAST_AXIS_SCALE
};

struct SideLoadedOpConfig {
  std::string name;
  int numInputs = 1;
  int numOutputs = 1;
  bool allowsInplace = false;
  int minTArgs = 0;
  int minIArgs = 0;
  uint64_t traits = 0;
  uint32_t dtypeMask = kernelspec::KDT_F32;
  kernelspec::KernelCategory category = kernelspec::KernelCategory::UNARY_ELEMENTWISE;
  SideLoadedShapeRule shapeRule = SideLoadedShapeRule::AUTO;
  DataType fixedOutputType = DataType::UNKNOWN;  // e.g., BOOL for COMPARISON/LOGICAL
  bool sameMode = false;
  std::vector<DataType> allowedInputTypes;
  std::vector<DataType> allowedOutputTypes;
  std::vector<int> outputLikeInputs;  // for MULTI_OUTPUT_LIKE_INPUTS
  int64_t lastAxisScaleNum = 1;       // for LAST_AXIS_SCALE: outLast = inLast * num / den + offset
  int64_t lastAxisScaleDen = 1;
  int64_t lastAxisOffset = 0;
};

class SD_LIB_EXPORT SideLoadedDeclarableOp : public DeclarableOp {
 public:
  explicit SideLoadedDeclarableOp(SideLoadedOpConfig config);
  ~SideLoadedDeclarableOp() override = default;

  ShapeList* calculateOutputShape(ShapeList* inputShape, graph::Context& block) override;

 protected:
  void registerTypes() override;
  sd::Status validateAndExecute(graph::Context& block) override;

 private:
  SideLoadedOpConfig config_;

  DataType resolveOutputDataType(ShapeList* inputShape, graph::Context& block, int outputIndex) const;
  ShapeList* calculateRowGraphOutputShape(ShapeList* inputShape, graph::Context& block);
  ShapeList* calculateReduceOutputShape(ShapeList* inputShape, graph::Context& block);
};

SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_SIDELOADEDDECLARABLEOP_H
