/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_HELPERS_EINSUM_SHAPE_H
#define LIBND4J_HELPERS_EINSUM_SHAPE_H

#include <helpers/shape.h>
#include <ops/declarable/helpers/einsum_semantics.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

SD_INLINE std::vector<LongType> einsumOutputShape(
    const std::string& equation,
    const std::vector<const LongType*>& inputShapeInfos) {
  std::vector<int> operandRanks(inputShapeInfos.size());
  for (size_t i = 0; i < inputShapeInfos.size(); ++i) operandRanks[i] = shape::rank(inputShapeInfos[i]);
  const auto parsed = resolveEinsumEquation(equation, operandRanks);
  if (parsed.inputSubs.size() != inputShapeInfos.size()) {
    THROW_EXCEPTION(
        "EINSUM: equation input count does not match number of arrays provided");
  }

  std::map<char, LongType> labelSizes;
  for (size_t inputIndex = 0; inputIndex < parsed.inputSubs.size();
       ++inputIndex) {
    const auto& subscript = parsed.inputSubs[inputIndex];
    const int rank = shape::rank(inputShapeInfos[inputIndex]);
    if (static_cast<int>(subscript.size()) != rank) {
      THROW_EXCEPTION("EINSUM: input rank does not match subscript length");
    }

    const auto* dimensions = shape::shapeOf(inputShapeInfos[inputIndex]);
    for (size_t dimension = 0; dimension < subscript.size(); ++dimension) {
      const char label = subscript[dimension];
      const LongType dimensionSize = dimensions[dimension];
      const auto existing = labelSizes.find(label);
      if (existing != labelSizes.end()) {
        if (existing->second != dimensionSize) {
          // Ellipsis-origin labels broadcast size-1 against a larger extent
          // (numpy/ONNX semantics); every other label must match exactly, as
          // native always required.
          if (parsed.ellipsisLabels.count(label) && (existing->second == 1 || dimensionSize == 1)) {
            existing->second = std::max(existing->second, dimensionSize);
          } else {
            THROW_EXCEPTION(
                "EINSUM: label has inconsistent dimension sizes across inputs");
          }
        }
      } else {
        labelSizes.emplace(label, dimensionSize);
      }
    }
  }

  std::vector<LongType> outputShape;
  for (char label : parsed.outputSub) {
    const auto dimension = labelSizes.find(label);
    if (dimension == labelSizes.end()) {
      THROW_EXCEPTION("EINSUM: output label not found in any input");
    }
    outputShape.push_back(dimension->second);
  }

  return outputShape;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_EINSUM_SHAPE_H
