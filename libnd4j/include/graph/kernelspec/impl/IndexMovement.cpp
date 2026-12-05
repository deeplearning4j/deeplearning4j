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

#include <graph/kernelspec/IndexMovement.h>

// The INDEX family's value-only names. The slot-bound guard decode and its
// host checks live in graph/dispatch/impl/IndexMovementSlot.cpp (ADR-0192).
namespace sd {
namespace kernelspec {

const char* indexDirectionName(IndexDirection d) {
  switch (d) {
    case IndexDirection::GATHER: return "gather";
    case IndexDirection::SCATTER: return "scatter";
  }
  return "unknown";
}

const char* indexMonoidName(IndexMonoid m) {
  switch (m) {
    case IndexMonoid::REPLACE: return "replace";
    case IndexMonoid::ADD: return "add";
    case IndexMonoid::SUB: return "sub";
    case IndexMonoid::MUL: return "mul";
    case IndexMonoid::DIV: return "div";
    case IndexMonoid::MAX: return "max";
    case IndexMonoid::MIN: return "min";
  }
  return "unknown";
}

const char* segmentReductionName(SegmentReduction r) {
  switch (r) {
    case SegmentReduction::NONE: return "none";
    case SegmentReduction::SUM: return "sum";
    case SegmentReduction::PROD: return "prod";
    case SegmentReduction::MAX: return "max";
    case SegmentReduction::MIN: return "min";
    case SegmentReduction::MEAN: return "mean";
    case SegmentReduction::SQRT_N: return "sqrt_n";
  }
  return "unknown";
}

const char* segmentRowFormName(SegmentRowForm f) {
  switch (f) {
    case SegmentRowForm::NONE: return "none";
    case SegmentRowForm::GRADIENT: return "gradient";
    case SegmentRowForm::SOFTMAX: return "softmax";
    case SegmentRowForm::SOFTMAX_GRADIENT: return "softmax_gradient";
  }
  return "unknown";
}

}  // namespace kernelspec
}  // namespace sd
