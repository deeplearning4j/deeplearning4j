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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_stack) || NOT_EXCLUDED(OP_parallel_stack) || NOT_EXCLUDED(OP_unstack)

#include <array/DataTypeUtils.h>
#include <helpers/ShapeUtils.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/string_stack.h>
#include <system/selective_rendering.h>

#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {
namespace {

void requireString(const char* op, NDArray* array, const char* role, size_t ordinal) {
  if (array != nullptr && array->isS()) return;
  const std::string message = std::string(op) + ": a string stack moves string arrays only, but " + role + " " +
                              std::to_string(ordinal) + " is " +
                              (array == nullptr ? std::string("null") : DataTypeUtils::asString(array->dataType()));
  THROW_EXCEPTION(message.c_str());
}

LongType extentProduct(NDArray& array, int from, int to) {
  LongType product = 1;
  for (int axis = from; axis < to; ++axis) product *= array.sizeAt(axis);
  return product;
}

}  // namespace

void stackStrings(const std::vector<NDArray*>& inArrs, NDArray& output, int dim) {
  const char* op = "helpers::stack (strings)";
  requireString(op, &output, "output", 0);
  for (size_t k = 0; k < inArrs.size(); ++k) requireString(op, inArrs[k], "input", k);
  const LongType parts = static_cast<LongType>(inArrs.size());
  if (parts == 0) return;
  const int rank = output.rankOf();
  if (dim < 0 || dim >= rank || output.sizeAt(dim) != parts) {
    const std::string message = std::string(op) + ": axis " + std::to_string(dim) + " of the rank-" +
                                std::to_string(rank) + " output does not hold the " + std::to_string(parts) + " inputs";
    THROW_EXCEPTION(message.c_str());
  }
  // Output element o = (a * parts + k) * inner + b is input k's element a * inner + b.
  const LongType outer = extentProduct(output, 0, dim);
  const LongType inner = extentProduct(output, dim + 1, rank);
  for (size_t k = 0; k < inArrs.size(); ++k) {
    if (inArrs[k]->lengthOf() != outer * inner) {
      const std::string message = std::string(op) + ": input " + std::to_string(k) + " holds " +
                                  std::to_string(inArrs[k]->lengthOf()) +
                                  " strings where each part of the output holds " + std::to_string(outer * inner);
      THROW_EXCEPTION(message.c_str());
    }
  }
  std::vector<strings::SourceElement> map(static_cast<size_t>(outer * parts * inner));
  for (LongType o = 0; o < outer * parts * inner; ++o) {
    const LongType b = o % inner;
    const LongType k = (o / inner) % parts;
    const LongType a = o / (inner * parts);
    map[static_cast<size_t>(o)].source = static_cast<int>(k);
    map[static_cast<size_t>(o)].index = a * inner + b;
  }
  strings::writeMapped(op, inArrs, output, map);
}

void unstackStrings(NDArray& input, const std::vector<NDArray*>& outArrs, int dim) {
  const char* op = "helpers::unstack (strings)";
  requireString(op, &input, "input", 0);
  for (size_t i = 0; i < outArrs.size(); ++i) requireString(op, outArrs[i], "output", i);
  const int rank = input.rankOf();
  if (dim < 0 || dim >= rank || input.sizeAt(dim) != static_cast<LongType>(outArrs.size())) {
    const std::string message = std::string(op) + ": axis " + std::to_string(dim) + " of the rank-" +
                                std::to_string(rank) + " input does not split into " + std::to_string(outArrs.size()) +
                                " outputs";
    THROW_EXCEPTION(message.c_str());
  }
  const LongType parts = input.sizeAt(dim);
  // Output i's element j = a * inner + b is input element (a * parts + i) * inner + b.
  const LongType outer = extentProduct(input, 0, dim);
  const LongType inner = extentProduct(input, dim + 1, rank);

  for (size_t i = 0; i < outArrs.size(); ++i) {
    const LongType part = static_cast<LongType>(i);
    std::vector<LongType> map(static_cast<size_t>(outer * inner));
    for (LongType j = 0; j < outer * inner; ++j) map[static_cast<size_t>(j)] = ((j / inner) * parts + part) * inner + j % inner;
    strings::writeMapped(op, input, *outArrs[i], map);
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
