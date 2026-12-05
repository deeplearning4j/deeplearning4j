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

//
// @author Yurii Shyrma (iuriish@yahoo.com), created on 19.04.2018
// @author raver119@gmail.com
//
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/op_types.h>
#include <ops/declarable/helpers/cpu/SoftmaxNumerics.h>

#include <cmath>
#include <numeric>
#if NOT_EXCLUDED(OP_softmax)
namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static void softMaxForVector_(void const* input, sd::LongType const* inShapeInfo, void* output,
                             sd::LongType const* outShapeInfo) {
 auto inBuff = reinterpret_cast<T const*>(input);
 auto outBuff = reinterpret_cast<T*>(output);

 const LongType length = shape::length(inShapeInfo);
 const int inputAxis = shape::rank(inShapeInfo) == 1 || shape::sizeAt(inShapeInfo, 0) != 1 ? 0 : 1;
 const int outputAxis = shape::rank(outShapeInfo) == 1 || shape::sizeAt(outShapeInfo, 0) != 1 ? 0 : 1;
 softmaxnumerics::boundedRow(inBuff, shape::stride(inShapeInfo)[inputAxis],
                            outBuff, shape::stride(outShapeInfo)[outputAxis], length, false);
}

///////////////////////////////////////////////////////////////////
void softMaxForVector(sd::LaunchContext* context, NDArray& input, NDArray& output) {
 if (!input.isVector() || !output.isVector())
   THROW_EXCEPTION("ops::helpers::softMaxForVector function: input and output arrays must be vectors !");

 auto xType = input.dataType();
 BUILD_SINGLE_SELECTOR(xType, softMaxForVector_,
                       (input.buffer(), input.shapeInfo(), output.buffer(), output.shapeInfo()), SD_FLOAT_TYPES);
}

template <typename T>
static void softmax_(sd::LaunchContext* context, NDArray* input, NDArray* output, const int dimension) {
 const int rank = input->rankOf();
 // Normalize negative dimension to its positive equivalent before passing to tadForDimensions.
 // tadForDimensions treats -1 as a sentinel meaning "entire array", not "last dimension".
 const int dim = (dimension < 0) ? (rank + dimension) : dimension;

 // Every input, a vector or a length-1 axis included, is the one row contract
 // (softmaxnumerics::boundedRow) over the axis. softmaxnumerics::rows resolves input's and
 // output's TAD offsets and strides separately via their own ConstantTadHelper packs, so
 // strided/offset VIEWS on either side (permute, slice) are handled correctly.
 softmaxnumerics::rows<T>(input, output, dim, false);
}

BUILD_SINGLE_TEMPLATE(void softMaxForVector_,
                      (void const*, LongType const*, void*, LongType const*), SD_FLOAT_TYPES);
BUILD_SINGLE_TEMPLATE(void softmax_, (LaunchContext*, NDArray*, NDArray*, const int), SD_FLOAT_TYPES);
BUILD_SINGLE_TEMPLATE(void softmaxnumerics::rows, (NDArray*, NDArray*, int, bool), SD_FLOAT_TYPES);

///////////////////////////////////////////////////////////////////
void softmax(LaunchContext* context, NDArray* input, NDArray* output, const int dimension) {
 BUILD_SINGLE_SELECTOR(input->dataType(), softmax_, (context, input, output, dimension), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
