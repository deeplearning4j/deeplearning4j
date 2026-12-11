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
// @author Yurii Shyrma, created on 21.09.2018
// @author raver119@gmail.com
//

#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>

#include <loops/special_kernels.h>
#include <ops/declarable/helpers/ismax.h>

#include <execution/cuda/LaunchDims.h>


namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static void ismax_(LaunchContext* context, NDArray* input, NDArray* output,
                   const std::vector<LongType>& dimensions) {
  auto stream = context->getCudaStream();

  auto zType = output->dataType();
  // Device coherence is established once, by the public ismax() entry (prepareSpecialUse/registerSpecialUse):
  // the former explicit input->syncToDevice() here duplicated that and bypassed the framework protocol.
  PointersManager manager(context, "IsMaxHelper");
  // No dimension, or the {INT_MAX} whole-array sentinel (the generic op forwards its IArgs verbatim, and
  // helpers/cpu/ismax.cpp treats both as one reduction over the whole array). The sentinel used to fall into
  // the TAD branch below and build a TAD pack over a dimension index of INT_MAX.
  if (dimensions.size() == 0 || (dimensions.size() == 1 && dimensions[0] == sd::DataTypeUtils::max<int>())) {
    /**
     * In case of vector-input for IsMax, it just turns into IndexReduce call + subsequent filler call
     */
    std::vector<LongType> emptyDims;
    auto indexMax = input->applyIndexReduce(indexreduce::IndexMax, &emptyDims);
    auto targetIdx = indexMax->e<LongType>(0);

    dim3 launchDims = getLaunchDims("ismaxFill");
    BUILD_SINGLE_SELECTOR(
        zType, fillIsMaxGeneric,
        (launchDims, stream, output->specialBuffer(),
         const_cast<sd::LongType *>(output->specialShapeInfo()), output->lengthOf(), targetIdx),
        SD_COMMON_TYPES);

    delete indexMax;
  } else {
    LongType* hostYShapeInfo = nullptr;
    LongType* hostTShapeInfo = nullptr;
    LongType* dimension = nullptr;

    // One axis list serves the index reduction AND the output TADs (helpers/cpu/ismax.cpp states the same): the
    // index reduction normalizes its axes (shape::checkDimensions: negative -> +rank, sorted, deduplicated), while
    // tadForDimensions reads a raw {-1} as its all-dimensions sentinel, so a raw copy made dims {-1} one
    // whole-array TAD set against one index per last-axis row and only TAD 0 received its one-hot.
    std::vector<LongType> axes(dimensions);
    shape::checkDimensions(input->rankOf(), &axes);
    LongType dimensionLength = axes.size();

    auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), axes.data(), axes.size());

    // we launch legacy IndexMax op, to get indices of max values along dimension
    auto indexMaxArr = input->applyIndexReduce(indexreduce::IndexMax, &axes);

    dim3 launchDims = getLaunchDims("ismax");
    dimension = (LongType*)manager.replicatePointer(axes.data(), axes.size() * sizeof(LongType));

    // at this point, all IMax indexes are gathered, and we execute filler
    BUILD_SINGLE_SELECTOR(
        zType, fillDimensionalIsMaxGeneric,
        (launchDims, stream, indexMaxArr->specialBuffer(), output->specialBuffer(),
         const_cast<sd::LongType *>(output->specialShapeInfo()),
         const_cast<sd::LongType *>(packZ->specialShapeInfo()),
         dimension, dimensionLength, const_cast<sd::LongType *>(packZ->specialOffsets())),
        SD_COMMON_TYPES);

    delete indexMaxArr;
  }
}

void ismax(LaunchContext* context, NDArray* input, NDArray* output, const std::vector<LongType>& dimensions) {
  NDArray::prepareSpecialUse({output}, {input});

  // Dispatch on input->dataType() here is harmless for CUDA because the outer template T
  // is not used for writing to output (the fills use zType internally).  Keep consistent
  // with the CPU helper by dispatching on output->dataType() so both paths match.
  BUILD_SINGLE_SELECTOR(output->dataType(), ismax_, (context, input, output, dimensions), SD_COMMON_TYPES);

  NDArray::registerSpecialUse({output}, {input});
}

BUILD_SINGLE_TEMPLATE( void ismax_,
                      (sd::LaunchContext * context, NDArray* input, NDArray* output,
                       const std::vector<sd::LongType>& dimensions),
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
