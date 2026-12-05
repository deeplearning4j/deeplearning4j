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
//  @author raver119@gmail.com
//
// Host implementation of the dropout family. The contract (RNG indexing, noise-shape mapping, binary
// mask, unscaled output, alpha affine map and the exact gradients) lives in helpers/dropout.h and is
// shared verbatim with helpers/cuda/dropout.cu, so both backends draw the same mask for the same seed.
//
// Every operand is addressed through its own shape/strides from bufferAsT() (already shifted to the
// view base): logical C-order index -> coordinates -> per-operand strided offset. The linear shortcut
// (offset == logical index) is taken only when every operand is PROVEN a gap-free c-run by
// shape::strideDescendingCAscendingF plus c order, and only when no noise shape needs the coordinates.
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/dropout.h>
#include <ops/op_types.h>

#if NOT_EXCLUDED(OP_dropout)
namespace sd {
namespace ops {
namespace helpers {

// offset == logical C-order linear index for every element of this array.
static bool dropoutCLinear(NDArray* array) {
  if (array == nullptr) return true;
  LongType* shapeInfo = array->shapeInfo();
  if (!shape::strideDescendingCAscendingF(shapeInfo)) return false;
  return shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c';
}

template <typename T>
static void dropoutForward_(NDArray* input, NDArray* output, NDArray* mask, const DropoutNoiseShape& noise,
                            const graph::RandomGenerator& baseRng, double keepProb, bool alphaMode, double alpha,
                            double beta, double alphaPrime) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType length = input->lengthOf();
  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  T* m = mask != nullptr ? mask->bufferAsT<T>() : nullptr;

  const int rank = input->rankOf();
  const LongType* shapeOf = input->shapeOf();
  const LongType* xStrides = input->stridesOf();
  const LongType* zStrides = output->stridesOf();
  const LongType* mStrides = mask != nullptr ? mask->stridesOf() : nullptr;
  const bool dense = dropoutCLinear(input) && dropoutCLinear(output) && dropoutCLinear(mask);
  const bool needCoords = !dense || noise.rank != 0;

  const AccT a = static_cast<AccT>(alpha);
  const AccT b = static_cast<AccT>(beta);
  const T dropped = alphaMode ? static_cast<T>(a * static_cast<AccT>(alphaPrime) + b) : static_cast<T>(0);

  auto func = PRAGMA_THREADS_FOR {
    graph::RandomGenerator rng = baseRng;
    LongType coords[SD_MAX_RANK];
    for (auto linear = start; linear < stop; linear++) {
      LongType xOffset = linear, zOffset = linear, mOffset = linear;
      if (needCoords) INDEX2COORDS(linear, rank, shapeOf, coords);
      if (!dense) {
        COORDS2INDEX(rank, xStrides, coords, xOffset);
        COORDS2INDEX(rank, zStrides, coords, zOffset);
        if (m != nullptr) COORDS2INDEX(rank, mStrides, coords, mOffset);
      }
      const bool keep = dropoutKeep(rng, dropoutNoiseIndex(noise, rank, coords, linear), keepProb);
      // read before write: input and output may alias (in-place dropout)
      const T xValue = x[xOffset];
      if (keep)
        z[zOffset] = alphaMode ? static_cast<T>(a * static_cast<AccT>(xValue) + b) : xValue;
      else
        z[zOffset] = dropped;
      if (m != nullptr) m[mOffset] = keep ? static_cast<T>(1) : static_cast<T>(0);
    }
  };

  samediff::Threads::parallel_for(func, 0, length);
}

// gradIn = scale * gradOut * mask (mask == nullptr: scale * gradOut). scale == 1 is exact.
template <typename T>
static void dropoutGrad_(NDArray* gradOut, NDArray* mask, NDArray* gradIn, double scale) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType length = gradIn->lengthOf();
  const T* g = gradOut->bufferAsT<T>();
  const T* m = mask != nullptr ? mask->bufferAsT<T>() : nullptr;
  T* z = gradIn->bufferAsT<T>();

  const int rank = gradIn->rankOf();
  const LongType* shapeOf = gradIn->shapeOf();
  const LongType* gStrides = gradOut->stridesOf();
  const LongType* mStrides = mask != nullptr ? mask->stridesOf() : nullptr;
  const LongType* zStrides = gradIn->stridesOf();
  const bool dense = dropoutCLinear(gradOut) && dropoutCLinear(mask) && dropoutCLinear(gradIn);
  const AccT s = static_cast<AccT>(scale);

  auto func = PRAGMA_THREADS_FOR {
    LongType coords[SD_MAX_RANK];
    for (auto linear = start; linear < stop; linear++) {
      LongType gOffset = linear, mOffset = linear, zOffset = linear;
      if (!dense) {
        INDEX2COORDS(linear, rank, shapeOf, coords);
        COORDS2INDEX(rank, gStrides, coords, gOffset);
        COORDS2INDEX(rank, zStrides, coords, zOffset);
        if (m != nullptr) COORDS2INDEX(rank, mStrides, coords, mOffset);
      }
      AccT value = s * static_cast<AccT>(g[gOffset]);
      if (m != nullptr) value *= static_cast<AccT>(m[mOffset]);
      z[zOffset] = static_cast<T>(value);
    }
  };

  samediff::Threads::parallel_for(func, 0, length);
}

// The stream a call draws (helpers/dropout.h): fixed by a nonzero seed, otherwise the context generator's node.
static graph::RandomGenerator dropoutStream(LongType seed, graph::RandomGenerator& rng) {
  return graph::RandomGenerator(DROPOUT_ROOT_SEED, seed != 0 ? seed : rng.nodeState());
}

void dropOutFunctor(LaunchContext* context, NDArray* input, NDArray* output, NDArray* mask,
                    const DropoutNoiseShape& noise, LongType seed, graph::RandomGenerator& rng, double keepProb) {
  if (input->lengthOf() == 0) return;
  const graph::RandomGenerator stream = dropoutStream(seed, rng);
  NDArray::preparePrimaryUse({output, mask}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), dropoutForward_,
                        (input, output, mask, noise, stream, keepProb, false, 1.0, 0.0, 0.0), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output, mask}, {input});
  if (seed == 0) rng.rewindH(static_cast<uint64_t>(input->lengthOf()));
}

void alphaDropOutFunctor(LaunchContext* context, NDArray* input, NDArray* output, NDArray* mask,
                         const DropoutNoiseShape& noise, LongType seed, graph::RandomGenerator& rng, double keepProb,
                         double alpha, double beta, double alphaPrime) {
  if (input->lengthOf() == 0) return;
  const graph::RandomGenerator stream = dropoutStream(seed, rng);
  NDArray::preparePrimaryUse({output, mask}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), dropoutForward_,
                        (input, output, mask, noise, stream, keepProb, true, alpha, beta, alphaPrime), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output, mask}, {input});
  if (seed == 0) rng.rewindH(static_cast<uint64_t>(input->lengthOf()));
}

void dropOutFunctorBP(LaunchContext* context, NDArray* gradOut, NDArray* mask, NDArray* gradIn) {
  if (gradIn->lengthOf() == 0) return;
  NDArray::preparePrimaryUse({gradIn}, {gradOut, mask});
  BUILD_SINGLE_SELECTOR(gradIn->dataType(), dropoutGrad_, (gradOut, mask, gradIn, 1.0), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({gradIn}, {gradOut, mask});
}

void alphaDropOutFunctorBP(LaunchContext* context, NDArray* gradOut, NDArray* mask, NDArray* gradIn, double alpha) {
  if (gradIn->lengthOf() == 0) return;
  NDArray::preparePrimaryUse({gradIn}, {gradOut, mask});
  BUILD_SINGLE_SELECTOR(gradIn->dataType(), dropoutGrad_, (gradOut, mask, gradIn, alpha), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({gradIn}, {gradOut, mask});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
