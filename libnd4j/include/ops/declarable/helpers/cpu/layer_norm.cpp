/* ******************************************************************************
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
#if NOT_EXCLUDED(OP_layer_norm) || NOT_EXCLUDED(OP_fused_layer_norm)
#include <vector>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/Threads.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/layer_norm.h>

namespace sd {
namespace ops {
namespace helpers {

// Rows are logical C-order leading coordinates, not row * strideAt(-2).
// Buffer pointers already include the view base offset.
static LongType layerNormRowOffset(LongType row, const LongType* info) {
  const int leadingRank = shape::rank(info) - 1;
  LongType coords[SD_MAX_RANK];
  LongType offset;
  INDEX2COORDS(row, leadingRank, shape::shapeOf(info), coords);
  COORDS2INDEX(leadingRank, shape::stride(info), coords, offset);
  return offset;
}

// CPU row math runs in double for every storage dtype, as rms_norm does: the
// row sums are sequential loops, and CPU has no bit-exact replay partner to
// match. Stores round once to the output dtype.
template <typename P>
static void layerNormWidenParam_(NDArray* param, std::vector<double>* values) {
  const P* p = param->bufferAsT<P>();
  const LongType stride = param->strideAt(0);
  for (LongType i = 0; i < param->lengthOf(); ++i) (*values)[i] = static_cast<double>(p[i * stride]);
}

static std::vector<double> layerNormWidenParam(NDArray* param) {
  std::vector<double> values(param->lengthOf());
  BUILD_SINGLE_SELECTOR(param->dataType(), layerNormWidenParam_, (param, &values), SD_FLOAT_TYPES);
  return values;
}

static void checkLayerNormParam(NDArray* param, LongType rowLen, const char* message) {
  if (param == nullptr) return;
  if (!param->isR() || param->rankOf() != 1 || param->lengthOf() != rowLen) THROW_EXCEPTION(message);
}

// Mean and invStd of one row, two-pass (centered variance).
template <typename T>
static void layerNormRowStats(const T* x, LongType xs, LongType rowLen, double epsilon, double* mean,
                              double* invStd) {
  double sum = 0;
  for (LongType i = 0; i < rowLen; ++i) sum += static_cast<double>(x[i * xs]);
  const double m = sum / static_cast<double>(rowLen);
  double var = 0;
  for (LongType i = 0; i < rowLen; ++i) {
    const double d = static_cast<double>(x[i * xs]) - m;
    var += d * d;
  }
  *mean = m;
  *invStd = 1.0 / math::sd_sqrt<double, double>(var / static_cast<double>(rowLen) + epsilon);
}

template <typename T>
static void layerNorm_(NDArray* input, const std::vector<double>& gain, const std::vector<double>* bias,
                       NDArray* output, double epsilon) {
  const LongType rowLen = input->sizeAt(-1);
  const LongType numRows = input->lengthOf() / rowLen;
  const LongType xs = input->strideAt(-1), zs = output->strideAt(-1);
  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  const double* g = gain.data();
  const double* b = bias != nullptr ? bias->data() : nullptr;
  auto func = PRAGMA_THREADS_FOR {
    for (LongType row = start; row < stop; row += increment) {
      const T* xRow = x + layerNormRowOffset(row, input->shapeInfo());
      T* zRow = z + layerNormRowOffset(row, output->shapeInfo());
      double mean, invStd;
      layerNormRowStats(xRow, xs, rowLen, epsilon, &mean, &invStd);
      // Element i is read before it is written, so output may alias input.
      for (LongType i = 0; i < rowLen; ++i) {
        const double normalized = (static_cast<double>(xRow[i * xs]) - mean) * invStd * g[i];
        zRow[i * zs] = static_cast<T>(b != nullptr ? normalized + b[i] : normalized);
      }
    }
  };
  samediff::Threads::parallel_tad(func, 0, numRows);
}

void layerNorm(NDArray* input, NDArray* gain, NDArray* bias, NDArray* output, const std::vector<LongType>& axis,
               double epsilon, LaunchContext* context) {
  const int rank = input->rankOf();
  if (axis.size() != 1 || axis[0] != rank - 1) {
    THROW_EXCEPTION("layerNorm: only trailing-axis normalization is supported");
  }
  if (output->dataType() != input->dataType() || !output->isSameShape(input)) {
    THROW_EXCEPTION("layerNorm: output must match the input's shape and dtype");
  }
  const LongType rowLen = rank > 0 ? input->sizeAt(-1) : 0;
  checkLayerNormParam(gain, rowLen, "layerNorm: gain must be a floating rank-1 array of the trailing length");
  checkLayerNormParam(bias, rowLen, "layerNorm: bias must be a floating rank-1 array of the trailing length");
  if (input->isEmpty()) return;

  NDArray::preparePrimaryUse({output}, {input, gain, bias});
  const std::vector<double> gainValues = layerNormWidenParam(gain);
  std::vector<double> biasValues;
  if (bias != nullptr) biasValues = layerNormWidenParam(bias);
  BUILD_SINGLE_SELECTOR(input->dataType(), layerNorm_,
                        (input, gainValues, bias != nullptr ? &biasValues : nullptr, output, epsilon),
                        SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output}, {input, gain, bias});
}

template <typename T>
static void layerNormBackward_(NDArray* input, const std::vector<double>& gain, NDArray* gradOut,
                               NDArray* gradInput, double* gainSum, double* biasSum, double epsilon) {
  const LongType rowLen = input->sizeAt(-1);
  const LongType numRows = input->lengthOf() / rowLen;
  const LongType xs = input->strideAt(-1), dys = gradOut->strideAt(-1), dxs = gradInput->strideAt(-1);
  const T* x = input->bufferAsT<T>();
  const T* dy = gradOut->bufferAsT<T>();
  T* dx = gradInput->bufferAsT<T>();
  const double* g = gain.data();

  // Row statistics and row offsets, shared by both gradient passes.
  std::vector<double> stats(2 * numRows);
  std::vector<LongType> xOffsets(numRows), dyOffsets(numRows);
  auto statsFunc = PRAGMA_THREADS_FOR {
    for (LongType row = start; row < stop; row += increment) {
      xOffsets[row] = layerNormRowOffset(row, input->shapeInfo());
      dyOffsets[row] = layerNormRowOffset(row, gradOut->shapeInfo());
      layerNormRowStats(x + xOffsets[row], xs, rowLen, epsilon, &stats[2 * row], &stats[2 * row + 1]);
    }
  };
  samediff::Threads::parallel_tad(statsFunc, 0, numRows);

  // Parameter gradients: each column is owned by one thread and summed over
  // rows in order, so the result does not depend on the thread split.
  auto columnFunc = PRAGMA_THREADS_FOR {
    for (LongType col = start; col < stop; col += increment) {
      gainSum[col] = 0;
      if (biasSum != nullptr) biasSum[col] = 0;
    }
    for (LongType row = 0; row < numRows; ++row) {
      const T* xRow = x + xOffsets[row];
      const T* dyRow = dy + dyOffsets[row];
      const double mean = stats[2 * row], invStd = stats[2 * row + 1];
      for (LongType col = start; col < stop; col += increment) {
        const double d = static_cast<double>(dyRow[col * dys]);
        gainSum[col] += d * (static_cast<double>(xRow[col * xs]) - mean) * invStd;
        if (biasSum != nullptr) biasSum[col] += d;
      }
    }
  };
  samediff::Threads::parallel_for(columnFunc, 0, rowLen);

  // dx runs after every read of input and gradOut above and reads each row
  // fully before writing it.
  auto inputGradFunc = PRAGMA_THREADS_FOR {
    for (LongType row = start; row < stop; row += increment) {
      const T* xRow = x + xOffsets[row];
      const T* dyRow = dy + dyOffsets[row];
      T* dxRow = dx + layerNormRowOffset(row, gradInput->shapeInfo());
      const double mean = stats[2 * row], invStd = stats[2 * row + 1];
      double sumA = 0, sumAX = 0;
      for (LongType i = 0; i < rowLen; ++i) {
        const double a = static_cast<double>(dyRow[i * dys]) * g[i];
        sumA += a;
        sumAX += a * (static_cast<double>(xRow[i * xs]) - mean) * invStd;
      }
      const double meanA = sumA / static_cast<double>(rowLen);
      const double meanAX = sumAX / static_cast<double>(rowLen);
      for (LongType i = 0; i < rowLen; ++i) {
        const double a = static_cast<double>(dyRow[i * dys]) * g[i];
        const double xhat = (static_cast<double>(xRow[i * xs]) - mean) * invStd;
        dxRow[i * dxs] = static_cast<T>(invStd * (a - meanA - xhat * meanAX));
      }
    }
  };
  samediff::Threads::parallel_tad(inputGradFunc, 0, numRows);
}

void layerNormBackward(NDArray* input, NDArray* gain, NDArray* gradOut, NDArray* gradInput, NDArray* gradGain,
                       NDArray* gradBias, double epsilon, LaunchContext* context) {
  const int rank = input->rankOf();
  if (rank < 1) THROW_EXCEPTION("layerNormBackward: input must have rank >= 1");
  if (gradOut->dataType() != input->dataType() || !gradOut->isSameShape(input) ||
      gradInput->dataType() != input->dataType() || !gradInput->isSameShape(input)) {
    THROW_EXCEPTION("layerNormBackward: gradOut and gradInput must match the input's shape and dtype");
  }
  const LongType rowLen = input->sizeAt(-1);
  checkLayerNormParam(gain, rowLen, "layerNormBackward: gain must be a floating rank-1 array of the trailing length");
  checkLayerNormParam(gradGain, rowLen,
                      "layerNormBackward: gradGain must be a floating rank-1 array of the trailing length");
  checkLayerNormParam(gradBias, rowLen,
                      "layerNormBackward: gradBias must be a floating rank-1 array of the trailing length");
  if (input->isEmpty()) {
    // No rows contribute to the parameter gradients.
    if (!gradGain->isEmpty()) gradGain->nullify();
    if (gradBias != nullptr && !gradBias->isEmpty()) gradBias->nullify();
    return;
  }

  std::vector<LongType> sumShape = {rowLen};
  NDArray gainSum('c', sumShape, DataType::DOUBLE, context);
  NDArray biasSum('c', sumShape, DataType::DOUBLE, context);
  NDArray::preparePrimaryUse({gradInput, &gainSum, &biasSum}, {input, gain, gradOut});
  const std::vector<double> gainValues = layerNormWidenParam(gain);
  BUILD_SINGLE_SELECTOR(input->dataType(), layerNormBackward_,
                        (input, gainValues, gradOut, gradInput, gainSum.bufferAsT<double>(),
                         gradBias != nullptr ? biasSum.bufferAsT<double>() : nullptr, epsilon),
                        SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({gradInput, &gainSum, &biasSum}, {input, gain, gradOut});

  // Typed stores into the caller's gradient dtypes and views.
  gradGain->assign(&gainSum);
  if (gradBias != nullptr) gradBias->assign(&biasSum);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
