/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <ops/declarable/helpers/contrastive_loss.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
void runContrastiveRows_(sd::LongType rows, sd::LongType rowWork, Fn&& fn) {
  if (rows <= 0) return;
  if (rows == 1 || rows * rowWork <= 16384) {
    fn(0, rows);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const sd::LongType minRowChunk = std::max<sd::LongType>(1, 8192 / std::max<sd::LongType>(1, rowWork));
  const sd::LongType byChunk = std::max<sd::LongType>(1, (rows + minRowChunk - 1) / minRowChunk);
  const int workers = static_cast<int>(std::min<sd::LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, rows);
    return;
  }
  struct Ctx {
    sd::LongType rows;
    int workers;
    Fn* fn;
  };
  Ctx ctx{rows, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const sd::LongType s = (static_cast<sd::LongType>(tid) * c->rows) / c->workers;
    const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->rows) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (sd::LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}
}  // namespace

// The embeddings are read in their own storage T. The similarity matrix, the softmaxes, the losses and the
// gradients run in the DOUBLE_OR_FLOAT32 accumulator over T (kernelspec/AccumulatorPolicyTypes.h) -- the
// accumulator cuda/contrastive_loss.cu and cuda/contrastive_loss_bp.cu take -- and the results are rounded to
// their arrays once.

// Helper: compute softmax of a vector in-place (row of logits matrix)
template <typename AccT>
static void rowSoftmax(AccT* data, sd::LongType len) {
    AccT maxVal = data[0];
    for (sd::LongType i = 1; i < len; i++) {
        if (data[i] > maxVal) maxVal = data[i];
    }
    AccT sum = static_cast<AccT>(0);
    for (sd::LongType i = 0; i < len; i++) {
        data[i] = sd::math::sd_exp<AccT, AccT>(data[i] - maxVal);
        sum += data[i];
    }
    for (sd::LongType i = 0; i < len; i++) {
        data[i] /= sum;
    }
}

// sim[i * batch + j] = dot(image[i], text[j]) * temperature
template <typename T, typename AccT>
static void similarityMatrix(NDArray* imageEmbeddings, NDArray* textEmbeddings, double temperature,
                             std::vector<AccT>* sim) {
    const sd::LongType batch = imageEmbeddings->sizeAt(0);
    const sd::LongType embedDim = imageEmbeddings->sizeAt(1);
    const T* image = imageEmbeddings->bufferAsT<T>();
    const T* text = textEmbeddings->bufferAsT<T>();
    const sd::LongType imageStrideRow = imageEmbeddings->strideAt(0), imageStrideCol = imageEmbeddings->strideAt(1);
    const sd::LongType textStrideRow = textEmbeddings->strideAt(0), textStrideCol = textEmbeddings->strideAt(1);
    const AccT temp = static_cast<AccT>(temperature);
    AccT* simBuf = sim->data();

    const bool unitCol = (imageStrideCol == 1 && textStrideCol == 1);
    runContrastiveRows_(batch, batch * embedDim, [&](sd::LongType i0, sd::LongType i1) {
        if (unitCol) {
            for (sd::LongType i = i0; i < i1; ++i) {
                const T* imgRow = image + i * imageStrideRow;
                AccT* simRow = simBuf + i * batch;
                for (sd::LongType j = 0; j < batch; ++j) {
                    const T* txtRow = text + j * textStrideRow;
                    AccT dot = static_cast<AccT>(0);
                    for (sd::LongType k = 0; k < embedDim; ++k) {
                        dot += static_cast<AccT>(imgRow[k]) * static_cast<AccT>(txtRow[k]);
                    }
                    simRow[j] = dot * temp;
                }
            }
        } else {
            for (sd::LongType i = i0; i < i1; ++i) {
                const T* imgRow = image + i * imageStrideRow;
                AccT* simRow = simBuf + i * batch;
                for (sd::LongType j = 0; j < batch; ++j) {
                    const T* txtRow = text + j * textStrideRow;
                    AccT dot = static_cast<AccT>(0);
                    for (sd::LongType k = 0; k < embedDim; ++k) {
                        dot += static_cast<AccT>(imgRow[k * imageStrideCol]) *
                               static_cast<AccT>(txtRow[k * textStrideCol]);
                    }
                    simRow[j] = dot * temp;
                }
            }
        }
    });
}

template <typename T>
static void contrastiveLossCpu_(NDArray* imageEmbeddings, NDArray* textEmbeddings, NDArray* output,
                                double temperature) {
    using AccT = kernelspec::DoubleOrFloat32AccT<T>;
    const sd::LongType batch = imageEmbeddings->sizeAt(0);

    // Similarity matrix: logits = image @ text^T, scaled by temperature
    std::vector<AccT> logits(static_cast<size_t>(batch * batch));
    similarityMatrix<T, AccT>(imageEmbeddings, textEmbeddings, temperature, &logits);

    // Compute cross-entropy loss where target for row i and col i is index i
    AccT totalLoss = static_cast<AccT>(0);
    const AccT minProb = static_cast<AccT>(1e-12);
    std::vector<AccT> scratch(static_cast<size_t>(batch));
    AccT* scratchBuf = scratch.data();

    // CE along rows (image-to-text): for each row, target = diagonal index
    for (sd::LongType i = 0; i < batch; i++) {
        std::memcpy(scratchBuf, logits.data() + i * batch, static_cast<size_t>(batch) * sizeof(AccT));
        rowSoftmax<AccT>(scratchBuf, batch);
        const AccT prob = std::max(scratchBuf[i], minProb);
        totalLoss += -sd::math::sd_log<AccT, AccT>(prob);
    }

    // CE along columns (text-to-image): for each col, target = diagonal index
    for (sd::LongType j = 0; j < batch; j++) {
        for (sd::LongType i = 0; i < batch; i++) {
            scratchBuf[i] = logits[i * batch + j];
        }
        rowSoftmax<AccT>(scratchBuf, batch);
        const AccT prob = std::max(scratchBuf[j], minProb);
        totalLoss += -sd::math::sd_log<AccT, AccT>(prob);
    }

    totalLoss /= static_cast<AccT>(2 * batch);
    output->p(0, static_cast<double>(totalLoss));
}

void contrastiveLoss(NDArray* imageEmbeddings, NDArray* textEmbeddings,
                        NDArray* output, double temperature,
                        LaunchContext* context) {
    if (textEmbeddings->dataType() != imageEmbeddings->dataType()) {
        THROW_EXCEPTION("contrastiveLoss (CPU): the image and text embeddings must share one data type");
    }
    BUILD_SINGLE_SELECTOR(imageEmbeddings->dataType(), contrastiveLossCpu_,
                          (imageEmbeddings, textEmbeddings, output, temperature), SD_FLOAT_TYPES);
}

template <typename T>
static void contrastiveLossBpCpu_(NDArray* imageEmbeddings, NDArray* textEmbeddings, NDArray* dLdImage,
                                  NDArray* dLdText, double temperature) {
    using AccT = kernelspec::DoubleOrFloat32AccT<T>;
    const sd::LongType batch = imageEmbeddings->sizeAt(0);
    const sd::LongType embedDim = imageEmbeddings->sizeAt(1);

    // Recompute logits
    std::vector<AccT> logits(static_cast<size_t>(batch * batch));
    similarityMatrix<T, AccT>(imageEmbeddings, textEmbeddings, temperature, &logits);

    // Compute softmax along rows and columns
    std::vector<AccT> rowSoftmaxMat(static_cast<size_t>(batch * batch));
    std::vector<AccT> colSoftmaxMat(static_cast<size_t>(batch * batch));

    for (sd::LongType i = 0; i < batch; i++) {
        AccT* dstRow = rowSoftmaxMat.data() + i * batch;
        std::memcpy(dstRow, logits.data() + i * batch, static_cast<size_t>(batch) * sizeof(AccT));
        rowSoftmax<AccT>(dstRow, batch);
    }

    std::vector<AccT> colData(static_cast<size_t>(batch));
    AccT* colBuf = colData.data();
    for (sd::LongType j = 0; j < batch; j++) {
        for (sd::LongType i = 0; i < batch; i++) {
            colBuf[i] = logits[i * batch + j];
        }
        rowSoftmax<AccT>(colBuf, batch);
        for (sd::LongType i = 0; i < batch; i++) {
            colSoftmaxMat[i * batch + j] = colBuf[i];
        }
    }

    // dL/dlogits combined from row and col CE
    std::vector<AccT> dLdLogits(static_cast<size_t>(batch * batch));
    const AccT scale = static_cast<AccT>(1.0 / (2.0 * static_cast<double>(batch)));

    for (sd::LongType i = 0; i < batch; i++) {
        for (sd::LongType j = 0; j < batch; j++) {
            const AccT target = (i == j) ? static_cast<AccT>(1) : static_cast<AccT>(0);
            dLdLogits[i * batch + j] =
                (rowSoftmaxMat[i * batch + j] - target + colSoftmaxMat[i * batch + j] - target) * scale;
        }
    }

    const T* image = imageEmbeddings->bufferAsT<T>();
    const T* text = textEmbeddings->bufferAsT<T>();
    const sd::LongType imageStrideRow = imageEmbeddings->strideAt(0), imageStrideCol = imageEmbeddings->strideAt(1);
    const sd::LongType textStrideRow = textEmbeddings->strideAt(0), textStrideCol = textEmbeddings->strideAt(1);
    const AccT temp = static_cast<AccT>(temperature);
    const AccT* dLogits = dLdLogits.data();

    const bool imgGradSameDt = (dLdImage->dataType() == imageEmbeddings->dataType());
    T* dImgBuf = imgGradSameDt ? dLdImage->bufferAsT<T>() : nullptr;
    const sd::LongType dImgStrideRow = dLdImage->strideAt(0), dImgStrideCol = dLdImage->strideAt(1);

    // dL/dImage = dL/dLogits @ textEmbeddings, scaled by temperature
    // Loop interchange (j middle, k inner) preserves exact per-(i,k) j=0..batch-1 sum order while streaming text rows contiguously.
    runContrastiveRows_(batch, batch * embedDim, [&](sd::LongType i0, sd::LongType i1) {
        std::vector<AccT> acc(static_cast<size_t>(embedDim));
        AccT* accBuf = acc.data();
        for (sd::LongType i = i0; i < i1; ++i) {
            std::fill(accBuf, accBuf + embedDim, static_cast<AccT>(0));
            const AccT* wRow = dLogits + i * batch;
            if (textStrideCol == 1) {
                for (sd::LongType j = 0; j < batch; ++j) {
                    const AccT w = wRow[j];
                    const T* txtRow = text + j * textStrideRow;
                    for (sd::LongType k = 0; k < embedDim; ++k) {
                        accBuf[k] += w * static_cast<AccT>(txtRow[k]);
                    }
                }
            } else {
                for (sd::LongType j = 0; j < batch; ++j) {
                    const AccT w = wRow[j];
                    const T* txtRow = text + j * textStrideRow;
                    for (sd::LongType k = 0; k < embedDim; ++k) {
                        accBuf[k] += w * static_cast<AccT>(txtRow[k * textStrideCol]);
                    }
                }
            }
            if (imgGradSameDt) {
                T* outRow = dImgBuf + i * dImgStrideRow;
                if (dImgStrideCol == 1) {
                    for (sd::LongType k = 0; k < embedDim; ++k) {
                        outRow[k] = static_cast<T>(static_cast<double>(accBuf[k] * temp));
                    }
                } else {
                    for (sd::LongType k = 0; k < embedDim; ++k) {
                        outRow[k * dImgStrideCol] = static_cast<T>(static_cast<double>(accBuf[k] * temp));
                    }
                }
            } else {
                for (sd::LongType k = 0; k < embedDim; ++k) {
                    dLdImage->p(i, k, static_cast<double>(accBuf[k] * temp));
                }
            }
        }
    });

    const bool txtGradSameDt = (dLdText->dataType() == textEmbeddings->dataType());
    T* dTxtBuf = txtGradSameDt ? dLdText->bufferAsT<T>() : nullptr;
    const sd::LongType dTxtStrideRow = dLdText->strideAt(0), dTxtStrideCol = dLdText->strideAt(1);

    // dL/dText = dL/dLogits^T @ imageEmbeddings, scaled by temperature
    runContrastiveRows_(batch, batch * embedDim, [&](sd::LongType j0, sd::LongType j1) {
        std::vector<AccT> acc(static_cast<size_t>(embedDim));
        AccT* accBuf = acc.data();
        for (sd::LongType j = j0; j < j1; ++j) {
            std::fill(accBuf, accBuf + embedDim, static_cast<AccT>(0));
            if (imageStrideCol == 1) {
                for (sd::LongType i = 0; i < batch; ++i) {
                    const AccT w = dLogits[i * batch + j];
                    const T* imgRow = image + i * imageStrideRow;
                    for (sd::LongType k = 0; k < embedDim; ++k) {
                        accBuf[k] += w * static_cast<AccT>(imgRow[k]);
                    }
                }
            } else {
                for (sd::LongType i = 0; i < batch; ++i) {
                    const AccT w = dLogits[i * batch + j];
                    const T* imgRow = image + i * imageStrideRow;
                    for (sd::LongType k = 0; k < embedDim; ++k) {
                        accBuf[k] += w * static_cast<AccT>(imgRow[k * imageStrideCol]);
                    }
                }
            }
            if (txtGradSameDt) {
                T* outRow = dTxtBuf + j * dTxtStrideRow;
                if (dTxtStrideCol == 1) {
                    for (sd::LongType k = 0; k < embedDim; ++k) {
                        outRow[k] = static_cast<T>(static_cast<double>(accBuf[k] * temp));
                    }
                } else {
                    for (sd::LongType k = 0; k < embedDim; ++k) {
                        outRow[k * dTxtStrideCol] = static_cast<T>(static_cast<double>(accBuf[k] * temp));
                    }
                }
            } else {
                for (sd::LongType k = 0; k < embedDim; ++k) {
                    dLdText->p(j, k, static_cast<double>(accBuf[k] * temp));
                }
            }
        }
    });
}

void contrastiveLossBp(NDArray* imageEmbeddings, NDArray* textEmbeddings,
                          NDArray* dLdImage, NDArray* dLdText,
                          double temperature, LaunchContext* context) {
    if (textEmbeddings->dataType() != imageEmbeddings->dataType()) {
        THROW_EXCEPTION("contrastiveLossBp (CPU): the image and text embeddings must share one data type");
    }
    BUILD_SINGLE_SELECTOR(imageEmbeddings->dataType(), contrastiveLossBpCpu_,
                          (imageEmbeddings, textEmbeddings, dLdImage, dLdText, temperature), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
