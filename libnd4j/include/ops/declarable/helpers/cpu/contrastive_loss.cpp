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
#include <system/type_boilerplate.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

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

    auto rows = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i++) {
            for (sd::LongType j = 0; j < batch; j++) {
                AccT dot = static_cast<AccT>(0);
                for (sd::LongType k = 0; k < embedDim; k++) {
                    dot += static_cast<AccT>(image[i * imageStrideRow + k * imageStrideCol]) *
                           static_cast<AccT>(text[j * textStrideRow + k * textStrideCol]);
                }
                simBuf[i * batch + j] = dot * temp;
            }
        }
    };
    samediff::Threads::parallel_tad(rows, 0, batch);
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

    // CE along rows (image-to-text): for each row, target = diagonal index
    for (sd::LongType i = 0; i < batch; i++) {
        std::vector<AccT> rowData(batch);
        for (sd::LongType j = 0; j < batch; j++) {
            rowData[j] = logits[i * batch + j];
        }
        rowSoftmax<AccT>(rowData.data(), batch);
        const AccT prob = std::max(rowData[i], minProb);
        totalLoss += -sd::math::sd_log<AccT, AccT>(prob);
    }

    // CE along columns (text-to-image): for each col, target = diagonal index
    for (sd::LongType j = 0; j < batch; j++) {
        std::vector<AccT> colData(batch);
        for (sd::LongType i = 0; i < batch; i++) {
            colData[i] = logits[i * batch + j];
        }
        rowSoftmax<AccT>(colData.data(), batch);
        const AccT prob = std::max(colData[j], minProb);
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
        std::vector<AccT> rowData(batch);
        for (sd::LongType j = 0; j < batch; j++) {
            rowData[j] = logits[i * batch + j];
        }
        rowSoftmax<AccT>(rowData.data(), batch);
        for (sd::LongType j = 0; j < batch; j++) {
            rowSoftmaxMat[i * batch + j] = rowData[j];
        }
    }

    for (sd::LongType j = 0; j < batch; j++) {
        std::vector<AccT> colData(batch);
        for (sd::LongType i = 0; i < batch; i++) {
            colData[i] = logits[i * batch + j];
        }
        rowSoftmax<AccT>(colData.data(), batch);
        for (sd::LongType i = 0; i < batch; i++) {
            colSoftmaxMat[i * batch + j] = colData[i];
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

    // dL/dImage = dL/dLogits @ textEmbeddings, scaled by temperature
    auto imageRows = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i++) {
            for (sd::LongType k = 0; k < embedDim; k++) {
                AccT grad = static_cast<AccT>(0);
                for (sd::LongType j = 0; j < batch; j++) {
                    grad += dLdLogits[i * batch + j] * static_cast<AccT>(text[j * textStrideRow + k * textStrideCol]);
                }
                dLdImage->p(i, k, static_cast<double>(grad * temp));
            }
        }
    };
    samediff::Threads::parallel_tad(imageRows, 0, batch);

    // dL/dText = dL/dLogits^T @ imageEmbeddings, scaled by temperature
    auto textRows = PRAGMA_THREADS_FOR {
        for (auto j = start; j < stop; j++) {
            for (sd::LongType k = 0; k < embedDim; k++) {
                AccT grad = static_cast<AccT>(0);
                for (sd::LongType i = 0; i < batch; i++) {
                    grad += dLdLogits[i * batch + j] * static_cast<AccT>(image[i * imageStrideRow + k * imageStrideCol]);
                }
                dLdText->p(j, k, static_cast<double>(grad * temp));
            }
        }
    };
    samediff::Threads::parallel_tad(textRows, 0, batch);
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
