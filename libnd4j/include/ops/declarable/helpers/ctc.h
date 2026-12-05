/*******************************************************************************
 * Copyright (c) 2021 Deeplearning4j Contributors
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 *******************************************************************************/

//
// @author AbdelRauf
//

#ifndef LIBND4J_HELPERS_CTCLOSS_H
#define LIBND4J_HELPERS_CTCLOSS_H
#include <array/DataTypeUtils.h>
#include <graph/Context.h>
#include <graph/kernelspec/CtcContract.h>
#include <math/platformmath.h>
#include <ops/declarable/helpers/helpers.h>

#include <type_traits>
namespace sd {
namespace ops {
namespace helpers {

// ctc_loss_'s dispatch is monomorphic in one IndexType (BUILD_DOUBLE_SELECTOR below): targetLabels,
// logitsLengths and targetLabelLengths each carry their own ALL_INDICES dtype at the op boundary, but
// the templated kernel body needs exactly one. The shared dispatch type is the widest of the three -
// by element size, never by argument position - so unifying them before the call always widens,
// never narrows, any of the three inputs.
SD_INLINE DataType ctcWidestIndexType(DataType targetLabelsType, DataType logitsLengthsType,
                                      DataType targetLabelLengthsType) {
  DataType widest = targetLabelsType;
  if (DataTypeUtils::sizeOfElement(logitsLengthsType) > DataTypeUtils::sizeOfElement(widest))
    widest = logitsLengthsType;
  if (DataTypeUtils::sizeOfElement(targetLabelLengthsType) > DataTypeUtils::sizeOfElement(widest))
    widest = targetLabelLengthsType;
  return widest;
}


// log(0) = -infinity, the CTC forward/backward recursion's "no path reaches this state" log-
// probability identity -- a genuine mathematical identity, not a masking sentinel, so
// float16/bfloat16 get true -infinity too. The CTC region's own (kernelspec/CtcContract.h).
template <typename T>
SD_INLINE T negative_infinity() {
  return kernelspec::ctcNegativeInfinity<T>();
}

// choose ptr[index*element_stride]
template <bool HasStride, typename Type>
typename std::enable_if<HasStride == true, Type &>::type element(Type *ptr, int index, int element_stride) {
  return ptr[index * element_stride];
}

// choose ptr[index] assuming element_stride is 1
template <bool HasStride, typename Type>
typename std::enable_if<HasStride == false, Type &>::type element(Type *ptr, int index, int element_stride) {
  return ptr[index];
}

// The one log-sum-exp (kernelspec/CtcContract.h), shared with the CUDA kernels and every vendor.
template <typename T>
SD_INLINE T log_sum_exp(T x1, T x2) {
  return kernelspec::ctcLogSumExp<T>(x1, x2);
}

template <typename T>
SD_INLINE T log_sum_exp(T arg1, T arg2, T arg3) {
  return kernelspec::ctcLogSumExp3<T>(arg1, arg2, arg3);
}

template <bool HasElementStride, typename Type, typename IndexType>
Type softmax_normalization_term(const Type *log_p, const uint64_t len_c, const uint64_t element_stride) {
  // the running maximum starts at -infinity (it was read uninitialized)
  Type max_p = negative_infinity<Type>();
  for (uint64_t c = 0; c < len_c; ++c) {
    max_p = std::max(max_p, element<HasElementStride>(log_p, c, element_stride));
  }
  // Get normalization term of softmax: log(sum(exp(logit[j]-max_p))).
  Type logsumexp = Type(0.0);
  for (uint64_t c = 0; c < len_c; ++c) {
    logsumexp += math::p_exp(element<HasElementStride>(log_p, c, element_stride) - max_p);
  }
  logsumexp = math::p_log(logsumexp);
  return max_p + logsumexp;
}

/**
 * @brief Implementation of CTC loss function
 *  References:
    Connectionist Temporal Classification - Labeling Unsegmented Sequence Data
    with Recurrent Neural Networks:
    [Graves et al., 2006](https://dl.acm.org/citation.cfm?id=1143891)
    ([pdf](http://www.cs.toronto.edu/~graves/icml_2006.pdf))
 *
 * @param block Context
 * @param logits NDArray {BATCH_LEN, MAX_FRAME_LEN, CLASS_LEN }. It should include a blank label as well.
 * NOTE: log softmax of rnn output. so we expect softmax normalized
 * @param targetLabels NDArray {BATCH_LEN, MAX_TARGET_LEN}
 * @param logitsLengths NDArray {BATCH_LEN} Length of input sequence in logits
 * @param targetLabelLengths NDArray {BATCH_LEN} Length of label sequence in labels
 * @param logLosses NDArray {BATCH_LEN} or EMPTY. if empty it will be skipped. negative log probabilities of loss
 * @param gradients NDArray {BATCH_LEN, MAX_FRAME_LEN, CLASS_LEN } or EMPTY. gradients
 * @param blankIndex index of the blank label in logits, as the op's 64-bit integer argument: the helper applies the
 *        CTC region's one blank rule (kernelspec::normalizeCtcBlankIndex) to it before any narrowing
 */
SD_LIB_HIDDEN void ctcLoss(sd::graph::Context &block, NDArray&logitsInput, NDArray&targetLabels,
                           NDArray&logitsLengths, NDArray&targetLabelLengths, NDArray &logLosses,
                           NDArray &gradients, sd::LongType blankIndex);

/**
 * @brief Implementation of CTC beam search
 *
 * @param logit NDArray {BATCH_LEN, MAX_FRAME_LEN, CLASS_LEN }. log probabilities. It should include a blank label as
 * well.
 * @param sequence_length NDArray {BATCH_LEN} length of frames. type integer
 * @param result_sequences NDArray {BATCH_LEN, NBEST, MAX_FRAME_LEN} result sequences.
 *  NOTE: result_sequences NdArray should be c order and have ews == 1. type integer.
 * @param result_probs NDArray {BATCH_LEN, NBEST} negative log probabilities for each sequence.
 *  NOTE: result_probs NdArray should be c order and have ews == 1
 * @param result_sequences_length NDArray {BATCH_LEN, NBEST} the length of each sequence in result_sequences.
 *  NOTE: result_sequences_length NdArray should be c order and have ews == 1
 * @param blank_index the index of the blank label in logits
 * @param beam_width  the width of the beam search.
 * @param nbest_len the number of top best results that should be returned.  if it is greather than beam_width it will
 * be defaulted to beam_width size.
 * @param normalize_logits when its true it will normalize logits. by default it is assumed logit contains already
 * normalized log-probabilities NOTE: maximum value of integer type  should be >= CLASS_LEN to make sense. And also user
 * should consider frame lengthes as well.
 */
SD_LIB_HIDDEN void beamSearch(NDArray&logit, NDArray&sequence_length, NDArray &result_sequences,
                              NDArray &result_probs, NDArray &result_sequences_length, sd::LongType blank_index, int beam_width,
                              int nbest_len, bool normalize_logits);
}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
