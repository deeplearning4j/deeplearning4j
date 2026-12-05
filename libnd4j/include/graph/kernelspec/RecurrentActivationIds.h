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

#ifndef LIBND4J_KERNELSPEC_RECURRENTACTIVATIONIDS_H
#define LIBND4J_KERNELSPEC_RECURRENTACTIVATIONIDS_H

// The recurrent activation ids, kept free of every other header so the native
// recurrent ops (generic/nn/recurrent) and the central decoders
// (RecurrentLayerContract.h) share one numbering and one tArg-counting rule.
namespace sd {
namespace kernelspec {

// The shared ONNX recurrent activation ids lstmLayer's and gru's iArgs carry, numbered exactly as native's
// applyActivation (helpers/impl/lstmLayer.cpp) switches on them. Contract fields hold the raw int (it is the
// frozen argument); compare against recurrentActivationId(...) rather than a literal.
enum class RecurrentActivationId : int {
  TANH = 0,
  RELU = 1,
  SIGMOID = 2,
  AFFINE = 3,
  LEAKY_RELU = 4,
  THRESHOLDED_RELU = 5,
  SCALED_TANH = 6,
  HARD_SIGMOID = 7,
  ELU = 8,
  SOFTSIGN = 9,
  SOFTPLUS = 10
};
constexpr int recurrentActivationId(RecurrentActivationId id) { return static_cast<int>(id); }

// Whether activation `id` reads an alpha / a beta tArg (native applyActivation's parameterized cases).
// The one rule lstmLayer, lstmLayerCell and their decoders count tArgs by.
constexpr bool recurrentActivationReadsAlpha(int id) {
  return id == recurrentActivationId(RecurrentActivationId::AFFINE) ||
         id == recurrentActivationId(RecurrentActivationId::LEAKY_RELU) ||
         id == recurrentActivationId(RecurrentActivationId::THRESHOLDED_RELU) ||
         id == recurrentActivationId(RecurrentActivationId::SCALED_TANH) ||
         id == recurrentActivationId(RecurrentActivationId::ELU);
}
constexpr bool recurrentActivationReadsBeta(int id) {
  return id == recurrentActivationId(RecurrentActivationId::AFFINE) ||
         id == recurrentActivationId(RecurrentActivationId::SCALED_TANH);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RECURRENTACTIVATIONIDS_H
