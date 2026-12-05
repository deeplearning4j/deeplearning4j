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
// ADR-0159 item E (2026-10-30): cuDNN's DENSE_RECURRENCE/1 vendor primitives. lstmLayer.cu and
// gru.cu define them; cudnnOps.cu registers them against kernelspec::denseRecurrenceRegionMapping.
// Each reads its operand roles, activations, clip, direction and data layout from
// kernelspec::decodeDenseRecurrenceRegion(call) -- never from INT_ARG/T_ARG/B_ARG or a
// graph::Context -- and its per-sample sequence lengths through the central value-baked gates
// (kernelspec::isValueBakedInput, valueBakedDeviceResidentRejection, valueBakedReplayRejection).
//

#ifndef SD_CUDNN_DENSE_RECURRENCE_PRIMITIVES_H
#define SD_CUDNN_DENSE_RECURRENCE_PRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>

#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {

kernelspec::VendorPrimitive& cudnnLstmLayerPrimitive();
kernelspec::VendorPrimitive& cudnnGruPrimitive();
// static_rnn / dynamic_rnn (DENSE_RECURRENCE/1 ELMAN_RNN; static_dynamic_rnn.cu).
kernelspec::VendorPrimitive& cudnnElmanRnnPrimitive();

// The per-sample sequence lengths (lstmLayer's seqLen, the Elman ops' maxTimeStep) as the host array
// cudnnSetRNNDataDescriptor takes, read without any transfer and only through the central value-baked gates:
// the resolved call must name `seqLenInput` a value-baked input, and the array's host copy must be current
// (kernelspec::hostCurrentValues). Every length must lie in [0, sL]. Empty on success, else the reason
// (`lengths` is then cleared). Defined in lstmLayer.cu.
std::string cudnnRnnHostSeqLengths(const kernelspec::ResolvedProgramCall& call, int seqLenInput, NDArray* seqLen,
                                   int sL, int bS, std::vector<int>& lengths);

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_CUDNN_DENSE_RECURRENCE_PRIMITIVES_H
