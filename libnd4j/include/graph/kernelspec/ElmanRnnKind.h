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

#ifndef LIBND4J_KERNELSPEC_ELMANRNNKIND_H
#define LIBND4J_KERNELSPEC_ELMANRNNKIND_H

#include <cstdint>

// The Elman-cell recurrent op vocabulary (static_rnn, dynamic_rnn), on its own so KernelSpec.h can name a row's
// recurrent-cell kind without pulling in the contract (RecurrentLayerContract.h).
namespace sd {
namespace kernelspec {

// A KernelSpec row that states which Elman-cell op it is (KernelSpec::elmanRnnKind).
enum class ElmanRnnKind : uint8_t { STATIC_RNN = 0, DYNAMIC_RNN = 1 };

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ELMANRNNKIND_H
