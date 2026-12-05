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

#ifndef LIBND4J_DISPATCH_NORMCONTRACTSLOT_H
#define LIBND4J_DISPATCH_NORMCONTRACTSLOT_H

#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/NormContract.h>

// The normalization family's eager binding (ADR-0192); the value decode it
// runs, describeNormArguments, is graph/kernelspec/NormContract.h's.
namespace sd {
namespace kernelspec {

// describeNormArguments over an eager invocation (EagerDispatch.h): its bound slot's op
// name and frozen arguments, the rank of its input 0 and, for
// STANDARDIZE_AXES, the values of its wired axes operand. The entry a vendor
// helper uses for an op without a lane program (batchnorm_bp, log_softmax_bp,
// lrn, lrn_bp, l2_normalize, standardize); an op with one reads the same
// values from describeNormContract's NormContract::args.
NormArguments describeEagerNormArguments(const EagerInvocation& call);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_NORMCONTRACTSLOT_H
