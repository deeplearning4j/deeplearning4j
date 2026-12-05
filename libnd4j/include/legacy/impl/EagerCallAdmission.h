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
#ifndef LIBND4J_LEGACY_EAGER_CALL_ADMISSION_H
#define LIBND4J_LEGACY_EAGER_CALL_ADMISSION_H

#include <graph/Context.h>
#include <ops/declarable/DeclarableOp.h>

namespace sd {
namespace ops {

// Input admission for an eager execCustomOp2 call whose context carries shapeFunctionOverride.
//
// DeclarableOp::execute skips its VALIDATION phase under the override: the override hands input admission to the
// caller (DeclarableOp.cpp "Phase: VALIDATION"). The native plan is such a caller: it sets the override on its own
// contexts and admits each bound dtype tuple itself (NativeDynamicShapePlan::admitSlotInputs), and it never enters
// execCustomOp2. A context that reaches execCustomOp2 with the override set is a Java eager call
// (DefaultOpExecutioner.initOpContext, VulkanExecutioner) whose outputs Java sized from the shape function alone, and
// this is that caller's admission: the same three validators execute() runs without the override, in the same order.
// A rejection throws validateDataTypes' own "Op: [...]" message. A context without the override is admitted by
// execute() itself, so nothing is checked twice.
inline Status admitEagerOverrideCall(DeclarableOp& op, graph::Context& context) {
  if (!context.shapeFunctionOverride()) return Status::OK;
  Status status = op.validateNonEmptyInput(context);
  if (status == Status::OK) status = op.validateArguments(context);
  if (status == Status::OK) status = op.validateDataTypes(context);
  return status;
}

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_LEGACY_EAGER_CALL_ADMISSION_H
