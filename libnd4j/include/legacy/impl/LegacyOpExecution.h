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
#ifndef LIBND4J_LEGACY_OP_EXECUTION_H
#define LIBND4J_LEGACY_OP_EXECUTION_H

#include <graph/Context.h>
#include <graph/RandomGenerator.h>
#include <ops/declarable/DeclarableOp.h>
#include <system/common.h>

namespace sd {
namespace ops {

// ADR-0203 §7: an eager legacy (family, opNum) call runs the family's legacy wrapper through
// DeclarableOp::execute, the one execution and admission path every op takes. execLegacyOp (NativeOps.h)
// receives a context the caller built in the plan's legacy-slot argument layout and runs it through the
// body execCustomOp2 runs; no entry point reconstructs arguments from a raw extraParams buffer.

// The wrapper for (legacyOpType, opNum): graph::newLegacySlotOp's, the one a plan slot runs. Built on a
// thread's first call for that tuple and reused by the thread's later calls; a thread's wrappers are
// deleted when it exits. Per thread because a wrapper is not stateless across calls (LegacyScalarOp caches
// the scalar a tArg names) and DSP gives each slot a wrapper of its own. THROWs for a family with no
// wrapper or a negative op number.
SD_LIB_HIDDEN DeclarableOp* legacyOpForExecution(int legacyOpType, int opNum);

// Completes a caller-built context for that wrapper, as graph::setSlotArguments completes a slot's:
//   - a family that reads its dimensions from the axis list (graph::legacyOpReadsAxisFromIArgs) gets its
//     iArgs there;
//   - LEGACY_RANDOM keeps the inputs and the tArg prefix the random-generation wiring names
//     (kernelspec::requireRandomGenerationWiring, the contract every lane's random entry applies) and
//     THROWs without rng;
//   - rng is bound when the wrapper consumes random state for the context's arguments
//     (bindConsumedRandomGenerator), and unbound otherwise.
SD_LIB_HIDDEN void prepareLegacyExecution(int legacyOpType, int opNum, DeclarableOp& op, graph::Context& context,
                                          graph::RandomGenerator* rng);

// Binds rng to context when op's descriptor consumes random state for the context's T/B arguments
// (OpDescriptor::consumesRandomState), and unbinds it otherwise; a null op or rng unbinds. Returns whether
// rng was bound. bindGraphContextRandomGenerator (NativeOps.h) and prepareLegacyExecution share this rule.
SD_LIB_HIDDEN bool bindConsumedRandomGenerator(DeclarableOp* op, graph::Context& context,
                                               graph::RandomGenerator* rng);

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_LEGACY_OP_EXECUTION_H
