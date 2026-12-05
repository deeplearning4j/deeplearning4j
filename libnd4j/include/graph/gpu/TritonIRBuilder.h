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

#ifndef LIBND4J_TRITON_IR_BUILDER_H
#define LIBND4J_TRITON_IR_BUILDER_H

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonIRBuilder_types.h>
#include <system/common.h>

#include <mlir/IR/MLIRContext.h>

namespace sd {
namespace graph {

/**
 * The Triton lane's MLIR context factory. Kernel modules are opened, filled
 * and closed only through the lane's section-5 interface
 * (TritonKernelExprLane.cpp), driven by the central dispatcher
 * (kernelspec/RowDispatch.h); this class owns no op table, no category
 * router and no emitter.
 */
class TritonIRBuilder {
 public:
  // A fresh MLIRContext with the Triton dialect and its dependent dialects
  // loaded. Creation is serialized (MLIR's dialect registry is not safe for
  // concurrent context creation from parallel compile workers). The caller
  // owns the context (TritonIRModule::mlirContext).
  static mlir::MLIRContext* createMlirContext();
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON

#endif  // LIBND4J_TRITON_IR_BUILDER_H
