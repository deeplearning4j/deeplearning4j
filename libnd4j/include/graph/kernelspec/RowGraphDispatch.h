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

#ifndef LIBND4J_GRAPH_KERNELSPEC_ROW_GRAPH_DISPATCH_H
#define LIBND4J_GRAPH_KERNELSPEC_ROW_GRAPH_DISPATCH_H

#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowGraph.h>

namespace sd {
namespace kernelspec {

// Lowers `graph` against `slot` as row `spec`'s composite program
// through the same describeRowGraph and dispatch tail dispatchSlot
// uses, without requiring `spec` to be a registered catalog row.
RowDispatch dispatchRowGraph(const SlotDescriptor& slot, const KernelSpec& spec, const RowGraph& graph);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNELSPEC_ROW_GRAPH_DISPATCH_H
