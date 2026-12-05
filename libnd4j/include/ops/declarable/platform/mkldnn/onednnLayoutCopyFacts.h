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

#ifndef LIBND4J_ONEDNN_LAYOUT_COPY_FACTS_H
#define LIBND4J_ONEDNN_LAYOUT_COPY_FACTS_H

#include <string>

// The measured copy facts of the oneDNN LAYOUT/1 primitive (onednnLayoutPrimitives.cpp), kept in a header of its
// own so the KernelSpec inventory (KernelSpecConsistency.cpp) can print them without including the delegation
// headers. A layout copy moves elements and computes nothing, so its only correct result is the same bits.
namespace sd {
namespace ops {
namespace platforms {

// One line per (form, storage type, description), measured once per process:
//   ONEDNN_LAYOUT_COPY form=<form> type=<TYPE> carrier=<0|1> exact=<0|1|NA> steps=<steps> first=<first>
// carrier=0 describes each operand at its own oneDNN element (exact=NA where the storage table names none);
// carrier=1 describes it as its bytes (u8 with one innermost axis of extent sizeof(element)). steps lists every
// oneDNN primitive the copy ran as <step>:<impl_info_str>[<src dims/strides/type>-><dst dims/strides/type>],
// ';'-separated; first is the first element whose bits changed (elementN:0x<in>->0x<out>), threw:<what>, or none.
std::string oneDnnLayoutCopyFactsReport();

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ONEDNN_LAYOUT_COPY_FACTS_H
