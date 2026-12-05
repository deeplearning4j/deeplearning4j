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
// Shared OneDNN eltwise admission helper.
//
// The per-op eltwise wrappers this header used to stamp (DEFINE_MKLDNN_ELTWISE_FWD,
// DEFINE_MKLDNN_LEGACY_ELTWISE_FWD, DEFINE_MKLDNN_ELTWISE_FWD_BODY, DEFINE_MKLDNN_ELTWISE_BP) and their
// workers eltwiseFwdMKLDNN / eltwiseBpMKLDNN are deleted: every op they served is an
// OneDnnEltwisePrimitive row (onednnOps.cpp / onednnPrimitives.cpp, ADR-0159 Section 5), and the
// macros had zero invocations left.
//

#ifndef LIBND4J_MKLDNN_ELTWISE_H
#define LIBND4J_MKLDNN_ELTWISE_H

#include "mkldnnUtils.h"

#include <system/BackendNamespace.h>

namespace sd {
SD_BACKEND_ROOT_INLINE_NAMESPACE_BEGIN
namespace onednnUtils {

/**
 * True if OneDNN eltwise can run this dtype on the current CPU ISA under `check`, the oneDNN
 * data-type check the caller's eltwise primitive runs (kernelspec::oneDnnIsaComputes; eltwise
 * forward and backward both run DATA_TYPE, ref_eltwise.hpp:54 / :137). Element storage comes from
 * onednnUtils::storageType (mkldnnUtils.h), operand admission from
 * onednnUtils::operandRejection.
 */
bool isSupportedEltwiseType(sd::DataType dt, kernelspec::OneDnnTypeCheck check);

}  // namespace onednnUtils
SD_BACKEND_ROOT_INLINE_NAMESPACE_END
}  // namespace sd

#endif  // LIBND4J_MKLDNN_ELTWISE_H
