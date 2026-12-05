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
#ifndef LIBND4J_HELPERS_ATTENTION_FORWARD_ROUTE_H
#define LIBND4J_HELPERS_ATTENTION_FORWARD_ROUTE_H

// The program FlashAttentionHelper's forward runs for one call. This is native's decision, stated once: native
// (FlashAttentionHelper.cpp forward3D) branches on it, and the whole-tensor attention composition
// (kernelspec::attention_family::attentionWholeForwardRoute, AttentionWholeTemplates.h) reads the same function, so the
// composition's P@V form follows the path native takes and cannot drift from it.
//
// FlashAttentionHelper::forward / forwardTiled send a rank-3 query to forward3D and a rank-4 query to forward4D;
// forward3D then takes this route. forward4D's own choice between its host row kernel and its workspace (and its
// device kernels) is not routed here.
//
// Header-only and free of every native type, so an include-closed lowering library reads it as well (it is listed in
// the Vulkan / Level Zero SD_LOWERING_FILES).

#include <cstdint>

namespace sd {
namespace kernelspec {

enum class AttentionForwardRoute : uint8_t {
  // forward4D: a rank-4 query, or a rank-3 in-place KV call (current K/V window + cache position), which forward3D
  // runs through forward4D on [batch, seq, 1, dim] views.
  FORWARD4D,
  // forward3D on a CUDA build: fusedAttentionCuda, or MmulHelper Q K^T + fusedCausalMaskSoftmaxCuda + MmulHelper P V
  // when scores or logits are requested.
  FORWARD3D_DEVICE,
  // forward3D on any other build: MmulHelper Q K^T (scaled) into a work buffer of the query's type, the bias added in
  // that type, cpuMaskedRowSoftmax_ storing each probability (weight * inverse mass) back into it, then
  // MmulHelper P V into a buffer of the query's type.
  FORWARD3D_HOST_WORKSPACE,
};

// The route for a call with a query of `queryRank`, an in-place KV window (`inPlaceKv`), on a CUDA build or not.
inline AttentionForwardRoute attentionForwardRoute(int queryRank, bool inPlaceKv, bool cudaBuild) {
  if (queryRank != 3 || inPlaceKv) return AttentionForwardRoute::FORWARD4D;
  return cudaBuild ? AttentionForwardRoute::FORWARD3D_DEVICE : AttentionForwardRoute::FORWARD3D_HOST_WORKSPACE;
}

inline const char* attentionForwardRouteName(AttentionForwardRoute route) {
  switch (route) {
    case AttentionForwardRoute::FORWARD4D:
      return "FORWARD4D";
    case AttentionForwardRoute::FORWARD3D_DEVICE:
      return "FORWARD3D_DEVICE";
    case AttentionForwardRoute::FORWARD3D_HOST_WORKSPACE:
      return "FORWARD3D_HOST_WORKSPACE";
  }
  return "UNKNOWN_ATTENTION_FORWARD_ROUTE";
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_HELPERS_ATTENTION_FORWARD_ROUTE_H
