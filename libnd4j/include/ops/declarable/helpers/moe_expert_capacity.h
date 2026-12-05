/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Eclipse Deeplearning4j
//
// The per-expert capacity of a mixture-of-experts call: one definition for moe_shared_experts and mixture_of_experts, on
// CPU and CUDA (ADR-0186).
//

#ifndef LIBND4J_HELPERS_MOE_EXPERT_CAPACITY_H
#define LIBND4J_HELPERS_MOE_EXPERT_CAPACITY_H

#include <system/common.h>

#include <cmath>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

/**
 * The per-expert capacity of one call, in assignments: ceil(capacityFactor * tokens * topK / numExperts) -- the share of
 * the call's tokens * topK assignments one expert takes at a capacity factor of 1 -- limited to `tokens`, where
 * tokens = batch * seq_len. An assignment is one (token, expert) pair, and a token selects an expert at most once, so no
 * expert is ever given more than `tokens` of them: a capacity of `tokens` never binds and stands for "unlimited".
 *
 *   - capacityFactor <= 0 (an absent argument reads as 0) is unlimited and returns `tokens`.
 *   - A positive factor yields at least one slot, even where the product underflows to a value below one.
 *   - NaN is rejected: it compares false against every bound, so it would silently read as "unlimited".
 *
 * The product is formed in double from the factor and the integer extents, so the value is the same on every backend.
 *
 * @param op the operation named in the NaN message
 */
SD_INLINE sd::LongType moeExpertCapacity(const char* op, double capacityFactor, sd::LongType tokens, int topK,
                                         int numExperts) {
    if (std::isnan(capacityFactor)) {
        std::string message = std::string(op) + ": capacityFactor must not be NaN";
        THROW_EXCEPTION(message.c_str());
    }
    if (capacityFactor <= 0.0) return tokens;
    const double perExpert = std::ceil(capacityFactor * static_cast<double>(tokens) * static_cast<double>(topK) /
                                       static_cast<double>(numExperts));
    if (!(perExpert < static_cast<double>(tokens))) return tokens;
    return perExpert < 1.0 ? static_cast<sd::LongType>(1) : static_cast<sd::LongType>(perExpert);
}

/**
 * The admission scan of the CPU helpers. Assignment a is token * topK + rank, so ascending assignments are ascending
 * tokens, and `expertOf[a]` is the expert it selected. An expert keeps the first `capacity` assignments it is given:
 * kept[a] is 1 for an assignment its expert still had room for and 0 for one past the capacity. Which assignments stay
 * depends only on the router's selection and the token order, never on a thread schedule. The CUDA capacity kernel
 * (cuda/moe_expert_capacity.cuh) decides the same set in parallel.
 */
SD_INLINE void moeAdmitAssignments(const int* expertOf, sd::LongType assignments, sd::LongType capacity,
                                   int numExperts, std::vector<char>& kept) {
    kept.assign(static_cast<size_t>(assignments), static_cast<char>(0));
    std::vector<sd::LongType> load(static_cast<size_t>(numExperts), 0);
    for (sd::LongType a = 0; a < assignments; a++) {
        sd::LongType& used = load[static_cast<size_t>(expertOf[a])];
        if (used < capacity) {
            kept[static_cast<size_t>(a)] = 1;
            used++;
        }
    }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_MOE_EXPERT_CAPACITY_H
