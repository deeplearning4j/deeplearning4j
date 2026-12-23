/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

// Split translation unit for FlashAttentionHelper fused GQA decode/prefill instantiations:
// (Q/O = double, KV = double, Bias in SD_FLOAT_TYPES).
#define SD_FLASH_ATTENTION_GQA_TU
#include "FlashAttentionHelper.cu"

namespace sd {
#if defined(HAS_DOUBLE)
SD_INSTANTIATE_FUSED_GQA_DECODE(double, double, float);
SD_INSTANTIATE_FUSED_GQA_DECODE(double, double, double);
#if defined(HAS_FLOAT16)
SD_INSTANTIATE_FUSED_GQA_DECODE(double, double, float16);
#endif
#if defined(HAS_BFLOAT16)
SD_INSTANTIATE_FUSED_GQA_DECODE(double, double, bfloat16);
#endif
#endif
}  // namespace sd
