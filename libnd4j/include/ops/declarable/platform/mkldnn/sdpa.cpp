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
// The hand-written PLATFORM_IMPL/CHECK(dot_product_attention_v2, ENGINE_ONEDNN) that lived here is
// deleted (ADR-0159 Section 3t). Most of it was not oneDNN: decode and f32 prefill ran MKL cblas
// (sgemm_batch_strided / sgemv) with hand softmax loops, f16/bf16 calls were promoted through f32
// copies, the oneDNN Graph partition covered only unmasked, unbiased, one-KV-head-per-query-head
// calls without scores/logits, and every other call ran FlashAttentionHelper -- native -- inside
// the platform helper.
//
// dot_product_attention_v2 has no oneDNN helper of its own. oneDNN has no attention op: its Graph
// API fuses scaled-dot-product attention out of MatMul / Multiply / Select / Add / SoftMax / MatMul
// (a vendor fusion, which the Graph lane recognizes as a lowering rule over consecutive listed ops),
// and chaining Q . K^T, scale, mask, softmax and . V over separate vendor calls, with the scores and
// logits materialized between them, is several vendor calls for one op. The generic op runs.
//
