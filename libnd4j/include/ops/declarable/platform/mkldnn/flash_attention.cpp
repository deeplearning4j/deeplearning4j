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
// The hand-written PLATFORM_IMPL/CHECK(flash_attention, ENGINE_ONEDNN) that lived here is deleted
// (ADR-0159 Section 3t). It compiled only the unmasked bmm -> scale -> softmax -> bmm graph (so it
// declined flash_attention's causal default), copied BSHD operands through permute + reshape, and
// ran FlashAttentionHelper itself whenever the graph did not compile.
//
// flash_attention has no oneDNN helper of its own (ADR-0184): oneDNN's primitive API has no attention
// op, and its Graph API implements scaled-dot-product attention only as a fusion pattern over MatMul /
// Multiply / Select / Add / SoftMax / MatMul. Attention is a central composition over primitives, so the
// op runs natively; the oneDNN Graph lane recognizes the library's SDPA pattern as a lowering rule over
// consecutive listed ops (OneDnnGraphKernelExprLane.cpp, oneDnnCountSdpaChains). The ATTENTION/1 rows
// and oneDnnSdpaPrimitive (onednnAttentionPrimitives.cpp) that served it in between are deleted.
//
