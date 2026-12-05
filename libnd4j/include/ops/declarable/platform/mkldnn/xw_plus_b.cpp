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
//  @author Oleg Semeniv <oleg.semeniv@gmail.com>
//
// oneDNN has no hand-written xw_plus_b helper (ADR-0159).
//
// xw_plus_b FORWARD (Section 3a): the central CONTRACT_EPILOGUE/1 row
// (OneDnnMatmulPrimitive) serves it. The contractPresentation and transposedLastTwo operand
// adapters present x / W / z in the canonical GEMM fold, and the bias is the region's own
// epilogue.
//
// xw_plus_b_bp has no oneDNN helper: its gradients are dLdx = dLdz . W^T and dLdw = x^T . dLdz
// (two contractions) and dLdb = REDUCE_SUM(dLdz, 0), which is several vendor calls for one op, so
// xw_plus_b_bp runs natively.
//
