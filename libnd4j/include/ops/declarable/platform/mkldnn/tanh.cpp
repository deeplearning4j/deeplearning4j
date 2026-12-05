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

// No oneDNN tanh or tanh_bp helper (ADR-0155 "Documented exclusions").
//
// Forward: oneDNN's eltwise_tanh is a polynomial approximation, measured one ulp from native
// tanhf at tanh(-1.375f) -- an ordinary argument, not an edge -- so no admission domain makes the
// primitive bit-exact. The central oneDNN activation table (kOnednnActivationTable, mkldnnUtils.cpp)
// maps TANH to eltwise_tanh with standalone forward/backward masks of 0, so no ELEMENTWISE/1 row
// admits it and tanh runs natively.
//
// Backward: native (tanhDerivative_, legacy_helper.cpp) is y * (1 - t * t) with t = tanhf(x).
// 1 - t * t cancels as |x| grows, so one ulp between the vendor eltwise_tanh and tanhf grows in the
// gradient by t^2 / (1 - t^2): eltwise_tanh backward was measured 19 ulp from native at x = 3 and up
// to 9522 ulp over the probe set.
