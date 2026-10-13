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
// No oneDNN helper for thresholdedrelu / thresholdedrelu_bp.
//
// The native op (generic/nn/activations/thresholdedrelu.cpp) is z = x > theta ? x : 0 with theta = T_ARG(0),
// default 0, and dLdx = x > theta ? dLdz : 0. oneDNN has no eltwise algorithm with that contract: the former
// helper ran eltwise_relu(alpha = theta), which is the leaky slope x > 0 ? x : theta * x (wrong for every
// x <= theta when theta != 0, and for every x in (0, theta]), and defaulted theta to 1. The helper was removed
// rather than patched element by element, because a fix-up would recompute every element below the
// threshold natively; the native transform is already a single pass. ARM keeps its exact helper
// (armcompute/thresholded_relu.cpp).
//
