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
// The native op (generic/nn/activations/thresholdedrelu.cpp) is z = x > theta ? x : 0 with theta = tArg 0,
// default 0, and dLdx = x > theta ? dLdz : 0. oneDNN has no eltwise algorithm with that contract:
// eltwise_relu(alpha = theta) is the leaky slope x > 0 ? x : theta * x, which differs from native at
// every x <= theta when theta != 0 and at every x in (0, theta]. No admission domain makes it exact,
// because the vendor kernel and the native op disagree on every element at or below the threshold, and
// the native transform is already a single pass, so the op runs natively.
//
