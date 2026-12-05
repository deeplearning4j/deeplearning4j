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
// Apple Accelerate framework - Statistical reduction operations
//
// reduce_variance, reduce_stdev, reduce_logsumexp and moments have no Accelerate helper and no
// delegation row (ADR-0184). Their hand PLATFORM_IMPL/PLATFORM_CHECK pairs (and the
// accelerateFullVarianceReduction helper they shared) are deleted: the variance/stdev/moments pairs
// computed mean with vDSP_meanv and variance with the two-pass "subtract mean, square, vDSP_sve"
// association, several vendor calls whose rounding differs from native's online Chan/Welford
// (n, mean, M2) MOMENTS fold (ReduceContract.h), and reduce_logsumexp chained vDSP_maxv, vDSP_vsadd,
// vForce exp, vDSP_sve and vForce log. The native ops run them, which is exactly the fold they
// need to match bit-exactly. This file is intentionally left with no platform helpers.
//
