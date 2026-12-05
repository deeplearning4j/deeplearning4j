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
// Apple Accelerate framework - Reduction operations.
//
// reduce_sum and reduce_mean are no longer hand-written here: ADR-0155 Section 9 step 2 / ADR-0159
// (applied to Accelerate in accelerateOps.cpp's addReduceRows()) replace them with a DelegatedOp
// over the central REDUCE/1 region (vDSP_sve, vDSP_meanv). reduce_norm1 / reduce_norm2 are ALSO
// addReduceRows() rows (ADR-0159 Section 5 G16, reducePreMapRegionMapping) -- they were abs-/
// squared-combine reductions reduceRegionMapping's bare-map contract could never express, which is
// exactly the gap reducePreMapRegionMapping was built to close; their PLATFORM_IMPL/PLATFORM_CHECK
// blocks are deleted from this file, see acceleratePrimitives.cpp's AccelerateReducePrimitive::run
// for the cblas_sasum/dasum (L1) and cblas_snrm2/dnrm2 (L2) bodies. reduce_prod, reduce_max and
// reduce_min have no Accelerate helper and no row (ADR-0184): the product was a hand loop and
// vDSP_maxv/minv document no NaN position, so the central NaN-first rule can only be met by an
// explicit native scan, which is not a vendor operation. The native ops run them. This file has no
// PLATFORM_IMPL/PLATFORM_CHECK pairs left.
//
