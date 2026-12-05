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
// mergeadd has no oneDNN helper. A single dnnl::sum is not a vendor op that reproduces it:
//   - Nothing proves dnnl::sum's accumulation order matches native's left-to-right fold, which
//     starts from 0 (helpers/cpu/merge.cpp's mergeAdd_).
//   - A helper that builds every memory descriptor from getFormat() without setBlockStrides reads
//     and writes views and 'f'-order arrays as if they were dense C.
// Chaining the add row over the inputs (z = x0 + 0, then z = z + x_i) is several vendor calls
// for one op, so mergeadd runs natively.
//
