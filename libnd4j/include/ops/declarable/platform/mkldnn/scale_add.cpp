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
// oneDNN has no axpy helper. Native's contract (generic/blas/axpy.cpp, pairwise::Axpy) is
// z = a * y + x, x = INPUT0, y = INPUT1, a cast to Z (f32), the product rounded to f32 before the
// add. dnnl::binary performs one IEEE f32 operation per primitive (binary_mul, binary_add), so the
// bit-exact form is binary_mul into a dense f32 intermediate followed by binary_add: two vendor
// calls for one op. One binary_add with a runtime src scale is a single call, but nothing proves
// the JIT kernel never contracts the scale and the add into an FMA. axpy runs natively.
//
