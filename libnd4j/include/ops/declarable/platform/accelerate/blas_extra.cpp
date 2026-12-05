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
// Apple Accelerate framework - native copy alias via vecLib.
// BLAS primitives without a native custom-op declaration are not registered here.
//
// assign's same-shape, same-dtype case is covered by the CAST/1 identity row (accelerateOps.cpp's
// addCastRows, AccelerateCastPrimitive in acceleratePrimitives.{h,cpp}) -- assign's KernelSpec row
// is `.category(IDENTITY)`, body `g.input(1)` (KernelSpecOpTable.cpp), which
// RowDispatchSelect.cpp's IDENTITY-category branch already routes through describeCast the same
// way a genuine CAST row is (MetaOpTable.h's metaForwardedInput: "assign forwards input 1"). The
// genuinely broadcasting assign(x, y) form (x and y of different shapes) is NOT covered -- CAST/1
// "never broadcasts" -- and keeps running the generic op, the same restriction this file's own
// deleted hand CHECK's isSameShape(x, z) requirement already enforced for its cblas_?copy body.
// Its PLATFORM_IMPL/PLATFORM_CHECK pair is deleted from this file, which now has none left.
//
