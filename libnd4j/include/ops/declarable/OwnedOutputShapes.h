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
// Owned-output shape contract.
//
// Shape functions receive their inputs' shapeInfos verbatim, and many return an
// input's shapeInfo unchanged for a same-shaped output. When that input is a view
// (offset sub-block, stepped slice, zero-stride broadcast), the returned shapeInfo
// carries the view's strides and ARRAY_IS_VIEW. Every allocator of an op-owned
// output sizes the buffer by length, so honoring those strides indexes past the
// allocation. These helpers turn a shape-function result into the shapeInfo an
// op-owned output must be allocated with.
//

#ifndef LIBND4J_OWNEDOUTPUTSHAPES_H
#define LIBND4J_OWNEDOUTPUTSHAPES_H

#include <array/ShapeList.h>
#include <system/common.h>

namespace sd {
namespace ops {

/**
 * Returns the interned shapeInfo to allocate an op-owned output with.
 *
 * Unchanged (interned as-is): null, empty, and copy-offset view outputs
 * (ARRAY_COPY_OFFSET_INPUT_*, which alias an input buffer by contract), and
 * shapes whose strides are already dense c or f without ARRAY_IS_VIEW.
 * Dense strides flagged ARRAY_IS_VIEW keep their strides and lose the flag.
 * Anything else becomes a dense shapeInfo of the same dtype, shape, and order
 * ('f' stays 'f', everything else is 'c') without ARRAY_IS_VIEW or
 * ARRAY_HAS_PADDED_BUFFER.
 */
SD_LIB_HIDDEN LongType* ownedOutputShapeInfo(LongType* shapeInfo);

/**
 * Applies ownedOutputShapeInfo to every entry of a shape function's result.
 * Consumes shapes (deleting it) and returns a new list of interned shapeInfos.
 */
SD_LIB_HIDDEN ShapeList* ownedOutputShapeList(ShapeList* shapes);

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OWNEDOUTPUTSHAPES_H
