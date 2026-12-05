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
//  @author George A. Shulinok <sgazeos@gmail.com>
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_draw_bounding_boxes)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/image_draw_bounding_boxes.h>
namespace sd {
namespace ops {
OP_IMPL(draw_bounding_boxes, 3, 1, true) {
  auto images = INPUT_VARIABLE(0);
  auto boxes = INPUT_VARIABLE(1);

  auto colors = (NDArray*)nullptr;
  if (block.width() > 2)         // TF v.1.x ommits color set for boxes, and use color 1.0 for fill up
    colors = INPUT_VARIABLE(2);  // but v.2.y require color set

  auto output = OUTPUT_VARIABLE(0);
  REQUIRE_TRUE(images->dataType() == output->dataType(), 0,
               "draw_bounding_boxes: Input and Output types "
               "should be equals, but %d and %d occured.",
               (int)images->dataType(), (int)output->dataType());
  REQUIRE_TRUE(images->rankOf() == 4, 0, "draw_bounding_boxes: Images input should be 4D tensor, but %i occured.",
               images->rankOf());
  REQUIRE_TRUE(boxes->rankOf() == 3, 0, "draw_bounding_boxes: Boxes should be 3D tensor, but %i occured.",
               boxes->rankOf());
  // as TF: the helpers read four coordinates per box and colors of at most four channels (the default table's)
  REQUIRE_TRUE(images->sizeAt(3) == 1 || images->sizeAt(3) == 3 || images->sizeAt(3) == 4, 0,
               "draw_bounding_boxes: Images depth should be 1 (GRY), 3 (RGB) or 4 (RGBA), but %lld occured.",
               images->sizeAt(3));
  REQUIRE_TRUE(boxes->sizeAt(2) == 4, 0,
               "draw_bounding_boxes: Boxes last dim should be 4 (y_start, x_start, y_end, x_end), but %lld occured.",
               boxes->sizeAt(2));
  if (colors) {
    REQUIRE_TRUE(colors->rankOf() == 2, 0, "draw_bounding_boxes: Color set should be 2D matrix, but %i occured.",
                 colors->rankOf());
    REQUIRE_TRUE(colors->sizeAt(1) >= images->sizeAt(3), 0,
                 "draw_bounding_boxes: Color set last dim "
                 "should be not less than images depth, but "
                 "%lld and %lld occured.",
                 colors->sizeAt(1), images->sizeAt(3));
  }
  REQUIRE_TRUE(boxes->sizeAt(0) == images->sizeAt(0), 0,
               "draw_bounding_boxes: Batches for images and boxes "
               "should be the same, but %lld and %lld occured.",
               images->sizeAt(0), boxes->sizeAt(0));
  helpers::drawBoundingBoxesFunctor(block.launchContext(), images, boxes, colors, output);
  return Status::OK;
}

// An empty color table draws the default colors and images without boxes are copied, so the op runs on empty inputs:
// the default EMPTY_SKIP would leave the output unwritten.
samediff::EmptyHandling SD_BACKEND_OPS_CLASS(draw_bounding_boxes)::emptyHandling() {
  return samediff::EmptyHandling::EMPTY_EXECUTE;
}

DECLARE_TYPES(draw_bounding_boxes) {
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  // Both helpers take every float storage: the boxes dispatch over SD_FLOAT_TYPES and
  // scale in their DOUBLE_OR_FLOAT32 accumulator, the colors are read as double, and
  // the output is written through a per-element conversion into its own dtype
  // (helpers/cpu and helpers/cuda image_draw_bounding_boxes).
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})  // images
      ->setAllowedInputTypes(1, {ALL_FLOATS})  // boxes
      ->setAllowedInputTypes(2, {ALL_FLOATS})  // colors
      ->setAllowedOutputTypes({ALL_FLOATS});   // image
}
}  // namespace ops
}  // namespace sd

#endif
