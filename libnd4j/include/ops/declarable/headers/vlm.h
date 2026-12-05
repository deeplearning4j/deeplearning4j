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
// @author Adam Gibson
//
// Vision Language Model (VLM) operations header
// These operations support multimodal AI models that combine vision and language.
//

#ifndef LIBND4J_HEADERS_VLM_H
#define LIBND4J_HEADERS_VLM_H

#include <ops/declarable/headers/common.h>

namespace sd {
namespace ops {

/**
 * vlm_vision_encode - Layer normalization of vision features
 *
 * Normalizes every vector along the LAST axis of the input to zero mean and unit variance:
 *   output = (input - mean) / sqrt(variance + epsilon)
 * with the mean and the (population) variance taken over that axis. There is no learned scale or shift, and no
 * projection or attention: the op is the normalization stage of a vision backbone. It is one native implementation on
 * every backend (the GGML-backed ViT/CLIP helper that this op once documented was removed with platform/vlm).
 *
 * The op does not interpret the layout of its input and has no data-format argument: whatever the last axis is gets
 * normalized. A feature tensor [batch, num_patches, embedding_dim] is normalized over embedding_dim; an image tensor
 * [batch, height, width, channels] (NHWC) over its channels, and an image tensor [batch, channels, height, width]
 * (NCHW) over its width (permute an NCHW image to NHWC first to normalize its channels).
 *
 * Input:
 *   0: floating point tensor of rank >= 1 (a scalar has no last axis)
 *
 * Output:
 *   0: the normalized tensor, with the input's shape
 *
 * Integer arguments: none (any are ignored)
 *
 * Float arguments:
 *   0: layer norm epsilon (default: 1e-5); it must be non-negative
 */
#if NOT_EXCLUDED(OP_vlm_vision_encode)
DECLARE_CUSTOM_OP(vlm_vision_encode, 1, 1, false, 0, 0);
#endif

/**
 * vlm_image_embed - Image embedding for VLM models
 *
 * Converts image patches to embeddings through linear projection.
 *
 * Input:
 *   0: input image tensor [batch, channels, height, width]
 *
 * Output:
 *   0: patch embeddings [batch, num_patches, embedding_dim]
 *
 * Integer arguments:
 *   0: patch size (default: 16)
 *   1: embedding dimension (default: 768)
 */
#if NOT_EXCLUDED(OP_vlm_image_embed)
DECLARE_CUSTOM_OP(vlm_image_embed, 1, 1, false, 0, 0);
#endif

/**
 * vlm_patch_embed - Patch extraction and embedding
 *
 * Extracts non-overlapping patches from images and projects them.
 *
 * Input:
 *   0: input image tensor [batch, channels, height, width]
 *
 * Output:
 *   0: patch embeddings [batch, num_patches, patch_dim]
 *
 * Integer arguments:
 *   0: patch size (default: 16)
 *   1: stride (default: patch_size, for non-overlapping)
 *   2: include CLS token (0=no, 1=yes, default: 1)
 */
#if NOT_EXCLUDED(OP_vlm_patch_embed)
DECLARE_CUSTOM_OP(vlm_patch_embed, 1, 1, false, 0, 0);
#endif

/**
 * vlm_cross_attention - Cross attention between vision and language
 *
 * Implements cross-attention mechanism for multimodal fusion.
 *
 * Input:
 *   0: query tensor (language) [batch, seq_len, dim]
 *   1: key tensor (vision) [batch, num_patches, dim]
 *   2: value tensor (vision) [batch, num_patches, dim]
 *
 * Output:
 *   0: attention output [batch, seq_len, dim]
 *
 * Integer arguments:
 *   0: number of attention heads (default: 8)
 *   1: causal mask (0=no, 1=yes, default: 0)
 *
 * Float arguments:
 *   0: attention scale (default: 1/sqrt(head_dim))
 */
#if NOT_EXCLUDED(OP_vlm_cross_attention)
DECLARE_CUSTOM_OP(vlm_cross_attention, 3, 1, false, 0, 0);
#endif

/**
 * vlm_multimodal_fusion - Fusion of vision and language representations
 *
 * Combines vision and language features using various fusion strategies.
 *
 * Input:
 *   0: vision features [batch, num_patches, dim]
 *   1: language features [batch, seq_len, dim]
 *
 * Output:
 *   0: fused features [batch, combined_len, dim]
 *
 * Integer arguments:
 *   0: fusion type (0=concatenate, 1=add, 2=multiply, default: 0)
 */
#if NOT_EXCLUDED(OP_vlm_multimodal_fusion)
DECLARE_CUSTOM_OP(vlm_multimodal_fusion, 2, 1, false, 0, 0);
#endif

/**
 * vlm_vision_projection - Project vision features to language space
 *
 * Linear projection to align vision features with language model dimensions.
 *
 * Input:
 *   0: vision features [batch, num_patches, vision_dim]
 *   1: projection weights [vision_dim, language_dim]
 *
 * Output:
 *   0: projected features [batch, num_patches, language_dim]
 */
#if NOT_EXCLUDED(OP_vlm_vision_projection)
DECLARE_CUSTOM_OP(vlm_vision_projection, 2, 1, false, 0, 0);
#endif

/**
 * vlm_image_preprocess - Image preprocessing for VLM
 *
 * Normalizes and prepares images for VLM input.
 * Applies mean subtraction and standard deviation normalization: (pixel - mean) / std.
 *
 * An image with 3 channels is normalized per channel: R (channel 0) by float arguments 0 and 3, G (channel 1) by 1 and
 * 4, B (channel 2) by 2 and 5. An image with any other channel count has no R, G, B to match, so every channel uses
 * the average of the three means and the average of the three standard deviations. The standard deviations divide the
 * image: with 3 channels none of the three may be zero, with any other channel count their average must not be zero.
 *
 * Input:
 *   0: input image, rank 4, in the layout that integer argument 0 names:
 *        data format 0 (NCHW): [batch, channels, height, width]
 *        data format 1 (NHWC): [batch, height, width, channels]
 *
 * Output:
 *   0: preprocessed image with the input's shape and layout: [batch, channels, height, width] for data format 0,
 *      [batch, height, width, channels] for data format 1. The other vlm_* image ops (vlm_image_embed,
 *      vlm_patch_embed, vision_encode_patches) read NCHW, so permute an NHWC result with [0, 3, 1, 2] before them.
 *
 * Integer arguments:
 *   0: data format of the image: 0 = NCHW (default, also when absent), 1 = NHWC; any other value is rejected. The
 *      layout is never guessed from the extents ([1, 3, 3, 3] is an image in both), and it decides which axis is the
 *      channel axis: 1 for NCHW, 3 for NHWC.
 *
 * Float arguments:
 *   0-2: mean values for R, G, B (default: ImageNet values 0.485, 0.456, 0.406)
 *   3-5: std values for R, G, B (default: ImageNet values 0.229, 0.224, 0.225)
 */
#if NOT_EXCLUDED(OP_vlm_image_preprocess)
DECLARE_CUSTOM_OP(vlm_image_preprocess, 1, 1, false, 0, 0);
#endif

/**
 * vlm_2d_position_encode - 2D sinusoidal position encoding for patches
 *
 * Adds 2D position information to patch embeddings using sinusoidal encoding.
 *
 * Input:
 *   0: patch embeddings [batch, num_patches, dim]
 *
 * Output:
 *   0: position-encoded patches [batch, num_patches, dim]
 *
 * Integer arguments:
 *   0: grid height (default: 14)
 *   1: grid width (default: 14)
 *
 * Float arguments:
 *   0: temperature for sinusoidal encoding (default: 10000.0)
 */
#if NOT_EXCLUDED(OP_vlm_2d_position_encode)
DECLARE_CUSTOM_OP(vlm_2d_position_encode, 1, 1, false, 0, 0);
#endif

/**
 * vision_encode_patches - ViT-style patch extraction for VLM training
 *
 * Splits an image into non-overlapping square patches and flattens each patch
 * into a 1-D feature vector. This is the first step of vision encoding in
 * models such as LLaVA, Idefics, and SmolDocling (ViT-style backbones).
 *
 * Input:
 *   0: image [batch, channels, height, width] — input image(s)
 *
 * Outputs:
 *   0: patches [batch, num_patches, patch_size*patch_size*channels] — flattened patches
 *   1: num_patches_per_image — INT64 scalar = (H/patch_size) * (W/patch_size)
 *
 * Integer arguments:
 *   0: patch_size — size of each square patch (e.g. 14). height and width
 *                   must both be divisible by patch_size.
 *   1: hidden_dim — reserved for API symmetry with downstream projection ops
 *                   (default 0 = unused in extraction step)
 */
#if NOT_EXCLUDED(OP_vision_encode_patches)
DECLARE_CUSTOM_OP(vision_encode_patches, 1, 2, false, 0, 2);
#endif

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HEADERS_VLM_H
