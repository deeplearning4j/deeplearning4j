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

#ifndef LIBND4J_KERNELSPEC_VENDORLAYOUTMAP_H
#define LIBND4J_KERNELSPEC_VENDORLAYOUTMAP_H

// ADR-0159 B6 item 5. ONE central resolution of the shared concept every
// vendor helper re-derives today: "given a spatial rank and whether channels
// is axis 1 (channelsFirst) or the last axis (channelsLast), which of the
// vendor's own named layout tags applies". Before this header the SAME
// decision was written out independently at (at least):
//   - oneDNN: onednnConvolution.cpp's dataFormatTag/weightFormatTag (spatial
//     1/2/3 -> ncw/nchw/ncdhw or nwc/nhwc/ndhwc) and onednnPrimitives.cpp's
//     poolGeometry (the identical 2-spatial/3-spatial split, written again).
//   - cuDNN: cudnnPrimitives.cu repeated `isNCHW ? CUDNN_TENSOR_NCHW :
//     CUDNN_TENSOR_NHWC` at every one of its conv forward/backward-data/
//     backward-weights/bias builders.
//   - ACL: aclPrimitives.cpp repeated `channelsFirst ? arm_compute::
//     DataLayout::NCHW : arm_compute::DataLayout::NHWC` at every pooling/
//     norm/arithmetic call site.
//
// This header stays vendor-SDK-free (no dnnl.hpp / cudnn.h / arm_compute
// include) so it can be included from graph/kernelspec TUs that are not
// compiled with any particular vendor's headers on the classpath -- each
// vendor's own utils file supplies its own tag VALUES (already visible there
// since that file already includes the vendor SDK header) and calls the
// generic resolver here. The resolver is pure data selection, no vendor call.
//
// Intentionally NOT used for: oneDNN's batchnormGeometry (onednnPrimitives.cpp)
// and ACL's batchnorm NHWC/NCHW-from-axis derivation (aclPrimitives.cpp) --
// those two sites are mid-fix under the NormContract SUPPLIED_MOMENTS
// channel-axis campaign; migrating them here is a follow-up once that fix
// lands, not a reason to leave the other 10 call sites duplicated in the
// meantime.
namespace sd {
namespace kernelspec {

// oneDNN-style: a DISTINCT named tag per spatial rank (ncw/nchw/ncdhw differ
// as enumerators, not just as a channel-position permutation of one tag), so
// the table carries one (channelsFirst, channelsLast) pair per spatial rank.
// `Tag` is deduced from the caller's own vendor enum (dnnl::memory::format_tag
// today; any future per-rank-tag vendor can reuse the same template).
template <typename Tag>
struct VendorRankLayoutTags {
  Tag channelsFirst1D;
  Tag channelsLast1D;
  Tag channelsFirst2D;
  Tag channelsLast2D;
  Tag channelsFirst3D;
  Tag channelsLast3D;
};

// Resolves a VendorRankLayoutTags table for `spatialRank` (1, 2 or 3;
// anything else falls back to the 2D entry, matching every existing call
// site's own `spatial == 2 ? ... : ...` / `default:` fallback behavior) and
// `channelsFirst`.
template <typename Tag>
constexpr Tag vendorRankLayoutTag(const VendorRankLayoutTags<Tag>& tags, int spatialRank, bool channelsFirst) {
  if (spatialRank == 1) return channelsFirst ? tags.channelsFirst1D : tags.channelsLast1D;
  if (spatialRank == 3) return channelsFirst ? tags.channelsFirst3D : tags.channelsLast3D;
  return channelsFirst ? tags.channelsFirst2D : tags.channelsLast2D;
}

// cuDNN/ACL-style: ONE tag regardless of spatial rank (rank is carried
// separately through explicit per-axis strides/dims, e.g. cuDNN's
// cudnnChannelFirstAxes or ACL's TensorInfo shape), so only the two
// channels-first/channels-last values ever vary.
template <typename Tag>
constexpr Tag vendorBinaryLayoutTag(Tag channelsFirstTag, Tag channelsLastTag, bool channelsFirst) {
  return channelsFirst ? channelsFirstTag : channelsLastTag;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_VENDORLAYOUTMAP_H
