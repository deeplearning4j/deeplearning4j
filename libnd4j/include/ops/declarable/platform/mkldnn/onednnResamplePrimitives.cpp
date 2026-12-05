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

#include "onednnResamplePrimitives.h"

#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/ResampleRegionMapping.h>
#include <graph/kernelspec/ResizeTemplates.h>
#include <helpers/MKLDNNStream.h>
#include <ops/declarable/helpers/image_resize.h>
#include <ops/declarable/helpers/resize_nearest_index.h>

#include <algorithm>
#include <unordered_map>

#include "mkldnnUtils.h"

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

namespace {

using kernelspec::callInts;
using kernelspec::ResizeProgramKind;
using kernelspec::ResolvedProgramCall;
using kernelspec::VendorPrimitive;

// Ports resize.cpp's nhwcImageDesc verbatim: the op's images are NHWC (a rank
// 3 image [H, W, C] is a batch of one); oneDNN orders the dims {N, C, H, W},
// so the descriptor names the image's strides in that order.
//
// `storage` is the element type of the call native runs (resolvedElementType below), which is the image's own
// type except for an FP8 STORAGE_COPY call, whose image and output native runs as UINT8 views of their bytes.
dnnl::memory::desc nhwcImageDesc(NDArray* image, DataType storage) {
  const bool single = image->rankOf() == 3;
  const int h = single ? 0 : 1;
  const LongType height = image->sizeAt(h), width = image->sizeAt(h + 1), channels = image->sizeAt(h + 2);
  const LongType hStride = image->strideAt(h), wStride = image->strideAt(h + 1), cStride = image->strideAt(h + 2);
  // The batch of one is never stepped; its stride spans the image.
  const LongType nStride =
      single ? (height - 1) * hStride + (width - 1) * wStride + (channels - 1) * cStride + 1 : image->strideAt(0);
  const dnnl::memory::dims dims = {single ? 1 : image->sizeAt(0), channels, height, width};
  const dnnl::memory::dims strides = {nStride, cStride, hStride, wStride};
  // The call's element: an integer source is read as stored and converted by the primitive.
  return dnnl::memory::desc(dims, onednnUtils::storageType(storage), strides);
}

// The element type of a resolved call's descriptor: the type of the call native runs, as mapping resolution
// describes it (RowDispatch.cpp: each descriptor is the slot operand's `type`). For an FP8 call native runs as a
// STORAGE_COPY (DeclarableOp.cpp's Fp8LegalizationGuard::viewStorage), that is UINT8: the dispatch views the FP8
// image and output as UINT8 bytes (RowDispatchSelect.cpp viewStorageCopyFp8Operands) and the u8 row resolves.
// The nearest resample moves every element through oneDNN's float load and u8 store, which is exact for each of
// the 256 byte values, so every FP8 code (an E5M2 NaN payload, -0) is copied bit for bit, as native copies it.
// UNKNOWN when the call describes no such operand.
DataType resolvedElementType(const std::vector<kernelspec::ProgramTensorDescriptor>& descriptors) {
  return descriptors.empty() ? DataType::UNKNOWN : descriptors.front().type;
}

// oneDNN's nearest source index (resampling_utils::nearest_idx, shared by its
// ref, simple and jit resamplings): roundf((y + 0.5f) * in / out - 0.5f) in
// float, unclamped. Ported from resize.cpp verbatim.
//
// THE CLAIM this row registers (oneDnnResampleNearestIndexRule): oneDNN has ONE nearest rule, and it is the
// half-pixel-centers rule. In real arithmetic, with t = (y + 1/2) * in / out > 0 and u = t - 1/2:
//  - t >= 1/2: u >= 0 and roundf(u) = floor(u + 1/2) = floor(t);
//  - 0 < t < 1/2: u lies in (-1/2, 0), roundf(u) = 0 = floor(t).
// So the index is floor(t) = floor((2y + 1) * in / (2 * out)) for every y, in every size, and it is in
// [0, in - 1] (t <= (out - 1/2) * in / out < in). That integer expression is what RESAMPLE/1's
// "nearest_index_rule" = "half_pixel_floor/1" states about a call (RowDispatch.cpp resampleNearestIndexRule):
// the op's own index sequence, compared exactly, equals it on both axes. The op's default and aligned-corners
// transforms reach it only at some sizes (identity, integer-factor upscale, an axis of one pixel), the
// half-pixel one always; the claim is per call, so oneDNN keeps every call whose op index equals its rule --
// a 2x upsampling in the default mode included -- and no coordinate transform is dropped wholesale.
// coordinate_transform is therefore NOT constrained: it stays a pass-through the primitive reads below.
// What the exhaustive per-call check (sameNearestIndices) still decides is only oneDNN's FLOAT evaluation of
// that rule -- ((y + 0.5f) * in) / out - 0.5f against the op's float scale -- where an exact tie or a rounding
// of the product can move an index off floor(t); never which rule oneDNN implements.
LongType onednnNearestIndex(LongType y, LongType in, LongType out) {
  const float position = (static_cast<float>(y) + 0.5f) * static_cast<float>(in) / static_cast<float>(out) - 0.5f;
  return static_cast<LongType>(roundf(position));
}

// oneDNN has one nearest rule and the op three, so an axis is admitted only
// when oneDNN reads the op's source index for every output index; equality
// with the op's clamped index also keeps oneDNN in bounds. Ported from
// resize.cpp verbatim.
bool sameNearestIndices(LongType in, LongType out, bool alignCorners, bool halfPixelCenters) {
  if (in < 1 || out < 1 || in > (LongType{1} << 24) || out > (LongType{1} << 24)) return false;
  for (LongType y = 0; y < out; y++)
    if (onednnNearestIndex(y, in, out) != helpers::resizeNearestSourceIndex(y, in, out, alignCorners, halfPixelCenters))
      return false;
  return true;
}

// oneDNN's resampling reads every element through float: it loads a source as static_cast<float>(source) and stores
// static_cast<destination>(float) (ref_resampling.cpp create_load / create_store; simple_resampling.cpp and
// jit_uni_resampling.cpp convert the same way). The op converts each pixel as static_cast<output>(image)
// (cpu/image_resize.cpp resizeNeighborImpl). The two are the same conversion when
//  - the output is FLOAT32: oneDNN's load is the op's conversion and its f32 store is the identity; or
//  - the output is the image's own type, the image converts exactly into FLOAT32
//    (kernelspec::conversionIsExact) and its exponent field is narrower than FLOAT32's: the float round trip
//    returns the stored value, and no image subnormal is a float subnormal. oneDNN's float store into a type with
//    FLOAT32's exponent field (BFLOAT16) flushes a subnormal to zero (src/common/bfloat16.cpp:27-33) where the op
//    copies it (types/bfloat16.h:238-242), so that image is not a row.
// A 16-bit float element is also computed only where the effective ISA does (kernelspec::oneDnnIsaComputes).
bool oneDnnResampleConversionProven(DataType image, DataType output) {
  const bool wide = output == DataType::FLOAT32;
  const bool identity = output == image && kernelspec::conversionIsExact(image, DataType::FLOAT32) &&
                        kernelspec::elementTypeInfo(image).exponentBits <
                            kernelspec::elementTypeInfo(DataType::FLOAT32).exponentBits;
  if (!wide && !identity) return false;
  for (const DataType type : {image, output})
    // ref_resampling / simple_resampling run has_data_type_support, forward and backward.
    if (kernelspec::elementTypeInfo(type).isNarrowFloat() &&
        !kernelspec::oneDnnIsaComputes(type, kernelspec::OneDnnTypeCheck::DATA_TYPE))
      return false;
  return true;
}

std::vector<OneDnnResampleRow> deriveOneDnnResampleRows() {
  // The memory elements oneDNN's resampling loads and stores, in every implementation of the primitive.
  static const dnnl_data_type_t kResamplingElements[] = {dnnl_f32, dnnl_s32, dnnl_bf16, dnnl_f16, dnnl_s8, dnnl_u8};
  std::vector<OneDnnResampleRow> rows;
  for (const dnnl_data_type_t element : kResamplingElements) {
    const DataType image = kernelspec::oneDnnStorageElements().dataTypeOf(element);
    if (image == DataType::UNKNOWN) continue;
    // The op's two default outputs for the image: imageResizeOutputType's FLOAT32 for an integer image and
    // nearest's own storage (one and the same output for a floating image).
    for (const DataType output : {helpers::imageResizeOutputType(image), helpers::imageResizeOutputType(image, true)}) {
      if (!rows.empty() && rows.back().image == image && rows.back().output == output) continue;
      if (oneDnnResampleConversionProven(image, output)) rows.push_back(OneDnnResampleRow{image, output});
    }
  }
  return rows;
}

class OneDnnResamplePrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "oneDnnResample"; }

  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    return {"coordinate_transform"};
  }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override {
    if (inputs.empty() || inputs.at(0) == nullptr || outputs.empty() || outputs.at(0) == nullptr)
      return "RESAMPLE has no bound data operand";
    NDArray* x = inputs.at(0);
    NDArray* z = outputs.at(0);
    if (x->isEmpty() || z->isEmpty()) return "RESAMPLE operands must not be empty";
    // The element types of the call native runs (resolvedElementType), never re-derived from the arrays: an FP8
    // STORAGE_COPY call is the UINT8 byte view its dispatch described, and the row it resolved is that view's.
    const DataType imageType = resolvedElementType(call.operands);
    const DataType outputType = resolvedElementType(call.results);
    if (imageType == DataType::UNKNOWN || outputType == DataType::UNKNOWN)
      return "the resolved RESAMPLE call names no image or output element type";
    // A byte view keeps the element width: a resolved type of another width is no view of the bound array.
    if (DataTypeUtils::sizeOfElement(imageType) != DataTypeUtils::sizeOfElement(x->dataType()) ||
        DataTypeUtils::sizeOfElement(outputType) != DataTypeUtils::sizeOfElement(z->dataType()))
      return "the resolved RESAMPLE element types (" + DataTypeUtils::asString(imageType) + ", " +
             DataTypeUtils::asString(outputType) + ") are not views of the bound " +
             DataTypeUtils::asString(x->dataType()) + " image and " + DataTypeUtils::asString(z->dataType()) +
             " output";
    const std::vector<OneDnnResampleRow>& rows = oneDnnResampleRows();
    const auto row = std::find_if(rows.begin(), rows.end(), [imageType, outputType](const OneDnnResampleRow& candidate) {
      return candidate.image == imageType && candidate.output == outputType;
    });
    if (row == rows.end())
      return "oneDNN RESAMPLE does not resample a " + DataTypeUtils::asString(imageType) + " image into a " +
             DataTypeUtils::asString(outputType) + " output";
    const int rank = x->rankOf();
    if ((rank != 3 && rank != 4) || z->rankOf() != rank) return "RESAMPLE requires rank 3 or 4, same for input/output";
    const int h = rank == 3 ? 0 : 1;
    if (rank == 4 && x->sizeAt(0) != z->sizeAt(0)) return "RESAMPLE batch must match";
    if (x->sizeAt(h + 2) != z->sizeAt(h + 2)) return "RESAMPLE channels must match";

    const auto& coordinateTransform = callInts(call, "coordinate_transform");
    const bool alignCorners = coordinateTransform.at(0) != 0;
    const bool halfPixelCenters = coordinateTransform.at(1) != 0;
    // The op itself rejects this pair (ADR-0134); an admitted row runs
    // instead of the op's own validation, so the same pair must decline here.
    if (alignCorners && halfPixelCenters) return "align_corners with half_pixel_centers is not one resize program";
    if (!sameNearestIndices(x->sizeAt(h), z->sizeAt(h), alignCorners, halfPixelCenters))
      return "oneDNN does not read the op's row index for every output row at this size";
    if (!sameNearestIndices(x->sizeAt(h + 1), z->sizeAt(h + 1), alignCorners, halfPixelCenters))
      return "oneDNN does not read the op's column index for every output column at this size";
    return "";
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override {
    NDArray* input = inputs.at(0);
    NDArray* output = outputs.at(0);

    // The element types capability() admitted: the resolved call's (an FP8 STORAGE_COPY call's UINT8 byte views).
    const dnnl::memory::desc xMd = nhwcImageDesc(input, resolvedElementType(call.operands));
    const dnnl::memory::desc zMd = nhwcImageDesc(output, resolvedElementType(call.results));

    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    dnnl::resampling_forward::primitive_desc primDesc(engine, dnnl::prop_kind::forward_inference,
                                                       dnnl::algorithm::resampling_nearest, xMd, zMd,
                                                       kernelspec::oneDnnStrictAttr());

    std::unordered_map<int, dnnl::memory> args;
    args[DNNL_ARG_SRC] = dnnl::memory(xMd, engine, input->buffer());
    args[DNNL_ARG_DST] = dnnl::memory(zMd, engine, output->buffer());

    // One stream per thread per engine, owned centrally (ADR-0155 Section 5).
    dnnl::stream& stream = onednnUtils::threadStream();
    dnnl::resampling_forward(primDesc).execute(stream, args);
    stream.wait();

    return Status::OK;
  }
};

}  // namespace

kernelspec::VendorPrimitive& oneDnnResamplePrimitive() {
  static OneDnnResamplePrimitive primitive;
  return primitive;
}

// The derivation sits beside onednnNearestIndex above.
const char* oneDnnResampleNearestIndexRule() { return kernelspec::kResampleNearestHalfPixelFloor; }

const std::vector<OneDnnResampleRow>& oneDnnResampleRows() {
  static const std::vector<OneDnnResampleRow> rows = deriveOneDnnResampleRows();
  return rows;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
