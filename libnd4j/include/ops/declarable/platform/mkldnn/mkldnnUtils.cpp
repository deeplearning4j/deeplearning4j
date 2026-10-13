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
// @author saudet
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include "mkldnnUtils.h"
#include "mkldnnEltwise.h"

#include <dnnl_types.h>
#include <mutex>
#include <ops/declarable/helpers/convolutions.h>

using namespace dnnl;

#include <system/BackendNamespace.h>

namespace sd {
SD_BACKEND_ROOT_INLINE_NAMESPACE_BEGIN
namespace onednnUtils {

//////////////////////////////////////////////////////////////////////
void getDims(NDArray* array, const int rank, dnnl::memory::dims& mklDims) {
  std::vector<int64_t> vDims(rank);
  for (auto i = 0; i < rank; i++) {
    vDims[i] = array->sizeAt(i);
  }
  mklDims = dnnl::memory::dims(vDims);
}
//////////////////////////////////////////////////////////////////////
dnnl::memory::format_tag getFormat(NDArray& arr) {
  dnnl::memory::format_tag result;

  switch (arr.rankOf()) {
    case 1:
      result = dnnl::memory::format_tag::a;
      break;
    case 2:
      result = arr.ordering() == 'c' ? dnnl::memory::format_tag::ab : dnnl::memory::format_tag::ba;
      break;
    case 3:
      result = arr.ordering() == 'c' ? dnnl::memory::format_tag::abc : dnnl::memory::format_tag::cba;
      break;
    case 4:
      result = dnnl::memory::format_tag::abcd;
      break;
    case 5:
      result = dnnl::memory::format_tag::abcde;
      break;
    case 6:
      result = dnnl::memory::format_tag::abcdef;
      break;
    default:
      THROW_EXCEPTION("MKLDNN getFormat: do we really want to use arras with rank > 6 ?");
  }

  return result;
}

//////////////////////////////////////////////////////////////////////
// Returns true when the array's strides are the canonical dense strides for its
// ordering flag. Permuted/sliced VIEWS keep their original ordering flag but carry
// non-canonical strides — for those the oneDNN memory descriptor MUST get explicit
// strides, or oneDNN silently reads the buffer as if it were dense (wrong results,
// e.g. softmax over a permuted view normalizing the wrong element groups).
static bool hasDefaultStrides(NDArray& array) {
  const int rank = array.rankOf();
  if (rank == 0) return true;
  sd::LongType expected = 1;
  if (array.ordering() == 'c') {
    for (int i = rank - 1; i >= 0; --i) {
      if (array.sizeAt(i) != 1 && array.strideAt(i) != expected) return false;
      expected *= array.sizeAt(i);
    }
  } else {
    for (int i = 0; i < rank; ++i) {
      if (array.sizeAt(i) != 1 && array.strideAt(i) != expected) return false;
      expected *= array.sizeAt(i);
    }
  }
  return true;
}

void setBlockStrides(NDArray& array, dnnl::memory::desc& mklMd, const std::vector<int>& permut) {
  if ((array.rankOf() > 3 && array.ordering() == 'f') || !permut.empty() || !hasDefaultStrides(array)) {
    // OneDNN 3.x: create new memory descriptor with explicit strides
    dnnl::memory::dims dims = mklMd.get_dims();
    dnnl::memory::data_type dtype = mklMd.get_data_type();

    // Build strides vector
    dnnl::memory::dims strides(array.rankOf());
    if (permut.empty()) {
      for (auto i = 0; i < array.rankOf(); ++i) {
        strides[i] = array.strideAt(i);
      }
    } else {
      if (static_cast<size_t>(array.rankOf()) != permut.size())
        THROW_EXCEPTION("mkldnnUtils::setBlockStrides: size of permut vector is not equal to array rank !");
      for (auto i = 0; i < array.rankOf(); ++i) {
        strides[i] = array.strideAt(permut[i]);
      }
    }

    // Create new memory descriptor with strides
    mklMd = dnnl::memory::desc(dims, dtype, strides);
  }
}
////////////////////////////////////////////////////////////////////////////////////////////////
dnnl::memory loadDataToMklStream(NDArray& array, const dnnl::engine& engine, const dnnl::stream& stream,
                                 const dnnl::memory::desc& user_md, const dnnl::memory::desc& primitive_md,
                                 dnnl::memory& arg) {
  auto user_mem = dnnl::memory(user_md, engine, const_cast<NDArray&>(array).buffer());
  const bool bReorder = primitive_md != user_mem.get_desc();
  auto mkl_mem = bReorder ? dnnl::memory(primitive_md, engine) : user_mem;
  if (bReorder) dnnl::reorder(user_mem, mkl_mem).execute(stream, user_mem, mkl_mem);
  arg = mkl_mem;
  return user_mem;
}

//////////////////////////////////////////////////////////////////////
void poolingONEDNN(NDArray* input, NDArray* output, const sd::LongType kD, const sd::LongType kH, const sd::LongType kW, const sd::LongType sD,
                   const sd::LongType sH, const sd::LongType sW, const sd::LongType pD, const sd::LongType pH, const sd::LongType pW, const int isNCHW,
                   const dnnl::algorithm mode, const sd::LongType dD, const sd::LongType dH, const sd::LongType dW) {
  // unfortunately mkl dnn doesn't support any format (dnnl::memory::format_tag::any) for input
  const sd::LongType rank = input->rankOf();

  sd::LongType bS, iC, iD, iH, iW, oC, oD, oH, oW, indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;
  dnnl::memory::dims strides, kernel, padding, padding_r, xDims, zDims;
  dnnl::memory::format_tag xzFrmat;

  const auto type = dnnl::memory::data_type::f32;

  // Effective (dilated) kernel sizes. OneDNN padding_r must be computed using the
  // effective kernel size, not the raw kernel size -- matching the fix already applied
  // to conv2dMKLDNN/conv2dBpMKLDNN for the same reason (negative/incorrect padding_r when
  // dilation > 1 silently produces wrong results instead of a rejected primitive).
  const sd::LongType eKD = (kD - 1) * dD + 1;
  const sd::LongType eKH = (kH - 1) * dH + 1;
  const sd::LongType eKW = (kW - 1) * dW + 1;

  if (rank == 4) {  // 2d

    ops::ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, 0, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                                    indIiH, indWiC, indWoC, indWkH, indOoH);

    strides = {sH, sW};
    kernel = {kH, kW};
    padding = {pH, pW};
    padding_r = {(oH - 1) * sH - iH + eKH - pH, (oW - 1) * sW - iW + eKW - pW};
    xDims = {bS, iC, iH, iW};
    zDims = {bS, oC, oH, oW};

    xzFrmat = isNCHW ? dnnl::memory::format_tag::nchw : dnnl::memory::format_tag::nhwc;
  } else {  // 3d

    ops::ConvolutionUtils::getSizesAndIndexesConv3d(isNCHW, 0, *input, *output, bS, iC, iD, iH, iW, oC, oD, oH, oW,
                                                    indIOioC, indIiH, indWiC, indWoC, indWkH);

    strides = {sD, sH, sW};
    kernel = {kD, kH, kW};
    padding = {pD, pH, pW};
    padding_r = {(oD - 1) * sD - iD + eKD - pD, (oH - 1) * sH - iH + eKH - pH, (oW - 1) * sW - iW + eKW - pW};
    xDims = {bS, iC, iD, iH, iW};
    zDims = {bS, oC, oD, oH, oW};

    xzFrmat = isNCHW ? dnnl::memory::format_tag::ncdhw : dnnl::memory::format_tag::ndhwc;
  }

  std::vector<int> permut;
  if (!isNCHW) permut = rank == 4 ? std::vector<int>({0, 3, 1, 2}) : std::vector<int>({0, 4, 1, 2, 3});

  // memory descriptors for arrays

  // input
  dnnl::memory::desc x_mkl_md = dnnl::memory::desc(xDims, type, xzFrmat);
  dnnl::memory::desc x_user_md = dnnl::memory::desc(xDims, type, xzFrmat);
  onednnUtils::setBlockStrides(*input, x_user_md, permut);

  // output
  dnnl::memory::desc z_mkl_md = dnnl::memory::desc(zDims, type, dnnl::memory::format_tag::any);
  dnnl::memory::desc z_user_md = dnnl::memory::desc(zDims, type, xzFrmat);
  onednnUtils::setBlockStrides(*output, z_user_md, permut);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());

  // OneDNN dilation convention: 0 means "no dilation" (value = d - 1), same convention
  // used by conv2dMKLDNN. Build per-rank so the vector size matches `strides`.
  dnnl::memory::dims dilation = (rank == 4) ? dnnl::memory::dims{dH - 1, dW - 1}
                                            : dnnl::memory::dims{dD - 1, dH - 1, dW - 1};

  // operation primitive description (OneDNN 3.x API)
  dnnl::pooling_forward::primitive_desc op_prim_desc(engine, dnnl::prop_kind::forward_inference, mode,
                                                      x_mkl_md, z_mkl_md, strides, kernel, dilation, padding, padding_r);

  // arguments (memory buffers) necessary for calculations
  std::unordered_map<int, dnnl::memory> args;

  dnnl::stream stream(engine);

  // provide memory buffers and check whether reorder is required

  // input
  onednnUtils::loadDataToMklStream(*input, engine, stream, x_user_md, op_prim_desc.src_desc(), args[DNNL_ARG_SRC]);

  // output
  auto z_user_mem =
      onednnUtils::loadDataToMklStream(*output, engine, stream, z_user_md, op_prim_desc.dst_desc(), args[DNNL_ARG_DST]);

  // run calculations
  dnnl::pooling_forward(op_prim_desc).execute(stream, args);

  // reorder outputs if necessary
  if (op_prim_desc.dst_desc() != z_user_mem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DST], z_user_mem).execute(stream, args[DNNL_ARG_DST], z_user_mem);

  stream.wait();
}

//////////////////////////////////////////////////////////////////////
void poolingBpONEDNN(NDArray* input, NDArray* gradO, NDArray* gradI, const sd::LongType kD, const sd::LongType kH,
                     const sd::LongType kW, const sd::LongType sD, const sd::LongType sH, const sd::LongType sW, const sd::LongType pD, const sd::LongType pH, const sd::LongType pW,
                     const int isNCHW, const dnnl::algorithm mode, const sd::LongType dD, const sd::LongType dH, const sd::LongType dW) {
  // unfortunately mkl dnn doesn't support any format (dnnl::memory::format_tag::any) for input

  const sd::LongType rank = input->rankOf();

  sd::LongType bS, iC, iD, iH, iW, oC, oD, oH, oW, indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;
  dnnl::memory::dims strides, kernel, padding, padding_r, xDims, zDims;
  dnnl::memory::format_tag xzFrmat;

  const auto type = dnnl::memory::data_type::f32;

  // Effective (dilated) kernel sizes -- see poolingONEDNN for rationale.
  const sd::LongType eKD = (kD - 1) * dD + 1;
  const sd::LongType eKH = (kH - 1) * dH + 1;
  const sd::LongType eKW = (kW - 1) * dW + 1;

  if (rank == 4) {  // 2d

    ops::ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, 0, *input, *gradO, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                                    indIiH, indWiC, indWoC, indWkH, indOoH);

    strides = {sH, sW};
    kernel = {kH, kW};
    padding = {pH, pW};
    padding_r = {(oH - 1) * sH - iH + eKH - pH, (oW - 1) * sW - iW + eKW - pW};
    xDims = {bS, iC, iH, iW};
    zDims = {bS, oC, oH, oW};

    xzFrmat = isNCHW ? dnnl::memory::format_tag::nchw : dnnl::memory::format_tag::nhwc;
  } else {  // 3d

    ops::ConvolutionUtils::getSizesAndIndexesConv3d(isNCHW, 0, *input, *gradO, bS, iC, iD, iH, iW, oC, oD, oH, oW,
                                                    indIOioC, indIiH, indWiC, indWoC, indWkH);

    strides = {sD, sH, sW};
    kernel = {kD, kH, kW};
    padding = {pD, pH, pW};
    padding_r = {(oD - 1) * sD - iD + eKD - pD, (oH - 1) * sH - iH + eKH - pH, (oW - 1) * sW - iW + eKW - pW};
    xDims = {bS, iC, iD, iH, iW};
    zDims = {bS, oC, oD, oH, oW};

    xzFrmat = isNCHW ? dnnl::memory::format_tag::ncdhw : dnnl::memory::format_tag::ndhwc;
  }

  std::vector<int> permut;
  if (!isNCHW) permut = rank == 4 ? std::vector<int>({0, 3, 1, 2}) : std::vector<int>({0, 4, 1, 2, 3});

  // memory descriptors for arrays

  // input
  dnnl::memory::desc x_mkl_md = dnnl::memory::desc(xDims, type, xzFrmat);
  dnnl::memory::desc x_user_md = dnnl::memory::desc(xDims, type, xzFrmat);
  onednnUtils::setBlockStrides(*input, x_user_md, permut);

  // gradO
  dnnl::memory::desc gradO_mkl_md = dnnl::memory::desc(zDims, type, dnnl::memory::format_tag::any);
  dnnl::memory::desc gradO_user_md = dnnl::memory::desc(zDims, type, xzFrmat);
  onednnUtils::setBlockStrides(*gradO, gradO_user_md, permut);

  // gradI
  dnnl::memory::desc gradI_mkl_md = dnnl::memory::desc(xDims, type, dnnl::memory::format_tag::any);
  dnnl::memory::desc gradI_user_md = dnnl::memory::desc(xDims, type, xzFrmat);
  onednnUtils::setBlockStrides(*gradI, gradI_user_md, permut);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::stream stream(engine);

  // OneDNN dilation convention: 0 means "no dilation" (value = d - 1) -- see poolingONEDNN.
  dnnl::memory::dims dilation = (rank == 4) ? dnnl::memory::dims{dH - 1, dW - 1}
                                            : dnnl::memory::dims{dD - 1, dH - 1, dW - 1};

  // forward primitive description (OneDNN 3.x API)
  dnnl::pooling_forward::primitive_desc op_ff_prim_desc(engine, dnnl::prop_kind::forward, mode,
                                                         x_mkl_md, gradO_mkl_md, strides, kernel, dilation, padding, padding_r);

  // backward primitive description (OneDNN 3.x API)
  dnnl::pooling_backward::primitive_desc op_bp_prim_desc(engine, mode, gradI_mkl_md, gradO_mkl_md,
                                                          strides, kernel, dilation, padding, padding_r, op_ff_prim_desc);

  // arguments (memory buffers) necessary for calculations
  std::unordered_map<int, dnnl::memory> args;

  // gradO
  onednnUtils::loadDataToMklStream(*gradO, engine, stream, gradO_user_md, op_bp_prim_desc.diff_dst_desc(),
                                   args[DNNL_ARG_DIFF_DST]);

  // gradI
  auto gradI_user_mem = onednnUtils::loadDataToMklStream(*gradI, engine, stream, gradI_user_md,
                                                         op_bp_prim_desc.diff_src_desc(), args[DNNL_ARG_DIFF_SRC]);

  if (mode == algorithm::pooling_max) {
    // input
    onednnUtils::loadDataToMklStream(*input, engine, stream, x_user_md, op_ff_prim_desc.src_desc(), args[DNNL_ARG_SRC]);

    // z
    auto z_mkl_mem = dnnl::memory(op_ff_prim_desc.dst_desc(), engine);
    args[DNNL_ARG_DST] = z_mkl_mem;

    // auxiliary memory allocation
    auto workspace = dnnl::memory(op_ff_prim_desc.workspace_desc(), engine);
    args[DNNL_ARG_WORKSPACE] = workspace;

    // run forward calculations
    dnnl::pooling_forward(op_ff_prim_desc).execute(stream, args);
  }

  // run backward calculations
  dnnl::pooling_backward(op_bp_prim_desc).execute(stream, args);

  // reorder gradI if necessary
  if (op_bp_prim_desc.diff_src_desc() != gradI_user_mem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DIFF_SRC], gradI_user_mem).execute(stream, args[DNNL_ARG_DIFF_SRC], gradI_user_mem);

  stream.wait();
}

//////////////////////////////////////////////////////////////////////////
void getONEDNNMemoryDescLrn(NDArray* src, NDArray* diff_src, NDArray* dst,
                            dnnl::memory::desc* lrn_src_md, dnnl::memory::desc* lrn_diff_src_md,
                            dnnl::memory::desc* lrn_dst_md, dnnl::memory::desc* user_src_md,
                            dnnl::memory::desc* user_diff_src_md, dnnl::memory::desc* user_dst_md, int axis) {
  const sd::LongType* shape = src->shapeInfo();
  long rank = shape[0];
  long dim1 = axis;  // MKL-DNN supports only 1 axis, which has to be the "channel" one
  long dim2 = axis >= 2 ? 1 : 2;
  long dim3 = axis >= 3 ? 2 : 3;
  dnnl::memory::dims lrn_src_tz = {(int)shape[1], (int)shape[dim1 + 1], rank > 2 ? (int)shape[dim2 + 1] : 1,
                                   rank > 3 ? (int)shape[dim3 + 1] : 1};

  auto type = dnnl::memory::data_type::f32;
  auto format = axis == 1 ? dnnl::memory::format_tag::nchw : dnnl::memory::format_tag::nhwc;
  auto supposed_to_be_any_format = format;  // doesn't work with "any"

  if (src != nullptr && src->buffer() != nullptr && lrn_src_md != nullptr) {
    *lrn_src_md = dnnl::memory::desc({lrn_src_tz}, type, supposed_to_be_any_format);
    // OneDNN 3.x: use strides-based memory descriptor constructor
    dnnl::memory::dims src_strides = {
      src->stridesOf()[0],
      src->stridesOf()[dim1],
      rank > 2 ? src->stridesOf()[dim2] : 1,
      rank > 3 ? src->stridesOf()[dim3] : 1
    };
    *user_src_md = dnnl::memory::desc({lrn_src_tz}, type, src_strides);
  }

  if (diff_src != nullptr && diff_src->buffer() != nullptr && lrn_diff_src_md != nullptr) {
    *lrn_diff_src_md = dnnl::memory::desc({lrn_src_tz}, type, supposed_to_be_any_format);
    // OneDNN 3.x: use strides-based memory descriptor constructor
    dnnl::memory::dims diff_src_strides = {
      diff_src->stridesOf()[0],
      diff_src->stridesOf()[dim1],
      rank > 2 ? diff_src->stridesOf()[dim2] : 1,
      rank > 3 ? diff_src->stridesOf()[dim3] : 1
    };
    *user_diff_src_md = dnnl::memory::desc({lrn_src_tz}, type, diff_src_strides);
  }

  if (dst != nullptr && dst->buffer() != nullptr && lrn_dst_md != nullptr) {
    *lrn_dst_md = dnnl::memory::desc({lrn_src_tz}, type, supposed_to_be_any_format);
    // OneDNN 3.x: use strides-based memory descriptor constructor
    dnnl::memory::dims dst_strides = {
      dst->stridesOf()[0],
      dst->stridesOf()[dim1],
      rank > 2 ? dst->stridesOf()[dim2] : 1,
      rank > 3 ? dst->stridesOf()[dim3] : 1
    };
    *user_dst_md = dnnl::memory::desc({lrn_src_tz}, type, dst_strides);
  }
}

//////////////////////////////////////////////////////////////////////////
dnnl::engine& getEngine(void* ptr) {
  // -fno-threadsafe-statics: use std::call_once for thread-safe initialization.
  static std::once_flag cacheInitFlag;
  std::call_once(cacheInitFlag, []() {
    // Set primitive cache capacity to 2048 (default is typically 1024)
    // This helps when running inference with repeating tensor shapes
    dnnl::set_primitive_cache_capacity(2048);
  });
  auto eng = reinterpret_cast<dnnl::engine*>(ptr);
  return *eng;
}

void checkPoolingONEDNN(Requirements& reqs, sd::graph::Context& block, sd::NDArray* in, sd::NDArray* out) {
  // replicate OneDNN check that was added since v1.8
  // https://github.com/oneapi-src/oneDNN/blob/master/src/common/pooling.cpp#L108-L110
  // if (str < 1 || dil < 0 || pad_l < 0 || pad_r + str < 0) return invalid_arguments;
  if (in->rankOf() > 4 && block.getIArguments()->size() > 12) {
    // pooling 3D
    sd::LongType kD = INT_ARG(0);            // filter(kernel) depth
    sd::LongType kH = INT_ARG(1);            // filter(kernel) height
    sd::LongType kW = INT_ARG(2);            // filter(kernel) width
    sd::LongType sD = INT_ARG(3);            // strides depth
    sd::LongType sH = INT_ARG(4);            // strides height
    sd::LongType sW = INT_ARG(5);            // strides width
    sd::LongType pD = INT_ARG(6);            // paddings depth
    sd::LongType pH = INT_ARG(7);            // paddings height
    sd::LongType pW = INT_ARG(8);            // paddings width
    sd::LongType dD = INT_ARG(9);            // dilations depth
    sd::LongType dH = INT_ARG(10);           // dilations height
    sd::LongType dW = INT_ARG(11);           // dilations width
    sd::LongType paddingMode = INT_ARG(12);  // 1-SAME,  0-VALID
    // int extraParam0 = INT_ARG(13); // unnecessary for max case, required only for avg and pnorm cases
    int isNCDHW = block.getIArguments()->size() > 14 ? !INT_ARG(14) : 1;  // 1-NDHWC, 0-NCDHW
    reqs.expectEq(makeInfoVariable(in->rankOf(), RANK_MSG_INPUT0), 5) &&
        // stride >=1
        reqs.expectGreaterEq(makeInfoVariable(sD, "strides#Depth"), 1) &&
        reqs.expectGreaterEq(makeInfoVariable(sH, "strides#Height"), 1) &&
        reqs.expectGreaterEq(makeInfoVariable(sW, "strides#Width"), 1) &&
        // dilation >=0
        reqs.expectGreaterEq(makeInfoVariable(dW, "dilation#Depth"), 0) &&
        reqs.expectGreaterEq(makeInfoVariable(dH, "dilation#Height"), 0) &&
        reqs.expectGreaterEq(makeInfoVariable(dW, "dilation#Width"), 0);
    if (reqs) {
      sd::LongType bS, iC, iD, iH, iW, oC, oD, oH,
          oW;  // batch size, input channels, input depth/height/width, output channels, output depth/height/width;
      sd::LongType indIOioC, indIOioD, indWoC, indWiC, indWkD;  // corresponding indexes
      ops::ConvolutionUtils::getSizesAndIndexesConv3d(isNCDHW, 0, *in, *out, bS, iC, iD, iH, iW, oC, oD, oH, oW, indIOioC,
                                                      indIOioD, indWiC, indWoC, indWkD);

      if (paddingMode)  // SAME
        ops::ConvolutionUtils::calcPadding3D(pD, pH, pW, oD, oH, oW, iD, iH, iW, kD, kH, kW, sD, sH, sW, dD, dH, dW);
      // pad_l >=0
      // pad_r + stride must be computed from the EFFECTIVE (dilated) kernel size, matching
      // what poolingONEDNN/poolingBpONEDNN actually build the primitive descriptor with --
      // otherwise this admission check validates a different padding_r than the one that
      // will really be used whenever dilation > 1.
      const sd::LongType eKD = (kD - 1) * dD + 1;
      const sd::LongType eKH = (kH - 1) * dH + 1;
      const sd::LongType eKW = (kW - 1) * dW + 1;
      reqs.expectGreaterEq(makeInfoVariable(pD, "padding_l#Depth"), 0) &&
          reqs.expectGreaterEq(makeInfoVariable(pH, "padding_l#Height"), 0) &&
          reqs.expectGreaterEq(makeInfoVariable(pW, "padding_l#Width"), 0) &&
          // pad_r+ stride
          reqs.expectGreaterEq(makeInfoVariable(((oD - 1) * sD - iD + eKD - pD) + sD, "padding_r#Depth + stride#Depth"),
                               0) &&
          reqs.expectGreaterEq(
              makeInfoVariable(((oH - 1) * sH - iH + eKH - pH) + sH, "padding_r#Height + stride#Height"), 0) &&
          reqs.expectGreaterEq(makeInfoVariable(((oW - 1) * sW - iW + eKW - pW) + sW, "padding_r#Width + stride#Width"),
                               0);
    }
  } else if (block.getIArguments()->size() > 8) {
    const int kH = INT_ARG(0);
    const int kW = INT_ARG(1);
    const int sH = INT_ARG(2);
    const int sW = INT_ARG(3);
    sd::LongType pH = INT_ARG(4);
    sd::LongType pW = INT_ARG(5);
    const int dH = INT_ARG(6);
    const int dW = INT_ARG(7);
    const int paddingMode = INT_ARG(8);
    const int isNCHW = block.getIArguments()->size() > 10 ? !INT_ARG(10) : 1;  // INT_ARG(10): 1-NHWC, 0-NCHW
    reqs.expectEq(makeInfoVariable(in->rankOf(), RANK_MSG_INPUT0), 4) &&
        // stride >=1
        reqs.expectGreaterEq(makeInfoVariable(sH, "strides#Height"), 1) &&
        reqs.expectGreaterEq(makeInfoVariable(sW, "strides#Width"), 1) &&
        // dilation >=0
        reqs.expectGreaterEq(makeInfoVariable(dH, "dilation#Height"), 0) &&
        reqs.expectGreaterEq(makeInfoVariable(dW, "dilation#Width"), 0);
    if (reqs) {
      sd::LongType bS, iC, iD, iH, iW, oC, oD, oH, oW, indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;
      ops::ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, 0, *in, *out, bS, iC, iH, iW, oC, oH, oW, indIOioC, indIiH,
                                                      indWiC, indWoC, indWkH, indOoH);
      if (paddingMode) {
        ops::ConvolutionUtils::calcPadding2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW);
      }
      // pad_l >=0
      // pad_r + stride from the EFFECTIVE (dilated) kernel size -- see the 3D branch above
      // for rationale; keeps this admission check consistent with the real primitive build.
      const sd::LongType eKH = (kH - 1) * dH + 1;
      const sd::LongType eKW = (kW - 1) * dW + 1;
      reqs.expectGreaterEq(makeInfoVariable(pH, "padding_l#Height"), 0) &&
          reqs.expectGreaterEq(makeInfoVariable(pW, "padding_l#Width"), 0) &&
          // pad_r+ stride
          reqs.expectGreaterEq(
              makeInfoVariable(((oH - 1) * sH - iH + eKH - pH) + sH, "padding_r#Height + stride#Height"), 0) &&
          reqs.expectGreaterEq(makeInfoVariable(((oW - 1) * sW - iW + eKW - pW) + sW, "padding_r#Width + stride#Width"),
                               0);
    }
  }
  return;
}

//////////////////////////////////////////////////////////////////////
// Map an sd DataType to the OneDNN memory data_type (f32/bf16/f16; f32 fallback).
dnnl::memory::data_type toDnnlDataType(sd::DataType dt) {
  switch (dt) {
    case sd::DataType::FLOAT32:
      return dnnl::memory::data_type::f32;
    case sd::DataType::BFLOAT16:
      return dnnl::memory::data_type::bf16;
    case sd::DataType::HALF:
      return dnnl::memory::data_type::f16;
    default:
      return dnnl::memory::data_type::f32;
  }
}

//////////////////////////////////////////////////////////////////////
// ISA-aware support gate: f32 always; bf16 needs AVX512_CORE_BF16; f16 needs
// AVX512_CORE_AMX_FP16. Mirrors conv2d/batchnorm's isSupported*Type so that
// unsupported dtypes fall back to the generic kernel instead of crashing.
bool isSupportedEltwiseType(sd::DataType dt) {
  if (dt == sd::DataType::FLOAT32) return true;
  // f64/DOUBLE is intentionally excluded: verified empirically that the oneDNN CPU eltwise
  // primitive cannot create an f64 primitive descriptor (it throws), so DOUBLE must fall back
  // to the generic kernel. (oneDNN reorder/matmul do support f64; the eltwise primitive on CPU
  // does not.) This exclusion is a real library limitation, not an arbitrary narrowing.
  if (dt == sd::DataType::BFLOAT16) {
    dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
    return (isa >= dnnl_cpu_isa_avx512_core_bf16);
  }
  if (dt == sd::DataType::HALF) {
    dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
    return (isa >= dnnl_cpu_isa_avx512_core_amx_fp16);
  }
  return false;
}

//////////////////////////////////////////////////////////////////////
// Generic OneDNN eltwise forward: z = alg(x; alpha, beta).
void eltwiseFwdMKLDNN(NDArray* x, NDArray* z, dnnl::algorithm alg, float alpha, float beta) {
  dnnl::memory::dims shape = *x->getShapeAsFlatVector();

  dnnl::memory::desc x_mkl_md, x_user_md, z_mkl_md, z_user_md;

  x_user_md = x_mkl_md = dnnl::memory::desc(shape, toDnnlDataType(x->dataType()), getFormat(*x));
  setBlockStrides(*x, x_user_md);

  z_user_md = z_mkl_md = dnnl::memory::desc(shape, toDnnlDataType(z->dataType()), getFormat(*z));
  setBlockStrides(*z, z_user_md);

  auto engine = getEngine(LaunchContext::defaultContext()->engine());

  // OneDNN 3.x API: primitive_desc(engine, prop_kind, algorithm, src_md, dst_md, alpha, beta)
  dnnl::eltwise_forward::primitive_desc op_prim_desc(engine, dnnl::prop_kind::forward_inference, alg, x_mkl_md,
                                                     z_mkl_md, alpha, beta);

  std::unordered_map<int, dnnl::memory> args;
  dnnl::stream stream(engine);

  loadDataToMklStream(*x, engine, stream, x_user_md, op_prim_desc.src_desc(), args[DNNL_ARG_SRC]);
  auto z_user_mem =
      loadDataToMklStream(*z, engine, stream, z_user_md, op_prim_desc.dst_desc(), args[DNNL_ARG_DST]);

  dnnl::eltwise_forward(op_prim_desc).execute(stream, args);

  if (op_prim_desc.dst_desc() != z_user_mem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DST], z_user_mem).execute(stream, args[DNNL_ARG_DST], z_user_mem);

  stream.wait();
}

//////////////////////////////////////////////////////////////////////
// Generic OneDNN eltwise backward: dLdx = alg'(x) * dLdz.
void eltwiseBpMKLDNN(NDArray* x, NDArray* dLdz, NDArray* dLdx, dnnl::algorithm alg, float alpha, float beta) {
  dnnl::memory::dims shape = *x->getShapeAsFlatVector();

  dnnl::memory::desc x_mkl_md, x_user_md, dLdx_mkl_md, dLdx_user_md, dLdz_mkl_md, dLdz_user_md;

  x_user_md = x_mkl_md = dnnl::memory::desc(shape, toDnnlDataType(x->dataType()), getFormat(*x));
  setBlockStrides(*x, x_user_md);

  dLdz_user_md = dLdz_mkl_md = dnnl::memory::desc(shape, toDnnlDataType(dLdz->dataType()), getFormat(*dLdz));
  setBlockStrides(*dLdz, dLdz_user_md);

  dLdx_user_md = dLdx_mkl_md = dnnl::memory::desc(shape, toDnnlDataType(dLdx->dataType()), getFormat(*dLdx));
  setBlockStrides(*dLdx, dLdx_user_md);

  auto engine = getEngine(LaunchContext::defaultContext()->engine());

  std::unordered_map<int, dnnl::memory> args;
  dnnl::stream stream(engine);

  // forward hint (OneDNN 3.x): primitive_desc(engine, prop_kind, algorithm, src_md, dst_md, alpha, beta)
  dnnl::eltwise_forward::primitive_desc op_ff_prim_desc(engine, dnnl::prop_kind::forward_training, alg, x_mkl_md,
                                                        x_mkl_md, alpha, beta);

  // backward (OneDNN 3.x): primitive_desc(engine, algorithm, diff_src_md, diff_dst_md, data_md, alpha, beta, hint)
  dnnl::eltwise_backward::primitive_desc op_prim_desc(engine, alg, dLdx_mkl_md, dLdz_mkl_md, x_mkl_md, alpha, beta,
                                                      op_ff_prim_desc);

  loadDataToMklStream(*x, engine, stream, x_user_md, op_prim_desc.src_desc(), args[DNNL_ARG_SRC]);
  loadDataToMklStream(*dLdz, engine, stream, dLdz_user_md, op_prim_desc.diff_dst_desc(), args[DNNL_ARG_DIFF_DST]);
  auto dLdx_user_mem =
      loadDataToMklStream(*dLdx, engine, stream, dLdx_user_md, op_prim_desc.diff_src_desc(), args[DNNL_ARG_DIFF_SRC]);

  dnnl::eltwise_backward(op_prim_desc).execute(stream, args);

  if (op_prim_desc.diff_src_desc() != dLdx_user_mem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DIFF_SRC], dLdx_user_mem).execute(stream, args[DNNL_ARG_DIFF_SRC], dLdx_user_mem);

  stream.wait();
}


}  // namespace onednnUtils
SD_BACKEND_ROOT_INLINE_NAMESPACE_END
}  // namespace sd
