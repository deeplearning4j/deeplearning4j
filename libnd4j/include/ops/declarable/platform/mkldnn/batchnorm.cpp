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
// @author saudet
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <array/NDArrayFactory.h>
#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/helpers/convolutions.h>
#include <system/platform_boilerplate.h>

#include "mkldnnUtils.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
// Get OneDNN data type from NDArray
static dnnl::memory::data_type getOneDnnDataType(DataType dt) {
  switch (dt) {
    case DataType::FLOAT32:
      return dnnl::memory::data_type::f32;
    case DataType::BFLOAT16:
      return dnnl::memory::data_type::bf16;
    case DataType::HALF:
      return dnnl::memory::data_type::f16;
    default:
      return dnnl::memory::data_type::f32;
  }
}

//////////////////////////////////////////////////////////////////////
// Check if data type is supported by OneDNN batchnorm (runtime ISA detection)
static bool isSupportedBatchnormType(DataType dt) {
  if (dt == DataType::FLOAT32) return true;
  if (dt == DataType::BFLOAT16) {
    dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
    return (isa >= dnnl_cpu_isa_avx512_core_bf16);
  }
  if (dt == DataType::HALF) {
    dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
    return (isa >= dnnl_cpu_isa_avx512_core_amx_fp16);
  }
  return false;
}

//////////////////////////////////////////////////////////////////////////
static void batchnormMKLDNN(NDArray* x, NDArray* mean, NDArray* variance, NDArray* weights,
                            NDArray* z, const float epsilon, const bool isNCHW) {
  // unfortunately mkl dnn doesn't support any format (dnnl::memory::format_tag::any) for x

  // x -> 2D:nc, 4D:nchw/nhwc, 5D:ncdhw/ndhwc
  // mean -> 1D [c]
  // variance -> 1D [c]
  // weights 2D [2, c], weights({0,1, 0,0}) contains gamma and weights({1,2, 0,0}) contains beta
  // z(output) - same shape as x

  const int xRank = x->rankOf();

  // Use actual input data type - OneDNN supports f32, bf16, f16 for batch normalization
  dnnl::memory::data_type type = getOneDnnDataType(x->dataType());

  // oneDNN's batch_normalization primitive requires Mean/Variance/ScaleShift to be
  // FLOAT32 regardless of src/dst dtype (oneDNN batch_normalization.md "Data Type
  // Support": Source/Destination accept f32/bf16/f16, but Mean/Variance/ScaleShift
  // are always f32). mean/variance/weights are BF16/HALF here whenever x is
  // (PLATFORM_CHECK requires all inputs to match x's dtype), so when needed we
  // build FLOAT32 shadow copies below for the dnnl::memory bindings only -- this
  // is a contract conversion into the dtype oneDNN actually requires, not a
  // fallback. They are deleted at the end of this function, after execute().
  NDArray* meanF32 = nullptr;
  NDArray* varianceF32 = nullptr;
  NDArray* weightsF32 = nullptr;

  // indicate whether gamma or/and beta are given
  auto flags =
      dnnl::normalization_flags::use_global_stats;  // don't calculate the mean and variance for each mini-batch
  // OneDNN 3.x: use_scale_shift was split into use_scale | use_shift
  if (weights != nullptr) flags |= dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift;

  dnnl::memory::dims dims;
  dnnl::memory::format_tag format;

  const sd::LongType indHW = isNCHW ? 2 : 1;
  const sd::LongType bS = x->sizeAt(0);
  const sd::LongType iC = isNCHW ? x->sizeAt(1) : x->sizeAt(-1);

  int iD, iH, iW;

  if (xRank == 2) {
    dims = {bS, iC};
    format = dnnl::memory::format_tag::nc;
  } else if (xRank == 4) {
    iH = x->sizeAt(indHW);
    iW = x->sizeAt(indHW + 1);
    dims = {bS, iC, iH, iW};
    format = isNCHW ? dnnl::memory::format_tag::nchw : dnnl::memory::format_tag::nhwc;
  } else {  // xRank = 5
    iD = x->sizeAt(indHW);
    iH = x->sizeAt(indHW + 1);
    iW = x->sizeAt(indHW + 2);
    dims = {bS, iC, iD, iH, iW};
    format = isNCHW ? dnnl::memory::format_tag::ncdhw : dnnl::memory::format_tag::ndhwc;
  }

  // memory descriptors for arrays

  // x
  dnnl::memory::desc x_mkl_md = dnnl::memory::desc(dims, type, format);
  dnnl::memory::desc x_user_md = dnnl::memory::desc(dims, type, format);
  onednnUtils::setBlockStrides(*x, x_user_md);

  // z, output
  dnnl::memory::desc z_mkl_md = dnnl::memory::desc(dims, type, dnnl::memory::format_tag::any);
  dnnl::memory::desc z_user_md = dnnl::memory::desc(dims, type, format);
  onednnUtils::setBlockStrides(*z, z_user_md);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());

  // batchnorm forward description (OneDNN 3.x API - no separate desc class)
  dnnl::batch_normalization_forward::primitive_desc op_ff_prim_desc(
      engine, dnnl::prop_kind::forward_inference, x_mkl_md, z_mkl_md, epsilon, flags);

  // arguments (memory buffers) necessary for calculations
  std::unordered_map<int, dnnl::memory> args;

  dnnl::stream stream(engine);

  // provide memory and check whether reorder is required

  // x
  onednnUtils::loadDataToMklStream(*x, engine, stream, x_user_md, op_ff_prim_desc.src_desc(), args[DNNL_ARG_SRC]);

  // z
  auto z_user_mem =
      onednnUtils::loadDataToMklStream(*z, engine, stream, z_user_md, op_ff_prim_desc.dst_desc(), args[DNNL_ARG_DST]);

  // mean
  if (mean->dataType() != DataType::FLOAT32) {
    std::vector<sd::LongType> statsShape = {mean->lengthOf()};
    meanF32 = new NDArray(mean->ordering(), statsShape, DataType::FLOAT32, mean->getContext());
    meanF32->assign(mean);
  }
  auto mean_mkl_mem = dnnl::memory(op_ff_prim_desc.mean_desc(), engine,
                                   const_cast<void*>(meanF32 != nullptr ? meanF32->buffer() : mean->buffer()));
  args[DNNL_ARG_MEAN] = mean_mkl_mem;

  // variance
  if (variance->dataType() != DataType::FLOAT32) {
    std::vector<sd::LongType> statsShape = {variance->lengthOf()};
    varianceF32 = new NDArray(variance->ordering(), statsShape, DataType::FLOAT32, variance->getContext());
    varianceF32->assign(variance);
  }
  auto var_mkl_mem =
      dnnl::memory(op_ff_prim_desc.variance_desc(), engine,
                   const_cast<void*>(varianceF32 != nullptr ? varianceF32->buffer() : variance->buffer()));
  args[DNNL_ARG_VARIANCE] = var_mkl_mem;

  // gamma and beta if they are present.
  // OneDNN 3.x split the legacy combined use_scale_shift weights buffer into separate
  // DNNL_ARG_SCALE / DNNL_ARG_SHIFT arguments (dnnl_types.h: "A special mnemonic for
  // scale/shift argument of normalization primitives" -- this applies to ALL
  // normalization primitives, not just layer_norm; see layer_norm.cpp's identical
  // DNNL_ARG_SCALE/DNNL_ARG_SHIFT usage for the sibling primitive). `weights` here is
  // the combined [2, iC] buffer built by PLATFORM_IMPL: row 0 is gamma (scale), row 1
  // is beta (shift), contiguous in C order. Passing it as a single DNNL_ARG_WEIGHTS
  // buffer (the old 2.x use_scale_shift contract) does not match what the
  // use_scale|use_shift-flagged primitive expects at execute() time -- the primitive
  // descriptor is created successfully (the flags are valid), but execute() then fails
  // with "could not execute a primitive" because the args map is missing the args the
  // primitive actually needs (DNNL_ARG_SCALE/DNNL_ARG_SHIFT) and has an extra one it
  // doesn't (DNNL_ARG_WEIGHTS).
  if (weights != nullptr) {
    dnnl::memory::desc scale_md = op_ff_prim_desc.query_md(dnnl::query::exec_arg_md, DNNL_ARG_SCALE);
    dnnl::memory::desc shift_md = op_ff_prim_desc.query_md(dnnl::query::exec_arg_md, DNNL_ARG_SHIFT);

    if (weights->dataType() != DataType::FLOAT32) {
      std::vector<sd::LongType> wShape = {2, iC};
      weightsF32 = new NDArray(weights->ordering(), wShape, DataType::FLOAT32, weights->getContext());
      weightsF32->assign(weights);
    }
    NDArray* scaleShift = weightsF32 != nullptr ? weightsF32 : weights;

    void* gammaPtr = const_cast<void*>(scaleShift->buffer());
    void* betaPtr = scaleShift->bufferWithOffset(iC);

    auto scale_mem = dnnl::memory(scale_md, engine, gammaPtr);
    args[DNNL_ARG_SCALE] = scale_mem;

    auto shift_mem = dnnl::memory(shift_md, engine, betaPtr);
    args[DNNL_ARG_SHIFT] = shift_mem;
  }

  // run calculations
  dnnl::batch_normalization_forward(op_ff_prim_desc).execute(stream, args);

  // reorder outputs if necessary
  if (op_ff_prim_desc.dst_desc() != z_user_mem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DST], z_user_mem).execute(stream, args[DNNL_ARG_DST], z_user_mem);

  stream.wait();

  delete meanF32;
  delete varianceF32;
  delete weightsF32;
}

//////////////////////////////////////////////////////////////////////////
static void batchnormBpMKLDNN(NDArray* x, NDArray* mean, NDArray* variance, NDArray* dLdO,
                              NDArray* weights, NDArray* dLdI, NDArray* dLdW, const float epsilon,
                              const bool isNCHW) {
  // unfortunately mkl dnn doesn't support any format (dnnl::memory::format_tag::any) for x

  // x -> 2D:nc, 4D:nchw/nhwc, 5D:ncdhw/ndhwc
  // mean -> 1D [c]
  // variance -> 1D [c]
  // dLdO - same shape as x
  // weights 2D [2, c], weights({0,1, 0,0}) contains gamma and weights({1,2, 0,0}) contains beta
  // dLdI - same shape as x
  // dLdW - same shape as weights, dLdW({0,1, 0,0}) contains grad_gamma and dLdW({1,2, 0,0}) contains grad_beta

  const sd::LongType xRank = x->rankOf();

  // Use actual input data type - OneDNN supports f32, bf16, f16 for batch normalization backward
  dnnl::memory::data_type type = getOneDnnDataType(x->dataType());

  // Same oneDNN f32-only Mean/Variance/ScaleShift contract as the forward pass
  // (see batchnormMKLDNN() above). mean/variance/weights stay at x's dtype
  // throughout this function because the manual second-order correction terms
  // below broadcast them against x-dtype arrays (xMinusMean, dfdm, dfdv, ...);
  // these FLOAT32 shadows exist only to satisfy the primitive's exec args and
  // are deleted right after execute()/stream.wait(), before that manual math
  // runs. dLdW is allocated FLOAT32 by the caller already (it is write-only
  // here, so no shadow is needed for it).
  NDArray* meanF32 = nullptr;
  NDArray* varianceF32 = nullptr;
  NDArray* weightsF32 = nullptr;

  // indicate whether gamma or/and beta are given
  auto flags =
      dnnl::normalization_flags::use_global_stats;  // don't calculate the mean and variance for each mini-batch
  // OneDNN 3.x: use_scale_shift was split into use_scale | use_shift
  if (weights != nullptr) flags |= dnnl::normalization_flags::use_scale | dnnl::normalization_flags::use_shift;

  dnnl::memory::dims dims;
  dnnl::memory::format_tag format;

  const sd::LongType indHW = isNCHW ? 2 : 1;
  const sd::LongType bS = x->sizeAt(0);
  const sd::LongType iC = isNCHW ? x->sizeAt(1) : x->sizeAt(-1);

  sd::LongType iD, iH, iW;

  if (xRank == 2) {
    dims = {bS, iC};
    format = dnnl::memory::format_tag::nc;
  } else if (xRank == 4) {
    iH = x->sizeAt(indHW);
    iW = x->sizeAt(indHW + 1);
    dims = {bS, iC, iH, iW};
    format = isNCHW ? dnnl::memory::format_tag::nchw : dnnl::memory::format_tag::nhwc;
  } else {  // xRank = 5
    iD = x->sizeAt(indHW);
    iH = x->sizeAt(indHW + 1);
    iW = x->sizeAt(indHW + 2);
    dims = {bS, iC, iD, iH, iW};
    format = isNCHW ? dnnl::memory::format_tag::ncdhw : dnnl::memory::format_tag::ndhwc;
  }

  // memory descriptors for arrays

  // x
  dnnl::memory::desc x_mkl_md = dnnl::memory::desc(dims, type, format);
  dnnl::memory::desc x_user_md = dnnl::memory::desc(dims, type, format);
  onednnUtils::setBlockStrides(*x, x_user_md);

  // dLdO
  dnnl::memory::desc dLdO_mkl_md = dnnl::memory::desc(dims, type, dnnl::memory::format_tag::any);
  dnnl::memory::desc dLdO_user_md = dnnl::memory::desc(dims, type, format);
  onednnUtils::setBlockStrides(*dLdO, dLdO_user_md);

  // dLdI
  dnnl::memory::desc dLdI_mkl_md = dnnl::memory::desc(dims, type, dnnl::memory::format_tag::any);
  dnnl::memory::desc dLdI_user_md = dnnl::memory::desc(dims, type, format);
  onednnUtils::setBlockStrides(*dLdI, dLdI_user_md);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());

  // batchnorm forward description (OneDNN 3.x API - no separate desc class)
  // Forward pass primitive_desc is needed as a hint for backward
  dnnl::batch_normalization_forward::primitive_desc op_ff_prim_desc(
      engine, dnnl::prop_kind::forward_training, x_mkl_md, dLdO_mkl_md, epsilon, flags);

  // batchnorm backprop description (OneDNN 3.x API)
  dnnl::batch_normalization_backward::primitive_desc op_bp_prim_desc(
      engine, dnnl::prop_kind::backward, dLdI_mkl_md, dLdO_mkl_md, x_mkl_md, epsilon, flags, op_ff_prim_desc);

  // arguments (memory buffers) necessary for calculations
  std::unordered_map<int, dnnl::memory> args;

  dnnl::stream stream(engine);

  // provide memory and check whether reorder is required

  // x
  onednnUtils::loadDataToMklStream(*x, engine, stream, x_user_md, op_bp_prim_desc.src_desc(), args[DNNL_ARG_SRC]);

  // dLdO
  onednnUtils::loadDataToMklStream(*dLdO, engine, stream, dLdO_user_md, op_bp_prim_desc.diff_dst_desc(),
                                   args[DNNL_ARG_DIFF_DST]);

  // mean
  if (mean->dataType() != DataType::FLOAT32) {
    std::vector<sd::LongType> statsShape = {mean->lengthOf()};
    meanF32 = new NDArray(mean->ordering(), statsShape, DataType::FLOAT32, mean->getContext());
    meanF32->assign(mean);
  }
  auto mean_mkl_mem = dnnl::memory(op_bp_prim_desc.mean_desc(), engine,
                                   const_cast<void*>(meanF32 != nullptr ? meanF32->buffer() : mean->buffer()));
  args[DNNL_ARG_MEAN] = mean_mkl_mem;

  // variance
  if (variance->dataType() != DataType::FLOAT32) {
    std::vector<sd::LongType> statsShape = {variance->lengthOf()};
    varianceF32 = new NDArray(variance->ordering(), statsShape, DataType::FLOAT32, variance->getContext());
    varianceF32->assign(variance);
  }
  auto var_mkl_mem =
      dnnl::memory(op_bp_prim_desc.variance_desc(), engine,
                   const_cast<void*>(varianceF32 != nullptr ? varianceF32->buffer() : variance->buffer()));
  args[DNNL_ARG_VARIANCE] = var_mkl_mem;

  // dLdI
  auto dLdI_user_mem = onednnUtils::loadDataToMklStream(*dLdI, engine, stream, dLdI_user_md,
                                                        op_bp_prim_desc.diff_src_desc(), args[DNNL_ARG_DIFF_SRC]);

  // gamma and the gamma/beta gradients if they are present.
  // Same OneDNN 3.x use_scale|use_shift split as the forward pass above: the combined
  // DNNL_ARG_WEIGHTS/DNNL_ARG_DIFF_WEIGHTS contract is the old 2.x use_scale_shift
  // convention and does not match this primitive's actual execute() args.
  // Beta is not a backward input: batch_normalization_bwd_pd_t::n_inputs() is
  // 4 + workspace + use_scale(), so passing DNNL_ARG_SHIFT makes execute() fail its
  // input count check.
  if (weights != nullptr) {
    dnnl::memory::desc scale_md = op_bp_prim_desc.query_md(dnnl::query::exec_arg_md, DNNL_ARG_SCALE);
    dnnl::memory::desc diffScale_md = op_bp_prim_desc.query_md(dnnl::query::exec_arg_md, DNNL_ARG_DIFF_SCALE);
    dnnl::memory::desc diffShift_md = op_bp_prim_desc.query_md(dnnl::query::exec_arg_md, DNNL_ARG_DIFF_SHIFT);

    // weights (gamma/beta) is read-only here; build an FLOAT32 shadow when it
    // isn't already FLOAT32. dLdW is write-only and is already allocated
    // FLOAT32 by the caller (PLATFORM_IMPL(batchnorm_bp)), so it needs no shadow.
    if (weights->dataType() != DataType::FLOAT32) {
      std::vector<sd::LongType> wShape = {2, iC};
      weightsF32 = new NDArray(weights->ordering(), wShape, DataType::FLOAT32, weights->getContext());
      weightsF32->assign(weights);
    }
    NDArray* scaleShift = weightsF32 != nullptr ? weightsF32 : weights;

    void* gammaPtr = const_cast<void*>(scaleShift->buffer());
    void* dLdGammaPtr = dLdW->buffer();
    void* dLdBetaPtr = dLdW->bufferWithOffset(iC);

    auto scale_mem = dnnl::memory(scale_md, engine, gammaPtr);
    args[DNNL_ARG_SCALE] = scale_mem;

    auto diffScale_mem = dnnl::memory(diffScale_md, engine, dLdGammaPtr);
    args[DNNL_ARG_DIFF_SCALE] = diffScale_mem;

    auto diffShift_mem = dnnl::memory(diffShift_md, engine, dLdBetaPtr);
    args[DNNL_ARG_DIFF_SHIFT] = diffShift_mem;
  }

  // run calculations
  dnnl::batch_normalization_backward(op_bp_prim_desc).execute(stream, args);

  // reorder outputs if necessary
  if (op_bp_prim_desc.diff_src_desc() != dLdI_user_mem.get_desc())
    dnnl::reorder(args[DNNL_ARG_DIFF_SRC], dLdI_user_mem).execute(stream, args[DNNL_ARG_DIFF_SRC], dLdI_user_mem);

  stream.wait();

  // The FLOAT32 shadows were only needed to satisfy the primitive's exec args
  // above; the manual second-order correction math below uses the original
  // (possibly BF16/HALF) mean/variance/weights parameters directly.
  delete meanF32;
  delete varianceF32;
  delete weightsF32;

  // notations:
  // f = g * (gamma * ((x - m) / (v + eps)^0.5) + beta) -> means dLdO * ff_output
  // g = dLdO
  // stdInv = 1 / (v + eps)^0.5
  // N - batch size (product of spatial dimensions)

  // formula for full derivative with respect to input (x)
  // dLdI = dfdx + dfdm*dmdx + dfdv*(dvdm*dmdx + dvdx)

  // !!! MKL CALCULATES ONLY FIRST TERM dfdx, SO WE SHOULD CALCULATE TERM (dfdm*dmdx + dfdv*(dvdm*dmdx + dvdx)) BY
  // OURSELF !!!

  // dfdm = -gamma*stdInv*g_sum;
  // dmdx  = 1/N;
  // dvdx  = 2 *  (x - m) / N
  // dvdm  = -2 * [(x - m)]_sum / N
  // dfdv  = -0.5 * [g*(x - m)]_sum * stdInv^3, drop gamma here for calc convenience

  // finally:
  // dLdI = dfdm / N + (2/N) * dfdv * (dvdm/2  + (x - m))
  // dLdI = gamma * (  stdInv * -g_sum/N + (2/N) * dfdv * (dvdm/2  + (x - m))  )

  std::vector<sd::LongType> axes = isNCHW ? std::vector<sd::LongType>{1} : std::vector<sd::LongType>{xRank - 1};
  std::vector<sd::LongType>* excludedAxes = ShapeUtils::evalDimsToExclude(x->rankOf(), axes.size(), axes.data());

  // inversed batch size 1 / N
  const auto Ninv = 1.f * mean->lengthOf() / x->lengthOf();

  // Every temporary below is a fresh ulike() allocation: the NDArray copy constructor
  // makes a non-owning view of its source, so building these from x/mean/variance would
  // write the intermediate results into the op's inputs.

  // x - mean
  NDArray* xMinusMean = x->ulike();
  x->applyBroadcast(sd::broadcast::Subtract, &axes, mean, xMinusMean);

  // stdInv
  NDArray* stdInv = *variance + epsilon;
  stdInv->applyTransform(transform::Reciprocal, stdInv);  // 1 / (variance + epsilon)
  stdInv->applyTransform(transform::Sqrt, stdInv);        // 1 / (variance + epsilon)^0.5

  // dfdm / N
  NDArray* dfdm = dLdO->reduceAlongDimension(sd::reduce::Sum, excludedAxes);
  *dfdm *= *stdInv;
  *dfdm *= -Ninv;

  // dvdm / 2
  NDArray* dvdm = mean->ulike();
  xMinusMean->reduceAlongDimension(sd::reduce::Sum, dvdm, excludedAxes);
  *dvdm *= -Ninv;

  // (2/N)*dfdv
  NDArray* dfdv = variance->ulike();
  NDArray* temp = *xMinusMean * *dLdO;
  temp->reduceAlongDimension(sd::reduce::Sum, dfdv, excludedAxes);
  delete temp;
  NDArray* stdInvCubed = *stdInv * *stdInv;
  *stdInvCubed *= *stdInv;
  *dfdv *= *stdInvCubed;
  delete stdInvCubed;
  *dfdv *= -Ninv;

  // dvdm/2  + (x - m)
  xMinusMean->applyBroadcast(sd::broadcast::Add, &axes, dvdm, xMinusMean);
  // dfdv * (dvdm/2  + (x - m))
  xMinusMean->applyBroadcast(sd::broadcast::Multiply, &axes, dfdv, xMinusMean);
  // add dfdm / N
  xMinusMean->applyBroadcast(sd::broadcast::Add, &axes, dfdm, xMinusMean);
  // * gamma; without gamma/beta (weights == nullptr) gamma is 1
  if (weights != nullptr) {
    NDArray* gamma = (*weights)({0, 1, 0, 0});
    xMinusMean->applyBroadcast(sd::broadcast::Multiply, &axes, gamma, xMinusMean);
    delete gamma;
  }

  *dLdI += *xMinusMean;

  delete xMinusMean;
  delete stdInv;
  delete dfdm;
  delete dvdm;
  delete dfdv;
  delete excludedAxes;
}

PLATFORM_IMPL(batchnorm, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);     // 2D:nc, 4D:nchw/nhwc, 5D:ncdhw/ndhwc
  auto mean = INPUT_VARIABLE(1);      // [c]
  auto variance = INPUT_VARIABLE(2);  // [c]
  NDArray* gamma = nullptr;           // [c]
  NDArray* beta = nullptr;            // [c]

  auto output = OUTPUT_VARIABLE(0);  // same shape as input

  const bool applyScale = (bool)INT_ARG(0);
  const bool applyOffset = (bool)INT_ARG(1);
  const double epsilon = T_ARG(0);

  if (applyScale) gamma = INPUT_VARIABLE(3);
  if (applyOffset) beta = INPUT_VARIABLE(3 + (int)applyScale);

  const int numOfIntArgs = block.getIArguments()->size();
  const sd::LongType inRank = input->rankOf();

  // get axes args to normalize input array over
  std::vector<sd::LongType> axes;
  if (numOfIntArgs > 2)
    for (int i = 2; i < numOfIntArgs; ++i) axes.push_back(INT_ARG(i));
  else
    axes.push_back(inRank - 1);  // default dimension to reduce along is last dimension

  const sd::LongType numOfAxes = axes.size();
  REQUIRE_TRUE(numOfAxes == 1, 0,
               "BATCHNORM_MKLDNN op: mkl dnn library supports only one axis which represents channel dimension, but "
               "got %i axes instead!",
               numOfAxes);
  REQUIRE_TRUE(inRank == 2 || inRank == 4 || inRank == 5, 0,
               "BATCHNORM_MKLDNN op: possible values for rank of input array are 2, 4 or 5, but got %i instead!",
               inRank);
  REQUIRE_TRUE(mean->rankOf() == 1 && mean->sizeAt(0) == input->sizeAt(axes[0]), 0,
               "BATCHNORM_MKLDNN op: wrong shape of mean array, expected is [%lld], but got %s instead !",
               input->sizeAt(axes[0]), ShapeUtils::shapeAsString(mean).c_str());
  REQUIRE_TRUE(variance->rankOf() == 1 && variance->sizeAt(0) == input->sizeAt(axes[0]), 0,
               "BATCHNORM_MKLDNN op: wrong shape of variance array, expected is [%lld], but got %s instead !",
               input->sizeAt(axes[0]), ShapeUtils::shapeAsString(variance).c_str());
  if (gamma != nullptr)
    REQUIRE_TRUE(gamma->rankOf() == 1 && gamma->sizeAt(0) == input->sizeAt(axes[0]), 0,
                 "BATCHNORM_MKLDNN op: wrong shape of gamma array, expected is [%lld], but got %s instead !",
                 input->sizeAt(axes[0]), ShapeUtils::shapeAsString(gamma).c_str());
  if (beta != nullptr)
    REQUIRE_TRUE(beta->rankOf() == 1 && beta->sizeAt(0) == input->sizeAt(axes[0]), 0,
                 "BATCHNORM_MKLDNN op: wrong shape of beta array, expected is [%lld], but got %s instead !",
                 input->sizeAt(axes[0]), ShapeUtils::shapeAsString(beta).c_str());

  // types of all input arrays should be the same (except dLdO)
  for (size_t i = 1; i < block.width() - 1; ++i)
    REQUIRE_TRUE(INPUT_VARIABLE(0)->dataType() == INPUT_VARIABLE(i)->dataType(), 0,
                 "BATCHNORM_MKLDNN op: types of all input arrays should be the same !");

  NDArray* weights = nullptr;

  if (applyScale || applyOffset) {
    std::vector<sd::LongType > shape = {2, input->sizeAt(axes[0])};
    // Always 'c': batchnormMKLDNN reads gamma at buffer() and beta at bufferWithOffset(iC).
    weights = new NDArray('c', shape, input->dataType());

    NDArray *weightsFirst = (*weights)({0, 1, 0, 0});
    NDArray *weightsSecond = (*weights)({1, 2, 0, 0});

    if (applyScale)
      weightsFirst->assign(gamma);
    else {
      sd::LongType scalarVal = 1;
      weightsFirst->assign(scalarVal);
    }
    // Not assign(0): a literal 0 binds to assign(NDArray*) as a null source (see gather_bp.cpp).
    if (applyOffset)
      weightsSecond->assign(beta);
    else
      weightsSecond->nullify();

    delete weightsFirst;
    delete weightsSecond;
  }

  const bool isNCHW = !(axes[0] == inRank - 1 && inRank > 2);

  batchnormMKLDNN(input, mean, variance, weights, output, epsilon, isNCHW);

  delete weights;

  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(batchnorm, ENGINE_ONEDNN) {
  auto input = INPUT_VARIABLE(0);     // 2D:nc, 4D:nchw/nhwc, 5D:ncdhw/ndhwc
  auto mean = INPUT_VARIABLE(1);      // [c]
  auto variance = INPUT_VARIABLE(2);  // [c]
  NDArray* gamma = nullptr;           // [c]
  NDArray* beta = nullptr;            // [c]

  auto output = OUTPUT_VARIABLE(0);  // same shape as input

  const bool applyScale = (bool)INT_ARG(0);
  const bool applyOffset = (bool)INT_ARG(1);

  if (applyScale) gamma = INPUT_VARIABLE(3);
  if (applyOffset) beta = INPUT_VARIABLE(3 + (int)applyScale);

  const int numOfIntArgs = block.getIArguments()->size();
  std::vector<sd::LongType> axes;
  if (numOfIntArgs > 2)
    for (int i = 2; i < numOfIntArgs; ++i) axes.push_back(INT_ARG(i));
  else
    axes.push_back(input->rankOf() - 1);  // default dimension to reduce along is last dimension

  const int inRank = input->rankOf();

  Requirements req("ONEDNN BATCHNORM OP");
  req.expectEq(makeInfoVariable(axes.size(), "axes.size()"), 1) &&
      req.expectIn(makeInfoVariable(axes[0], "axes#0"), {1, inRank - 1}) &&
      req.expectIn(makeInfoVariable(inRank, RANK_MSG_INPUT0), {2, 4, 5}) &&
      req.expectTrue(makeInfoVariable(isSupportedBatchnormType(input->dataType()), TYPE_MSG_INPUT0),
                     "Must be FLOAT32, BFLOAT16, or HALF") &&
      req.expectTrue(makeInfoVariable(isSupportedBatchnormType(output->dataType()), TYPE_MSG_OUTPUT),
                     "Must be FLOAT32, BFLOAT16, or HALF") &&
      req.expectTrue(makeInfoVariable(
                         [input, mean, variance, gamma, beta, output] {
                           DataType inputType = input->dataType();
                           DataType meanType = mean->dataType();
                           DataType varType = variance->dataType();
                           DataType gammaType = gamma != nullptr ? gamma->dataType() : inputType;
                           DataType betaType = beta != nullptr ? beta->dataType() : inputType;
                           DataType outType = output->dataType();
                           // All types should match the input type
                           return (meanType == inputType && varType == inputType &&
                                   gammaType == inputType && betaType == inputType && outType == inputType);
                         },
                         TYPECHECK_MSG),
                     "All inputs must have same data type");
  req.logTheSuccess();
  return req;
}


//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(batchnorm_bp, ENGINE_ONEDNN) {
  NDArray* input = INPUT_VARIABLE(0);                 // 2D:nc, 4D:nchw/nhwc, 5D:ncdhw/ndhwc
  NDArray* mean = INPUT_VARIABLE(1);                  // [c]
  NDArray* variance = INPUT_VARIABLE(2);              // [c]
  NDArray* gamma = nullptr;                           // [c]
  NDArray* beta = nullptr;                            // [c]
  NDArray* dLdO = INPUT_VARIABLE(block.width() - 1);  // same as input

  NDArray* dLdI = OUTPUT_VARIABLE(0);  // same as input
  NDArray* dLdM = OUTPUT_VARIABLE(1);  // [c]
  NDArray* dLdV = OUTPUT_VARIABLE(2);  // [c]
  NDArray* dLdG = nullptr;             // [c]
  NDArray* dLdB = nullptr;             // [c]

  const bool applyScale = (bool)INT_ARG(0);
  const bool applyOffset = (bool)INT_ARG(1);
  const float epsilon = T_ARG(0);

  if (applyScale) {
    gamma = INPUT_VARIABLE(3);
    dLdG = OUTPUT_VARIABLE(3);
  }
  if (applyOffset) {
    beta = INPUT_VARIABLE(3 + (sd::LongType)applyScale);
    dLdB = OUTPUT_VARIABLE(3 + (sd::LongType)applyScale);
  }

  const int numOfIntArgs = block.getIArguments()->size();
  const int inRank = input->rankOf();

  // get axes args to normalize input array over
  std::vector<sd::LongType> axes;
  if (numOfIntArgs > 2)
    for (int i = 2; i < numOfIntArgs; ++i) axes.push_back(INT_ARG(i));
  else
    axes.push_back(inRank - 1);  // default dimension to reduce along is last dimension

  const int numOfAxes = axes.size();
  REQUIRE_TRUE(numOfAxes == 1, 0,
               "BATCHNORM_BP_MKLDNN op: mkl dnn library supports only one axis which represents channel dimension, but "
               "got %i axes instead!",
               numOfAxes);
  REQUIRE_TRUE(inRank == 2 || inRank == 4 || inRank == 5, 0,
               "BATCHNORM_BP_MKLDNN op: possible values for rank of input array are 2, 4 or 5, but got %i instead!",
               inRank);
  REQUIRE_TRUE(input->isSameShape(dLdO), 0,
               "BATCHNORM_BP_MKLDNN op: wrong shape of gradients array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(input).c_str(), ShapeUtils::shapeAsString(dLdO).c_str());
  REQUIRE_TRUE(mean->rankOf() == 1 && mean->sizeAt(0) == input->sizeAt(axes[0]), 0,
               "BATCHNORM_BP_MKLDNN op: wrong shape of mean array, expected is [%lld], but got %s instead !",
               input->sizeAt(axes[0]), ShapeUtils::shapeAsString(mean).c_str());
  REQUIRE_TRUE(variance->rankOf() == 1 && variance->sizeAt(0) == input->sizeAt(axes[0]), 0,
               "BATCHNORM_BP_MKLDNN op: wrong shape of variance array, expected is [%lld], but got %s instead !",
               input->sizeAt(axes[0]), ShapeUtils::shapeAsString(variance).c_str());
  if (gamma != nullptr)
    REQUIRE_TRUE(gamma->rankOf() == 1 && gamma->sizeAt(0) == input->sizeAt(axes[0]), 0,
                 "BATCHNORM_BP_MKLDNN op: wrong shape of gamma array, expected is [%lld], but got %s instead !",
                 input->sizeAt(axes[0]), ShapeUtils::shapeAsString(gamma).c_str());
  if (beta != nullptr)
    REQUIRE_TRUE(beta->rankOf() == 1 && beta->sizeAt(0) == input->sizeAt(axes[0]), 0,
                 "BATCHNORM_BP_MKLDNN op: wrong shape of beta array, expected is [%lld], but got %s instead !",
                 input->sizeAt(axes[0]), ShapeUtils::shapeAsString(beta).c_str());

  // types of all input arrays should be the same
  for (size_t i = 1; i < block.width() - 1; ++i)
    REQUIRE_TRUE(INPUT_VARIABLE(0)->dataType() == INPUT_VARIABLE(i)->dataType(), 0,
                 "BATCHNORM_BP_MKLDNN op: types of all input arrays should be the same !");

  NDArray *weights = nullptr, *dLdW = nullptr;

  if (applyScale || applyOffset) {
    sd::LongType scalar = 1;
    std::vector<sd::LongType> shape =  {2, input->sizeAt(axes[0])};
    // `weights` (gamma/beta) keeps input->dataType(): batchnormBpMKLDNN's manual
    // second-order correction terms below the primitive call broadcast a gamma
    // sub-view of `weights` against `xMinusMean` (x's dtype), so `weights` must
    // stay dtype-consistent with x/dLdO/dLdI -- promoting it to FLOAT32 here would
    // just move the oneDNN scale/shift f32 contract violation into a mixed-dtype
    // broadcast instead of fixing it. batchnormBpMKLDNN() builds its own local
    // FLOAT32 shadow of the gamma/beta values for the dnnl::memory scale/shift
    // wiring instead.
    //
    // `dLdW` (diff_scale/diff_shift) is write-only from the primitive's
    // perspective -- nothing in batchnormBpMKLDNN's manual math reads it back --
    // so it can be FLOAT32 directly here, matching oneDNN's diff_scale/diff_shift
    // contract with no shadow temporary needed. dLdG/dLdB's assign() below casts
    // it back down to their real (possibly BF16/HALF) dtype.
    // Always 'c': batchnormBpMKLDNN reads gamma at buffer() and writes the gamma/beta
    // gradients at buffer() and bufferWithOffset(iC).
    weights = new NDArray('c', shape, input->dataType());
    dLdW = new NDArray('c', shape, DataType::FLOAT32);

    NDArray *weightsFirst = (*weights)({0, 1, 0, 0});
    NDArray *weightsSecond = (*weights)({1, 2, 0, 0});

    if (applyScale)
      weightsFirst->assign(gamma);
    else
      weightsFirst->assign(scalar);
    // Not assign(0): a literal 0 binds to assign(NDArray*) as a null source (see gather_bp.cpp).
    if (applyOffset)
      weightsSecond->assign(beta);
    else
      weightsSecond->nullify();

    delete weightsFirst;
    delete weightsSecond;
  }

  const bool isNCHW = !(axes[0] == inRank - 1 && inRank > 2);

  if (shape::strideDescendingCAscendingF(dLdO->shapeInfo()))
    batchnormBpMKLDNN(input, mean, variance, dLdO, weights, dLdI, dLdW, epsilon, isNCHW);
  else {
    NDArray* dupped = dLdO->dup();
    batchnormBpMKLDNN(input, mean, variance, dupped, weights, dLdI, dLdW, epsilon, isNCHW);
    delete dupped;
  }
  *dLdM = 0;
  *dLdV = 0;

  if (applyScale || applyOffset) {
    if (applyScale) {
      NDArray *dLdWFirst = (*dLdW)({0, 1, 0, 0});
      dLdG->assign(dLdWFirst);
      delete dLdWFirst;
    }
    if (applyOffset)  {
      NDArray *dLdWSecond = (*dLdW)({1, 2, 0, 0});
      dLdB->assign(dLdWSecond);
      delete dLdWSecond;
    }

    delete weights;
    delete dLdW;
  }

  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(batchnorm_bp, ENGINE_ONEDNN) {
  NDArray* input = INPUT_VARIABLE(0);                 // 2D:nc, 4D:nchw, 5D:ncdhw
  NDArray* mean = INPUT_VARIABLE(1);                  // [c]
  NDArray* variance = INPUT_VARIABLE(2);              // [c]
  NDArray* dLdO = INPUT_VARIABLE(block.width() - 1);  // same as input, after the optional gamma/beta
  NDArray* gamma = nullptr;                           // [c]
  NDArray* beta = nullptr;                            // [c]

  NDArray* dLdI = OUTPUT_VARIABLE(0);  // same as input
  NDArray* dLdM = OUTPUT_VARIABLE(1);  // [c]
  NDArray* dLdV = OUTPUT_VARIABLE(2);  // [c]
  NDArray* dLdG = nullptr;             // [c]
  NDArray* dLdB = nullptr;             // [c]

  const bool applyScale = (bool)INT_ARG(0);
  const bool applyOffset = (bool)INT_ARG(1);

  if (applyScale) {
    gamma = INPUT_VARIABLE(3);
    dLdG = OUTPUT_VARIABLE(3);
  }
  if (applyOffset) {
    beta = INPUT_VARIABLE(3 + (sd::LongType)applyScale);
    dLdB = OUTPUT_VARIABLE(3 + (sd::LongType)applyScale);
  }

  const int numOfIntArgs = block.getIArguments()->size();
  std::vector<sd::LongType> axes;
  if (numOfIntArgs > 2)
    for (int i = 2; i < numOfIntArgs; ++i) axes.push_back(INT_ARG(i));
  else
    axes.push_back(input->rankOf() - 1);  // default dimension to reduce along is last dimension

  const sd::LongType inRank = input->rankOf();
  std::vector<sd::LongType> shape =  {1, inRank - 1};
  Requirements req("ONEDNN BATCHNORM_BP OP");
  req.expectEq(makeInfoVariable(axes.size(), "axes.size()"), 1) &&
      req.expectIn(makeInfoVariable(inRank, RANK_MSG_INPUT0), {2, 4, 5}) &&
      req.expectTrue(makeInfoVariable(isSupportedBatchnormType(input->dataType()), TYPE_MSG_INPUT0),
                     "Must be FLOAT32, BFLOAT16, or HALF") &&
      req.expectTrue(makeInfoVariable(isSupportedBatchnormType(dLdO->dataType()), TYPE_MSG_INPUT),
                     "Must be FLOAT32, BFLOAT16, or HALF") &&
      req.expectTrue(makeInfoVariable(
                         [input, mean, variance, dLdO, gamma, beta, dLdG, dLdB, dLdI] {
                           DataType inputType = input->dataType();
                           DataType meanType = mean->dataType();
                           DataType varType = variance->dataType();
                           DataType dLdOType = dLdO->dataType();
                           DataType gammaType = gamma != nullptr ? gamma->dataType() : inputType;
                           DataType betaType = beta != nullptr ? beta->dataType() : inputType;

                           DataType dLdIType = dLdI->dataType();
                           DataType dLdGType = gamma != nullptr ? dLdG->dataType() : inputType;
                           DataType dLdBType = beta != nullptr ? dLdB->dataType() : inputType;
                           // All types should match the input type
                           return (meanType == inputType && varType == inputType && dLdOType == inputType &&
                                   gammaType == inputType && betaType == inputType &&
                                   dLdIType == inputType && dLdGType == inputType && dLdBType == inputType);
                         },
                         TYPECHECK_MSG),
                     "All inputs must have same data type");
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
