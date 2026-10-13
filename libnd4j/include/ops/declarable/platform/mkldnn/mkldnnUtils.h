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

#ifndef DEV_TESTS_MKLDNNUTILS_H
#define DEV_TESTS_MKLDNNUTILS_H

#include <array/NDArray.h>
#include <graph/Context.h>
#include <helpers/MKLDNNStream.h>
#include <legacy/NativeOps.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>
#include "OnednnVersionProvider.h"
static sd::ops::platforms::VersionProviderRegistrar legacyOnednnVersion(
    sd::ops::platforms::HelperNames::ONEDNN,
    sd::ops::platforms::onednn::OnednnVersionProvider::getInfo);

#include <dnnl.hpp>

using namespace samediff;

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
// No namespace wrap here: DECLARE_PLATFORM/PLATFORM_IMPL open the backend
// inline namespace themselves (platform_boilerplate.h). Wrapping the list a
// second time nests SD_NS inside SD_NS and makes every unqualified SD_NS
// reference ambiguous.
/**
 * Here we actually declare our platform helpers
 */
DECLARE_PLATFORM(conv2d, ENGINE_ONEDNN);

DECLARE_PLATFORM(conv2d_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(avgpool2d, ENGINE_ONEDNN);

DECLARE_PLATFORM(avgpool2d_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(maxpool2d, ENGINE_ONEDNN);

DECLARE_PLATFORM(maxpool2d_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(conv3dnew, ENGINE_ONEDNN);

DECLARE_PLATFORM(conv3dnew_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(maxpool3dnew, ENGINE_ONEDNN);

DECLARE_PLATFORM(maxpool3dnew_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(avgpool3dnew, ENGINE_ONEDNN);

DECLARE_PLATFORM(avgpool3dnew_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(lrn, ENGINE_ONEDNN);

DECLARE_PLATFORM(batchnorm, ENGINE_ONEDNN);

DECLARE_PLATFORM(batchnorm_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(lstmLayer, ENGINE_ONEDNN);

DECLARE_PLATFORM(deconv2d, ENGINE_ONEDNN);

DECLARE_PLATFORM(deconv2d_tf, ENGINE_ONEDNN);

DECLARE_PLATFORM(deconv3d, ENGINE_ONEDNN);

DECLARE_PLATFORM(deconv2d_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(deconv3d_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(depthwise_conv2d, ENGINE_ONEDNN);

DECLARE_PLATFORM(depthwise_conv2d_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(matmul, ENGINE_ONEDNN);

DECLARE_PLATFORM(batched_gemm, ENGINE_ONEDNN);

DECLARE_PLATFORM(softmax, ENGINE_ONEDNN);

DECLARE_PLATFORM(softmax_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(tanh, ENGINE_ONEDNN);

DECLARE_PLATFORM(tanh_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(xw_plus_b, ENGINE_ONEDNN);

DECLARE_PLATFORM(xw_plus_b_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(concat, ENGINE_ONEDNN);

// Activation functions
DECLARE_PLATFORM(relu, ENGINE_ONEDNN);
DECLARE_PLATFORM(relu_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(sigmoid, ENGINE_ONEDNN);
DECLARE_PLATFORM(sigmoid_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(elu, ENGINE_ONEDNN);
DECLARE_PLATFORM(elu_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(lrelu, ENGINE_ONEDNN);
DECLARE_PLATFORM(lrelu_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(relu6, ENGINE_ONEDNN);
DECLARE_PLATFORM(relu6_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(softplus, ENGINE_ONEDNN);
DECLARE_PLATFORM(softplus_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(hardsigmoid, ENGINE_ONEDNN);

DECLARE_PLATFORM_TRANSFORM_SAME(Abs, ENGINE_ONEDNN);

DECLARE_PLATFORM(log_softmax, ENGINE_ONEDNN);
DECLARE_PLATFORM(log_softmax_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(hardtanh, ENGINE_ONEDNN);
DECLARE_PLATFORM(hardtanh_bp, ENGINE_ONEDNN);

DECLARE_PLATFORM(selu, ENGINE_ONEDNN);
DECLARE_PLATFORM(selu_bp, ENGINE_ONEDNN);

// Math operations
DECLARE_PLATFORM(square, ENGINE_ONEDNN);

DECLARE_PLATFORM_TRANSFORM_FLOAT(Sqrt, ENGINE_ONEDNN);

// Typed legacy transforms. Exact over the whole admitted domain: Neg (linear -1, -0), Rint
// (eltwise_round is ties-to-even), RSqrt (sqrt + 1/x), Reciprocal (1/x). The rest run the oneDNN
// kernel and recompute the elements outside its trusted domain natively (legacy_transform_edges.h).
DECLARE_PLATFORM_TRANSFORM_SAME(Neg, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_SAME(Reciprocal, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_FLOAT(RSqrt, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(Rint, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(Exp, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(Log, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(Expm1, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(Log1p, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(Cosh, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(Swish, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(GELU, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(PreciseGELU, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(Mish, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(LogSigmoid, ENGINE_ONEDNN);
#ifdef HAVE_MKL_VML
// MKL VML (erf.cpp); registered only when VML is linked.
DECLARE_PLATFORM_TRANSFORM_STRICT(Erf, ENGINE_ONEDNN);
DECLARE_PLATFORM_TRANSFORM_STRICT(Erfc, ENGINE_ONEDNN);
#endif

DECLARE_PLATFORM(Pow, ENGINE_ONEDNN);

DECLARE_PLATFORM(clipbyvalue, ENGINE_ONEDNN);

// No thresholdedrelu helper: oneDNN has no x > theta ? x : 0 algorithm (see thresholdedrelu.cpp).

// Reduction operations
DECLARE_PLATFORM(reduce_sum, ENGINE_ONEDNN);
DECLARE_PLATFORM(reduce_mean, ENGINE_ONEDNN);
// No reduce_max / reduce_min helpers: native skips NaN elements (see reductions.cpp).
DECLARE_PLATFORM(reduce_prod, ENGINE_ONEDNN);

// Normalization
DECLARE_PLATFORM(layer_norm, ENGINE_ONEDNN);

// PReLU (Parametric ReLU)
DECLARE_PLATFORM(prelu, ENGINE_ONEDNN);
DECLARE_PLATFORM(prelu_bp, ENGINE_ONEDNN);

// Multi-tensor sum
DECLARE_PLATFORM(mergeadd, ENGINE_ONEDNN);

// Resampling/Resize
DECLARE_PLATFORM(resize_bilinear, ENGINE_ONEDNN);
DECLARE_PLATFORM(resize_nearest_neighbor, ENGINE_ONEDNN);

DECLARE_PLATFORM(hardsigmoid_bp, ENGINE_ONEDNN);

// Transpose/Permute
DECLARE_PLATFORM(transpose, ENGINE_ONEDNN);
DECLARE_PLATFORM(permute, ENGINE_ONEDNN);

// 1D Convolution
DECLARE_PLATFORM(conv1d, ENGINE_ONEDNN);
DECLARE_PLATFORM(conv1d_bp, ENGINE_ONEDNN);

// Comparison operations
DECLARE_PLATFORM(greater, ENGINE_ONEDNN);
DECLARE_PLATFORM(greater_equal, ENGINE_ONEDNN);
DECLARE_PLATFORM(less, ENGINE_ONEDNN);
DECLARE_PLATFORM(less_equal, ENGINE_ONEDNN);
DECLARE_PLATFORM(equals, ENGINE_ONEDNN);
DECLARE_PLATFORM(not_equals, ENGINE_ONEDNN);

DECLARE_PLATFORM(axpy, ENGINE_ONEDNN);

// GRU/RNN operations
DECLARE_PLATFORM(gruCell, ENGINE_ONEDNN);

// Miscellaneous eltwise operations
DECLARE_PLATFORM(squaredsubtract, ENGINE_ONEDNN);
DECLARE_PLATFORM(cube, ENGINE_ONEDNN);
DECLARE_PLATFORM(identity, ENGINE_ONEDNN);

// Statistical moments
DECLARE_PLATFORM(reduce_variance, ENGINE_ONEDNN);
DECLARE_PLATFORM(reduce_stdev, ENGINE_ONEDNN);

// Split operations
DECLARE_PLATFORM(split, ENGINE_ONEDNN);
DECLARE_PLATFORM(split_v, ENGINE_ONEDNN);

// Reshape operations
DECLARE_PLATFORM(reshape, ENGINE_ONEDNN);
DECLARE_PLATFORM(squeeze, ENGINE_ONEDNN);
DECLARE_PLATFORM(expand_dims, ENGINE_ONEDNN);
DECLARE_PLATFORM(flatten, ENGINE_ONEDNN);
DECLARE_PLATFORM(flatten_2d, ENGINE_ONEDNN);

// Attention operations - Scaled Dot Product Attention (SDPA)
DECLARE_PLATFORM(dot_product_attention_v2, ENGINE_ONEDNN);

// Flash Attention - memory efficient attention with 3D/4D support
DECLARE_PLATFORM(flash_attention, ENGINE_ONEDNN);

}  // namespace platforms
}  // namespace ops

SD_BACKEND_ROOT_INLINE_NAMESPACE_BEGIN
namespace onednnUtils {

void poolingONEDNN(NDArray* input, NDArray* output, const sd::LongType kD, const sd::LongType kH, const sd::LongType kW, const sd::LongType sD,
                   const sd::LongType sH, const sd::LongType sW, const sd::LongType pD, const sd::LongType pH, const sd::LongType pW, const int isNCHW,
                   const dnnl::algorithm mode, const sd::LongType dD = 1, const sd::LongType dH = 1, const sd::LongType dW = 1);

void poolingBpONEDNN(NDArray* input, NDArray* gradO, NDArray* gradI, const sd::LongType kD, const sd::LongType kH,
                     const sd::LongType kW, const sd::LongType sD, const sd::LongType sH, const sd::LongType sW, const sd::LongType pD, const sd::LongType pH, const sd::LongType pW,
                     const int isNCHW, const dnnl::algorithm mode, const sd::LongType dD = 1, const sd::LongType dH = 1, const sd::LongType dW = 1);

void getONEDNNMemoryDescLrn(NDArray* src, NDArray* diff_src, NDArray* dst,
                            dnnl::memory::desc* lrn_src_md, dnnl::memory::desc* lrn_diff_src_md,
                            dnnl::memory::desc* lrn_dst_md, dnnl::memory::desc* user_src_md,
                            dnnl::memory::desc* user_diff_src_md, dnnl::memory::desc* user_dst_md, int axis);

dnnl::engine& getEngine(void* ptr);

/**
 * This function creates memory dimentions
 * @param const pointer to array
 * @param const array rank
 * @param reference to memory dimentions
 */
void getDims(NDArray* array, const int rank, dnnl::memory::dims& mklDims);
/**
 * This function evaluate memory format tag based on array shapeInfo
 * @param const array
 * @return memory format
 */
dnnl::memory::format_tag getFormat(NDArray& arr);

void setBlockStrides(NDArray& array, dnnl::memory::desc& mklMd, const std::vector<int>& permut = {});
//////////////////////////////////////////////////////////////////////
/**
 * This function load and reorder user memory to mkl
 * @param const pointer to dataset
 * @param reference to mkl engine
 * @param reference to mkl stream
 * @param reference to args container for dnnl
 * @param reference to user memory description
 * @param primitive memory descriptor
 * @param dnnl arg activation enumerator
 */
dnnl::memory loadDataToMklStream(NDArray& array, const dnnl::engine& engine, const dnnl::stream& stream,
                                 const dnnl::memory::desc& user_md, const dnnl::memory::desc& primitive_md,
                                 dnnl::memory& arg);

/**
 * @brief This function checks adittional ONEDNN pooling requirements
 *
 * @param reqs Requirements block to store the check result
 * @param block Context block to extract positional integer arguments.
 * @param in in NDArray
 * @param out out NDArray
 */
void checkPoolingONEDNN(Requirements& reqs, sd::graph::Context& block, sd::NDArray* in, sd::NDArray* out);

}  // namespace onednnUtils
SD_BACKEND_ROOT_INLINE_NAMESPACE_END
}  // namespace sd

#endif  // DEV_TESTS_MKLDNNUTILS_H
