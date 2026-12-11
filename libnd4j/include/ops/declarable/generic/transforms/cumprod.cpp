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
//  @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_cumprod)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/prefix.h>
#include <ops/declarable/helpers/operand_gradient_type.h>

namespace sd {
namespace ops {
CONFIGURABLE_OP_IMPL(cumprod, 1, 1, true, 0, 2) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->dataType() == output->dataType(), 0, "CumSum: input and output data types must be equal");

  if (input->isEmpty()) {
    // No-op
    return sd::Status::OK;
  }

  const bool exclusive = INT_ARG(0) == 1;
  const bool reverse = INT_ARG(1) == 1;

  if (block.getIArguments()->size() == 2 && block.width() == 1) {
    // all at once case
    sd::ops::helpers::prefix(block.launchContext(), scalar::Multiply, input, output, exclusive, reverse);
  } else {
    std::vector<sd::LongType> dims(block.numI() - 2);

    if (block.width() == 1) {
      for (size_t e = 0; e < block.numI() - 2; e++) dims[e] = INT_ARG(e + 2);
    } else {
      auto ax = INPUT_VARIABLE(1);
      dims = ax->template asVectorT<sd::LongType>();
    }

    for (size_t e = 0; e < dims.size(); e++)
      if (dims[e] < 0) dims[e] += input->rankOf();

    sd::ops::helpers::prefix(block.launchContext(), scalar::Multiply, input, output, dims, exclusive, reverse);
  }

  return sd::Status::OK;
}

DECLARE_TYPES(cumprod) {
  // An FP8 call computes the prefix products in FLOAT32 and rounds each once (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_INTS})
      // Every integer and float storage, as cumsum: the prefix helpers scan every SD_COMMON_TYPES dtype, an integer
      // product wrapping modulo 2^w (helpers/prefix.h).
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS})
      ->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_HOST_READBACK | OP_TRAIT_OPTIONAL_HOST_TENSOR);
}

DECLARE_TYPES(cumprod_bp) {
  // FP8 (ADR-0166): as cumprod, FP8 operands convert exactly to FLOAT32 and an FP8 output rounds once.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_INTS, ALL_FLOATS})  // there is a case when axes given as IArgs
      // The division-free P*S composition is exact in any ring, so integer gradients are as valid as float ones.
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS})
      // The shape function types dL/dx (operand_gradient_type.h): a floating x's own type, otherwise the join with
      // gradOut, which is the type the body computes in, so a FLOAT gradOut beside an integer or boolean x is not
      // truncated into x's type. ANY admits every type the former same mode did (an FP8 x's FP8 gradient included).
      ->setAllowedOutputTypes(sd::DataType::ANY)
      ->setSameMode(false);
  // OP_TRAIT_REDUCTION: required for the SCAN KernelSpec row (ADR-0141 M5)
  // -- kernelCategoryTrait(KernelCategory::SCAN) returns OP_TRAIT_REDUCTION,
  // and a row's traits must be ones the op itself declares through
  // addTraits(), as cumsum_bp/cumprod do.
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_HOST_READBACK |
                               OP_TRAIT_OPTIONAL_HOST_TENSOR);
}

// With y = cumprod(x) scanned along some direction (strictly before each element when exclusive), output i holds
// every x_k at or before i in that direction (strictly before i when exclusive), and dy_i/dx_k is the product of
// every OTHER x_j in that same set (not y_i / x_k: this op never divides by x, so a zero anywhere in x is exact,
// not NaN/Inf). Summed over the outputs i that hold x_k, dL/dx_k factors as (exclusive prefix product of x, strictly
// before k in the scan direction) * (forward-weighted affine recurrence of x and gradOut, strictly after k in the
// scan direction when exclusive, at-or-after k when not) -- see helpers/prefix.h's cumprodBpScan for the exact
// recurrence and the derivation of why this factoring is exact. TensorFlow's Cumprod gradient divides by x and is
// therefore undefined at a zero; this op is not.
CUSTOM_OP_IMPL(cumprod_bp, 2, 1, false, 0, 2) {
  auto input = INPUT_VARIABLE(0);
  auto axis = block.width() == 3 ? INPUT_VARIABLE(1) : nullptr;
  auto gradOut = block.width() == 3 ? INPUT_VARIABLE(2) : INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  const bool exclusive = INT_ARG(0) == 1;
  const bool reverse = INT_ARG(1) == 1;

  std::vector<sd::LongType> dims;

  if (block.width() > 2) {
    dims = axis->template asVectorT<sd::LongType>();
    // The axis is a discrete argument: its gradient is zero.
    OUTPUT_VARIABLE(1)->nullify();
  } else if (int newSize = (block.numI() - 2)) {
    dims.resize(newSize);

    for (int e = 0; e < newSize; e++) dims[e] = INT_ARG(e + 2);
  }

  for (size_t e = 0; e < dims.size(); e++)
    if (dims[e] < 0) dims[e] += input->rankOf();

  if (input->isEmpty()) {
    // No-op
    return sd::Status::OK;
  }

  // dL/dx, exact at zero inputs (no division by x): an exclusive prefix product of x (same
  // scan direction as the forward op, but always exclusive regardless of the op's own
  // exclusive flag) times a forward-weighted affine recurrence over x and gradOut
  // (helpers/prefix.h: cumprodBpScan, which folds the op's own exclusive flag in as a
  // one-step lookahead on gradOut -- see its own doc comment for the exact recurrence).
  // gradFull is gradOut broadcast (and cast) to x's full shape and dtype: cumprodBpScan reads
  // it at arbitrary positions, so (unlike the old single pairwise/scalar pass) it must already
  // be the right shape and dtype everywhere, not just pairwise-compatible with one other array.
  // Without axes the forward op scans the whole array as one flat sequence, and so must its
  // gradient: the scan over a list of axes has nothing to scan when the list is empty.
  //
  // Compute dtype: cumprodBpScan's own contract (helpers/prefix.h: "x, g and z must share one
  // dtype"), execBroadcast's and execPairwiseTransform's same-dtype guards, and the shape
  // function's output type (operand_gradient_type.h: a floating x's own, which may be narrower than gradOut's)
  // mean x, gradOut and every scan operand must be one storage, and only the final store may
  // cross dtypes. The descriptor admits ANY input 0 and any numeric gradient, so the two can
  // legitimately differ (BOOL/FLOAT32 in the KernelSpec catalog run, where input->dup()'s BOOL
  // copy then broadcast a FLOAT gradOut into it and hit execBroadcast's "Expected: [BOOL];
  // Actual: [BOOL, FLOAT]" throw). The whole P*S composition runs in the wider of the two
  // dtypes (DataTypeUtils::pickPairwiseResultType): x and gradOut each convert to it once, up
  // front (the broadcast-assign is execBroadcast, single-T, so gradOut cannot convert inside it:
  // a DOUBLE x with a FLOAT gradOut threw "Expected: [DOUBLE]; Actual: [DOUBLE, FLOAT]"),
  // and assign narrows once at the end, so neither operand ever
  // narrows (an integer gradient with a float x, or a FLOAT gradient with a DOUBLE x, keeps the
  // wider type). The P*S multiply stays on `output` when its dtype already equals the compute
  // dtype (the common same-dtype case, and cumprodBpScan/applyPairwiseTransform require all
  // operands to agree); otherwise it runs on prefixExcl itself and assign narrows once at the end.
  const DataType computeType = DataTypeUtils::pickPairwiseResultType(input->dataType(), gradOut->dataType());
  NDArray* xCompute = input->dataType() == computeType ? input : input->cast(computeType);
  NDArray* gradCompute = gradOut->dataType() == computeType ? gradOut : gradOut->cast(computeType);

  NDArray* gradFull = xCompute->dup();
  gradFull->applyTrueBroadcast(sd::BroadcastOpsTuple::Assign(), gradCompute, gradFull);
  if (gradCompute != gradOut) delete gradCompute;

  NDArray* prefixExcl = xCompute->dup();
  NDArray* sArr = xCompute->dup();
  if (dims.empty()) {
    sd::ops::helpers::prefix(block.launchContext(), scalar::Multiply, xCompute, prefixExcl, true, reverse);
    sd::ops::helpers::cumprodBpScan(block.launchContext(), xCompute, gradFull, sArr, exclusive, reverse);
  } else {
    sd::ops::helpers::prefix(block.launchContext(), scalar::Multiply, xCompute, prefixExcl, dims, true, reverse);
    sd::ops::helpers::cumprodBpScan(block.launchContext(), xCompute, gradFull, sArr, dims, exclusive, reverse);
  }

  if (output->dataType() == prefixExcl->dataType()) {
    output->assign(prefixExcl);
    output->applyPairwiseTransform(pairwise::Multiply, sArr, output);
  } else {
    prefixExcl->applyPairwiseTransform(pairwise::Multiply, sArr, prefixExcl);
    output->assign(prefixExcl);
  }

  if (xCompute != input) delete xCompute;
  delete gradFull;
  delete prefixExcl;
  delete sArr;

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(cumprod_bp) {
  // dL/dx has x's shape and operandGradientType of x and gradOut (operand_gradient_type.h). gradOut is input 2 when
  // the axes are input 1, whose (zero) gradient keeps the axes' shape and type.
  auto inp = inputShape->at(0);
  const bool axisInput = inputShape->size() == 3;
  const DataType own = ArrayOptions::dataType(inp);
  const DataType gradientType =
      helpers::operandGradientType(own, ArrayOptions::dataType(inputShape->at(axisInput ? 2 : 1)));
  auto gradient = gradientType == own ? CONSTANT(inp) : ConstantShapeHelper::getInstance().createShapeInfo(gradientType, inp);
  if (!axisInput) return SHAPELIST(gradient);
  return SHAPELIST(gradient, CONSTANT(inputShape->at(1)));
}

DECLARE_TYPES(cumprod_bp_scan) {
  // FP8 (ADR-0166): as cumprod, FP8 operands convert exactly to FLOAT32 and an FP8 output rounds once.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_INTS, ALL_FLOATS})  // there is a case when axes given as IArgs
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS})
      // As cumprod_bp: the shape function types the output (operand_gradient_type.h), the type the scan computes in
      // for a non-floating x.
      ->setAllowedOutputTypes(sd::DataType::ANY)
      ->setSameMode(false);
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_HOST_READBACK |
                               OP_TRAIT_OPTIONAL_HOST_TENSOR);
}

// Raw S, cumprod_bp's own P*S factoring (see that op's doc comment above) WITHOUT
// the final multiply by P: S[last in scan order]=g'[last], S[k]=g'[k]+x[next in
// scan order]*S[next in scan order] -- exactly helpers/prefix.h's cumprodBpScan,
// with no other computation. cumprod_bp's own gradient (CumProdBp.doDiff, second
// order) calls this op TWICE more, with the SAME x but a DIFFERENT second input,
// to get the two adjoint recurrences its dL/dx needs: G = cumprod_bp_scan(x,
// u*S, exclusive=true, reverse) and H = cumprod_bp_scan(x, u*P, exclusive=true,
// !reverse), where P is cumprod_bp's own exclusive-prefix-product factor, u is
// the upstream (second-order) gradient, and S is this op's own first-call
// output -- see CumProdBp.doDiff's own doc comment for the exact derivation
// (dL/dx_j = P_j*G_j + S_j*H_j, hand-verified against a direct per-position
// Jacobian expansion, including a zero-input case). This is the SAME affine
// recurrence as cumprod_bp's forward factoring, not a new one: the two calls
// differ only in which array feeds the recurrence's "g'" term and which
// direction it runs, never the recurrence itself.
CUSTOM_OP_IMPL(cumprod_bp_scan, 2, 1, false, 0, 2) {
  auto input = INPUT_VARIABLE(0);
  auto axis = block.width() == 3 ? INPUT_VARIABLE(1) : nullptr;
  auto gradOut = block.width() == 3 ? INPUT_VARIABLE(2) : INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  const bool exclusive = INT_ARG(0) == 1;
  const bool reverse = INT_ARG(1) == 1;

  std::vector<sd::LongType> dims;
  if (block.width() > 2) {
    dims = axis->template asVectorT<sd::LongType>();
  } else if (int newSize = (block.numI() - 2)) {
    dims.resize(newSize);
    for (int e = 0; e < newSize; e++) dims[e] = INT_ARG(e + 2);
  }
  for (size_t e = 0; e < dims.size(); e++)
    if (dims[e] < 0) dims[e] += input->rankOf();

  if (input->isEmpty()) {
    // No-op
    return sd::Status::OK;
  }

  // Same one-storage contract as cumprod_bp above (cumprodBpScan: x, g, z share one dtype;
  // execBroadcast and execPairwiseTransform guard the same), and the same legitimate
  // descriptor-level split (ANY input 0, any numeric gradient): the scan runs in the wider of
  // the two dtypes (pickPairwiseResultType), x and gradOut both converted before the
  // broadcast-assign (single-T execBroadcast) and the scan, rather than broadcasting
  // mismatched dtypes into a dup of x. The
  // scan writes `output` directly when its dtype already equals the compute dtype (the common
  // same-dtype case); otherwise it writes a compute-dtype temp -- the shape function gives the
  // output the input's own dtype, which can differ -- and assign narrows once at the end.
  const DataType computeType = DataTypeUtils::pickPairwiseResultType(input->dataType(), gradOut->dataType());
  NDArray* xCompute = input->dataType() == computeType ? input : input->cast(computeType);
  NDArray* gradCompute = gradOut->dataType() == computeType ? gradOut : gradOut->cast(computeType);

  NDArray* gradFull = xCompute->dup();
  gradFull->applyTrueBroadcast(sd::BroadcastOpsTuple::Assign(), gradCompute, gradFull);
  if (gradCompute != gradOut) delete gradCompute;

  const bool directOutput = output->dataType() == xCompute->dataType();
  NDArray* sOut = directOutput ? output : xCompute->dup();
  if (dims.empty())
    sd::ops::helpers::cumprodBpScan(block.launchContext(), xCompute, gradFull, sOut, exclusive, reverse);
  else
    sd::ops::helpers::cumprodBpScan(block.launchContext(), xCompute, gradFull, sOut, dims, exclusive, reverse);
  if (!directOutput) {
    output->assign(sOut);
    delete sOut;
  }

  if (xCompute != input) delete xCompute;
  delete gradFull;

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(cumprod_bp_scan) {
  // operandGradientType of x and the scanned gradient (operand_gradient_type.h), input 2 when the axes are input 1.
  auto inp = inputShape->at(0);
  const DataType own = ArrayOptions::dataType(inp);
  const DataType gradientType =
      helpers::operandGradientType(own, ArrayOptions::dataType(inputShape->at(inputShape->size() == 3 ? 2 : 1)));
  if (gradientType == own) return SHAPELIST(CONSTANT(inp));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(gradientType, inp));
}
}  // namespace ops
}  // namespace sd

#endif
