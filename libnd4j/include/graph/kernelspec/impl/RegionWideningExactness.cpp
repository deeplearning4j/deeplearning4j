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

// ADR-0159 §3w, the native-semantics half of the exact-widening boundary adapter: which
// non-contraction regions native computes identically when every storage operand is converted
// exactly into a wider type, the region is computed there, and the result narrows once back to
// storage. RowDispatch.cpp's resolveProgramRegionMapping asks regionExactUnderWidening before it
// builds a widened view. One definition for every vendor: these are facts about native, not about a
// vendor.
//
// The proof for the select family (relu, relu6, hardtanh, clipbyvalue and their SELECT-form
// gradients): native returns, per element, one of
//   - the element itself (x forward, gradO backward), which converts exactly into `wide` and back;
//   - a bound value T(b), stored at row materialization against the ORIGINAL storage (activation_parameters'
//     clampLow/clampHigh), or a value-baked bound tensor, which is a storage operand and converts exactly;
//   - +0.
// The choice compares x against a storage-grid constant: the relu cutoff +0, a bound's directed compare
// threshold (clampLowCompare = ceil_T(b), clampHighCompare = floor_T(b), the thresholdedrelu_bp
// exactCompare precedent: equal to native's compare against the unrounded b for every T-valued x), or a
// bound tensor's value. The view copies those constants unchanged, so the compare is between exactly
// converted storage values and storage-grid constants, which gives the same answer at any wider type. So the narrowed wide result equals native for
// every element except one class. A NaN element's own bits do not survive the round trip:
// cpu_ihalf2float maps every half NaN to the canonical 0x7fffffff (ADR-0154), and bfloat16's
// operator=(float) maps every NaN to 0x7FC0. Native returns the element's bits unchanged. The
// hook therefore names the region input whose element native passes through (nanPassthroughInput).
// The adapter's commit copies that input's original bits wherever the narrowed result is NaN,
// which in these regions happens exactly when the select returned that element: bounds are
// non-NaN constants (the classifier rejects a NaN bound) and the other branch is +0.
//
// Regions whose native result is arithmetic need their own proof and get false here.

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>

namespace sd {
namespace kernelspec {

namespace {

const ProgramAttribute* regionAttribute(const DispatchProgramMetadata& region, const char* name,
                                        ProgramAttribute::Kind kind) {
  for (const ProgramAttribute& attribute : region.attributes)
    if (attribute.name == name && attribute.kind == kind) return &attribute;
  return nullptr;
}

// The single integer of attribute `name`, or `fallback` when it is absent or not single-valued.
LongType regionInteger(const DispatchProgramMetadata& region, const char* name, LongType fallback) {
  const ProgramAttribute* attribute = regionAttribute(region, name, ProgramAttribute::Kind::INTEGERS);
  return attribute != nullptr && attribute->integers.size() == 1 ? attribute->integers[0] : fallback;
}

std::string activationText(LongType activation) {
  return epilogueActivationName(static_cast<EpilogueActivation>(activation));
}

}  // namespace

bool regionExactUnderWidening(const DispatchProgramMetadata& region, DataType storage, DataType wide,
                              DataType compute, int& nanPassthroughInput, std::string& why) {
  nanPassthroughInput = -1;
  (void)compute;  // a select's compare reads storage values; the compute type never enters it
  if (!DataTypeUtils::isR(storage) || !DataTypeUtils::isR(wide)) {
    why = "exact widening is proved only between floating storage types";
    return false;
  }
  const LongType activation = regionInteger(region, "activation", -1);
  const auto isActivation = [activation](EpilogueActivation member) {
    return activation == static_cast<LongType>(member);
  };

  if (region.semantic == "ELEMENTWISE/1") {
    if (regionInteger(region, "elementwise_body", -1) != static_cast<LongType>(ElementwiseMapBody::ACTIVATION)) {
      why = "an ELEMENTWISE/1 unary-math body is arithmetic at storage precision; no widening proof";
      return false;
    }
    // relu (scalar::RELU at +0) and every forward clamp (relu6 / hardtanh / clipbyvalue / a fused
    // max-min pick) return the element, a storage-rounded bound or a storage bound tensor.
    if (isActivation(EpilogueActivation::RELU) || isActivation(EpilogueActivation::CLAMP)) {
      nanPassthroughInput = 0;  // x: the MAP case's region input 0, bound tensors follow it
      return true;
    }
    why = "forward " + activationText(activation) +
          " computes arithmetic at storage precision; only the select family (relu, clamp) is proved "
          "exact under widening";
    return false;
  }

  if (region.semantic == "ELEMENTWISE_BINARY/1") {
    if (regionInteger(region, "elementwise_body", -1) !=
        static_cast<LongType>(ElementwiseBody::ACTIVATION_GRADIENT)) {
      why = "an ELEMENTWISE_BINARY/1 binary-op or idiom body is arithmetic at storage precision; no widening proof";
      return false;
    }
    // The gradient region's streams are (x, gradO) in that fixed order
    // (ElementwiseBinaryRegion.cpp's activation-gradient projection).
    // relu_bp: select(x > 0, gradO, 0), SELECT form only (no factor matcher yields RELU).
    if (isActivation(EpilogueActivation::RELU)) {
      nanPassthroughInput = 1;
      return true;
    }
    if (isActivation(EpilogueActivation::CLAMP)) {
      const LongType clampNan = regionInteger(region, "clamp_nan", -1);
      // relu6_bp: select(lo < x < hi, gradO, 0), the open-interval SELECT (HIGH_BOUND), SELECT form only.
      if (clampNan == static_cast<LongType>(EpilogueClampNaN::HIGH_BOUND)) {
        nanPassthroughInput = 1;
        return true;
      }
      // CLAMP/ELEMENT is two different native functions with one descriptor: hardtanh_bp's closed
      // SELECT select(lo <= x <= hi, gradO, 0), and a fused gradO * HardTanhDerivative(x)
      // (matchClampIndicatorFactor). Outside the interval the first gives +0 and the second gives
      // gradO * 0: -0 for a negative gradO, NaN for an infinite one. A NaN gradO keeps its bits in
      // the first and is canonicalized by the float multiply in the second. No one passthrough rule
      // is exact for both.
      why = "gradient CLAMP/ELEMENT does not say whether it is hardtanh_bp's SELECT or a gradO * "
            "indicator product; the two differ in the zero's sign, inf * 0 and NaN payload";
      return false;
    }
    why = "gradient " + activationText(activation) +
          " computes arithmetic at storage precision; only the SELECT-form relu / relu6 gradients are "
          "proved exact under widening";
    return false;
  }

  why = "no widening proof for region " + region.semantic;
  return false;
}

}  // namespace kernelspec
}  // namespace sd
