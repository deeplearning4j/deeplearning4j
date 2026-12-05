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

// The native fix-up of a DEVICE vendor clamp (cuDNN / MIOpen CLIPPED_RELU). Host vendors (oneDNN, ACL,
// Accelerate) fix up through their own host paths.
//
// A vendor clip(lo, hi) agrees with native's clip (clip_bound_words.h: x > cHi ? vHi : x < cLo ? vLo : x,
// NaN per EpilogueDescriptor::clampNan) on every normal, finite input except where it picks a signed zero,
// flushes a subnormal, or applies its own NaN rule. A bound's compare word and value word are adjacent in
// T, so a compare that differs from its value only moves the +-0 tie (b_lo tiny positive: v_lo = +0,
// c_lo = the smallest subnormal, and native maps -0 to +0). The fix-up therefore recomputes natively every
// cell whose input or vendor result is NaN, a zero of either sign, or subnormal, and keeps the vendor's
// value everywhere else.
//
// The same primitive fixes up the device vendors' ACTIVATION GRADIENTS (cudnnActivationBackward /
// miopenActivationBackward): activationGradientVendorFixup below.

#ifndef LIBND4J_HELPERS_CLAMP_VENDOR_FIXUP_H
#define LIBND4J_HELPERS_CLAMP_VENDOR_FIXUP_H

#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

// output[i] = vendorResult[i], or native's clamp of input[i] where input[i] or vendorResult[i] is NaN, +-0
// or subnormal. `clamp` is the offered CLAMP descriptor (clampLow/clampHigh, their compare words, clampNan).
// input, vendorResult and output have one shape; output may be vendorResult, never input unless input is
// also vendorResult's source copy (clampThroughVendor below handles that). Launched on vendorOpStream(context),
// the stream the vendor call ran on.
SD_LIB_HIDDEN void clampVendorFixup(LaunchContext* context, NDArray* input, NDArray* vendorResult, NDArray* output,
                                    const kernelspec::EpilogueDescriptor& clamp);

// Whether z shares x's device storage, so a vendor writing z would overwrite the input the fix-up reads.
SD_LIB_HIDDEN bool clampVendorResultAliasesInput(NDArray* x, NDArray* z);

// Runs `vendor(result)` -- the vendor clamp of x written into `result` -- and the native fix-up into z.
// When z aliases x, the vendor writes a scratch array so the fix-up still reads the original x.
template <typename Vendor>
void clampThroughVendor(LaunchContext* context, NDArray* x, NDArray* z, const kernelspec::EpilogueDescriptor& clamp,
                        Vendor vendor) {
  if (!clampVendorResultAliasesInput(x, z)) {
    vendor(z);
    clampVendorFixup(context, x, z, z, clamp);
    return;
  }
  NDArray* scratch = z->ulike();
  vendor(scratch);
  clampVendorFixup(context, x, scratch, z, clamp);
  delete scratch;
}

// gradI[i] = the device vendor's activation gradient vendorResult[i] where it is native's by construction, else
// native's own gradient of (x[i], gradO[i]) for `region` (ELEMENTWISE_BINARY/1 ACTIVATION_GRADIENT).
// Trusted -- the vendor returns gradO itself there, exactly native's value:
//   RELU, ELU   x a normal positive value, gradO zero or a normal finite value;
//   CLAMP       x a normal value strictly between the region's T compare words and below the vendor's ceiling in
//               every width it may read it in, gradO zero or a normal finite value.
// SIGMOID and TANH trust no cell until a measured cuDNN / MIOpen figure (TranscendentalUlpBounds.h) declares a band.
// Every other cell is native's: activation_gradient::elu / sigmoid / tanh (activation_gradients.h, the functions the
// native CPU and CUDA helpers call), relu's x > 0 ? gradO : +0, and the clamp gate in T (relu6_bp's open interval
// for clampNan HIGH_BOUND, hardtanh_bp's closed one otherwise). x, gradO, vendorResult and gradI have one shape;
// gradI may be vendorResult, never x or gradO (activationGradientThroughVendor below handles that). Launched on
// vendorOpStream(context), the stream the vendor call ran on.
SD_LIB_HIDDEN void activationGradientVendorFixup(LaunchContext* context, NDArray* x, NDArray* gradO,
                                                 NDArray* vendorResult, NDArray* gradI,
                                                 const kernelspec::ElementwiseBinaryRegion& region);

// Runs `vendor(result)` -- the vendor's gradient of (x, gradO) written into `result` -- and the native fix-up into
// gradI. When gradI aliases x or gradO (an in-place backprop), the vendor writes a scratch array so the fix-up
// still reads the original operands.
template <typename Vendor>
void activationGradientThroughVendor(LaunchContext* context, NDArray* x, NDArray* gradO, NDArray* gradI,
                                     const kernelspec::ElementwiseBinaryRegion& region, Vendor vendor) {
  if (!clampVendorResultAliasesInput(x, gradI) && !clampVendorResultAliasesInput(gradO, gradI)) {
    vendor(gradI);
    activationGradientVendorFixup(context, x, gradO, gradI, gradI, region);
    return;
  }
  NDArray* scratch = gradI->ulike();
  vendor(scratch);
  activationGradientVendorFixup(context, x, gradO, scratch, gradI, region);
  delete scratch;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_CLAMP_VENDOR_FIXUP_H
