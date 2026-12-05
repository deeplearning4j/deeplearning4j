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
// OneDNN miscellaneous eltwise operations: squared_difference, rsqrt, reciprocal, cube,
// identity. None has a PLATFORM_IMPL here; the oneDNN rows are registered from onednnOps.cpp.
//
// ADR-0159 Section 3a: RowDispatch.cpp's classifyUnaryMathDispatch recognizes rsqrt and
// reciprocal as the constant-exponent POW idiom (exponent -0.5 / -1.0, unified with square/cube
// so `unary_op` alone never collides between idioms -- see that function's declaration comment,
// RowDispatch.h). onednnOps.cpp registers reciprocal as a UNARY_MATH row over
// dnnl::algorithm::eltwise_pow (beta=-1); rsqrt and squared_difference have no row (sections
// below). cube is an integerPowRow (measured ULP evidence that eltwise_pow is not exact for x^3 on
// this vendor). identity is unrelated (a plain reorder/copy).
//

#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>

#include "mkldnnEltwise.h"
#include "mkldnnUtils.h"

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////
// SQUARED_DIFFERENCE (ADR-0159 G18 part 2): no oneDNN row. The recipe that reproduces native
// (binary_sub into a dense f32 intermediate, then eltwise_square) is two dnnl primitives for one
// op, so squared_difference runs natively.

//////////////////////////////////////////////////////////////////////
// RSQRT/RECIPROCAL (ADR-0159 Section 3a): classifyUnaryMathDispatch (RowDispatch.cpp) recognizes
// both idioms centrally (reported as ExprOp::POW with exponent -0.5 / -1.0). reciprocal is an
// onednnOps.cpp UNARY_MATH row: eltwise_pow(alpha=1, beta=-1), measured bit-identical to native
// over its whole domain, including +-0/+-inf/NaN edges, so it needs no domain scan. rsqrt has no
// row: eltwise_pow at beta=-0.5 is a general power and differs from native's 1 / sd_sqrt(x) (sign of
// the result at -0, and 1 ulp elsewhere), and eltwise_sqrt followed by the reciprocal is two dnnl
// primitives for one op, so rsqrt runs natively.
//////////////////////////////////////////////////////////////////////
// CUBE: deleted. The ONE-primitive binary_mul + post-op
// recipe this hand file proved (dst = binary_mul(x,x), one binary_mul post-op folding in the
// third x factor, because the x64 JIT eltwise kernel's pd_t::init rejects any non-default attr
// outright while the JIT binary kernel explicitly allows post-ops) is now a shared, parameterized
// primitive (buildIntegerPowMultiply/runIntegerPowMultiply, onednnPrimitives.cpp, steps=2) driven
// by a central row (onednnOps.cpp's integerPowRow("pow_multiply_cube", exponent=3.0)) instead of
// a one-off hand PLATFORM_IMPL. Square shares the SAME primitive at steps=1, replacing its old
// dedicated eltwise_square row. The x64 JIT binary kernel can flush a subnormal x*x intermediate
// under FTZ/DAZ; that is the vendor's accuracy, a parity-test tolerance, never a decline.

//////////////////////////////////////////////////////////////////////
// IDENTITY (ADR-0159 §3o): RETIRED, as cuDNN's cudnnTransformTensor identity was. The
// deleted helper ran a dnnl::reorder copy, which moves exactly the bytes native's own copy moves,
// plus host descriptor and primitive setup on every call. No central region states a pure copy
// (an IDENTITY row describes a CAST program, which has no delegation region), so there is no row
// to convert it to, and it adds nothing a vendor row could own. identity runs natively.

}  // namespace platforms
}  // namespace ops
}  // namespace sd
