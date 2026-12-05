/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarRemainder;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.PowPairwise;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RemainderOp;

/**
 * The shared op catalog for the CUDA JIT graph-backend KernelExpr lanes (NVRTC, PTX, and any
 * future lane that plugs into the same {@code (lane, dtype, op)} harness -- see
 * {@link LaneUnderTest} and {@link KernelExprLaneDtypeParityTest}). Each entry carries
 * the op under test, the KernelSpec its compiled slot must be generated from, and its operand
 * count. This single catalog is shared verbatim by every per-lane test, avoiding a byte-for-byte
 * duplicate between {@code NvrtcKernelExprLaneParityTest} and
 * {@code PtxKernelExprLaneParityTest}; a lane's own per-op native-fallback set lives on that
 * lane's {@link LaneUnderTest} descriptor, not here, so this catalog stays lane-agnostic.
 */
enum LaneOp {
    EXP("transform_strict/Exp", 1, (sd, x, y) -> sd.math().exp(x)),
    LOG("transform_strict/Log", 1, (sd, x, y) -> sd.math().log(x)),
    SIN("transform_strict/Sin", 1, (sd, x, y) -> sd.math().sin(x)),
    COS("transform_strict/Cosine", 1, (sd, x, y) -> sd.math().cos(x)),
    ERF("transform_strict/Erf", 1, (sd, x, y) -> sd.math().erf(x)),
    ERFC("transform_strict/Erfc", 1, (sd, x, y) -> sd.math().erfc(x)),
    LOG1P("transform_strict/Log1p", 1, (sd, x, y) -> sd.math().log1p(x)),
    SQRT("transform_float/Sqrt", 1, (sd, x, y) -> sd.math().sqrt(x)),
    RSQRT("transform_float/RSqrt", 1, (sd, x, y) -> sd.math().rsqrt(x)),
    ABS("transform_same/Abs", 1, (sd, x, y) -> sd.math().abs(x)),
    NEG("transform_same/Neg", 1, (sd, x, y) -> sd.math().neg(x)),
    SQUARE("transform_same/Square", 1, (sd, x, y) -> sd.math().square(x)),
    RECIPROCAL("transform_same/Reciprocal", 1, (sd, x, y) -> sd.math().reciprocal(x)),
    SIGN("transform_same/Sign", 1, (sd, x, y) -> sd.math().sign(x)),
    CEIL("transform_same/Ceiling", 1, (sd, x, y) -> sd.math().ceil(x)),
    FLOOR("transform_same/Floor", 1, (sd, x, y) -> sd.math().floor(x)),
    ROUND("transform_same/Round", 1, (sd, x, y) -> sd.math().round(x)),
    TANH("tanh", 1, (sd, x, y) -> sd.nn().tanh(x)),
    SIGMOID("sigmoid", 1, (sd, x, y) -> sd.nn().sigmoid(x)),
    HARD_SIGMOID("hardsigmoid", 1, (sd, x, y) -> sd.nn().hardSigmoid(x)),
    HARD_TANH("transform_strict/HardTanh", 1, (sd, x, y) -> sd.nn().hardTanh(x)),
    GELU("transform_strict/GELU", 1, (sd, x, y) -> sd.nn().gelu(x)),
    SWISH("transform_strict/Swish", 1, (sd, x, y) -> sd.nn().swish(x)),
    SILU("silu", 1, (sd, x, y) -> sd.nn().silu(x)),
    SELU("selu", 1, (sd, x, y) -> sd.nn().selu(x)),
    SOFTPLUS("softplus", 1, (sd, x, y) -> sd.nn().softplus(x)),
    SOFTSIGN("transform_strict/SoftSign", 1, (sd, x, y) -> sd.nn().softsign(x)),
    ELU("elu", 1, (sd, x, y) -> sd.nn().elu(x)),
    LEAKY_RELU("scalar/LeakyRELU", 1, (sd, x, y) -> sd.nn().leakyRelu(x, 0.01)),
    RELU6("scalar/RELU6", 1, (sd, x, y) -> sd.nn().relu6(x, 0.0)),
    CLIP_BY_VALUE("clipbyvalue", 1, (sd, x, y) -> sd.math().clipByValue(x, -0.75, 2.5)),
    ADD("add", 2, (sd, x, y) -> sd.math().add(x, y)),
    SUBTRACT("subtract", 2, (sd, x, y) -> sd.math().sub(x, y)),
    MULTIPLY("multiply", 2, (sd, x, y) -> sd.math().mul(x, y)),
    DIVIDE("divide", 2, (sd, x, y) -> sd.math().div(x, y)),
    MAXIMUM("maximum", 2, (sd, x, y) -> sd.math().max(x, y)),
    MINIMUM("minimum", 2, (sd, x, y) -> sd.math().min(x, y)),
    POW("Pow", 2, (sd, x, y) -> sd.math().pow(x, y)),
    SCALAR_POW("scalar/Pow", 1, (sd, x, y) -> sd.math().pow(x, 2.0)),
    MOD("mod", 2, (sd, x, y) -> sd.math().mod(x, y)),
    ATAN2("tf_atan2", 2, (sd, x, y) -> sd.math().atan2(x, y)),
    FLOOR_DIV("floordiv", 2, (sd, x, y) -> sd.math().floorDiv(x, y)),
    REVERSE_DIVIDE("reversedivide", 2, (sd, x, y) -> sd.math().rdiv(x, y)),
    REVERSE_SUBTRACT("reversesubtract", 2, (sd, x, y) -> sd.math().rsub(x, y)),
    SQUARED_DIFFERENCE("squaredsubtract", 2, (sd, x, y) -> sd.math().squaredDifference(x, y)),
    // LEGACY_PAIRWISE_TRANSFORM/LEGACY_SCALAR FMod and Remainder have no modern sd.math()
    // surface (unlike MOD/"mod" above, a distinct modern op): they register their KernelSpec
    // rows directly as "pairwise/FMod", "pairwise/Remainder" and "scalar/Remainder"
    // (legacyPairwiseRow/legacyScalarRow, KernelSpecOpTable.cpp), the same family/functor naming
    // SCALAR_POW/LEAKY_RELU/RELU6 above already rely on, so they are exercised here by
    // constructing the legacy op directly, exactly as SDBitwise's own generated wrappers do for
    // CyclicShiftBits/CyclicRShiftBits. REMAINDER is ExprOp::REMAINDER's float meaning (IEEE-754
    // remainder, ties-to-even); FMOD is ExprOp::FMOD (C fmod, dividend's sign). SCALAR_REMAINDER
    // ignores y like SCALAR_POW does, dividing by a fixed non-zero constant instead.
    FMOD_PAIRWISE("pairwise/FMod", 2, (sd, x, y) -> new FModOp(sd, x, y).outputVariable()),
    REMAINDER_PAIRWISE("pairwise/Remainder", 2, (sd, x, y) -> new RemainderOp(sd, x, y).outputVariable()),
    SCALAR_REMAINDER("scalar/Remainder", 1, (sd, x, y) -> new ScalarRemainder(sd, x, 3.0).outputVariable()),
    // PAIRWISE_TRANSFORM Pow (opNum 4, array-vs-array power): no modern array-vs-array "pow"
    // declarable exists to alias onto (unlike POW/"Pow" above, which is scalar-exponent only via
    // sd.math().pow(x, 2.0)-style dispatch into LEGACY_SCALAR), so it registers directly as
    // "pairwise/Pow" (legacyPairwiseRow, KernelSpecOpTable.cpp) -- exercised here through the
    // existing production PowPairwise op class, the same idiom FMOD_PAIRWISE/REMAINDER_PAIRWISE
    // already use for their own alias-less PAIRWISE_TRANSFORM rows.
    POW_PAIRWISE("pairwise/Pow", 2, (sd, x, y) -> new PowPairwise(sd, x, y).outputVariable());

    @FunctionalInterface
    interface LaneGraph {
        SDVariable build(SameDiff sd, SDVariable x, SDVariable y);
    }

    final String spec;
    final int arity;
    final LaneGraph graph;

    LaneOp(String spec, int arity, LaneGraph graph) {
        this.spec = spec;
        this.arity = arity;
        this.graph = graph;
    }
}
