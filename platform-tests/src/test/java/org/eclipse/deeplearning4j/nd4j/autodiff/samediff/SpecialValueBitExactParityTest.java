/*
 *  ******************************************************************************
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
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Bit-exact parity between native (eager) execution, every DSP
 * {@link GraphExecutionMode}, and SameDiff constant folding, for the four
 * IEEE special-value-producing operations named by the kernelspec literal
 * audit (ADR-0159, the shared
 * {@code graph/kernelspec/SpecialValueBits.h} helper): division by zero
 * (1/0 -&gt; +-Inf), log(0) (-&gt; -Inf), sqrt(-1) (-&gt; NaN) and negation of
 * 0 (0.0 -&gt; -0.0, sign flip only).
 *
 * <p>Comparison is on raw storage words, never {@code ==} on the floating
 * value. Every result is reinterpreted through {@link BitCast} into an
 * equal-width integer type (HALF/BFLOAT16 -&gt; UINT16, FLOAT -&gt; INT32,
 * DOUBLE -&gt; LONG, FP8 -&gt; UINT8), so the sign of an infinity or a zero and
 * FP8's infinity-versus-NaN choice are compared exactly. A NaN word matches
 * any NaN word and never a value
 * ({@link KernelCatalogComparison#storageWordsAgree}): these four ops are
 * VALUE_COMPUTE, so under ADR-0154's Rule 1 (2026-11-28) sqrt(-1) must give a
 * NaN, but its payload and sign are free.
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests && mvn test \
 *       -Dtest=SpecialValueBitExactParityTest \
 *       2>&amp;1 | tee /tmp/special-value-bitexact.log
 * </pre>
 */
@Slf4j
@Tag("dsp")
@Tag(TagNames.FULL_CI)
@DisplayName("Special-value bit-exact parity: native vs every DSP mode vs constant folding")
public class SpecialValueBitExactParityTest {

    private SameDiff sd;

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    public void tearDown() {
        if (sd != null) {
            try { sd.close(); } catch (Throwable t) { /* ignore */ }
            sd = null;
        }
    }

    /** One special-value scenario: the scalar input(s) and the op that turns them into the special value. */
    private enum Scenario {
        DIVIDE_BY_ZERO(1.0, 0.0) {
            SDVariable apply(SameDiff sd, SDVariable x, SDVariable y) { return sd.math().div(x, y); }
            INDArray applyEager(INDArray x, INDArray y) { return x.div(y); }
        },
        LOG_OF_ZERO(0.0, Double.NaN) {
            SDVariable apply(SameDiff sd, SDVariable x, SDVariable y) { return sd.math().log(x); }
            INDArray applyEager(INDArray x, INDArray y) { return Transforms.log(x); }
        },
        SQRT_OF_NEGATIVE(-1.0, Double.NaN) {
            SDVariable apply(SameDiff sd, SDVariable x, SDVariable y) { return sd.math().sqrt(x); }
            INDArray applyEager(INDArray x, INDArray y) { return Transforms.sqrt(x); }
        },
        NEGATE_ZERO(0.0, Double.NaN) {
            SDVariable apply(SameDiff sd, SDVariable x, SDVariable y) { return sd.math().neg(x); }
            INDArray applyEager(INDArray x, INDArray y) { return x.neg(); }
        };

        final double xValue;
        final double yValue;  // NaN marker: scenario has no second operand

        Scenario(double xValue, double yValue) {
            this.xValue = xValue;
            this.yValue = yValue;
        }

        abstract SDVariable apply(SameDiff sd, SDVariable x, SDVariable y);
        abstract INDArray applyEager(INDArray x, INDArray y);

        boolean binary() { return !Double.isNaN(yValue); }
    }

    // HALF/BFLOAT16/FLOAT/DOUBLE compute directly; FLOAT8/FLOAT8_E5M2 never do (every lane's
    // NATIVE_FLOAT contract promotes FP8 storage to FLOAT32 compute, so div/log/sqrt/neg only
    // ever touch the FP8 byte at the op's own WIDEN-in/NARROW-out boundary) -- these two cases
    // are therefore an op-boundary INTEGRATION check of that narrowing, not a new arithmetic
    // path; tcw-fp8's DerivedDelegationHelper-adjacent work unit-tests composeFromFp8Bits/
    // composeToFp8Bits directly against the full special-value set per compiled lane, so this
    // file only needs the op-production angle, not a duplicate of that conversion coverage.
    //
    // E4M3FN (FLOAT8) has NO infinity encoding: an actual +-inf FLOAT32 intermediate (DIVIDE_
    // BY_ZERO's 1/0, LOG_OF_ZERO's log(0) -- both mathematical infinities, not a merely-large
    // finite value) narrows to the signed canonical NaN (0x7F positive, 0xFF negative), never a
    // saturated finite magnitude -- saturation-to-+-448 is E4M3's rule for a FINITE FLOAT32
    // value too large to represent, which none of these four scenarios ever produces.
    // E5M2 (FLOAT8_E5M2) has real infinity (0x7C / 0xFC) and takes it directly from a +-inf
    // FLOAT32 intermediate, the same as HALF/BFLOAT16/FLOAT/DOUBLE. SQRT_OF_NEGATIVE's real NaN
    // intermediate must narrow to a NaN in both formats; which NaN word is free (ADR-0154 Rule 1).
    private static final DataType[] FLOAT_DATATYPES =
            {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE,
             DataType.FLOAT8, DataType.FLOAT8_E5M2};

    /** The equal-width integer type BitCast reinterprets `type`'s raw storage bits as. */
    private static DataType bitcastTargetFor(DataType type) {
        switch (type) {
            case HALF:
            case BFLOAT16: return DataType.UINT16;
            case FLOAT: return DataType.INT32;
            case DOUBLE: return DataType.LONG;
            case FLOAT8:
            case FLOAT8_E5M2: return DataType.UINT8;
            default: throw new IllegalArgumentException("no bitcast target for " + type);
        }
    }

    /** `scalar`'s raw storage bits, as an exact integer -- never through a floating comparison. */
    private static long rawBits(INDArray scalar, DataType type) {
        DataType target = bitcastTargetFor(type);
        INDArray typed = scalar.dataType() == type ? scalar : scalar.castTo(type);
        INDArray vec = typed.rank() == 0 ? typed.reshape(1) : typed;
        try (INDArray out = Nd4j.create(target, vec.shape())) {
            Nd4j.exec(new BitCast(vec, target, out));
            return target == DataType.LONG ? out.getLong(0) : out.getInt(0);
        } finally {
            if (vec != typed) vec.close();
            if (typed != scalar) typed.close();
        }
    }

    private static String bitsHex(long bits, DataType type) {
        int width;
        if (type == DataType.DOUBLE) width = 16;
        else if (type == DataType.FLOAT) width = 8;
        else if (type == DataType.FLOAT8 || type == DataType.FLOAT8_E5M2) width = 2;
        else width = 4;
        return String.format("0x%0" + width + "X", bits);
    }

    // ── Native (eager) baseline vs every DSP GraphExecutionMode ─────────────

    @ParameterizedTest(name = "{0}_{1}_{2}")
    @MethodSource("dspModeArgs")
    public void testDspModeMatchesNativeBitExact(DataType type, Scenario scenario, GraphExecutionMode mode) {
        INDArray xEager = Nd4j.scalar(type, scenario.xValue);
        INDArray yEager = scenario.binary() ? Nd4j.scalar(type, scenario.yValue) : null;
        INDArray nativeResult = scenario.applyEager(xEager, yEager);
        long nativeBits = rawBits(nativeResult, type);

        sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", type);
        SDVariable y = scenario.binary() ? sd.placeHolder("y", type) : null;
        SDVariable out = scenario.apply(sd, x, y);
        sd.setGraphExecutionMode(mode);

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.scalar(type, scenario.xValue));
        if (scenario.binary()) inputs.put("y", Nd4j.scalar(type, scenario.yValue));

        INDArray dspResult = null;
        // Warmup across several executions so frozen/replaying plans are exercised too,
        // not just the first (SLOT_BY_SLOT) pass.
        for (int i = 0; i < 4; i++) {
            dspResult = sd.output(inputs, out.name()).get(out.name()).dup();
        }
        long dspBits = rawBits(dspResult, type);

        assertTrue(KernelCatalogComparison.storageWordsAgree(type, nativeBits, dspBits),
            type + " " + scenario + " mode=" + mode + ": native bits " + bitsHex(nativeBits, type)
                + " != DSP bits " + bitsHex(dspBits, type));
    }

    private static Stream<Arguments> dspModeArgs() {
        GraphExecutionMode[] modes =
                {GraphExecutionMode.SLOT_BY_SLOT, GraphExecutionMode.AUTO, GraphExecutionMode.CUDA_GRAPHS};
        List<Arguments> args = new ArrayList<>();
        for (DataType type : FLOAT_DATATYPES)
            for (Scenario scenario : Scenario.values())
                for (GraphExecutionMode mode : modes)
                    args.add(Arguments.of(type, scenario, mode));
        return args.stream();
    }

    // ── Native (eager) baseline vs SameDiff constant folding ────────────────

    @ParameterizedTest(name = "{0}_{1}")
    @MethodSource("constantFoldArgs")
    public void testConstantFoldingMatchesNativeBitExact(DataType type, Scenario scenario) {
        INDArray xEager = Nd4j.scalar(type, scenario.xValue);
        INDArray yEager = scenario.binary() ? Nd4j.scalar(type, scenario.yValue) : null;
        INDArray nativeResult = scenario.applyEager(xEager, yEager);
        long nativeBits = rawBits(nativeResult, type);

        // Every input is a CONSTANT (never a placeholder): GraphOptimizer's constant-folding
        // pass, when enabled, evaluates the whole graph at optimize time rather than at
        // dynamic-shape-plan run time, so this specifically exercises the optimizer's own
        // constant-folded result, not the DSP executor's.
        sd = SameDiff.create();
        SDVariable x = sd.constant("x", Nd4j.scalar(type, scenario.xValue));
        SDVariable y = scenario.binary() ? sd.constant("y", Nd4j.scalar(type, scenario.yValue)) : null;
        SDVariable out = scenario.apply(sd, x, y);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        INDArray foldedResult = sd.output(inputs, out.name()).get(out.name()).dup();
        long foldedBits = rawBits(foldedResult, type);

        assertTrue(KernelCatalogComparison.storageWordsAgree(type, nativeBits, foldedBits),
            type + " " + scenario + " constant-folded: native bits " + bitsHex(nativeBits, type)
                + " != folded bits " + bitsHex(foldedBits, type));
    }

    private static Stream<Arguments> constantFoldArgs() {
        List<Arguments> args = new ArrayList<>();
        for (DataType type : FLOAT_DATATYPES)
            for (Scenario scenario : Scenario.values())
                args.add(Arguments.of(type, scenario));
        return args.stream();
    }
}
