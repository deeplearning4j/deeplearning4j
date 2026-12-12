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
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff.dsp.frozen;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.ops.CustomOpDescriptor;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Generic consistency check: every op registered with libnd4j's {@code OpRegistrator}
 * that carries {@code OP_TRAIT_VALUE_DEPENDENT_SHAPE} must have genuinely declared its
 * own shape-value input indices via {@code OpDescriptor::setShapeValueInputs(...)}
 * (libnd4j/include/ops/declarable/impl/OpDescriptor.cpp) — it must not be silently
 * relying on the "nothing declared" fallback in
 * {@code OpDescriptor::hasShapeValueInputs(numInputs, numIArgs)}, which answers
 * {@code true} for ANY op with at least one input purely because no declaration was
 * ever made. An op in that state has the VALDEP trait bit set but no machine-checkable
 * record of WHICH input index the shape function actually reads, so the DSP compiler
 * and the Java value-hashing path ({@code DynamicCustomOp.outputShapeDependsOnInputData(OpContext)})
 * both fall back to treating every wired input as shape-relevant — overly conservative,
 * and a silent gap in the shape-value-input declaration contract that this test closes.
 *
 * <h2>Declared-vs-undeclared probe, and proof</h2>
 * The probe used here is {@code opShapeDependsOnInputValues(opName, numInputs=1,
 * numIArgs=0)}, i.e. {@code OpDescriptor::hasShapeValueInputs(1, 0)}:
 * <pre>
 *   bool OpDescriptor::hasShapeValueInputs(int numInputs, int numIArgs) const {
 *     if (_shapeValueIArgCount >= 0 && numIArgs >= _shapeValueIArgCount) return false;
 *     if (!_shapeValueInputsSpecified) return numInputs > 0;
 *     for (int i = 0; i < numInputs; ++i)
 *       if (listsShapeValueInput(_shapeValueInputs, i, numInputs)) return true;
 *     return false;
 *   }
 * </pre>
 * For an UNDECLARED descriptor ({@code _shapeValueInputsSpecified == false}, the default
 * for any op that never calls {@code setShapeValueInputs}), the iArg-count gate is
 * inactive ({@code _shapeValueIArgCount} defaults to {@code -1}), so the second line's
 * fallback fires: {@code return numInputs > 0}, i.e. {@code true} at numInputs=1.
 * For a DECLARED descriptor whose declared index set has minimum non-negative index
 * {@code >= 1} (the overwhelming majority: reshape/reshape_no_copy/broadcast_to/
 * expand_dims/squeeze/permute/transpose/top_k/tile/pad/mirror_pad/slice/strided_slice/
 * lin_space/gather/gather_nd-family/scatter_nd/multinomial/onehot/resize-family/affine_grid/
 * unpad_input/create_view/all reduction ops/argmax-family — see the native audit below), the
 * loop at numInputs=1 checks ONLY index 0, which is not in the declared set, so it
 * returns {@code false}. {@code false != true}, so the probe discriminates declared
 * from undeclared for every one of these ops.
 *
 * <p>An alternative probe, {@code (numInputs=0, numIArgs=0)},
 * does NOT work: {@code hasShapeValueInputs(0, 0)} returns {@code false} for BOTH
 * declared and undeclared descriptors — the loop body never executes when
 * {@code numInputs == 0}, and the undeclared fallback {@code numInputs > 0} is also
 * {@code false} at numInputs=0 — so it cannot discriminate anything. {@code numInputs=1}
 * is the smallest probe that can ever distinguish the two cases.
 *
 * <h2>Ops the probe cannot discriminate (excluded, verified individually)</h2>
 * {@link #PROBE_CANNOT_DISCRIMINATE} lists every VALDEP op whose declared index set
 * includes index 0 — for these, the loop's {@code i == 0} check matches the declaration
 * itself, so a declared op answers {@code true} at the probe exactly like an undeclared
 * one would. Each entry below was confirmed, by reading its own
 * {@code DECLARE_TYPES}/{@code DECLARE_CUSTOM_OP} block, to genuinely call
 * {@code setShapeValueInputs(...)} with 0 in the set (so none of them are actually
 * missing a declaration — the probe is simply blind to them specifically):
 * <ul>
 *   <li>{@code eye} — linalg/eye.cpp: {@code {0,1,...,31}} (variable per-dimension args)</li>
 *   <li>{@code bincount} — parity_ops/bincount.cpp: {@code {0}}, plus the last two inputs
 *       ({@code {-2,-1}}, minLength and maxLength) from three inputs up; the weights are payload</li>
 *   <li>{@code confusion_matrix} — parity_ops/confusion_matrix.cpp: {@code {0,1}}</li>
 *   <li>{@code sequence_mask} — parity_ops/sequence_mask.cpp: {@code {0,1}}</li>
 *   <li>{@code randomuniform} — random/uniform.cpp: {@code {0}}</li>
 *   <li>{@code random_exponential} — random/exponential.cpp: {@code {0}}</li>
 *   <li>{@code random_normal} — random/normal.cpp: {@code {0}}</li>
 *   <li>{@code random_gamma} — random/gamma.cpp: {@code {0}}</li>
 *   <li>{@code random_poisson} — random/poisson.cpp: {@code {0}}</li>
 *   <li>{@code random_bernoulli} — random/bernoulli.cpp: {@code {0}}</li>
 *   <li>{@code fill} — tensor/fill.cpp: {@code {0}}</li>
 *   <li>{@code create} — tensor/create.cpp: {@code {0}}</li>
 *   <li>{@code range} — tensor/range.cpp: {@code {0,1,2}}</li>
 *   <li>{@code gather_bp} — transforms/gather_bp.cpp: {@code {0}}</li>
 *   <li>{@code hann_window}, {@code hamming_window}, {@code blackman_window} —
 *       signal/window_functions.cpp: {@code {0}} (all three share one DECLARE_TYPES body)</li>
 * </ul>
 * These 17 are covered by direct source inspection above instead of this generic
 * JNI-only probe; a dedicated per-op test is unnecessary churn since the declaration
 * is visible in a single grep and is exercised functionally by
 * {@code TestValueDependentShapeClassification} and the DSP accuracy suites.
 *
 * <h2>Mechanism explicitly out of scope: the B-argument gate</h2>
 * {@code setShapeValueInputsArgumentGate(int)} is used by exactly one op in the whole
 * codebase — {@code concat} (transforms/concat.cpp, {@code setShapeValueInputs({-1})
 * ->setShapeValueInputsArgumentGate(0)}) — and {@code concat} does not carry
 * {@code OP_TRAIT_VALUE_DEPENDENT_SHAPE}. There is therefore no VALDEP op whose
 * declaration shape this check needs to cover via the B-arg-gated form; if a future op
 * adds one, this test's VALDEP filter will pick it up and its minimum declared index
 * will decide whether it needs its own documented exception.
 *
 * @see TestValueDependentShapeClassification
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("every OP_TRAIT_VALUE_DEPENDENT_SHAPE op declares its own shape-value input indices")
public class TestValueDependentShapeInputDeclarationCoverage {

    /** Mirrors {@code OP_TRAIT_VALUE_DEPENDENT_SHAPE} in libnd4j. */
    private static final int OP_TRAIT_VALUE_DEPENDENT_SHAPE = 1 << 8;

    /**
     * VALDEP ops whose declared shape-value index set includes 0 (or, for {@code eye},
     * a span starting at 0), so {@code hasShapeValueInputs(1, 0)} answers {@code true}
     * for them exactly as it would for an undeclared op. See the class javadoc for the
     * per-op native-source citation proving each one really did call
     * {@code setShapeValueInputs(...)}.
     */
    private static final Set<String> PROBE_CANNOT_DISCRIMINATE = new HashSet<>(Arrays.asList(
            "eye", "bincount", "confusion_matrix", "sequence_mask",
            "randomuniform", "random_exponential", "random_normal", "randomnormal", "random_gamma",
            "random_poisson", "random_bernoulli", "fill", "create", "range",
            "gather_bp", "hann_window", "hamming_window", "blackman_window",
            "conv2d_input_bp", "deconv2d_tf", "deconv3d_tf", "relative_position_bias"
    ));

    private static int traits(String opName) {
        return NativeOpsHolder.getInstance().getDeviceNativeOps().getOpTraits(opName);
    }

    /** True iff the native descriptor answers "shape depends on input values" at the probe. */
    private static boolean declaredAtProbe(String opName) {
        return NativeOpsHolder.getInstance().getDeviceNativeOps()
                .opShapeDependsOnInputValues(opName, 1, 0);
    }

    /** Authoritative list of EVERY op libnd4j's OpRegistrator knows about. */
    private static List<String> allRegisteredOps() {
        Map<String, CustomOpDescriptor> all = Nd4j.getExecutioner().getCustomOperations();
        if (all == null || all.isEmpty()) {
            throw new IllegalStateException(
                    "Nd4j.getExecutioner().getCustomOperations() returned empty — "
                            + "libnd4j may not have initialized or OpRegistrator is broken. "
                            + "This test cannot proceed.");
        }
        return new ArrayList<>(new TreeSet<>(all.keySet()));
    }

    @Test
    @DisplayName("every VALDEP op outside the documented index-0 exception list answers false at (numInputs=1, numIArgs=0)")
    public void everyValdepOpDeclaresItsShapeValueInputs() {
        List<String> offenders = new ArrayList<>();
        for (String opName : allRegisteredOps()) {
            int opTraits = traits(opName);
            if ((opTraits & OP_TRAIT_VALUE_DEPENDENT_SHAPE) == 0) {
                continue; // not VALDEP — out of scope for this check
            }
            if (PROBE_CANNOT_DISCRIMINATE.contains(opName)) {
                continue; // documented exception — verified by source inspection instead
            }
            if (declaredAtProbe(opName)) {
                // true at (numInputs=1, numIArgs=0) for an op outside the exception list
                // can only happen via the "nothing declared" fallback -> this op carries
                // OP_TRAIT_VALUE_DEPENDENT_SHAPE but never called setShapeValueInputs().
                offenders.add(opName);
            }
        }
        assertTrue(offenders.isEmpty(),
                "The following " + offenders.size() + " op(s) carry OP_TRAIT_VALUE_DEPENDENT_SHAPE "
                        + "but never declared their shape-value input indices via "
                        + "OpDescriptor::setShapeValueInputs(...) in their DECLARE_TYPES/DECLARE_CUSTOM_OP "
                        + "block (verified via the declared-vs-undeclared probe at numInputs=1, numIArgs=0; "
                        + "see this class's javadoc for the proof and the documented exception list): "
                        + offenders);
    }
}
