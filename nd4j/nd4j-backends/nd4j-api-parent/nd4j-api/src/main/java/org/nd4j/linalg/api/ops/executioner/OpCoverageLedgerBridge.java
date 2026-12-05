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

package org.nd4j.linalg.api.ops.executioner;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.nativeblas.NativeOps;

import java.util.EnumMap;
import java.util.Map;

/**
 * ADR-0151 section 3: bridges a legacy op dispatched directly through the NativeOps exec*
 * JNI entry points (never through the DeclarableOp graph path, which records itself) to the
 * native op-coverage execution ledger.
 *
 * <p>Every backend executioner ({@code NativeOpExecutioner}, {@code CudaExecutioner},
 * {@code VulkanExecutioner}) calls {@link #record} once per legacy dispatch, right after the
 * native {@code exec*} call returns, using the backend's own {@code lastErrorCode()} /
 * {@code lastErrorMessage()} to tell success from failure -- legacy exec* entry points report
 * failure that way, not by throwing. One shared place resolves {@link Op.Type} to the native
 * {@code sd::graph::LegacyOpTypeCode} family and the dtype to its native ordinal, so the three
 * backends cannot drift from each other or from the native side's own key construction.</p>
 */
public final class OpCoverageLedgerBridge {

    // sd::graph::LegacyOpTypeCode values (libnd4j/include/graph/LegacyOpTypeCodes.h). Op.Type
    // values with no legacy wire-protocol family (SPECIAL, GRID, META, CUSTOM, GRADIENT,
    // CONDITIONAL, LOOP, LOOP_COND, RETURN, LOGIC, UDF) are deliberately absent: record() no-ops
    // for them rather than inventing a family code the native side does not enumerate.
    private static final Map<Op.Type, Integer> FAMILY_CODES = new EnumMap<>(Op.Type.class);

    static {
        FAMILY_CODES.put(Op.Type.TRANSFORM_SAME, 1);
        FAMILY_CODES.put(Op.Type.TRANSFORM_STRICT, 2);
        FAMILY_CODES.put(Op.Type.TRANSFORM_FLOAT, 3);
        FAMILY_CODES.put(Op.Type.TRANSFORM_BOOL, 4);
        FAMILY_CODES.put(Op.Type.SCALAR, 5);
        FAMILY_CODES.put(Op.Type.PAIRWISE, 6);
        FAMILY_CODES.put(Op.Type.SCALAR_BOOL, 7);
        FAMILY_CODES.put(Op.Type.REDUCE_FLOAT, 8);
        FAMILY_CODES.put(Op.Type.REDUCE_SAME, 9);
        FAMILY_CODES.put(Op.Type.REDUCE_BOOL, 10);
        FAMILY_CODES.put(Op.Type.REDUCE_LONG, 11);
        FAMILY_CODES.put(Op.Type.REDUCE3, 12);
        // LegacyStatsOp wraps both VARIANCE and SUMMARYSTATS on the native side; opNum
        // disambiguates within the family, same as every other shared-class pair.
        FAMILY_CODES.put(Op.Type.VARIANCE, 13);
        FAMILY_CODES.put(Op.Type.SUMMARYSTATS, 13);
        FAMILY_CODES.put(Op.Type.INDEXREDUCE, 14);
        FAMILY_CODES.put(Op.Type.BROADCAST, 15);
        FAMILY_CODES.put(Op.Type.BROADCAST_BOOL, 16);
        FAMILY_CODES.put(Op.Type.RANDOM, 17);
        FAMILY_CODES.put(Op.Type.PAIRWISE_BOOL, 18);
        FAMILY_CODES.put(Op.Type.TRANSFORM_ANY, 19);
    }

    // ADR-0151 section 3 (coordinator round C item 2): mirrors the native ledger's own
    // enabled flag so record() can skip every JNI call -- including the "is the ledger even
    // on" check itself -- on the hot legacy-exec path when the ledger is off. The native flag
    // stays the single source of truth; this is a read-only local cache of it, written only by
    // setEnabled() below, which always updates both together.
    private static volatile boolean enabled = false;

    private OpCoverageLedgerBridge() {
    }

    /**
     * Enables or disables op-coverage ledger recording, keeping this bridge's own cached flag
     * (checked by every {@link #record} call before any JNI crosses) in lockstep with the
     * native flag {@code nativeOps.opCoverageLedgerSetEnabled} actually gates. Every enabler of
     * the native ledger ({@code OpCoverageLedgerExtension}, {@code OpCoverageLedgerTest}, and
     * any other caller) must go through this method rather than calling
     * {@code nativeOps.opCoverageLedgerSetEnabled} directly, or the two flags can disagree and
     * {@link #record} silently stops recording while the native side still thinks it is on.
     *
     * @param nativeOps the backend's own NativeOps binding
     * @param enabled   the new enabled state
     */
    public static void setEnabled(NativeOps nativeOps, boolean enabled) {
        nativeOps.opCoverageLedgerSetEnabled(enabled);
        OpCoverageLedgerBridge.enabled = enabled;
    }

    /**
     * Records one legacy-op execution. No-op when the ledger is disabled (checked via this
     * bridge's own cached flag -- no JNI call at all in that case), when {@code opType} has no
     * legacy wire-protocol family, or when {@code dtype} has no native ordinal.
     *
     * @param nativeOps the backend's own NativeOps binding (never shared across backends)
     * @param opType    the dispatched op's {@link Op#getOpType()}
     * @param opNum     the dispatched op's {@code opNum()}
     * @param dtype     the probed dtype -- input 0, or output 0 for a zero-input op, the same
     *                  rule the native side's own identity denominator uses
     * @param failed    whether the native call reported a failure
     * @param message   the failure message (ignored when {@code failed} is false)
     */
    public static void record(NativeOps nativeOps, Op.Type opType, int opNum, DataType dtype, boolean failed,
                               String message) {
        if (!enabled || nativeOps == null) {
            return;
        }
        Integer familyCode = FAMILY_CODES.get(opType);
        if (familyCode == null) {
            return;
        }
        // DataType#toInt() throws for a handful of values with no native ordinal (UNKNOWN is
        // the one a probed INDArray can actually carry -- COMPRESSED is a dead legacy value no
        // probed array holds in practice). Checked explicitly instead of a catch-all: a
        // genuinely new uncovered dtype should surface loudly, not be swallowed by a broad
        // RuntimeException catch the way an earlier revision of this method did.
        if (dtype == null || dtype == DataType.UNKNOWN) {
            return;
        }
        int dtypeValue = dtype.toInt();
        nativeOps.opCoverageLedgerRecordLegacy(familyCode, opNum, dtypeValue, failed,
                message == null ? "" : message);
    }
}
