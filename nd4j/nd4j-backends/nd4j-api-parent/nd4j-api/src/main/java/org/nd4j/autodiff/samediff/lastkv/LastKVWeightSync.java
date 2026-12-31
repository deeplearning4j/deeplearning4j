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

package org.nd4j.autodiff.samediff.lastkv;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Post-training MoE router trainability controls and in-place trainer-to-rollout weight
 * synchronization with 64-bit checksum verification.
 */
public final class LastKVWeightSync {

    private static final int CHECKSUM_SAMPLE_LIMIT = 65536;

    private static final List<String> LASTKV_ADAPTER_KEYS = Arrays.asList(
            "lastkv_mk",
            "lastkv_mv",
            "lastkv_dynq",
            "lastkv_dyno",
            "lastkv_sink_delta",
            "mk_rope_a",
            "mk_rope_b",
            "mk_nope",
            "mv_hi",
            "mv_lo",
            "k_norm_gain",
            "dynq_w1",
            "dynq_w3",
            "dynq_w2",
            "dyno_w1",
            "dyno_wq",
            "dyno_w2",
            "m_k",
            "m_v"
    );

    private LastKVWeightSync() {
    }

    /**
     * Metrics reported by {@link #syncLastKvWeightsInplace}.
     */
    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static final class SyncReport {
        private int syncedBackboneTensors;
        private int syncedAdapterTensors;
        private long totalBytes;
        private double elapsedMs;
        private double effectiveGbPerSec;
        private boolean buffersPreserved;
        private int checksumMismatches;
    }

    /**
     * Identify MoE router parameter names in a {@link SameDiff} model (matching LastKV's
     * router policy: unfreeze during SFT, freeze during On-Policy RL).
     */
    public static Set<String> findMoeRouterVariables(SameDiff model) {
        Preconditions.checkNotNull(model, "model must not be null");
        Set<String> routers = new LinkedHashSet<>();
        for (SDVariable v : model.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE || v.getVariableType() == VariableType.CONSTANT) {
                if (isMoeRouterName(v.name())) {
                    routers.add(v.name());
                }
            }
        }
        return routers;
    }

    /**
     * Toggle trainability of MoE router parameters in a {@link SameDiff} model by switching
     * matching parameters between {@link VariableType#VARIABLE} (trainable) and
     * {@link VariableType#CONSTANT} (frozen). Optionally promotes router arrays to FP32.
     *
     * @return number of router variables updated
     */
    public static int setMoeRouterTrainable(SameDiff model, boolean trainable, boolean fp32Weights) {
        Preconditions.checkNotNull(model, "model must not be null");
        int count = 0;
        for (SDVariable v : model.variables()) {
            if (!isMoeRouterName(v.name())) {
                continue;
            }
            if (v.getVariableType() != VariableType.VARIABLE && v.getVariableType() != VariableType.CONSTANT) {
                continue;
            }
            if (fp32Weights && v.getArr() != null && v.getArr().dataType() != DataType.FLOAT) {
                INDArray promoted = v.getArr().castTo(DataType.FLOAT);
                v.setArray(promoted);
            }
            if (trainable && v.getVariableType() == VariableType.CONSTANT) {
                v.setVariableType(VariableType.VARIABLE);
            } else if (!trainable && v.getVariableType() == VariableType.VARIABLE) {
                v.setVariableType(VariableType.CONSTANT);
            }
            count++;
        }
        return count;
    }

    public static int setMoeRouterTrainable(SameDiff model, boolean trainable) {
        return setMoeRouterTrainable(model, trainable, false);
    }

    public static boolean isMoeRouterName(String name) {
        if (name == null) {
            return false;
        }
        String lname = name.toLowerCase(Locale.ROOT);
        return lname.contains("router")
                || lname.contains(".gate.weight")
                || lname.equals("gate.weight")
                || lname.contains("shared_expert_gate")
                || lname.contains("e_score_correction_bias");
    }

    public static boolean isLastKvAdapterKey(String name) {
        if (name == null) {
            return false;
        }
        for (String key : LASTKV_ADAPTER_KEYS) {
            if (name.contains(key)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Deterministic 64-bit hex checksum over up to 65,536 evenly sampled elements of {@code array}.
     */
    public static String tensorChecksum64(INDArray array) {
        Preconditions.checkNotNull(array, "array must not be null");
        INDArray flat = array.castTo(DataType.FLOAT).reshape(-1);
        long n = flat.length();
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            ByteBuffer buf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            if (n <= CHECKSUM_SAMPLE_LIMIT) {
                for (long i = 0; i < n; i++) {
                    buf.clear();
                    buf.putFloat(flat.getFloat(i));
                    md.update(buf.array(), 0, 4);
                }
            } else {
                for (int s = 0; s < CHECKSUM_SAMPLE_LIMIT; s++) {
                    long idx = (long) Math.floor((s / (double) (CHECKSUM_SAMPLE_LIMIT - 1)) * (n - 1));
                    idx = Math.max(0L, Math.min(n - 1, idx));
                    buf.clear();
                    buf.putFloat(flat.getFloat(idx));
                    md.update(buf.array(), 0, 4);
                }
            }
            byte[] digest = md.digest();
            StringBuilder sb = new StringBuilder(16);
            for (int i = 0; i < 8; i++) {
                sb.append(String.format(Locale.ROOT, "%02x", digest[i] & 0xFF));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    /**
     * Copy trainer backbone and LastKV adapter tensors into pre-allocated rollout buffers in-place,
     * preserving buffer identity ({@code data().pointer().address()} / {@code data()}) and
     * optionally verifying 64-bit checksums.
     */
    public static SyncReport syncLastKvWeightsInplace(
            Map<String, INDArray> trainerParams,
            Map<String, INDArray> rolloutBuffers,
            boolean verifyChecksum) {
        Preconditions.checkNotNull(trainerParams, "trainerParams must not be null");
        Preconditions.checkNotNull(rolloutBuffers, "rolloutBuffers must not be null");

        long t0 = System.nanoTime();
        int syncedBackbone = 0;
        int syncedAdapters = 0;
        long totalBytes = 0;
        boolean buffersPreserved = true;
        int checksumMismatches = 0;

        for (Map.Entry<String, INDArray> entry : rolloutBuffers.entrySet()) {
            String name = entry.getKey();
            INDArray dst = entry.getValue();
            INDArray src = trainerParams.get(name);
            if (src == null || dst == null) {
                continue;
            }
            Object dataBefore = dst.data();
            if (src.dataType() != dst.dataType()) {
                dst.assign(src.castTo(dst.dataType()));
            } else {
                dst.assign(src);
            }
            dst.syncToDevice();
            if (dst.data() != dataBefore) {
                buffersPreserved = false;
            }
            totalBytes += dst.length() * dst.dataType().width();
            if (isLastKvAdapterKey(name)) {
                syncedAdapters++;
            } else {
                syncedBackbone++;
            }
        }

        double elapsedMs = (System.nanoTime() - t0) / 1e6;

        if (verifyChecksum) {
            for (Map.Entry<String, INDArray> entry : rolloutBuffers.entrySet()) {
                String name = entry.getKey();
                INDArray dst = entry.getValue();
                INDArray src = trainerParams.get(name);
                if (src == null || dst == null) {
                    continue;
                }
                INDArray srcCmp = src.dataType() == dst.dataType() ? src : src.castTo(dst.dataType());
                if (!tensorChecksum64(srcCmp).equals(tensorChecksum64(dst))) {
                    checksumMismatches++;
                }
            }
        }

        double gbPerSec = (totalBytes / 1e9) / Math.max(elapsedMs / 1000.0, 1e-9);
        return SyncReport.builder()
                .syncedBackboneTensors(syncedBackbone)
                .syncedAdapterTensors(syncedAdapters)
                .totalBytes(totalBytes)
                .elapsedMs(elapsedMs)
                .effectiveGbPerSec(gbPerSec)
                .buffersPreserved(buffersPreserved)
                .checksumMismatches(checksumMismatches)
                .build();
    }
}
