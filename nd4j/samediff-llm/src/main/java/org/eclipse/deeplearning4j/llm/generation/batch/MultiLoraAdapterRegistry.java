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

package org.eclipse.deeplearning4j.llm.generation.batch;

import lombok.Getter;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Thread-safe runtime registry for multi-LoRA adapters served concurrently over a single shared
 * base model in {@link ContinuousBatchEngine}.
 *
 * <p>Each registered {@link LoraAdapter} holds low-rank {@code (A, B)} factor matrices and
 * scaling factor {@code alpha / rank} without duplicating base model weights. During batched
 * decode, active lanes are grouped by {@code adapterId} and evaluated via SGMV-style grouped
 * batched matmul {@code (X_group @ A) @ B * scale} directly on device.</p>
 */
public final class MultiLoraAdapterRegistry implements AutoCloseable {

    /** Single low-rank LoRA projection pair: {@code delta(x) = ((x @ loraA) @ loraB) * scale}. */
    @Getter
    public static final class LoraMatrixPair implements AutoCloseable {
        private final INDArray loraA;
        private final INDArray loraB;
        private final float scale;

        public LoraMatrixPair(INDArray loraA, INDArray loraB, float scale) {
            this.loraA = Objects.requireNonNull(loraA, "loraA");
            this.loraB = Objects.requireNonNull(loraB, "loraB");
            if (loraA.rank() != 2 || loraB.rank() != 2) {
                throw new IllegalArgumentException("LoRA A and B must be rank-2 matrices");
            }
            if (loraA.size(1) != loraB.size(0)) {
                throw new IllegalArgumentException("LoRA rank mismatch: A.cols="
                        + loraA.size(1) + " != B.rows=" + loraB.size(0));
            }
            this.scale = scale;
        }

        public long getInputDim() {
            return loraA.size(0);
        }

        public long getRank() {
            return loraA.size(1);
        }

        public long getOutputDim() {
            return loraB.size(1);
        }

        /**
         * Compute {@code ((x @ loraA) @ loraB) * scale} for a grouped batch {@code x} of shape
         * {@code [groupBatch, inputDim]}. Caller owns and must close the returned {@link INDArray}.
         */
        public INDArray computeDelta(INDArray x) {
            INDArray xCast = x.dataType() == loraA.dataType() ? x : x.castTo(loraA.dataType());
            boolean closeXCast = xCast != x;
            try (INDArray lowRank = xCast.mmul(loraA)) {
                INDArray delta = lowRank.mmul(loraB);
                if (scale != 1.0f) {
                    delta.muli(scale);
                }
                if (delta.dataType() != x.dataType()) {
                    INDArray cast = delta.castTo(x.dataType());
                    delta.close();
                    return cast;
                }
                return delta;
            } finally {
                if (closeXCast && !xCast.wasClosed()) {
                    xCast.close();
                }
            }
        }

        @Override
        public void close() {
            if (!loraA.wasClosed()) {
                loraA.close();
            }
            if (!loraB.wasClosed()) {
                loraB.close();
            }
        }
    }

    /** Complete named LoRA adapter bundle (LM-head / logit delta + optional per-layer projections). */
    @Getter
    public static final class LoraAdapter implements AutoCloseable {
        private final String adapterId;
        private final int rank;
        private final float alpha;
        private final LoraMatrixPair lmHeadAdapter;
        private final LoraMatrixPair logitAdapter;
        private final Map<String, LoraMatrixPair> projectionAdapters;

        public LoraAdapter(String adapterId,
                           int rank,
                           float alpha,
                           LoraMatrixPair lmHeadAdapter,
                           LoraMatrixPair logitAdapter,
                           Map<String, LoraMatrixPair> projectionAdapters) {
            if (adapterId == null || adapterId.isBlank()) {
                throw new IllegalArgumentException("adapterId must not be blank");
            }
            if (rank <= 0) {
                throw new IllegalArgumentException("rank must be positive");
            }
            this.adapterId = adapterId.trim();
            this.rank = rank;
            this.alpha = alpha;
            this.lmHeadAdapter = lmHeadAdapter;
            this.logitAdapter = logitAdapter;
            this.projectionAdapters = projectionAdapters == null
                    ? Collections.emptyMap()
                    : Collections.unmodifiableMap(new LinkedHashMap<>(projectionAdapters));
        }

        public static LoraAdapter forLmHead(String adapterId, INDArray loraA, INDArray loraB, float alpha) {
            int rank = (int) loraA.size(1);
            float scale = alpha / Math.max(1, rank);
            return new LoraAdapter(adapterId, rank, alpha,
                    new LoraMatrixPair(loraA, loraB, scale), null, Collections.emptyMap());
        }

        public static LoraAdapter forLogits(String adapterId, INDArray loraA, INDArray loraB, float alpha) {
            int rank = (int) loraA.size(1);
            float scale = alpha / Math.max(1, rank);
            return new LoraAdapter(adapterId, rank, alpha,
                    null, new LoraMatrixPair(loraA, loraB, scale), Collections.emptyMap());
        }

        @Override
        public void close() {
            if (lmHeadAdapter != null) {
                lmHeadAdapter.close();
            }
            if (logitAdapter != null) {
                logitAdapter.close();
            }
            for (LoraMatrixPair pair : projectionAdapters.values()) {
                if (pair != null) {
                    pair.close();
                }
            }
        }
    }

    private final Map<String, LoraAdapter> adapters = new ConcurrentHashMap<>();

    /** Register (or atomically replace) a LoRA adapter by ID. */
    public void register(LoraAdapter adapter) {
        Objects.requireNonNull(adapter, "adapter");
        LoraAdapter prev = adapters.put(adapter.getAdapterId(), adapter);
        if (prev != null && prev != adapter) {
            prev.close();
        }
    }

    /** Unregister and close a LoRA adapter; returns true if it existed. */
    public boolean unregister(String adapterId) {
        if (adapterId == null || adapterId.isBlank()) {
            return false;
        }
        LoraAdapter removed = adapters.remove(adapterId.trim());
        if (removed != null) {
            removed.close();
            return true;
        }
        return false;
    }

    public LoraAdapter get(String adapterId) {
        if (adapterId == null || adapterId.isBlank()) {
            return null;
        }
        return adapters.get(adapterId.trim());
    }

    public boolean contains(String adapterId) {
        return get(adapterId) != null;
    }

    public Set<String> listAdapterIds() {
        return Collections.unmodifiableSet(adapters.keySet());
    }

    public int size() {
        return adapters.size();
    }

    @Override
    public void close() {
        for (LoraAdapter adapter : adapters.values()) {
            if (adapter != null) {
                adapter.close();
            }
        }
        adapters.clear();
    }
}
