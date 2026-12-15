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

package org.nd4j.autodiff.samediff.execution;

import lombok.Getter;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * Pipelined multi-lane decode feedback controller with lagged async token
 * collection and deterministic overrun rollback.
 *
 * <p>Decouples step submission from host token readback by keeping up to
 * {@code pipelineDepth} steps in flight in a ring buffer. Because the host
 * inspects token {@code t} while step {@code t + 1} is already queued on the
 * device, a stop token or {@code maxTokens} limit can be discovered one or more
 * steps late. Whenever an overrun occurs, the controller restores the exact
 * pre-overrun {@link LaneCheckpoint} ({@code seqLen, kvPos, rngPos, lastToken,
 * active}) and invokes the caller's rollback hook so committed tokens and KV
 * cache state remain bit-identical to synchronous step-by-step decode.
 */
public class PipelinedDecodeFeedbackController {

    @Getter
    public static final class LaneSpec {
        private final int initialToken;
        private final int initialSeqLen;
        private final int initialKvPos;
        private final int maxTokens;
        private final int stopToken;
        private final long seed;

        public LaneSpec(int initialToken,
                        int initialSeqLen,
                        int initialKvPos,
                        int maxTokens,
                        int stopToken,
                        long seed) {
            this.initialToken = initialToken;
            this.initialSeqLen = initialSeqLen;
            this.initialKvPos = initialKvPos;
            this.maxTokens = maxTokens;
            this.stopToken = stopToken;
            this.seed = seed;
        }
    }

    @Getter
    public static final class LaneState {
        private int seqLen;
        private int kvPos;
        private int rngPos;
        private int emitted;
        private int maxTokens;
        private int stopToken;
        private long seed;
        private int lastToken;
        private boolean active;

        LaneState(LaneSpec spec) {
            this.seqLen = spec.initialSeqLen;
            this.kvPos = spec.initialKvPos;
            this.rngPos = 0;
            this.emitted = 0;
            this.maxTokens = spec.maxTokens;
            this.stopToken = spec.stopToken;
            this.seed = spec.seed;
            this.lastToken = spec.initialToken;
            this.active = spec.maxTokens > 0;
        }

        LaneCheckpoint checkpoint() {
            return new LaneCheckpoint(seqLen, kvPos, rngPos, lastToken, active);
        }

        void restore(LaneCheckpoint cp) {
            this.seqLen = cp.seqLen;
            this.kvPos = cp.kvPos;
            this.rngPos = cp.rngPos;
            this.lastToken = cp.lastToken;
            this.active = cp.active;
        }
    }

    @Getter
    public static final class LaneCheckpoint {
        private final int seqLen;
        private final int kvPos;
        private final int rngPos;
        private final int lastToken;
        private final boolean active;

        public LaneCheckpoint(int seqLen, int kvPos, int rngPos, int lastToken, boolean active) {
            this.seqLen = seqLen;
            this.kvPos = kvPos;
            this.rngPos = rngPos;
            this.lastToken = lastToken;
            this.active = active;
        }
    }

    @Getter
    public static final class CommittedToken {
        private final int lane;
        private final int token;
        private final int stepIndex;

        public CommittedToken(int lane, int token, int stepIndex) {
            this.lane = lane;
            this.token = token;
            this.stepIndex = stepIndex;
        }
    }

    @Getter
    public static final class Stats {
        private long stepsSubmitted;
        private long overrunRollbacks;
        private long criticalPathSyncs;
        private long tokensCommitted;
    }

    /**
     * Backend hook invoked to submit one decode step on the active lanes and
     * asynchronously retrieve the produced tokens when the ring slot drains.
     */
    public interface StepBackend {
        /**
         * Submit one forward+sample step for every lane with {@code activeMask[i] == true}.
         * Returns an array of produced token IDs (length == numLanes) that will
         * be delivered to the host asynchronously when the ring slot completes.
         */
        int[] submitStep(boolean[] activeMask, int[] kvPositions, int[] rngPositions);

        /**
         * Roll back a lane's KV cache / recurrent state to {@code targetKvPos}
         * after a pipelined overrun step is discarded.
         */
        void rollbackLane(int lane, int targetKvPos, int targetRngPos);
    }

    private static final class InFlightSlot {
        final int stepIndex;
        final boolean[] activeMask;
        final int[] producedTokens;
        final LaneCheckpoint[] postStepCheckpoints;

        InFlightSlot(int stepIndex,
                     boolean[] activeMask,
                     int[] producedTokens,
                     LaneCheckpoint[] postStepCheckpoints) {
            this.stepIndex = stepIndex;
            this.activeMask = activeMask;
            this.producedTokens = producedTokens;
            this.postStepCheckpoints = postStepCheckpoints;
        }
    }

    private final int pipelineDepth;
    private final LaneState[] lanes;
    private final InFlightSlot[] ring;
    private int ringHead = 0;
    private int ringTail = 0;
    private int ringCount = 0;
    private int nextStepIndex = 0;
    private final List<CommittedToken> committed = new ArrayList<>();
    private final Stats stats = new Stats();

    public PipelinedDecodeFeedbackController(LaneSpec[] specs, int pipelineDepth) {
        Objects.requireNonNull(specs, "specs");
        if (specs.length == 0) {
            throw new IllegalArgumentException("At least one lane is required");
        }
        if (pipelineDepth < 1) {
            throw new IllegalArgumentException("pipelineDepth must be >= 1");
        }
        this.pipelineDepth = pipelineDepth;
        this.lanes = new LaneState[specs.length];
        for (int i = 0; i < specs.length; i++) {
            this.lanes[i] = new LaneState(Objects.requireNonNull(specs[i], "spec[" + i + "]"));
        }
        this.ring = new InFlightSlot[pipelineDepth];
    }

    /**
     * Run all lanes to completion (stop token or {@code maxTokens}), overlapping
     * up to {@code pipelineDepth} steps in flight and rolling back any overrun
     * steps deterministically.
     */
    public List<CommittedToken> runToCompletion(StepBackend backend) {
        Objects.requireNonNull(backend, "backend");
        while (hasActiveLane() || ringCount > 0) {
            if (hasActiveLane() && ringCount < pipelineDepth) {
                submitOneStep(backend);
            }
            if (ringCount == pipelineDepth || !hasActiveLane()) {
                drainOldestSlot(backend);
            }
        }
        return Collections.unmodifiableList(committed);
    }

    private void submitOneStep(StepBackend backend) {
        final int n = lanes.length;
        boolean[] activeMask = new boolean[n];
        int[] kvPos = new int[n];
        int[] rngPos = new int[n];
        for (int i = 0; i < n; i++) {
            activeMask[i] = lanes[i].active;
            kvPos[i] = lanes[i].kvPos;
            rngPos[i] = lanes[i].rngPos;
        }

        int[] produced = backend.submitStep(activeMask, kvPos, rngPos);
        if (produced == null || produced.length != n) {
            throw new IllegalStateException("StepBackend returned malformed token array");
        }

        // Speculatively advance lane counters and snapshot post-step checkpoints
        // so that if this slot triggers termination, any later in-flight steps
        // can be rolled back cleanly to this exact boundary.
        LaneCheckpoint[] checkpoints = new LaneCheckpoint[n];
        for (int i = 0; i < n; i++) {
            if (activeMask[i]) {
                lanes[i].seqLen++;
                lanes[i].kvPos++;
                lanes[i].rngPos++;
                lanes[i].lastToken = produced[i];
            }
            checkpoints[i] = lanes[i].checkpoint();
        }

        ring[ringTail] = new InFlightSlot(nextStepIndex++, activeMask, produced.clone(), checkpoints);
        ringTail = (ringTail + 1) % pipelineDepth;
        ringCount++;
        stats.stepsSubmitted++;
    }

    private void drainOldestSlot(StepBackend backend) {
        InFlightSlot slot = ring[ringHead];
        ring[ringHead] = null;
        ringHead = (ringHead + 1) % pipelineDepth;
        ringCount--;
        if (ringCount == 0 && hasActiveLane()) {
            stats.criticalPathSyncs++;
        }

        final int n = lanes.length;
        for (int i = 0; i < n; i++) {
            if (!slot.activeMask[i]) continue;
            LaneState lane = lanes[i];
            // If a prior drained slot already terminated this lane, discard this overrun.
            if (!lane.active && lane.emitted >= lane.maxTokens) {
                continue;
            }
            int token = slot.producedTokens[i];
            committed.add(new CommittedToken(i, token, slot.stepIndex));
            lane.emitted++;
            stats.tokensCommitted++;

            boolean hitStop = (token == lane.stopToken);
            boolean hitMax = (lane.emitted >= lane.maxTokens);
            if (hitStop || hitMax) {
                // Restore exact post-step checkpoint of the terminating slot
                // (undoing any speculative increments from newer in-flight slots).
                LaneCheckpoint cp = slot.postStepCheckpoints[i];
                int overrunSteps = lane.kvPos - cp.kvPos;
                lane.restore(cp);
                lane.active = false;
                if (overrunSteps > 0) {
                    backend.rollbackLane(i, cp.kvPos, cp.rngPos);
                    stats.overrunRollbacks += overrunSteps;
                    // Mark this lane inactive in all remaining queued ring slots
                    // so their speculative outputs are never committed.
                    for (int k = 0; k < ringCount; k++) {
                        InFlightSlot queued = ring[(ringHead + k) % pipelineDepth];
                        if (queued != null) {
                            queued.activeMask[i] = false;
                        }
                    }
                }
            }
        }
    }

    private boolean hasActiveLane() {
        for (LaneState lane : lanes) {
            if (lane.active) return true;
        }
        return false;
    }

    public LaneState getLaneState(int lane) {
        return lanes[lane];
    }

    public Stats getStats() {
        return stats;
    }
}
