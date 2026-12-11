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

package org.deeplearning4j.models.embeddings.learning;

import org.deeplearning4j.models.embeddings.WeightLookupTable;
import org.deeplearning4j.models.embeddings.learning.impl.elements.BatchSequences;
import org.deeplearning4j.models.embeddings.loader.VectorsConfiguration;
import org.deeplearning4j.models.sequencevectors.interfaces.SequenceIterator;
import org.deeplearning4j.models.sequencevectors.sequence.Sequence;
import org.deeplearning4j.models.sequencevectors.sequence.SequenceElement;
import org.deeplearning4j.models.word2vec.wordstore.VocabCache;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.conf.WorkspaceConfiguration;
import org.nd4j.linalg.api.memory.enums.*;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.util.DeviceLocalNDArray;

import java.util.concurrent.atomic.AtomicLong;

public interface ElementsLearningAlgorithm<T extends SequenceElement> {
    default WorkspaceConfiguration workspaceConfig() {
       return  WorkspaceConfiguration.builder()
               .policyAllocation(AllocationPolicy.STRICT)
               .maxSize(3000)
               .minSize(1000)
               .policyReset(ResetPolicy.BLOCK_LEFT)
               .policySpill(SpillPolicy.EXTERNAL)
               .initialSize(1000)
               .build();
    }

    String getCodeName();

    void configure(VocabCache<T> vocabCache, WeightLookupTable<T> lookupTable, VectorsConfiguration configuration);

    void pretrain(SequenceIterator<T> iterator);

    /**
     * This method does training over the sequence of elements passed into it
     *
     * @param sequence
     * @param nextRandom
     * @param learningRate
     * @return average score for this sequence
     */
    double learnSequence(Sequence<T> sequence, AtomicLong nextRandom, double learningRate);


    boolean isEarlyTerminationHit();

    void finish();

    void finish(INDArray inferenceVector);

    /**
     * Synchronize per-device parameter replicas back to the lookup table and rebroadcast across devices
     * after multi-device training.
     *
     * @param deviceSequenceCounts number of sequences trained on each device during the epoch
     */
    default void synchronizeDevices(long[] deviceSequenceCounts) {
    }

    /**
     * Merges updated per-device replicas of a {@link DeviceLocalNDArray} into {@code target} (weighted by
     * each device's trained sequence count) and rebroadcasts the synchronized array to all devices.
     */
    static void synchronizeDeviceLocalArray(DeviceLocalNDArray deviceLocal, INDArray target, long[] deviceSequenceCounts) {
        if (deviceLocal == null || target == null || target.isEmpty() || deviceSequenceCounts == null) {
            return;
        }
        int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
        if (numDevices <= 1) {
            return;
        }
        int limit = Math.min(numDevices, deviceSequenceCounts.length);
        long totalSeqs = 0;
        int activeDevices = 0;
        int singleActiveDevice = -1;
        for (int d = 0; d < limit; d++) {
            INDArray replica = deviceLocal.get(d);
            if (deviceSequenceCounts[d] > 0 && replica != null && !replica.wasClosed()) {
                totalSeqs += deviceSequenceCounts[d];
                activeDevices++;
                singleActiveDevice = d;
            }
        }
        if (activeDevices == 0 || totalSeqs == 0) {
            return;
        }

        Integer targetDeviceObj = Nd4j.getAffinityManager().getDeviceForArray(target);
        Integer prevDeviceObj = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        int prevDevice = prevDeviceObj != null ? prevDeviceObj : 0;
        int targetDevice = (targetDeviceObj != null && targetDeviceObj >= 0 && targetDeviceObj < numDevices)
                ? targetDeviceObj : prevDevice;

        boolean switched = false;
        try (MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
            if (prevDevice != targetDevice) {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(targetDevice);
                switched = true;
            }
            if (activeDevices == 1) {
                INDArray src = deviceLocal.get(singleActiveDevice);
                if (src != target) {
                    INDArray copyOnTarget = Nd4j.getAffinityManager().replicateToDevice(targetDevice, src);
                    try {
                        target.assign(copyOnTarget);
                    } finally {
                        if (copyOnTarget != null && copyOnTarget != src && copyOnTarget != target) {
                            copyOnTarget.close();
                        }
                    }
                }
            } else {
                INDArray accumulator = Nd4j.zerosLike(target);
                try {
                    for (int d = 0; d < limit; d++) {
                        if (deviceSequenceCounts[d] <= 0) {
                            continue;
                        }
                        INDArray src = deviceLocal.get(d);
                        if (src == null || src.wasClosed()) {
                            continue;
                        }
                        double weight = (double) deviceSequenceCounts[d] / (double) totalSeqs;
                        if (d == targetDevice) {
                            try (INDArray scaled = src.mul(weight)) {
                                accumulator.addi(scaled);
                            }
                        } else {
                            INDArray copyOnTarget = Nd4j.getAffinityManager().replicateToDevice(targetDevice, src);
                            try {
                                copyOnTarget.muli(weight);
                                accumulator.addi(copyOnTarget);
                            } finally {
                                if (copyOnTarget != null && copyOnTarget != src) {
                                    copyOnTarget.close();
                                }
                            }
                        }
                    }
                    target.assign(accumulator);
                } finally {
                    accumulator.close();
                }
            }
            Nd4j.getExecutioner().commit();
        } finally {
            if (switched) {
                Nd4j.getAffinityManager().setDeviceForCurrentThread(prevDevice);
            }
        }
        deviceLocal.broadcast(target);
    }
}
