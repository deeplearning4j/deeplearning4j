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

package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.execution.CollectiveCommunicator;
import org.nd4j.autodiff.samediff.execution.PeerFabricAdmission;
import org.nd4j.autodiff.samediff.execution.PeerFabricAdmission.FailureCode;
import org.nd4j.autodiff.samediff.execution.PeerFabricAdmission.PeerFabricException;
import org.nd4j.autodiff.samediff.execution.PeerFabricAdmission.Receipt;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.atomic.AtomicReferenceArray;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Host validation suite for {@link PeerFabricAdmission}: exercises healthy
 * 2-rank and 4-rank meshes, single-rank bypass, silent zero-fill detection,
 * 1-bit tail corruption, self-read aliasing, topology mismatch, transport
 * failure, and watchdog timeout.
 */
@DisplayName("DSP Peer-Fabric Startup Integrity Admission Tests")
public class DspPeerFabricAdmissionTest {

    private enum FaultMode {
        NONE,
        ZERO_FILL_SEND_RECV,
        BIT_FLIP_TAIL_SEND_RECV,
        SELF_READ_ALLGATHER,
        TRANSPORT_ERROR,
        HANG_FOR_TIMEOUT
    }

    private static final class FabricMesh {
        final int world;
        final FaultMode faultMode;
        final int faultOrigin;
        final int faultDest;
        final Map<Long, BlockingQueue<int[]>> channels = new ConcurrentHashMap<>();
        final CyclicBarrier agBarrier;
        final AtomicReferenceArray<int[]> agSlots;

        FabricMesh(int world, FaultMode faultMode, int faultOrigin, int faultDest) {
            this.world = world;
            this.faultMode = faultMode;
            this.faultOrigin = faultOrigin;
            this.faultDest = faultDest;
            this.agBarrier = new CyclicBarrier(world);
            this.agSlots = new AtomicReferenceArray<>(world);
        }

        BlockingQueue<int[]> channel(int from, int to) {
            long key = (((long) from) << 32) | (to & 0xFFFFFFFFL);
            return channels.computeIfAbsent(key, k -> new LinkedBlockingQueue<>());
        }

        CollectiveCommunicator[] createComms() {
            CollectiveCommunicator[] comms = new CollectiveCommunicator[world];
            for (int r = 0; r < world; r++) {
                comms[r] = new MeshComm(this, r);
            }
            return comms;
        }
    }

    private static final class MeshComm implements CollectiveCommunicator {
        private final FabricMesh mesh;
        private final int rank;

        MeshComm(FabricMesh mesh, int rank) {
            this.mesh = mesh;
            this.rank = rank;
        }

        @Override
        public int getNumRanks() {
            return mesh.world;
        }

        @Override
        public int getRank() {
            return rank;
        }

        @Override
        public void allReduceSum(INDArray tensor) {
            throw new UnsupportedOperationException();
        }

        @Override
        public void allReduce(INDArray sendBuf, INDArray recvBuf, int reduceOp) {
            throw new UnsupportedOperationException();
        }

        @Override
        public INDArray allGather(INDArray localData) {
            int[] local = localData.toIntVector();
            mesh.agSlots.set(rank, local);
            try {
                mesh.agBarrier.await();
            } catch (Exception e) {
                throw new RuntimeException("AllGather barrier failed", e);
            }
            int cols = local.length;
            int[][] gathered = new int[mesh.world][cols];
            for (int r = 0; r < mesh.world; r++) {
                int src = r;
                if (mesh.faultMode == FaultMode.SELF_READ_ALLGATHER
                        && rank == mesh.faultOrigin && r == mesh.faultDest) {
                    // Simulate self-read aliasing: read own poisoned slot instead of dest's slot
                    src = rank;
                }
                gathered[r] = mesh.agSlots.get(src).clone();
            }
            try {
                mesh.agBarrier.await();
            } catch (Exception e) {
                throw new RuntimeException("AllGather post-barrier failed", e);
            }
            return Nd4j.createFromArray(gathered);
        }

        @Override
        public INDArray allGatherAlongDim(INDArray localData, int dim) {
            return allGather(localData);
        }

        @Override
        public void reduceScatter(INDArray sendBuf, INDArray recvBuf, int reduceOp) {
            throw new UnsupportedOperationException();
        }

        @Override
        public void send(INDArray data, int peerRank) {
            if (mesh.faultMode == FaultMode.TRANSPORT_ERROR
                    && rank == mesh.faultOrigin && peerRank == mesh.faultDest) {
                throw new RuntimeException("injected P2P copy failure");
            }
            if (mesh.faultMode == FaultMode.HANG_FOR_TIMEOUT
                    && rank == mesh.faultOrigin && peerRank == mesh.faultDest) {
                try {
                    Thread.sleep(60_000L);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
                return;
            }
            int[] payload = data.toIntVector();
            if (mesh.faultMode == FaultMode.ZERO_FILL_SEND_RECV
                    && rank == mesh.faultOrigin && peerRank == mesh.faultDest) {
                Arrays.fill(payload, 0);
            } else if (mesh.faultMode == FaultMode.BIT_FLIP_TAIL_SEND_RECV
                    && rank == mesh.faultOrigin && peerRank == mesh.faultDest) {
                payload[payload.length - 1] ^= 0x0000_0001;
            }
            mesh.channel(rank, peerRank).add(payload);
        }

        @Override
        public void recv(INDArray recvBuf, int peerRank) {
            try {
                int[] payload = mesh.channel(peerRank, rank).take();
                try (INDArray tmp = Nd4j.createFromArray(payload)) {
                    recvBuf.assign(tmp);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("recv interrupted", e);
            }
        }

        @Override
        public String backendName() {
            return "FakeMesh";
        }

        @Override
        public void close() {
        }
    }

    @Test
    @DisplayName("Single-rank communicator skips probe allocations and returns single-rank receipt")
    void singleRankSkipsProbe() {
        CollectiveCommunicator[] comms = new FabricMesh(1, FaultMode.NONE, -1, -1).createComms();
        Receipt r = PeerFabricAdmission.verifyGroup(comms, 1024, PeerFabricAdmission.DEFAULT_SEED, 5_000L);
        assertEquals(1, r.getWorldSize());
        assertEquals("single-rank", r.getRoute());
        assertEquals(0, r.getVerifiedOrderedPairs());
    }

    @Test
    @DisplayName("Healthy 2-rank and 4-rank full meshes verify all N*(N-1) ordered pairs with SHA-256 consensus")
    void healthyTwoAndFourRankMeshes() {
        Receipt r2 = PeerFabricAdmission.verifyGroup(
                new FabricMesh(2, FaultMode.NONE, -1, -1).createComms(),
                4096, 0x1234L, 10_000L);
        assertEquals(2, r2.getWorldSize());
        assertEquals(2, r2.getVerifiedOrderedPairs());
        assertEquals(64, r2.getGroupDigestHex().length());

        Receipt r4 = PeerFabricAdmission.verifyGroup(
                new FabricMesh(4, FaultMode.NONE, -1, -1).createComms(),
                2048, 0x5678L, 10_000L);
        assertEquals(4, r4.getWorldSize());
        assertEquals(12, r4.getVerifiedOrderedPairs());
        assertNotNull(r4.getPerRankDigestHex());
        assertEquals(4, r4.getPerRankDigestHex().length);
    }

    @Test
    @DisplayName("Silent zero-fill classified as PEER_FABRIC_ZERO_FILL naming ordered pair")
    void detectsSilentZeroFill() {
        CollectiveCommunicator[] comms =
                new FabricMesh(2, FaultMode.ZERO_FILL_SEND_RECV, 0, 1).createComms();
        PeerFabricException ex = assertThrows(PeerFabricException.class,
                () -> PeerFabricAdmission.verifyGroup(comms, 1024, 0xABCDL, 5_000L));
        assertEquals(FailureCode.PEER_FABRIC_ZERO_FILL, ex.getFailureCode());
        assertEquals(0, ex.getOriginRank());
        assertEquals(1, ex.getDestRank());
    }

    @Test
    @DisplayName("Single-bit tail corruption classified as PEER_FABRIC_MISMATCH")
    void detectsBitFlipTailCorruption() {
        // Inject corruption on wire 1->0: pair 0->1 catches it immediately on its return echo leg.
        CollectiveCommunicator[] comms =
                new FabricMesh(2, FaultMode.BIT_FLIP_TAIL_SEND_RECV, 1, 0).createComms();
        PeerFabricException ex = assertThrows(PeerFabricException.class,
                () -> PeerFabricAdmission.verifyGroup(comms, 1024, 0xABCDL, 5_000L));
        assertEquals(FailureCode.PEER_FABRIC_MISMATCH, ex.getFailureCode());
        assertEquals(0, ex.getOriginRank());
        assertEquals(1, ex.getDestRank());
    }

    @Test
    @DisplayName("AllGather self-read aliasing caught by complemented poison")
    void detectsAllGatherSelfReadAliasing() {
        CollectiveCommunicator[] comms =
                new FabricMesh(3, FaultMode.SELF_READ_ALLGATHER, 0, 2).createComms();
        PeerFabricException ex = assertThrows(PeerFabricException.class,
                () -> PeerFabricAdmission.verifyGroup(comms, 1024, 0xBEEFL, 5_000L));
        assertEquals(FailureCode.PEER_FABRIC_MISMATCH, ex.getFailureCode());
        assertEquals(0, ex.getOriginRank());
        assertEquals(2, ex.getDestRank());
    }

    @Test
    @DisplayName("Transport failure classified as PEER_FABRIC_COPY")
    void detectsTransportError() {
        CollectiveCommunicator[] comms =
                new FabricMesh(2, FaultMode.TRANSPORT_ERROR, 0, 1).createComms();
        PeerFabricException ex = assertThrows(PeerFabricException.class,
                () -> PeerFabricAdmission.verifyGroup(comms, 1024, 0x1111L, 5_000L));
        assertEquals(FailureCode.PEER_FABRIC_COPY, ex.getFailureCode());
    }

    @Test
    @DisplayName("Stalled peer transfer trips watchdog with PEER_FABRIC_TIMEOUT")
    void detectsWatchdogTimeout() {
        CollectiveCommunicator[] comms =
                new FabricMesh(2, FaultMode.HANG_FOR_TIMEOUT, 0, 1).createComms();
        PeerFabricException ex = assertThrows(PeerFabricException.class,
                () -> PeerFabricAdmission.verifyGroup(comms, 1024, 0x2222L, 300L));
        assertEquals(FailureCode.PEER_FABRIC_TIMEOUT, ex.getFailureCode());
        assertTrue(ex.getMessage().contains("0->1"));
    }

    @Test
    @DisplayName("Invalid rank topology refused with PEER_FABRIC_TOPOLOGY")
    void detectsInvalidTopology() {
        CollectiveCommunicator[] comms =
                new FabricMesh(2, FaultMode.NONE, -1, -1).createComms();
        comms[1] = null;
        PeerFabricException ex = assertThrows(PeerFabricException.class,
                () -> PeerFabricAdmission.verifyGroup(comms, 1024, 0x3333L, 5_000L));
        assertEquals(FailureCode.PEER_FABRIC_TOPOLOGY, ex.getFailureCode());
    }
}
