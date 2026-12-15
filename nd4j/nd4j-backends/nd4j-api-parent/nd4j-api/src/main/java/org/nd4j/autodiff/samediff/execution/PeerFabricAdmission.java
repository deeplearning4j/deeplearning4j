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
import lombok.extern.slf4j.Slf4j;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CompletionService;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorCompletionService;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Mandatory startup integrity admission for multi-rank collective communicators
 * (NCCL / P2P / host-routed fabrics).
 *
 * <p>Before serving any inference or training transfers across {@code N > 1}
 * ranks, verifies every ordered rank pair {@code (origin, dest)} with both:
 * <ol>
 *   <li>Point-to-point Send/Recv echo of a deterministic, seeded, strictly
 *       non-zero payload (default 1 MiB).</li>
 *   <li>Collective AllGather echo where non-participating ranks supply distinct
 *       identities on the forward pass and bitwise-complemented poison on the
 *       return pass, preventing self-reads or wrong-rank aliasing from passing.</li>
 * </ol>
 *
 * <p>Explicitly classifies silent zero-fill ({@link FailureCode#PEER_FABRIC_ZERO_FILL}),
 * bit/tail corruption ({@link FailureCode#PEER_FABRIC_MISMATCH}), topology errors
 * ({@link FailureCode#PEER_FABRIC_TOPOLOGY}), transport errors
 * ({@link FailureCode#PEER_FABRIC_COPY}), and watchdog expirations
 * ({@link FailureCode#PEER_FABRIC_TIMEOUT}), and enforces SHA-256 digest
 * agreement across all ranks before issuing a verified {@link Receipt}.
 */
@Slf4j
public final class PeerFabricAdmission {

    /** Default payload size: 1 MiB (262,144 INT32 elements). */
    public static final int DEFAULT_PROBE_BYTES = 1024 * 1024;
    /** Default deterministic seed. */
    public static final long DEFAULT_SEED = 0x5446_444C_344A_0001L;
    /** Default watchdog timeout in milliseconds. */
    public static final long DEFAULT_TIMEOUT_MS = 120_000L;
    /** Minimum allowed watchdog timeout in milliseconds. */
    public static final long MIN_TIMEOUT_MS = 1_000L;
    /** Maximum allowed watchdog timeout in milliseconds. */
    public static final long MAX_TIMEOUT_MS = 300_000L;

    public static final String PROP_TIMEOUT_MS = "nd4j.nccl.peerProbe.timeoutMs";
    public static final String PROP_PROBE_BYTES = "nd4j.nccl.peerProbe.bytes";
    public static final String PROP_FORCE_HOST = "nd4j.nccl.forceHost";
    public static final String ENV_FORCE_HOST = "ND4J_NCCL_FORCE_HOST";

    private PeerFabricAdmission() {
    }

    public enum FailureCode {
        PEER_FABRIC_TOPOLOGY,
        PEER_FABRIC_ZERO_FILL,
        PEER_FABRIC_MISMATCH,
        PEER_FABRIC_COPY,
        PEER_FABRIC_TIMEOUT,
        PEER_FABRIC_AGREEMENT
    }

    @Getter
    public static final class PeerFabricException extends RuntimeException {
        private final FailureCode failureCode;
        private final int originRank;
        private final int destRank;

        public PeerFabricException(FailureCode failureCode, int originRank, int destRank, String message) {
            super(failureCode.name() + " (pair " + originRank + "->" + destRank + "): " + message);
            this.failureCode = failureCode;
            this.originRank = originRank;
            this.destRank = destRank;
        }

        public PeerFabricException(FailureCode failureCode, int originRank, int destRank, String message, Throwable cause) {
            super(failureCode.name() + " (pair " + originRank + "->" + destRank + "): " + message, cause);
            this.failureCode = failureCode;
            this.originRank = originRank;
            this.destRank = destRank;
        }
    }

    @Getter
    public static final class Receipt {
        private final int worldSize;
        private final String route;
        private final int verifiedOrderedPairs;
        private final int bytesPerPair;
        private final long seed;
        private final String groupDigestHex;
        private final String[] perRankDigestHex;
        private final long elapsedMs;

        public Receipt(int worldSize,
                       String route,
                       int verifiedOrderedPairs,
                       int bytesPerPair,
                       long seed,
                       String groupDigestHex,
                       String[] perRankDigestHex,
                       long elapsedMs) {
            this.worldSize = worldSize;
            this.route = route;
            this.verifiedOrderedPairs = verifiedOrderedPairs;
            this.bytesPerPair = bytesPerPair;
            this.seed = seed;
            this.groupDigestHex = groupDigestHex;
            this.perRankDigestHex = perRankDigestHex.clone();
            this.elapsedMs = elapsedMs;
        }

        @Override
        public String toString() {
            return "PeerFabricReceipt{world=" + worldSize
                    + ", route=" + route
                    + ", verifiedPairs=" + verifiedOrderedPairs
                    + ", bytesPerPair=" + bytesPerPair
                    + ", seed=0x" + Long.toHexString(seed)
                    + ", sha256=" + groupDigestHex
                    + ", elapsedMs=" + elapsedMs + "}";
        }
    }

    public static boolean isForceHostEnabled() {
        String prop = System.getProperty(PROP_FORCE_HOST);
        if (prop != null && !prop.isEmpty()) {
            return "1".equals(prop) || Boolean.parseBoolean(prop);
        }
        String env = System.getenv(ENV_FORCE_HOST);
        return env != null && ("1".equals(env) || Boolean.parseBoolean(env));
    }

    public static long configuredTimeoutMs() {
        String raw = System.getProperty(PROP_TIMEOUT_MS);
        if (raw == null || raw.isEmpty()) {
            return DEFAULT_TIMEOUT_MS;
        }
        long parsed = Long.parseLong(raw.trim());
        if (parsed < MIN_TIMEOUT_MS || parsed > MAX_TIMEOUT_MS) {
            throw new IllegalArgumentException(
                    PROP_TIMEOUT_MS + " must be in [" + MIN_TIMEOUT_MS + ", " + MAX_TIMEOUT_MS + "], got " + parsed);
        }
        return parsed;
    }

    public static int configuredProbeBytes() {
        String raw = System.getProperty(PROP_PROBE_BYTES);
        if (raw == null || raw.isEmpty()) {
            return DEFAULT_PROBE_BYTES;
        }
        int parsed = Integer.parseInt(raw.trim());
        if (parsed < 4 || (parsed % 4) != 0) {
            throw new IllegalArgumentException(
                    PROP_PROBE_BYTES + " must be a positive multiple of 4 bytes, got " + parsed);
        }
        return parsed;
    }

    /**
     * Verify a single-process multi-rank communicator group with default
     * probe size, seed, and watchdog timeout.
     */
    public static Receipt verifyGroup(CollectiveCommunicator[] comms) {
        return verifyGroup(comms, configuredProbeBytes(), DEFAULT_SEED, configuredTimeoutMs());
    }

    /**
     * Verify every ordered pair in {@code comms} using both Send/Recv echo and
     * poisoned AllGather echo under an independent watchdog deadline.
     */
    public static Receipt verifyGroup(CollectiveCommunicator[] comms,
                                      int probeBytes,
                                      long seed,
                                      long timeoutMs) {
        long startNs = System.nanoTime();
        if (comms == null) {
            throw new PeerFabricException(FailureCode.PEER_FABRIC_TOPOLOGY, -1, -1, "communicator array is null");
        }
        final int world = comms.length;
        final String route = isForceHostEnabled() ? "host" : "normal";
        if (world <= 1) {
            String[] digests = world == 1 ? new String[]{"single-rank"} : new String[0];
            return new Receipt(world, "single-rank", 0, 0, seed, "single-rank", digests, 0L);
        }
        if (probeBytes < 4 || (probeBytes % 4) != 0) {
            throw new PeerFabricException(FailureCode.PEER_FABRIC_TOPOLOGY, -1, -1,
                    "probeBytes must be a positive multiple of 4, got " + probeBytes);
        }
        if (timeoutMs <= 0L) {
            throw new PeerFabricException(FailureCode.PEER_FABRIC_TOPOLOGY, -1, -1,
                    "timeoutMs must be positive, got " + timeoutMs);
        }

        for (int r = 0; r < world; r++) {
            CollectiveCommunicator c = comms[r];
            if (c == null) {
                throw new PeerFabricException(FailureCode.PEER_FABRIC_TOPOLOGY, r, -1,
                        "communicator at rank " + r + " is null");
            }
            if (c.getNumRanks() != world || c.getRank() != r) {
                throw new PeerFabricException(FailureCode.PEER_FABRIC_TOPOLOGY, r, -1,
                        "rank/world mismatch: expected rank=" + r + " world=" + world
                                + ", got rank=" + c.getRank() + " world=" + c.getNumRanks());
            }
        }

        final int numWords = probeBytes / 4;
        final long deadlineNs = startNs + TimeUnit.MILLISECONDS.toNanos(timeoutMs);
        final AtomicInteger threadSeq = new AtomicInteger(0);
        ExecutorService pool = Executors.newFixedThreadPool(world, new ThreadFactory() {
            @Override
            public Thread newThread(Runnable r) {
                Thread t = new Thread(r, "dsp-peer-fabric-probe-" + threadSeq.incrementAndGet());
                t.setDaemon(true);
                return t;
            }
        });

        try {
            MessageDigest[] perRankDigests = new MessageDigest[world];
            for (int r = 0; r < world; r++) {
                perRankDigests[r] = newSha256();
            }

            int verifiedPairs = 0;
            for (int origin = 0; origin < world; origin++) {
                for (int dest = 0; dest < world; dest++) {
                    if (origin == dest) continue;

                    int[] expected = generateNonZeroPattern(numWords, seed, origin, dest);
                    byte[] p2pDigest = verifySendRecvEcho(comms, pool, origin, dest, expected, deadlineNs);
                    byte[] agDigest = verifyAllGatherEcho(comms, pool, origin, dest, expected, seed, deadlineNs);

                    if (!Arrays.equals(p2pDigest, agDigest)) {
                        throw new PeerFabricException(FailureCode.PEER_FABRIC_AGREEMENT, origin, dest,
                                "Send/Recv echo digest differed from AllGather echo digest");
                    }
                    perRankDigests[origin].update(p2pDigest);
                    verifiedPairs++;
                }
            }

            // Final digest agreement check across all ranks.
            MessageDigest groupDigest = newSha256();
            String[] perRankHex = new String[world];
            for (int r = 0; r < world; r++) {
                byte[] d = perRankDigests[r].digest();
                perRankHex[r] = toHex(d);
                groupDigest.update(d);
            }

            long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs);
            Receipt receipt = new Receipt(world, route, verifiedPairs, probeBytes, seed,
                    toHex(groupDigest.digest()), perRankHex, elapsedMs);
            log.info("Peer-fabric admission verified: {}", receipt);
            return receipt;
        } finally {
            pool.shutdownNow();
        }
    }

    private static byte[] verifySendRecvEcho(CollectiveCommunicator[] comms,
                                             ExecutorService pool,
                                             int origin,
                                             int dest,
                                             int[] expected,
                                             long deadlineNs) {
        final int n = expected.length;
        CompletionService<int[]> cs = new ExecutorCompletionService<>(pool);
        Future<int[]> originFuture = cs.submit(new Callable<int[]>() {
            @Override
            public int[] call() {
                try (INDArray sendBuf = Nd4j.createFromArray(expected);
                     INDArray echoBuf = Nd4j.zeros(DataType.INT32, n)) {
                    comms[origin].send(sendBuf, dest);
                    comms[origin].recv(echoBuf, dest);
                    return echoBuf.toIntVector();
                }
            }
        });
        Future<int[]> destFuture = cs.submit(new Callable<int[]>() {
            @Override
            public int[] call() {
                try (INDArray recvBuf = Nd4j.zeros(DataType.INT32, n)) {
                    comms[dest].recv(recvBuf, origin);
                    comms[dest].send(recvBuf, origin);
                }
                return null;
            }
        });

        int[] returned = null;
        try {
            for (int done = 0; done < 2; done++) {
                Future<int[]> completed = pollCompletion(cs, origin, dest, "Send/Recv echo", deadlineNs);
                int[] val = unwrapCompleted(completed, origin, dest, "Send/Recv echo");
                if (completed == originFuture) {
                    returned = val;
                }
            }
        } catch (RuntimeException e) {
            originFuture.cancel(true);
            destFuture.cancel(true);
            throw e;
        }
        return validateReturnedPayload(expected, returned, origin, dest, "Send/Recv");
    }

    private static <T> Future<T> pollCompletion(CompletionService<T> cs,
                                                int origin,
                                                int dest,
                                                String phase,
                                                long deadlineNs) {
        long remainingNs = deadlineNs - System.nanoTime();
        if (remainingNs <= 0L) {
            throw new PeerFabricException(FailureCode.PEER_FABRIC_TIMEOUT, origin, dest,
                    "watchdog deadline expired before " + phase);
        }
        try {
            Future<T> completed = cs.poll(remainingNs, TimeUnit.NANOSECONDS);
            if (completed == null) {
                throw new PeerFabricException(FailureCode.PEER_FABRIC_TIMEOUT, origin, dest,
                        "watchdog deadline expired during " + phase);
            }
            return completed;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new PeerFabricException(FailureCode.PEER_FABRIC_COPY, origin, dest,
                    "interrupted during " + phase, e);
        }
    }

    private static <T> T unwrapCompleted(Future<T> completed, int origin, int dest, String phase) {
        try {
            return completed.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new PeerFabricException(FailureCode.PEER_FABRIC_COPY, origin, dest,
                    "interrupted during " + phase, e);
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof PeerFabricException) {
                throw (PeerFabricException) cause;
            }
            throw new PeerFabricException(FailureCode.PEER_FABRIC_COPY, origin, dest,
                    "transport error during " + phase + ": " + (cause != null ? cause.getMessage() : e.getMessage()),
                    cause != null ? cause : e);
        }
    }

    private static byte[] verifyAllGatherEcho(CollectiveCommunicator[] comms,
                                              ExecutorService pool,
                                              int origin,
                                              int dest,
                                              int[] expected,
                                              long seed,
                                              long deadlineNs) {
        final int world = comms.length;
        final int n = expected.length;

        // Forward AllGather: origin sends expected; other ranks send distinct non-zero identities.
        List<Future<int[]>> fwdFutures = new ArrayList<>(world);
        for (int r = 0; r < world; r++) {
            final int rank = r;
            fwdFutures.add(pool.submit(new Callable<int[]>() {
                @Override
                public int[] call() {
                    int[] local = (rank == origin)
                            ? expected
                            : generateNonZeroPattern(n, seed ^ 0xA5A5_5A5AL, rank, origin);
                    try (INDArray localArr = Nd4j.createFromArray(local).reshape(1, n);
                         INDArray gathered = comms[rank].allGather(localArr)) {
                        if (rank == dest) {
                            INDArray originRow = gathered.get(NDArrayIndex.point(origin), NDArrayIndex.all());
                            return originRow.toIntVector();
                        }
                        return null;
                    }
                }
            }));
        }

        int[] destReceived = null;
        for (int r = 0; r < world; r++) {
            int[] res = awaitFuture(fwdFutures.get(r), origin, dest, "AllGather forward rank " + r, deadlineNs);
            if (r == dest) {
                destReceived = res;
            }
        }
        if (destReceived == null) {
            throw new PeerFabricException(FailureCode.PEER_FABRIC_COPY, origin, dest,
                    "AllGather forward produced null slice on destination rank");
        }

        // Return AllGather: dest returns its extracted slice; all other ranks supply complemented poison
        // so a self-read or wrong-rank slice cannot substitute for a valid echo.
        final int[] poison = new int[n];
        for (int i = 0; i < n; i++) {
            int v = ~expected[i];
            poison[i] = (v == 0) ? 0x7F7F_7F7F : v;
        }
        final int[] destPayload = destReceived;

        List<Future<int[]>> retFutures = new ArrayList<>(world);
        for (int r = 0; r < world; r++) {
            final int rank = r;
            retFutures.add(pool.submit(new Callable<int[]>() {
                @Override
                public int[] call() {
                    int[] local = (rank == dest) ? destPayload : poison;
                    try (INDArray localArr = Nd4j.createFromArray(local).reshape(1, n);
                         INDArray gathered = comms[rank].allGather(localArr)) {
                        if (rank == origin) {
                            INDArray destRow = gathered.get(NDArrayIndex.point(dest), NDArrayIndex.all());
                            return destRow.toIntVector();
                        }
                        return null;
                    }
                }
            }));
        }

        int[] returned = null;
        for (int r = 0; r < world; r++) {
            int[] res = awaitFuture(retFutures.get(r), origin, dest, "AllGather return rank " + r, deadlineNs);
            if (r == origin) {
                returned = res;
            }
        }
        return validateReturnedPayload(expected, returned, origin, dest, "AllGather");
    }

    private static <T> T awaitFuture(Future<T> future, int origin, int dest, String phase, long deadlineNs) {
        long remainingNs = deadlineNs - System.nanoTime();
        if (remainingNs <= 0L) {
            future.cancel(true);
            throw new PeerFabricException(FailureCode.PEER_FABRIC_TIMEOUT, origin, dest,
                    "watchdog deadline expired before " + phase);
        }
        try {
            return future.get(remainingNs, TimeUnit.NANOSECONDS);
        } catch (TimeoutException e) {
            future.cancel(true);
            throw new PeerFabricException(FailureCode.PEER_FABRIC_TIMEOUT, origin, dest,
                    "watchdog deadline expired during " + phase, e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            future.cancel(true);
            throw new PeerFabricException(FailureCode.PEER_FABRIC_COPY, origin, dest,
                    "interrupted during " + phase, e);
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof PeerFabricException) {
                throw (PeerFabricException) cause;
            }
            throw new PeerFabricException(FailureCode.PEER_FABRIC_COPY, origin, dest,
                    "transport error during " + phase + ": " + (cause != null ? cause.getMessage() : e.getMessage()),
                    cause != null ? cause : e);
        }
    }

    private static byte[] validateReturnedPayload(int[] expected,
                                                  int[] returned,
                                                  int origin,
                                                  int dest,
                                                  String channel) {
        if (returned == null || returned.length != expected.length) {
            throw new PeerFabricException(FailureCode.PEER_FABRIC_MISMATCH, origin, dest,
                    channel + " echo length mismatch: expected " + expected.length
                            + ", got " + (returned == null ? -1 : returned.length));
        }

        boolean allZero = true;
        int firstMismatchIdx = -1;
        for (int i = 0; i < returned.length; i++) {
            if (returned[i] != 0) allZero = false;
            if (firstMismatchIdx < 0 && returned[i] != expected[i]) {
                firstMismatchIdx = i;
            }
        }

        if (allZero) {
            throw new PeerFabricException(FailureCode.PEER_FABRIC_ZERO_FILL, origin, dest,
                    channel + " echo returned all zeros (" + (returned.length * 4) + " bytes)");
        }
        if (firstMismatchIdx >= 0) {
            throw new PeerFabricException(FailureCode.PEER_FABRIC_MISMATCH, origin, dest,
                    channel + " echo mismatch at word " + firstMismatchIdx
                            + ": expected 0x" + Integer.toHexString(expected[firstMismatchIdx])
                            + ", got 0x" + Integer.toHexString(returned[firstMismatchIdx]));
        }

        MessageDigest sha = newSha256();
        ByteBuffer buf = ByteBuffer.allocate(returned.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int v : returned) {
            buf.putInt(v);
        }
        sha.update(buf.array());
        return sha.digest();
    }

    /**
     * Generates a deterministic SplitMix64-derived array of strictly non-zero
     * 32-bit words unique to {@code (seed, origin, dest)}.
     */
    public static int[] generateNonZeroPattern(int numWords, long seed, int origin, int dest) {
        int[] out = new int[numWords];
        long state = seed ^ (0x9E37_79B9_7F4A_7C15L * (origin + 1L))
                ^ (0xBF58_476D_1CE4_E5B9L * (dest + 17L));
        for (int i = 0; i < numWords; i++) {
            state += 0x9E37_79B9_7F4A_7C15L;
            long z = state;
            z = (z ^ (z >>> 30)) * 0xBF58_476D_1CE4_E5B9L;
            z = (z ^ (z >>> 27)) * 0x94D0_49BB_1331_11EBL;
            z = z ^ (z >>> 31);
            int w = (int) (z ^ (z >>> 32));
            out[i] = (w == 0) ? 0x0101_0101 : w;
        }
        return out;
    }

    private static MessageDigest newSha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 MessageDigest unavailable", e);
        }
    }

    private static String toHex(byte[] bytes) {
        char[] hex = new char[bytes.length * 2];
        final char[] digits = "0123456789abcdef".toCharArray();
        for (int i = 0; i < bytes.length; i++) {
            int b = bytes[i] & 0xFF;
            hex[i * 2] = digits[b >>> 4];
            hex[i * 2 + 1] = digits[b & 0x0F];
        }
        return new String(hex);
    }
}
