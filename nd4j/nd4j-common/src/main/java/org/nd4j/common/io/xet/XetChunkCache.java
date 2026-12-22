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
package org.nd4j.common.io.xet;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

/**
 * Bounded, content-addressed on-disk LRU cache for compressed Xet XORB chunk ranges.
 *
 * <p>Shares {@code ~/.kompile/cache/xet} automatically when {@code ~/.kompile} exists,
 * otherwise defaults to {@code ~/.nd4j/cache/xet}.</p>
 */
public final class XetChunkCache {

    private static final Logger log = LoggerFactory.getLogger(XetChunkCache.class);
    public static final String CACHE_DIR_PROP = "nd4j.xet.cache.dir";
    public static final String CACHE_DIR_ENV = "ND4J_XET_CACHE_DIR";
    public static final String CACHE_MAX_BYTES_PROP = "nd4j.xet.cache.maxBytes";
    public static final String CACHE_MAX_BYTES_ENV = "ND4J_XET_CACHE_MAX_BYTES";
    public static final long DEFAULT_MAX_BYTES = 8L * 1024L * 1024L * 1024L; // 8 GiB
    private static final long EVICT_CHECK_WRITE_STRIDE = 128L * 1024L * 1024L;
    private static final Pattern RANGE_FILE_PATTERN = Pattern.compile("^([0-9]+)-([0-9]+)\\.xorb$");
    private static final Pattern SAFE_HEX_64 = Pattern.compile("^[0-9a-f]{64}$");

    private static volatile XetChunkCache defaultInstance;

    private final Path rootDir;
    private final long maxBytes;
    private final AtomicLong bytesWrittenSincePrune = new AtomicLong(0L);
    private final AtomicBoolean pruning = new AtomicBoolean(false);
    private final AtomicLong hits = new AtomicLong(0L);
    private final AtomicLong misses = new AtomicLong(0L);

    public XetChunkCache(Path rootDir, long maxBytes) {
        this.rootDir = rootDir.toAbsolutePath().normalize();
        this.maxBytes = Math.max(0L, maxBytes);
    }

    public static XetChunkCache defaultCache() {
        XetChunkCache existing = defaultInstance;
        if (existing != null) {
            return existing;
        }
        synchronized (XetChunkCache.class) {
            if (defaultInstance == null) {
                defaultInstance = new XetChunkCache(resolveDefaultCacheDir(), resolveDefaultMaxBytes());
            }
            return defaultInstance;
        }
    }

    public boolean isEnabled() {
        return maxBytes > 0L;
    }

    public Path rootDir() {
        return rootDir;
    }

    public long maxBytes() {
        return maxBytes;
    }

    public long hitCount() {
        return hits.get();
    }

    public long missCount() {
        return misses.get();
    }

    public byte[] get(String xorbHash, int wantStart, int wantEnd) {
        if (!isEnabled() || wantStart < 0 || wantEnd <= wantStart) {
            return null;
        }
        String normalizedHash = normalizeHash(xorbHash);
        if (normalizedHash == null) {
            return null;
        }
        Path xorbDir = xorbDirectory(normalizedHash);
        if (!Files.isDirectory(xorbDir)) {
            misses.incrementAndGet();
            return null;
        }

        Path exact = xorbDir.resolve(wantStart + "-" + wantEnd + ".xorb");
        if (Files.isRegularFile(exact)) {
            byte[] data = readAndTouch(exact);
            if (data != null && XorbDecoder.isValidSerializedRange(data, wantEnd - wantStart)) {
                hits.incrementAndGet();
                return data;
            }
            deleteQuietly(exact);
        }

        try (Stream<Path> entries = Files.list(xorbDir)) {
            List<Path> candidates = entries.collect(Collectors.toList());
            for (Path candidate : candidates) {
                String name = candidate.getFileName().toString();
                Matcher m = RANGE_FILE_PATTERN.matcher(name);
                if (!m.matches()) {
                    continue;
                }
                int a = Integer.parseInt(m.group(1));
                int b = Integer.parseInt(m.group(2));
                if (a <= wantStart && wantEnd <= b) {
                    byte[] full = readAndTouch(candidate);
                    if (full == null) {
                        continue;
                    }
                    byte[] sliced = XorbDecoder.sliceSerializedRange(full, a, b, wantStart, wantEnd);
                    if (sliced != null) {
                        hits.incrementAndGet();
                        return sliced;
                    }
                    deleteQuietly(candidate);
                }
            }
        } catch (IOException | NumberFormatException ignored) {
            // Treat unreadable cache dir as miss.
        }
        misses.incrementAndGet();
        return null;
    }

    public void put(String xorbHash, int chunkStart, int chunkEnd, byte[] serializedBytes) {
        if (!isEnabled() || serializedBytes == null || serializedBytes.length == 0
                || chunkStart < 0 || chunkEnd <= chunkStart) {
            return;
        }
        if (serializedBytes.length > maxBytes) {
            return;
        }
        String normalizedHash = normalizeHash(xorbHash);
        if (normalizedHash == null) {
            return;
        }
        Path xorbDir = xorbDirectory(normalizedHash);
        Path target = xorbDir.resolve(chunkStart + "-" + chunkEnd + ".xorb");
        if (Files.isRegularFile(target)) {
            return;
        }
        Path tmp = null;
        try {
            Files.createDirectories(xorbDir);
            tmp = Files.createTempFile(xorbDir, "." + chunkStart + "-" + chunkEnd + "-", ".tmp");
            Files.write(tmp, serializedBytes);
            try {
                Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException unsupported) {
                Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING);
            }
            tmp = null;
            if (bytesWrittenSincePrune.addAndGet(serializedBytes.length) >= EVICT_CHECK_WRITE_STRIDE) {
                bytesWrittenSincePrune.set(0L);
                evictIfNeeded();
            }
        } catch (IOException e) {
            log.debug("Failed writing Xet cache entry {}/{}-{}: {}", normalizedHash, chunkStart, chunkEnd, e.getMessage());
        } finally {
            if (tmp != null) {
                deleteQuietly(tmp);
            }
        }
    }

    private static final class CacheEntry {
        final Path path;
        final long size;
        final long mtimeMs;

        CacheEntry(Path path, long size, long mtimeMs) {
            this.path = path;
            this.size = size;
            this.mtimeMs = mtimeMs;
        }
    }

    public void evictIfNeeded() {
        if (!isEnabled() || !Files.isDirectory(rootDir)) {
            return;
        }
        if (!pruning.compareAndSet(false, true)) {
            return;
        }
        try {
            List<CacheEntry> entries = new ArrayList<>();
            long totalBytes = 0L;
            try (Stream<Path> walk = Files.walk(rootDir, 4)) {
                List<Path> paths = walk.filter(p -> Files.isRegularFile(p)
                        && p.getFileName().toString().endsWith(".xorb")).collect(Collectors.toList());
                for (Path p : paths) {
                    try {
                        long sz = Files.size(p);
                        long mtime = Files.getLastModifiedTime(p).toMillis();
                        entries.add(new CacheEntry(p, sz, mtime));
                        totalBytes += sz;
                    } catch (IOException ignored) {
                        // Concurrent delete; skip.
                    }
                }
            } catch (IOException ignored) {
                return;
            }
            if (totalBytes <= maxBytes) {
                return;
            }
            long targetBytes = (long) (maxBytes * 0.85);
            entries.sort(Comparator.comparingLong(e -> e.mtimeMs));
            for (CacheEntry entry : entries) {
                if (totalBytes <= targetBytes) {
                    break;
                }
                if (deleteQuietly(entry.path)) {
                    totalBytes -= entry.size;
                }
            }
        } finally {
            pruning.set(false);
        }
    }

    private Path xorbDirectory(String normalizedHash) {
        return rootDir.resolve(normalizedHash.substring(0, 2)).resolve(normalizedHash);
    }

    private static byte[] readAndTouch(Path file) {
        try {
            byte[] data = Files.readAllBytes(file);
            try {
                Files.setLastModifiedTime(file, FileTime.fromMillis(System.currentTimeMillis()));
            } catch (IOException ignored) {
                // Best-effort LRU touch.
            }
            return data;
        } catch (IOException ignored) {
            return null;
        }
    }

    private static boolean deleteQuietly(Path path) {
        try {
            return Files.deleteIfExists(path);
        } catch (IOException ignored) {
            return false;
        }
    }

    private static String normalizeHash(String hash) {
        if (hash == null) {
            return null;
        }
        String lower = hash.trim().toLowerCase(Locale.ROOT);
        return SAFE_HEX_64.matcher(lower).matches() ? lower : null;
    }

    public static Path resolveDefaultCacheDir() {
        String configured = firstNonBlank(
                System.getProperty(CACHE_DIR_PROP),
                System.getenv(CACHE_DIR_ENV),
                System.getProperty("kompile.xet.cache.dir"),
                System.getenv("KOMPILE_XET_CACHE_DIR"));
        if (configured != null) {
            return Path.of(configured);
        }
        Path kompileHome = Path.of(System.getProperty("user.home"), ".kompile");
        if (Files.isDirectory(kompileHome)) {
            return kompileHome.resolve("cache").resolve("xet");
        }
        return Path.of(System.getProperty("user.home"), ".nd4j", "cache", "xet");
    }

    public static long resolveDefaultMaxBytes() {
        String configured = firstNonBlank(
                System.getProperty(CACHE_MAX_BYTES_PROP),
                System.getenv(CACHE_MAX_BYTES_ENV),
                System.getProperty("kompile.xet.cache.maxBytes"),
                System.getenv("KOMPILE_XET_CACHE_MAX_BYTES"));
        if (configured != null) {
            try {
                return Math.max(0L, Long.parseLong(configured));
            } catch (NumberFormatException ignored) {
                // Fall back to default.
            }
        }
        return DEFAULT_MAX_BYTES;
    }

    private static String firstNonBlank(String... values) {
        for (String v : values) {
            if (v != null && !v.trim().isEmpty()) {
                return v.trim();
            }
        }
        return null;
    }
}
