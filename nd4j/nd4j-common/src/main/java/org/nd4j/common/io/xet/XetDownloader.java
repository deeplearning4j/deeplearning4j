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

import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Properties;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pure-Java 11 native HuggingFace Xet CAS/XORB downloader for DL4J ({@code samediff-llm}, {@code omnihub}).
 *
 * <p>Intentionally decoupled from {@link org.nd4j.common.io.ResumableDownloader} so minimal shaded
 * consumers of {@code ResumableDownloader} do not pull in extra classes.</p>
 */
public final class XetDownloader {

    private static final Logger log = LoggerFactory.getLogger(XetDownloader.class);

    public static final String XET_ENABLED_PROP = "nd4j.xet.enabled";
    public static final String XET_ENABLED_ENV = "ND4J_XET_ENABLED";
    public static final String XET_MIN_BYTES_PROP = "nd4j.xet.minBytes";
    public static final String XET_MIN_BYTES_ENV = "ND4J_XET_MIN_BYTES";
    public static final String XET_CONCURRENCY_PROP = "nd4j.xet.concurrency";
    public static final String XET_CONCURRENCY_ENV = "ND4J_XET_CONCURRENCY";
    public static final String XET_WINDOW_BYTES_PROP = "nd4j.xet.windowBytes";
    public static final String XET_WINDOW_BYTES_ENV = "ND4J_XET_WINDOW_BYTES";

    private static final long DEFAULT_MIN_BYTES = 16L * 1024L * 1024L;
    private static final long DEFAULT_WINDOW_BYTES = 2L * 1024L * 1024L * 1024L;
    private static final int DEFAULT_CONCURRENCY = 12;
    private static final int HUGE_FILE_CONCURRENCY = 16;
    private static final long HUGE_FILE_THRESHOLD_BYTES = 4L * 1024L * 1024L * 1024L;
    private static final int MAX_CONCURRENCY = 32;
    private static final int READ_BUFFER_BYTES = 256 * 1024;
    private static final int WRITE_BATCH_BYTES = 2 * 1024 * 1024;
    private static final long STALL_TIMEOUT_NANOS = TimeUnit.SECONDS.toNanos(20L);
    private static final long MIN_THROUGHPUT_GRACE_NANOS = TimeUnit.SECONDS.toNanos(15L);
    private static final long MIN_THROUGHPUT_BYTES_PER_SEC = 64L * 1024L;
    private static final long TOKEN_REFRESH_BUFFER_SEC = 30L;
    private static final long PROGRESS_INTERVAL_MS = 200L;

    private static final Pattern HEX_64 = Pattern.compile("^[0-9a-fA-F]{64}$");
    private static final Pattern CONTENT_RANGE_TOTAL =
            Pattern.compile("^[Bb][Yy][Tt][Ee][Ss]\\s+[0-9]+-[0-9]+/([0-9]+)$");
    private static final Pattern BOUNDARY_PATTERN =
            Pattern.compile("boundary\\s*=\\s*(?:\"([^\"]+)\"|([^;\\s]+))", Pattern.CASE_INSENSITIVE);
    private static final Pattern RESOLVE_PATH_PATTERN =
            Pattern.compile("^/(?:(datasets|spaces)/)?([^/]+/[^/]+)/resolve/([^/]+)/(.+)$");

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final HttpClient SHARED_HTTP = HttpClient.newBuilder()
            .version(HttpClient.Version.HTTP_1_1)
            .followRedirects(HttpClient.Redirect.NEVER)
            .connectTimeout(Duration.ofSeconds(30))
            .executor(Executors.newCachedThreadPool(r -> {
                Thread t = new Thread(r, "nd4j-xet-http");
                t.setDaemon(true);
                return t;
            }))
            .build();

    private static final XetDownloader SHARED_INSTANCE = new XetDownloader(SHARED_HTTP, XetChunkCache.defaultCache());

    private final HttpClient httpClient;
    private final XetChunkCache chunkCache;
    private final ConcurrentHashMap<String, CachedToken> tokenCache = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, Boolean> casUsesV1 = new ConcurrentHashMap<>();

    public XetDownloader(HttpClient httpClient, XetChunkCache chunkCache) {
        this.httpClient = httpClient != null ? httpClient : SHARED_HTTP;
        this.chunkCache = chunkCache != null ? chunkCache : XetChunkCache.defaultCache();
    }

    public static XetDownloader shared() {
        return SHARED_INSTANCE;
    }

    public static boolean isEnabled() {
        String raw = System.getProperty(XET_ENABLED_PROP);
        if (raw == null || raw.trim().isEmpty()) {
            raw = System.getenv(XET_ENABLED_ENV);
        }
        if (raw == null || raw.trim().isEmpty()) {
            return true;
        }
        String trimmed = raw.trim().toLowerCase(Locale.ROOT);
        return !("false".equals(trimmed) || "0".equals(trimmed) || "off".equals(trimmed) || "no".equals(trimmed));
    }

    public static long minBytes() {
        return parseLongSetting(XET_MIN_BYTES_PROP, XET_MIN_BYTES_ENV, DEFAULT_MIN_BYTES, 0L, Long.MAX_VALUE);
    }

    public static long windowBytes() {
        return parseLongSetting(XET_WINDOW_BYTES_PROP, XET_WINDOW_BYTES_ENV, DEFAULT_WINDOW_BYTES,
                64L * 1024L, 16L * 1024L * 1024L * 1024L);
    }

    @FunctionalInterface
    public interface ProgressCallback {
        void onProgress(long bytesWritten, long totalBytes);
    }

    public static final class DownloadOutcome {
        private static final DownloadOutcome NOT_XET = new DownloadOutcome(false, -1L, 0L, 0, 0);

        private final boolean usedXet;
        private final long bytesWritten;
        private final long wireBytesFetched;
        private final int cacheHits;
        private final int cacheMisses;

        public DownloadOutcome(boolean usedXet, long bytesWritten, long wireBytesFetched, int cacheHits, int cacheMisses) {
            this.usedXet = usedXet;
            this.bytesWritten = bytesWritten;
            this.wireBytesFetched = wireBytesFetched;
            this.cacheHits = cacheHits;
            this.cacheMisses = cacheMisses;
        }

        public static DownloadOutcome notXet() {
            return NOT_XET;
        }

        public boolean isUsedXet() {
            return usedXet;
        }

        public long getBytesWritten() {
            return bytesWritten;
        }

        public long getWireBytesFetched() {
            return wireBytesFetched;
        }

        public int getCacheHits() {
            return cacheHits;
        }

        public int getCacheMisses() {
            return cacheMisses;
        }
    }

    public static final class ResolveTarget {
        public final String origin;
        public final String repoType;
        public final String repoId;
        public final String revision;
        public final String filePath;

        public ResolveTarget(String origin, String repoType, String repoId, String revision, String filePath) {
            this.origin = origin;
            this.repoType = repoType;
            this.repoId = repoId;
            this.revision = revision;
            this.filePath = filePath;
        }
    }

    public static final class CachedToken {
        public final String accessToken;
        public final long expEpochSec;
        public final String casUrl;

        public CachedToken(String accessToken, long expEpochSec, String casUrl) {
            this.accessToken = accessToken;
            this.expEpochSec = expEpochSec;
            this.casUrl = casUrl;
        }

        public boolean isExpiringSoon() {
            return expEpochSec > 0L && (System.currentTimeMillis() / 1000L) >= (expEpochSec - TOKEN_REFRESH_BUFFER_SEC);
        }
    }

    public static final class HeaderProbe {
        public final String fileId;
        public final long totalSize;
        public final CachedToken inlineToken;

        public HeaderProbe(String fileId, long totalSize, CachedToken inlineToken) {
            this.fileId = fileId;
            this.totalSize = totalSize;
            this.inlineToken = inlineToken;
        }
    }

    public static ResolveTarget parseResolveUri(URI uri) {
        if (uri == null || uri.getScheme() == null || uri.getHost() == null || uri.getRawPath() == null) {
            return null;
        }
        String scheme = uri.getScheme().toLowerCase(Locale.ROOT);
        if (!"http".equals(scheme) && !"https".equals(scheme)) {
            return null;
        }
        Matcher m = RESOLVE_PATH_PATTERN.matcher(uri.getRawPath());
        if (!m.matches()) {
            return null;
        }
        String typeSegment = m.group(1);
        String repoType = typeSegment == null ? "models" : typeSegment;
        StringBuilder origin = new StringBuilder(scheme).append("://").append(uri.getHost());
        if (uri.getPort() > 0) {
            origin.append(':').append(uri.getPort());
        }
        return new ResolveTarget(origin.toString(), repoType, m.group(2), m.group(3), m.group(4));
    }

    public DownloadOutcome tryDownload(
            URI resolveUri,
            Path destination,
            String hfToken,
            long knownFileSize,
            int maxConcurrencyCap,
            ProgressCallback progress) throws IOException, InterruptedException {
        if (!isEnabled()) {
            return DownloadOutcome.notXet();
        }
        long threshold = minBytes();
        if (knownFileSize > 0L && knownFileSize < threshold) {
            return DownloadOutcome.notXet();
        }
        ResolveTarget target = parseResolveUri(resolveUri);
        if (target == null) {
            return DownloadOutcome.notXet();
        }
        HeaderProbe probe = probeResolveUrl(resolveUri, hfToken);
        if (probe == null || probe.fileId == null) {
            return DownloadOutcome.notXet();
        }
        long expectedTotal = probe.totalSize > 0L ? probe.totalSize : knownFileSize;
        if (expectedTotal > 0L && expectedTotal < threshold) {
            return DownloadOutcome.notXet();
        }
        CachedToken initialToken = probe.inlineToken != null
                ? probe.inlineToken
                : getOrRefreshReadToken(target, hfToken, false);
        return downloadByFileId(target, probe.fileId, hfToken, initialToken,
                destination, expectedTotal, maxConcurrencyCap, progress);
    }

    public DownloadOutcome downloadByFileId(
            ResolveTarget target,
            String fileId,
            String hfToken,
            CachedToken initialToken,
            Path destination,
            long expectedTotalBytes,
            int maxConcurrencyCap,
            ProgressCallback progress) throws IOException, InterruptedException {
        if (fileId == null || !HEX_64.matcher(fileId).matches()) {
            throw new IOException("Invalid Xet file ID: " + fileId);
        }
        Path destAbs = destination.toAbsolutePath().normalize();
        if (destAbs.getParent() != null) {
            Files.createDirectories(destAbs.getParent());
        }
        String baseName = destAbs.getFileName().toString();
        Path partPath = destAbs.resolveSibling("." + baseName + ".xet.part");
        Path metaPath = destAbs.resolveSibling("." + baseName + ".xet.meta");

        long winSize = windowBytes();
        long resumeFromByte = loadResumeOffsetIfValid(partPath, metaPath, fileId, expectedTotalBytes);
        if (resumeFromByte <= 0L) {
            resumeFromByte = 0L;
            Files.deleteIfExists(metaPath);
            if (expectedTotalBytes > 0L) {
                try (RandomAccessFile raf = new RandomAccessFile(partPath.toFile(), "rw")) {
                    raf.setLength(expectedTotalBytes);
                }
            } else {
                Files.deleteIfExists(partPath);
                Files.createFile(partPath);
            }
        }

        int concurrency = resolveConcurrency(expectedTotalBytes, maxConcurrencyCap);
        AtomicLong totalWritten = new AtomicLong(resumeFromByte);
        AtomicLong wireBytes = new AtomicLong(0L);
        AtomicInteger cacheHits = new AtomicInteger(0);
        AtomicInteger cacheMisses = new AtomicInteger(0);
        AtomicLong lastProgressMs = new AtomicLong(System.currentTimeMillis());

        if (resumeFromByte > 0L && progress != null) {
            progress.onProgress(resumeFromByte, expectedTotalBytes);
        }

        CachedToken activeToken = initialToken;
        long windowStart = resumeFromByte;
        long highestWrittenEnd = resumeFromByte;
        boolean moved = false;

        try {
            while (true) {
                if (expectedTotalBytes > 0L && windowStart >= expectedTotalBytes) {
                    break;
                }
                if (Thread.currentThread().isInterrupted()) {
                    throw new InterruptedException("Xet download interrupted");
                }
                boolean useWindowRange = expectedTotalBytes <= 0L
                        || expectedTotalBytes > winSize
                        || windowStart > 0L;
                long windowEndInclusive = useWindowRange
                        ? (expectedTotalBytes > 0L
                            ? Math.min(expectedTotalBytes - 1L, windowStart + winSize - 1L)
                            : windowStart + winSize - 1L)
                        : -1L;

                if (activeToken.isExpiringSoon() && target != null) {
                    activeToken = getOrRefreshReadToken(target, hfToken, true);
                }

                ReconstructionPlan plan = fetchReconstructionWithRetry(
                        target, hfToken, activeToken, fileId,
                        useWindowRange ? windowStart : -1L,
                        windowEndInclusive);
                if (plan == null) {
                    break;
                }
                if (plan.refreshedToken != null) {
                    activeToken = plan.refreshedToken;
                }
                if (plan.terms.isEmpty()) {
                    break;
                }

                long windowExpectedBytes = plan.computeWindowBytes(
                        useWindowRange ? (windowEndInclusive - windowStart + 1L) : -1L);
                if (windowExpectedBytes <= 0L) {
                    break;
                }
                long windowTargetEnd = windowStart + windowExpectedBytes;
                if (expectedTotalBytes <= 0L) {
                    try (RandomAccessFile raf = new RandomAccessFile(partPath.toFile(), "rw")) {
                        if (raf.length() < windowTargetEnd) {
                            raf.setLength(windowTargetEnd);
                        }
                    }
                }

                long writtenInWindow = executeWindow(
                        target, hfToken, activeToken, fileId,
                        plan, windowStart, windowExpectedBytes, expectedTotalBytes,
                        partPath, concurrency, totalWritten, wireBytes, cacheHits, cacheMisses,
                        lastProgressMs, progress);

                highestWrittenEnd = windowStart + writtenInWindow;
                windowStart = highestWrittenEnd;
                saveResumeMetaQuietly(metaPath, fileId, expectedTotalBytes, highestWrittenEnd);

                if (!useWindowRange) {
                    break;
                }
                if (expectedTotalBytes <= 0L && writtenInWindow < winSize) {
                    break;
                }
            }

            if (expectedTotalBytes > 0L && highestWrittenEnd != expectedTotalBytes) {
                throw new IOException("Truncated Xet download for " + baseName
                        + ": expected " + expectedTotalBytes + " bytes, assembled " + highestWrittenEnd);
            }

            try (RandomAccessFile raf = new RandomAccessFile(partPath.toFile(), "rw")) {
                if (raf.length() != highestWrittenEnd) {
                    raf.setLength(highestWrittenEnd);
                }
            }

            try {
                Files.move(partPath, destAbs, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException unsupported) {
                Files.move(partPath, destAbs, StandardCopyOption.REPLACE_EXISTING);
            }
            moved = true;
            Files.deleteIfExists(metaPath);

            if (progress != null) {
                progress.onProgress(highestWrittenEnd, expectedTotalBytes > 0L ? expectedTotalBytes : highestWrittenEnd);
            }
            log.info("Xet download complete for {}: {} bytes assembled, {} wire bytes fetched (cacheHits={}, cacheMisses={})",
                    baseName, highestWrittenEnd, wireBytes.get(), cacheHits.get(), cacheMisses.get());
            return new DownloadOutcome(true, highestWrittenEnd, wireBytes.get(), cacheHits.get(), cacheMisses.get());
        } finally {
            if (moved) {
                Files.deleteIfExists(partPath);
                Files.deleteIfExists(metaPath);
            }
        }
    }

    private HeaderProbe probeResolveUrl(URI resolveUri, String hfToken) throws IOException, InterruptedException {
        HttpRequest.Builder headReq = HttpRequest.newBuilder(resolveUri)
                .timeout(Duration.ofSeconds(30))
                .header("User-Agent", "dl4j-xet/1.0")
                .header("Accept-Encoding", "identity")
                .method("HEAD", HttpRequest.BodyPublishers.noBody());
        if (hfToken != null && !hfToken.trim().isEmpty()) {
            headReq.header("Authorization", "Bearer " + hfToken.trim());
        }
        HttpResponse<Void> headResp = httpClient.send(headReq.build(), HttpResponse.BodyHandlers.discarding());
        if (headResp.statusCode() != 405) {
            return inspectResponseHeaders(headResp);
        }
        HttpRequest.Builder getReq = HttpRequest.newBuilder(resolveUri)
                .timeout(Duration.ofSeconds(30))
                .header("User-Agent", "dl4j-xet/1.0")
                .header("Accept-Encoding", "identity")
                .header("Range", "bytes=0-0")
                .GET();
        if (hfToken != null && !hfToken.trim().isEmpty()) {
            getReq.header("Authorization", "Bearer " + hfToken.trim());
        }
        HttpResponse<InputStream> getResp = httpClient.send(getReq.build(), HttpResponse.BodyHandlers.ofInputStream());
        try (InputStream body = getResp.body()) {
            drainSmallBody(body);
        } catch (IOException ignored) {
            // Best-effort drain.
        }
        return inspectResponseHeaders(getResp);
    }

    public static HeaderProbe inspectResponseHeaders(HttpResponse<?> resp) {
        if (resp == null) {
            return null;
        }
        int status = resp.statusCode();
        if (status != 200 && status != 206 && status != 301 && status != 302 && status != 303
                && status != 307 && status != 308) {
            return null;
        }
        String xetHash = resp.headers().firstValue("X-Xet-Hash").map(String::trim).orElse(null);
        if (xetHash == null || !HEX_64.matcher(xetHash).matches()) {
            return null;
        }
        long totalSize = parseLongHeader(resp, "X-Linked-Size");
        if (totalSize <= 0L) {
            String cr = resp.headers().firstValue("Content-Range").orElse(null);
            if (cr != null) {
                Matcher m = CONTENT_RANGE_TOTAL.matcher(cr.trim());
                if (m.matches()) {
                    try {
                        totalSize = Long.parseLong(m.group(1));
                    } catch (NumberFormatException ignored) {
                        // Ignore.
                    }
                }
            }
        }
        if (totalSize <= 0L && status == 200) {
            totalSize = resp.headers().firstValueAsLong("Content-Length").orElse(-1L);
        }
        String inlineAccess = resp.headers().firstValue("X-Xet-Access-Token").map(String::trim).orElse(null);
        String inlineCasUrl = resp.headers().firstValue("X-Xet-Cas-Url").map(String::trim).orElse(null);
        long inlineExp = parseLongHeader(resp, "X-Xet-Token-Expiration");
        CachedToken inlineToken = (inlineAccess != null && !inlineAccess.isEmpty()
                && inlineCasUrl != null && !inlineCasUrl.isEmpty())
                ? new CachedToken(inlineAccess, inlineExp, stripTrailingSlash(inlineCasUrl))
                : null;
        return new HeaderProbe(xetHash.toLowerCase(Locale.ROOT), totalSize, inlineToken);
    }

    private CachedToken getOrRefreshReadToken(ResolveTarget target, String hfToken, boolean forceRefresh)
            throws IOException, InterruptedException {
        String key = target.origin + "|" + target.repoType + "|" + target.repoId
                + "|" + target.revision + "|" + (hfToken == null ? "" : Integer.toHexString(hfToken.hashCode()));
        if (!forceRefresh) {
            CachedToken cached = tokenCache.get(key);
            if (cached != null && !cached.isExpiringSoon()) {
                return cached;
            }
        }
        String tokenUrl = target.origin + "/api/" + target.repoType + "/"
                + target.repoId + "/xet-read-token/" + target.revision;
        HttpRequest.Builder req = HttpRequest.newBuilder(URI.create(tokenUrl))
                .timeout(Duration.ofSeconds(30))
                .header("User-Agent", "dl4j-xet/1.0")
                .header("Accept", "application/json")
                .GET();
        if (hfToken != null && !hfToken.trim().isEmpty()) {
            req.header("Authorization", "Bearer " + hfToken.trim());
        }
        HttpResponse<String> resp = httpClient.send(req.build(), HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        if (resp.statusCode() != 200) {
            throw new IOException("Xet read-token request failed (HTTP " + resp.statusCode() + ") for " + target.repoId);
        }
        JsonNode json = MAPPER.readTree(resp.body());
        String accessToken = json.path("accessToken").asText("").trim();
        String casUrl = json.path("casUrl").asText("").trim();
        long exp = json.path("exp").asLong(0L);
        if (accessToken.isEmpty() || casUrl.isEmpty()) {
            throw new IOException("Xet read-token response missing accessToken or casUrl");
        }
        CachedToken fresh = new CachedToken(accessToken, exp, stripTrailingSlash(casUrl));
        tokenCache.put(key, fresh);
        return fresh;
    }

    private static final class TermSpec {
        final String xorbHash;
        final int chunkStart;
        final int chunkEnd;
        final long unpackedLength;

        TermSpec(String xorbHash, int chunkStart, int chunkEnd, long unpackedLength) {
            this.xorbHash = xorbHash;
            this.chunkStart = chunkStart;
            this.chunkEnd = chunkEnd;
            this.unpackedLength = unpackedLength;
        }
    }

    private static final class RangeSpec {
        final int chunkStart;
        final int chunkEnd;
        final long byteStart;
        final long byteEnd;

        RangeSpec(int chunkStart, int chunkEnd, long byteStart, long byteEnd) {
            this.chunkStart = chunkStart;
            this.chunkEnd = chunkEnd;
            this.byteStart = byteStart;
            this.byteEnd = byteEnd;
        }

        int chunkCount() { return chunkEnd - chunkStart; }
        long byteLength() { return byteEnd - byteStart + 1L; }
    }

    private static final class FetchGroup {
        final String xorbHash;
        final String url;
        final List<RangeSpec> ranges;

        FetchGroup(String xorbHash, String url, List<RangeSpec> ranges) {
            this.xorbHash = xorbHash;
            this.url = url;
            this.ranges = ranges;
        }
    }

    private static final class ReconstructionPlan {
        final long offsetIntoFirstRange;
        final List<TermSpec> terms;
        final Map<String, List<FetchGroup>> xorbs;
        final CachedToken refreshedToken;

        ReconstructionPlan(long offsetIntoFirstRange, List<TermSpec> terms,
                           Map<String, List<FetchGroup>> xorbs, CachedToken refreshedToken) {
            this.offsetIntoFirstRange = offsetIntoFirstRange;
            this.terms = terms;
            this.xorbs = xorbs;
            this.refreshedToken = refreshedToken;
        }

        long computeWindowBytes(long requestedMaxBytes) {
            long total = 0L;
            for (TermSpec t : terms) {
                total += t.unpackedLength;
            }
            long available = Math.max(0L, total - offsetIntoFirstRange);
            return requestedMaxBytes > 0L ? Math.min(available, requestedMaxBytes) : available;
        }
    }

    private ReconstructionPlan fetchReconstructionWithRetry(
            ResolveTarget target,
            String hfToken,
            CachedToken token,
            String fileId,
            long rangeStart,
            long rangeEndInclusive) throws IOException, InterruptedException {
        CachedToken currentToken = token;
        IOException lastError = null;
        for (int attempt = 1; attempt <= 4; attempt++) {
            boolean preferV1 = Boolean.TRUE.equals(casUsesV1.get(currentToken.casUrl));
            try {
                ReconstructionPlan plan = fetchReconstructionOnce(
                        currentToken, fileId, rangeStart, rangeEndInclusive, preferV1);
                return plan == null ? null : new ReconstructionPlan(
                        plan.offsetIntoFirstRange, plan.terms, plan.xorbs,
                        currentToken == token ? null : currentToken);
            } catch (HttpStatusError statusErr) {
                int code = statusErr.statusCode;
                if (code == 416) {
                    return null;
                }
                if (!preferV1 && (code == 404 || code == 501)) {
                    casUsesV1.put(currentToken.casUrl, Boolean.TRUE);
                    continue;
                }
                if ((code == 401 || code == 403) && target != null && attempt < 4) {
                    currentToken = getOrRefreshReadToken(target, hfToken, true);
                    continue;
                }
                lastError = statusErr;
                if (!isTransientStatus(code) || attempt >= 4) {
                    throw statusErr;
                }
                Thread.sleep(Math.min(5000L, 250L << (attempt - 1)));
            } catch (IOException io) {
                lastError = io;
                if (attempt >= 4) {
                    throw io;
                }
                Thread.sleep(Math.min(5000L, 250L << (attempt - 1)));
            }
        }
        throw lastError != null ? lastError : new IOException("Failed Xet reconstruction for " + fileId);
    }

    private ReconstructionPlan fetchReconstructionOnce(
            CachedToken token,
            String fileId,
            long rangeStart,
            long rangeEndInclusive,
            boolean useV1) throws IOException, InterruptedException {
        String path = useV1 ? "/v1/reconstructions/" : "/v2/reconstructions/";
        URI uri = URI.create(token.casUrl + path + fileId);
        HttpRequest.Builder req = HttpRequest.newBuilder(uri)
                .timeout(Duration.ofSeconds(30))
                .header("User-Agent", "dl4j-xet/1.0")
                .header("Accept", "application/json")
                .GET();
        if (token.accessToken != null && !token.accessToken.trim().isEmpty()) {
            req.header("Authorization", "Bearer " + token.accessToken);
        }
        if (rangeStart >= 0L && rangeEndInclusive >= rangeStart) {
            req.header("Range", "bytes=" + rangeStart + "-" + rangeEndInclusive);
        }
        HttpResponse<String> resp = httpClient.send(req.build(), HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        int status = resp.statusCode();
        if (status != 200) {
            throw new HttpStatusError(status, "Xet reconstruction HTTP " + status + " from " + uri);
        }
        return parseReconstructionJson(resp.body());
    }

    static ReconstructionPlan parseReconstructionJson(String body) throws IOException {
        JsonNode root = MAPPER.readTree(body);
        long offsetIntoFirst = root.path("offset_into_first_range").asLong(0L);
        List<TermSpec> terms = new ArrayList<>();
        JsonNode termsNode = root.path("terms");
        if (termsNode.isArray()) {
            for (JsonNode t : termsNode) {
                String hash = t.path("hash").asText("").trim().toLowerCase(Locale.ROOT);
                long unpackedLen = t.path("unpacked_length").asLong(-1L);
                int start = t.path("range").path("start").asInt(-1);
                int end = t.path("range").path("end").asInt(-1);
                if (hash.isEmpty() || unpackedLen < 0L || start < 0 || end <= start) {
                    throw new IOException("Malformed Xet reconstruction term: " + t);
                }
                terms.add(new TermSpec(hash, start, end, unpackedLen));
            }
        }

        Map<String, List<FetchGroup>> xorbs = new LinkedHashMap<>();
        JsonNode xorbsNode = root.get("xorbs");
        if (xorbsNode != null && xorbsNode.isObject()) {
            Iterator<Map.Entry<String, JsonNode>> fields = xorbsNode.fields();
            while (fields.hasNext()) {
                Map.Entry<String, JsonNode> entry = fields.next();
                String xorbHash = entry.getKey().trim().toLowerCase(Locale.ROOT);
                List<FetchGroup> groups = new ArrayList<>();
                for (JsonNode fg : entry.getValue()) {
                    String url = fg.path("url").asText("").trim();
                    List<RangeSpec> ranges = new ArrayList<>();
                    for (JsonNode r : fg.path("ranges")) {
                        int cStart = r.path("chunks").path("start").asInt(-1);
                        int cEnd = r.path("chunks").path("end").asInt(-1);
                        long bStart = r.path("bytes").path("start").asLong(-1L);
                        long bEnd = r.path("bytes").path("end").asLong(-1L);
                        if (cStart < 0 || cEnd <= cStart || bStart < 0L || bEnd < bStart) {
                            throw new IOException("Malformed Xet v2 range descriptor for xorb " + xorbHash);
                        }
                        ranges.add(new RangeSpec(cStart, cEnd, bStart, bEnd));
                    }
                    if (!url.isEmpty() && !ranges.isEmpty()) {
                        groups.add(new FetchGroup(xorbHash, url, ranges));
                    }
                }
                xorbs.put(xorbHash, groups);
            }
        }

        JsonNode fetchInfoNode = root.get("fetch_info");
        if (xorbs.isEmpty() && fetchInfoNode != null && fetchInfoNode.isObject()) {
            Iterator<Map.Entry<String, JsonNode>> fields = fetchInfoNode.fields();
            while (fields.hasNext()) {
                Map.Entry<String, JsonNode> entry = fields.next();
                String xorbHash = entry.getKey().trim().toLowerCase(Locale.ROOT);
                List<FetchGroup> groups = new ArrayList<>();
                for (JsonNode fi : entry.getValue()) {
                    String url = fi.path("url").asText("").trim();
                    int cStart = fi.path("range").path("start").asInt(-1);
                    int cEnd = fi.path("range").path("end").asInt(-1);
                    long bStart = fi.path("url_range").path("start").asLong(-1L);
                    long bEnd = fi.path("url_range").path("end").asLong(-1L);
                    if (url.isEmpty() || cStart < 0 || cEnd <= cStart || bStart < 0L || bEnd < bStart) {
                        throw new IOException("Malformed Xet v1 fetch_info entry for xorb " + xorbHash);
                    }
                    groups.add(new FetchGroup(xorbHash, url,
                            Collections.singletonList(new RangeSpec(cStart, cEnd, bStart, bEnd))));
                }
                xorbs.put(xorbHash, groups);
            }
        }
        return new ReconstructionPlan(offsetIntoFirst, terms, xorbs, null);
    }

    private static final class TermPlacement {
        final int termIndex;
        final TermSpec term;
        final long outputFileOffset;
        final long skipBytes;
        final long maxWriteBytes;

        TermPlacement(int termIndex, TermSpec term, long outputFileOffset, long skipBytes, long maxWriteBytes) {
            this.termIndex = termIndex;
            this.term = term;
            this.outputFileOffset = outputFileOffset;
            this.skipBytes = skipBytes;
            this.maxWriteBytes = maxWriteBytes;
        }
    }

    private static final class RangeTask {
        final FetchGroup group;
        final List<List<TermPlacement>> placementsPerRange;

        RangeTask(FetchGroup group, List<List<TermPlacement>> placementsPerRange) {
            this.group = group;
            this.placementsPerRange = placementsPerRange;
        }
    }

    private static final class InFlightStream {
        final long startedNanos;
        volatile long lastActivityNanos;
        final AtomicLong bytesRead = new AtomicLong(0L);
        final AtomicReference<InputStream> streamRef = new AtomicReference<>();
        final AtomicBoolean aborted = new AtomicBoolean(false);

        InFlightStream(long nowNanos) {
            this.startedNanos = nowNanos;
            this.lastActivityNanos = nowNanos;
        }

        void record(long nowNanos, int delta) {
            this.lastActivityNanos = nowNanos;
            if (delta > 0) {
                this.bytesRead.addAndGet(delta);
            }
        }

        void abort() {
            if (aborted.compareAndSet(false, true)) {
                closeQuietly(streamRef.get());
            }
        }
    }

    private long executeWindow(
            ResolveTarget target,
            String hfToken,
            CachedToken activeToken,
            String fileId,
            ReconstructionPlan initialPlan,
            long windowStartOffset,
            long windowExpectedBytes,
            long fileTotalBytes,
            Path partPath,
            int concurrency,
            AtomicLong totalWritten,
            AtomicLong wireBytes,
            AtomicInteger cacheHits,
            AtomicInteger cacheMisses,
            AtomicLong lastProgressMs,
            ProgressCallback progress) throws IOException, InterruptedException {
        ReconstructionPlan plan = initialPlan;
        for (int refreshAttempt = 0; refreshAttempt < 2; refreshAttempt++) {
            List<TermPlacement> placements = computeTermPlacements(plan, windowStartOffset, windowExpectedBytes);
            List<RangeTask> tasks = bindTermsToFetchGroups(plan, placements);
            try {
                runFetchTasksParallel(tasks, partPath, concurrency, totalWritten, wireBytes,
                        cacheHits, cacheMisses, fileTotalBytes, lastProgressMs, progress);
                return windowExpectedBytes;
            } catch (ExpiredSignedUrlException expired) {
                if (refreshAttempt >= 1) {
                    throw new IOException("Signed Xet XORB URL expired repeatedly for " + fileId, expired);
                }
                CachedToken freshToken = target != null
                        ? getOrRefreshReadToken(target, hfToken, true)
                        : activeToken;
                ReconstructionPlan refreshed = fetchReconstructionWithRetry(
                        target, hfToken, freshToken, fileId,
                        windowStartOffset, windowStartOffset + windowExpectedBytes - 1L);
                if (refreshed == null || refreshed.terms.isEmpty()) {
                    throw new IOException("Refreshed Xet reconstruction returned empty plan at offset " + windowStartOffset);
                }
                totalWritten.set(windowStartOffset);
                plan = refreshed;
            }
        }
        throw new IOException("Exhausted Xet window attempts at offset " + windowStartOffset);
    }

    private static List<TermPlacement> computeTermPlacements(
            ReconstructionPlan plan, long windowStartOffset, long windowExpectedBytes) {
        List<TermPlacement> placements = new ArrayList<>(plan.terms.size());
        long remainingSkip = plan.offsetIntoFirstRange;
        long remainingWrite = windowExpectedBytes;
        long cursor = windowStartOffset;
        for (int i = 0; i < plan.terms.size(); i++) {
            TermSpec t = plan.terms.get(i);
            long skip = Math.min(remainingSkip, t.unpackedLength);
            remainingSkip -= skip;
            long usable = t.unpackedLength - skip;
            long writeLen = Math.min(usable, remainingWrite);
            remainingWrite -= writeLen;
            placements.add(new TermPlacement(i, t, cursor, skip, writeLen));
            cursor += writeLen;
        }
        return placements;
    }

    private static List<RangeTask> bindTermsToFetchGroups(
            ReconstructionPlan plan, List<TermPlacement> placements) throws IOException {
        Map<String, List<TermPlacement>> termsByXorb = new HashMap<>();
        for (TermPlacement tp : placements) {
            termsByXorb.computeIfAbsent(tp.term.xorbHash, k -> new ArrayList<>()).add(tp);
        }
        boolean[] bound = new boolean[placements.size()];
        List<RangeTask> tasks = new ArrayList<>();
        for (Map.Entry<String, List<FetchGroup>> entry : plan.xorbs.entrySet()) {
            List<TermPlacement> xorbTerms = termsByXorb.get(entry.getKey());
            if (xorbTerms == null || xorbTerms.isEmpty()) {
                continue;
            }
            for (FetchGroup fg : entry.getValue()) {
                List<List<TermPlacement>> perRange = new ArrayList<>(fg.ranges.size());
                boolean anyUsed = false;
                for (RangeSpec r : fg.ranges) {
                    List<TermPlacement> matched = new ArrayList<>();
                    for (TermPlacement tp : xorbTerms) {
                        if (!bound[tp.termIndex]
                                && r.chunkStart <= tp.term.chunkStart
                                && tp.term.chunkEnd <= r.chunkEnd) {
                            matched.add(tp);
                            bound[tp.termIndex] = true;
                            anyUsed = true;
                        }
                    }
                    perRange.add(matched);
                }
                if (anyUsed) {
                    tasks.add(new RangeTask(fg, perRange));
                }
            }
        }
        for (int i = 0; i < bound.length; i++) {
            if (!bound[i]) {
                TermSpec missing = placements.get(i).term;
                throw new IOException("Xet reconstruction missing fetch info for xorb "
                        + missing.xorbHash + " chunks [" + missing.chunkStart + "," + missing.chunkEnd + ")");
            }
        }
        return tasks;
    }

    private void runFetchTasksParallel(
            List<RangeTask> tasks,
            Path partPath,
            int concurrency,
            AtomicLong totalWritten,
            AtomicLong wireBytes,
            AtomicInteger cacheHits,
            AtomicInteger cacheMisses,
            long fileTotalBytes,
            AtomicLong lastProgressMs,
            ProgressCallback progress) throws IOException, InterruptedException, ExpiredSignedUrlException {
        if (tasks.isEmpty()) {
            return;
        }
        ConcurrentLinkedQueue<RangeTask> queue = new ConcurrentLinkedQueue<>(tasks);
        ConcurrentLinkedQueue<InFlightStream> activeStreams = new ConcurrentLinkedQueue<>();
        AtomicBoolean cancelled = new AtomicBoolean(false);
        AtomicReference<Throwable> failure = new AtomicReference<>();

        int workerCount = Math.min(Math.max(1, concurrency), tasks.size());
        AtomicInteger workerNum = new AtomicInteger(1);
        ExecutorService pool = workerCount > 1
                ? Executors.newFixedThreadPool(workerCount, r -> {
                    Thread t = new Thread(r, "nd4j-xet-dl-" + workerNum.getAndIncrement());
                    t.setDaemon(true);
                    return t;
                })
                : null;

        ScheduledExecutorService watchdog = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "nd4j-xet-watchdog");
            t.setDaemon(true);
            return t;
        });
        watchdog.scheduleAtFixedRate(() -> {
            long now = System.nanoTime();
            for (InFlightStream s : activeStreams) {
                boolean idle = (now - s.lastActivityNanos) >= STALL_TIMEOUT_NANOS;
                long elapsed = now - s.startedNanos;
                boolean slowDrip = elapsed >= MIN_THROUGHPUT_GRACE_NANOS
                        && s.bytesRead.get() * 1_000_000_000L < elapsed * MIN_THROUGHPUT_BYTES_PER_SEC;
                if (idle || slowDrip) {
                    s.abort();
                }
            }
        }, 1000L, 1000L, TimeUnit.MILLISECONDS);

        try (FileChannel channel = FileChannel.open(partPath, StandardOpenOption.WRITE)) {
            Runnable worker = () -> {
                XorbDecoder.ScratchBuffers scratch = new XorbDecoder.ScratchBuffers();
                ByteBuffer directBatch = ByteBuffer.allocateDirect(WRITE_BATCH_BYTES);
                byte[] readBuf = new byte[READ_BUFFER_BYTES];
                try {
                    RangeTask task;
                    while (!cancelled.get() && (task = queue.poll()) != null) {
                        processRangeTask(task, channel, scratch, directBatch, readBuf,
                                activeStreams, cancelled, totalWritten, wireBytes,
                                cacheHits, cacheMisses, fileTotalBytes, lastProgressMs, progress);
                    }
                } catch (Throwable t) {
                    failure.compareAndSet(null, t);
                    cancelled.set(true);
                }
            };
            if (pool == null) {
                worker.run();
            } else {
                List<Future<?>> futures = new ArrayList<>(workerCount);
                for (int i = 0; i < workerCount; i++) {
                    futures.add(pool.submit(worker));
                }
                for (Future<?> f : futures) {
                    try {
                        f.get();
                    } catch (ExecutionException ee) {
                        failure.compareAndSet(null, ee.getCause());
                        cancelled.set(true);
                    } catch (InterruptedException ie) {
                        cancelled.set(true);
                        Thread.currentThread().interrupt();
                        failure.compareAndSet(null, ie);
                    }
                }
            }
        } finally {
            watchdog.shutdownNow();
            if (cancelled.get()) {
                for (InFlightStream s : activeStreams) {
                    s.abort();
                }
            }
            if (pool != null) {
                pool.shutdownNow();
            }
        }

        Throwable err = failure.get();
        if (err != null) {
            if (err instanceof ExpiredSignedUrlException) {
                throw (ExpiredSignedUrlException) err;
            }
            if (err instanceof IOException) {
                throw (IOException) err;
            }
            if (err instanceof InterruptedException) {
                throw (InterruptedException) err;
            }
            throw new IOException("Xet parallel fetch failed: " + err.getMessage(), err);
        }
    }

    private void processRangeTask(
            RangeTask task,
            FileChannel channel,
            XorbDecoder.ScratchBuffers scratch,
            ByteBuffer directBatch,
            byte[] readBuf,
            ConcurrentLinkedQueue<InFlightStream> activeStreams,
            AtomicBoolean cancelled,
            AtomicLong totalWritten,
            AtomicLong wireBytes,
            AtomicInteger cacheHits,
            AtomicInteger cacheMisses,
            long fileTotalBytes,
            AtomicLong lastProgressMs,
            ProgressCallback progress) throws IOException, InterruptedException, ExpiredSignedUrlException {
        FetchGroup group = task.group;
        List<RangeSpec> ranges = group.ranges;
        byte[][] rangePayloads = new byte[ranges.size()][];
        boolean allCached = true;

        for (int i = 0; i < ranges.size(); i++) {
            RangeSpec r = ranges.get(i);
            if (task.placementsPerRange.get(i).isEmpty()) {
                continue;
            }
            byte[] cached = chunkCache.get(group.xorbHash, r.chunkStart, r.chunkEnd);
            if (cached != null) {
                rangePayloads[i] = cached;
                cacheHits.incrementAndGet();
            } else {
                allCached = false;
            }
        }

        if (!allCached) {
            byte[][] fetched = fetchGroupFromNetwork(group, readBuf, activeStreams, cancelled, wireBytes);
            for (int i = 0; i < ranges.size(); i++) {
                if (rangePayloads[i] == null) {
                    rangePayloads[i] = fetched[i];
                    cacheMisses.incrementAndGet();
                    RangeSpec r = ranges.get(i);
                    chunkCache.put(group.xorbHash, r.chunkStart, r.chunkEnd, fetched[i]);
                }
            }
        }

        for (int i = 0; i < ranges.size(); i++) {
            List<TermPlacement> placements = task.placementsPerRange.get(i);
            if (placements.isEmpty()) {
                continue;
            }
            decodeAndWritePlacements(rangePayloads[i], ranges.get(i), placements,
                    channel, scratch, directBatch, totalWritten, fileTotalBytes, lastProgressMs, progress);
        }
    }

    private byte[][] fetchGroupFromNetwork(
            FetchGroup group,
            byte[] readBuf,
            ConcurrentLinkedQueue<InFlightStream> activeStreams,
            AtomicBoolean cancelled,
            AtomicLong wireBytes) throws IOException, InterruptedException, ExpiredSignedUrlException {
        URI uri = URI.create(group.url);
        List<RangeSpec> ranges = group.ranges;
        StringBuilder rangeHeader = new StringBuilder("bytes=");
        for (int i = 0; i < ranges.size(); i++) {
            if (i > 0) {
                rangeHeader.append(',');
            }
            RangeSpec r = ranges.get(i);
            rangeHeader.append(r.byteStart).append('-').append(r.byteEnd);
        }
        String rangeHeaderStr = rangeHeader.toString();

        IOException lastError = null;
        for (int attempt = 1; attempt <= 4; attempt++) {
            if (cancelled.get() || Thread.currentThread().isInterrupted()) {
                throw new InterruptedException("Xet fetch cancelled");
            }
            InFlightStream tracker = new InFlightStream(System.nanoTime());
            activeStreams.add(tracker);
            try {
                HttpRequest req = HttpRequest.newBuilder(uri)
                        .timeout(Duration.ofSeconds(60))
                        .header("User-Agent", "dl4j-xet/1.0")
                        .header("Accept-Encoding", "identity")
                        .header("Range", rangeHeaderStr)
                        .GET()
                        .build();
                HttpResponse<InputStream> resp = httpClient.send(req, HttpResponse.BodyHandlers.ofInputStream());
                tracker.record(System.nanoTime(), 0);
                int status = resp.statusCode();
                if (status == 401 || status == 403 || status == 410) {
                    closeQuietly(resp.body());
                    throw new ExpiredSignedUrlException(status);
                }
                if (status != 206 && !(status == 200 && ranges.size() == 1 && ranges.get(0).byteStart == 0L)) {
                    closeQuietly(resp.body());
                    if (isTransientStatus(status) && attempt < 4) {
                        Thread.sleep(Math.min(5000L, 250L << (attempt - 1)));
                        continue;
                    }
                    throw new IOException("Xet XORB fetch HTTP " + status + " for xorb " + group.xorbHash);
                }
                InputStream body = resp.body();
                tracker.streamRef.set(body);
                String contentType = resp.headers().firstValue("Content-Type").orElse("");
                byte[] rawBody = readAllTracked(body, readBuf, tracker, cancelled, wireBytes);
                if (ranges.size() == 1 && !contentType.toLowerCase(Locale.ROOT).contains("multipart/byteranges")) {
                    long expected = ranges.get(0).byteLength();
                    if (rawBody.length != expected) {
                        throw new IOException("Truncated XORB range for " + group.xorbHash);
                    }
                    return new byte[][]{rawBody};
                }
                return parseMultipartByteranges(rawBody, contentType, ranges, group.xorbHash);
            } catch (ExpiredSignedUrlException expired) {
                throw expired;
            } catch (InterruptedException ie) {
                throw ie;
            } catch (IOException io) {
                lastError = io;
                if (cancelled.get() || attempt >= 4) {
                    throw io;
                }
                long delayMs = tracker.aborted.get() ? 100L : Math.min(5000L, 250L << (attempt - 1));
                Thread.sleep(delayMs);
            } finally {
                activeStreams.remove(tracker);
            }
        }
        throw lastError != null ? lastError : new IOException("Failed fetching XORB " + group.xorbHash);
    }

    private static byte[] readAllTracked(
            InputStream body,
            byte[] readBuf,
            InFlightStream tracker,
            AtomicBoolean cancelled,
            AtomicLong wireBytes) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream(256 * 1024);
        try (InputStream in = body) {
            int n;
            while ((n = in.read(readBuf)) != -1) {
                if (cancelled.get()) {
                    throw new IOException("Xet fetch cancelled");
                }
                if (n > 0) {
                    tracker.record(System.nanoTime(), n);
                    wireBytes.addAndGet(n);
                    out.write(readBuf, 0, n);
                }
            }
        }
        return out.toByteArray();
    }

    static byte[][] parseMultipartByteranges(
            byte[] body, String contentType, List<RangeSpec> expectedRanges, String xorbHash) throws IOException {
        Matcher bm = BOUNDARY_PATTERN.matcher(contentType == null ? "" : contentType);
        if (!bm.find()) {
            throw new IOException("Missing multipart/byteranges boundary for xorb " + xorbHash);
        }
        String boundaryStr = bm.group(1) != null ? bm.group(1) : bm.group(2);
        byte[] delimiter = ("--" + boundaryStr).getBytes(StandardCharsets.ISO_8859_1);
        List<byte[]> parts = new ArrayList<>(expectedRanges.size());
        int pos = indexOf(body, delimiter, 0);
        if (pos < 0) {
            throw new IOException("Multipart boundary not found for xorb " + xorbHash);
        }
        while (pos >= 0 && parts.size() < expectedRanges.size()) {
            pos += delimiter.length;
            if (pos + 1 < body.length && body[pos] == '-' && body[pos + 1] == '-') {
                break;
            }
            if (pos + 1 < body.length && body[pos] == '\r' && body[pos + 1] == '\n') {
                pos += 2;
            } else if (pos < body.length && body[pos] == '\n') {
                pos += 1;
            }
            int dataStart = findHeaderEnd(body, pos);
            if (dataStart < 0) {
                throw new IOException("Malformed multipart headers for xorb " + xorbHash);
            }
            int expectedLen = Math.toIntExact(expectedRanges.get(parts.size()).byteLength());
            if (dataStart + expectedLen > body.length) {
                throw new IOException("Truncated multipart part for xorb " + xorbHash);
            }
            parts.add(Arrays.copyOfRange(body, dataStart, dataStart + expectedLen));
            pos = indexOf(body, delimiter, dataStart + expectedLen);
        }
        if (parts.size() != expectedRanges.size()) {
            throw new IOException("Multipart part count mismatch for xorb " + xorbHash);
        }
        return parts.toArray(new byte[0][]);
    }

    private static void decodeAndWritePlacements(
            byte[] serialized,
            RangeSpec rangeSpec,
            List<TermPlacement> placements,
            FileChannel channel,
            XorbDecoder.ScratchBuffers scratch,
            ByteBuffer directBatch,
            AtomicLong totalWritten,
            long fileTotalBytes,
            AtomicLong lastProgressMs,
            ProgressCallback progress) throws IOException {
        final int n = placements.size();
        final long[] unpackedSoFar = new long[n];
        final long[] remainingSkip = new long[n];
        final long[] remainingWrite = new long[n];
        final long[] writeCursor = new long[n];
        for (int i = 0; i < n; i++) {
            TermPlacement tp = placements.get(i);
            remainingSkip[i] = tp.skipBytes;
            remainingWrite[i] = tp.maxWriteBytes;
            writeCursor[i] = tp.outputFileOffset;
        }

        if (n == 1) {
            TermPlacement tp = placements.get(0);
            int tStart = tp.term.chunkStart;
            int tEnd = tp.term.chunkEnd;
            directBatch.clear();
            long[] batchFilePos = {tp.outputFileOffset};
            XorbDecoder.decodeSerializedRange(
                    serialized, 0, serialized.length,
                    rangeSpec.chunkStart, rangeSpec.chunkCount(),
                    scratch,
                    (chunkIdx, data, off, len) -> {
                        if (chunkIdx < tStart || chunkIdx >= tEnd) {
                            return;
                        }
                        unpackedSoFar[0] += len;
                        int sliceOff = off;
                        int sliceLen = len;
                        if (remainingSkip[0] > 0L) {
                            long toSkip = Math.min(remainingSkip[0], sliceLen);
                            remainingSkip[0] -= toSkip;
                            sliceOff += (int) toSkip;
                            sliceLen -= (int) toSkip;
                        }
                        if (sliceLen > 0 && remainingWrite[0] > 0L) {
                            int toWrite = (int) Math.min(remainingWrite[0], sliceLen);
                            remainingWrite[0] -= toWrite;
                            int srcPos = sliceOff;
                            int rem = toWrite;
                            while (rem > 0) {
                                int space = directBatch.remaining();
                                if (space == 0) {
                                    int flushed = flushDirectBatch(channel, directBatch, batchFilePos[0]);
                                    batchFilePos[0] += flushed;
                                    emitProgressThrottled(totalWritten.addAndGet(flushed), fileTotalBytes, lastProgressMs, progress);
                                    space = directBatch.remaining();
                                }
                                int copy = Math.min(space, rem);
                                directBatch.put(data, srcPos, copy);
                                srcPos += copy;
                                rem -= copy;
                            }
                        }
                    });
            if (directBatch.position() > 0) {
                int flushed = flushDirectBatch(channel, directBatch, batchFilePos[0]);
                batchFilePos[0] += flushed;
                emitProgressThrottled(totalWritten.addAndGet(flushed), fileTotalBytes, lastProgressMs, progress);
            }
            if (unpackedSoFar[0] != tp.term.unpackedLength) {
                throw new IOException("Xet term unpacked_length mismatch for xorb " + tp.term.xorbHash);
            }
            return;
        }

        XorbDecoder.decodeSerializedRange(
                serialized, 0, serialized.length,
                rangeSpec.chunkStart, rangeSpec.chunkCount(),
                scratch,
                (chunkIdx, data, off, len) -> {
                    for (int i = 0; i < n; i++) {
                        TermSpec t = placements.get(i).term;
                        if (chunkIdx < t.chunkStart || chunkIdx >= t.chunkEnd) {
                            continue;
                        }
                        unpackedSoFar[i] += len;
                        int sliceOff = off;
                        int sliceLen = len;
                        if (remainingSkip[i] > 0L) {
                            long toSkip = Math.min(remainingSkip[i], sliceLen);
                            remainingSkip[i] -= toSkip;
                            sliceOff += (int) toSkip;
                            sliceLen -= (int) toSkip;
                        }
                        if (sliceLen > 0 && remainingWrite[i] > 0L) {
                            int toWrite = (int) Math.min(remainingWrite[i], sliceLen);
                            remainingWrite[i] -= toWrite;
                            directBatch.clear();
                            directBatch.put(data, sliceOff, toWrite);
                            int flushed = flushDirectBatch(channel, directBatch, writeCursor[i]);
                            writeCursor[i] += flushed;
                            emitProgressThrottled(totalWritten.addAndGet(flushed), fileTotalBytes, lastProgressMs, progress);
                        }
                    }
                });
        for (int i = 0; i < n; i++) {
            TermSpec t = placements.get(i).term;
            if (unpackedSoFar[i] != t.unpackedLength) {
                throw new IOException("Xet term unpacked_length mismatch for xorb " + t.xorbHash);
            }
        }
    }

    private static int flushDirectBatch(FileChannel channel, ByteBuffer directBatch, long position) throws IOException {
        int len = directBatch.position();
        directBatch.flip();
        long pos = position;
        while (directBatch.hasRemaining()) {
            pos += channel.write(directBatch, pos);
        }
        directBatch.clear();
        return len;
    }

    private static void emitProgressThrottled(
            long written, long total, AtomicLong lastProgressMs, ProgressCallback progress) {
        if (progress == null) {
            return;
        }
        long now = System.currentTimeMillis();
        long prev = lastProgressMs.get();
        if (now - prev >= PROGRESS_INTERVAL_MS && lastProgressMs.compareAndSet(prev, now)) {
            progress.onProgress(written, total);
        }
    }

    private static long loadResumeOffsetIfValid(Path partPath, Path metaPath, String fileId, long expectedTotal) {
        if (!Files.isRegularFile(partPath) || !Files.isRegularFile(metaPath)) {
            return 0L;
        }
        Properties props = new Properties();
        try (InputStream in = Files.newInputStream(metaPath)) {
            props.load(in);
        } catch (IOException ignored) {
            return 0L;
        }
        if (!"1".equals(props.getProperty("version")) || !fileId.equals(props.getProperty("fileId"))) {
            return 0L;
        }
        try {
            long savedTotal = Long.parseLong(props.getProperty("totalLength", "-1"));
            long completed = Long.parseLong(props.getProperty("completedBytes", "0"));
            if (expectedTotal > 0L && savedTotal > 0L && savedTotal != expectedTotal) {
                return 0L;
            }
            if (completed <= 0L || Files.size(partPath) < completed) {
                return 0L;
            }
            return completed;
        } catch (IOException | NumberFormatException ignored) {
            return 0L;
        }
    }

    private static void saveResumeMetaQuietly(Path metaPath, String fileId, long totalLength, long completedBytes) {
        Properties props = new Properties();
        props.setProperty("version", "1");
        props.setProperty("fileId", fileId);
        props.setProperty("totalLength", Long.toString(totalLength));
        props.setProperty("completedBytes", Long.toString(completedBytes));
        Path tmp = metaPath.resolveSibling(metaPath.getFileName() + ".tmp");
        try {
            try (OutputStream out = Files.newOutputStream(tmp)) {
                props.store(out, null);
            }
            try {
                Files.move(tmp, metaPath, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException unsupported) {
                Files.move(tmp, metaPath, StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (IOException ignored) {
            try {
                Files.deleteIfExists(tmp);
            } catch (IOException ignored2) {
                // Best-effort cleanup.
            }
        }
    }

    private static int resolveConcurrency(long expectedTotalBytes, int maxConcurrencyCap) {
        int base = (int) parseLongSetting(XET_CONCURRENCY_PROP, XET_CONCURRENCY_ENV, -1L, 1L, MAX_CONCURRENCY);
        if (base <= 0) {
            base = expectedTotalBytes >= HUGE_FILE_THRESHOLD_BYTES ? HUGE_FILE_CONCURRENCY : DEFAULT_CONCURRENCY;
        }
        return maxConcurrencyCap > 0 ? Math.min(base, maxConcurrencyCap) : base;
    }

    private static long parseLongSetting(String prop, String env, long def, long min, long max) {
        String raw = System.getProperty(prop);
        if (raw == null || raw.trim().isEmpty()) {
            raw = System.getenv(env);
        }
        if (raw != null && !raw.trim().isEmpty()) {
            try {
                long parsed = Long.parseLong(raw.trim());
                return Math.max(min, Math.min(max, parsed));
            } catch (NumberFormatException ignored) {
                // Fall back to default.
            }
        }
        return def;
    }

    private static long parseLongHeader(HttpResponse<?> resp, String name) {
        String val = resp.headers().firstValue(name).orElse(null);
        if (val == null || val.trim().isEmpty()) {
            return -1L;
        }
        try {
            return Long.parseLong(val.trim());
        } catch (NumberFormatException ignored) {
            return -1L;
        }
    }

    private static String stripTrailingSlash(String url) {
        return url.endsWith("/") ? url.substring(0, url.length() - 1) : url;
    }

    private static boolean isTransientStatus(int status) {
        return status == 408 || status == 429 || status == 500 || status == 502 || status == 503 || status == 504;
    }

    private static void drainSmallBody(InputStream in) throws IOException {
        if (in == null) {
            return;
        }
        byte[] buf = new byte[4096];
        int total = 0;
        int n;
        while (total < 64 * 1024 && (n = in.read(buf)) != -1) {
            total += n;
        }
    }

    private static void closeQuietly(InputStream in) {
        if (in != null) {
            try {
                in.close();
            } catch (IOException ignored) {
                // Best-effort close.
            }
        }
    }

    private static int indexOf(byte[] haystack, byte[] needle, int fromIndex) {
        int limit = haystack.length - needle.length;
        outer:
        for (int i = Math.max(0, fromIndex); i <= limit; i++) {
            for (int j = 0; j < needle.length; j++) {
                if (haystack[i + j] != needle[j]) {
                    continue outer;
                }
            }
            return i;
        }
        return -1;
    }

    private static int findHeaderEnd(byte[] body, int from) {
        for (int i = from; i < body.length - 1; i++) {
            if (body[i] == '\r' && i + 3 < body.length
                    && body[i + 1] == '\n' && body[i + 2] == '\r' && body[i + 3] == '\n') {
                return i + 4;
            }
            if (body[i] == '\n' && body[i + 1] == '\n') {
                return i + 2;
            }
        }
        return -1;
    }

    private static final class HttpStatusError extends IOException {
        final int statusCode;

        HttpStatusError(int statusCode, String message) {
            super(message);
            this.statusCode = statusCode;
        }
    }

    private static final class ExpiredSignedUrlException extends Exception {
        final int statusCode;

        ExpiredSignedUrlException(int statusCode) {
            super("Signed Xet URL expired with HTTP " + statusCode);
            this.statusCode = statusCode;
        }
    }
}
