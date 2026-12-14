/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.common.io;

import javax.net.ssl.SSLException;
import javax.net.ssl.SSLHandshakeException;
import java.io.BufferedOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.net.HttpURLConnection;
import java.net.SocketException;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.URL;
import java.net.UnknownHostException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Properties;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Backend-neutral, cross-platform, resumable HTTP/1.1 downloader for large immutable artifacts
 * (models, distribution archives, overlays).
 *
 * <p>Uses only the Java standard library ({@link HttpURLConnection}). A stable {@code .partial}
 * file and adjacent {@code .partial.metadata} sidecar survive cancellation and transient failures
 * (including socket resets, timeouts, mid-stream TLS resets, and retryable HTTP 429/5xx statuses),
 * resuming via {@code Range} / {@code If-Range} when validated by {@code ETag} or
 * {@code Last-Modified}. Downloads are published only after length and optional SHA-256
 * validation.</p>
 *
 * <p>For large artifacts on servers advertising {@code Accept-Ranges: bytes} with a strong
 * validator, automatically upgrades the initial {@code GET} (with zero extra {@code HEAD}
 * round-trips) into a dynamic work-stealing parallel byte-range download with positional
 * {@link FileChannel} writes, HTTP/1.1 keep-alive socket reuse, and chunk-level crash resume.
 * Fresh single-stream transfers compute SHA-256 inline to avoid re-reading downloaded bytes
 * from disk.</p>
 *
 * <p>Shared in {@code nd4j-common} from {@code org.nd4j.dsp.model.ResumableModelDownloader} so
 * lightweight CLI and runtime consumers can reuse the same verified downloader without pulling
 * native ND4J or backend dependencies.</p>
 */
public final class ResumableDownloader {
    private static final int TRANSFER_BUFFER_SIZE = 256 * 1024;
    private static final int VERIFY_BUFFER_SIZE = 1024 * 1024;
    private static final int DEFAULT_PARALLEL_CONNECTIONS = 6;
    private static final long DEFAULT_MIN_PARALLEL_BYTES = 8L * 1024L * 1024L;
    private static final long DEFAULT_PARALLEL_CHUNK_BYTES = 8L * 1024L * 1024L;
    private static final int MAX_PARALLEL_CHUNKS = 65536;
    private static final String META_VERSION = "1";
    private static final String MODE_PARALLEL = "parallel";
    private static final char[] HEX_DIGITS = "0123456789abcdef".toCharArray();

    public interface ConnectionFactory {
        HttpURLConnection open(URI uri) throws IOException;
    }

    public interface MonotonicClock {
        long nanoTime();

        long currentTimeMillis();
    }

    public interface Sleeper {
        void sleep(long millis, CancellationHandle cancellation) throws InterruptedException;
    }

    public interface Jitter {
        long apply(long delayMillis, int completedAttempts);
    }

    public interface UriPolicy {
        void check(URI uri, URI previousUri, int redirectCount) throws IOException;
    }

    public interface ProgressListener {
        void onProgress(ProgressEvent event);
    }

    public enum EventType {
        ATTEMPT,
        RESUME,
        PROGRESS,
        RETRY,
        VERIFY,
        COMPLETE
    }

    public static final class ProgressEvent {
        private final EventType type;
        private final int attempt;
        private final long bytesDownloaded;
        private final long totalBytes;
        private final double bytesPerSecond;
        private final long estimatedRemainingMillis;
        private final long delayMillis;
        private final String message;

        private ProgressEvent(EventType type, int attempt, long bytesDownloaded, long totalBytes,
                              double bytesPerSecond, long estimatedRemainingMillis,
                              long delayMillis, String message) {
            this.type = type;
            this.attempt = attempt;
            this.bytesDownloaded = bytesDownloaded;
            this.totalBytes = totalBytes;
            this.bytesPerSecond = bytesPerSecond;
            this.estimatedRemainingMillis = estimatedRemainingMillis;
            this.delayMillis = delayMillis;
            this.message = message;
        }

        public EventType getType() { return type; }
        public int getAttempt() { return attempt; }
        public long getBytesDownloaded() { return bytesDownloaded; }
        public long getTotalBytes() { return totalBytes; }
        public double getBytesPerSecond() { return bytesPerSecond; }
        public long getEstimatedRemainingMillis() { return estimatedRemainingMillis; }
        public long getDelayMillis() { return delayMillis; }
        public String getMessage() { return message; }
    }

    public static final class DownloadRequest {
        private final URI uri;
        private final Path destination;
        private final long maxBytes;
        private final long expectedLength;
        private final String expectedSha256;
        private final Map<String, String> headers;

        private DownloadRequest(Builder builder) {
            uri = Objects.requireNonNull(builder.uri, "uri").normalize();
            destination = Objects.requireNonNull(builder.destination, "destination").toAbsolutePath().normalize();
            if (!uri.isAbsolute() || uri.getFragment() != null) {
                throw new IllegalArgumentException("Download URI must be absolute and have no fragment");
            }
            if (builder.maxBytes < 0) {
                throw new IllegalArgumentException("maxBytes must be non-negative");
            }
            if (builder.expectedLength < -1) {
                throw new IllegalArgumentException("expectedLength must be -1 or non-negative");
            }
            if (builder.expectedLength > builder.maxBytes) {
                throw new IllegalArgumentException("expectedLength exceeds maxBytes");
            }
            maxBytes = builder.maxBytes;
            expectedLength = builder.expectedLength;
            expectedSha256 = normalizeSha256(builder.expectedSha256);
            LinkedHashMap<String, String> copy = new LinkedHashMap<>();
            for (Map.Entry<String, String> entry : builder.headers.entrySet()) {
                String name = requireHeader(entry.getKey(), "header name");
                String value = requireHeader(entry.getValue(), "header value");
                if ("range".equalsIgnoreCase(name) || "if-range".equalsIgnoreCase(name)) {
                    throw new IllegalArgumentException("Range and If-Range are managed by the downloader");
                }
                copy.put(name, value);
            }
            headers = Collections.unmodifiableMap(copy);
        }

        public static Builder builder(URI uri, Path destination) { return new Builder(uri, destination); }
        public URI getUri() { return uri; }
        public Path getDestination() { return destination; }
        public long getMaxBytes() { return maxBytes; }
        public long getExpectedLength() { return expectedLength; }
        public String getExpectedSha256() { return expectedSha256; }
        public Map<String, String> getHeaders() { return headers; }

        public static final class Builder {
            private final URI uri;
            private final Path destination;
            private long maxBytes = Long.MAX_VALUE;
            private long expectedLength = -1;
            private String expectedSha256;
            private final Map<String, String> headers = new LinkedHashMap<>();

            private Builder(URI uri, Path destination) { this.uri = uri; this.destination = destination; }
            public Builder maxBytes(long value) { maxBytes = value; return this; }
            public Builder expectedLength(long value) { expectedLength = value; return this; }
            public Builder expectedSha256(String value) { expectedSha256 = value; return this; }
            public Builder header(String name, String value) { headers.put(name, value); return this; }
            public DownloadRequest build() { return new DownloadRequest(this); }
        }
    }

    public static final class DownloadPolicy {
        private final int maxAttempts;
        private final Duration connectTimeout;
        private final Duration readIdleTimeout;
        private final Duration attemptTimeout;
        private final Duration initialBackoff;
        private final Duration maxBackoff;
        private final Duration maxRetryAfter;
        private final Duration progressInterval;
        private final int maxRedirects;
        private final UriPolicy uriPolicy;
        private final int parallelConnections;
        private final long minParallelBytes;
        private final long parallelChunkBytes;

        private DownloadPolicy(Builder builder) {
            maxAttempts = positive(builder.maxAttempts, "maxAttempts");
            connectTimeout = positive(builder.connectTimeout, "connectTimeout");
            readIdleTimeout = positive(builder.readIdleTimeout, "readIdleTimeout");
            // Zero deliberately disables only the whole-attempt wall clock. Connect and
            // read-idle timeouts still bound a dead connection while allowing a very large,
            // continuously progressing transfer to finish.
            attemptTimeout = nonNegative(builder.attemptTimeout, "attemptTimeout");
            initialBackoff = nonNegative(builder.initialBackoff, "initialBackoff");
            maxBackoff = nonNegative(builder.maxBackoff, "maxBackoff");
            maxRetryAfter = nonNegative(builder.maxRetryAfter, "maxRetryAfter");
            progressInterval = nonNegative(builder.progressInterval, "progressInterval");
            if (maxBackoff.compareTo(initialBackoff) < 0) {
                throw new IllegalArgumentException("maxBackoff must be at least initialBackoff");
            }
            if (builder.maxRedirects < 0) {
                throw new IllegalArgumentException("maxRedirects must be non-negative");
            }
            maxRedirects = builder.maxRedirects;
            uriPolicy = Objects.requireNonNull(builder.uriPolicy, "uriPolicy");
            parallelConnections = positive(builder.parallelConnections, "parallelConnections");
            minParallelBytes = positiveLong(builder.minParallelBytes, "minParallelBytes");
            parallelChunkBytes = positiveLong(builder.parallelChunkBytes, "parallelChunkBytes");
        }

        public static Builder builder() { return new Builder(); }
        public static DownloadPolicy defaults() { return builder().build(); }
        public int getMaxAttempts() { return maxAttempts; }
        public Duration getConnectTimeout() { return connectTimeout; }
        public Duration getReadIdleTimeout() { return readIdleTimeout; }
        public Duration getAttemptTimeout() { return attemptTimeout; }
        public Duration getInitialBackoff() { return initialBackoff; }
        public Duration getMaxBackoff() { return maxBackoff; }
        public Duration getMaxRetryAfter() { return maxRetryAfter; }
        public Duration getProgressInterval() { return progressInterval; }
        public int getMaxRedirects() { return maxRedirects; }
        public UriPolicy getUriPolicy() { return uriPolicy; }
        public int getParallelConnections() { return parallelConnections; }
        public long getMinParallelBytes() { return minParallelBytes; }
        public long getParallelChunkBytes() { return parallelChunkBytes; }

        public Builder toBuilder() {
            return new Builder()
                    .maxAttempts(maxAttempts)
                    .connectTimeout(connectTimeout)
                    .readIdleTimeout(readIdleTimeout)
                    .attemptTimeout(attemptTimeout)
                    .initialBackoff(initialBackoff)
                    .maxBackoff(maxBackoff)
                    .maxRetryAfter(maxRetryAfter)
                    .progressInterval(progressInterval)
                    .maxRedirects(maxRedirects)
                    .uriPolicy(uriPolicy)
                    .parallelConnections(parallelConnections)
                    .minParallelBytes(minParallelBytes)
                    .parallelChunkBytes(parallelChunkBytes);
        }

        public static final class Builder {
            private int maxAttempts = 4;
            private Duration connectTimeout = Duration.ofSeconds(30);
            private Duration readIdleTimeout = Duration.ofMinutes(10);
            private Duration attemptTimeout = Duration.ofHours(12);
            private Duration initialBackoff = Duration.ofSeconds(1);
            private Duration maxBackoff = Duration.ofSeconds(30);
            private Duration maxRetryAfter = Duration.ofMinutes(2);
            private Duration progressInterval = Duration.ofMillis(500);
            private int maxRedirects = 5;
            private UriPolicy uriPolicy = ResumableDownloader::defaultUriPolicy;
            private int parallelConnections = DEFAULT_PARALLEL_CONNECTIONS;
            private long minParallelBytes = DEFAULT_MIN_PARALLEL_BYTES;
            private long parallelChunkBytes = DEFAULT_PARALLEL_CHUNK_BYTES;

            public Builder maxAttempts(int value) { maxAttempts = value; return this; }
            public Builder connectTimeout(Duration value) { connectTimeout = value; return this; }
            public Builder readIdleTimeout(Duration value) { readIdleTimeout = value; return this; }
            public Builder attemptTimeout(Duration value) { attemptTimeout = value; return this; }
            public Builder initialBackoff(Duration value) { initialBackoff = value; return this; }
            public Builder maxBackoff(Duration value) { maxBackoff = value; return this; }
            public Builder maxRetryAfter(Duration value) { maxRetryAfter = value; return this; }
            public Builder progressInterval(Duration value) { progressInterval = value; return this; }
            public Builder maxRedirects(int value) { maxRedirects = value; return this; }
            public Builder uriPolicy(UriPolicy value) { uriPolicy = value; return this; }
            public Builder parallelConnections(int value) { parallelConnections = value; return this; }
            public Builder minParallelBytes(long value) { minParallelBytes = value; return this; }
            public Builder parallelChunkBytes(long value) { parallelChunkBytes = value; return this; }
            public DownloadPolicy build() { return new DownloadPolicy(this); }
        }
    }

    public static final class DownloadResult {
        private final Path path;
        private final long bytes;
        private final String sha256;
        private final int attempts;
        private final boolean resumed;

        private DownloadResult(Path path, long bytes, String sha256, int attempts, boolean resumed) {
            this.path = path;
            this.bytes = bytes;
            this.sha256 = sha256;
            this.attempts = attempts;
            this.resumed = resumed;
        }

        public Path getPath() { return path; }
        public long getBytes() { return bytes; }
        public String getSha256() { return sha256; }
        public int getAttempts() { return attempts; }
        public boolean isResumed() { return resumed; }
    }

    public static final class CancellationHandle {
        private final AtomicBoolean cancelled = new AtomicBoolean();
        private final Set<HttpURLConnection> activeConnections =
                Collections.newSetFromMap(new ConcurrentHashMap<HttpURLConnection, Boolean>());
        private final Object backoffMonitor = new Object();

        public void cancel() {
            cancelled.set(true);
            for (HttpURLConnection connection : activeConnections) {
                activeConnections.remove(connection);
                try {
                    connection.disconnect();
                } catch (RuntimeException ignored) {
                }
            }
            synchronized (backoffMonitor) {
                backoffMonitor.notifyAll();
            }
        }

        public boolean isCancelled() { return cancelled.get(); }

        private void registerConnection(HttpURLConnection connection) throws DownloadCancelledException {
            activeConnections.add(connection);
            if (cancelled.get()) {
                activeConnections.remove(connection);
                try {
                    connection.disconnect();
                } catch (RuntimeException ignored) {
                }
                throw new DownloadCancelledException();
            }
        }

        private void unregisterConnection(HttpURLConnection connection) {
            activeConnections.remove(connection);
        }
    }

    public static final class DownloadCancelledException extends IOException {
        public DownloadCancelledException() { super("Download was cancelled"); }
    }

    public static final class HttpStatusException extends IOException {
        private final int statusCode;
        private final URI uri;
        private final long retryAfterMillis;

        private HttpStatusException(int statusCode, URI uri, long retryAfterMillis) {
            super("HTTP " + statusCode + " while downloading " + uri);
            this.statusCode = statusCode;
            this.uri = uri;
            this.retryAfterMillis = retryAfterMillis;
        }

        public int getStatusCode() { return statusCode; }
        public URI getUri() { return uri; }
    }

    private final ConnectionFactory connectionFactory;
    private final MonotonicClock clock;
    private final Sleeper sleeper;
    private final Jitter jitter;

    public ResumableDownloader() {
        this(uri -> (HttpURLConnection) new URL(uri.toASCIIString()).openConnection(),
                new MonotonicClock() {
                    public long nanoTime() { return System.nanoTime(); }
                    public long currentTimeMillis() { return System.currentTimeMillis(); }
                }, ResumableDownloader::interruptibleSleep, (delay, attempt) -> delay);
    }

    public ResumableDownloader(ConnectionFactory connectionFactory, MonotonicClock clock,
                               Sleeper sleeper, Jitter jitter) {
        this.connectionFactory = Objects.requireNonNull(connectionFactory, "connectionFactory");
        this.clock = Objects.requireNonNull(clock, "clock");
        this.sleeper = Objects.requireNonNull(sleeper, "sleeper");
        this.jitter = Objects.requireNonNull(jitter, "jitter");
    }

    public DownloadResult download(DownloadRequest request) throws IOException {
        return download(request, DownloadPolicy.defaults(), event -> { }, new CancellationHandle());
    }

    public DownloadResult download(DownloadRequest request, DownloadPolicy policy,
                                   ProgressListener listener, CancellationHandle cancellation) throws IOException {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(policy, "policy");
        Objects.requireNonNull(listener, "listener");
        Objects.requireNonNull(cancellation, "cancellation");
        Path destination = request.getDestination();
        Path partial = sibling(destination, ".partial");
        Path metadataPath = sibling(destination, ".partial.metadata");
        Path parent = destination.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        policy.getUriPolicy().check(request.getUri(), null, 0);
        prepareLocalState(request, partial, metadataPath);

        IOException last = null;
        AttemptResult completedTransfer = null;
        int completedAttempt = 0;
        boolean everResumed = false;
        boolean allowParallel = policy.getParallelConnections() > 1;
        String verificationMessage = "verifying length and SHA-256";
        for (int attempt = 1; attempt <= policy.getMaxAttempts(); attempt++) {
            checkCancelled(cancellation);
            long localBytes = size(partial);
            Metadata localMetadata = readMetadata(metadataPath);
            long localTotal = knownTotal(request, localMetadata);
            if (localMetadata != null && localMetadata.isParallel()) {
                if (localBytes == localMetadata.totalBytes && localMetadata.isParallelComplete()) {
                    completedTransfer = new AttemptResult(localMetadata.totalBytes, true, 0, null);
                    completedAttempt = attempt;
                    everResumed = true;
                    verificationMessage = "verifying completed partial locally";
                    break;
                }
            } else if (localBytes > 0 && localTotal >= 0 && localBytes == localTotal) {
                completedTransfer = new AttemptResult(localTotal, true, 0, null);
                completedAttempt = attempt;
                everResumed = true;
                verificationMessage = "verifying completed partial locally";
                break;
            }

            long reportedLocalBytes = localMetadata != null && localMetadata.isParallel()
                    ? localMetadata.completedBytes()
                    : localBytes;
            emit(listener, new ProgressEvent(EventType.ATTEMPT, attempt, reportedLocalBytes,
                    localTotal, 0, -1, 0,
                    "attempt " + attempt + " of " + policy.getMaxAttempts()));
            long attemptDeadline = deadline(clock.nanoTime(), policy.getAttemptTimeout());
            try {
                if (localMetadata != null && localMetadata.isParallel()) {
                    completedTransfer = executeParallelResume(request, policy, listener, cancellation,
                            partial, metadataPath, localMetadata, attempt, attemptDeadline);
                } else {
                    completedTransfer = executeAttempt(request, policy, listener, cancellation,
                            partial, metadataPath, attempt, attemptDeadline, allowParallel);
                }
                completedAttempt = attempt;
                everResumed |= completedTransfer.resumed;
                break;
            } catch (DownloadCancelledException cancelled) {
                throw cancelled;
            } catch (PoisonedPartialException poisoned) {
                discardPartial(partial, metadataPath);
                throw poisoned;
            } catch (ParallelFallbackException fallback) {
                discardPartial(partial, metadataPath);
                allowParallel = false;
                last = fallback;
                if (attempt == policy.getMaxAttempts()) {
                    throw fallback;
                }
                backoff(policy, listener, cancellation, attempt, 0, fallback.getMessage(),
                        0, knownTotal(request, null));
            } catch (StalePartialException stale) {
                discardPartial(partial, metadataPath);
                last = stale;
                if (attempt == policy.getMaxAttempts()) {
                    throw stale;
                }
                backoff(policy, listener, cancellation, attempt, 0, stale.getMessage(),
                        size(partial), knownTotal(request, readMetadata(metadataPath)));
            } catch (HttpStatusException status) {
                last = status;
                if (!isRetryableStatus(status.getStatusCode()) || attempt == policy.getMaxAttempts()) {
                    throw status;
                }
                long retryAfter = Math.min(status.retryAfterMillis, millis(policy.getMaxRetryAfter()));
                backoff(policy, listener, cancellation, attempt, retryAfter, status.getMessage(),
                        progressBytes(partial, readMetadata(metadataPath)),
                        knownTotal(request, readMetadata(metadataPath)));
            } catch (IOException failure) {
                last = failure;
                if (cancellation.isCancelled()) {
                    throw new DownloadCancelledException();
                }
                if (!isTransient(failure) || attempt == policy.getMaxAttempts()) {
                    throw failure;
                }
                backoff(policy, listener, cancellation, attempt, -1, failure.getMessage(),
                        progressBytes(partial, readMetadata(metadataPath)),
                        knownTotal(request, readMetadata(metadataPath)));
            } catch (RuntimeException failure) {
                if (cancellation.isCancelled()) {
                    throw new DownloadCancelledException();
                }
                throw failure;
            }
        }
        if (completedTransfer == null) {
            throw last == null ? new IOException("Download failed") : last;
        }
        return verifyAndPublish(request, policy, listener, cancellation, partial, metadataPath,
                destination, completedTransfer, completedAttempt, everResumed, verificationMessage);
    }

    /**
     * Return the exact validator-backed prefix or completed chunk bytes reusable by
     * {@link #download}, deleting stale or incomplete local state first. This is intended for
     * storage preflight calculations.
     */
    public long resumableBytes(DownloadRequest request) throws IOException {
        Objects.requireNonNull(request, "request");
        Path partial = sibling(request.getDestination(), ".partial");
        Path metadataPath = sibling(request.getDestination(), ".partial.metadata");
        prepareLocalState(request, partial, metadataPath);
        Metadata metadata = readMetadata(metadataPath);
        if (metadata == null || metadata.validator() == null) {
            return 0;
        }
        return metadata.isParallel() ? metadata.completedBytes() : size(partial);
    }

    private AttemptResult executeAttempt(DownloadRequest request, DownloadPolicy policy,
                                         ProgressListener listener, CancellationHandle cancellation,
                                         Path partial, Path metadataPath, int attempt,
                                         long attemptDeadline, boolean allowParallel) throws IOException {
        Metadata metadata = readMetadata(metadataPath);
        long offset = size(partial);
        boolean resume = offset > 0 && metadata != null;
        if (offset > 0 && !resume) {
            // A previous response without a strong validator is not safe to append to.
            discardPartial(partial, metadataPath);
            offset = 0;
        }
        if (resume) {
            emit(listener, new ProgressEvent(EventType.RESUME, attempt, offset,
                    knownTotal(request, metadata), 0, -1, 0, "requesting byte range at " + offset));
        }
        URI uri = request.getUri();
        int redirects = 0;
        while (true) {
            checkCancelled(cancellation);
            ensureTimeRemaining(attemptDeadline, "whole-attempt timeout");
            HttpURLConnection connection = connectionFactory.open(uri);
            cancellation.registerConnection(connection);
            boolean keepOpenForParallel = false;
            try {
                configure(connection, request, policy, resume, offset, -1, metadata, attemptDeadline);
                int status = connection.getResponseCode();
                if (isRedirect(status)) {
                    if (redirects >= policy.getMaxRedirects()) {
                        throw new IOException("HTTP redirect limit exceeded");
                    }
                    String location = connection.getHeaderField("Location");
                    if (location == null || location.trim().isEmpty()) {
                        throw new IOException("HTTP redirect omitted Location");
                    }
                    URI next = uri.resolve(location).normalize();
                    try {
                        policy.getUriPolicy().check(next, uri, redirects + 1);
                    } catch (IOException rejected) {
                        throw new NonRetryableDownloadException(rejected.getMessage(), rejected);
                    }
                    uri = next;
                    redirects++;
                    continue;
                }
                if (status < 200 || status >= 300) {
                    throw new HttpStatusException(status, uri, retryAfterMillis(connection));
                }
                if (resume && status == HttpURLConnection.HTTP_OK) {
                    discardPartial(partial, metadataPath);
                    offset = 0;
                    resume = false;
                    metadata = null;
                } else if (resume) {
                    validateResumeResponse(connection, offset, -1, metadata, request);
                } else if (status == HttpURLConnection.HTTP_PARTIAL) {
                    validateRangeFromZero(connection, request);
                }
                ResponseInfo response = responseInfo(connection, request, metadata, offset, resume);

                // Upgrade fresh large transfers to parallel multi-range download with ZERO extra
                // HEAD round-trip by reusing this already-open GET connection for chunk 0.
                if (allowParallel
                        && !resume
                        && offset == 0
                        && status == HttpURLConnection.HTTP_OK
                        && policy.getParallelConnections() > 1
                        && response.totalBytes >= policy.getMinParallelBytes()
                        && response.acceptsByteRanges) {
                    long chunkSize = chooseChunkSize(response.totalBytes, policy.getParallelChunkBytes());
                    int chunkCount = computeChunkCount(response.totalBytes, chunkSize);
                    Metadata parallelMetadata = Metadata.parallel(
                            request.getUri().toASCIIString(),
                            response.etag,
                            response.lastModified,
                            response.totalBytes,
                            request.getExpectedSha256(),
                            chunkSize,
                            chunkCount,
                            new byte[bitsetLength(chunkCount)]);
                    if (chunkCount > 1 && parallelMetadata.validator() != null) {
                        keepOpenForParallel = true;
                        return executeParallelFromInitialGet(
                                connection, uri, request, policy, listener, cancellation,
                                partial, metadataPath, parallelMetadata, attempt, attemptDeadline);
                    }
                }

                Metadata responseMetadata = Metadata.single(request.getUri().toASCIIString(),
                        response.etag, response.lastModified, response.totalBytes,
                        request.getExpectedSha256());
                if (responseMetadata.validator() != null) {
                    writeMetadata(metadataPath, responseMetadata);
                } else {
                    // A prefix without ETag or Last-Modified cannot be resumed safely.
                    Files.deleteIfExists(metadataPath);
                }
                return transfer(connection, request, policy, listener, cancellation, partial,
                        attempt, attemptDeadline, offset, response.totalBytes, resume);
            } finally {
                if (!keepOpenForParallel) {
                    cancellation.unregisterConnection(connection);
                    connection.disconnect();
                }
            }
        }
    }

    private AttemptResult executeParallelFromInitialGet(
            HttpURLConnection initialConnection, URI resolvedUri, DownloadRequest request,
            DownloadPolicy policy, ProgressListener listener, CancellationHandle cancellation,
            Path partial, Path metadataPath, Metadata initialMetadata, int attempt,
            long attemptDeadline) throws IOException {
        boolean closedInitial = false;
        try {
            preallocatePartial(partial, initialMetadata.totalBytes);
            writeMetadata(metadataPath, initialMetadata);
            closedInitial = true;
            return runParallelTransfer(request, policy, listener, cancellation, partial, metadataPath,
                    initialMetadata, initialConnection, resolvedUri, attempt, attemptDeadline, false);
        } finally {
            if (!closedInitial) {
                cancellation.unregisterConnection(initialConnection);
                initialConnection.disconnect();
            }
        }
    }

    private AttemptResult executeParallelResume(
            DownloadRequest request, DownloadPolicy policy, ProgressListener listener,
            CancellationHandle cancellation, Path partial, Path metadataPath,
            Metadata localMetadata, int attempt, long attemptDeadline) throws IOException {
        long alreadyDownloaded = localMetadata.completedBytes();
        emit(listener, new ProgressEvent(EventType.RESUME, attempt, alreadyDownloaded,
                localMetadata.totalBytes, 0, -1, 0,
                "resuming parallel download (" + localMetadata.completedChunkCount()
                        + "/" + localMetadata.chunkCount + " chunks complete)"));
        return runParallelTransfer(request, policy, listener, cancellation, partial, metadataPath,
                localMetadata, null, request.getUri(), attempt, attemptDeadline, true);
    }

    private AttemptResult runParallelTransfer(
            DownloadRequest request, DownloadPolicy policy, ProgressListener listener,
            CancellationHandle cancellation, Path partial, Path metadataPath,
            Metadata metadata, HttpURLConnection initialChunk0Connection, URI initialResolvedUri,
            int attempt, long attemptDeadline, boolean resumed) throws IOException {
        final long totalBytes = metadata.totalBytes;
        final long chunkSize = metadata.chunkSize;
        final int chunkCount = metadata.chunkCount;
        final byte[] completedBits = Arrays.copyOf(metadata.completedChunks, metadata.completedChunks.length);
        final Object stateLock = new Object();
        final Object listenerLock = new Object();

        final ConcurrentLinkedQueue<Integer> pendingChunks = new ConcurrentLinkedQueue<>();
        final boolean hasInitialChunk0 = initialChunk0Connection != null && !isBitSet(completedBits, 0);
        for (int idx = 0; idx < chunkCount; idx++) {
            if (isBitSet(completedBits, idx)) {
                continue;
            }
            if (idx == 0 && hasInitialChunk0) {
                continue;
            }
            pendingChunks.add(idx);
        }

        final long initialCompletedBytes = metadata.completedBytes();
        final AtomicLong downloadedBytes = new AtomicLong(initialCompletedBytes);
        final long startNanos = clock.nanoTime();
        final AtomicLong lastProgressNanos = new AtomicLong(startNanos);
        final long progressIntervalNanos = policy.getProgressInterval().toNanos();
        final AtomicReference<URI> activeUri = new AtomicReference<>(initialResolvedUri);
        final AtomicReference<Throwable> fatalError = new AtomicReference<>();
        final AtomicBoolean stopWorkers = new AtomicBoolean(false);
        final CancellationHandle parallelCancel = new CancellationHandle();

        int remainingCount = pendingChunks.size() + (hasInitialChunk0 ? 1 : 0);
        int workerCount = Math.max(1, Math.min(policy.getParallelConnections(), remainingCount));
        final AtomicInteger threadIds = new AtomicInteger(1);
        ExecutorService pool = Executors.newFixedThreadPool(workerCount, new ThreadFactory() {
            @Override
            public Thread newThread(Runnable r) {
                Thread t = new Thread(r, "nd4j-download-worker-" + threadIds.getAndIncrement());
                t.setDaemon(true);
                return t;
            }
        });

        try (FileChannel channel = FileChannel.open(partial, StandardOpenOption.WRITE)) {
            List<Future<?>> futures = new ArrayList<>(workerCount);
            for (int w = 0; w < workerCount; w++) {
                final boolean takeChunk0 = (w == 0 && hasInitialChunk0);
                futures.add(pool.submit(() -> {
                    byte[] buffer = new byte[TRANSFER_BUFFER_SIZE];
                    try {
                        if (takeChunk0) {
                            boolean chunk0Done = false;
                            try {
                                chunk0Done = consumeInitialChunk0(
                                        initialChunk0Connection, channel, chunkSize, totalBytes,
                                        buffer, policy, cancellation, parallelCancel, stopWorkers,
                                        attemptDeadline, downloadedBytes, initialCompletedBytes,
                                        startNanos, lastProgressNanos, progressIntervalNanos,
                                        listener, listenerLock, attempt);
                            } finally {
                                cancellation.unregisterConnection(initialChunk0Connection);
                                initialChunk0Connection.disconnect();
                            }
                            if (chunk0Done) {
                                markChunkComplete(metadataPath, metadata, completedBits, 0, stateLock);
                            } else if (!stopWorkers.get() && !cancellation.isCancelled()) {
                                // Initial GET stream broke early before completing chunk 0;
                                // re-queue chunk 0 for normal range retry.
                                pendingChunks.add(0);
                            }
                        }

                        while (!stopWorkers.get() && !cancellation.isCancelled() && !parallelCancel.isCancelled()) {
                            Integer chunkIdx = pendingChunks.poll();
                            if (chunkIdx == null) {
                                break;
                            }
                            downloadChunkWithRetries(
                                    chunkIdx, chunkSize, totalBytes, channel, request, policy,
                                    metadata, activeUri, buffer, cancellation, parallelCancel,
                                    stopWorkers, attempt, attemptDeadline, downloadedBytes,
                                    initialCompletedBytes, startNanos, lastProgressNanos,
                                    progressIntervalNanos, listener, listenerLock);
                            markChunkComplete(metadataPath, metadata, completedBits, chunkIdx, stateLock);
                        }
                    } catch (Throwable failure) {
                        if (fatalError.compareAndSet(null, failure)) {
                            stopWorkers.set(true);
                            parallelCancel.cancel();
                        }
                    }
                }));
            }

            if (hasInitialChunk0 && workerCount == 0) {
                cancellation.unregisterConnection(initialChunk0Connection);
                initialChunk0Connection.disconnect();
            }

            for (Future<?> future : futures) {
                try {
                    future.get();
                } catch (InterruptedException interrupted) {
                    stopWorkers.set(true);
                    parallelCancel.cancel();
                    Thread.currentThread().interrupt();
                    throw new IOException("Interrupted during parallel download", interrupted);
                } catch (ExecutionException exec) {
                    Throwable cause = exec.getCause();
                    if (fatalError.compareAndSet(null, cause)) {
                        stopWorkers.set(true);
                        parallelCancel.cancel();
                    }
                }
            }
        } finally {
            stopWorkers.set(true);
            parallelCancel.cancel();
            pool.shutdownNow();
        }

        checkCancelled(cancellation);
        Throwable error = fatalError.get();
        if (error != null) {
            if (error instanceof IOException) {
                throw (IOException) error;
            }
            if (error instanceof RuntimeException) {
                throw (RuntimeException) error;
            }
            if (error instanceof Error) {
                throw (Error) error;
            }
            throw new IOException("Parallel download failed", error);
        }
        for (int idx = 0; idx < chunkCount; idx++) {
            if (!isBitSet(completedBits, idx)) {
                throw new EOFException("Parallel download incomplete: missing chunk " + idx + " of " + chunkCount);
            }
        }

        long elapsed = clock.nanoTime() - startNanos;
        double finalRate = rate(downloadedBytes.get() - initialCompletedBytes, elapsed);
        return new AttemptResult(totalBytes, resumed, finalRate, null);
    }

    private boolean consumeInitialChunk0(
            HttpURLConnection connection, FileChannel channel, long chunkSize, long totalBytes,
            byte[] buffer, DownloadPolicy policy, CancellationHandle cancellation,
            CancellationHandle parallelCancel, AtomicBoolean stopWorkers, long attemptDeadline,
            AtomicLong downloadedBytes, long initialCompletedBytes, long startNanos,
            AtomicLong lastProgressNanos, long progressIntervalNanos,
            ProgressListener listener, Object listenerLock, int attempt) throws IOException {
        long targetBytes = Math.min(chunkSize, totalBytes);
        long written = 0;
        long lastTimeoutCheck = startNanos;
        int currentReadTimeout = computeReadTimeoutMillis(policy, attemptDeadline, startNanos);
        connection.setReadTimeout(currentReadTimeout);
        try (InputStream input = connection.getInputStream()) {
            while (written < targetBytes) {
                if (stopWorkers.get() || cancellation.isCancelled() || parallelCancel.isCancelled()) {
                    return false;
                }
                if (attemptDeadline != Long.MAX_VALUE) {
                    long now = clock.nanoTime();
                    if (now - lastTimeoutCheck >= Math.max(progressIntervalNanos, 250_000_000L)) {
                        int nextTimeout = computeReadTimeoutMillis(policy, attemptDeadline, now);
                        if (Math.abs(nextTimeout - currentReadTimeout) >= 1000) {
                            connection.setReadTimeout(nextTimeout);
                            currentReadTimeout = nextTimeout;
                        }
                        lastTimeoutCheck = now;
                    }
                }
                int maxRead = (int) Math.min(buffer.length, targetBytes - written);
                int count = input.read(buffer, 0, maxRead);
                if (count < 0) {
                    return false;
                }
                if (count > 0) {
                    writeFully(channel, buffer, count, written);
                    written += count;
                    long totalNow = downloadedBytes.addAndGet(count);
                    maybeEmitParallelProgress(listener, listenerLock, attempt, totalNow,
                            initialCompletedBytes, totalBytes, startNanos, lastProgressNanos,
                            progressIntervalNanos);
                }
            }
            return true;
        } catch (IOException transientErr) {
            if (cancellation.isCancelled() || parallelCancel.isCancelled() || stopWorkers.get()) {
                return false;
            }
            if (isTransient(transientErr)) {
                // Roll back our partial contribution from chunk 0 so retries do not double-count.
                downloadedBytes.addAndGet(-written);
                return false;
            }
            throw transientErr;
        }
    }

    private void downloadChunkWithRetries(
            int chunkIdx, long chunkSize, long totalBytes, FileChannel channel,
            DownloadRequest request, DownloadPolicy policy, Metadata metadata,
            AtomicReference<URI> activeUri, byte[] buffer,
            CancellationHandle cancellation, CancellationHandle parallelCancel,
            AtomicBoolean stopWorkers, int outerAttempt, long attemptDeadline,
            AtomicLong downloadedBytes, long initialCompletedBytes, long startNanos,
            AtomicLong lastProgressNanos, long progressIntervalNanos,
            ProgressListener listener, Object listenerLock) throws IOException {
        long start = chunkIdx * chunkSize;
        long end = Math.min(totalBytes - 1, start + chunkSize - 1);
        long expectedLen = end - start + 1;
        IOException last = null;
        boolean forceOriginalUri = false;

        for (int chunkAttempt = 1; chunkAttempt <= policy.getMaxAttempts(); chunkAttempt++) {
            checkCancelled(cancellation);
            if (parallelCancel.isCancelled() || stopWorkers.get()) {
                throw new DownloadCancelledException();
            }
            try {
                fetchSingleChunk(
                        start, end, expectedLen, channel, request, policy, metadata, activeUri,
                        forceOriginalUri, buffer, cancellation, parallelCancel, stopWorkers,
                        outerAttempt, attemptDeadline, downloadedBytes, initialCompletedBytes,
                        startNanos, lastProgressNanos, progressIntervalNanos, listener, listenerLock);
                return;
            } catch (DownloadCancelledException cancelled) {
                throw cancelled;
            } catch (StalePartialException | ParallelFallbackException | PoisonedPartialException fatal) {
                throw fatal;
            } catch (ExpiredRedirectUriException expired) {
                // Signed CDN redirect URL expired; re-resolve from the original URI without
                // penalizing the retry budget if possible.
                activeUri.set(request.getUri());
                forceOriginalUri = true;
                last = expired.cause;
                if (chunkAttempt == policy.getMaxAttempts()) {
                    throw expired.cause;
                }
            } catch (HttpStatusException status) {
                last = status;
                if (!isRetryableStatus(status.getStatusCode()) || chunkAttempt == policy.getMaxAttempts()) {
                    throw status;
                }
                long retryAfter = Math.min(status.retryAfterMillis, millis(policy.getMaxRetryAfter()));
                chunkBackoff(policy, cancellation, parallelCancel, chunkAttempt, retryAfter);
            } catch (IOException failure) {
                if (cancellation.isCancelled() || parallelCancel.isCancelled() || stopWorkers.get()) {
                    throw new DownloadCancelledException();
                }
                last = failure;
                if (!isTransient(failure) || chunkAttempt == policy.getMaxAttempts()) {
                    throw failure;
                }
                chunkBackoff(policy, cancellation, parallelCancel, chunkAttempt, -1);
            }
        }
        throw last == null ? new IOException("Chunk " + chunkIdx + " download failed") : last;
    }

    private long fetchSingleChunk(
            long start, long end, long expectedLen, FileChannel channel,
            DownloadRequest request, DownloadPolicy policy, Metadata metadata,
            AtomicReference<URI> activeUri, boolean forceOriginalUri, byte[] buffer,
            CancellationHandle cancellation, CancellationHandle parallelCancel,
            AtomicBoolean stopWorkers, int outerAttempt, long attemptDeadline,
            AtomicLong downloadedBytes, long initialCompletedBytes, long startNanos,
            AtomicLong lastProgressNanos, long progressIntervalNanos,
            ProgressListener listener, Object listenerLock) throws IOException {
        URI startingUri = forceOriginalUri ? request.getUri() : activeUri.get();
        URI uri = startingUri;
        int redirects = 0;

        while (true) {
            checkCancelled(cancellation);
            if (parallelCancel.isCancelled() || stopWorkers.get()) {
                throw new DownloadCancelledException();
            }
            ensureTimeRemaining(attemptDeadline, "whole-attempt timeout");
            HttpURLConnection connection = connectionFactory.open(uri);
            cancellation.registerConnection(connection);
            parallelCancel.registerConnection(connection);
            boolean keepAliveCleanClose = false;
            long written = 0;
            try {
                configure(connection, request, policy, true, start, end, metadata, attemptDeadline);
                int status = connection.getResponseCode();
                if (isRedirect(status)) {
                    if (redirects >= policy.getMaxRedirects()) {
                        throw new IOException("HTTP redirect limit exceeded");
                    }
                    String location = connection.getHeaderField("Location");
                    if (location == null || location.trim().isEmpty()) {
                        throw new IOException("HTTP redirect omitted Location");
                    }
                    URI next = uri.resolve(location).normalize();
                    try {
                        policy.getUriPolicy().check(next, uri, redirects + 1);
                    } catch (IOException rejected) {
                        throw new NonRetryableDownloadException(rejected.getMessage(), rejected);
                    }
                    uri = next;
                    redirects++;
                    continue;
                }
                if ((status == 401 || status == 403)
                        && !startingUri.equals(request.getUri())) {
                    throw new ExpiredRedirectUriException(
                            new HttpStatusException(status, uri, retryAfterMillis(connection)));
                }
                if (status == HttpURLConnection.HTTP_OK) {
                    // Server ignored Range or rejected If-Range because representation changed.
                    throw new ParallelFallbackException(
                            "Server returned HTTP 200 instead of 206 for byte range " + start + "-" + end);
                }
                if (status < 200 || status >= 300) {
                    throw new HttpStatusException(status, uri, retryAfterMillis(connection));
                }
                validateResumeResponse(connection, start, end, metadata, request);
                if (!uri.equals(activeUri.get())) {
                    activeUri.set(uri);
                }

                long lastTimeoutCheck = clock.nanoTime();
                int currentReadTimeout = computeReadTimeoutMillis(policy, attemptDeadline, lastTimeoutCheck);
                connection.setReadTimeout(currentReadTimeout);

                try (InputStream input = connection.getInputStream()) {
                    while (written < expectedLen) {
                        if (stopWorkers.get() || cancellation.isCancelled() || parallelCancel.isCancelled()) {
                            throw new DownloadCancelledException();
                        }
                        if (attemptDeadline != Long.MAX_VALUE) {
                            long now = clock.nanoTime();
                            if (now - lastTimeoutCheck >= Math.max(progressIntervalNanos, 250_000_000L)) {
                                int nextTimeout = computeReadTimeoutMillis(policy, attemptDeadline, now);
                                if (Math.abs(nextTimeout - currentReadTimeout) >= 1000) {
                                    connection.setReadTimeout(nextTimeout);
                                    currentReadTimeout = nextTimeout;
                                }
                                lastTimeoutCheck = now;
                            }
                        }
                        int maxRead = (int) Math.min(buffer.length, expectedLen - written);
                        int count;
                        try {
                            count = input.read(buffer, 0, maxRead);
                        } catch (SocketTimeoutException timeout) {
                            throw new SocketTimeoutException("Read-idle or whole-attempt timeout");
                        }
                        if (count < 0) {
                            break;
                        }
                        if (count > 0) {
                            writeFully(channel, buffer, count, start + written);
                            written += count;
                            long totalNow = downloadedBytes.addAndGet(count);
                            maybeEmitParallelProgress(listener, listenerLock, outerAttempt, totalNow,
                                    initialCompletedBytes, metadata.totalBytes, startNanos,
                                    lastProgressNanos, progressIntervalNanos);
                        }
                    }
                }
                if (written != expectedLen) {
                    throw new EOFException("Range " + start + "-" + end + " ended at "
                            + written + " bytes; expected " + expectedLen);
                }
                // Happy path: InputStream drained exact range length and closed cleanly, so
                // omit disconnect() to let HttpURLConnection reuse the warm HTTP/1.1 TLS socket.
                keepAliveCleanClose = true;
                return written;
            } finally {
                parallelCancel.unregisterConnection(connection);
                cancellation.unregisterConnection(connection);
                if (!keepAliveCleanClose) {
                    if (written > 0) {
                        downloadedBytes.addAndGet(-written);
                    }
                    connection.disconnect();
                }
            }
        }
    }

    private void chunkBackoff(DownloadPolicy policy, CancellationHandle cancellation,
                              CancellationHandle parallelCancel, int attempt,
                              long retryAfterMillis) throws IOException {
        long exponential = saturatedShift(millis(policy.getInitialBackoff()), attempt - 1);
        long bounded = Math.min(exponential, millis(policy.getMaxBackoff()));
        long selected = retryAfterMillis >= 0 ? retryAfterMillis : bounded;
        long delay = Math.max(0, Math.min(jitter.apply(selected, attempt),
                retryAfterMillis >= 0 ? millis(policy.getMaxRetryAfter()) : millis(policy.getMaxBackoff())));
        try {
            sleeper.sleep(delay, cancellation);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted during chunk retry backoff", interrupted);
        }
        checkCancelled(cancellation);
        if (parallelCancel.isCancelled()) {
            throw new DownloadCancelledException();
        }
    }

    private void maybeEmitParallelProgress(
            ProgressListener listener, Object listenerLock, int attempt, long totalNow,
            long initialCompletedBytes, long totalBytes, long startNanos,
            AtomicLong lastProgressNanos, long progressIntervalNanos) {
        long now = clock.nanoTime();
        long prev = lastProgressNanos.get();
        if (now - prev >= progressIntervalNanos && lastProgressNanos.compareAndSet(prev, now)) {
            double currentRate = rate(Math.max(0, totalNow - initialCompletedBytes), now - startNanos);
            ProgressEvent event = progress(attempt, Math.min(totalNow, totalBytes), totalBytes, currentRate);
            synchronized (listenerLock) {
                emit(listener, event);
            }
        }
    }

    private static void markChunkComplete(Path metadataPath, Metadata baseMetadata,
                                          byte[] completedBits, int chunkIdx,
                                          Object stateLock) throws IOException {
        synchronized (stateLock) {
            setBit(completedBits, chunkIdx);
            Metadata updated = Metadata.parallel(
                    baseMetadata.uri,
                    baseMetadata.etag,
                    baseMetadata.lastModified,
                    baseMetadata.totalBytes,
                    baseMetadata.expectedSha256,
                    baseMetadata.chunkSize,
                    baseMetadata.chunkCount,
                    Arrays.copyOf(completedBits, completedBits.length));
            writeMetadata(metadataPath, updated);
        }
    }

    private static void writeFully(FileChannel channel, byte[] buffer, int length, long position) throws IOException {
        ByteBuffer view = ByteBuffer.wrap(buffer, 0, length);
        long pos = position;
        while (view.hasRemaining()) {
            int n = channel.write(view, pos);
            if (n <= 0) {
                throw new IOException("FileChannel.write made no progress at offset " + pos);
            }
            pos += n;
        }
    }

    private static void preallocatePartial(Path partial, long totalBytes) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(partial.toFile(), "rw")) {
            raf.setLength(totalBytes);
        }
    }

    private AttemptResult transfer(HttpURLConnection connection, DownloadRequest request,
                                   DownloadPolicy policy, ProgressListener listener,
                                   CancellationHandle cancellation, Path partial, int attempt,
                                   long deadline, long offset, long total, boolean resumed) throws IOException {
        long bytes = offset;
        long completionLength = total >= 0 ? total : request.getExpectedLength();
        if (completionLength >= 0 && bytes > completionLength) {
            throw new PoisonedPartialException("Partial download has " + bytes
                    + " bytes; expected at most " + completionLength);
        }
        long startBytes = offset;
        long startNanos = clock.nanoTime();
        long lastEvent = startNanos;
        long lastTimeoutCheck = startNanos;
        long progressIntervalNanos = policy.getProgressInterval().toNanos();
        // Compute SHA-256 inline on fresh single-stream downloads (offset == 0) so we avoid
        // re-reading multi-GB payloads back from disk after writing them.
        MessageDigest inlineDigest = (offset == 0) ? newSha256Digest() : null;
        StandardOpenOption[] options = offset == 0
                ? new StandardOpenOption[] { StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING,
                                             StandardOpenOption.WRITE }
                : new StandardOpenOption[] { StandardOpenOption.CREATE, StandardOpenOption.APPEND,
                                             StandardOpenOption.WRITE };
        int currentReadTimeout = computeReadTimeoutMillis(policy, deadline, startNanos);
        connection.setReadTimeout(currentReadTimeout);
        try (InputStream input = connection.getInputStream();
             OutputStream output = new BufferedOutputStream(
                     Files.newOutputStream(partial, options), TRANSFER_BUFFER_SIZE)) {
            byte[] buffer = new byte[TRANSFER_BUFFER_SIZE];
            while (true) {
                checkCancelled(cancellation);
                // Do not turn a complete download into an idle timeout by waiting for a redundant
                // EOF read when the representation length is known and the CDN keeps keep-alive open.
                if (completionLength >= 0 && bytes == completionLength) {
                    break;
                }
                if (deadline != Long.MAX_VALUE) {
                    long nowCheck = clock.nanoTime();
                    if (nowCheck - lastTimeoutCheck >= Math.max(progressIntervalNanos, 250_000_000L)) {
                        int nextTimeout = computeReadTimeoutMillis(policy, deadline, nowCheck);
                        if (Math.abs(nextTimeout - currentReadTimeout) >= 1000) {
                            connection.setReadTimeout(nextTimeout);
                            currentReadTimeout = nextTimeout;
                        }
                        lastTimeoutCheck = nowCheck;
                    }
                }
                int count;
                try {
                    count = input.read(buffer);
                } catch (SocketTimeoutException timeout) {
                    throw new SocketTimeoutException("Read-idle or whole-attempt timeout");
                }
                if (count < 0) {
                    break;
                }
                if (bytes > request.getMaxBytes() - count) {
                    throw new PoisonedPartialException("Download exceeds maxBytes");
                }
                if (completionLength >= 0 && bytes > completionLength - count) {
                    throw new PoisonedPartialException("Response exceeds expected length "
                            + completionLength);
                }
                output.write(buffer, 0, count);
                if (inlineDigest != null && count > 0) {
                    inlineDigest.update(buffer, 0, count);
                }
                bytes += count;
                long now = clock.nanoTime();
                if (now - lastEvent >= progressIntervalNanos) {
                    double rate = rate(bytes - startBytes, now - startNanos);
                    emit(listener, progress(attempt, bytes, total, rate));
                    lastEvent = now;
                }
            }
        }
        long elapsed = clock.nanoTime() - startNanos;
        double finalRate = rate(bytes - startBytes, elapsed);
        if (total >= 0 && bytes != total) {
            throw new EOFException("Response ended at " + bytes + " bytes; expected " + total);
        }
        if (request.getExpectedLength() >= 0 && bytes != request.getExpectedLength()) {
            throw new EOFException("Download ended at " + bytes + " bytes; expected " + request.getExpectedLength());
        }
        String precomputedSha256 = inlineDigest != null ? toHex(inlineDigest.digest()) : null;
        return new AttemptResult(bytes, resumed, finalRate, precomputedSha256);
    }

    private void configure(HttpURLConnection connection, DownloadRequest request,
                           DownloadPolicy policy, boolean resume, long offset, long rangeEnd,
                           Metadata metadata, long deadline) throws IOException {
        connection.setInstanceFollowRedirects(false);
        connection.setRequestMethod("GET");
        connection.setUseCaches(false);
        for (Map.Entry<String, String> header : request.getHeaders().entrySet()) {
            connection.setRequestProperty(header.getKey(), header.getValue());
        }
        if (resume) {
            String rangeSpec = rangeEnd >= 0
                    ? "bytes=" + offset + "-" + rangeEnd
                    : "bytes=" + offset + "-";
            connection.setRequestProperty("Range", rangeSpec);
            String validator = metadata == null ? null : metadata.validator();
            if (validator != null) {
                connection.setRequestProperty("If-Range", validator);
            }
        }
        long remainingMillis = remainingMillis(deadline, clock.nanoTime());
        connection.setConnectTimeout(toTimeoutMillis(Math.min(millis(policy.getConnectTimeout()), remainingMillis)));
        connection.setReadTimeout(toTimeoutMillis(Math.min(millis(policy.getReadIdleTimeout()), remainingMillis)));
    }

    private int computeReadTimeoutMillis(DownloadPolicy policy, long deadline, long nowNanos)
            throws SocketTimeoutException {
        long remaining = remainingMillis(deadline, nowNanos);
        if (remaining <= 0) {
            throw new SocketTimeoutException("Whole-attempt timeout");
        }
        return toTimeoutMillis(Math.min(millis(policy.getReadIdleTimeout()), remaining));
    }

    private static void validateResumeResponse(HttpURLConnection connection, long offset, long expectedEnd,
                                               Metadata metadata, DownloadRequest request) throws IOException {
        if (connection.getResponseCode() != HttpURLConnection.HTTP_PARTIAL) {
            throw new StalePartialException("Range resume did not return HTTP 206");
        }
        ContentRange range;
        try {
            range = parseContentRange(connection.getHeaderField("Content-Range"));
        } catch (PoisonedPartialException invalidRange) {
            throw new StalePartialException(invalidRange.getMessage(), invalidRange);
        }
        if (range.start != offset) {
            throw new StalePartialException("Content-Range starts at " + range.start + ", expected " + offset);
        }
        if (expectedEnd >= 0 && range.end != expectedEnd) {
            throw new StalePartialException("Content-Range ends at " + range.end + ", expected " + expectedEnd);
        }
        if (range.total >= 0 && metadata.totalBytes >= 0 && range.total != metadata.totalBytes) {
            throw new StalePartialException("Resumed representation length changed");
        }
        if (request.getExpectedLength() >= 0 && range.total >= 0 && range.total != request.getExpectedLength()) {
            throw new StalePartialException("Resumed representation has unexpected length");
        }
        String etag = strongEtag(connection.getHeaderField("ETag"));
        String modified = trim(connection.getHeaderField("Last-Modified"));
        if (metadata.etag != null && etag != null && !metadata.etag.equals(etag)) {
            throw new StalePartialException("Resumed representation ETag changed");
        }
        if (metadata.etag == null && metadata.lastModified != null && modified != null
                && !metadata.lastModified.equals(modified)) {
            throw new StalePartialException("Resumed representation Last-Modified changed");
        }
    }

    private static void validateRangeFromZero(HttpURLConnection connection,
                                              DownloadRequest request) throws IOException {
        ContentRange range = parseContentRange(connection.getHeaderField("Content-Range"));
        if (range.start != 0) {
            throw new PoisonedPartialException("Unexpected partial response starts at " + range.start);
        }
        if (request.getExpectedLength() >= 0 && range.total >= 0 && range.total != request.getExpectedLength()) {
            throw new PoisonedPartialException("Response has unexpected total length");
        }
    }

    private static ResponseInfo responseInfo(HttpURLConnection connection, DownloadRequest request,
                                             Metadata old, long offset, boolean resumed) throws IOException {
        long contentLength = connection.getContentLengthLong();
        long total;
        if (connection.getResponseCode() == HttpURLConnection.HTTP_PARTIAL) {
            ContentRange range = parseContentRange(connection.getHeaderField("Content-Range"));
            total = range.total >= 0 ? range.total : safeAdd(offset, contentLength);
        } else {
            total = contentLength;
        }
        if (total < 0 && resumed && old != null) {
            total = old.totalBytes;
        }
        if (total > request.getMaxBytes()) {
            throw new PoisonedPartialException("Response exceeds maxBytes");
        }
        if (request.getExpectedLength() >= 0 && total >= 0 && total != request.getExpectedLength()) {
            throw new PoisonedPartialException("Response length " + total
                    + " does not match expected length " + request.getExpectedLength());
        }
        boolean acceptsByteRanges = supportsByteRanges(connection.getHeaderField("Accept-Ranges"));
        return new ResponseInfo(total, trim(connection.getHeaderField("ETag")),
                trim(connection.getHeaderField("Last-Modified")), acceptsByteRanges);
    }

    private static boolean supportsByteRanges(String acceptRangesHeader) {
        if (acceptRangesHeader == null) {
            return false;
        }
        for (String token : acceptRangesHeader.split(",")) {
            if ("bytes".equalsIgnoreCase(token.trim())) {
                return true;
            }
        }
        return false;
    }

    private static void prepareLocalState(DownloadRequest request, Path partial,
                                          Path metadataPath) throws IOException {
        boolean partialExists = Files.exists(partial);
        boolean metadataExists = Files.exists(metadataPath);
        if (partialExists != metadataExists) {
            discardPartial(partial, metadataPath);
            return;
        }
        if (!partialExists) {
            return;
        }
        Metadata metadata;
        try {
            metadata = readMetadata(metadataPath);
        } catch (IOException invalid) {
            discardPartial(partial, metadataPath);
            return;
        }
        long bytes = Files.size(partial);
        boolean valid = metadata != null
                && request.getUri().toASCIIString().equals(metadata.uri)
                && metadata.validator() != null
                && bytes <= request.getMaxBytes()
                && Objects.equals(request.getExpectedSha256(), metadata.expectedSha256)
                && (request.getExpectedLength() < 0 || bytes <= request.getExpectedLength())
                && (metadata.totalBytes < 0 || bytes <= metadata.totalBytes)
                && (request.getExpectedLength() < 0 || metadata.totalBytes < 0
                    || request.getExpectedLength() == metadata.totalBytes);
        if (valid && metadata.isParallel()) {
            valid = metadata.totalBytes > 0
                    && bytes == metadata.totalBytes
                    && metadata.chunkSize > 0
                    && metadata.chunkCount > 1
                    && metadata.chunkCount == computeChunkCount(metadata.totalBytes, metadata.chunkSize)
                    && metadata.completedChunks != null
                    && metadata.completedChunks.length == bitsetLength(metadata.chunkCount);
        }
        if (!valid) {
            discardPartial(partial, metadataPath);
        }
    }

    private String validateCompleted(DownloadRequest request, DownloadPolicy policy,
                                     ProgressListener listener, int attempt, Path partial,
                                     AttemptResult completedTransfer, CancellationHandle cancellation,
                                     String message) throws IOException {
        long actual = Files.size(partial);
        long total = completedTransfer.totalBytes;
        if (actual != total) {
            throw new PoisonedPartialException("Verification failed: actual file length " + actual
                    + " does not match transferred length " + total);
        }
        if (actual > request.getMaxBytes()) {
            throw new PoisonedPartialException("Verification failed: actual file length " + actual
                    + " exceeds maxBytes " + request.getMaxBytes());
        }
        if (request.getExpectedLength() >= 0 && actual != request.getExpectedLength()) {
            throw new PoisonedPartialException("Verification failed: actual file length " + actual
                    + " does not match expected length " + request.getExpectedLength());
        }
        String digest;
        if (completedTransfer.precomputedSha256 != null) {
            emit(listener, verificationProgress(attempt, actual, actual, 0,
                    "SHA-256 calculated inline; comparing verification result"));
            digest = completedTransfer.precomputedSha256;
        } else {
            digest = sha256(partial, actual, policy, listener, attempt, cancellation, message);
        }
        if (request.getExpectedSha256() != null && !request.getExpectedSha256().equals(digest)) {
            throw new PoisonedPartialException("Verification failed: SHA-256 mismatch for " + actual
                    + " bytes (expected " + request.getExpectedSha256() + ", actual " + digest + ")");
        }
        emit(listener, verificationProgress(attempt, actual, actual, 0,
                request.getExpectedSha256() == null
                        ? "length verified; SHA-256 calculated"
                        : "length and SHA-256 verified against expected values"));
        return digest;
    }

    private DownloadResult verifyAndPublish(DownloadRequest request, DownloadPolicy policy,
                                            ProgressListener listener, CancellationHandle cancellation,
                                            Path partial, Path metadataPath, Path destination,
                                            AttemptResult completedTransfer, int attempt,
                                            boolean everResumed, String verificationMessage) throws IOException {
        String digest;
        try {
            digest = validateCompleted(request, policy, listener, attempt, partial,
                    completedTransfer, cancellation, verificationMessage);
        } catch (PoisonedPartialException poisoned) {
            discardPartial(partial, metadataPath);
            throw poisoned;
        }
        checkCancelled(cancellation);
        publish(partial, destination);
        String completionMessage = cleanupPublishedMetadata(metadataPath);
        emit(listener, new ProgressEvent(EventType.COMPLETE, attempt, completedTransfer.totalBytes,
                completedTransfer.totalBytes, completedTransfer.rate, 0, 0, completionMessage));
        return new DownloadResult(destination, completedTransfer.totalBytes, digest, attempt, everResumed);
    }

    private static String cleanupPublishedMetadata(Path metadataPath) {
        try {
            Files.deleteIfExists(metadataPath);
            return "download complete";
        } catch (IOException failure) {
            String detail = failure.getMessage();
            return "download complete; resume metadata cleanup deferred"
                    + (detail == null || detail.isEmpty() ? "" : ": " + detail);
        }
    }

    private static void publish(Path partial, Path destination) throws IOException {
        try {
            Files.move(partial, destination);
        } catch (FileAlreadyExistsException exists) {
            throw new NonRetryableDownloadException(
                    "Destination appeared before verified artifact publication", exists);
        } catch (UnsupportedOperationException unsupported) {
            throw new NonRetryableDownloadException(
                    "Destination filesystem cannot publish the verified artifact", unsupported);
        } catch (IOException failure) {
            String detail = failure.getMessage();
            throw new NonRetryableDownloadException(
                    "Could not publish the verified artifact into storage"
                            + (detail == null || detail.isEmpty() ? "" : ": " + detail),
                    failure);
        }
    }

    private void backoff(DownloadPolicy policy, ProgressListener listener,
                         CancellationHandle cancellation, int attempt,
                         long retryAfterMillis, String reason,
                         long savedBytes, long totalBytes) throws IOException {
        long exponential = saturatedShift(millis(policy.getInitialBackoff()), attempt - 1);
        long bounded = Math.min(exponential, millis(policy.getMaxBackoff()));
        long selected = retryAfterMillis >= 0 ? retryAfterMillis : bounded;
        long delay = Math.max(0, Math.min(jitter.apply(selected, attempt),
                retryAfterMillis >= 0 ? millis(policy.getMaxRetryAfter()) : millis(policy.getMaxBackoff())));
        emit(listener, new ProgressEvent(EventType.RETRY, attempt, savedBytes, totalBytes, 0, -1,
                delay, reason == null ? "retry" : reason));
        try {
            sleeper.sleep(delay, cancellation);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted during retry backoff", interrupted);
        }
        checkCancelled(cancellation);
    }

    private static void interruptibleSleep(long millis, CancellationHandle cancellation)
            throws InterruptedException {
        long deadline = System.nanoTime() + Duration.ofMillis(millis).toNanos();
        synchronized (cancellation.backoffMonitor) {
            while (!cancellation.isCancelled()) {
                long remaining = deadline - System.nanoTime();
                if (remaining <= 0) {
                    return;
                }
                long waitMillis = Math.max(1, Math.min(millis, remaining / 1_000_000L));
                cancellation.backoffMonitor.wait(waitMillis);
            }
        }
    }

    private long retryAfterMillis(HttpURLConnection connection) {
        String value = trim(connection.getHeaderField("Retry-After"));
        if (value == null) {
            return -1;
        }
        try {
            long seconds = Long.parseLong(value);
            return seconds < 0 ? -1 : saturatedMultiply(seconds, 1000);
        } catch (NumberFormatException ignored) {
            try {
                long target = ZonedDateTime.parse(value, DateTimeFormatter.RFC_1123_DATE_TIME)
                        .toInstant().toEpochMilli();
                return Math.max(0, target - clock.currentTimeMillis());
            } catch (DateTimeParseException invalid) {
                return -1;
            }
        }
    }

    private static Metadata readMetadata(Path path) throws IOException {
        if (!Files.exists(path)) {
            return null;
        }
        Properties properties = new Properties();
        try (InputStream input = Files.newInputStream(path)) {
            properties.load(input);
        }
        if (!META_VERSION.equals(properties.getProperty("version"))) {
            throw new IOException("Unsupported partial metadata version");
        }
        String uri = properties.getProperty("uri", properties.getProperty("identity"));
        if (uri == null) {
            throw new IOException("Partial metadata omitted URI");
        }
        long total;
        try {
            String encodedTotal = properties.getProperty(
                    "totalBytes", properties.getProperty("expectedBytes", "-1"));
            total = encodedTotal == null || encodedTotal.isEmpty() ? -1 : Long.parseLong(encodedTotal);
        } catch (NumberFormatException invalid) {
            throw new IOException("Invalid partial metadata length", invalid);
        }
        String etag = emptyToNull(properties.getProperty("etag"));
        String lastModified = emptyToNull(properties.getProperty("lastModified"));
        if (etag == null && lastModified == null) {
            String validator = emptyToNull(properties.getProperty("validator"));
            String validatorKind = emptyToNull(properties.getProperty("validatorKind"));
            if ("etag".equals(validatorKind)) etag = validator;
            else if ("last-modified".equals(validatorKind)) lastModified = validator;
        }
        String expectedSha256 = emptyToNull(properties.getProperty("expectedSha256"));
        String mode = emptyToNull(properties.getProperty("mode"));
        if (MODE_PARALLEL.equals(mode)) {
            try {
                long chunkSize = Long.parseLong(properties.getProperty("chunkSize", "0"));
                int chunkCount = Integer.parseInt(properties.getProperty("chunkCount", "0"));
                String hexBits = properties.getProperty("completedChunks", "");
                byte[] completed = fromHex(hexBits);
                return Metadata.parallel(uri, etag, lastModified, total, expectedSha256,
                        chunkSize, chunkCount, completed);
            } catch (IllegalArgumentException invalid) {
                throw new IOException("Invalid parallel partial metadata", invalid);
            }
        }
        return Metadata.single(uri, etag, lastModified, total, expectedSha256);
    }

    private static void writeMetadata(Path path, Metadata metadata) throws IOException {
        Path temporary = sibling(path, ".tmp");
        StringBuilder value = new StringBuilder();
        appendProperty(value, "version", META_VERSION);
        appendProperty(value, "uri", metadata.uri);
        appendProperty(value, "etag", metadata.etag == null ? "" : metadata.etag);
        appendProperty(value, "lastModified", metadata.lastModified == null ? "" : metadata.lastModified);
        appendProperty(value, "totalBytes", Long.toString(metadata.totalBytes));
        appendProperty(value, "expectedSha256",
                metadata.expectedSha256 == null ? "" : metadata.expectedSha256);
        if (metadata.isParallel()) {
            appendProperty(value, "mode", MODE_PARALLEL);
            appendProperty(value, "chunkSize", Long.toString(metadata.chunkSize));
            appendProperty(value, "chunkCount", Integer.toString(metadata.chunkCount));
            appendProperty(value, "completedChunks", toHex(metadata.completedChunks));
        }
        Files.write(temporary, value.toString().getBytes(StandardCharsets.ISO_8859_1),
                StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING,
                StandardOpenOption.WRITE);
        try {
            Files.move(temporary, path, StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING);
        } catch (AtomicMoveNotSupportedException unsupported) {
            Files.move(temporary, path, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static void appendProperty(StringBuilder output, String key, String value) {
        output.append(key).append('=');
        for (int i = 0; i < value.length(); i++) {
            char character = value.charAt(i);
            if (character == '\\' || character == '\n' || character == '\r') {
                output.append('\\');
                if (character == '\n') output.append('n');
                else if (character == '\r') output.append('r');
                else output.append('\\');
            } else {
                output.append(character);
            }
        }
        output.append('\n');
    }

    private static ContentRange parseContentRange(String value) throws IOException {
        if (value == null || !value.startsWith("bytes ")) {
            throw new PoisonedPartialException("Missing or invalid Content-Range");
        }
        int dash = value.indexOf('-', 6);
        int slash = value.indexOf('/', dash + 1);
        if (dash < 0 || slash < 0) {
            throw new PoisonedPartialException("Invalid Content-Range");
        }
        try {
            long start = Long.parseLong(value.substring(6, dash));
            long end = Long.parseLong(value.substring(dash + 1, slash));
            long total = "*".equals(value.substring(slash + 1))
                    ? -1 : Long.parseLong(value.substring(slash + 1));
            if (start < 0 || end < start || (total >= 0 && end >= total)) {
                throw new NumberFormatException();
            }
            return new ContentRange(start, end, total);
        } catch (NumberFormatException invalid) {
            throw new PoisonedPartialException("Invalid Content-Range");
        }
    }

    private static void defaultUriPolicy(URI uri, URI previous, int redirects) throws IOException {
        String scheme = uri.getScheme();
        if (!("https".equalsIgnoreCase(scheme) || "http".equalsIgnoreCase(scheme))
                || uri.getHost() == null || uri.getUserInfo() != null || uri.getFragment() != null) {
            throw new IOException("URI policy rejected " + uri);
        }
        if (previous != null && "https".equalsIgnoreCase(previous.getScheme())
                && !"https".equalsIgnoreCase(scheme)) {
            throw new IOException("URI policy rejected HTTPS downgrade");
        }
    }

    private static boolean isTransient(IOException failure) {
        // Automatic retries are only for transport failures before a complete response exists.
        // Local file, metadata, verification, and publication failures must surface directly.
        if (failure instanceof EOFException
                || failure instanceof SocketTimeoutException
                || failure instanceof SocketException
                || failure instanceof UnknownHostException) {
            return true;
        }
        // Mid-stream TLS resets / unexpected EOFs are transient transport faults; certificate
        // handshake failures must fail fast.
        return failure instanceof SSLException && !(failure instanceof SSLHandshakeException);
    }

    private static boolean isRetryableStatus(int status) {
        return status == 408 || status == 425 || status == 429 || status == 500
                || status == 502 || status == 503 || status == 504;
    }

    private static boolean isRedirect(int status) {
        return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
    }

    private static ProgressEvent progress(int attempt, long bytes, long total, double rate) {
        long eta = total >= bytes && rate > 0
                ? (long) (((total - bytes) / rate) * 1000.0) : -1;
        return new ProgressEvent(EventType.PROGRESS, attempt, bytes, total, rate, eta, 0, "progress");
    }

    private static void emit(ProgressListener listener, ProgressEvent event) {
        listener.onProgress(event);
    }

    private static MessageDigest newSha256Digest() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException("SHA-256 is unavailable", impossible);
        }
    }

    private String sha256(Path path, long totalBytes, DownloadPolicy policy,
                          ProgressListener listener, int attempt,
                          CancellationHandle cancellation, String message) throws IOException {
        MessageDigest digest = newSha256Digest();
        long verifiedBytes = 0;
        long startNanos = clock.nanoTime();
        long lastEvent = startNanos;
        long progressIntervalNanos = policy.getProgressInterval().toNanos();
        emit(listener, verificationProgress(attempt, 0, totalBytes, 0, message));
        try (InputStream input = Files.newInputStream(path)) {
            byte[] buffer = new byte[VERIFY_BUFFER_SIZE];
            int count;
            while ((count = input.read(buffer)) >= 0) {
                checkCancelled(cancellation);
                if (count > 0) {
                    digest.update(buffer, 0, count);
                    verifiedBytes += count;
                }
                long now = clock.nanoTime();
                if (now - lastEvent >= progressIntervalNanos) {
                    emit(listener, verificationProgress(
                            attempt, verifiedBytes, totalBytes,
                            rate(verifiedBytes, now - startNanos), message));
                    lastEvent = now;
                }
            }
        }
        checkCancelled(cancellation);
        if (verifiedBytes != totalBytes) {
            throw new PoisonedPartialException("Verification failed: file length changed while SHA-256 "
                    + "was calculated (expected to verify " + totalBytes + " bytes, verified "
                    + verifiedBytes + " bytes)");
        }
        long completedNanos = clock.nanoTime();
        emit(listener, verificationProgress(
                attempt, verifiedBytes, totalBytes,
                rate(verifiedBytes, completedNanos - startNanos),
                "SHA-256 calculated; comparing verification result"));
        return toHex(digest.digest());
    }

    private static String toHex(byte[] bytes) {
        char[] out = new char[bytes.length * 2];
        for (int i = 0; i < bytes.length; i++) {
            int v = bytes[i] & 0xff;
            out[i * 2] = HEX_DIGITS[v >>> 4];
            out[i * 2 + 1] = HEX_DIGITS[v & 0x0f];
        }
        return new String(out);
    }

    private static byte[] fromHex(String hex) {
        if (hex == null || (hex.length() & 1) != 0) {
            throw new IllegalArgumentException("Invalid hex string");
        }
        int len = hex.length() / 2;
        byte[] out = new byte[len];
        for (int i = 0; i < len; i++) {
            int hi = Character.digit(hex.charAt(i * 2), 16);
            int lo = Character.digit(hex.charAt(i * 2 + 1), 16);
            if (hi < 0 || lo < 0) {
                throw new IllegalArgumentException("Invalid hex digit");
            }
            out[i] = (byte) ((hi << 4) | lo);
        }
        return out;
    }

    private static long chooseChunkSize(long totalBytes, long requestedChunkBytes) {
        long chunkSize = Math.max(1L, requestedChunkBytes);
        long minChunkForCap = (totalBytes + MAX_PARALLEL_CHUNKS - 1) / MAX_PARALLEL_CHUNKS;
        return Math.max(chunkSize, minChunkForCap);
    }

    private static int computeChunkCount(long totalBytes, long chunkSize) {
        return (int) ((totalBytes + chunkSize - 1) / chunkSize);
    }

    private static int bitsetLength(int chunkCount) {
        return (chunkCount + 7) / 8;
    }

    private static boolean isBitSet(byte[] bits, int index) {
        return (bits[index >>> 3] & (1 << (index & 7))) != 0;
    }

    private static void setBit(byte[] bits, int index) {
        bits[index >>> 3] |= (byte) (1 << (index & 7));
    }

    private static long progressBytes(Path partial, Metadata metadata) throws IOException {
        if (metadata != null && metadata.isParallel()) {
            return metadata.completedBytes();
        }
        return size(partial);
    }

    private static ProgressEvent verificationProgress(int attempt, long verifiedBytes,
                                                      long totalBytes, double rate,
                                                      String message) {
        long eta = totalBytes >= verifiedBytes && rate > 0
                ? (long) (((totalBytes - verifiedBytes) / rate) * 1000.0) : -1;
        return new ProgressEvent(EventType.VERIFY, attempt, verifiedBytes, totalBytes,
                rate, eta, 0, message);
    }

    private static String normalizeSha256(String value) {
        if (value == null || value.trim().isEmpty()) return null;
        String normalized = value.trim().toLowerCase(Locale.ROOT);
        if (!normalized.matches("[0-9a-f]{64}")) {
            throw new IllegalArgumentException("expectedSha256 must contain 64 hexadecimal characters");
        }
        return normalized;
    }

    private static String requireHeader(String value, String label) {
        if (value == null || value.isEmpty() || value.indexOf('\r') >= 0 || value.indexOf('\n') >= 0) {
            throw new IllegalArgumentException(label + " must be non-empty and single-line");
        }
        return value;
    }

    private static Duration positive(Duration value, String name) {
        Objects.requireNonNull(value, name);
        if (value.isZero() || value.isNegative()) throw new IllegalArgumentException(name + " must be positive");
        return value;
    }

    private static int positive(int value, String name) {
        if (value <= 0) throw new IllegalArgumentException(name + " must be positive");
        return value;
    }

    private static long positiveLong(long value, String name) {
        if (value <= 0) throw new IllegalArgumentException(name + " must be positive");
        return value;
    }

    private static Duration nonNegative(Duration value, String name) {
        Objects.requireNonNull(value, name);
        if (value.isNegative()) throw new IllegalArgumentException(name + " must be non-negative");
        return value;
    }

    private static long deadline(long now, Duration timeout) {
        if (timeout.isZero()) return Long.MAX_VALUE;
        long nanos = timeout.toNanos();
        return Long.MAX_VALUE - now < nanos ? Long.MAX_VALUE : now + nanos;
    }

    private void ensureTimeRemaining(long deadline, String message) throws SocketTimeoutException {
        if (remainingMillis(deadline, clock.nanoTime()) <= 0) {
            throw new SocketTimeoutException(message);
        }
    }

    private static long remainingMillis(long deadline, long now) {
        if (deadline == Long.MAX_VALUE) return Long.MAX_VALUE;
        long remainingNanos = deadline - now;
        if (remainingNanos <= 0) return 0;
        return Math.max(1L, (remainingNanos + 999_999L) / 1_000_000L);
    }

    private static long millis(Duration duration) { return duration.toMillis(); }

    private static int toTimeoutMillis(long millis) {
        if (millis <= 0) return 1;
        return millis > Integer.MAX_VALUE ? Integer.MAX_VALUE : (int) millis;
    }

    private static double rate(long bytes, long nanos) {
        return nanos <= 0 ? 0 : bytes * 1_000_000_000.0 / nanos;
    }

    private static long safeAdd(long left, long right) throws IOException {
        if (right < 0) return -1;
        if (Long.MAX_VALUE - left < right) throw new IOException("Response length overflow");
        return left + right;
    }

    private static long saturatedShift(long value, int shifts) {
        long result = value;
        for (int i = 0; i < shifts; i++) {
            if (result > Long.MAX_VALUE / 2) return Long.MAX_VALUE;
            result *= 2;
        }
        return result;
    }

    private static long saturatedMultiply(long left, long right) {
        return left > Long.MAX_VALUE / right ? Long.MAX_VALUE : left * right;
    }

    private static long size(Path path) throws IOException { return Files.exists(path) ? Files.size(path) : 0; }
    private static Path sibling(Path path, String suffix) { return path.resolveSibling(path.getFileName() + suffix); }
    private static String trim(String value) { return value == null || value.trim().isEmpty() ? null : value.trim(); }
    private static String emptyToNull(String value) { return value == null || value.isEmpty() ? null : value; }

    private static String strongEtag(String value) {
        String etag = trim(value);
        return etag != null && !etag.regionMatches(true, 0, "W/", 0, 2) ? etag : null;
    }

    private static long knownTotal(DownloadRequest request, Metadata metadata) {
        if (request.getExpectedLength() >= 0) return request.getExpectedLength();
        return metadata == null ? -1 : metadata.totalBytes;
    }

    private static void discardPartial(Path partial, Path metadata) throws IOException {
        Files.deleteIfExists(partial);
        Files.deleteIfExists(metadata);
    }

    private static void checkCancelled(CancellationHandle cancellation) throws DownloadCancelledException {
        if (cancellation.isCancelled()) throw new DownloadCancelledException();
    }

    private static final class Metadata {
        private final String uri;
        private final String etag;
        private final String lastModified;
        private final long totalBytes;
        private final String expectedSha256;
        private final boolean parallel;
        private final long chunkSize;
        private final int chunkCount;
        private final byte[] completedChunks;

        private Metadata(String uri, String etag, String lastModified, long totalBytes,
                         String expectedSha256, boolean parallel, long chunkSize,
                         int chunkCount, byte[] completedChunks) {
            this.uri = uri;
            this.etag = strongEtag(etag);
            this.lastModified = lastModified;
            this.totalBytes = totalBytes;
            this.expectedSha256 = expectedSha256;
            this.parallel = parallel;
            this.chunkSize = chunkSize;
            this.chunkCount = chunkCount;
            this.completedChunks = completedChunks;
        }

        private static Metadata single(String uri, String etag, String lastModified,
                                       long totalBytes, String expectedSha256) {
            return new Metadata(uri, etag, lastModified, totalBytes, expectedSha256,
                    false, 0, 0, null);
        }

        private static Metadata parallel(String uri, String etag, String lastModified,
                                         long totalBytes, String expectedSha256,
                                         long chunkSize, int chunkCount, byte[] completedChunks) {
            return new Metadata(uri, etag, lastModified, totalBytes, expectedSha256,
                    true, chunkSize, chunkCount, completedChunks);
        }

        private String validator() { return etag != null ? etag : lastModified; }
        private boolean isParallel() { return parallel; }

        private int completedChunkCount() {
            if (!parallel || completedChunks == null) return 0;
            int count = 0;
            for (int i = 0; i < chunkCount; i++) {
                if (isBitSet(completedChunks, i)) count++;
            }
            return count;
        }

        private boolean isParallelComplete() {
            return parallel && chunkCount > 0 && completedChunkCount() == chunkCount;
        }

        private long completedBytes() {
            if (!parallel || completedChunks == null || chunkCount <= 0) return 0;
            long bytes = 0;
            for (int i = 0; i < chunkCount; i++) {
                if (isBitSet(completedChunks, i)) {
                    long start = i * chunkSize;
                    long end = Math.min(totalBytes - 1, start + chunkSize - 1);
                    bytes += (end - start + 1);
                }
            }
            return bytes;
        }
    }

    private static final class ContentRange {
        private final long start;
        private final long end;
        private final long total;
        private ContentRange(long start, long end, long total) { this.start = start; this.end = end; this.total = total; }
    }

    private static final class ResponseInfo {
        private final long totalBytes;
        private final String etag;
        private final String lastModified;
        private final boolean acceptsByteRanges;
        private ResponseInfo(long totalBytes, String etag, String lastModified, boolean acceptsByteRanges) {
            this.totalBytes = totalBytes;
            this.etag = etag;
            this.lastModified = lastModified;
            this.acceptsByteRanges = acceptsByteRanges;
        }
    }

    private static final class AttemptResult {
        private final long totalBytes;
        private final boolean resumed;
        private final double rate;
        private final String precomputedSha256;
        private AttemptResult(long totalBytes, boolean resumed, double rate, String precomputedSha256) {
            this.totalBytes = totalBytes;
            this.resumed = resumed;
            this.rate = rate;
            this.precomputedSha256 = precomputedSha256;
        }
    }

    private static final class ExpiredRedirectUriException extends IOException {
        private final HttpStatusException cause;
        private ExpiredRedirectUriException(HttpStatusException cause) {
            super(cause.getMessage(), cause);
            this.cause = cause;
        }
    }

    private static class ParallelFallbackException extends IOException {
        private ParallelFallbackException(String message) { super(message); }
    }

    private static class PoisonedPartialException extends IOException {
        private PoisonedPartialException(String message) { super(message); }
    }

    private static class StalePartialException extends IOException {
        private StalePartialException(String message) { super(message); }
        private StalePartialException(String message, Throwable cause) { super(message, cause); }
    }

    private static class NonRetryableDownloadException extends IOException {
        private NonRetryableDownloadException(String message, Throwable cause) { super(message, cause); }
    }
}
