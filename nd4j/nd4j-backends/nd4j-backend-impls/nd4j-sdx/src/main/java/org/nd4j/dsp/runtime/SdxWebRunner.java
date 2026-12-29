/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.dsp.runtime;

import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Comparator;
import java.util.Enumeration;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.Executors;
import java.util.stream.Stream;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;
import java.util.zip.ZipOutputStream;

/**
 * Self-contained browser WebGPU + WebAssembly runner for SDX {@code .sdz} models.
 *
 * <p>Requires zero external installs: the compiled {@code sdx_web_runtime_bg.wasm}
 * (including in-browser Naga SPIR-V &rarr; WGSL translation), JS loader, and HTML UI
 * are bundled directly as classpath resources under {@code org/nd4j/dsp/runtime/web/}.
 * Any model exported via {@link SdxRuntime.SdxContext#exportWebPlan(String)} or
 * pre-packaged as a WebGPU {@code .sdz} can be packaged and served locally over HTTP
 * using only the JDK's built-in {@link HttpServer}.</p>
 */
public final class SdxWebRunner implements AutoCloseable {

    public static final String RESOURCE_ROOT = "/org/nd4j/dsp/runtime/web/";

    private static final Map<String, AssetSpec> STATIC_ROUTES = new LinkedHashMap<>();
    static {
        STATIC_ROUTES.put("/", new AssetSpec("index.html", "text/html; charset=utf-8"));
        STATIC_ROUTES.put("/index.html", new AssetSpec("index.html", "text/html; charset=utf-8"));
        STATIC_ROUTES.put("/sdx-web-host.js", new AssetSpec("sdx-web-host.js", "application/javascript; charset=utf-8"));
        STATIC_ROUTES.put("/pkg/sdx_web_runtime.js", new AssetSpec("pkg/sdx_web_runtime.js", "application/javascript; charset=utf-8"));
        STATIC_ROUTES.put("/pkg/sdx_web_runtime_bg.wasm", new AssetSpec("pkg/sdx_web_runtime_bg.wasm", "application/wasm"));
    }

    private final HttpServer server;
    private final String host;
    private final int port;
    private final Path modelSdz;
    private final Path tempOwnedDir;
    private final Path assetsDirOverride;

    private SdxWebRunner(
            HttpServer server,
            String host,
            int port,
            Path modelSdz,
            Path tempOwnedDir,
            Path assetsDirOverride) {
        this.server = server;
        this.host = host;
        this.port = port;
        this.modelSdz = modelSdz;
        this.tempOwnedDir = tempOwnedDir;
        this.assetsDirOverride = assetsDirOverride;
    }

    /**
     * Package a raw {@link SdxRuntime.SdxContext#exportWebPlan} directory (and optional source
     * {@code .sdz} containing {@code .sdnb} weight shards) into a single browser-ready {@code .sdz}.
     *
     * <p>All entries are written {@link ZipEntry#STORED} (uncompressed) so {@code .sdnb} weight
     * ranges remain directly seekable/streamable without extra decompression memory. Raw
     * {@code .spv} shaders are compiled to validated WGSL on the fly by the bundled browser WASM.</p>
     */
    public static Path packageWebSdz(Path exportDir, Path sourceSdz, Path outputSdz)
            throws IOException {
        Objects.requireNonNull(exportDir, "exportDir");
        Objects.requireNonNull(outputSdz, "outputSdz");
        Path planFile = exportDir.resolve("plan.bin");
        if (!Files.isRegularFile(planFile)) {
            throw new IOException("Export directory does not contain plan.bin: " + exportDir);
        }
        if (outputSdz.getParent() != null) {
            Files.createDirectories(outputSdz.getParent());
        }

        Set<String> writtenEntries = new HashSet<>();
        try (ZipOutputStream zos = new ZipOutputStream(Files.newOutputStream(outputSdz))) {
            zos.setMethod(ZipOutputStream.STORED);

            // Preserve all .sdnb weight shards from the source .sdz as STORED entries.
            if (sourceSdz != null && Files.isRegularFile(sourceSdz)) {
                try (ZipFile zf = new ZipFile(sourceSdz.toFile())) {
                    Enumeration<? extends ZipEntry> entries = zf.entries();
                    while (entries.hasMoreElements()) {
                        ZipEntry srcEntry = entries.nextElement();
                        if (srcEntry.isDirectory()) {
                            continue;
                        }
                        String name = srcEntry.getName();
                        if (name.endsWith(".sdnb") && writtenEntries.add(name)) {
                            writeStoredFromZip(zos, zf, srcEntry, name);
                        }
                    }
                }
            }

            // Copy all exported web artifacts (plan.bin, artifacts/webgpu/*.spv, *.wgsl, *.wasm, manifest.json).
            try (Stream<Path> walk = Files.walk(exportDir)) {
                walk.filter(Files::isRegularFile)
                        .sorted()
                        .forEach(file -> {
                            String rel = exportDir.relativize(file).toString().replace('\\', '/');
                            if (writtenEntries.add(rel)) {
                                try {
                                    writeStoredFile(zos, file, rel);
                                } catch (IOException e) {
                                    throw new UncheckedIoWrapper(e);
                                }
                            }
                        });
            } catch (UncheckedIoWrapper wrapped) {
                throw wrapped.cause;
            }

            if (writtenEntries.add("manifest.json")) {
                byte[] manifest = ("{\n  \"target\": \"web-wasm-webgpu\",\n  \"plan\": \"plan.bin\"\n}\n")
                        .getBytes(StandardCharsets.UTF_8);
                writeStoredBytes(zos, "manifest.json", manifest);
            }
        }
        return outputSdz;
    }

    /** Serve a pre-packaged or raw-exported WebGPU {@code .sdz} model on localhost. */
    public static SdxWebRunner serve(Path modelSdz, int port) throws IOException {
        return serve(modelSdz, "127.0.0.1", port, resolveAssetsDirOverride(null), null);
    }

    /** Serve a WebGPU {@code .sdz} model on the requested host and port. */
    public static SdxWebRunner serve(
            Path modelSdz, String host, int port, Path assetsDirOverride) throws IOException {
        return serve(modelSdz, host, port, resolveAssetsDirOverride(assetsDirOverride), null);
    }

    /** Package a raw {@code sdxExportWebPlan} directory + optional source {@code .sdz} and serve it. */
    public static SdxWebRunner serveExport(Path exportDir, Path sourceSdz, int port)
            throws IOException {
        Path tempDir = Files.createTempDirectory("sdx-web-runner-");
        Path packaged = packageWebSdz(exportDir, sourceSdz, tempDir.resolve("model-web.sdz"));
        return serve(packaged, "127.0.0.1", port, resolveAssetsDirOverride(null), tempDir);
    }

    /**
     * Export a live, shaped {@link SdxRuntime.SdxContext}, package it with its source
     * {@code .sdz} weights, and immediately start the self-contained browser runner.
     */
    public static SdxWebRunner serveContext(
            SdxRuntime.SdxContext context,
            Path sourceSdz,
            int port,
            boolean allowF16,
            boolean allowSubgroups) throws IOException {
        Objects.requireNonNull(context, "context");
        Path tempDir = Files.createTempDirectory("sdx-web-runner-");
        Path exportDir = tempDir.resolve("export");
        Files.createDirectories(exportDir);
        context.exportWebPlan(exportDir.toString(), allowF16, allowSubgroups);
        Path packaged = packageWebSdz(exportDir, sourceSdz, tempDir.resolve("model-web.sdz"));
        return serve(packaged, "127.0.0.1", port, resolveAssetsDirOverride(null), tempDir);
    }

    public static SdxWebRunner serveContext(
            SdxRuntime.SdxContext context, Path sourceSdz, int port) throws IOException {
        return serveContext(context, sourceSdz, port, false, false);
    }

    private static SdxWebRunner serve(
            Path modelSdz,
            String host,
            int port,
            Path assetsDirOverride,
            Path tempOwnedDir) throws IOException {
        Objects.requireNonNull(modelSdz, "modelSdz");
        if (!Files.isRegularFile(modelSdz)) {
            throw new IOException("Model .sdz not found: " + modelSdz);
        }
        String bindHost = (host == null || host.isEmpty()) ? "127.0.0.1" : host;
        HttpServer server = HttpServer.create(new InetSocketAddress(bindHost, port), 0);
        int actualPort = server.getAddress().getPort();
        SdxWebRunner runner = new SdxWebRunner(
                server, bindHost, actualPort, modelSdz.toAbsolutePath().normalize(),
                tempOwnedDir, assetsDirOverride);
        server.createContext("/", runner::handleExchange);
        server.setExecutor(Executors.newCachedThreadPool(r -> {
            Thread t = new Thread(r, "sdx-web-http");
            t.setDaemon(true);
            return t;
        }));
        server.start();
        return runner;
    }

    public String url() {
        return "http://" + host + ":" + port + "/";
    }

    public int port() {
        return port;
    }

    public Path modelPath() {
        return modelSdz;
    }

    /** Check whether the bundled browser WASM asset is available (classpath or override dir). */
    public static boolean isWebBundleAvailable(Path assetsDirOverride) {
        Path override = resolveAssetsDirOverride(assetsDirOverride);
        if (override != null && Files.isRegularFile(override.resolve("pkg/sdx_web_runtime_bg.wasm"))) {
            return true;
        }
        return SdxWebRunner.class.getResource(RESOURCE_ROOT + "pkg/sdx_web_runtime_bg.wasm") != null;
    }

    /** Attempt to launch the default system browser pointing at {@link #url()}. */
    public boolean openInBrowser() {
        String targetUrl = url();
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String[] cmd;
        if (os.contains("mac")) {
            cmd = new String[]{"open", targetUrl};
        } else if (os.contains("win")) {
            cmd = new String[]{"cmd", "/c", "start", "", targetUrl};
        } else {
            cmd = new String[]{"xdg-open", targetUrl};
        }
        try {
            new ProcessBuilder(cmd).redirectErrorStream(true).start();
            return true;
        } catch (IOException ignored) {
            return false;
        }
    }

    @Override
    public void close() {
        server.stop(0);
        if (tempOwnedDir != null && Files.exists(tempOwnedDir)) {
            try (Stream<Path> walk = Files.walk(tempOwnedDir)) {
                walk.sorted(Comparator.reverseOrder()).forEach(p -> {
                    try {
                        Files.deleteIfExists(p);
                    } catch (IOException ignored) {
                    }
                });
            } catch (IOException ignored) {
            }
        }
    }

    private void handleExchange(HttpExchange exchange) throws IOException {
        try {
            String method = exchange.getRequestMethod();
            if (!"GET".equalsIgnoreCase(method) && !"HEAD".equalsIgnoreCase(method)) {
                sendBytes(exchange, 405, "text/plain; charset=utf-8",
                        "Method Not Allowed".getBytes(StandardCharsets.UTF_8), false);
                return;
            }
            boolean headOnly = "HEAD".equalsIgnoreCase(method);
            String path = exchange.getRequestURI().getPath();
            if (path == null || path.isEmpty()) {
                path = "/";
            }

            if ("/health".equals(path)) {
                sendBytes(exchange, 200, "application/json",
                        "{\"status\":\"ok\"}".getBytes(StandardCharsets.UTF_8), headOnly);
                return;
            }

            if ("/model.sdz".equals(path)) {
                serveModelWithRange(exchange, headOnly);
                return;
            }

            AssetSpec spec = STATIC_ROUTES.get(path);
            if (spec == null) {
                sendBytes(exchange, 404, "text/plain; charset=utf-8",
                        "Not Found".getBytes(StandardCharsets.UTF_8), headOnly);
                return;
            }

            byte[] content = loadAsset(spec.relativePath);
            if (content == null) {
                sendBytes(exchange, 500, "text/plain; charset=utf-8",
                        ("Missing bundled web asset: " + spec.relativePath).getBytes(StandardCharsets.UTF_8),
                        headOnly);
                return;
            }
            sendBytes(exchange, 200, spec.contentType, content, headOnly);
        } finally {
            exchange.close();
        }
    }

    private byte[] loadAsset(String relativePath) throws IOException {
        if (assetsDirOverride != null) {
            Path file = assetsDirOverride.resolve(relativePath);
            if (Files.isRegularFile(file)) {
                return Files.readAllBytes(file);
            }
        }
        try (InputStream is = SdxWebRunner.class.getResourceAsStream(RESOURCE_ROOT + relativePath)) {
            if (is == null) {
                return null;
            }
            return readAllBytesCompat(is);
        }
    }

    private void serveModelWithRange(HttpExchange exchange, boolean headOnly) throws IOException {
        long totalLen = Files.size(modelSdz);
        Headers resp = exchange.getResponseHeaders();
        addSecurityHeaders(resp);
        resp.set("Content-Type", "application/octet-stream");
        resp.set("Accept-Ranges", "bytes");

        String rangeHeader = exchange.getRequestHeaders().getFirst("Range");
        long start = 0;
        long end = totalLen - 1;
        int status = 200;

        if (rangeHeader != null && rangeHeader.startsWith("bytes=")) {
            String spec = rangeHeader.substring("bytes=".length()).trim();
            int dash = spec.indexOf('-');
            if (dash >= 0) {
                String startPart = spec.substring(0, dash).trim();
                String endPart = spec.substring(dash + 1).trim();
                try {
                    long parsedStart = startPart.isEmpty() ? 0 : Long.parseLong(startPart);
                    long parsedEnd = endPart.isEmpty() ? totalLen - 1 : Math.min(Long.parseLong(endPart), totalLen - 1);
                    if (parsedStart >= 0 && parsedStart <= parsedEnd && parsedStart < totalLen) {
                        start = parsedStart;
                        end = parsedEnd;
                        status = 206;
                        resp.set("Content-Range", "bytes " + start + "-" + end + "/" + totalLen);
                    }
                } catch (NumberFormatException ignored) {
                }
            }
        }

        long contentLen = (totalLen == 0) ? 0 : (end - start + 1);
        if (headOnly) {
            resp.set("Content-Length", Long.toString(contentLen));
            exchange.sendResponseHeaders(status, -1);
            return;
        }

        exchange.sendResponseHeaders(status, contentLen);
        try (FileChannel ch = FileChannel.open(modelSdz, StandardOpenOption.READ);
             OutputStream os = exchange.getResponseBody()) {
            ch.position(start);
            ByteBuffer buf = ByteBuffer.allocate(65536);
            long remaining = contentLen;
            while (remaining > 0) {
                buf.clear();
                if (remaining < buf.capacity()) {
                    buf.limit((int) remaining);
                }
                int n = ch.read(buf);
                if (n < 0) {
                    break;
                }
                os.write(buf.array(), 0, n);
                remaining -= n;
            }
        }
    }

    private static void sendBytes(
            HttpExchange exchange,
            int status,
            String contentType,
            byte[] body,
            boolean headOnly) throws IOException {
        Headers resp = exchange.getResponseHeaders();
        addSecurityHeaders(resp);
        resp.set("Content-Type", contentType);
        if (headOnly) {
            resp.set("Content-Length", Integer.toString(body.length));
            exchange.sendResponseHeaders(status, -1);
            return;
        }
        exchange.sendResponseHeaders(status, body.length);
        try (OutputStream os = exchange.getResponseBody()) {
            os.write(body);
        }
    }

    private static void addSecurityHeaders(Headers headers) {
        headers.set("Cache-Control", "no-store");
        headers.set("Cross-Origin-Opener-Policy", "same-origin");
        headers.set("Cross-Origin-Embedder-Policy", "require-corp");
    }

    private static Path resolveAssetsDirOverride(Path explicit) {
        if (explicit != null) {
            return explicit;
        }
        String env = System.getenv("SDX_WEB_ASSETS_DIR");
        if (env != null && !env.isEmpty()) {
            Path p = Path.of(env);
            if (Files.isDirectory(p)) {
                return p;
            }
        }
        return null;
    }

    private static void writeStoredFile(ZipOutputStream zos, Path file, String entryName)
            throws IOException {
        long size = Files.size(file);
        CRC32 crc = new CRC32();
        byte[] buf = new byte[65536];
        try (InputStream is = Files.newInputStream(file)) {
            int n;
            while ((n = is.read(buf)) > 0) {
                crc.update(buf, 0, n);
            }
        }
        ZipEntry entry = new ZipEntry(entryName);
        entry.setMethod(ZipEntry.STORED);
        entry.setSize(size);
        entry.setCompressedSize(size);
        entry.setCrc(crc.getValue());
        zos.putNextEntry(entry);
        try (InputStream is = Files.newInputStream(file)) {
            int n;
            while ((n = is.read(buf)) > 0) {
                zos.write(buf, 0, n);
            }
        }
        zos.closeEntry();
    }

    private static void writeStoredFromZip(
            ZipOutputStream zos, ZipFile zf, ZipEntry srcEntry, String entryName)
            throws IOException {
        long size = srcEntry.getSize();
        long crcVal = srcEntry.getCrc();
        byte[] buf = new byte[65536];
        if (size < 0 || crcVal < 0) {
            CRC32 crc = new CRC32();
            long counted = 0;
            try (InputStream is = zf.getInputStream(srcEntry)) {
                int n;
                while ((n = is.read(buf)) > 0) {
                    crc.update(buf, 0, n);
                    counted += n;
                }
            }
            size = counted;
            crcVal = crc.getValue();
        }
        ZipEntry dst = new ZipEntry(entryName);
        dst.setMethod(ZipEntry.STORED);
        dst.setSize(size);
        dst.setCompressedSize(size);
        dst.setCrc(crcVal);
        zos.putNextEntry(dst);
        try (InputStream is = zf.getInputStream(srcEntry)) {
            int n;
            while ((n = is.read(buf)) > 0) {
                zos.write(buf, 0, n);
            }
        }
        zos.closeEntry();
    }

    private static void writeStoredBytes(ZipOutputStream zos, String entryName, byte[] data)
            throws IOException {
        CRC32 crc = new CRC32();
        crc.update(data);
        ZipEntry entry = new ZipEntry(entryName);
        entry.setMethod(ZipEntry.STORED);
        entry.setSize(data.length);
        entry.setCompressedSize(data.length);
        entry.setCrc(crc.getValue());
        zos.putNextEntry(entry);
        zos.write(data);
        zos.closeEntry();
    }

    private static byte[] readAllBytesCompat(InputStream is) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[16384];
        int n;
        while ((n = is.read(buf)) > 0) {
            out.write(buf, 0, n);
        }
        return out.toByteArray();
    }

    private static final class AssetSpec {
        final String relativePath;
        final String contentType;

        AssetSpec(String relativePath, String contentType) {
            this.relativePath = relativePath;
            this.contentType = contentType;
        }
    }

    private static final class UncheckedIoWrapper extends RuntimeException {
        final IOException cause;

        UncheckedIoWrapper(IOException cause) {
            super(cause);
            this.cause = cause;
        }
    }

    /** Standalone CLI entry point: {@code SdxWebRunner --model <model.sdz> [--port 8080] [--open]}. */
    public static void main(String[] args) throws Exception {
        String model = null;
        String exportDir = null;
        String sourceSdz = null;
        String host = "127.0.0.1";
        int port = 8080;
        boolean open = false;
        String assetsDir = null;

        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if ("--help".equals(a) || "-h".equals(a)) {
                printUsage();
                return;
            } else if ("--model".equals(a) && i + 1 < args.length) {
                model = args[++i];
            } else if ("--export-dir".equals(a) && i + 1 < args.length) {
                exportDir = args[++i];
            } else if ("--source-sdz".equals(a) && i + 1 < args.length) {
                sourceSdz = args[++i];
            } else if ("--host".equals(a) && i + 1 < args.length) {
                host = args[++i];
            } else if ("--port".equals(a) && i + 1 < args.length) {
                port = Integer.parseInt(args[++i]);
            } else if ("--assets-dir".equals(a) && i + 1 < args.length) {
                assetsDir = args[++i];
            } else if ("--open".equals(a)) {
                open = true;
            } else if (!a.startsWith("--") && model == null) {
                model = a;
            } else {
                System.err.println("Unknown option: " + a);
                printUsage();
                System.exit(2);
            }
        }

        SdxWebRunner runner;
        if (exportDir != null) {
            Path tempDir = Files.createTempDirectory("sdx-web-runner-");
            Path packaged = packageWebSdz(
                    Path.of(exportDir),
                    sourceSdz != null ? Path.of(sourceSdz) : null,
                    tempDir.resolve("model-web.sdz"));
            runner = serve(packaged, host, port,
                    resolveAssetsDirOverride(assetsDir != null ? Path.of(assetsDir) : null),
                    tempDir);
        } else if (model != null) {
            runner = serve(Path.of(model), host, port,
                    assetsDir != null ? Path.of(assetsDir) : null);
        } else {
            printUsage();
            System.exit(2);
            return;
        }

        Runtime.getRuntime().addShutdownHook(new Thread(runner::close, "sdx-web-shutdown"));
        System.out.println("SDX WebGPU runner serving '" + runner.modelPath() + "' at " + runner.url());
        System.out.println("Press Ctrl+C to stop.");
        if (open) {
            runner.openInBrowser();
        }
        Thread.currentThread().join();
    }

    private static void printUsage() {
        System.out.println(String.join(System.lineSeparator(),
                "Usage:",
                "  SdxWebRunner --model <model.sdz> [--host 127.0.0.1] [--port 8080] [--open]",
                "  SdxWebRunner --export-dir <dir> [--source-sdz <in.sdz>] [--host 127.0.0.1] [--port 8080] [--open]"));
    }
}
