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
package org.eclipse.deeplearning4j.omnihub;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import org.deeplearning4j.omnihub.OmnihubConfig;
import org.nd4j.common.io.ResumableDownloader;
import org.nd4j.common.io.xet.XetDownloader;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URI;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Pattern;

/**
 * Downloads model files from HuggingFace Hub repositories.
 * Files are cached to {@code $OMNIHUB_HOME/huggingface/{modelId}/}.
 *
 * <p>Supports:
 * <ul>
 *   <li>HF Hub API for listing repo files</li>
 *   <li>{@code HF_TOKEN} env var for gated/private models</li>
 *   <li>Selective download with glob-style file patterns</li>
 *   <li>Caching — skips existing files unless forceDownload</li>
 * </ul>
 *
 * @author Adam Gibson
 */
public class HuggingFaceHubDownloader {

    private static final Logger log = LoggerFactory.getLogger(HuggingFaceHubDownloader.class);

    private static final String HF_API_BASE = "https://huggingface.co/api/models";
    private static final String HF_RESOLVE_BASE = "https://huggingface.co";

    /**
     * Downloads a HuggingFace repository to the local omnihub cache.
     *
     * @param huggingFaceId the model repo ID (e.g. "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF")
     * @return the local directory containing the downloaded files
     * @throws IOException if download fails
     */
    public static File downloadRepo(String huggingFaceId) throws IOException {
        return downloadRepo(huggingFaceId, null, false, "main");
    }

    /**
     * Downloads a HuggingFace repository to the local omnihub cache with selective file filtering.
     *
     * @param huggingFaceId the model repo ID
     * @param filePattern   glob-style pattern to filter files (e.g. "*.gguf", "*.safetensors"), or null for all
     * @param forceDownload if true, re-downloads existing files
     * @param revision      the git revision (branch/tag/commit), typically "main"
     * @return the local directory containing the downloaded files
     * @throws IOException if download fails
     */
    public static File downloadRepo(String huggingFaceId, String filePattern, boolean forceDownload, String revision) throws IOException {
        File destDir = new File(new File(OmnihubConfig.getOmnihubHome(), "huggingface"),
                huggingFaceId.replace("/", File.separator));
        if (!destDir.exists()) {
            destDir.mkdirs();
        }

        List<String> filePaths = listRepoFiles(huggingFaceId, revision);

        Pattern pattern = null;
        if (filePattern != null && !filePattern.isEmpty()) {
            String regex = globToRegex(filePattern);
            pattern = Pattern.compile(regex);
        }

        List<String> pending = new ArrayList<>();
        for (String filePath : filePaths) {
            if (pattern != null && !pattern.matcher(filePath).matches()) {
                continue;
            }
            File destFile = new File(destDir, filePath.replace("/", File.separator));
            if (!forceDownload && destFile.exists()) {
                log.debug("Skipping existing file: {}", filePath);
                continue;
            }
            File parentDir = destFile.getParentFile();
            if (!parentDir.exists()) {
                parentDir.mkdirs();
            }
            pending.add(filePath);
        }

        if (pending.size() <= 1) {
            for (String filePath : pending) {
                File destFile = new File(destDir, filePath.replace("/", File.separator));
                downloadFile(huggingFaceId, filePath, revision, destFile, 12);
            }
        } else {
            int fileParallelism = Math.min(2, pending.size());
            int connectionsPerFile = 8;
            java.util.concurrent.ExecutorService pool = java.util.concurrent.Executors.newFixedThreadPool(fileParallelism);
            try {
                List<java.util.concurrent.Future<?>> futures = new ArrayList<>(pending.size());
                for (String filePath : pending) {
                    File destFile = new File(destDir, filePath.replace("/", File.separator));
                    futures.add(pool.submit(() -> {
                        downloadFile(huggingFaceId, filePath, revision, destFile, connectionsPerFile);
                        return null;
                    }));
                }
                for (java.util.concurrent.Future<?> future : futures) {
                    try {
                        future.get();
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        throw new IOException("Interrupted downloading HuggingFace repo " + huggingFaceId, ie);
                    } catch (java.util.concurrent.ExecutionException ee) {
                        Throwable cause = ee.getCause();
                        if (cause instanceof IOException) {
                            throw (IOException) cause;
                        }
                        throw new IOException("Failed downloading HuggingFace repo " + huggingFaceId, cause);
                    }
                }
            } finally {
                pool.shutdownNow();
            }
        }

        return destDir;
    }

    /**
     * Lists all files in a HuggingFace repo using the Hub API.
     */
    private static List<String> listRepoFiles(String huggingFaceId, String revision) throws IOException {
        String apiUrl = HF_API_BASE + "/" + huggingFaceId + "/tree/" + revision;
        List<String> files = new ArrayList<>();
        collectFiles(apiUrl, files);
        return files;
    }

    private static void collectFiles(String apiUrl, List<String> files) throws IOException {
        URL url = URI.create(apiUrl).toURL();
        HttpURLConnection conn = (HttpURLConnection) url.openConnection();
        addAuthHeader(conn);
        conn.setRequestMethod("GET");
        conn.setRequestProperty("Accept", "application/json");

        int responseCode = conn.getResponseCode();
        if (responseCode != 200) {
            throw new IOException("HuggingFace API returned " + responseCode + " for " + apiUrl);
        }

        Gson gson = new Gson();
        JsonArray entries;
        try (InputStreamReader reader = new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8)) {
            entries = gson.fromJson(reader, JsonArray.class);
        } finally {
            conn.disconnect();
        }

        for (JsonElement element : entries) {
            JsonObject entry = element.getAsJsonObject();
            String type = entry.get("type").getAsString();
            String path = entry.get("path").getAsString();
            if ("file".equals(type)) {
                files.add(path);
            }
            // Directories are not recursed into via tree API — HF tree API returns flat file list
        }
    }

    private static final ResumableDownloader SHARED_DOWNLOADER = new ResumableDownloader();

    /**
     * Downloads a single file from a HuggingFace repo.
     */
    private static void downloadFile(String huggingFaceId, String filePath, String revision, File destFile,
                                     int parallelConnections) throws IOException {
        String fileUrl = HF_RESOLVE_BASE + "/" + huggingFaceId + "/resolve/" + revision + "/" + filePath;
        log.info("Downloading {} -> {}", fileUrl, destFile.getAbsolutePath());

        String token = System.getenv("HF_TOKEN");
        if (XetDownloader.isEnabled()) {
            try {
                XetDownloader.DownloadOutcome outcome = XetDownloader.shared().tryDownload(
                        URI.create(fileUrl), destFile.toPath(), token, -1L, parallelConnections, null);
                if (outcome.isUsedXet()) {
                    return;
                }
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted downloading " + filePath + " via Xet", ie);
            } catch (IOException xetErr) {
                log.warn("Xet CAS download failed for {} ({}); falling back to ResumableDownloader",
                        filePath, xetErr.getMessage());
            }
        }

        Files.deleteIfExists(destFile.toPath());
        ResumableDownloader.DownloadRequest.Builder reqBuilder = ResumableDownloader.DownloadRequest
                .builder(URI.create(fileUrl), destFile.toPath())
                .header("User-Agent", "DL4J-OmniHub/1.0");
        if (token != null && !token.isEmpty()) {
            reqBuilder.header("Authorization", "Bearer " + token);
        }
        ResumableDownloader.DownloadPolicy policy = ResumableDownloader.DownloadPolicy.builder()
                .maxAttempts(4)
                .connectTimeout(Duration.ofSeconds(30))
                .readIdleTimeout(Duration.ofMinutes(2))
                .attemptTimeout(Duration.ZERO)
                .maxRedirects(10)
                .parallelConnections(parallelConnections)
                .computeSha256(false)
                .build();
        SHARED_DOWNLOADER.download(
                reqBuilder.build(),
                policy,
                event -> {
                    if (event.getType() == ResumableDownloader.EventType.PROGRESS && event.getTotalBytes() > 0) {
                        log.debug("Downloading {}: {} / {} bytes ({} MB/s)",
                                filePath, event.getBytesDownloaded(), event.getTotalBytes(),
                                String.format(java.util.Locale.ROOT, "%.1f",
                                        event.getBytesPerSecond() / (1024.0 * 1024.0)));
                    }
                },
                new ResumableDownloader.CancellationHandle());
    }

    /**
     * Adds HF_TOKEN authorization header if the env var is set.
     */
    private static void addAuthHeader(HttpURLConnection conn) {
        String token = System.getenv("HF_TOKEN");
        if (token != null && !token.isEmpty()) {
            conn.setRequestProperty("Authorization", "Bearer " + token);
        }
    }

    /**
     * Converts a simple glob pattern (e.g. "*.gguf") to a regex.
     * Supports * and ? wildcards.
     */
    private static String globToRegex(String glob) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < glob.length(); i++) {
            char c = glob.charAt(i);
            switch (c) {
                case '*':
                    sb.append(".*");
                    break;
                case '?':
                    sb.append('.');
                    break;
                case '.':
                case '(':
                case ')':
                case '[':
                case ']':
                case '{':
                case '}':
                case '\\':
                case '^':
                case '$':
                case '|':
                case '+':
                    sb.append('\\').append(c);
                    break;
                default:
                    sb.append(c);
            }
        }
        return sb.toString();
    }
}
