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

package org.nd4j.linalg.dataset.curation.io;

import org.apache.commons.compress.archivers.tar.TarArchiveEntry;
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream;
import org.apache.commons.compress.compressors.gzip.GzipCompressorInputStream;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Reads WebDataset {@code .tar} and {@code .tar.gz}/{@code .tgz} archives, grouping
 * entries by sample key prefix (for example {@code 00001.jpg}, {@code 00001.txt},
 * {@code 00001.json}, {@code 00001.wav}) into multimodal {@link WebDatasetSample} objects.
 */
public final class WebDatasetReader {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private WebDatasetReader() {}

    /** A single WebDataset sample keyed by prefix with extension &rarr; payload bytes. */
    public static final class WebDatasetSample {
        private final String key;
        private final Map<String, byte[]> fields;

        public WebDatasetSample(String key, Map<String, byte[]> fields) {
            this.key = key;
            this.fields = Collections.unmodifiableMap(fields);
        }

        public String getKey() {
            return key;
        }

        public Map<String, byte[]> getFields() {
            return fields;
        }

        public boolean hasExtension(String ext) {
            return fields.containsKey(normalizeExt(ext));
        }

        public byte[] getBytes(String ext) {
            return fields.get(normalizeExt(ext));
        }

        public String getString(String ext) {
            byte[] data = getBytes(ext);
            return data == null ? null : new String(data, StandardCharsets.UTF_8);
        }

        public JsonNode getJson(String ext) throws IOException {
            byte[] data = getBytes(ext);
            return data == null ? null : MAPPER.readTree(data);
        }

        /** Returns the first matching payload among candidate extensions (e.g. jpg, jpeg, png, webp). */
        public byte[] getFirstBytes(String... extensions) {
            for (String ext : extensions) {
                byte[] data = getBytes(ext);
                if (data != null) {
                    return data;
                }
            }
            return null;
        }

        /** Returns the first matching UTF-8 text payload among candidate extensions. */
        public String getFirstString(String... extensions) {
            for (String ext : extensions) {
                String value = getString(ext);
                if (value != null) {
                    return value;
                }
            }
            return null;
        }
    }

    /** Reads all samples from a {@code .tar}, {@code .tar.gz}, or {@code .tgz} archive. */
    public static List<WebDatasetSample> read(File tarFile) throws IOException {
        boolean gzip = isGzipped(tarFile);
        try (InputStream raw = new BufferedInputStream(Files.newInputStream(tarFile.toPath()));
             InputStream decoded = gzip ? new GzipCompressorInputStream(raw) : raw) {
            return read(decoded);
        }
    }

    /** Reads all samples from an uncompressed tar stream. */
    public static List<WebDatasetSample> read(InputStream tarStream) throws IOException {
        Map<String, Map<String, byte[]>> grouped = new LinkedHashMap<>();
        try (TarArchiveInputStream tis = new TarArchiveInputStream(tarStream)) {
            TarArchiveEntry entry;
            byte[] buffer = new byte[8192];
            while ((entry = tis.getNextEntry()) != null) {
                if (entry.isDirectory()) {
                    continue;
                }
                String name = entry.getName();
                if (name == null || name.isEmpty()) {
                    continue;
                }
                int slash = name.lastIndexOf('/');
                String base = slash >= 0 ? name.substring(slash + 1) : name;
                int dot = base.indexOf('.');
                if (dot <= 0 || dot >= base.length() - 1) {
                    continue;
                }
                String dirPrefix = slash >= 0 ? name.substring(0, slash + 1) : "";
                String key = dirPrefix + base.substring(0, dot);
                String ext = normalizeExt(base.substring(dot + 1));

                ByteArrayOutputStream baos = new ByteArrayOutputStream();
                int n;
                while ((n = tis.read(buffer)) != -1) {
                    baos.write(buffer, 0, n);
                }
                grouped.computeIfAbsent(key, k -> new LinkedHashMap<>()).put(ext, baos.toByteArray());
            }
        }
        List<WebDatasetSample> samples = new ArrayList<>(grouped.size());
        for (Map.Entry<String, Map<String, byte[]>> e : grouped.entrySet()) {
            samples.add(new WebDatasetSample(e.getKey(), e.getValue()));
        }
        return samples;
    }

    private static boolean isGzipped(File file) throws IOException {
        String lower = file.getName().toLowerCase(Locale.ROOT);
        if (lower.endsWith(".gz") || lower.endsWith(".tgz")) {
            return true;
        }
        byte[] magic = new byte[2];
        try (InputStream is = Files.newInputStream(file.toPath())) {
            if (is.read(magic) == 2) {
                return (magic[0] & 0xFF) == 0x1F && (magic[1] & 0xFF) == 0x8B;
            }
        }
        return false;
    }

    private static String normalizeExt(String ext) {
        String lower = ext.toLowerCase(Locale.ROOT);
        return lower.startsWith(".") ? lower.substring(1) : lower;
    }
}
