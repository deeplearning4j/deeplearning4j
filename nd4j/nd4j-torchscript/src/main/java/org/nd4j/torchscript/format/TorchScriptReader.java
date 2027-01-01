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

package org.nd4j.torchscript.format;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.torchscript.TorchScriptImportException;
import org.nd4j.torchscript.ir.PickleParser;
import org.nd4j.torchscript.ir.TorchScriptCodeParser;
import org.nd4j.torchscript.ir.TorchScriptGraph;

import java.io.ByteArrayOutputStream;
import java.io.Closeable;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * Reader for TorchScript and PyTorch ZIP {@code .pt} archives.
 *
 * <p>Handles arbitrary top-level archive prefixes (root, {@code archive/}, {@code <stem>/}),
 * {@code data.pkl}, {@code constants.pkl}, {@code byteorder}, {@code data/<key>},
 * {@code constants/<key>}, and {@code code/**\/*.py} TorchScript IR files.
 */
@Slf4j
public class TorchScriptReader implements Closeable {

    private final File file;
    private final ZipFile zipFile;
    private final String archivePrefix;
    private final boolean littleEndian;
    private final Map<String, ZipEntry> dataEntries = new LinkedHashMap<>();
    private final Map<String, ZipEntry> constantEntries = new LinkedHashMap<>();
    private final Map<String, String> codeFiles = new LinkedHashMap<>();

    private TorchScriptGraph graph;
    private final Map<String, TorchScriptTensorInfo> tensorInfos = new LinkedHashMap<>();
    private Object parsedData;
    private Object parsedConstants;
    private boolean pickleLoaded = false;
    private boolean tensorsExtracted = false;

    /**
     * Create a new TorchScript reader.
     *
     * @param file the TorchScript .pt file
     * @throws IOException if file cannot be opened
     */
    public TorchScriptReader(File file) throws IOException {
        this.file = file;
        this.zipFile = new ZipFile(file);
        this.archivePrefix = discoverArchivePrefix();
        indexArchiveEntries();
        this.littleEndian = readByteOrder();
    }

    private String discoverArchivePrefix() {
        Enumeration<? extends ZipEntry> entries = zipFile.entries();
        String fallbackPrefix = "";
        while (entries.hasMoreElements()) {
            String name = entries.nextElement().getName();
            if ("data.pkl".equals(name) || "model.pkl".equals(name) || "constants.pkl".equals(name)) {
                return "";
            }
            int slash = name.indexOf('/');
            if (slash > 0) {
                String prefix = name.substring(0, slash + 1);
                String rest = name.substring(slash + 1);
                if ("data.pkl".equals(rest) || "model.pkl".equals(rest) || "constants.pkl".equals(rest)) {
                    return prefix;
                }
                if (fallbackPrefix.isEmpty() && (rest.startsWith("data/") || rest.startsWith("code/"))) {
                    fallbackPrefix = prefix;
                }
            }
        }
        return fallbackPrefix;
    }

    private void indexArchiveEntries() throws IOException {
        Enumeration<? extends ZipEntry> entries = zipFile.entries();
        String dataPrefix = archivePrefix + "data/";
        String constPrefix = archivePrefix + "constants/";
        String codePrefix = archivePrefix + "code/";

        while (entries.hasMoreElements()) {
            ZipEntry entry = entries.nextElement();
            if (entry.isDirectory()) {
                continue;
            }
            String name = entry.getName();
            if (name.startsWith(dataPrefix)) {
                dataEntries.put(name.substring(dataPrefix.length()), entry);
            } else if (name.startsWith(constPrefix)) {
                constantEntries.put(name.substring(constPrefix.length()), entry);
            } else if (name.startsWith(codePrefix) && name.endsWith(".py")) {
                byte[] bytes = readZipEntry(entry);
                if (bytes != null) {
                    codeFiles.put(name.substring(archivePrefix.length()),
                            new String(bytes, StandardCharsets.UTF_8));
                }
            }
        }
    }

    private boolean readByteOrder() {
        try {
            byte[] raw = readPrefixedEntry("byteorder");
            if (raw != null) {
                String order = new String(raw, StandardCharsets.UTF_8).trim().toLowerCase();
                if ("big".equals(order)) {
                    return false;
                }
            }
        } catch (IOException e) {
            log.debug("Could not read byteorder entry, defaulting to little-endian: {}", e.getMessage());
        }
        return true;
    }

    private void ensurePickleLoaded() throws TorchScriptImportException {
        if (pickleLoaded) {
            return;
        }
        try {
            byte[] dataPkl = readPrefixedEntry("data.pkl");
            if (dataPkl == null) {
                dataPkl = readPrefixedEntry("model.pkl");
            }
            if (dataPkl != null) {
                parsedData = PickleParser.parse(dataPkl);
            } else {
                log.warn("No data.pkl or model.pkl found in TorchScript archive: {}", file.getName());
            }

            byte[] constantsPkl = readPrefixedEntry("constants.pkl");
            if (constantsPkl != null) {
                parsedConstants = PickleParser.parse(constantsPkl);
            }
            pickleLoaded = true;
        } catch (IOException e) {
            throw new TorchScriptImportException("Failed to read pickle entries from TorchScript archive", e);
        }
    }

    /**
     * Read and parse the model computation graph.
     *
     * @return the parsed graph
     * @throws TorchScriptImportException if parsing fails
     */
    public TorchScriptGraph readGraph() throws TorchScriptImportException {
        if (graph != null) {
            return graph;
        }

        ensurePickleLoaded();
        readTensorInfos();

        if (!codeFiles.isEmpty()) {
            graph = TorchScriptCodeParser.parse(codeFiles, parsedData, tensorInfos);
            log.info("Parsed TorchScript graph '{}': {} nodes, {} inputs, {} outputs",
                    graph.getName(), graph.getNodeCount(),
                    graph.getInputs().size(), graph.getOutputs().size());
        } else {
            TorchScriptGraph.TorchScriptGraphBuilder builder = TorchScriptGraph.builder();
            if (parsedData instanceof PickleParser.ReduceResult) {
                PickleParser.ReduceResult rr = (PickleParser.ReduceResult) parsedData;
                if (rr.callable instanceof PickleParser.GlobalRef) {
                    builder.name(((PickleParser.GlobalRef) rr.callable).name);
                }
            }
            graph = builder.build();
        }

        return graph;
    }

    /**
     * Read tensor info list from the archive (both {@code data.pkl} and {@code constants.pkl}).
     *
     * @return list of tensor information
     * @throws TorchScriptImportException if reading fails
     */
    public List<TorchScriptTensorInfo> readTensorInfos() throws TorchScriptImportException {
        if (tensorsExtracted) {
            return new ArrayList<>(tensorInfos.values());
        }

        ensurePickleLoaded();

        Set<Object> visited = Collections.newSetFromMap(new IdentityHashMap<>());
        if (parsedData != null) {
            extractTensorsRecursive(parsedData, "", "data", false, visited);
        }
        if (parsedConstants != null) {
            extractConstants(parsedConstants, visited);
        }

        tensorsExtracted = true;
        log.info("Found {} tensors in TorchScript archive", tensorInfos.size());
        return new ArrayList<>(tensorInfos.values());
    }

    private void extractConstants(Object constantsObj, Set<Object> visited) {
        if (constantsObj instanceof List) {
            List<?> list = (List<?>) constantsObj;
            for (int i = 0; i < list.size(); i++) {
                String name = "CONSTANTS.c" + i;
                if (!tryExtractTensor(name, list.get(i), "constants", false, true)) {
                    extractTensorsRecursive(list.get(i), name + ".", "constants", true, visited);
                }
            }
        } else if (constantsObj instanceof Map) {
            Map<?, ?> map = (Map<?, ?>) constantsObj;
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                String key = String.valueOf(entry.getKey());
                String name = key.startsWith("CONSTANTS.") ? key : "CONSTANTS." + key;
                if (!tryExtractTensor(name, entry.getValue(), "constants", false, true)) {
                    extractTensorsRecursive(entry.getValue(), name + ".", "constants", true, visited);
                }
            }
        }
    }

    private void extractTensorsRecursive(Object obj, String prefix, String defaultStorageDir,
                                         boolean forceBuffer, Set<Object> visited) {
        if (obj == null) {
            return;
        }
        if (obj instanceof String || obj instanceof Number || obj instanceof Boolean || obj instanceof byte[]) {
            return;
        }
        if (!visited.add(obj)) {
            return;
        }

        // First check if obj itself is a tensor descriptor (when prefix is non-empty)
        if (!prefix.isEmpty() && tryExtractTensor(stripTrailingDot(prefix), obj, defaultStorageDir, !forceBuffer, forceBuffer)) {
            return;
        }

        if (obj instanceof PickleParser.ReduceResult) {
            PickleParser.ReduceResult rr = (PickleParser.ReduceResult) obj;
            Map<Object, Object> stateMap = rr.getStateAsMap();
            if (!stateMap.isEmpty()) {
                extractTensorsFromMap(stateMap, prefix, defaultStorageDir, forceBuffer, visited);
            }
            for (Object item : rr.getListItems()) {
                extractTensorsRecursive(item, prefix, defaultStorageDir, forceBuffer, visited);
            }
            if (rr.args instanceof List) {
                for (Object arg : (List<?>) rr.args) {
                    if (arg instanceof PickleParser.ReduceResult || arg instanceof Map || arg instanceof List) {
                        extractTensorsRecursive(arg, prefix, defaultStorageDir, forceBuffer, visited);
                    }
                }
            }
        } else if (obj instanceof Map) {
            extractTensorsFromMap((Map<?, ?>) obj, prefix, defaultStorageDir, forceBuffer, visited);
        } else if (obj instanceof List) {
            List<?> list = (List<?>) obj;
            for (int i = 0; i < list.size(); i++) {
                String itemPrefix = prefix.isEmpty() ? String.valueOf(i) : prefix + i;
                Object item = list.get(i);
                if (!tryExtractTensor(itemPrefix, item, defaultStorageDir, !forceBuffer, forceBuffer)) {
                    extractTensorsRecursive(item, itemPrefix + ".", defaultStorageDir, forceBuffer, visited);
                }
            }
        }
    }

    private void extractTensorsFromMap(Map<?, ?> map, String prefix, String defaultStorageDir,
                                       boolean forceBuffer, Set<Object> visited) {
        // Handle classic nn.Module _parameters / _buffers / _modules sections if present
        Object paramsObj = map.get("_parameters");
        if (paramsObj instanceof Map) {
            for (Map.Entry<?, ?> entry : ((Map<?, ?>) paramsObj).entrySet()) {
                String name = prefix + entry.getKey();
                tryExtractTensor(name, entry.getValue(), defaultStorageDir, true, false);
            }
        }

        Object buffersObj = map.get("_buffers");
        if (buffersObj instanceof Map) {
            for (Map.Entry<?, ?> entry : ((Map<?, ?>) buffersObj).entrySet()) {
                String name = prefix + entry.getKey();
                tryExtractTensor(name, entry.getValue(), defaultStorageDir, false, true);
            }
        }

        Object modulesObj = map.get("_modules");
        if (modulesObj instanceof Map) {
            for (Map.Entry<?, ?> entry : ((Map<?, ?>) modulesObj).entrySet()) {
                String newPrefix = prefix + entry.getKey() + ".";
                extractTensorsRecursive(entry.getValue(), newPrefix, defaultStorageDir, forceBuffer, visited);
            }
        }

        // Also traverse direct keys (TorchScript ScriptModule attributes & flat state_dict maps)
        for (Map.Entry<?, ?> entry : map.entrySet()) {
            if (entry.getKey() == null) {
                continue;
            }
            String key = String.valueOf(entry.getKey());
            if ("_parameters".equals(key) || "_buffers".equals(key) || "_modules".equals(key)
                    || "_backward_hooks".equals(key) || "_forward_hooks".equals(key)
                    || "_forward_pre_hooks".equals(key) || "_state_dict_hooks".equals(key)
                    || "_load_state_dict_pre_hooks".equals(key) || "training".equals(key)
                    || "_is_full_backward_hook".equals(key)) {
                continue;
            }

            Object val = entry.getValue();
            if (val == null) {
                continue;
            }

            String fullName = prefix + key;
            boolean isBuf = forceBuffer || key.contains("running_") || key.contains("num_batches_tracked");
            if (tryExtractTensor(fullName, val, defaultStorageDir, !isBuf, isBuf)) {
                continue;
            }

            if (val instanceof PickleParser.ReduceResult || val instanceof Map || val instanceof List) {
                extractTensorsRecursive(val, fullName + ".", defaultStorageDir, forceBuffer, visited);
            }
        }
    }

    /**
     * Attempt to recognize {@code value} as a PyTorch tensor or parameter descriptor
     * ({@code _rebuild_tensor_v2}, {@code _rebuild_tensor_v3}, {@code _rebuild_tensor},
     * {@code _rebuild_parameter}, or direct {@code PersistentId}).
     */
    private boolean tryExtractTensor(String name, Object value, String defaultStorageDir,
                                     boolean isParameter, boolean isBuffer) {
        if (value == null) {
            return false;
        }

        // Unwrap _rebuild_parameter(tensor, requires_grad, backward_hooks)
        if (value instanceof PickleParser.ReduceResult) {
            PickleParser.ReduceResult rr = (PickleParser.ReduceResult) value;
            String fnName = rr.callable instanceof PickleParser.GlobalRef
                    ? ((PickleParser.GlobalRef) rr.callable).name
                    : String.valueOf(rr.callable);

            if (fnName.startsWith("_rebuild_parameter")) {
                if (rr.args instanceof List && !((List<?>) rr.args).isEmpty()) {
                    List<?> args = (List<?>) rr.args;
                    boolean reqGrad = args.size() > 1 && Boolean.TRUE.equals(args.get(1));
                    return tryExtractTensor(name, args.get(0), defaultStorageDir, reqGrad || isParameter, false);
                }
                return false;
            }

            if ("_rebuild_tensor_v2".equals(fnName) || "_rebuild_tensor_v3".equals(fnName)
                    || "_rebuild_tensor".equals(fnName)) {
                if (!(rr.args instanceof List)) {
                    return false;
                }
                List<?> args = (List<?>) rr.args;
                if (args.size() < 4) {
                    return false;
                }

                StorageDescriptor storage = extractStorageDescriptor(args.get(0));
                if (storage == null) {
                    return false;
                }

                long storageOffset = args.get(1) instanceof Number ? ((Number) args.get(1)).longValue() : 0L;
                long[] shape = toLongArray(args.get(2));
                long[] strides = toLongArray(args.get(3));
                boolean reqGrad = args.size() > 4 && args.get(4) instanceof Boolean
                        ? (Boolean) args.get(4)
                        : isParameter;

                // _rebuild_tensor_v3 can specify explicit dtype in args[6] when storage is UntypedStorage
                TorchScriptDataType dtype = storage.dtype;
                if (dtype == null && args.size() > 6 && args.get(6) != null) {
                    dtype = TorchScriptDataType.fromTorchName(String.valueOf(args.get(6)));
                }
                if (dtype == null) {
                    dtype = TorchScriptDataType.FLOAT32;
                }

                return registerTensorInfo(name, storage, defaultStorageDir, shape, strides,
                        storageOffset, dtype, reqGrad, isBuffer);
            }
        }

        // Direct PersistentId (e.g., simplified TorchScript archives or tests)
        if (value instanceof PickleParser.PersistentId) {
            StorageDescriptor storage = extractStorageDescriptor(value);
            if (storage != null) {
                TorchScriptDataType dtype = storage.dtype != null ? storage.dtype : TorchScriptDataType.FLOAT32;
                long[] shape = storage.numel >= 0 ? new long[]{storage.numel} : null;
                return registerTensorInfo(name, storage, defaultStorageDir, shape, null, 0L,
                        dtype, isParameter, isBuffer);
            }
        }

        return false;
    }

    private boolean registerTensorInfo(String name, StorageDescriptor storage, String defaultStorageDir,
                                       long[] shape, long[] strides, long storageOffset,
                                       TorchScriptDataType dtype, boolean requiresGrad, boolean isBuffer) {
        String storageDir = defaultStorageDir;
        ZipEntry entry = "constants".equals(storageDir)
                ? constantEntries.get(storage.key)
                : dataEntries.get(storage.key);
        if (entry == null) {
            if (dataEntries.containsKey(storage.key)) {
                entry = dataEntries.get(storage.key);
                storageDir = "data";
            } else if (constantEntries.containsKey(storage.key)) {
                entry = constantEntries.get(storage.key);
                storageDir = "constants";
            }
        }
        if (entry == null) {
            log.debug("Storage key '{}' referenced by tensor '{}' not found in archive", storage.key, name);
            return false;
        }

        long expectedBytes = computeExpectedBytes(shape, dtype, entry);
        long numericKey = tryParseLong(storage.key, -1L);
        boolean buf = isBuffer || !dtype.isFloatingPoint();

        TorchScriptTensorInfo info = TorchScriptTensorInfo.builder()
                .name(name)
                .numDimensions(shape != null ? shape.length : 0)
                .shape(shape)
                .strides(strides)
                .dataType(dtype)
                .dataOffset(numericKey >= 0 ? numericKey : 0L)
                .dataSize(expectedBytes)
                .storageKey(storage.key)
                .storageDir(storageDir)
                .storageOffset(storageOffset)
                .littleEndian(littleEndian)
                .requiresGrad(requiresGrad && !buf)
                .isBuffer(buf)
                .build();

        tensorInfos.put(name, info);
        log.debug("Found tensor: {} shape={} dtype={} storage={}/{} offset={}",
                name, info.getShapeString(), dtype, storageDir, storage.key, storageOffset);
        return true;
    }

    private long computeExpectedBytes(long[] shape, TorchScriptDataType dtype, ZipEntry entry) {
        if (shape != null && dtype != null) {
            long numel = 1;
            for (long d : shape) {
                numel *= d;
            }
            return numel * dtype.getBytesPerElement();
        }
        long entrySize = entry.getSize();
        return entrySize >= 0 ? entrySize : 0L;
    }

    private StorageDescriptor extractStorageDescriptor(Object obj) {
        // Unwrap TypedStorage wrapper if present (PyTorch 2.x _rebuild_typed_storage)
        if (obj instanceof PickleParser.ReduceResult) {
            PickleParser.ReduceResult rr = (PickleParser.ReduceResult) obj;
            if (rr.args instanceof List && !((List<?>) rr.args).isEmpty()) {
                List<?> args = (List<?>) rr.args;
                StorageDescriptor inner = extractStorageDescriptor(args.get(0));
                if (inner != null) {
                    if (inner.dtype == null && args.size() > 1 && args.get(1) != null) {
                        TorchScriptDataType dt = TorchScriptDataType.fromTorchName(String.valueOf(args.get(1)));
                        if (dt == null) {
                            dt = TorchScriptDataType.fromStorageType(String.valueOf(args.get(1)));
                        }
                        return new StorageDescriptor(inner.key, dt, inner.numel);
                    }
                    return inner;
                }
            }
            return null;
        }

        if (!(obj instanceof PickleParser.PersistentId)) {
            return null;
        }
        Object pid = ((PickleParser.PersistentId) obj).id;
        if (pid instanceof String || pid instanceof Number) {
            return new StorageDescriptor(String.valueOf(pid), null, -1L);
        }
        if (!(pid instanceof List)) {
            return null;
        }

        List<?> list = (List<?>) pid;
        if (list.isEmpty()) {
            return null;
        }

        // Standard PyTorch 5-tuple: ("storage", StorageClass, key, device, numel)
        if ("storage".equals(String.valueOf(list.get(0))) && list.size() >= 3) {
            TorchScriptDataType dt = TorchScriptDataType.fromStorageType(String.valueOf(list.get(1)));
            String key = String.valueOf(list.get(2));
            long numel = list.size() >= 5 && list.get(4) instanceof Number
                    ? ((Number) list.get(4)).longValue()
                    : -1L;
            return new StorageDescriptor(key, dt, numel);
        }

        // Legacy 4-tuple: (StorageClass, key, device, numel)
        if (list.size() >= 2) {
            TorchScriptDataType dt = TorchScriptDataType.fromStorageType(String.valueOf(list.get(0)));
            String key = String.valueOf(list.get(1));
            long numel = list.size() >= 4 && list.get(3) instanceof Number
                    ? ((Number) list.get(3)).longValue()
                    : -1L;
            return new StorageDescriptor(key, dt, numel);
        }

        return null;
    }

    /**
     * Read contiguous C-order tensor bytes for a specific tensor, honoring
     * {@code storageKey}, {@code storageOffset}, and non-contiguous {@code strides}.
     *
     * @param tensorInfo the tensor to read
     * @return raw contiguous tensor data bytes
     * @throws IOException if reading fails
     */
    public byte[] readTensorData(TorchScriptTensorInfo tensorInfo) throws IOException {
        String key = tensorInfo.getStorageKey();
        if (key == null) {
            key = String.valueOf(tensorInfo.getDataOffset());
        }

        ZipEntry entry = "constants".equals(tensorInfo.getStorageDir())
                ? constantEntries.get(key)
                : dataEntries.get(key);
        if (entry == null) {
            entry = dataEntries.get(key);
        }
        if (entry == null) {
            entry = constantEntries.get(key);
        }
        if (entry == null) {
            throw new IOException("Tensor storage '" + key + "' not found for tensor: " + tensorInfo.getName());
        }

        byte[] rawStorage = readZipEntry(entry);
        if (rawStorage == null) {
            throw new IOException("Failed to read storage '" + key + "' for tensor: " + tensorInfo.getName());
        }

        TorchScriptDataType dtype = tensorInfo.getDataType();
        long[] shape = tensorInfo.getShape();
        if (dtype == null || shape == null) {
            return rawStorage;
        }

        int elemBytes = dtype.getBytesPerElement();
        long storageOffset = tensorInfo.getStorageOffset();
        long[] strides = tensorInfo.getStrides();

        // Contiguous fast path
        if (strides == null || isContiguousCOrder(shape, strides)) {
            long numel = tensorInfo.getNumElements();
            long byteStart = storageOffset * elemBytes;
            long byteLen = numel * elemBytes;
            if (byteStart == 0 && byteLen == rawStorage.length) {
                return rawStorage;
            }
            if (byteStart < 0 || byteLen < 0 || byteStart + byteLen > rawStorage.length) {
                throw new IOException("Tensor slice out of storage bounds for " + tensorInfo.getName()
                        + ": offsetBytes=" + byteStart + ", len=" + byteLen + ", storageBytes=" + rawStorage.length);
            }
            byte[] slice = new byte[(int) byteLen];
            System.arraycopy(rawStorage, (int) byteStart, slice, 0, (int) byteLen);
            return slice;
        }

        // General strided view materialization into contiguous C-order bytes
        return materializeStridedBytes(rawStorage, shape, strides, storageOffset, elemBytes, tensorInfo.getName());
    }

    private static boolean isContiguousCOrder(long[] shape, long[] strides) {
        if (shape.length != strides.length) {
            return false;
        }
        long expected = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            if (shape[i] != 1 && strides[i] != expected) {
                return false;
            }
            expected *= shape[i];
        }
        return true;
    }

    private static byte[] materializeStridedBytes(byte[] raw, long[] shape, long[] strides,
                                                  long storageOffset, int elemBytes, String name)
            throws IOException {
        long numel = 1;
        for (long d : shape) {
            numel *= d;
        }
        if (numel > Integer.MAX_VALUE / elemBytes) {
            throw new IOException("Tensor too large to materialize: " + name);
        }
        byte[] out = new byte[(int) (numel * elemBytes)];
        if (numel == 0) {
            return out;
        }
        int rank = shape.length;
        long[] coords = new long[rank];
        int outPos = 0;
        for (long idx = 0; idx < numel; idx++) {
            long elemIdx = storageOffset;
            for (int d = 0; d < rank; d++) {
                elemIdx += coords[d] * strides[d];
            }
            long srcByte = elemIdx * elemBytes;
            if (srcByte < 0 || srcByte + elemBytes > raw.length) {
                throw new IOException("Strided read out of bounds for tensor " + name);
            }
            System.arraycopy(raw, (int) srcByte, out, outPos, elemBytes);
            outPos += elemBytes;
            for (int d = rank - 1; d >= 0; d--) {
                coords[d]++;
                if (coords[d] < shape[d]) {
                    break;
                }
                coords[d] = 0;
            }
        }
        return out;
    }

    /**
     * Get metadata for the model, including parsed graph, tensors, and analyzed architecture.
     *
     * @return model metadata
     * @throws TorchScriptImportException if reading fails
     */
    public TorchScriptMetadata getMetadata() throws TorchScriptImportException {
        TorchScriptGraph g = readGraph();
        List<TorchScriptTensorInfo> tensors = readTensorInfos();
        return TorchScriptMetadata.fromTorchScript(g, tensors);
    }

    /**
     * Get the raw parsed {@code code/*.py} files in this archive.
     *
     * @return unmodifiable map of relative code path to source text
     */
    public Map<String, String> getCodeFiles() {
        return Collections.unmodifiableMap(codeFiles);
    }

    /**
     * Get the discovered archive prefix (e.g. {@code ""}, {@code "archive/"}, or {@code "lama/"}).
     *
     * @return archive prefix
     */
    public String getArchivePrefix() {
        return archivePrefix;
    }

    /**
     * Whether binary tensor storages in this archive are little-endian.
     *
     * @return true for little-endian, false for big-endian
     */
    public boolean isLittleEndian() {
        return littleEndian;
    }

    private byte[] readPrefixedEntry(String relativeName) throws IOException {
        ZipEntry entry = zipFile.getEntry(archivePrefix + relativeName);
        if (entry == null && !archivePrefix.isEmpty()) {
            entry = zipFile.getEntry(relativeName);
        }
        return readZipEntry(entry);
    }

    private byte[] readZipEntry(ZipEntry entry) throws IOException {
        if (entry == null) {
            return null;
        }
        try (InputStream is = zipFile.getInputStream(entry)) {
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int len;
            while ((len = is.read(buffer)) != -1) {
                baos.write(buffer, 0, len);
            }
            return baos.toByteArray();
        }
    }

    private static long[] toLongArray(Object obj) {
        if (!(obj instanceof List)) {
            return null;
        }
        List<?> list = (List<?>) obj;
        long[] arr = new long[list.size()];
        for (int i = 0; i < list.size(); i++) {
            Object elem = list.get(i);
            if (!(elem instanceof Number)) {
                return null;
            }
            arr[i] = ((Number) elem).longValue();
        }
        return arr;
    }

    private static long tryParseLong(String s, long fallback) {
        try {
            return Long.parseLong(s);
        } catch (NumberFormatException e) {
            return fallback;
        }
    }

    private static String stripTrailingDot(String s) {
        return s.endsWith(".") ? s.substring(0, s.length() - 1) : s;
    }

    /**
     * Get the file being read.
     *
     * @return the file
     */
    public File getFile() {
        return file;
    }

    @Override
    public void close() throws IOException {
        if (zipFile != null) {
            zipFile.close();
        }
    }

    private static class StorageDescriptor {
        final String key;
        final TorchScriptDataType dtype;
        final long numel;

        StorageDescriptor(String key, TorchScriptDataType dtype, long numel) {
            this.key = key;
            this.dtype = dtype;
            this.numel = numel;
        }
    }
}
