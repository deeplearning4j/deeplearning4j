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

package org.nd4j.torchscript.convert;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.torchscript.TorchScriptImportException;
import org.nd4j.torchscript.architecture.ArchitectureRegistry;
import org.nd4j.torchscript.architecture.VisionArchitecture;
import org.nd4j.torchscript.format.SafetensorsReader;
import org.nd4j.torchscript.format.TorchScriptDataType;
import org.nd4j.torchscript.format.TorchScriptFormat;
import org.nd4j.torchscript.format.TorchScriptFormatDetector;
import org.nd4j.torchscript.format.TorchScriptMetadata;
import org.nd4j.torchscript.format.TorchScriptReader;
import org.nd4j.torchscript.format.TorchScriptTensorInfo;
import org.nd4j.torchscript.ir.PickleParser;
import org.nd4j.torchscript.ir.TorchScriptGraph;
import org.nd4j.torchscript.ir.TorchScriptNode;
import org.nd4j.torchscript.ir.TorchScriptValue;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Main converter class for TorchScript, Safetensors, and PyTorch pickle to SameDiff conversion.
 */
@Slf4j
public class TorchScriptToSameDiffConverter {

    private final ConversionOptions options;

    public TorchScriptToSameDiffConverter() {
        this(ConversionOptions.builder().build());
    }

    public TorchScriptToSameDiffConverter(ConversionOptions options) {
        this.options = options != null ? options : ConversionOptions.builder().build();
    }

    /**
     * Convert a TorchScript/Safetensors file to SameDiff graph.
     *
     * @param file the model file
     * @return SameDiff graph containing the model
     * @throws TorchScriptImportException if conversion fails
     */
    public SameDiff convert(File file) throws TorchScriptImportException {
        if (file == null) {
            throw new TorchScriptImportException("Model file must not be null");
        }
        try {
            if (!file.exists()) {
                throw new TorchScriptImportException("File not found: " + file);
            }

            if (options.getMaxFileSize() > 0 && file.length() > options.getMaxFileSize()) {
                throw new TorchScriptImportException("File too large: " + file.length() +
                        " bytes (max: " + options.getMaxFileSize() + ")");
            }

            TorchScriptFormat format = TorchScriptFormatDetector.detect(file);
            log.info("Detected format: {} for file: {}", format, file.getName());

            switch (format) {
                case SAFETENSORS:
                    return convertFromSafetensors(file);
                case TORCHSCRIPT_PT:
                    return convertFromTorchScript(file);
                case PYTORCH_BIN:
                    return convertFromPytorchBin(file);
                default:
                    throw new TorchScriptImportException("Unknown or unsupported format: " + format);
            }

        } catch (IOException e) {
            throw new TorchScriptImportException("Failed to read file: " + file, e);
        }
    }

    /**
     * Convert a model file and save directly to SDZ format.
     *
     * @param modelFile the model file
     * @param sdzFile   the output SDZ file
     * @throws TorchScriptImportException if conversion fails
     */
    public void convertToSDZ(File modelFile, File sdzFile) throws TorchScriptImportException {
        SameDiff sd = convert(modelFile);

        try {
            Map<String, String> metadata = new HashMap<>();
            metadata.put("source_format", "torchscript");
            metadata.put("source_file", modelFile.getName());
            metadata.put("conversion_timestamp", String.valueOf(System.currentTimeMillis()));

            SDZSerializer.save(sd, sdzFile, options.isForTraining(), metadata);
            log.info("Saved SDZ model to: {}", sdzFile.getAbsolutePath());

        } catch (IOException e) {
            throw new TorchScriptImportException("Failed to save SDZ file: " + sdzFile, e);
        }
    }

    private SameDiff convertFromSafetensors(File file) throws TorchScriptImportException, IOException {
        try (SafetensorsReader reader = new SafetensorsReader(file)) {
            TorchScriptMetadata metadata = reader.getMetadata();
            Map<String, INDArray> weights = loadWeightsFromSafetensors(reader, metadata.getTensors());
            return buildFromArchitecture(metadata, weights);
        }
    }

    private SameDiff convertFromTorchScript(File file) throws TorchScriptImportException, IOException {
        try (TorchScriptReader reader = new TorchScriptReader(file)) {
            TorchScriptMetadata metadata = reader.getMetadata();
            boolean useDirectGraph = options.getArchitectureOverride() == null
                    && metadata.hasGraph()
                    && !metadata.getGraph().getNodes().isEmpty();

            if (useDirectGraph) {
                // Keep native PyTorch weight layouts when lowering TorchScriptGraph directly
                Map<String, INDArray> nativeWeights = loadWeightsFromTorchScript(reader, metadata.getTensors(), false);
                return lowerGraph(metadata, nativeWeights);
            }

            Map<String, INDArray> weights = loadWeightsFromTorchScript(
                    reader, metadata.getTensors(), options.isTransformWeights());
            return buildFromArchitecture(metadata, weights);
        }
    }

    private SameDiff convertFromPytorchBin(File file) throws TorchScriptImportException, IOException {
        byte[] raw = Files.readAllBytes(file.toPath());
        Object parsed = PickleParser.parse(raw);

        TorchScriptMetadata metadata = TorchScriptMetadata.builder()
                .format(TorchScriptFormat.PYTORCH_BIN)
                .modelName(file.getName())
                .build();

        if (parsed == null) {
            throw new TorchScriptImportException("PyTorch .bin file parsed to empty/null payload: " + file.getName());
        }

        // Legacy non-ZIP .bin files store inline pickle headers followed by concatenated raw storage
        // streams, or serialized dicts of metadata. Without external storage files, fail clearly if
        // external PersistentId storages are referenced.
        throw new TorchScriptImportException(
                "Legacy raw-pickle PyTorch .bin format without ZIP archive requires PyTorch ZIP (.pt) or Safetensors export: "
                        + file.getName());
    }

    /**
     * Lower a parsed {@link TorchScriptGraph} directly into an executable {@link SameDiff} graph
     * using {@link OpMappingRegistry}.
     *
     * @param metadata model metadata containing the parsed graph
     * @param weights  map of tensor names to loaded native-layout INDArrays
     * @return constructed SameDiff graph
     * @throws TorchScriptImportException if an unsupported op is encountered and skipUnsupportedOps is false
     */
    public SameDiff lowerGraph(TorchScriptMetadata metadata, Map<String, INDArray> weights)
            throws TorchScriptImportException {
        TorchScriptGraph graph = metadata.getGraph();
        SameDiff sd = SameDiff.create();
        Map<String, SDVariable> variables = new LinkedHashMap<>();

        DataType inputDtype = options.getTargetDataType() != null ? options.getTargetDataType() : DataType.FLOAT;

        // 1. Create placeholders for graph inputs
        List<TorchScriptValue> graphInputs = graph.getInputs();
        for (int i = 0; i < graphInputs.size(); i++) {
            TorchScriptValue inVal = graphInputs.get(i);
            String varName = options.isPreserveInputNames() && inVal.getName() != null
                    ? TensorNameMapper.normalizeName(inVal.getName())
                    : (i == 0 ? "input" : "input_" + i);
            long[] shape = inVal.getShape();
            if (shape == null && i == 0 && options.getDefaultInputShape() != null) {
                shape = options.getDefaultInputShape();
            }
            if (shape == null) {
                shape = new long[]{-1, metadata.getInputChannels(), -1, -1};
            }
            DataType dt = inVal.getDtype() != null && inVal.getDtype().isSupported()
                    ? inVal.getDtype().getNd4jType()
                    : inputDtype;
            SDVariable ph = sd.placeHolder(varName, dt, shape);
            variables.put(inVal.getName(), ph);
            variables.put(varName, ph);
        }

        // 2. Register loaded weight/constant tensors as SameDiff variables/constants
        for (Map.Entry<String, INDArray> entry : weights.entrySet()) {
            String rawName = entry.getKey();
            String mappedName = TensorNameMapper.mapName(rawName, options.getTensorNameMapping());
            SDVariable var = sd.hasVariable(mappedName)
                    ? sd.getVariable(mappedName)
                    : (options.isForTraining() ? sd.var(mappedName, entry.getValue()) : sd.constant(mappedName, entry.getValue()));
            variables.put(rawName, var);
            variables.put(mappedName, var);
        }

        // 3. Topologically execute op mappings
        List<TorchScriptNode> orderedNodes = graph.topologicalSort();
        SDVariable lastOutput = null;

        for (TorchScriptNode node : orderedNodes) {
            String opType = node.getOpType();
            if (opType == null) {
                continue;
            }

            OpMappingRegistry.MultiOutputOpMapping multi = OpMappingRegistry.getMultiMapping(opType);
            if (multi != null && node.getNumOutputs() > 1) {
                SDVariable[] outs = multi.convertMulti(sd, node, variables, weights);
                List<String> outNames = node.getOutputNames();
                for (int i = 0; i < outNames.size() && i < outs.length; i++) {
                    if (outs[i] != null) {
                        variables.put(outNames.get(i), outs[i]);
                        lastOutput = outs[i];
                    }
                }
                continue;
            }

            OpMappingRegistry.OpMapping mapping = OpMappingRegistry.getMapping(opType);
            if (mapping == null) {
                if (options.isSkipUnsupportedOps()) {
                    log.warn("Skipping unsupported TorchScript op: {} (node={})", opType, node.getName());
                    SDVariable passthrough = !node.getInputNames().isEmpty()
                            ? variables.get(node.getInputNames().get(0))
                            : null;
                    if (passthrough != null && node.getOutputName() != null) {
                        variables.put(node.getOutputName(), passthrough);
                    }
                    continue;
                }
                throw new TorchScriptImportException(
                        "Unsupported TorchScript operation: " + opType + " (node=" + node.getName() + ")");
            }

            SDVariable out = mapping.convert(sd, node, variables, weights);
            if (out != null && node.getOutputName() != null) {
                variables.put(node.getOutputName(), out);
                lastOutput = out;
            }
        }

        // 4. Mark graph outputs
        List<String> outputNames = new ArrayList<>();
        for (TorchScriptValue outVal : graph.getOutputs()) {
            SDVariable v = variables.get(outVal.getName());
            if (v != null) {
                outputNames.add(v.name());
            }
        }
        if (outputNames.isEmpty() && lastOutput != null) {
            outputNames.add(lastOutput.name());
        }
        if (!outputNames.isEmpty()) {
            sd.setOutputs(outputNames.toArray(new String[0]));
        }

        return sd;
    }

    private SameDiff buildFromArchitecture(TorchScriptMetadata metadata, Map<String, INDArray> weights)
            throws TorchScriptImportException {

        log.info("Building graph via architecture template: {} tensors, {} parameters",
                metadata.getTensors().size(), metadata.getTotalParameters());

        VisionArchitecture architecture;
        if (options.getArchitectureOverride() != null) {
            architecture = ArchitectureRegistry.getArchitecture(options.getArchitectureOverride());
            if (architecture == null) {
                throw new TorchScriptImportException("Unknown architecture: " + options.getArchitectureOverride());
            }
        } else {
            architecture = ArchitectureRegistry.detectArchitecture(metadata);
        }

        if (architecture == null) {
            throw new TorchScriptImportException("Could not detect architecture for model");
        }

        log.info("Using architecture: {}", architecture.getName());
        return architecture.buildGraph(metadata, weights, options);
    }

    private Map<String, INDArray> loadWeightsFromSafetensors(SafetensorsReader reader,
                                                             List<TorchScriptTensorInfo> tensorInfos)
            throws IOException, TorchScriptImportException {

        Map<String, INDArray> weights = new LinkedHashMap<>();

        for (TorchScriptTensorInfo info : tensorInfos) {
            byte[] data = reader.readTensorData(info);
            INDArray array = convertTensorData(data, info, options.isTransformWeights());

            String name = TensorNameMapper.mapName(info.getName(), options.getTensorNameMapping());
            weights.put(name, array);

            if (log.isDebugEnabled()) {
                log.debug("Loaded tensor: {} shape={} type={}",
                        info.getName(), info.getShapeString(), info.getDataType());
            }
        }

        return weights;
    }

    private Map<String, INDArray> loadWeightsFromTorchScript(TorchScriptReader reader,
                                                             List<TorchScriptTensorInfo> tensorInfos,
                                                             boolean applyTransform)
            throws IOException, TorchScriptImportException {

        Map<String, INDArray> weights = new LinkedHashMap<>();

        for (TorchScriptTensorInfo info : tensorInfos) {
            byte[] data = reader.readTensorData(info);
            INDArray array = convertTensorData(data, info, applyTransform);

            if (applyTransform) {
                String name = TensorNameMapper.mapName(info.getName(), options.getTensorNameMapping());
                weights.put(name, array);
            } else {
                // Keep exact TorchScript tensor name so graph nodes resolve directly
                weights.put(info.getName(), array);
            }
        }

        return weights;
    }

    INDArray convertTensorData(byte[] data, TorchScriptTensorInfo info, boolean applyTransform)
            throws TorchScriptImportException {

        TorchScriptDataType dataType = info.getDataType();
        long[] shape = info.getShape();

        if (dataType == null || !dataType.isSupported()) {
            throw new TorchScriptImportException("Unsupported data type: " + dataType + " for tensor " + info.getName());
        }
        if (shape == null) {
            throw new TorchScriptImportException("Missing shape for tensor: " + info.getName());
        }

        long expectedBytes = info.getExpectedDataSize();
        if (data.length < expectedBytes) {
            throw new TorchScriptImportException("Insufficient byte data for tensor " + info.getName()
                    + ": expected " + expectedBytes + " bytes, got " + data.length);
        }

        DataType nd4jType = dataType.getNd4jType();
        ByteOrder order = info.isLittleEndian() ? ByteOrder.LITTLE_ENDIAN : ByteOrder.BIG_ENDIAN;
        ByteBuffer buffer = ByteBuffer.wrap(data, 0, (int) expectedBytes).order(order);
        INDArray array;

        switch (nd4jType) {
            case FLOAT: {
                float[] floatData = new float[(int) (expectedBytes / 4)];
                buffer.asFloatBuffer().get(floatData);
                array = Nd4j.create(floatData, shape, DataType.FLOAT);
                break;
            }
            case HALF: {
                short[] fp16Data = new short[(int) (expectedBytes / 2)];
                buffer.asShortBuffer().get(fp16Data);
                array = Nd4j.create(fp16Data, shape, DataType.HALF);
                break;
            }
            case BFLOAT16: {
                short[] bf16Data = new short[(int) (expectedBytes / 2)];
                buffer.asShortBuffer().get(bf16Data);
                array = Nd4j.create(bf16Data, shape, DataType.BFLOAT16);
                break;
            }
            case DOUBLE: {
                double[] doubleData = new double[(int) (expectedBytes / 8)];
                buffer.asDoubleBuffer().get(doubleData);
                array = Nd4j.create(doubleData, shape, DataType.DOUBLE);
                break;
            }
            case FLOAT8: {
                byte[] fp8Data = copySlice(data, (int) expectedBytes);
                array = Nd4j.create(fp8Data, shape, DataType.FLOAT8);
                break;
            }
            case FLOAT8_E5M2: {
                byte[] fp8Data = copySlice(data, (int) expectedBytes);
                array = Nd4j.create(fp8Data, shape, DataType.FLOAT8_E5M2);
                break;
            }
            case BYTE: {
                byte[] i8Data = copySlice(data, (int) expectedBytes);
                array = Nd4j.create(i8Data, shape, DataType.INT8);
                break;
            }
            case SHORT: {
                short[] shortData = new short[(int) (expectedBytes / 2)];
                buffer.asShortBuffer().get(shortData);
                array = Nd4j.create(shortData, shape, DataType.INT16);
                break;
            }
            case INT: {
                int[] intData = new int[(int) (expectedBytes / 4)];
                buffer.asIntBuffer().get(intData);
                array = Nd4j.create(intData, shape, DataType.INT32);
                break;
            }
            case LONG: {
                long[] longData = new long[(int) (expectedBytes / 8)];
                buffer.asLongBuffer().get(longData);
                array = Nd4j.create(longData, shape, DataType.INT64);
                break;
            }
            case UBYTE: {
                byte[] u8Data = copySlice(data, (int) expectedBytes);
                array = Nd4j.create(u8Data, shape, DataType.UINT8);
                break;
            }
            case UINT16: {
                int count = (int) (expectedBytes / 2);
                int[] u16Data = new int[count];
                for (int i = 0; i < count; i++) {
                    u16Data[i] = buffer.getShort() & 0xFFFF;
                }
                array = Nd4j.create(u16Data, shape, DataType.UINT16);
                break;
            }
            case UINT32: {
                int count = (int) (expectedBytes / 4);
                long[] u32Data = new long[count];
                for (int i = 0; i < count; i++) {
                    u32Data[i] = Integer.toUnsignedLong(buffer.getInt());
                }
                array = Nd4j.create(u32Data, shape, DataType.UINT32);
                break;
            }
            case UINT64: {
                long[] u64Data = new long[(int) (expectedBytes / 8)];
                buffer.asLongBuffer().get(u64Data);
                array = Nd4j.create(u64Data, shape, DataType.UINT64);
                break;
            }
            case BOOL: {
                byte[] boolData = copySlice(data, (int) expectedBytes);
                array = Nd4j.create(boolData, shape, DataType.BOOL);
                break;
            }
            default:
                throw new TorchScriptImportException("Unsupported data type: " + nd4jType);
        }

        // Apply weight layout transformations when requested
        if (applyTransform) {
            array = transformWeights(array, info);
        }

        // Only cast floating-point tensors to target FP precision; preserve integer/bool buffers
        DataType targetType = options.getTargetDataType();
        if (targetType != null && dataType.isFloatingPoint() && array.dataType() != targetType) {
            array = array.castTo(targetType);
        }

        return array;
    }

    private static byte[] copySlice(byte[] data, int len) {
        if (data.length == len) {
            return data;
        }
        byte[] out = new byte[len];
        System.arraycopy(data, 0, out, 0, len);
        return out;
    }

    /**
     * Transform weights from PyTorch layout to ND4J YXIO / [in, out] layout and materialize
     * a contiguous C-order copy.
     */
    private INDArray transformWeights(INDArray array, TorchScriptTensorInfo info) {
        String name = info.getName();
        long[] shape = info.getShape();
        if (name == null || shape == null || !TensorNameMapper.isWeightTensor(name)) {
            return array;
        }

        String layerType = TensorNameMapper.inferLayerType(name);

        // Conv2D weights: PyTorch [out, in, kH, kW] -> ND4J [kH, kW, in, out]
        if (shape.length == 4 && ("conv2d".equals(layerType) || "unknown".equals(layerType))) {
            return array.permute(2, 3, 1, 0).dup('c');
        }

        // Conv1D weights: PyTorch [out, in, kW] -> ND4J [kW, in, out]
        if (shape.length == 3 && "conv1d".equals(layerType)) {
            return array.permute(2, 1, 0).dup('c');
        }

        // Linear weights: PyTorch [out, in] -> ND4J [in, out]
        if (shape.length == 2 && ("linear".equals(layerType) || "unknown".equals(layerType))) {
            return array.transpose().dup('c');
        }

        return array;
    }
}
