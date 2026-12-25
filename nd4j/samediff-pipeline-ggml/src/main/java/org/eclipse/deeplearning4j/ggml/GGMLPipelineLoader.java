/*
 *  ******************************************************************************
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

package org.eclipse.deeplearning4j.ggml;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.pipeline.ModelFormat;
import org.eclipse.deeplearning4j.pipeline.ModelManifest;
import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.config.ND4JInferenceWeightDataType;
import org.nd4j.ggml.GGMLImportException;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGUFHeader;
import org.nd4j.ggml.format.GGUFReader;
import org.nd4j.linalg.api.buffer.DataType;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Pipeline loader for GGUF models. Model parsing and graph construction are
 * delegated to {@link GGMLModelImport}, the canonical nd4j-ggml importer.
 */
@Slf4j
public class GGMLPipelineLoader implements PipelineLoader {

    @Override
    public String getName() {
        return "GGML";
    }

    @Override
    public ModelFormat getFormat() {
        return ModelFormat.GGUF;
    }

    @Override
    public boolean supports(ModelFormat format) {
        return format == ModelFormat.GGUF;
    }

    @Override
    public boolean convertsToSdz() {
        return true;
    }

    @Override
    public SameDiff loadModel(ModelManifest manifest, LoadConfig config) throws IOException {
        List<File> weightFiles = manifest.getWeightFiles();
        if (weightFiles == null || weightFiles.isEmpty()) {
            throw new IOException("No GGUF weight files found in manifest");
        }
        File primary = selectPrimaryGgufFile(weightFiles);
        return loadModel(primary, config);
    }

    static File selectPrimaryGgufFile(List<File> weightFiles) {
        List<File> nonSidecars = new ArrayList<>();
        for (File file : weightFiles) {
            if (!isAuxiliaryGgufSidecar(file.getName())) {
                nonSidecars.add(file);
            }
        }
        List<File> candidates = nonSidecars.isEmpty() ? new ArrayList<>(weightFiles) : nonSidecars;
        candidates.sort(Comparator
                .comparingInt((File f) -> {
                    int idx = GGUFReader.splitShardIndex(f.getName());
                    return idx > 0 ? idx : Integer.MAX_VALUE;
                })
                .thenComparing(File::getName));

        File selected = candidates.get(0);
        if (candidates.size() > 1) {
            String firstGroup = GGUFReader.splitGroupKey(selected.getName());
            boolean singleSplitGroup = firstGroup != null && candidates.stream()
                    .allMatch(f -> firstGroup.equals(GGUFReader.splitGroupKey(f.getName())));
            if (singleSplitGroup) {
                log.info("Loading split GGUF model ({} shards) from {}", candidates.size(), selected.getName());
            } else {
                log.warn("Multiple GGUF files found, loading first: {}", selected);
            }
        }
        return selected;
    }

    private static boolean isAuxiliaryGgufSidecar(String fileName) {
        if (fileName == null) {
            return false;
        }
        String lower = fileName.toLowerCase(Locale.ROOT);
        return lower.contains("mmproj") || lower.startsWith("mtp-") || lower.startsWith("mtp_");
    }

    @Override
    public SameDiff loadModel(File file, LoadConfig config) throws IOException {
        if (!file.isFile()) {
            throw new IOException("GGUF file not found: " + file);
        }

        try {
            return GGMLModelImport.importModel(file, conversionOptions(config));
        } catch (GGMLImportException e) {
            throw new IOException("Failed to import GGUF model: " + file, e);
        }
    }

    @Override
    public Map<String, SameDiff> loadPipeline(ModelManifest manifest, LoadConfig config) throws IOException {
        Map<String, SameDiff> components = new LinkedHashMap<>();
        components.put("model", loadModel(manifest, config));
        return components;
    }

    /**
     * Inspect a GGUF file without loading its tensor data.
     */
    public static GGUFHeader inspectFile(File file) throws IOException {
        try (GGUFReader reader = new GGUFReader(file)) {
            return reader.getHeader();
        } catch (GGMLImportException e) {
            throw new IOException("Failed to inspect GGUF file: " + file, e);
        }
    }

    static ConversionOptions conversionOptions(LoadConfig config) throws IOException {
        if (!config.dequantize()) {
            return ConversionOptions.builder()
                    .useMemoryMapping(config.useMmap())
                    .quantizationMode(ConversionOptions.QuantizationMode.PRESERVE_QUANTIZATION)
                    .build();
        }

        final ND4JInferenceWeightDataType requestedType;
        try {
            requestedType = config.getDataType() == null
                    ? ND4JInferenceWeightDataType.resolve()
                    : ND4JInferenceWeightDataType.fromString(config.getDataType());
        } catch (IllegalArgumentException e) {
            throw new IOException(e.getMessage(), e);
        }

        if (config.convertToFloat32() && requestedType != ND4JInferenceWeightDataType.FLOAT32) {
            throw new IOException("Conflicting GGUF load configuration: dataType="
                    + requestedType.canonicalName() + " but convertToFloat32=true");
        }

        ConversionOptions options = ConversionOptions.forInference(requestedType);
        options.setUseMemoryMapping(config.useMmap());
        String workingDtype = config.getWorkingDataType();
        if (workingDtype != null && !workingDtype.isBlank() && options.isRuntimeQuantizedMatmul()) {
            ND4JInferenceWeightDataType parsedWorking;
            try {
                parsedWorking = ND4JInferenceWeightDataType.fromString(workingDtype);
            } catch (IllegalArgumentException e) {
                throw new IOException("Unsupported workingDataType '" + workingDtype + "': " + e.getMessage(), e);
            }
            if (parsedWorking == ND4JInferenceWeightDataType.BFLOAT16) {
                options.setTargetDataType(DataType.BFLOAT16);
            } else if (parsedWorking == ND4JInferenceWeightDataType.FLOAT16) {
                options.setTargetDataType(DataType.HALF);
            } else if (parsedWorking == ND4JInferenceWeightDataType.FLOAT32) {
                options.setTargetDataType(DataType.FLOAT);
            }
        }
        return options;
    }
}
