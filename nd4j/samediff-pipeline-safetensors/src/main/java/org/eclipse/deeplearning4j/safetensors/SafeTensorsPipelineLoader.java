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

package org.eclipse.deeplearning4j.safetensors;

import com.google.gson.Gson;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.reflect.TypeToken;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.pipeline.ModelFormat;
import org.eclipse.deeplearning4j.pipeline.ModelIndex;
import org.eclipse.deeplearning4j.pipeline.ModelManifest;
import org.eclipse.deeplearning4j.pipeline.PipelineLoader;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.Reader;
import java.lang.reflect.Type;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pipeline loader for SafeTensors format.
 * Loads HuggingFace SafeTensors models and converts weights to SameDiff variables.
 */
@Slf4j
public class SafeTensorsPipelineLoader implements PipelineLoader {

    private static final Gson GSON = new Gson();
    private static final Type CONFIG_MAP_TYPE = new TypeToken<Map<String, Object>>() { }.getType();
    private static final Pattern SHARD_NAME_PATTERN = Pattern.compile("^(.+)-(\\d+)-of-(\\d+)\\.safetensors$");

    @Override
    public String getName() {
        return "SafeTensors";
    }

    @Override
    public ModelFormat getFormat() {
        return ModelFormat.SAFETENSORS;
    }

    @Override
    public boolean supports(ModelFormat format) {
        return format == ModelFormat.SAFETENSORS;
    }

    @Override
    public boolean convertsToSdz() {
        return true;
    }

    @Override
    public SameDiff loadModel(ModelManifest manifest, LoadConfig config) throws IOException {
        List<File> weightFiles = manifest.getWeightFiles();
        if (weightFiles == null || weightFiles.isEmpty()) {
            throw new IOException("No SafeTensors weight files found in manifest");
        }

        File modelDir = manifest.getModelDirectory() != null
                ? manifest.getModelDirectory()
                : weightFiles.get(0).getParentFile();
        SameDiff archGraph = tryLoadWithArchitecture(modelDir, weightFiles, null, config);
        if (archGraph != null) {
            return archGraph;
        }

        log.info("Loading SafeTensors model from {} file(s)", weightFiles.size());
        SameDiff sd = SameDiff.create();

        for (File weightFile : weightFiles) {
            log.debug("Loading weights from: {}", weightFile.getName());
            loadWeightsIntoSameDiff(sd, weightFile, config);
        }

        log.info("Loaded {} variables from SafeTensors", sd.variables().size());
        return sd;
    }

    @Override
    public SameDiff loadModel(File file, LoadConfig config) throws IOException {
        if (!file.exists()) {
            throw new IOException("File not found: " + file);
        }

        File modelDir = file.isDirectory() ? file : file.getParentFile();
        SameDiff archGraph = tryLoadWithArchitecture(modelDir, null, file, config);
        if (archGraph != null) {
            return archGraph;
        }

        if (file.isDirectory()) {
            List<File> shards = resolveShardFiles(modelDir, null, file);
            if (shards.isEmpty()) {
                throw new IOException("No .safetensors files found in directory: " + file);
            }
            SameDiff sd = SameDiff.create();
            for (File shard : shards) {
                loadWeightsIntoSameDiff(sd, shard, config);
            }
            return sd;
        }

        SameDiff sd = SameDiff.create();
        loadWeightsIntoSameDiff(sd, file, config);
        return sd;
    }

    /**
     * Load the standalone vision encoder + multimodal projector graph from a multimodal SafeTensors
     * directory (such as Meta Muse Glimmer {@code MuseGlimmerForConditionalGeneration}).
     *
     * @param file model directory, {@code model.safetensors.index.json}, or any shard file
     * @param config load configuration (dtype, dequantization policy)
     * @return executable SameDiff vision encoder graph producing {@code image_embeds}
     * @throws IOException if the checkpoint has no supported vision encoder or cannot be read
     */
    public SameDiff loadVisionModel(File file, LoadConfig config) throws IOException {
        if (file == null || !file.exists()) {
            throw new IOException("File not found: " + file);
        }
        File modelDir = file.isDirectory() ? file : file.getParentFile();
        if (modelDir == null || !modelDir.isDirectory()) {
            throw new IOException("Invalid SafeTensors model directory: " + modelDir);
        }
        Map<String, Object> modelConfig = loadModelConfig(modelDir);
        if (modelConfig == null || modelConfig.isEmpty()) {
            throw new IOException("Missing config.json or params.json in SafeTensors directory: " + modelDir);
        }
        SafeTensorsArchitecture arch = SafeTensorsArchitectureRegistry.detect(modelConfig);
        if (arch == null || !arch.hasVisionEncoder(modelConfig)) {
            throw new IOException("No multimodal vision SafeTensors architecture detected in " + modelDir
                    + " (model_type=" + (modelConfig != null ? modelConfig.get("model_type") : null) + ")");
        }
        List<File> shardFiles = resolveShardFiles(modelDir, null, file);
        if (shardFiles.isEmpty()) {
            throw new IOException("No SafeTensors shard files resolved in " + modelDir);
        }
        Map<String, INDArray> weights = loadFilteredVisionWeights(shardFiles, arch, modelConfig);
        log.info("Loaded {} vision tensor(s) for SafeTensors architecture '{}' from {} shard(s)",
                weights.size(), arch.getName(), shardFiles.size());
        SameDiff graph = arch.buildVisionGraphOwned(weights, modelConfig, config);
        releaseUnattachedWeights(weights, graph);
        return graph;
    }

    private SameDiff tryLoadWithArchitecture(File modelDir, List<File> manifestFiles,
                                             File inputFile, LoadConfig config) throws IOException {
        if (modelDir == null || !modelDir.isDirectory()) {
            return null;
        }
        Map<String, Object> modelConfig = loadModelConfig(modelDir);
        if (modelConfig == null || modelConfig.isEmpty()) {
            return null;
        }

        SafeTensorsArchitecture arch = SafeTensorsArchitectureRegistry.detect(modelConfig);
        if (arch == null) {
            log.warn("Found config.json in {} (model_type={}, architectures={}) but no registered "
                            + "SafeTensorsArchitecture matched; falling back to raw constant loading",
                    modelDir, modelConfig.get("model_type"), modelConfig.get("architectures"));
            return null;
        }

        List<File> shardFiles = resolveShardFiles(modelDir, manifestFiles, inputFile);
        if (shardFiles.isEmpty()) {
            throw new IOException("No SafeTensors shard files resolved in " + modelDir);
        }

        log.info("Detected SafeTensors architecture '{}' in {} ({} shard file(s))",
                arch.getName(), modelDir.getName(), shardFiles.size());

        Map<String, INDArray> weights = loadFilteredWeights(shardFiles, arch, modelConfig);
        log.info("Loaded {} tensor(s) for SafeTensors architecture '{}' from {} shard(s)",
                weights.size(), arch.getName(), shardFiles.size());
        SameDiff graph = arch.buildGraphOwned(weights, modelConfig, config);
        releaseUnattachedWeights(weights, graph);
        return graph;
    }

    /**
     * Close any raw SafeTensors {@link INDArray} instances that were superseded (dequantized, cast,
     * split, or sliced) and are no longer referenced by any variable/constant in {@code graph}.
     * Critical when {@code org.bytedeco.javacpp.nopointergc=true} is set during large-model conversion.
     */
    private static void releaseUnattachedWeights(Map<String, INDArray> weights, SameDiff graph) {
        if (weights == null || weights.isEmpty()) {
            return;
        }
        java.util.IdentityHashMap<org.nd4j.linalg.api.buffer.DataBuffer, Boolean> attachedBuffers =
                new java.util.IdentityHashMap<>();
        if (graph != null) {
            for (org.nd4j.autodiff.samediff.SDVariable v : graph.variables()) {
                if (v == null) {
                    continue;
                }
                org.nd4j.autodiff.samediff.VariableType vt = v.getVariableType();
                if (vt != org.nd4j.autodiff.samediff.VariableType.VARIABLE
                        && vt != org.nd4j.autodiff.samediff.VariableType.CONSTANT) {
                    continue;
                }
                INDArray arr = v.getArr();
                if (arr != null && !arr.wasClosed() && arr.data() != null) {
                    attachedBuffers.put(arr.data(), Boolean.TRUE);
                }
            }
        }
        int released = 0;
        for (INDArray arr : weights.values()) {
            if (arr == null || arr.wasClosed()) {
                continue;
            }
            org.nd4j.linalg.api.buffer.DataBuffer buf = arr.data();
            if (buf == null || !attachedBuffers.containsKey(buf)) {
                arr.close();
                released++;
            }
        }
        weights.clear();
        if (released > 0) {
            log.info("Released {} superseded raw SafeTensors tensor(s) after graph build", released);
        }
    }

    /**
     * Load SafeTensors model config from {@code params.json} (Mistral native format) and/or
     * {@code config.json} (HuggingFace format). When both exist (e.g., NemoChonk NVFP4-Spark with a
     * minimal {@code config.json} architecture shim alongside {@code params.json}), {@code config.json}
     * keys are merged on top of {@code params.json}.
     */
    private static Map<String, Object> loadModelConfig(File modelDir) throws IOException {
        File paramsFile = new File(modelDir, "params.json");
        File configFile = new File(modelDir, "config.json");
        if (!paramsFile.isFile() && !configFile.isFile()) {
            return null;
        }
        Map<String, Object> merged = new LinkedHashMap<>();
        if (paramsFile.isFile()) {
            Map<String, Object> params = parseConfigJson(paramsFile);
            if (params != null) {
                merged.putAll(params);
            }
        }
        if (configFile.isFile()) {
            Map<String, Object> cfg = parseConfigJson(configFile);
            if (cfg != null) {
                merged.putAll(cfg);
            }
        }
        return merged;
    }

    private static Map<String, Object> parseConfigJson(File configFile) throws IOException {
        try (Reader reader = new InputStreamReader(new FileInputStream(configFile), StandardCharsets.UTF_8)) {
            return GSON.fromJson(reader, CONFIG_MAP_TYPE);
        } catch (RuntimeException e) {
            throw new IOException("Failed to parse SafeTensors config.json: " + configFile, e);
        }
    }

    static List<File> resolveShardFiles(File modelDir, List<File> manifestFiles, File inputFile) throws IOException {
        if (modelDir != null && modelDir.isDirectory()) {
            File indexFile = new File(modelDir, "model.safetensors.index.json");
            if (!indexFile.isFile()) {
                File consolidatedIndex = new File(modelDir, "consolidated.safetensors.index.json");
                if (consolidatedIndex.isFile()) {
                    indexFile = consolidatedIndex;
                }
            }
            if (inputFile != null && inputFile.isFile() && inputFile.getName().endsWith(".index.json")) {
                indexFile = inputFile;
            }
            if (indexFile.isFile()) {
                List<File> indexed = parseIndexShardFiles(modelDir, indexFile);
                if (!indexed.isEmpty()) {
                    return indexed;
                }
            }
        }

        if (manifestFiles != null && !manifestFiles.isEmpty()) {
            return manifestFiles;
        }

        if (inputFile != null && inputFile.isFile()) {
            Matcher matcher = SHARD_NAME_PATTERN.matcher(inputFile.getName());
            if (matcher.matches() && modelDir != null && modelDir.isDirectory()) {
                String prefix = matcher.group(1);
                String total = matcher.group(3);
                Pattern siblingPattern = Pattern.compile(
                        "^" + Pattern.quote(prefix) + "-(\\d+)-of-" + Pattern.quote(total) + "\\.safetensors$");
                File[] matches = modelDir.listFiles((dir, name) -> siblingPattern.matcher(name).matches());
                if (matches != null && matches.length > 0) {
                    Arrays.sort(matches, Comparator.comparing(File::getName));
                    return Arrays.asList(matches);
                }
            }
            return Collections.singletonList(inputFile);
        }

        if (modelDir != null && modelDir.isDirectory()) {
            File[] all = modelDir.listFiles((dir, name) -> name.endsWith(".safetensors"));
            if (all != null && all.length > 0) {
                Arrays.sort(all, Comparator.comparing(File::getName));
                return Arrays.asList(all);
            }
        }

        return Collections.emptyList();
    }

    private static List<File> parseIndexShardFiles(File modelDir, File indexFile) throws IOException {
        try (Reader reader = new InputStreamReader(new FileInputStream(indexFile), StandardCharsets.UTF_8)) {
            JsonObject root = GSON.fromJson(reader, JsonObject.class);
            if (root == null) {
                return Collections.emptyList();
            }
            JsonElement wmElem = root.get("weight_map");
            if (wmElem == null || !wmElem.isJsonObject()) {
                return Collections.emptyList();
            }
            JsonObject weightMap = wmElem.getAsJsonObject();
            Set<String> shardNames = new LinkedHashSet<>();
            for (Map.Entry<String, JsonElement> entry : weightMap.entrySet()) {
                if (entry.getValue() != null && entry.getValue().isJsonPrimitive()) {
                    shardNames.add(entry.getValue().getAsString());
                }
            }
            List<String> sortedNames = new ArrayList<>(shardNames);
            Collections.sort(sortedNames);
            List<File> files = new ArrayList<>(sortedNames.size());
            for (String shardName : sortedNames) {
                File shard = new File(modelDir, shardName);
                if (!shard.isFile()) {
                    throw new IOException("Missing SafeTensors shard referenced by " + indexFile.getName()
                            + ": " + shard.getAbsolutePath());
                }
                files.add(shard);
            }
            return files;
        } catch (RuntimeException e) {
            throw new IOException("Failed to parse SafeTensors index file: " + indexFile, e);
        }
    }

    private static Map<String, INDArray> loadFilteredWeights(List<File> shardFiles,
                                                             SafeTensorsArchitecture arch,
                                                             Map<String, Object> modelConfig) throws IOException {
        Map<String, INDArray> weights = new LinkedHashMap<>();
        int skipped = 0;
        int shardTotal = shardFiles.size();
        for (int i = 0; i < shardTotal; i++) {
            File shard = shardFiles.get(i);
            long shardStart = System.currentTimeMillis();
            int loadedInShard = 0;
            try (SafeTensorsReader reader = SafeTensorsReader.open(shard)) {
                for (String name : reader.getTensorNames()) {
                    if (!arch.shouldLoadTensor(name, modelConfig)) {
                        skipped++;
                        continue;
                    }
                    weights.put(name, reader.readTensor(name));
                    loadedInShard++;
                }
            }
            if (shardTotal > 1) {
                log.info("Loaded SafeTensors shard {}/{}: {} ({} tensors in {}ms)",
                        i + 1, shardTotal, shard.getName(), loadedInShard,
                        System.currentTimeMillis() - shardStart);
            }
        }
        if (skipped > 0) {
            log.info("Skipped {} unused tensor(s) for architecture '{}'", skipped, arch.getName());
        }
        return weights;
    }

    private static Map<String, INDArray> loadFilteredVisionWeights(List<File> shardFiles,
                                                                   SafeTensorsArchitecture arch,
                                                                   Map<String, Object> modelConfig) throws IOException {
        Map<String, INDArray> weights = new LinkedHashMap<>();
        int skipped = 0;
        int shardTotal = shardFiles.size();
        for (int i = 0; i < shardTotal; i++) {
            File shard = shardFiles.get(i);
            long shardStart = System.currentTimeMillis();
            int loadedInShard = 0;
            try (SafeTensorsReader reader = SafeTensorsReader.open(shard)) {
                for (String name : reader.getTensorNames()) {
                    if (!arch.shouldLoadVisionTensor(name, modelConfig)) {
                        skipped++;
                        continue;
                    }
                    weights.put(name, reader.readTensor(name));
                    loadedInShard++;
                }
            }
            if (shardTotal > 1) {
                log.info("Loaded vision SafeTensors shard {}/{}: {} ({} tensors in {}ms)",
                        i + 1, shardTotal, shard.getName(), loadedInShard,
                        System.currentTimeMillis() - shardStart);
            }
        }
        if (skipped > 0) {
            log.info("Skipped {} non-vision tensor(s) for architecture '{}'", skipped, arch.getName());
        }
        return weights;
    }

    @Override
    public Map<String, SameDiff> loadPipeline(ModelManifest manifest, LoadConfig config) throws IOException {
        Map<String, SameDiff> components = new LinkedHashMap<>();

        if (!manifest.isPipeline()) {
            components.put("model", loadModel(manifest, config));
            return components;
        }

        ModelIndex modelIndex = manifest.getModelIndex();
        if (modelIndex == null) {
            throw new IOException("Pipeline manifest has no model index");
        }

        for (String componentName : modelIndex.getComponentNames()) {
            ModelManifest componentManifest = manifest.getComponent(componentName);
            if (componentManifest != null) {
                try {
                    log.info("Loading pipeline component: {}", componentName);
                    SameDiff componentModel = loadModel(componentManifest, config);
                    components.put(componentName, componentModel);
                } catch (Exception e) {
                    log.warn("Failed to load component '{}': {}", componentName, e.getMessage());
                }
            }
        }

        return components;
    }

    private void loadWeightsIntoSameDiff(SameDiff sd, File file, LoadConfig config) throws IOException {
        try (SafeTensorsReader reader = SafeTensorsReader.open(file)) {
            Map<String, INDArray> tensors = reader.readAllTensors();

            for (Map.Entry<String, INDArray> entry : tensors.entrySet()) {
                String name = normalizeVariableName(entry.getKey());
                INDArray value = entry.getValue();

                if (config != null && config.convertToFloat32() && value.dataType() != DataType.FLOAT) {
                    value = value.castTo(DataType.FLOAT);
                }

                sd.constant(name, value);
                log.trace("Added variable: {} with shape {}", name, Arrays.toString(value.shape()));
            }
        }
    }

    private String normalizeVariableName(String name) {
        return name.replace("/", "_").replace(".", "_").replace(":", "_");
    }

    public static Map<String, INDArray> loadWeights(File file) throws IOException {
        return SafeTensorsReader.loadFile(file);
    }

    public static Map<String, INDArray> loadWeights(List<File> files) throws IOException {
        return SafeTensorsReader.loadFiles(files);
    }

    public static SafeTensorsHeader inspectFile(File file) throws IOException {
        return SafeTensorsHeader.fromFile(file);
    }
}
