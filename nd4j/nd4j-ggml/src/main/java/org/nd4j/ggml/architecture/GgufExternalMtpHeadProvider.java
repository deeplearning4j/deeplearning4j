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

package org.nd4j.ggml.architecture;

import org.nd4j.autodiff.samediff.ExternalMtpHeadProvider;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.convert.GGMLToSameDiffConverter;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.format.GGUFReader;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * {@link ExternalMtpHeadProvider} for standalone {@code .gguf} MTP / EAGLE-1/2 / EAGLE-3
 * sidecar head files.
 */
public class GgufExternalMtpHeadProvider implements ExternalMtpHeadProvider {

    @Override
    public boolean supports(Path headPath) {
        if (headPath == null || !Files.isRegularFile(headPath)) {
            return false;
        }
        return headPath.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".gguf");
    }

    @Override
    public InjectionResult inject(SameDiff targetDecoder, Path headPath) throws IOException {
        DataType dtype = TargetHiddenTapper.inferWorkingDtype(targetDecoder);
        try (GGUFReader reader = new GGUFReader(headPath.toFile())) {
            GGMLMetadata meta = reader.getMetadata();
            GGMLToSameDiffConverter converter = new GGMLToSameDiffConverter(
                    ConversionOptions.builder().targetDataType(dtype).build());
            Map<String, INDArray> raw = converter.loadWeightsFromGGUF(reader, reader.readTensorInfos(), null);
            Map<String, INDArray> normalized = normalizeGgufHeadKeys(raw);
            ArchitectureConfig cfg = buildConfigFromGgufMetadata(meta);
            return ExternalMtpGraphBuilder.inject(targetDecoder, normalized, cfg, null);
        } catch (IOException e) {
            throw e;
        } catch (Exception e) {
            throw new IOException("Failed to inject GGUF external MTP head from " + headPath + ": " + e.getMessage(), e);
        }
    }

    static Map<String, INDArray> normalizeGgufHeadKeys(Map<String, INDArray> raw) {
        Map<String, INDArray> out = new LinkedHashMap<>();
        // Locate the first block index present in the GGUF (either blk.0.* or blk.<N>.*)
        int firstBlk = -1;
        for (String key : raw.keySet()) {
            if (key.startsWith("blk.")) {
                int dot = key.indexOf('.', 4);
                if (dot > 4) {
                    try {
                        int idx = Integer.parseInt(key.substring(4, dot));
                        if (firstBlk < 0 || idx < firstBlk) firstBlk = idx;
                    } catch (NumberFormatException ignored) {
                    }
                }
            }
        }
        String srcBlkPrefix = firstBlk >= 0 ? ("blk." + firstBlk + ".") : null;
        for (Map.Entry<String, INDArray> e : raw.entrySet()) {
            String k = e.getKey();
            if (srcBlkPrefix != null && k.startsWith(srcBlkPrefix)) {
                out.put("blk.0." + k.substring(srcBlkPrefix.length()), e.getValue());
            } else if ("output.weight".equals(k)) {
                out.put("lm_head.weight", e.getValue());
            } else if ("output_norm.weight".equals(k)) {
                out.put("norm.weight", e.getValue());
            } else if ("token_embd.weight".equals(k)) {
                out.put("embed_tokens.weight", e.getValue());
            } else {
                out.put(k, e.getValue());
            }
        }
        return out;
    }

    private static ArchitectureConfig buildConfigFromGgufMetadata(GGMLMetadata meta) {
        if (meta == null) return null;
        return ArchitectureConfig.builder()
                .numAttentionHeads(meta.getNumAttentionHeads())
                .numKVHeads(meta.getNumKVHeads())
                .headDim(meta.getAttentionKeyLength())
                .intermediateSize(meta.getIntermediateSize())
                .layerNormEpsilon(meta.getLayerNormEpsilon() > 0f
                        ? meta.getLayerNormEpsilon() : 1e-6f)
                .ropeFreqBase(meta.getRopeFreqBase() > 0f ? meta.getRopeFreqBase() : 10000.0f)
                .ropeDimensionCount(meta.getRopeDimensionCount())
                .ropeType(meta.getRopeType())
                .build();
    }
}
