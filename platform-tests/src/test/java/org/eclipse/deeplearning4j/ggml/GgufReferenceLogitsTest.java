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

package org.eclipse.deeplearning4j.ggml;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.generation.DecoderInputBuilder;
import org.eclipse.deeplearning4j.llm.generation.ModelIOConfig;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.GGMLImportException;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Logits of the nd4j GGUF import against llama.cpp on the same GGUF file and token ids.
 *
 * <p>{@code platform-tests/llamacpp_reference_logits.py} writes, per model, the token ids of a fixed multi-sentence
 * prompt and llama.cpp's logits at every position into
 * {@code <model cache>/reference-logits/<gguf name>.reflogits}, together with llama.cpp's rope type for the
 * architecture (NORM pairs adjacent dimensions, NEOX/MROPE/IMROPE pair dimension i with i + n_rot/2). Position 0 is
 * rotation invariant, so a wrong rope pairing or frequency only shows at later positions; every position is
 * compared.
 *
 * <p>Both sides read the same quantized weights. llama.cpp's CPU dot products quantize activations to 8 bits, so
 * the expected disagreement is of the order of Q8 activation rounding: per position the KL divergence of the nd4j
 * distribution from llama.cpp's stays below {@value #MAX_KL} (mean below {@value #MAX_MEAN_KL}) and the argmax
 * agrees wherever llama.cpp's top two logits are at least {@value #TOP1_MARGIN} apart. A wrong rope pairing moves
 * later positions by whole nats.
 *
 * <p>Models without both the GGUF and its reference file are skipped. Generate references with
 * <pre>
 * cd platform-tests && python3 llamacpp_reference_logits.py ~/.cache/dl4j-llm-models/Qwen3.5-0.8B-Q8_0.gguf ...
 * cd platform-tests && /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
 *   -Dtest=GgufReferenceLogitsTest 2>&1 | tee /tmp/gguf-reference-logits.log
 * </pre>
 */
@Slf4j
public class GgufReferenceLogitsTest {

    private static final int MAGIC = 0x31474C52;
    private static final double MAX_KL = 0.05;
    private static final double MAX_MEAN_KL = 0.01;
    private static final double TOP1_MARGIN = 0.5;

    private static final String CACHE = LLMModelDownloader.getCacheDir().getAbsolutePath();
    private static final String KOMPILE_MODELS = System.getProperty("user.home") + "/.kompile/models";

    static Stream<String> models() {
        return Stream.of(
                CACHE + "/Qwen3.5-0.8B-Q8_0.gguf",
                CACHE + "/Qwen3.5-0.8B-Q4_K_M.gguf",
                KOMPILE_MODELS + "/chat/qwen2.5-0.5b-instruct-fp16.gguf",
                CACHE + "/gemma-3-1b-it-Q4_K_M.gguf",
                CACHE + "/LFM2-350M-Extract-F16.gguf",
                KOMPILE_MODELS + "/llm-ggmls/supra-50m-instruct/Supra-50M-f16.gguf");
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("models")
    void logitsMatchLlamaCpp(String ggufPath) throws IOException, GGMLImportException {
        File gguf = new File(ggufPath);
        File referenceFile = new File(CACHE + "/reference-logits/" + gguf.getName() + ".reflogits");
        assumeTrue(gguf.isFile(), "GGUF not present: " + gguf);
        assumeTrue(referenceFile.isFile(), "llama.cpp reference not present: " + referenceFile
                + " (run platform-tests/llamacpp_reference_logits.py)");
        Reference reference = Reference.read(referenceFile);

        SameDiff model = GGMLModelImport.importModel(gguf.getAbsolutePath(), ConversionOptions.forInference());
        String logitsName = model.outputs().contains("logits") ? "logits" : ModelIOConfig.findLogitsOutputName(model);
        assertNotNull(logitsName, "no logits output in " + model.outputs());

        INDArray ids = Nd4j.createFromArray(reference.tokens).reshape(1, reference.tokens.length);
        Map<String, INDArray> inputs = DecoderInputBuilder.buildScoringInputMap(model, ids);
        INDArray logits = model.output(inputs, logitsName).get(logitsName).castTo(DataType.DOUBLE);

        int positions = reference.tokens.length;
        long vocab = logits.size(logits.rank() - 1);
        assertTrue(vocab >= reference.vocab, "nd4j vocab " + vocab + " smaller than llama.cpp's " + reference.vocab);
        int first;
        if (logits.rank() == 3) {
            assertEquals(positions, logits.size(1), "positions in " + logitsName + " " + logits.shapeInfoToString());
            first = 0;
        } else {
            // A last-position graph still exercises RoPE at position tokens-1.
            first = positions - 1;
        }
        INDArray rows = logits.reshape(-1, vocab);

        List<String> failures = new ArrayList<>();
        double klSum = 0;
        for (int p = first; p < positions; p++) {
            double[] actual = Arrays.copyOf(rows.getRow(rows.rows() == 1 ? 0 : p).dup().data().asDouble(),
                    reference.vocab);
            double[] expected = reference.row(p);
            double kl = klDivergence(expected, actual);
            klSum += kl;
            int expectedTop = argmax(expected);
            int actualTop = argmax(actual);
            double margin = expected[expectedTop] - secondLargest(expected, expectedTop);
            log.info("{} position {} token {}: KL {} llama.cpp top {} ({} margin) nd4j top {}",
                    gguf.getName(), p, reference.tokens[p], String.format("%.5f", kl), expectedTop,
                    String.format("%.3f", margin), actualTop);
            if (kl > MAX_KL)
                failures.add("position " + p + ": KL " + kl + " > " + MAX_KL);
            if (margin >= TOP1_MARGIN && expectedTop != actualTop)
                failures.add("position " + p + ": argmax " + actualTop + " != llama.cpp " + expectedTop
                        + " (margin " + margin + ")");
        }
        double meanKl = klSum / (positions - first);
        log.info("{} (llama.cpp rope type {}): mean KL {} over {} positions", gguf.getName(), reference.ropeType,
                String.format("%.5f", meanKl), positions - first);
        if (meanKl > MAX_MEAN_KL)
            failures.add("mean KL " + meanKl + " > " + MAX_MEAN_KL);
        assertTrue(failures.isEmpty(), gguf.getName() + " (llama.cpp rope type " + reference.ropeType + ") differs "
                + "from llama.cpp:\n" + String.join("\n", failures));
    }

    /** KL(softmax(expected) || softmax(actual)) in double precision. */
    private static double klDivergence(double[] expected, double[] actual) {
        double[] logP = logSoftmax(expected);
        double[] logQ = logSoftmax(actual);
        double kl = 0;
        for (int i = 0; i < logP.length; i++)
            kl += Math.exp(logP[i]) * (logP[i] - logQ[i]);
        return Math.max(kl, 0);
    }

    private static double[] logSoftmax(double[] logits) {
        double max = Double.NEGATIVE_INFINITY;
        for (double l : logits)
            max = Math.max(max, l);
        double sum = 0;
        for (double l : logits)
            sum += Math.exp(l - max);
        double logSum = max + Math.log(sum);
        double[] out = new double[logits.length];
        for (int i = 0; i < logits.length; i++)
            out[i] = logits[i] - logSum;
        return out;
    }

    private static int argmax(double[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++)
            if (values[i] > values[best])
                best = i;
        return best;
    }

    private static double secondLargest(double[] values, int exclude) {
        double second = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < values.length; i++)
            if (i != exclude)
                second = Math.max(second, values[i]);
        return second;
    }

    private static final class Reference {
        final int ropeType;
        final int vocab;
        final int[] tokens;
        final float[] logits;

        private Reference(int ropeType, int vocab, int[] tokens, float[] logits) {
            this.ropeType = ropeType;
            this.vocab = vocab;
            this.tokens = tokens;
            this.logits = logits;
        }

        static Reference read(File file) throws IOException {
            ByteBuffer buffer = ByteBuffer.wrap(Files.readAllBytes(file.toPath())).order(ByteOrder.LITTLE_ENDIAN);
            assertEquals(MAGIC, buffer.getInt(), "not a reference-logits file: " + file);
            int ropeType = buffer.getInt();
            int count = buffer.getInt();
            int vocab = buffer.getInt();
            int[] tokens = new int[count];
            for (int i = 0; i < count; i++)
                tokens[i] = buffer.getInt();
            float[] logits = new float[count * vocab];
            buffer.asFloatBuffer().get(logits);
            return new Reference(ropeType, vocab, tokens, logits);
        }

        double[] row(int position) {
            double[] row = new double[vocab];
            for (int v = 0; v < vocab; v++)
                row[v] = logits[position * vocab + v];
            return row;
        }
    }
}
