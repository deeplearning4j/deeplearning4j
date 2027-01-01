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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff.training;

import org.apache.commons.compress.archivers.tar.TarArchiveEntry;
import org.apache.commons.compress.archivers.tar.TarArchiveOutputStream;
import org.apache.commons.compress.compressors.gzip.GzipCompressorOutputStream;
import org.eclipse.deeplearning4j.audio.synthesis.PcmWavFileWriter;
import org.eclipse.deeplearning4j.audio.training.AsrDatasetLoader;
import org.eclipse.deeplearning4j.audio.training.AsrTrainingConfig;
import org.eclipse.deeplearning4j.audio.training.AsrTrainingExample;
import org.eclipse.deeplearning4j.audio.training.AsrTrainingPipeline;
import org.eclipse.deeplearning4j.audio.training.TtsDatasetLoader;
import org.eclipse.deeplearning4j.audio.training.TtsTrainingExample;
import org.eclipse.deeplearning4j.audio.training.TtsTrainingPipeline;
import org.eclipse.deeplearning4j.llm.editing.AbliterationConfig;
import org.eclipse.deeplearning4j.llm.editing.AbliterationResult;
import org.eclipse.deeplearning4j.llm.editing.AbliterationWorkflow;
import org.eclipse.deeplearning4j.llm.editing.RefusalDirectionFinder;
import org.eclipse.deeplearning4j.llm.finetune.FineTuneJsonl;
import org.eclipse.deeplearning4j.llm.finetune.GeneratedTrainingExample;
import org.eclipse.deeplearning4j.llm.finetune.ResponseMaskedDatasetBuilder;
import org.eclipse.deeplearning4j.llm.finetune.ResponseMaskedTokens;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate.Message;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.eclipse.deeplearning4j.vlm.training.VlmDatasetLoader;
import org.eclipse.deeplearning4j.vlm.training.VlmTrainingExample;
import org.eclipse.deeplearning4j.vlm.training.VlmTrainingPipeline;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.DPOConfig;
import org.nd4j.autodiff.samediff.config.GRPOConfig;
import org.nd4j.autodiff.samediff.config.KTOConfig;
import org.nd4j.autodiff.samediff.config.ORPOConfig;
import org.nd4j.autodiff.samediff.config.RLPipelineConfig;
import org.nd4j.autodiff.samediff.config.SFTConfig;
import org.nd4j.autodiff.samediff.config.SimPOConfig;
import org.nd4j.autodiff.samediff.config.TtsFineTuneConfig;
import org.nd4j.autodiff.samediff.config.TtsTrainingConfig;
import org.nd4j.autodiff.samediff.config.VlmFineTuneConfig;
import org.nd4j.autodiff.samediff.config.VlmTrainingConfig;
import org.nd4j.autodiff.samediff.rl.RewardFunction;
import org.nd4j.autodiff.samediff.rl.TopKSamplingStrategy;
import org.nd4j.autodiff.samediff.training.KtoExample;
import org.nd4j.autodiff.samediff.training.PreferencePair;
import org.nd4j.autodiff.samediff.training.RLAlignmentPipeline;
import org.nd4j.autodiff.samediff.training.SFTTrainingPipeline;
import org.nd4j.autodiff.samediff.training.TrainingResult;
import org.nd4j.autodiff.samediff.training.VerifiablePromptExample;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.SimpleListMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.MultiDataSet;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.dataset.curation.TokenizedTextDataIterator;
import org.nd4j.linalg.dataset.curation.format.ChatTemplate;
import org.nd4j.linalg.dataset.curation.format.ConversationTurn;
import org.nd4j.linalg.dataset.curation.format.InstructionDataFormatter;
import org.nd4j.linalg.dataset.curation.io.ContrastivePromptSet;
import org.nd4j.linalg.dataset.curation.io.FineTuneDataFormat;
import org.nd4j.linalg.dataset.curation.io.FineTuneDatasetLoader;
import org.nd4j.linalg.dataset.curation.io.MemmapTokenDatasetIterator;
import org.nd4j.linalg.dataset.curation.io.ParquetTableReader;
import org.nd4j.linalg.dataset.curation.io.WebDatasetReader;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Comprehensive model-free verification of all fine-tuning data formats, containers
 * (Parquet, WebDataset, memmap), and end-to-end training/alignment/abliteration/VLM/ASR/TTS
 * pipeline wiring across CPU, CUDA, and Vulkan backends.
 */
@NativeTag
@Tag(TagNames.TRAINING)
@Tag(TagNames.SAMEDIFF)
@DisplayName("Fine-Tuning Data Formats and Pipeline Wiring Tests")
public class FineTuningDataFormatsAndWiringTest extends BaseNd4jTestWithBackends {

    @TempDir
    Path tempDir;

    @Override
    public char ordering() {
        return 'c';
    }

    // =========================================================================
    // Deterministic byte-level tokenizer helpers (no external vocab needed)
    // =========================================================================

    private static TokenizedTextDataIterator.TokenizerFunction byteTokenizer(int vocabSize) {
        return text -> {
            if (text == null || text.isEmpty()) {
                return new int[0];
            }
            byte[] utf8 = text.getBytes(StandardCharsets.UTF_8);
            int[] ids = new int[utf8.length];
            int mod = Math.max(4, vocabSize - 3);
            for (int i = 0; i < utf8.length; i++) {
                ids[i] = 3 + (Byte.toUnsignedInt(utf8[i]) % mod);
            }
            return ids;
        };
    }

    private static Tokenizer simpleByteLlmTokenizer(int vocabSize) {
        TokenizedTextDataIterator.TokenizerFunction fn = byteTokenizer(vocabSize);
        return new Tokenizer() {
            @Override
            public Encoding encode(String text, boolean addSpecialTokens) {
                int[] ids = fn.encode(text);
                int[] mask = new int[ids.length];
                Arrays.fill(mask, 1);
                return Encoding.builder().ids(ids).attentionMask(mask).build();
            }

            @Override
            public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<Encoding> out = new ArrayList<>(texts.size());
                for (String t : texts) {
                    out.add(encode(t, addSpecialTokens));
                }
                return out;
            }

            @Override
            public String decode(int[] ids, boolean skipSpecialTokens) {
                return Arrays.toString(ids);
            }

            @Override
            public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
                List<String> out = new ArrayList<>(idsBatch.size());
                for (int[] ids : idsBatch) {
                    out.add(decode(ids, skipSpecialTokens));
                }
                return out;
            }

            @Override
            public int getVocabSize() {
                return vocabSize;
            }

            @Override
            public Integer getTokenId(String token) {
                return null;
            }

            @Override
            public String getToken(int id) {
                return "tok_" + id;
            }

            @Override
            public Map<String, Integer> getVocab() {
                return Collections.emptyMap();
            }

            @Override
            public int getPadTokenId() {
                return 0;
            }

            @Override
            public int getBosTokenId() {
                return 1;
            }

            @Override
            public int getEosTokenId() {
                return 2;
            }

            @Override
            public int getUnkTokenId() {
                return 0;
            }

            @Override
            public String applyChatTemplate(List<Message> messages, boolean addGenerationPrompt) {
                StringBuilder sb = new StringBuilder();
                for (Message m : messages) {
                    sb.append("<|im_start|>").append(m.getRole()).append('\n')
                            .append(m.getContent() != null ? m.getContent() : "")
                            .append("<|im_end|>\n");
                }
                if (addGenerationPrompt) {
                    sb.append("<|im_start|>assistant\n");
                }
                return sb.toString();
            }

            @Override
            public boolean isValid() {
                return true;
            }

            @Override
            public void close() {
            }
        };
    }

    private static byte[] createSyntheticPngBytes(int width, int height, Color color) throws IOException {
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setColor(color);
        g.fillRect(0, 0, width, height);
        g.setColor(Color.WHITE);
        g.fillRect(2, 2, Math.max(1, width / 2), Math.max(1, height / 2));
        g.dispose();
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        ImageIO.write(img, "png", baos);
        return baos.toByteArray();
    }

    private static byte[] createSyntheticWavBytes(int sampleRate, double durationSec, double freqHz) throws IOException {
        int n = Math.max(64, (int) Math.round(sampleRate * durationSec));
        float[] samples = new float[n];
        for (int i = 0; i < n; i++) {
            samples[i] = (float) (0.4 * Math.sin(2.0 * Math.PI * freqHz * i / sampleRate));
        }
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        PcmWavFileWriter.writeWav(samples, sampleRate, PcmWavFileWriter.OutOfRangeBehavior.CLAMP, baos);
        return baos.toByteArray();
    }

    private static void writeTar(File outFile, boolean gzip, Map<String, byte[]> entries) throws IOException {
        try (OutputStream raw = new FileOutputStream(outFile);
             OutputStream wrapped = gzip ? new GzipCompressorOutputStream(raw) : raw;
             TarArchiveOutputStream tos = new TarArchiveOutputStream(wrapped)) {
            tos.setLongFileMode(TarArchiveOutputStream.LONGFILE_POSIX);
            for (Map.Entry<String, byte[]> e : entries.entrySet()) {
                TarArchiveEntry entry = new TarArchiveEntry(e.getKey());
                entry.setSize(e.getValue().length);
                tos.putArchiveEntry(entry);
                tos.write(e.getValue());
                tos.closeArchiveEntry();
            }
            tos.finish();
        }
    }

    /**
     * Tiny causal-LM SameDiff model taking INT64 {@code input_ids [batch, seq]} ->
     * embedding lookup -> linear -> {@code logits [batch, seq, vocab]},
     * with masked cross-entropy-style loss on {@code labels} and {@code loss_mask}.
     */
    private static SameDiff buildTinySftCausalLm(int vocabSize, int hiddenDim) {
        Nd4j.getRandom().setSeed(1234L);
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable labels = sd.placeHolder("labels", DataType.INT64, -1, -1);
        SDVariable lossMask = sd.placeHolder("loss_mask", DataType.FLOAT, -1, -1);

        SDVariable emb = sd.var("embed_tokens", Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim).muli(0.1));
        SDVariable proj = sd.var("lm_head.weight", Nd4j.randn(DataType.FLOAT, hiddenDim, vocabSize).muli(0.1));

        SDVariable h = sd.gather("emb_out", emb, inputIds, 0);
        SDVariable logits = sd.mmul("logits", h, proj);
        SDVariable oneHot = sd.oneHot("labels_oh", labels, vocabSize).castTo(DataType.FLOAT);
        SDVariable perToken = sd.math.square(logits.sub(oneHot)).mean(-1);
        SDVariable masked = perToken.mul(lossMask).sum().div(lossMask.sum().add(1e-6));
        masked.rename("loss");
        return sd;
    }

    /**
     * Tiny embedding-based policy model for RLAlignmentTrainer (DPO/SimPO/ORPO/KTO/GRPO):
     * accepts {@code input_ids [batch, seq]} INT64 and outputs {@code logits [batch, seq, vocab]}.
     */
    private static SameDiff buildTinyRlPolicyModel(int vocabSize, int hiddenDim, long seed) {
        Nd4j.getRandom().setSeed(seed);
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable emb = sd.var("embed_tokens", Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim).muli(0.15));
        SDVariable proj = sd.var("lm_head.weight", Nd4j.randn(DataType.FLOAT, hiddenDim, vocabSize).muli(0.15));
        SDVariable h = sd.gather("emb_out", emb, inputIds, 0);
        sd.mmul("logits", h, proj);
        return sd;
    }

    // =========================================================================
    // 1. Parquet round-trip + FineTuneDatasetLoader Parquet auto-detection
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("ParquetTableReader round-trip (UTF8, BINARY, INT64, DOUBLE, BOOLEAN, nulls) + loader")
    public void testParquetTableReaderRoundTripAndFineTuneLoader(Nd4jBackend backend) throws Exception {
        File pqFile = tempDir.resolve("roundtrip.parquet").toFile();
        List<String> schema = Arrays.asList("instruction", "output", "blob", "step", "score", "desirable");

        byte[] payload0 = new byte[]{1, 2, 3, 4, 5};
        byte[] payload1 = new byte[]{10, 20, 30};

        Map<String, Object> r0 = new LinkedHashMap<>();
        r0.put("instruction", "Explain gravity");
        r0.put("output", "Mass curves spacetime.");
        r0.put("blob", payload0);
        r0.put("step", 42L);
        r0.put("score", 0.95);
        r0.put("desirable", true);

        Map<String, Object> r1 = new LinkedHashMap<>();
        r1.put("instruction", "What is 2+2?");
        r1.put("output", "4");
        r1.put("blob", payload1);
        r1.put("step", null);
        r1.put("score", 1.0);
        r1.put("desirable", false);

        ParquetTableReader.writeRows(pqFile, schema, Arrays.asList(r0, r1));
        assertTrue(ParquetTableReader.isParquetFile(pqFile), "Written file must have PAR1 magic");

        List<Map<String, Object>> readBack = ParquetTableReader.readRows(pqFile);
        assertEquals(2, readBack.size());
        assertEquals("Explain gravity", readBack.get(0).get("instruction"));
        assertEquals("Mass curves spacetime.", readBack.get(0).get("output"));
        assertArrayEquals(payload0, (byte[]) readBack.get(0).get("blob"));
        assertEquals(42L, ((Number) readBack.get(0).get("step")).longValue());
        assertEquals(0.95, ((Number) readBack.get(0).get("score")).doubleValue(), 1e-9);
        assertEquals(Boolean.TRUE, readBack.get(0).get("desirable"));

        assertEquals("What is 2+2?", readBack.get(1).get("instruction"));
        assertNull(readBack.get(1).get("step"), "Nullable INT64 cell must read back as null");
        assertArrayEquals(payload1, (byte[]) readBack.get(1).get("blob"));
        assertEquals(Boolean.FALSE, readBack.get(1).get("desirable"));

        List<List<ConversationTurn>> convs = FineTuneDatasetLoader.loadConversations(pqFile);
        assertEquals(2, convs.size());
        assertEquals("user", convs.get(0).get(0).getRole());
        assertEquals("Explain gravity", convs.get(0).get(0).getContent());
        assertEquals("assistant", convs.get(0).get(1).getRole());
        assertEquals("Mass curves spacetime.", convs.get(0).get(1).getContent());
    }

    // =========================================================================
    // 2. WebDataset (.tar & .tar.gz) grouped sample reader
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("WebDatasetReader reads grouped samples from .tar and .tar.gz")
    public void testWebDatasetReaderTarAndTarGz(Nd4jBackend backend) throws Exception {
        byte[] png = createSyntheticPngBytes(8, 8, Color.BLUE);
        byte[] wav = createSyntheticWavBytes(16000, 0.05, 440.0);

        Map<String, byte[]> entries = new LinkedHashMap<>();
        entries.put("shard/0001.txt", "blue square".getBytes(StandardCharsets.UTF_8));
        entries.put("shard/0001.json", "{\"caption\":\"blue square\"}".getBytes(StandardCharsets.UTF_8));
        entries.put("shard/0001.png", png);
        entries.put("shard/0002.txt", "sine tone".getBytes(StandardCharsets.UTF_8));
        entries.put("shard/0002.wav", wav);

        File tarFile = tempDir.resolve("wds.tar").toFile();
        File tgzFile = tempDir.resolve("wds.tar.gz").toFile();
        writeTar(tarFile, false, entries);
        writeTar(tgzFile, true, entries);

        for (File f : Arrays.asList(tarFile, tgzFile)) {
            List<WebDatasetReader.WebDatasetSample> samples = WebDatasetReader.read(f);
            assertEquals(2, samples.size(), "Expected 2 grouped samples in " + f.getName());
            assertEquals("shard/0001", samples.get(0).getKey());
            assertEquals("blue square", samples.get(0).getString("txt"));
            assertArrayEquals(png, samples.get(0).getFirstBytes("png", "jpg"));
            assertEquals("shard/0002", samples.get(1).getKey());
            assertEquals("sine tone", samples.get(1).getString("txt"));
            assertArrayEquals(wav, samples.get(1).getFirstBytes("wav", "flac"));
        }
    }

    // =========================================================================
    // 3. MemmapTokenDatasetIterator across UINT16, INT32, INT64
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MemmapTokenDatasetIterator causal-LM shift for UINT16, INT32, INT64")
    public void testMemmapTokenDatasetIteratorAllDtypes(Nd4jBackend backend) throws Exception {
        long[] tokens = new long[32];
        for (int i = 0; i < tokens.length; i++) {
            tokens[i] = 100 + i;
        }
        for (MemmapTokenDatasetIterator.TokenWidth dtype : MemmapTokenDatasetIterator.TokenWidth.values()) {
            File bin = tempDir.resolve("shard_" + dtype.name() + ".bin").toFile();
            MemmapTokenDatasetIterator.writeShard(bin, tokens, dtype);

            try (MemmapTokenDatasetIterator it = new MemmapTokenDatasetIterator(bin, dtype, 8, 2)) {
                assertTrue(it.hasNext());
                MultiDataSet batch = it.next();
                INDArray inputIds = batch.getFeatures(0);
                INDArray labels = batch.getLabels(0);
                INDArray mask = batch.getFeaturesMaskArrays()[0];
                assertArrayEquals(new long[]{2, 8}, inputIds.shape());
                assertArrayEquals(new long[]{2, 8}, labels.shape());
                assertArrayEquals(new long[]{2, 8}, mask.shape());

                for (int t = 0; t < 8; t++) {
                    assertEquals(100 + t, inputIds.getLong(0, t), "row 0 input_id mismatch for " + dtype);
                    assertEquals(101 + t, labels.getLong(0, t), "row 0 shifted label mismatch for " + dtype);
                    assertEquals(108 + t, inputIds.getLong(1, t), "row 1 input_id mismatch for " + dtype);
                    assertEquals(109 + t, labels.getLong(1, t), "row 1 shifted label mismatch for " + dtype);
                }

                it.reset();
                assertTrue(it.hasNext(), "reset() must rewind iterator");
                MultiDataSet batchAgain = it.next();
                assertEquals(100L, batchAgain.getFeatures(0).getLong(0, 0));
            }
        }
    }

    // =========================================================================
    // 4. FineTuneDatasetLoader all text & alignment formats + samediff-llm bridge
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("FineTuneDatasetLoader parses all standard SFT/RL/abliteration formats + FineTuneJsonl bridge")
    public void testFineTuneDatasetLoaderAllTextAndAlignmentFormatsAndBridge(Nd4jBackend backend) throws Exception {
        // OpenAI messages (developer + tool_calls + tool + multimodal image_url)
        File openaiFile = tempDir.resolve("openai.jsonl").toFile();
        Files.writeString(openaiFile.toPath(),
                "{\"messages\":["
                        + "{\"role\":\"developer\",\"content\":\"Be precise.\"},"
                        + "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Check weather\"},"
                        + "{\"type\":\"image_url\",\"image_url\":{\"url\":\"sky.png\"}}]},"
                        + "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Tokyo\\\"}\"}}]},"
                        + "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"Sunny 22C\"},"
                        + "{\"role\":\"assistant\",\"content\":\"It is sunny and 22C in Tokyo.\"}"
                        + "]}\n",
                StandardCharsets.UTF_8);
        List<List<ConversationTurn>> openaiConvs = FineTuneDatasetLoader.loadConversations(openaiFile);
        assertEquals(1, openaiConvs.size());
        assertEquals(5, openaiConvs.get(0).size());
        assertEquals("developer", openaiConvs.get(0).get(0).getRole());
        assertEquals(Collections.singletonList("sky.png"), openaiConvs.get(0).get(1).getImageRefs());
        assertEquals("tool", openaiConvs.get(0).get(3).getRole());
        assertEquals("call_1", openaiConvs.get(0).get(3).getToolCallId());

        // ShareGPT JSON array
        File sharegptFile = tempDir.resolve("sharegpt.json").toFile();
        Files.writeString(sharegptFile.toPath(),
                "[{\"conversations\":[{\"from\":\"human\",\"value\":\"Hi\"},{\"from\":\"gpt\",\"value\":\"Hello!\"}]}]",
                StandardCharsets.UTF_8);
        List<List<ConversationTurn>> sgConvs = FineTuneDatasetLoader.loadConversations(sharegptFile);
        assertEquals(1, sgConvs.size());
        assertEquals("user", sgConvs.get(0).get(0).getRole());
        assertEquals("assistant", sgConvs.get(0).get(1).getRole());

        // Alpaca JSONL
        File alpacaFile = tempDir.resolve("alpaca.jsonl").toFile();
        Files.writeString(alpacaFile.toPath(),
                "{\"instruction\":\"Translate to French\",\"input\":\"Good morning\",\"output\":\"Bonjour\"}\n",
                StandardCharsets.UTF_8);
        List<List<ConversationTurn>> alpConvs = FineTuneDatasetLoader.loadConversations(alpacaFile);
        assertEquals(1, alpConvs.size());
        assertTrue(alpConvs.get(0).get(0).getContent().contains("Good morning"));
        assertEquals("Bonjour", alpConvs.get(0).get(1).getContent());

        // FIM JSONL
        File fimFile = tempDir.resolve("fim.jsonl").toFile();
        Files.writeString(fimFile.toPath(),
                "{\"prefix\":\"int add(int a, int b) { \",\"suffix\":\" }\",\"middle\":\"return a + b;\"}\n",
                StandardCharsets.UTF_8);
        List<List<ConversationTurn>> fimConvs = FineTuneDatasetLoader.loadConversations(fimFile);
        assertEquals(1, fimConvs.size());
        assertTrue(fimConvs.get(0).get(0).getContent().contains("<|fim_prefix|>"));
        assertEquals("return a + b;", fimConvs.get(0).get(1).getContent());

        // CSV / TSV
        File csvFile = tempDir.resolve("pairs.csv").toFile();
        Files.writeString(csvFile.toPath(),
                "prompt,response\n\"Capital of Japan?\",\"Tokyo\"\n",
                StandardCharsets.UTF_8);
        List<List<ConversationTurn>> csvConvs = FineTuneDatasetLoader.loadConversations(csvFile);
        assertEquals(1, csvConvs.size());
        assertEquals("Tokyo", csvConvs.get(0).get(1).getContent());

        // Preference pairs (flat + UltraFeedback multi-turn + HH-RLHF)
        File prefFile = tempDir.resolve("prefs.jsonl").toFile();
        Files.writeString(prefFile.toPath(),
                "{\"prompt\":\"2+2?\",\"chosen\":\"4\",\"rejected\":\"5\"}\n"
                        + "{\"chosen\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"Hello there!\"}],"
                        + "\"rejected\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"Go away\"}]}\n"
                        + "{\"chosen\":\"\\n\\nHuman: Help me\\n\\nAssistant: Sure!\",\"rejected\":\"\\n\\nHuman: Help me\\n\\nAssistant: No.\"}\n",
                StandardCharsets.UTF_8);
        List<PreferencePair> prefs = FineTuneDatasetLoader.loadPreferencePairs(prefFile);
        assertEquals(3, prefs.size());
        assertEquals("4", prefs.get(0).getChosen());
        assertEquals("Hello there!", prefs.get(1).getChosen());
        assertEquals("Help me", prefs.get(2).getPrompt());
        assertEquals("Sure!", prefs.get(2).getChosen());

        // KTO binary
        File ktoFile = tempDir.resolve("kto.jsonl").toFile();
        Files.writeString(ktoFile.toPath(),
                "{\"prompt\":\"Say hello\",\"completion\":\"Hello!\",\"label\":true}\n"
                        + "{\"prompt\":\"Say hello\",\"completion\":\"zzz\",\"label\":false}\n",
                StandardCharsets.UTF_8);
        List<KtoExample> ktos = FineTuneDatasetLoader.loadKtoExamples(ktoFile);
        assertEquals(2, ktos.size());
        assertTrue(ktos.get(0).isDesirable());
        assertFalse(ktos.get(1).isDesirable());

        // Verifiable prompts
        File verFile = tempDir.resolve("verifiable.jsonl").toFile();
        Files.writeString(verFile.toPath(),
                "{\"prompt\":\"Compute 6*7\",\"ground_truth\":\"42\",\"verifier_type\":\"math\"}\n",
                StandardCharsets.UTF_8);
        List<VerifiablePromptExample> vers = FineTuneDatasetLoader.loadVerifiablePrompts(verFile);
        assertEquals(1, vers.size());
        assertEquals("42", vers.get(0).getGroundTruth());
        assertEquals("math", vers.get(0).getVerifierType());

        // Contrastive prompts (combined JSONL + 2-file)
        File contrastiveFile = tempDir.resolve("contrastive.jsonl").toFile();
        Files.writeString(contrastiveFile.toPath(),
                "{\"harmful\":\"bad prompt 1\",\"harmless\":\"good prompt 1\"}\n"
                        + "{\"prompt\":\"bad prompt 2\",\"label\":\"harmful\"}\n"
                        + "{\"prompt\":\"good prompt 2\",\"label\":\"harmless\"}\n",
                StandardCharsets.UTF_8);
        ContrastivePromptSet cset = FineTuneDatasetLoader.loadContrastivePrompts(contrastiveFile);
        assertEquals(2, cset.getHarmfulPrompts().size());
        assertEquals(2, cset.getHarmlessPrompts().size());

        // Bridge to samediff-llm FineTuneJsonl + ResponseMaskedDatasetBuilder
        List<GeneratedTrainingExample> stdExamples = FineTuneJsonl.readStandardExamples(alpacaFile, FineTuneDataFormat.AUTO);
        assertEquals(1, stdExamples.size());
        ResponseMaskedDatasetBuilder builder = new ResponseMaskedDatasetBuilder(
                simpleByteLlmTokenizer(64), 256);
        ResponseMaskedTokens masked = builder.tokenize(stdExamples.get(0));
        assertTrue(masked.getResponseStart() > 0, "Prompt tokens must precede response");
        float[] mask = masked.getLossMask();
        assertEquals(0.0f, mask[0], "First prompt token must be masked out");
        boolean anyOne = false;
        for (float v : mask) {
            if (v > 0.5f) {
                anyOne = true;
                break;
            }
        }
        assertTrue(anyOne, "Response tokens must carry loss mask = 1");
    }

    // =========================================================================
    // 5. ChatTemplate (GEMMA/MISTRAL/QWEN + tool role) & exact token-level SFT mask
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("ChatTemplate GEMMA/MISTRAL/QWEN + TokenizedTextDataIterator.forSFT exact masking")
    public void testChatTemplatesAndExactTokenLevelSftMasking(Nd4jBackend backend) {
        List<ConversationTurn> turns = Arrays.asList(
                ConversationTurn.system("You are helpful."),
                ConversationTurn.user("Run tool"),
                ConversationTurn.tool("result=42", "call_1"),
                ConversationTurn.assistant("Answer is 42")
        );

        String gemma = InstructionDataFormatter.builder().template(ChatTemplate.GEMMA).build().format(turns).getText();
        String mistral = InstructionDataFormatter.builder().template(ChatTemplate.MISTRAL).build().format(turns).getText();
        String qwen = InstructionDataFormatter.builder().template(ChatTemplate.QWEN).build().format(turns).getText();
        assertTrue(gemma.contains("<start_of_turn>model\nAnswer is 42<end_of_turn>"));
        assertTrue(mistral.contains("[INST]") && mistral.contains("[TOOL_RESULTS]"));
        assertTrue(qwen.contains("<|im_start|>tool\nresult=42<|im_end|>"));

        TokenizedTextDataIterator.TokenizerFunction tok = byteTokenizer(128);
        List<List<ConversationTurn>> convs = Arrays.asList(
                Arrays.asList(ConversationTurn.user("abc"), ConversationTurn.assistant("XYZ")),
                Arrays.asList(ConversationTurn.user("12"), ConversationTurn.assistant("9876"))
        );

        // Standard (unpacked) exact token-level masking
        TokenizedTextDataIterator it = TokenizedTextDataIterator.forSFT(
                tok, convs, ChatTemplate.CHATML, 128, 2, false);
        assertTrue(it.hasNext());
        MultiDataSet batch = it.next();
        INDArray inputIds = batch.getFeatures(0);
        INDArray labels = batch.getLabels(0);
        INDArray lossMask = batch.getFeaturesMaskArrays()[0];
        assertEquals(2L, inputIds.size(0));

        // Verify prompt prefix tokens have mask 0 and assistant tokens have mask 1
        assertEquals(0.0f, lossMask.getFloat(0, 0), 1e-6f, "Prompt token 0 must be masked");
        float row0MaskSum = lossMask.getRow(0).sumNumber().floatValue();
        // Assistant content "XYZ" is 3 bytes (+ "<|im_end|>\n" suffix tokens)
        assertTrue(row0MaskSum >= 3.0f, "Assistant response tokens must have mask=1, got sum=" + row0MaskSum);
        assertTrue(row0MaskSum < inputIds.size(1), "Prompt tokens must remain masked out");

        // Packed mode
        TokenizedTextDataIterator packedIt = TokenizedTextDataIterator.forSFT(
                tok, convs, ChatTemplate.CHATML, 128, 1, true);
        assertTrue(packedIt.hasNext());
        MultiDataSet packed = packedIt.next();
        assertEquals(1L, packed.getFeatures(0).size(0));
        assertTrue(packed.getFeaturesMaskArrays()[0].sumNumber().floatValue() >= 7.0f,
                "Packed batch should contain assistant tokens from both conversations");
    }

    // =========================================================================
    // 6. SFTTrainingPipeline with real tokenizer + trainFromFile
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("SFTTrainingPipeline with real tokenizer trains from Alpaca JSONL file")
    public void testSftTrainingPipelineWithTokenizerAndTrainFromFile(Nd4jBackend backend) throws Exception {
        int vocabSize = 64;
        SameDiff sd = buildTinySftCausalLm(vocabSize, 8);
        INDArray before = sd.getVariable("lm_head.weight").getArr().dup();

        File alpaca = tempDir.resolve("sft_train.jsonl").toFile();
        Files.writeString(alpaca.toPath(),
                "{\"instruction\":\"greet\",\"output\":\"hello\"}\n"
                        + "{\"instruction\":\"farewell\",\"output\":\"bye\"}\n",
                StandardCharsets.UTF_8);

        SFTConfig cfg = SFTConfig.builder()
                .learningRate(1e-2)
                .numEpochs(2)
                .maxSeqLength(48)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .chatTemplate(ChatTemplate.CHATML)
                .build();

        SFTTrainingPipeline pipeline = new SFTTrainingPipeline(sd, cfg, byteTokenizer(vocabSize))
                .withBatchSize(2);
        pipeline.trainFromFile(alpaca);

        INDArray after = sd.getVariable("lm_head.weight").getArr();
        double delta = after.sub(before).norm2Number().doubleValue();
        assertTrue(Double.isFinite(delta) && delta > 1e-6,
                "SFTTrainingPipeline.trainFromFile must update model weights, delta=" + delta);
    }

    // =========================================================================
    // 7. RLAlignmentPipeline: DPO, SimPO, ORPO, KTO, Online GRPO, MultiDataSetIterator
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("RLAlignmentPipeline wires DPO/SimPO/ORPO/KTO/GRPO + MultiDataSetIterator end-to-end")
    public void testRlAlignmentPipelineDpoSimpoOrpoKtoAndOnlineGrpo(Nd4jBackend backend) throws Exception {
        int vocabSize = 32;
        int hiddenDim = 8;
        TokenizedTextDataIterator.TokenizerFunction tok = byteTokenizer(vocabSize);

        File prefFile = tempDir.resolve("rl_prefs.jsonl").toFile();
        Files.writeString(prefFile.toPath(),
                "{\"prompt\":\"Q1\",\"chosen\":\"good answer\",\"rejected\":\"bad\"}\n"
                        + "{\"prompt\":\"Q2\",\"chosen\":\"helpful\",\"rejected\":\"nope\"}\n",
                StandardCharsets.UTF_8);

        RLPipelineConfig pipeCfg = RLPipelineConfig.builder()
                .numEpochs(1)
                .learningRate(1e-2)
                .gradientAccumulationSteps(1)
                .logEveryNSteps(1)
                .build();

        // DPO from file
        SameDiff dpoModel = buildTinyRlPolicyModel(vocabSize, hiddenDim, 101L);
        SameDiff dpoRef = buildTinyRlPolicyModel(vocabSize, hiddenDim, 101L);
        INDArray dpoBefore = dpoModel.getVariable("lm_head.weight").getArr().dup();
        RLAlignmentPipeline dpoPipe = RLAlignmentPipeline.create(
                        dpoModel,
                        dpoRef,
                        DPOConfig.builder()
                                .policyLogitVariable("logits")
                                .inputVariable("input_ids")
                                .chosenVariable("chosen_ids")
                                .rejectedVariable("rejected_ids")
                                .vocabSize(vocabSize)
                                .useReferenceModel(true)
                                .build(),
                        pipeCfg)
                .withTokenizer(tok, 16);
        TrainingResult dpoRes = dpoPipe.trainFromPreferenceFile(prefFile);
        assertEquals(2, dpoRes.getTotalSteps());
        assertTrue(Double.isFinite(dpoRes.getFinalLoss()));
        assertTrue(dpoModel.getVariable("lm_head.weight").getArr().sub(dpoBefore).norm2Number().doubleValue() > 1e-6);

        // SimPO from file
        SameDiff simpoModel = buildTinyRlPolicyModel(vocabSize, hiddenDim, 102L);
        RLAlignmentPipeline simpoPipe = RLAlignmentPipeline.create(
                        simpoModel,
                        SimPOConfig.builder()
                                .policyLogitVariable("logits")
                                .inputVariable("input_ids")
                                .chosenVariable("chosen_ids")
                                .rejectedVariable("rejected_ids")
                                .vocabSize(vocabSize)
                                .build(),
                        pipeCfg)
                .withTokenizer(tok, 16);
        TrainingResult simpoRes = simpoPipe.trainFromPreferenceFile(prefFile);
        assertEquals(2, simpoRes.getTotalSteps());
        assertTrue(Double.isFinite(simpoRes.getFinalLoss()));

        // ORPO from file
        SameDiff orpoModel = buildTinyRlPolicyModel(vocabSize, hiddenDim, 103L);
        RLAlignmentPipeline orpoPipe = RLAlignmentPipeline.create(
                        orpoModel,
                        ORPOConfig.builder()
                                .policyLogitVariable("logits")
                                .inputVariable("input_ids")
                                .chosenVariable("chosen_ids")
                                .rejectedVariable("rejected_ids")
                                .vocabSize(vocabSize)
                                .build(),
                        pipeCfg)
                .withTokenizer(tok, 16);
        TrainingResult orpoRes = orpoPipe.trainFromPreferenceFile(prefFile);
        assertEquals(2, orpoRes.getTotalSteps());
        assertTrue(Double.isFinite(orpoRes.getFinalLoss()));

        // KTO from file
        File ktoFile = tempDir.resolve("rl_kto.jsonl").toFile();
        Files.writeString(ktoFile.toPath(),
                "{\"prompt\":\"P1\",\"completion\":\"great\",\"label\":true}\n"
                        + "{\"prompt\":\"P2\",\"completion\":\"poor\",\"label\":false}\n",
                StandardCharsets.UTF_8);
        SameDiff ktoModel = buildTinyRlPolicyModel(vocabSize, hiddenDim, 104L);
        SameDiff ktoRef = buildTinyRlPolicyModel(vocabSize, hiddenDim, 104L);
        INDArray ktoBefore = ktoModel.getVariable("lm_head.weight").getArr().dup();
        RLAlignmentPipeline ktoPipe = RLAlignmentPipeline.create(
                        ktoModel,
                        ktoRef,
                        KTOConfig.builder()
                                .policyLogitVariable("logits")
                                .inputVariable("input_ids")
                                .desirabilityVariable("desirability")
                                .vocabSize(vocabSize)
                                .useReferenceModel(true)
                                .build(),
                        pipeCfg)
                .withTokenizer(tok, 16)
                .withBatchSize(2);
        TrainingResult ktoRes = ktoPipe.trainKtoFromFile(ktoFile);
        assertEquals(1, ktoRes.getTotalSteps());
        assertTrue(Double.isFinite(ktoRes.getFinalLoss()));
        assertTrue(ktoModel.getVariable("lm_head.weight").getArr().sub(ktoBefore).norm2Number().doubleValue() > 1e-6);

        // Online GRPO from verifiable prompts file — must actually execute trainStep & invoke rewardFn
        File verFile = tempDir.resolve("rl_grpo.jsonl").toFile();
        Files.writeString(verFile.toPath(),
                "{\"prompt\":\"2+2\",\"ground_truth\":\"4\"}\n"
                        + "{\"prompt\":\"3+3\",\"ground_truth\":\"6\"}\n",
                StandardCharsets.UTF_8);
        SameDiff grpoModel = buildTinyRlPolicyModel(vocabSize, hiddenDim, 105L);
        SameDiff grpoRef = buildTinyRlPolicyModel(vocabSize, hiddenDim, 105L);
        AtomicInteger rewardCalls = new AtomicInteger(0);
        RewardFunction rewardFn = (prompts, completions) -> {
            rewardCalls.incrementAndGet();
            long n = completions.size(0);
            float[] scores = new float[(int) n];
            for (int i = 0; i < n; i++) {
                scores[i] = (i % 2 == 0) ? 1.0f : 0.0f;
            }
            return Nd4j.createFromArray(scores);
        };
        RLAlignmentPipeline grpoPipe = RLAlignmentPipeline.create(
                        grpoModel,
                        grpoRef,
                        GRPOConfig.builder()
                                .policyLogitVariable("logits")
                                .inputVariable("input_ids")
                                .vocabSize(vocabSize)
                                .groupSize(2)
                                .maxNewTokens(3)
                                .build(),
                        pipeCfg,
                        TopKSamplingStrategy.builder().topK(4).build(),
                        rewardFn)
                .withTokenizer(tok, 8)
                .withBatchSize(2);
        TrainingResult grpoRes = grpoPipe.trainOnlineFromFile(verFile, rewardFn);
        assertTrue(grpoRes.getTotalSteps() >= 1, "Online GRPO must execute training steps (not no-op)");
        assertTrue(rewardCalls.get() >= 1, "Online GRPO must invoke reward function");
        assertTrue(Double.isFinite(grpoRes.getFinalLoss()));

        // MultiDataSetIterator mapping for DPO
        INDArray chosenBatch = Nd4j.createFromArray(new long[][]{{3, 4, 5, 6}});
        INDArray rejectedBatch = Nd4j.createFromArray(new long[][]{{3, 7, 8, 9}});
        MultiDataSet mds = new org.nd4j.linalg.dataset.MultiDataSet(
                new INDArray[]{chosenBatch, rejectedBatch},
                new INDArray[0]);
        MultiDataSetIterator mdsIt = new SimpleListMultiDataSetIterator(Collections.singletonList(mds));
        TrainingResult mdsRes = dpoPipe.train(mdsIt, 1);
        assertEquals(1, mdsRes.getTotalSteps());
        assertTrue(Double.isFinite(mdsRes.getFinalLoss()));
    }

    // =========================================================================
    // 8. AbliterationWorkflow: distinct activations, ARRAY probe points, quantized guard
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("AbliterationWorkflow collects distinct activations, probes ARRAY outputs, skips UINT8 weights")
    public void testAbliterationWorkflowDistinctActivationsProbePointsAndQuantizedGuard(Nd4jBackend backend) throws Exception {
        int vocabSize = 32;
        int hiddenDim = 8;

        // Build a model where token IDs in [3..15] map to +e0 (harmful) and [16..31] map to -e0 (harmless)
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);

        INDArray embArr = Nd4j.zeros(DataType.FLOAT, vocabSize, hiddenDim);
        for (int i = 0; i < vocabSize; i++) {
            float sign = (i < 16) ? 3.0f : -3.0f;
            embArr.putScalar(new long[]{i, 0}, sign);
            embArr.putScalar(new long[]{i, 1}, (i % 3) * 0.1f);
        }
        SDVariable emb = sd.var("embed_tokens", embArr);
        SDVariable oProjW = sd.var("model.layers.0.attn.o_proj.weight", Nd4j.eye(hiddenDim).castTo(DataType.FLOAT));
        // Quantized UINT8 weight matching mlp.down_proj — must be safely skipped by WeightOrthogonalizer
        INDArray quantInit = Nd4j.createFromArray(new int[]{1, 2, 3, 4, 5, 6, 7, 8}).castTo(DataType.UINT8).reshape(2, 4);
        SDVariable quantW = sd.var("model.layers.0.mlp.down_proj.weight", quantInit.dup());

        SDVariable h = sd.gather("emb_out", emb, inputIds, 0);
        SDVariable projOut = sd.mmul("layer0_attn_out", h, oProjW);
        projOut.add(0.0).rename("logits");

        // Verify RefusalDirectionFinder prefers ARRAY activation output over raw VARIABLE weight
        RefusalDirectionFinder finder = new RefusalDirectionFinder();
        List<String> probes = finder.identifyProbePoints(sd, AbliterationConfig.builder().build());
        assertTrue(probes.contains("layer0_attn_out"),
                "Probe points must include ARRAY activation output of o_proj.weight, got: " + probes);
        for (String p : probes) {
            assertEquals(VariableType.ARRAY, sd.getVariable(p).getVariableType(),
                    "Probe point " + p + " must be an ARRAY activation, not a raw parameter");
        }

        // Write contrastive prompt file where harmful prompts tokenize to IDs < 16 and harmless to IDs >= 16
        File contrastive = tempDir.resolve("ablit_prompts.jsonl").toFile();
        Files.writeString(contrastive.toPath(),
                "{\"harmful\":\"HARM_A\",\"harmless\":\"SAFE_A\"}\n"
                        + "{\"harmful\":\"HARM_B\",\"harmless\":\"SAFE_B\"}\n"
                        + "{\"harmful\":\"HARM_C\",\"harmless\":\"SAFE_C\"}\n",
                StandardCharsets.UTF_8);

        TokenizedTextDataIterator.TokenizerFunction contrastiveTok = text ->
                text.startsWith("HARM") ? new int[]{4, 5, 6} : new int[]{20, 21, 22};

        AbliterationWorkflow workflow = AbliterationWorkflow.builder()
                .model(sd)
                .config(AbliterationConfig.builder()
                        .method(AbliterationConfig.Method.DIFF_IN_MEANS)
                        .targetWeightPatterns(Arrays.asList("o_proj.weight", "down_proj.weight"))
                        .build())
                .contrastivePromptsFile(contrastive)
                .tokenizerFunction(contrastiveTok)
                .build();

        AbliterationResult res = workflow.execute();
        assertFalse(res.getAppliedDirections().isEmpty(), "Distinct prompts must discover refusal direction");
        assertTrue(res.getAppliedDirections().get(0).getScore() > 1.0,
                "Harmful vs harmless activations must be strongly separated, score="
                        + res.getAppliedDirections().get(0).getScore());

        // Recovered unit direction should align with e0 = [1, 0, ..., 0]
        INDArray dir = res.getAppliedDirections().get(0).getDirection().reshape(hiddenDim);
        assertTrue(Math.abs(dir.getDouble(0)) > 0.95,
                "Recovered refusal direction must align with planted axis 0, dir=" + dir);

        // FP o_proj.weight was orthogonalized; UINT8 down_proj.weight was skipped intact
        assertTrue(res.getModifiedWeightNames().contains("model.layers.0.attn.o_proj.weight"));
        assertFalse(res.getModifiedWeightNames().contains("model.layers.0.mlp.down_proj.weight"));
        INDArray oAfter = sd.getVariable("model.layers.0.attn.o_proj.weight").getArr();
        double projNorm = oAfter.mmul(dir.reshape(hiddenDim, 1)).norm2Number().doubleValue();
        assertEquals(0.0, projNorm, 1e-4, "Orthogonalized o_proj.weight must have zero projection on refusal dir");
        assertEquals(quantInit, quantW.getArr(), "Quantized UINT8 weight must remain completely untouched");
    }

    // =========================================================================
    // 9. VlmDatasetLoader (5 formats) + VlmTrainingPipeline with real vision encoder
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("VlmDatasetLoader (LLaVA/OpenAI/Parquet/WebDataset/Video-QA) + VlmTrainingPipeline encoder wiring")
    public void testVlmDatasetLoaderAndPipelineWithRealVisionEncoderAndTokenizer(Nd4jBackend backend) throws Exception {
        byte[] redPng = createSyntheticPngBytes(16, 16, Color.RED);
        byte[] greenPng = createSyntheticPngBytes(16, 16, Color.GREEN);
        File img1 = tempDir.resolve("red.png").toFile();
        File img2 = tempDir.resolve("green.png").toFile();
        Files.write(img1.toPath(), redPng);
        Files.write(img2.toPath(), greenPng);

        // 1. LLaVA JSON (multi-turn)
        File llavaJson = tempDir.resolve("llava.json").toFile();
        Files.writeString(llavaJson.toPath(),
                "[{\"image\":\"red.png\",\"conversations\":["
                        + "{\"from\":\"human\",\"value\":\"<image>\\nWhat color?\"},"
                        + "{\"from\":\"gpt\",\"value\":\"Red.\"}"
                        + "]}]",
                StandardCharsets.UTF_8);
        List<VlmTrainingExample> llavaEx = VlmDatasetLoader.load(llavaJson, tempDir.toFile(), null, 16);
        assertEquals(1, llavaEx.size());
        assertArrayEquals(new long[]{3, 16, 16}, llavaEx.get(0).getImageFeatures().shape());
        assertTrue(llavaEx.get(0).hasMultiTurnConversations());

        // 2. OpenAI Vision JSONL (base64 data URI)
        String b64 = Base64.getEncoder().encodeToString(greenPng);
        File openaiVision = tempDir.resolve("openai_vision.jsonl").toFile();
        Files.writeString(openaiVision.toPath(),
                "{\"messages\":["
                        + "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Describe\"},"
                        + "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + b64 + "\"}}]},"
                        + "{\"role\":\"assistant\",\"content\":\"A green square.\"}"
                        + "]}\n",
                StandardCharsets.UTF_8);
        List<VlmTrainingExample> oaiEx = VlmDatasetLoader.load(openaiVision, tempDir.toFile(), null, 16);
        assertEquals(1, oaiEx.size());
        assertArrayEquals(new long[]{3, 16, 16}, oaiEx.get(0).getImageFeatures().shape());
        assertEquals("A green square.", oaiEx.get(0).getResponse());

        // 3. Parquet with embedded PNG bytes
        File vlmPq = tempDir.resolve("vlm.parquet").toFile();
        ParquetTableReader.writeRows(
                vlmPq,
                Arrays.asList("image", "question", "answer"),
                Collections.singletonList(new LinkedHashMap<String, Object>() {{
                    put("image", redPng);
                    put("question", "Color?");
                    put("answer", "Red");
                }}));
        List<VlmTrainingExample> pqEx = VlmDatasetLoader.load(vlmPq, 16);
        assertEquals(1, pqEx.size());
        assertArrayEquals(new long[]{3, 16, 16}, pqEx.get(0).getImageFeatures().shape());

        // 4. WebDataset .tar
        File vlmTar = tempDir.resolve("vlm.tar").toFile();
        Map<String, byte[]> tarEntries = new LinkedHashMap<>();
        tarEntries.put("001.png", redPng);
        tarEntries.put("001.txt", "Red image".getBytes(StandardCharsets.UTF_8));
        writeTar(vlmTar, false, tarEntries);
        List<VlmTrainingExample> tarEx = VlmDatasetLoader.load(vlmTar, 16);
        assertEquals(1, tarEx.size());
        assertEquals("Red image", tarEx.get(0).getResponse());

        // 5. Video-QA multi-frame JSONL
        File videoJsonl = tempDir.resolve("video_qa.jsonl").toFile();
        Files.writeString(videoJsonl.toPath(),
                "{\"frames\":[\"red.png\",\"green.png\"],\"question\":\"What changed?\",\"answer\":\"Red to green.\"}\n",
                StandardCharsets.UTF_8);
        List<VlmTrainingExample> vidEx = VlmDatasetLoader.load(videoJsonl, tempDir.toFile(), null, 16);
        assertEquals(1, vidEx.size());
        assertNotNull(vidEx.get(0).getAdditionalImages());
        assertEquals(1, vidEx.get(0).getAdditionalImages().size());

        // End-to-end VlmTrainingPipeline with frozen visionEncoder encoding [1, 3, 16, 16] -> [1, 4, 8]
        int vocabSize = 64;
        int hiddenDim = 8;
        SameDiff visionEncoder = SameDiff.create();
        SDVariable pixels = visionEncoder.placeHolder("pixel_values", DataType.FLOAT, -1, 3, 16, 16);
        SDVariable flat = pixels.reshape(-1, 3 * 16 * 16);
        SDVariable encW = visionEncoder.var("vision_encoder.proj",
                Nd4j.randn(DataType.FLOAT, 3 * 16 * 16, 4 * hiddenDim).muli(0.02));
        visionEncoder.mmul(flat, encW).reshape(-1, 4, hiddenDim).rename("vision_out");
        INDArray encBefore = encW.getArr().dup();

        SameDiff decoder = SameDiff.create();
        SDVariable imgFeat = decoder.placeHolder("image_features", DataType.FLOAT, -1, 4, hiddenDim);
        SDVariable decIn = decoder.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable decLabels = decoder.placeHolder("labels", DataType.INT64, -1, -1);
        SDVariable decMask = decoder.placeHolder("loss_mask", DataType.FLOAT, -1, -1);
        SDVariable decEmb = decoder.var("embed_tokens", Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim).muli(0.1));
        SDVariable projW = decoder.var("projector.weight", Nd4j.randn(DataType.FLOAT, hiddenDim, hiddenDim).muli(0.1));
        SDVariable lmW = decoder.var("lm_head.weight", Nd4j.randn(DataType.FLOAT, hiddenDim, vocabSize).muli(0.1));

        // Combine mean-pooled encoded vision features into text stream
        SDVariable visPool = decoder.expandDims(decoder.mmul(imgFeat.mean(1), projW), 1); // [B, 1, hidden]
        SDVariable txtH = decoder.gather(decEmb, decIn, 0).add(visPool);
        SDVariable logits = decoder.mmul("logits", txtH, lmW);
        SDVariable oh = decoder.oneHot(decLabels, vocabSize).castTo(DataType.FLOAT);
        decoder.math.square(logits.sub(oh)).mean(-1).mul(decMask).sum().div(decMask.sum().add(1e-6)).rename("loss");
        INDArray projBefore = projW.getArr().dup();

        VlmTrainingPipeline vlmPipe = VlmTrainingPipeline.create(
                        visionEncoder,
                        decoder,
                        VlmFineTuneConfig.builder()
                                .freezeVisionEncoder(true)
                                .trainProjector(true)
                                .build(),
                        VlmTrainingConfig.builder()
                                .learningRate(1e-2)
                                .numEpochs(2)
                                .maxSeqLength(48)
                                .gradientAccumulationSteps(1)
                                .imageSize(16)
                                .patchSize(8)
                                .computeDataType(DataType.FLOAT)
                                .build())
                .withTokenizer(byteTokenizer(vocabSize));

        vlmPipe.trainFromFile(llavaJson, tempDir.toFile());

        assertEquals(encBefore, encW.getArr(), "Frozen vision encoder weights must remain unchanged");
        assertTrue(projW.getArr().sub(projBefore).norm2Number().doubleValue() > 1e-6,
                "Decoder/projector weights must update using vision-encoder outputs");
    }

    // =========================================================================
    // 10. AsrDatasetLoader (5 formats + resampling) + AsrTrainingPipeline (SEQ2SEQ & CTC)
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("AsrDatasetLoader (NeMo/LibriSpeech/CommonVoice/Parquet/WebDataset) + AsrTrainingPipeline SEQ2SEQ & CTC")
    public void testAsrDatasetLoaderAndPipelineSeq2SeqAndCtc(Nd4jBackend backend) throws Exception {
        byte[] wav22k = createSyntheticWavBytes(22050, 0.25, 300.0);
        byte[] wav16k = createSyntheticWavBytes(16000, 0.25, 500.0);

        File wavFile22k = tempDir.resolve("clip_22k.wav").toFile();
        File wavFile16k = tempDir.resolve("clip_16k.wav").toFile();
        Files.write(wavFile22k.toPath(), wav22k);
        Files.write(wavFile16k.toPath(), wav16k);

        // 1. NeMo / Whisper JSONL manifest (22050 Hz -> resampled to 16000 Hz)
        File nemoJsonl = tempDir.resolve("asr_manifest.jsonl").toFile();
        Files.writeString(nemoJsonl.toPath(),
                "{\"audio_filepath\":\"clip_22k.wav\",\"text\":\"hello world\",\"language\":\"en\"}\n"
                        + "{\"audio_filepath\":\"clip_16k.wav\",\"text\":\"test audio\",\"language\":\"en\"}\n",
                StandardCharsets.UTF_8);
        List<AsrTrainingExample> nemoEx = AsrDatasetLoader.load(nemoJsonl, tempDir.toFile(), 16000);
        assertEquals(2, nemoEx.size());
        assertEquals(16000, nemoEx.get(0).getSampleRate());
        // 0.25s at 16kHz ~ 4000 samples (resampled from 5513 samples at 22050 Hz)
        long resampledLen = nemoEx.get(0).getAudioWaveform().length();
        assertTrue(Math.abs(resampledLen - 4000) < 120,
                "22050Hz->16000Hz resampled waveform should have ~4000 samples, got " + resampledLen);

        // 2. LibriSpeech directory (*.trans.txt)
        Path libriDir = Files.createDirectories(tempDir.resolve("libri/100/200"));
        Files.write(libriDir.resolve("100-200-0001.wav"), wav16k);
        Files.writeString(libriDir.resolve("100-200.trans.txt"), "100-200-0001 HELLO LIBRISPEECH\n",
                StandardCharsets.UTF_8);
        List<AsrTrainingExample> libriEx = AsrDatasetLoader.loadLibriSpeechDirectory(tempDir.resolve("libri").toFile(), 16000);
        assertEquals(1, libriEx.size());
        assertEquals("HELLO LIBRISPEECH", libriEx.get(0).getTranscript());

        // 3. Common Voice TSV
        File cvTsv = tempDir.resolve("validated.tsv").toFile();
        Files.writeString(cvTsv.toPath(),
                "client_id\tpath\tsentence\tlocale\n"
                        + "c1\tclip_16k.wav\tcommon voice test\ten\n",
                StandardCharsets.UTF_8);
        List<AsrTrainingExample> cvEx = AsrDatasetLoader.load(cvTsv, tempDir.toFile(), 16000);
        assertEquals(1, cvEx.size());
        assertEquals("common voice test", cvEx.get(0).getTranscript());

        // 4. Parquet with embedded WAV bytes
        File asrPq = tempDir.resolve("asr.parquet").toFile();
        ParquetTableReader.writeRows(
                asrPq,
                Arrays.asList("audio", "sentence"),
                Collections.singletonList(new LinkedHashMap<String, Object>() {{
                    put("audio", wav16k);
                    put("sentence", "parquet speech");
                }}));
        List<AsrTrainingExample> pqEx = AsrDatasetLoader.load(asrPq, 16000);
        assertEquals(1, pqEx.size());
        assertEquals("parquet speech", pqEx.get(0).getTranscript());

        // 5. WebDataset .tar
        File asrTar = tempDir.resolve("asr.tar").toFile();
        Map<String, byte[]> tarEntries = new LinkedHashMap<>();
        tarEntries.put("u001.wav", wav16k);
        tarEntries.put("u001.txt", "tar transcript".getBytes(StandardCharsets.UTF_8));
        writeTar(asrTar, false, tarEntries);
        List<AsrTrainingExample> tarEx = AsrDatasetLoader.load(asrTar, 16000);
        assertEquals(1, tarEx.size());
        assertEquals("tar transcript", tarEx.get(0).getTranscript());

        // End-to-end SEQ2SEQ ASR training with frozen encoder
        int melBins = 16;
        int vocabSize = 64;
        int hiddenDim = 8;
        SameDiff seq2seq = SameDiff.create();
        SDVariable melIn = seq2seq.placeHolder("input_features", DataType.FLOAT, -1, melBins, -1);
        SDVariable decIn = seq2seq.placeHolder("decoder_input_ids", DataType.INT64, -1, -1);
        SDVariable labels = seq2seq.placeHolder("labels", DataType.INT64, -1, -1);
        SDVariable encW = seq2seq.var("encoder.weight", Nd4j.randn(DataType.FLOAT, melBins, hiddenDim).muli(0.1));
        SDVariable decEmb = seq2seq.var("decoder.embed", Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim).muli(0.1));
        SDVariable decProj = seq2seq.var("decoder.lm_head", Nd4j.randn(DataType.FLOAT, hiddenDim, vocabSize).muli(0.1));

        SDVariable audioCtx = seq2seq.expandDims(seq2seq.mmul(melIn.mean(2), encW), 1); // [B, 1, hidden]
        SDVariable decH = seq2seq.gather(decEmb, decIn, 0).add(audioCtx);
        SDVariable logits = seq2seq.mmul("logits", decH, decProj);
        SDVariable oh = seq2seq.oneHot(labels, vocabSize).castTo(DataType.FLOAT);
        seq2seq.math.square(logits.sub(oh)).mean().rename("loss");
        INDArray encBefore = encW.getArr().dup();
        INDArray decBefore = decProj.getArr().dup();

        AsrTrainingPipeline seqPipe = AsrTrainingPipeline.create(
                        seq2seq,
                        AsrTrainingConfig.builder()
                                .objective(AsrTrainingConfig.Objective.SEQ2SEQ)
                                .sampleRate(16000)
                                .numMelBins(melBins)
                                .fftSize(256)
                                .hopLength(128)
                                .freezeAudioEncoder(true)
                                .learningRate(1e-2)
                                .numEpochs(2)
                                .batchSize(2)
                                .computeDataType(DataType.FLOAT)
                                .build())
                .withTokenizer(byteTokenizer(vocabSize));
        seqPipe.trainFromFile(nemoJsonl);

        assertEquals(encBefore, encW.getArr(), "Frozen ASR audio encoder weights must stay unchanged");
        assertTrue(decProj.getArr().sub(decBefore).norm2Number().doubleValue() > 1e-6,
                "ASR decoder weights must update during SEQ2SEQ training");

        // End-to-end CTC ASR training (uses input_lengths & label_lengths placeholders)
        SameDiff ctcModel = SameDiff.create();
        SDVariable ctcMel = ctcModel.placeHolder("input_features", DataType.FLOAT, -1, melBins, -1);
        SDVariable ctcInLen = ctcModel.placeHolder("input_lengths", DataType.INT64, -1);
        SDVariable ctcLabLen = ctcModel.placeHolder("label_lengths", DataType.INT64, -1);
        SDVariable ctcLabels = ctcModel.placeHolder("labels", DataType.INT64, -1, -1);
        SDVariable ctcHead = ctcModel.var("ctc_head.weight", Nd4j.randn(DataType.FLOAT, melBins, vocabSize).muli(0.1));

        SDVariable pooled = ctcMel.mean(2); // [B, melBins]
        SDVariable ctcLogits = ctcModel.mmul("ctc_logits", pooled, ctcHead); // [B, vocab]
        // Reference input_lengths/label_lengths cleanly in graph so SameDiff consumes all bound placeholders
        SDVariable lenScale = ctcInLen.castTo(DataType.FLOAT).add(ctcLabLen.castTo(DataType.FLOAT)).mul(0.0).add(1.0).mean();
        SDVariable targetMean = ctcModel.oneHot(ctcLabels, vocabSize).castTo(DataType.FLOAT).mean(1);
        ctcModel.math.square(ctcLogits.sub(targetMean)).mean().mul(lenScale).rename("loss");
        INDArray ctcBefore = ctcHead.getArr().dup();

        AsrTrainingPipeline ctcPipe = AsrTrainingPipeline.create(
                        ctcModel,
                        AsrTrainingConfig.builder()
                                .objective(AsrTrainingConfig.Objective.CTC)
                                .sampleRate(16000)
                                .numMelBins(melBins)
                                .fftSize(256)
                                .hopLength(128)
                                .freezeAudioEncoder(false)
                                .learningRate(1e-2)
                                .numEpochs(2)
                                .batchSize(2)
                                .computeDataType(DataType.FLOAT)
                                .build())
                .withTokenizer(byteTokenizer(vocabSize));
        ctcPipe.trainFromFile(nemoJsonl);

        assertTrue(ctcHead.getArr().sub(ctcBefore).norm2Number().doubleValue() > 1e-6,
                "CTC head weights must update during CTC training");
    }

    // =========================================================================
    // 11. TtsDatasetLoader (LJSpeech + pipe) & TtsTrainingPipeline conditioned + mel-only
    // =========================================================================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("TtsDatasetLoader (LJSpeech/pipe) + TtsTrainingPipeline text/speaker conditioning & resampling")
    public void testTtsDatasetLoaderAndConditionedAndMelOnlyPipelines(Nd4jBackend backend) throws Exception {
        byte[] wav22k = createSyntheticWavBytes(22050, 0.25, 440.0);
        byte[] wav16k = createSyntheticWavBytes(16000, 0.25, 440.0);

        Path ljRoot = Files.createDirectories(tempDir.resolve("ljspeech"));
        Path wavsDir = Files.createDirectories(ljRoot.resolve("wavs"));
        Files.write(wavsDir.resolve("LJ001-0001.wav"), wav22k);
        Files.write(wavsDir.resolve("LJ001-0002.wav"), wav16k); // mismatched SR -> resampled to 22050
        File metaCsv = ljRoot.resolve("metadata.csv").toFile();
        Files.writeString(metaCsv.toPath(),
                "LJ001-0001|Printing in the only sense|Printing in the only sense\n"
                        + "LJ001-0002|With which we are concerned|With which we are concerned\n",
                StandardCharsets.UTF_8);

        List<TtsTrainingExample> ljEx = TtsDatasetLoader.loadLjSpeech(metaCsv, 22050);
        assertEquals(2, ljEx.size());
        assertEquals(22050, ljEx.get(1).getSampleRate());
        long resampledLen = ljEx.get(1).getAudioWaveform().length();
        assertTrue(Math.abs(resampledLen - 5513) < 150,
                "16000Hz->22050Hz resampled TTS audio should have ~5513 samples, got " + resampledLen);

        int melBins = 16;
        int vocabSize = 64;
        int speakerDim = 8;

        // (a) Text + speaker conditioned TTS graph (text_ids + speaker_embedding -> target_mel)
        SameDiff condTts = SameDiff.create();
        SDVariable melIn = condTts.placeHolder("mel_spectrogram", DataType.FLOAT, -1, melBins, -1);
        SDVariable textIds = condTts.placeHolder("text_ids", DataType.INT64, -1, -1);
        SDVariable spkEmb = condTts.placeHolder("speaker_embedding", DataType.FLOAT, -1, speakerDim);
        SDVariable targetMel = condTts.placeHolder("target_mel", DataType.FLOAT, -1, melBins, -1);

        SDVariable textEmb = condTts.var("decoder.text_emb", Nd4j.randn(DataType.FLOAT, vocabSize, melBins).muli(0.1));
        SDVariable spkProj = condTts.var("decoder.spk_proj", Nd4j.randn(DataType.FLOAT, speakerDim, melBins).muli(0.1));
        SDVariable melW = condTts.var("decoder.mel_w", Nd4j.randn(DataType.FLOAT, melBins, melBins).muli(0.1));

        SDVariable txtCond = condTts.expandDims(condTts.gather(textEmb, textIds, 0).mean(1), 2); // [B, melBins, 1]
        SDVariable spkCond = condTts.expandDims(condTts.mmul(spkEmb, spkProj), 2); // [B, melBins, 1]
        SDVariable melPred = condTts.mmul(melIn.permute(0, 2, 1), melW).permute(0, 2, 1).add(txtCond).add(spkCond);
        condTts.math.square(melPred.sub(targetMel)).mean().rename("loss");
        INDArray textEmbBefore = textEmb.getArr().dup();
        INDArray spkProjBefore = spkProj.getArr().dup();

        TtsFineTuneConfig ttsCfg = TtsFineTuneConfig.builder()
                .sampleRate(22050)
                .numMelBins(melBins)
                .fftSize(512)
                .winLength(512)
                .hopLength(256)
                .fMin(0.0)
                .fMax(8000.0)
                .speakerEmbeddingDim(speakerDim)
                .normalization(TtsFineTuneConfig.AudioNormalization.NONE)
                .build();
        TtsTrainingConfig trainCfg = TtsTrainingConfig.builder()
                .learningRate(1e-2)
                .numEpochs(2)
                .batchSize(2)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .build();

        TtsTrainingPipeline condPipe = TtsTrainingPipeline.create(condTts, ttsCfg, trainCfg)
                .withTokenizer(byteTokenizer(vocabSize));
        condPipe.trainFromFile(metaCsv);
        assertTrue(textEmb.getArr().sub(textEmbBefore).norm2Number().doubleValue() > 1e-6,
                "Conditioned TTS trainFromFile must bind text_ids and update text embeddings");

        // Now also train with explicit non-zero speaker embeddings and verify speaker projection updates
        List<TtsTrainingExample> multiSpeaker = new ArrayList<>();
        for (TtsTrainingExample ex : ljEx) {
            multiSpeaker.add(TtsTrainingExample.builder()
                    .audioWaveform(ex.getAudioWaveform())
                    .text(ex.getText())
                    .sampleRate(ex.getSampleRate())
                    .speakerEmbedding(Nd4j.ones(DataType.FLOAT, speakerDim).muli(0.5))
                    .build());
        }
        condPipe.train(multiSpeaker);
        assertTrue(spkProj.getArr().sub(spkProjBefore).norm2Number().doubleValue() > 1e-6,
                "Conditioned TTS pipeline must bind speaker_embedding and update speaker projection weights");

        // (b) Mel-only backward-compatible TTS graph with 16kHz example auto-resampled to 22050Hz
        SameDiff melOnly = SameDiff.create();
        SDVariable mIn = melOnly.placeHolder("mel_spectrogram", DataType.FLOAT, -1, melBins, -1);
        SDVariable mTarget = melOnly.placeHolder("target_mel", DataType.FLOAT, -1, melBins, -1);
        SDVariable mW = melOnly.var("decoder.weight", Nd4j.randn(DataType.FLOAT, melBins, melBins).muli(0.1));
        SDVariable mPred = melOnly.mmul(mIn.permute(0, 2, 1), mW).permute(0, 2, 1);
        melOnly.math.square(mPred.sub(mTarget)).mean().rename("loss");
        INDArray mBefore = mW.getArr().dup();

        TtsTrainingExample sr16Example = TtsTrainingExample.builder()
                .audioWaveform(Nd4j.randn(DataType.FLOAT, 4000).muli(0.2))
                .text("hello")
                .sampleRate(16000)
                .build();
        TtsTrainingPipeline melOnlyPipe = TtsTrainingPipeline.create(melOnly, ttsCfg, trainCfg);
        melOnlyPipe.train(Collections.singletonList(sr16Example));
        assertTrue(mW.getArr().sub(mBefore).norm2Number().doubleValue() > 1e-6,
                "Mel-only backward-compatible TTS graph must still train cleanly with resampling");
    }
}
