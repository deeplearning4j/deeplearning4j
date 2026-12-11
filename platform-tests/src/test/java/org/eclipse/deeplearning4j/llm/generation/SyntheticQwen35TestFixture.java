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

package org.eclipse.deeplearning4j.llm.generation;

import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.ArchitectureConfig;
import org.nd4j.ggml.architecture.LLaMAArchitecture;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Tiny, deterministic, fast (<30ms build) synthetic 2-layer hybrid Qwen3.5 fixture
 * built directly through {@link LLaMAArchitecture}:
 * <ul>
 *   <li>Layer 0: Gated Delta Network (GDN) recurrent layer ({@code causal_conv1d_with_prefix} +
 *       {@code gated_delta_rule_with_prefix})</li>
 *   <li>Layer 1: Gated full-attention layer with per-head QK norm, RoPE, {@code k_rope_1}/{@code v_heads_1}
 *       outputs, and {@code dot_product_attention_v2} in-graph KV cache</li>
 *   <li>Optional Layer 2: Bundled NextN/MTP gated-attention predictor ({@code mtp_logits},
 *       {@code mtp_hidden_states}, {@code mtp_key_states}, {@code mtp_value_states})</li>
 * </ul>
 *
 * <p>Exercises the exact same graph topology, KV naming ({@code k_rope_N}/{@code v_heads_N}),
 * recurrent state pairing, DSP/Triton compilation, quantized INT8 KV V2, constrained chat decoding,
 * and speculative/MTP decode paths as a 24-layer Qwen3.5 GGUF — in milliseconds instead of 20-40 minutes.</p>
 */
public final class SyntheticQwen35TestFixture {

    static final int HIDDEN = 32;
    static final int INTERMEDIATE = 64;
    static final int HEADS = 4;
    static final int KV_HEADS = 2;
    static final int HEAD_DIM = 8;

    static final int GDN_HEADS = 4;
    static final int GDN_KEY_HEADS = 4;
    static final int GDN_K_DIM = 8;
    static final int GDN_V_DIM = 8;
    static final int CONV_KERNEL = 4;
    static final int QKV_DIM = 2 * GDN_KEY_HEADS * GDN_K_DIM + GDN_HEADS * GDN_V_DIM;
    static final int V_DIM = GDN_HEADS * GDN_V_DIM;

    static final int VOCAB = 128;
    static final int CONTEXT_LENGTH = 512;

    static final int PAD_ID = 0;
    static final int BOS_ID = 1;
    static final int EOS_ID = 2;
    static final int UNK_ID = 3;
    static final int IM_START_ID = 4;
    static final int TOOL_CALL_OPEN_ID = 5;
    static final int TOOL_CALL_CLOSE_ID = 6;
    static final int NEWLINE_ID = 7;
    static final int ASCII_OFFSET = 8; // printable ASCII 32..126 -> token IDs 8..102

    private static final String CHAT_TEMPLATE =
            "{%- for message in messages -%}"
                    + "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
                    + "{%- endfor -%}"
                    + "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";

    private SyntheticQwen35TestFixture() {
    }

    public static SameDiff buildHybridGraph(boolean withMtp) {
        return buildHybridGraph(withMtp, true);
    }

    public static SameDiff buildHybridGraph(boolean withMtp, boolean exportRecurrentPrefixes) {
        LLaMAArchitecture arch = new LLaMAArchitecture() {
            @Override
            public ArchitectureConfig getConfig(GGMLMetadata metadata) {
                return ArchitectureConfig.builder()
                        .numLayers(2)
                        .numMtpLayers(withMtp ? 1 : 0)
                        .fullAttentionInterval(2)
                        .hiddenSize(HIDDEN)
                        .intermediateSize(INTERMEDIATE)
                        .numAttentionHeads(HEADS)
                        .numKVHeads(KV_HEADS)
                        .vocabSize(VOCAB)
                        .contextLength(CONTEXT_LENGTH)
                        .headDim(HEAD_DIM)
                        .ssmGroupCount(GDN_KEY_HEADS)
                        .gdnValueHeadOrder(ArchitectureConfig.GDN_V_HEADS_GROUPED)
                        .exportRecurrentStatePrefixes(exportRecurrentPrefixes)
                        .build();
            }
        };

        Map<String, Object> raw = new HashMap<>();
        raw.put("qwen35.full_attention_interval", 2);
        if (withMtp) {
            raw.put("qwen35.nextn_predict_layers", 1);
        }
        GGMLMetadata metadata = GGMLMetadata.builder()
                .architecture("qwen35")
                .numLayers(withMtp ? 3 : 2)
                .hiddenSize(HIDDEN)
                .intermediateSize(INTERMEDIATE)
                .numAttentionHeads(HEADS)
                .numKVHeads(KV_HEADS)
                .vocabSize(VOCAB)
                .contextLength(CONTEXT_LENGTH)
                .rawMetadata(raw)
                .build();

        Map<String, INDArray> weights = buildWeights(withMtp);
        ConversionOptions opts = ConversionOptions.builder()
                .targetDataType(DataType.FLOAT)
                .lastPositionLogitsOnly(false)
                .build();
        return arch.buildGraph(metadata, weights, opts);
    }

    public static Tokenizer createTokenizer() {
        return new SyntheticChatMlTokenizer();
    }

    public static GenerationPipeline.ModelMetadata createModelMetadata() {
        return GenerationPipeline.ModelMetadata.of(
                BOS_ID, EOS_ID, PAD_ID, CHAT_TEMPLATE,
                Set.of(EOS_ID), Set.of());
    }

    private static Map<String, INDArray> buildWeights(boolean withMtp) {
        Weights w = new Weights();

        // Well-conditioned tied token embedding:
        // - Channel d=31 is preserved unchanged through residual blocks (row 31 of residual
        //   projections = 0), so h[31] > 0 for every prompt/generated token. JSON delimiters
        //   ('{', '}', '"', ':') carry strong positive d=31 while EOS and space (' ') carry
        //   negative d=31 (and space has zero other dims), guaranteeing constrained JSON never
        //   stalls on spaces and closes cleanly within the token budget.
        // - Letters 'a'..'p' occupy a 16-dim orthogonal subspace d=0..15 with a cyclic shift in
        //   blk.1.ffn_down and slow GDN decay in blk.0, so greedy decode cycles cleanly through
        //   16 distinct tokens with continuously evolving recurrent state (keeping all KV value
        //   rows distinct across 50+ positions while giving strong n-gram and MTP acceptance).
        float[] emb = new float[VOCAB * HIDDEN];
        for (int tok = 0; tok < VOCAB; tok++) {
            if (tok == ASCII_OFFSET) {
                // Space: small positive on preserved channel d=31 (so feeding ' ' keeps h[31] > 0)
                // and zero elsewhere -> always loses to '{' / '"' / '}' / letters when allowed.
                emb[tok * HIDDEN + (HIDDEN - 1)] = 0.05f;
                continue;
            }
            double scale = tok < ASCII_OFFSET ? 0.05 : 0.20;
            for (int d = 0; d < HIDDEN; d++) {
                double val = scale * Math.sin(0.37 * (tok + 1) + 0.53 * (d + 1)
                        + 0.19 * Math.cos(0.29 * tok * (d + 1)));
                if (tok >= ASCII_OFFSET + ('a' - 32) && tok <= ASCII_OFFSET + ('p' - 32)) {
                    int letterIdx = tok - (ASCII_OFFSET + ('a' - 32));
                    if (d == letterIdx) {
                        val += 1.6;
                    }
                }
                if (d == HIDDEN - 1) {
                    if (tok == EOS_ID) {
                        val = -2.5;
                    } else if (tok == ASCII_OFFSET + ('}' - 32) || tok == ASCII_OFFSET + ('"' - 32)) {
                        val = 2.2;
                    } else if (tok == ASCII_OFFSET + ('{' - 32) || tok == ASCII_OFFSET + (':' - 32)) {
                        val = 1.8;
                    } else if (tok >= ASCII_OFFSET + ('a' - 32) && tok <= ASCII_OFFSET + ('p' - 32)) {
                        val = 1.2;
                    } else {
                        val = 0.8;
                    }
                }
                emb[tok * HIDDEN + d] = (float) val;
            }
        }
        w.put("token_embd.weight", Nd4j.createFromArray(emb).reshape(VOCAB, HIDDEN));
        w.norm("output_norm.weight", HIDDEN);

        // Layer 0: GDN recurrent layer
        putGdnBlock(w, "blk.0");

        // Layer 1: Gated full-attention layer (produces k_rope_1, v_heads_1) with cyclic 16-letter shift
        putGatedAttentionBlock(w, "blk.1", 0.10, true);

        if (withMtp) {
            // Layer 2: Bundled NextN/MTP predictor (gated full-attention + NextN projection).
            // Give eh_proj a clean cyclic blend of enorm(next_token_emb) and hnorm(target_hidden)
            // so the predictor runs the full MTP subgraph and predicts the next cyclic token (accepted > 0).
            putGatedAttentionBlock(w, "blk.2", 0.05, true);
            String nextn = "blk.2.nextn";
            float[] eh = new float[HIDDEN * (2 * HIDDEN)];
            for (int r = 0; r < HIDDEN; r++) {
                // First HIDDEN cols = enorm(emb), second HIDDEN cols = hnorm(target_hidden)
                eh[r * (2 * HIDDEN) + r] = 0.70f;
                eh[r * (2 * HIDDEN) + HIDDEN + r] = 0.35f;
            }
            w.put(nextn + ".eh_proj.weight", Nd4j.createFromArray(eh).reshape(HIDDEN, 2L * HIDDEN));
            w.norm(nextn + ".enorm.weight", HIDDEN);
            w.norm(nextn + ".hnorm.weight", HIDDEN);
            w.norm(nextn + ".shared_head_norm.weight", HIDDEN);
        }

        return w.build();
    }

    private static void putGdnBlock(Weights w, String prefix) {
        w.norm(prefix + ".attn_norm.weight", HIDDEN);
        w.proj(prefix + ".attn_qkv.weight", 0.12, QKV_DIM, HIDDEN);
        w.proj(prefix + ".attn_gate.weight", 0.12, V_DIM, HIDDEN);
        w.projZeroRow(prefix + ".ssm_out.weight", 0.10, HIDDEN - 1, HIDDEN, V_DIM);
        w.proj(prefix + ".ssm_alpha.weight", 0.05, GDN_HEADS, HIDDEN);
        w.proj(prefix + ".ssm_beta.weight", 0.08, GDN_HEADS, HIDDEN);
        w.proj(prefix + ".ssm_conv1d.weight", 0.15, QKV_DIM, CONV_KERNEL);

        // Slow decay so GDN recurrent state evolves smoothly across 50+ positions without
        // collapsing to a short periodic orbit (ensuring KV value rows remain unique per position).
        float[] ssmA = new float[GDN_HEADS];
        float[] dtBias = new float[GDN_HEADS];
        for (int h = 0; h < GDN_HEADS; h++) {
            ssmA[h] = -0.008f - 0.004f * h;
            dtBias[h] = 0.02f * (h + 1);
        }
        w.put(prefix + ".ssm_a", Nd4j.createFromArray(ssmA));
        w.put(prefix + ".ssm_dt.bias", Nd4j.createFromArray(dtBias));
        w.norm(prefix + ".ssm_norm.weight", GDN_V_DIM);

        w.norm(prefix + ".ffn_norm.weight", HIDDEN);
        w.proj(prefix + ".ffn_gate.weight", 0.10, INTERMEDIATE, HIDDEN);
        w.proj(prefix + ".ffn_up.weight", 0.10, INTERMEDIATE, HIDDEN);
        w.projZeroRow(prefix + ".ffn_down.weight", 0.08, HIDDEN - 1, HIDDEN, INTERMEDIATE);
    }

    private static void putGatedAttentionBlock(Weights w, String prefix, double amp, boolean cyclicShift) {
        w.norm(prefix + ".attn_norm.weight", HIDDEN);
        w.proj(prefix + ".attn_q.weight", amp, 2L * HEADS * HEAD_DIM, HIDDEN);
        w.proj(prefix + ".attn_k.weight", amp, (long) KV_HEADS * HEAD_DIM, HIDDEN);
        w.proj(prefix + ".attn_v.weight", amp, (long) KV_HEADS * HEAD_DIM, HIDDEN);
        w.norm(prefix + ".attn_q_norm.weight", HEAD_DIM);
        w.norm(prefix + ".attn_k_norm.weight", HEAD_DIM);
        w.projZeroRow(prefix + ".attn_output.weight", amp, HIDDEN - 1, HIDDEN, (long) HEADS * HEAD_DIM);

        w.norm(prefix + ".ffn_norm.weight", HIDDEN);
        if (cyclicShift) {
            // Channels 0..15 in SwiGLU rotate letter d -> (d+1)%16 while subtracting current d so
            // consecutive tokens cycle 'a'->'b'->...->'p'->'a' deterministically with distinct KV rows.
            float[] gate = new float[INTERMEDIATE * HIDDEN];
            float[] up = new float[INTERMEDIATE * HIDDEN];
            float[] down = new float[HIDDEN * INTERMEDIATE];
            for (int i = 0; i < 16; i++) {
                gate[i * HIDDEN + i] = 2.0f;
                up[i * HIDDEN + i] = 1.5f;
                int next = (i + 1) % 16;
                down[next * INTERMEDIATE + i] = 1.8f;
                down[i * INTERMEDIATE + i] = -1.2f;
            }
            for (int r = 16; r < INTERMEDIATE; r++) {
                for (int c = 0; c < HIDDEN; c++) {
                    gate[r * HIDDEN + c] = (float) (amp * 0.5 * Math.sin(0.31 * r + 0.73 * c));
                    up[r * HIDDEN + c] = (float) (amp * 0.5 * Math.cos(0.41 * r + 0.59 * c));
                }
            }
            for (int r = 0; r < HIDDEN - 1; r++) {
                for (int c = 16; c < INTERMEDIATE; c++) {
                    down[r * INTERMEDIATE + c] = (float) (amp * 0.4 * Math.sin(0.27 * r + 0.83 * c));
                }
            }
            w.put(prefix + ".ffn_gate.weight", Nd4j.createFromArray(gate).reshape(INTERMEDIATE, HIDDEN));
            w.put(prefix + ".ffn_up.weight", Nd4j.createFromArray(up).reshape(INTERMEDIATE, HIDDEN));
            w.put(prefix + ".ffn_down.weight", Nd4j.createFromArray(down).reshape(HIDDEN, INTERMEDIATE));
        } else {
            w.proj(prefix + ".ffn_gate.weight", amp, INTERMEDIATE, HIDDEN);
            w.proj(prefix + ".ffn_up.weight", amp, INTERMEDIATE, HIDDEN);
            w.projZeroRow(prefix + ".ffn_down.weight", amp * 0.8, HIDDEN - 1, HIDDEN, INTERMEDIATE);
        }
    }

    private static final class Weights {
        private final Map<String, INDArray> tensors = new HashMap<>();
        private int phase = 1;

        void put(String name, INDArray arr) {
            tensors.put(name, arr);
        }

        void norm(String name, int size) {
            float[] ones = new float[size];
            for (int i = 0; i < size; i++) {
                ones[i] = 1.0f;
            }
            put(name, Nd4j.createFromArray(ones));
        }

        void proj(String name, double amplitude, long... shape) {
            long count = 1;
            for (long d : shape) {
                count *= d;
            }
            float[] data = new float[(int) count];
            int p = phase++;
            for (int i = 0; i < data.length; i++) {
                data[i] = (float) (amplitude * Math.sin(0.61 * i + 2.17 * p
                        + 0.3 * Math.cos(1.7 * i * p)));
            }
            put(name, Nd4j.createFromArray(data).reshape(shape));
        }

        void projZeroRow(String name, double amplitude, int zeroRow, long rows, long cols) {
            float[] data = new float[(int) (rows * cols)];
            int p = phase++;
            for (int r = 0; r < rows; r++) {
                if (r == zeroRow) {
                    continue;
                }
                for (int c = 0; c < cols; c++) {
                    int idx = (int) (r * cols + c);
                    data[idx] = (float) (amplitude * Math.sin(0.61 * idx + 2.17 * p
                            + 0.3 * Math.cos(1.7 * idx * p)));
                }
            }
            put(name, Nd4j.createFromArray(data).reshape(rows, cols));
        }

        Map<String, INDArray> build() {
            return tensors;
        }
    }

    /**
     * Deterministic ASCII + ChatML + tool-call tokenizer with exact round-trip encode/decode.
     * Supports every printable ASCII character individually so constrained JSON/tool-call decoding
     * can emit any valid JSON schema cleanly.
     */
    static final class SyntheticChatMlTokenizer implements Tokenizer {

        private final Map<String, Integer> vocab = new LinkedHashMap<>();
        private final String[] idToTok = new String[VOCAB];
        private final Map<String, Integer> addedTokens = new LinkedHashMap<>();
        private final Set<Integer> specialIds = Set.of(
                PAD_ID, BOS_ID, EOS_ID, UNK_ID, IM_START_ID, TOOL_CALL_OPEN_ID, TOOL_CALL_CLOSE_ID);

        SyntheticChatMlTokenizer() {
            register(PAD_ID, "<|pad|>", true);
            register(BOS_ID, "<|bos|>", true);
            register(EOS_ID, "<|im_end|>", true);
            register(UNK_ID, "<|unk|>", true);
            register(IM_START_ID, "<|im_start|>", true);
            register(TOOL_CALL_OPEN_ID, "<tool_call>", true);
            register(TOOL_CALL_CLOSE_ID, "</tool_call>", true);
            register(NEWLINE_ID, "\n", false);
            for (int ch = 32; ch <= 126; ch++) {
                register(ASCII_OFFSET + (ch - 32), String.valueOf((char) ch), false);
            }
            for (int id = ASCII_OFFSET + 95; id < VOCAB; id++) {
                register(id, "<extra_" + id + ">", false);
            }
        }

        private void register(int id, String tok, boolean added) {
            idToTok[id] = tok;
            vocab.put(tok, id);
            if (added) {
                addedTokens.put(tok, id);
            }
        }

        @Override
        public Encoding encode(String text, boolean addSpecialTokens) {
            List<Integer> ids = new ArrayList<>();
            List<String> toks = new ArrayList<>();
            if (text != null) {
                int i = 0;
                int len = text.length();
                while (i < len) {
                    int matchedId = -1;
                    String matchedTok = null;
                    for (Map.Entry<String, Integer> e : addedTokens.entrySet()) {
                        String k = e.getKey();
                        if (text.startsWith(k, i)) {
                            matchedId = e.getValue();
                            matchedTok = k;
                            break;
                        }
                    }
                    if (matchedId >= 0) {
                        ids.add(matchedId);
                        toks.add(matchedTok);
                        i += matchedTok.length();
                        continue;
                    }
                    char ch = text.charAt(i);
                    if (ch == '\n') {
                        ids.add(NEWLINE_ID);
                        toks.add("\n");
                    } else if (ch >= 32 && ch <= 126) {
                        int id = ASCII_OFFSET + (ch - 32);
                        ids.add(id);
                        toks.add(idToTok[id]);
                    } else if (ch == '\r' || ch == '\t') {
                        ids.add(ASCII_OFFSET); // space
                        toks.add(" ");
                    } else {
                        ids.add(UNK_ID);
                        toks.add(idToTok[UNK_ID]);
                    }
                    i++;
                }
            }
            int[] arr = new int[ids.size()];
            int[] mask = new int[ids.size()];
            for (int idx = 0; idx < ids.size(); idx++) {
                arr[idx] = ids.get(idx);
                mask[idx] = 1;
            }
            return Encoding.builder()
                    .ids(arr)
                    .attentionMask(mask)
                    .tokens(toks.toArray(new String[0]))
                    .build();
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
            if (ids == null || ids.length == 0) {
                return "";
            }
            StringBuilder sb = new StringBuilder(ids.length);
            for (int id : ids) {
                if (id < 0 || id >= VOCAB) {
                    continue;
                }
                if (skipSpecialTokens && specialIds.contains(id)) {
                    continue;
                }
                sb.append(idToTok[id]);
            }
            return sb.toString();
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
            return VOCAB;
        }

        @Override
        public Integer getTokenId(String token) {
            return vocab.get(token);
        }

        @Override
        public String getToken(int id) {
            return (id >= 0 && id < VOCAB) ? idToTok[id] : null;
        }

        @Override
        public String getChatTemplate() {
            return CHAT_TEMPLATE;
        }

        @Override
        public String getBosToken() {
            return idToTok[BOS_ID];
        }

        @Override
        public String getEosToken() {
            return idToTok[EOS_ID];
        }

        @Override
        public String applyChatTemplate(List<ChatTemplate.Message> messages, boolean addGenerationPrompt) {
            ChatTemplate.Request req = ChatTemplate.Request.builder()
                    .messages(messages)
                    .addGenerationPrompt(addGenerationPrompt)
                    .build();
            return applyChatTemplate(req, null);
        }

        @Override
        public String applyChatTemplate(ChatTemplate.Request request) {
            return applyChatTemplate(request, null);
        }

        @Override
        public String applyChatTemplate(ChatTemplate.Request request, String chatTemplateOverride) {
            StringBuilder sb = new StringBuilder();
            if (request.getTools() != null && !request.getTools().isEmpty()) {
                sb.append("<|im_start|>system\nYou have tools: ");
                for (ChatTemplate.Tool tool : request.getTools()) {
                    sb.append(tool.getName()).append(' ');
                }
                sb.append("<|im_end|>\n");
            }
            if (request.getMessages() != null) {
                for (ChatTemplate.Message msg : request.getMessages()) {
                    sb.append("<|im_start|>").append(msg.getRole()).append('\n')
                            .append(msg.getContent() != null ? msg.getContent() : "")
                            .append("<|im_end|>\n");
                }
            }
            if (request.isAddGenerationPrompt()) {
                sb.append("<|im_start|>assistant\n");
            }
            return sb.toString();
        }

        @Override
        public String applyChatTemplateContext(String contextJson) {
            return "<|im_start|>user\n" + (contextJson != null ? contextJson : "") + "<|im_end|>\n<|im_start|>assistant\n";
        }

        @Override
        public Map<String, Integer> getVocab() {
            return Collections.unmodifiableMap(vocab);
        }

        @Override
        public int getPadTokenId() {
            return PAD_ID;
        }

        @Override
        public int getBosTokenId() {
            return BOS_ID;
        }

        @Override
        public int getEosTokenId() {
            return EOS_ID;
        }

        @Override
        public int getUnkTokenId() {
            return UNK_ID;
        }

        @Override
        public Set<Integer> getSpecialTokenIds() {
            return specialIds;
        }

        @Override
        public Map<String, Integer> getAddedTokens() {
            return Collections.unmodifiableMap(addedTokens);
        }

        @Override
        public Set<Integer> getGenerationStopTokenIds() {
            return Set.of(EOS_ID);
        }

        @Override
        public Set<Integer> getChatTemplateStopTokenIds(String chatTemplateOverride) {
            return Set.of(EOS_ID);
        }

        @Override
        public boolean isValid() {
            return true;
        }

        @Override
        public void close() {
            // No native resources.
        }
    }
}
