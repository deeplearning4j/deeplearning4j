/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

/**
 * Source guards for three recurrent and LLM op defects that no CPU run can observe. They read the libnd4j sources and
 * pin the shape of the fix, so a later edit cannot quietly put the defect back; the runtime behavior of the ops is
 * covered by the op tests next to this one.
 *
 * <p>Retirement of temporaries. An op body enqueues kernels on the op's stream and returns while they are still
 * running. An array the body made for them (a cast, a staged result, a reshape that had to copy, a stack array) that
 * is freed by a plain {@code delete}, by a {@code std::unique_ptr} or by a stack destructor returns its storage to the
 * pool under those kernels. {@code MmulHelper::deleteTemporary} retires such an array on the op's stream, behind its
 * last consumer, without a host-side wait (none is allowed under CUDA graph capture). A view owns no storage, so
 * deleting one stays a plain delete and the tests below leave the view deletes alone.
 *
 * <p>Per-op render guards. Each op of a translation unit that renders several ops is compiled under its own
 * {@code NOT_EXCLUDED(OP_<name>)} guard, so a build that selects only one of them does not drag the others in.
 *
 * <p>Symbol anchors. A comment that cites {@code file.cpp:NNN} goes stale the first time the cited file gains a line.
 * The recurrent row comments of the KernelSpec tables cite the {@code CUSTOM_OP_IMPL} symbol of the op instead, and
 * this test checks that every symbol they name is still defined where they say.
 */
@Tag("source-lint")
@Tag(TagNames.BACKEND_FREE)
class RecurrentLlmOpSourceContractTest {

    private static final String OPS = "ops/declarable/";
    private static final String NN = OPS + "generic/nn/";
    private static final String RECURRENT = NN + "recurrent/";
    private static final String CUDA = OPS + "helpers/cuda/";
    private static final String RETIRE_OWNED = "for (auto arr : owned) MmulHelper::deleteTemporary(arr);";
    private static final String RETIRE_IN_REVERSE =
            "for (auto it = arrays.rbegin(); it != arrays.rend(); ++it) MmulHelper::deleteTemporary(*it);";
    private static final Pattern DELETE_TOKEN = Pattern.compile("(?<![A-Za-z0-9_])delete(?![A-Za-z0-9_])");

    /**
     * Per file, the arrays an op body (or a CUDA helper) makes for the work it enqueues on the op's stream and then
     * has to retire: each must be retired through the stream-ordered helper and none may be freed by a plain delete.
     */
    private static final String[][] OWNERS = {
            {NN + "xw_plus_b.cpp", "bReshaped", "wTransposed", "xTransposed", "zTransposed", "xReshaped",
                    "zReshaped", "xCast", "wCast", "bCast", "assign"},
            {CUDA + "lstm.cu", "mmulXt", "mmulHt", "addMmuls", "peepholeFirst", "peepholeSecond", "sigmoidZft",
                    "sigmoidZit", "tanhZct", "zftPlusBias", "sigmoidZftMulCt1", "sigmoidZitMulTanhZct",
                    "sigmoidOut", "peepholeThird", "sigmoidZot", "tanhCt", "assign", "htNoPeepHole", "z",
                    "peepholeI", "peepholeF", "temp", "prod", "m", "concatOut"},
            {CUDA + "sru.cu", "fInPtr", "rInPtr", "oneMinusFPtr", "fMulC0", "oneMinusFMulZ", "cAssignPtr",
                    "oneMinusRPtr", "activationC", "rMulAct", "oneMinusRMulX", "resultPtr", "z", "f", "r", "ct_1"},
            {RECURRENT + "lstmLayerCell.cpp", "z", "a", "h", "c"},
            {RECURRENT + "dynamicBidirectionalRNN.cpp", "seqLen"},
            {NN + "ssm_compat_ops.cpp", "aBar", "bBar", "dZero"},
            {NN + "llm_norm_moe_ops.cpp", "normFlat", "normalized", "var", "centered", "mean", "grouped",
                    "quotient", "meanProbs", "meanMask", "in3", "prod"},
            {NN + "embedding_lookup.cpp", "stacked"},
            {NN + "multi_head_dot_product_attention.cpp", "attnContig", "epsPostReshape", "epsPermDup", "epsPerm",
                    "attnContigBp"},
            {NN + "token_sample.cpp", "working"},
            {CUDA + "merge_attention_states.cu", "tempAttn", "tempLse"},
            {CUDA + "speculative_decoding.cu", "argmaxTokens"},
            {CUDA + "gated_delta_net_block.cu", "xConv", "xReshaped", "qkvProjected", "betaProjected",
                    "gateProjected", "betaReshaped", "gateReshaped", "qkvReshaped", "Q", "Kmat", "V", "gdnOutput",
                    "gdnFlat", "finalOutput", "finalReshaped"},
            {CUDA + "moe_weighted_sum.cu", "weightsOwned"},
            {CUDA + "weight_dequant.cu", "dequantized"},
            {CUDA + "two_way_cross_attention.cu", "logits1", "logits2"},
            {CUDA + "two_way_cross_attention_bp.cu", "attn1", "attn2"},
    };

    /**
     * Per op of the dense and scan recurrent rows: the KernelSpec row name, the op source that defines it and the
     * start of its {@code CUSTOM_OP_IMPL} declaration, which is what the row comment cites.
     */
    private static final String[][] RECURRENT_ROW_SYMBOLS = {
            {"mamba2_ssm", NN + "mamba2_ssm.cpp", "CUSTOM_OP_IMPL(mamba2_ssm, 5, 2,"},
            {"gated_delta_rule", NN + "gated_delta_rule.cpp", "CUSTOM_OP_IMPL(gated_delta_rule, 5, 2,"},
            {"gated_delta_rule_with_prefix", NN + "gated_delta_rule.cpp",
                    "CUSTOM_OP_IMPL(gated_delta_rule_with_prefix, 5, 3,"},
            {"rwkv_wkv6", NN + "rwkv_ops.cpp", "CUSTOM_OP_IMPL(rwkv_wkv6, 6, 2,"},
            {"rwkv_wkv7", NN + "rwkv_ops.cpp", "CUSTOM_OP_IMPL(rwkv_wkv7, 7, 2,"},
            {"lstmLayer", RECURRENT + "lstmLayer.cpp", "CUSTOM_OP_IMPL(lstmLayer, 3, 1, false, 1, 5)"},
            {"gru", RECURRENT + "gru.cpp", "CUSTOM_OP_IMPL(gru, 5, 1, false, 0, 0)"},
            {"sru", RECURRENT + "sru.cpp", "CUSTOM_OP_IMPL(sru, 4, 2, false, 0, 0)"},
            {"static_rnn", RECURRENT + "staticRNN.cpp", "CUSTOM_OP_IMPL(static_rnn, 4, 2, false, 0, 0)"},
            {"dynamic_rnn", RECURRENT + "dynamicRNN.cpp", "CUSTOM_OP_IMPL(dynamic_rnn, 4, 2, false, 0, 0)"},
    };

    // ------------------------------------------------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------------------------------------------------

    private static Path includeRoot() {
        return Path.of("..").toAbsolutePath().normalize().resolve("libnd4j/include");
    }

    private static String raw(Path path) throws IOException {
        // ISO-8859-1 maps every byte, so a stray non-UTF-8 byte in a comment cannot fail the read
        return new String(Files.readAllBytes(path), StandardCharsets.ISO_8859_1).replace("\r\n", "\n");
    }

    private static String raw(String relative) throws IOException {
        return raw(includeRoot().resolve(relative));
    }

    /** The source with its comments removed, so prose about "a plain delete" is not mistaken for code. */
    private static String code(String source) {
        StringBuilder out = new StringBuilder(source.length());
        int length = source.length();
        int at = 0;
        while (at < length) {
            char c = source.charAt(at);
            char next = at + 1 < length ? source.charAt(at + 1) : '\0';
            if (c == '/' && next == '/') {
                while (at < length && source.charAt(at) != '\n') at++;
            } else if (c == '/' && next == '*') {
                int end = source.indexOf("*/", at + 2);
                at = end < 0 ? length : end + 2;
                out.append(' ');
            } else if (c == '"') {
                out.append(c);
                at++;
                while (at < length && source.charAt(at) != '"' && source.charAt(at) != '\n') {
                    if (source.charAt(at) == '\\' && at + 1 < length) out.append(source.charAt(at++));
                    out.append(source.charAt(at++));
                }
                if (at < length && source.charAt(at) == '"') {
                    out.append('"');
                    at++;
                }
            } else {
                out.append(c);
                at++;
            }
        }
        return out.toString();
    }

    private static String firstMatch(Pattern pattern, String text) {
        Matcher matcher = pattern.matcher(text);
        return matcher.find() ? matcher.group() : "";
    }

    private static int count(String text, String needle) {
        int found = 0;
        for (int at = text.indexOf(needle); at >= 0; at = text.indexOf(needle, at + needle.length())) found++;
        return found;
    }

    /** True when the code frees the named array with a plain {@code delete name;}. */
    private static boolean plainlyDeletes(String code, String name) {
        return Pattern.compile("(?<![A-Za-z0-9_])delete\\s+" + Pattern.quote(name) + "\\s*;").matcher(code).find();
    }

    /** True when the code retires the named array on the op's stream. */
    private static boolean retires(String code, String name) {
        return code.contains("MmulHelper::deleteTemporary(" + name + ")")
                || code.contains("retireTemporary(context, " + name + ")");
    }

    /**
     * The text from the {@code #if NOT_EXCLUDED(name)} line through its closing
     * {@code #endif // NOT_EXCLUDED(name)} line.
     */
    private static String guarded(String source, String name) {
        Matcher begin = Pattern.compile("(?m)^#if NOT_EXCLUDED\\(" + name + "\\)[ \\t]*$").matcher(source);
        assertTrue(begin.find(), "no '#if NOT_EXCLUDED(" + name + ")' guard line");
        Matcher end = Pattern.compile("(?m)^#endif[ \\t]*//[ \\t]*NOT_EXCLUDED\\(" + name + "\\)[ \\t]*$")
                .matcher(source);
        assertTrue(end.find(begin.end()), "no '#endif // NOT_EXCLUDED(" + name + ")' closing line");
        return source.substring(begin.start(), end.end());
    }

    /** The text of a header guard {@code #if NOT_EXCLUDED(name)} up to the first {@code #endif} (headers do not label it). */
    private static String headerGuarded(String source, String name) {
        Matcher guard = Pattern.compile("(?ms)^#if NOT_EXCLUDED\\(" + name + "\\)[ \\t]*$(.*?)^#endif").matcher(source);
        assertTrue(guard.find(), "no '#if NOT_EXCLUDED(" + name + ")' guard in the header");
        return guard.group(1);
    }

    // ------------------------------------------------------------------------------------------------------------
    // retirement of temporaries
    // ------------------------------------------------------------------------------------------------------------

    @Test
    void theCitedGruAndSruCellSitesRetireTheirConvertedTemporariesWithDeleteTemporary() throws IOException {
        String gru = code(raw(RECURRENT + "gru.cpp"));
        String gruCell = code(raw(RECURRENT + "gruCell.cpp"));
        String sruCell = code(raw(RECURRENT + "sruCell.cpp"));

        // gru and gru_bp each stage their converted inputs and results (gru via RAII OwnedTemporaries, gru_bp via
        // owned vector); gruCell and sruCell stage theirs via RAII OwnedTemporaries.
        assertEquals(2, count(gru, RETIRE_OWNED) + count(gru, RETIRE_IN_REVERSE),
                "gru and gru_bp each retire the arrays they converted or staged");
        assertEquals(1, count(gruCell, RETIRE_OWNED) + count(gruCell, RETIRE_IN_REVERSE),
                "gruCell retires the arrays it converted or staged");
        assertEquals(1, count(sruCell, RETIRE_OWNED) + count(sruCell, RETIRE_IN_REVERSE),
                "sruCell retires the arrays it converted or staged");

        for (String body : List.of(gru, gruCell, sruCell)) {
            assertTrue(body.contains("owned.push_back(converted);") || body.contains("owned.keep(converted);"),
                    "converted inputs are kept in the owned list");
            assertTrue(body.contains("helpers/MmulHelper.h"), "the stream-ordered retirement is declared");
            assertFalse(DELETE_TOKEN.matcher(body).find(),
                    "these bodies own only converted temporaries; none of them may be freed by a plain delete");
        }
    }

    @Test
    void everyOwnedVectorOfAGenericOpIsRetiredThroughDeleteTemporary() throws IOException {
        List<Path> sources;
        try (Stream<Path> walk = Files.walk(includeRoot().resolve(OPS + "generic"))) {
            sources = walk.filter(path -> path.toString().endsWith(".cpp")).collect(Collectors.toList());
        }
        Pattern vectorDeclaration = Pattern.compile("std::vector<\\s*(sd::)?NDArray\\s*\\*\\s*>\\s+owned\\b");
        Pattern vectorRetirement = Pattern.compile("for\\s*\\(.*\\bowned\\b.*\\)\\s*MmulHelper::deleteTemporary\\(");
        Pattern guardDeclaration = Pattern.compile("\\bstruct\\s+OwnedTemporaries\\b");

        int declaring = 0;
        for (Path source : sources) {
            String body = code(raw(source));
            boolean hasVector = vectorDeclaration.matcher(body).find();
            boolean hasGuard = guardDeclaration.matcher(body).find();
            if (!hasVector && !hasGuard) continue;
            declaring++;
            if (hasVector) {
                assertTrue(vectorRetirement.matcher(body).find(),
                        source.getFileName() + " keeps a vector of owned temporaries but never retires it through "
                                + "MmulHelper::deleteTemporary");
            }
            if (hasGuard) {
                assertTrue(body.contains(RETIRE_IN_REVERSE),
                        source.getFileName() + " keeps an OwnedTemporaries guard but never retires it through "
                                + "MmulHelper::deleteTemporary");
            }
        }
        // gru, gruCell, sruCell, mixture_of_experts, gated_linear_attn_op, linear_attention_decode,
        // moe_shared_experts, segment_gemm_ops, dot_product_attention_v2 (+ merge_max): non-vacuous sweep
        assertTrue(declaring >= 9, "expected at least nine generic ops with an owned list, found " + declaring);
    }

    @Test
    void ownersOfTheConvertedBodiesAreRetiredOnTheOpStreamAndNeverPlainlyDeleted() throws IOException {
        for (String[] row : OWNERS) {
            String file = row[0];
            String body = code(raw(file));
            assertTrue(body.contains("helpers/MmulHelper.h"), file + ": MmulHelper.h is not included");
            for (int i = 1; i < row.length; i++) {
                String owner = row[i];
                assertTrue(retires(body, owner),
                        file + ": " + owner + " is not retired through MmulHelper::deleteTemporary");
                assertFalse(plainlyDeletes(body, owner),
                        file + ": " + owner + " is freed by a plain delete under the work that reads it");
            }
        }
    }

    @Test
    void resultSetsOfInnerOpsAreRetiredByTheOpNotByTheirDestructor() throws IOException {
        // an inner op's results are read by the kernels the op queued; ~ResultSet frees them by a plain delete
        String ssm = code(raw(NN + "ssm_compat_ops.cpp"));
        assertTrue(ssm.contains("res.setNonRemovable();"), "ssm_conv takes its results out of the ResultSet");
        assertTrue(ssm.contains("MmulHelper::deleteTemporary(res.at(i))"), "ssm_conv retires each result");

        String moe = code(raw(NN + "llm_norm_moe_ops.cpp"));
        assertTrue(moe.contains("gathered.setNonRemovable();"), "sparse_mul_mat takes the gathered rows out of the set");
        assertTrue(moe.contains("MmulHelper::deleteTemporary(gathered.at(i))"), "sparse_mul_mat retires each row");

        String birnn = code(raw(RECURRENT + "dynamicBidirectionalRNN.cpp"));
        assertTrue(birnn.contains("void retireResults(ResultSet& results)"));
        assertTrue(birnn.contains("results.setNonRemovable();"));
        assertTrue(birnn.contains("MmulHelper::deleteTemporary(results.at(i))"));
        for (String results : List.of("resultsOut", "resultsBW", "resultsIn", "resultsFW")) {
            assertTrue(birnn.contains("retireResults(" + results + ");"),
                    "dynamic_bidirectional_rnn must retire " + results + " itself");
        }
    }

    @Test
    void scratchGuardsAndHeapScratchRetireThroughDeleteTemporary() throws IOException {
        // lstmLayer_bp: a guard retires the expanded gradients on every path, last made first
        String lstmLayer = code(raw(RECURRENT + "lstmLayer.cpp"));
        assertTrue(lstmLayer.contains("struct LstmLayerBpTemporaries {"));
        assertTrue(lstmLayer.contains("LstmLayerBpTemporaries temporaries;"));
        assertTrue(lstmLayer.contains("temporaries.dLdh = NDArrayFactory::valueOf("));
        assertTrue(lstmLayer.contains("temporaries.dLdhL = NDArrayFactory::valueOf("));
        assertTrue(lstmLayer.contains("temporaries.dLdcL = NDArrayFactory::valueOf("));
        int dLdcL = lstmLayer.indexOf("MmulHelper::deleteTemporary(dLdcL);");
        int dLdhL = lstmLayer.indexOf("MmulHelper::deleteTemporary(dLdhL);");
        int dLdh = lstmLayer.indexOf("MmulHelper::deleteTemporary(dLdh);");
        assertTrue(dLdcL >= 0 && dLdcL < dLdhL && dLdhL < dLdh, "the guard retires dLdcL, dLdhL, dLdh in that order");
        assertFalse(lstmLayer.contains("unique_ptr"), "no smart pointer frees an array the time loop reads");

        // the multi-head attention forward and backward share one scratch guard
        String attention = code(raw(NN + "multi_head_dot_product_attention.cpp"));
        assertTrue(attention.contains("struct AttentionScratch {"));
        assertEquals(2, count(attention, "AttentionScratch scratch;"), "forward and backward each own a scratch");
        assertTrue(attention.contains(RETIRE_IN_REVERSE));

        // the fused rms-norm + swiglu composite keeps every temporary and view wrapper in one guard
        String swiglu = code(raw(OPS + "helpers/impl/fused_rms_norm_swiglu.cpp"));
        assertTrue(swiglu.contains("struct SwiGLUTemps {"));
        assertEquals(2, count(swiglu, "SwiGLUTemps temps;"), "both composites own a guard");
        assertTrue(swiglu.contains(RETIRE_IN_REVERSE));

        // token_sample: the working copy the sampling kernels read
        String tokenSample = code(raw(NN + "token_sample.cpp"));
        assertTrue(tokenSample.contains("NDArray* working = logits->dup('c');"));
        assertFalse(tokenSample.contains("unique_ptr"), "no smart pointer frees the working copy");

        // arrays that used to live on the stack are made on the heap so they can be retired on the stream
        String lstmCuda = code(raw(CUDA + "lstm.cu"));
        assertTrue(lstmCuda.contains("NDArray* concatOut = new NDArray("));
        assertFalse(Pattern.compile("\\bNDArray\\s+concatOut\\b").matcher(lstmCuda).find(),
                "concatOut is read by the mmul that follows it and must not be a stack array");
        String sruCuda = code(raw(CUDA + "sru.cu"));
        assertTrue(sruCuda.contains("static SD_INLINE NDArray* activation(NDArray& arr)"));
        assertTrue(sruCuda.contains("NDArray* activationC = activation(*c);"));
        assertFalse(Pattern.compile("\\bNDArray\\s+activationC\\b").matcher(sruCuda).find(),
                "activationC is read by the multiply that follows it and must not be a stack array");
        assertTrue(code(raw(RECURRENT + "lstmLayerCell.cpp")).contains("NDArray *z = new NDArray("));
        assertTrue(code(raw(NN + "ssm_compat_ops.cpp")).contains("NDArray* aBar = new NDArray("));
        assertTrue(code(raw(NN + "embedding_lookup.cpp")).contains("NDArray* stacked = new NDArray("));
    }

    // ------------------------------------------------------------------------------------------------------------
    // per-op render guards
    // ------------------------------------------------------------------------------------------------------------

    @Test
    void sruOpsRenderUnderTheirOwnOpGuardsAndNotUnderOpSruAlone() throws IOException {
        String sru = raw(RECURRENT + "sru.cpp");
        assertTrue(sru.contains("#if NOT_EXCLUDED(OP_sru) || NOT_EXCLUDED(OP_sru_bp) || NOT_EXCLUDED(OP_sru_bi)"
                        + " || NOT_EXCLUDED(OP_sru_bi_bp)"),
                "the translation unit renders when any of its four ops is selected");

        String[] ops = {"sru", "sru_bp", "sru_bi", "sru_bi_bp"};
        for (String op : ops) {
            String region = guarded(sru, "OP_" + op);
            assertTrue(region.contains("CUSTOM_OP_IMPL(" + op + ", "), op + " is defined under its own guard");
            assertTrue(region.contains("DECLARE_TYPES(" + op + ")"), op + " declares its types under its own guard");
            assertTrue(region.contains("DECLARE_SHAPE_FN(" + op + ")"), op + " declares its shape under its own guard");
            for (String other : ops) {
                if (other.equals(op)) continue;
                assertFalse(region.contains("CUSTOM_OP_IMPL(" + other + ", "),
                        "the OP_" + op + " guard also renders " + other);
            }
        }

        // the declarations in the header carry the same per-op guards
        String header = raw(OPS + "headers/recurrent.h");
        assertTrue(headerGuarded(header, "OP_sru").contains("DECLARE_CUSTOM_OP(sru, 4, 2, false, 0, 0);"));
        assertTrue(headerGuarded(header, "OP_sru_bp").contains("DECLARE_CUSTOM_OP(sru_bp, 7, 4, true, 0, 0);"));
        assertTrue(headerGuarded(header, "OP_sru_bi").contains("DECLARE_CUSTOM_OP(sru_bi, 4, 2, true, 0, 0);"));
        assertTrue(headerGuarded(header, "OP_sru_bi_bp").contains("DECLARE_CUSTOM_OP(sru_bi_bp, 7, 4, true, 0, 0);"));
    }

    @Test
    void lstmTimeLoopsRenderUnderTheirOwnOpGuards() throws IOException {
        String lstm = raw(OPS + "helpers/impl/lstm.cpp");
        assertTrue(lstm.contains("#if NOT_EXCLUDED(OP_lstm) || NOT_EXCLUDED(OP_lstmBlock)"),
                "the translation unit renders when either op is selected");

        String blockLoop = guarded(lstm, "OP_lstmBlock");
        assertTrue(blockLoop.contains("void lstmBlockTimeLoop("), "lstmBlockTimeLoop belongs to op lstmBlock");
        assertFalse(blockLoop.contains("lstmTimeLoop("), "op lstmBlock must not render lstm's time loop");

        String plainLoop = guarded(lstm, "OP_lstm");
        assertTrue(plainLoop.contains("void lstmTimeLoop("), "lstmTimeLoop belongs to op lstm");
        assertFalse(plainLoop.contains("lstmBlockTimeLoop("),
                "a build that selects only lstm must not render lstmBlockTimeLoop");

        String header = raw(OPS + "headers/recurrent.h");
        assertTrue(headerGuarded(header, "OP_lstm").contains("DECLARE_CUSTOM_OP(lstm, 8, 2, false, 3, 2);"));
        assertTrue(headerGuarded(header, "OP_lstmBlock").contains("DECLARE_CUSTOM_OP(lstmBlock, 9, 7, false, 2, 2);"));
    }

    // ------------------------------------------------------------------------------------------------------------
    // symbol anchors
    // ------------------------------------------------------------------------------------------------------------

    @Test
    void recurrentKernelSpecRowCommentsCiteSymbolsNotLineAnchors() throws IOException {
        Pattern lineAnchor = Pattern.compile("[A-Za-z0-9_]+\\.(cpp|cu|cuh|h):[0-9]+");

        String rowsRc = raw("graph/kernelspec/impl/KernelSpecRowsRC.cpp");
        assertTrue(rowsRc.length() > 1000, "the recurrent row table was not read");
        assertEquals("", firstMatch(lineAnchor, rowsRc), "KernelSpecRowsRC.cpp cites a line anchor");

        String table = raw("graph/kernelspec/impl/KernelSpecOpTable.cpp");
        int begin = table.indexOf("mamba2_ssm and gated_delta_rule: FUSED_LLM rows");
        int end = table.indexOf("token_sample: a DATA_MOVEMENT row whose math", begin);
        assertTrue(begin >= 0 && end > begin, "the recurrent row block of KernelSpecOpTable.cpp was not found");
        String region = table.substring(begin, end);
        assertEquals("", firstMatch(lineAnchor, region),
                "a recurrent row comment of KernelSpecOpTable.cpp cites a line anchor");

        // The recurrent contract files the row tables lean on: same no-line-anchor rule.
        String layerContract = raw("graph/kernelspec/impl/RecurrentLayerContract.cpp");
        assertEquals("", firstMatch(lineAnchor, layerContract),
                "RecurrentLayerContract.cpp cites a line anchor");
        String denseContract = raw("graph/kernelspec/impl/DenseRecurrenceContract.cpp");
        assertEquals("", firstMatch(lineAnchor, denseContract),
                "DenseRecurrenceContract.cpp cites a line anchor");

        // The recurrent Java javadocs: same rule (they cite symbols, not line anchors).
        Path nd4jApiOpsRoot = includeRoot().getParent().getParent()
                .resolve("nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/linalg/api/ops");
        for (String[] file : new String[][] {{"impl/layers/recurrent/SRUCell.java"},
                {"impl/layers/recurrent/GRUBp.java"}, {"impl/layers/recurrent/LSTMLayerBp.java"},
                {"impl/layers/recurrent/RecurrentCellMath.java"}}) {
            String javadoc = raw(nd4jApiOpsRoot.resolve(file[0]));
            assertEquals("", firstMatch(lineAnchor, javadoc), file[0] + " cites a line anchor");
        }

        // what the comments cite instead must still exist where they say
        for (String[] row : RECURRENT_ROW_SYMBOLS) {
            assertTrue(region.contains(row[2]), "the " + row[0] + " row comment does not cite " + row[2]);
            assertTrue(raw(row[1]).contains(row[2]), row[1] + " no longer defines " + row[2]);
        }
        String gru = raw(RECURRENT + "gru.cpp");
        assertTrue(region.contains("validGruParameters(block)") && gru.contains("static bool validGruParameters("));
        assertTrue(region.contains("helpers::valueInputJoinType") && gru.contains("helpers::valueInputJoinType("));
        assertTrue(region.contains("ValueInputStage")
                && raw(RECURRENT + "sru.cpp").contains("helpers::ValueInputStage stage("));
        assertTrue(region.contains("lstmLayerValueInputs")
                && raw(RECURRENT + "lstmLayer.cpp").contains("static bool lstmLayerValueInputs("));
        assertFalse(region.contains("isR() REQUIRE_TRUE"),
                "gru and sru convert mixed input types; they no longer REQUIRE one shared dtype");
    }
}
