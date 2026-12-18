/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.ggml.format;

import org.junit.jupiter.api.Test;
import org.nd4j.ggml.GGMLImportException;
import org.nd4j.ggml.format.GGMLDataType;
import org.nd4j.ggml.format.GGMLFormatDetector;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.ggml.format.GGMLTensorInfo;
import org.nd4j.ggml.format.GGUFFileType;
import org.nd4j.ggml.format.GGUFHeader;
import org.nd4j.ggml.quantization.Dequantizer;
import org.nd4j.ggml.quantization.DequantizerFactory;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TestGgufTypeDetection {

    @Test
    void decodesStandardLlamaCppFileTypes() {
        assertEquals(GGUFFileType.ALL_F32, GGUFFileType.fromCode(0));
        assertFalse(GGUFFileType.ALL_F32.isQuantized());
        assertEquals("F32", GGUFFileType.shortNameForCode(0));

        assertEquals(GGUFFileType.MOSTLY_Q4_K_M, GGUFFileType.fromCode(15));
        assertTrue(GGUFFileType.MOSTLY_Q4_K_M.isQuantized());
        assertEquals("Q4_K_M", GGUFFileType.shortNameForCode(15));

        assertEquals(GGUFFileType.MOSTLY_IQ4_XS, GGUFFileType.fromCode(30));
        assertEquals("IQ4_XS", GGUFFileType.shortNameForCode(30));

        assertEquals(GGUFFileType.MOSTLY_BF16, GGUFFileType.fromCode(32));
        assertFalse(GGUFFileType.MOSTLY_BF16.isQuantized());
        assertEquals("BF16", GGUFFileType.shortNameForCode(32));

        assertEquals(GGUFFileType.MOSTLY_MXFP4_MOE, GGUFFileType.fromCode(38));
        assertEquals("MXFP4_MOE", GGUFFileType.shortNameForCode(38));

        assertNull(GGUFFileType.fromCode(999));
        assertEquals("TYPE_999", GGUFFileType.shortNameForCode(999));
    }

    @Test
    void describesGgufModelTypeQuantizationAndTensorHistogram() {
        Map<String, Object> kv = new HashMap<>();
        kv.put(GGUFHeader.KEY_GENERAL_TYPE, "model");
        kv.put(GGUFHeader.KEY_GENERAL_ARCHITECTURE, "qwen3moe");
        kv.put(GGUFHeader.KEY_GENERAL_NAME, "Qwen3-30B-A3B");
        kv.put(GGUFHeader.KEY_GENERAL_FILE_TYPE, 15);
        kv.put(GGUFHeader.KEY_GENERAL_QUANTIZATION_VERSION, 2);
        kv.put(GGUFHeader.KEY_SPLIT_NO, 0);
        kv.put(GGUFHeader.KEY_SPLIT_COUNT, 3);
        kv.put("qwen3moe" + GGUFHeader.KEY_BLOCK_COUNT, 48);
        kv.put("qwen3moe" + GGUFHeader.KEY_EMBEDDING_LENGTH, 2048);
        kv.put("qwen3moe" + GGUFHeader.KEY_CONTEXT_LENGTH, 32768);
        kv.put("qwen3moe" + GGUFHeader.KEY_EXPERT_COUNT, 128);
        kv.put("qwen3moe" + GGUFHeader.KEY_EXPERT_USED_COUNT, 8);

        GGUFHeader header = GGUFHeader.builder().version(3).metadata(kv).build();
        List<GGMLTensorInfo> tensors = Arrays.asList(
                GGMLTensorInfo.builder().name("blk.0.attn_q.weight").dataType(GGMLDataType.GGML_TYPE_Q4_K).shape(new long[]{2048, 2048}).build(),
                GGMLTensorInfo.builder().name("blk.0.attn_k.weight").dataType(GGMLDataType.GGML_TYPE_Q4_K).shape(new long[]{2048, 512}).build(),
                GGMLTensorInfo.builder().name("output.weight").dataType(GGMLDataType.GGML_TYPE_Q6_K).shape(new long[]{2048, 151936}).build(),
                GGMLTensorInfo.builder().name("blk.0.attn_norm.weight").dataType(GGMLDataType.GGML_TYPE_F32).shape(new long[]{2048}).build()
        );

        GGMLMetadata meta = GGMLMetadata.fromGGUF(header, tensors);
        assertEquals(3, meta.getGgufVersion());
        assertEquals("model", meta.getGeneralType());
        assertEquals(15, meta.getFileTypeCode());
        assertEquals(GGUFFileType.MOSTLY_Q4_K_M, meta.getFileType());
        assertEquals("Q4_K_M", meta.getEffectiveQuantizationName());
        assertEquals(3, meta.getSplitCount());
        assertEquals(2, meta.getTensorDataTypeCounts().get(GGMLDataType.GGML_TYPE_Q4_K));

        String desc = meta.describeGgufType();
        assertTrue(desc.contains("GGUF v3 [model]"), desc);
        assertTrue(desc.contains("arch=qwen3moe"), desc);
        assertTrue(desc.contains("quant=Q4_K_M (file_type=15, qver=2)"), desc);
        assertTrue(desc.contains("experts=128(top-8)"), desc);
        assertTrue(desc.contains("shards=3"), desc);
        assertTrue(desc.contains("Q4_K:2"), desc);
        assertTrue(desc.contains("Q6_K:1"), desc);
    }

    @Test
    void detectsMmprojAndFallsBackToDominantTensorQuantWhenFileTypeAbsent() {
        Map<String, Object> kv = new HashMap<>();
        kv.put(GGUFHeader.KEY_GENERAL_ARCHITECTURE, "clip");
        kv.put("clip.has_vision_encoder", Boolean.TRUE);
        GGUFHeader header = GGUFHeader.builder().version(3).metadata(kv).build();
        List<GGMLTensorInfo> tensors = Arrays.asList(
                GGMLTensorInfo.builder().name("v.blk.0.attn_q.weight").dataType(GGMLDataType.GGML_TYPE_Q8_0).shape(new long[]{1024, 1024}).build(),
                GGMLTensorInfo.builder().name("v.blk.0.ln1.weight").dataType(GGMLDataType.GGML_TYPE_F32).shape(new long[]{1024}).build()
        );

        GGMLMetadata meta = GGMLMetadata.fromGGUF(header, tensors);
        assertEquals("mmproj-vision", meta.getGeneralType());
        assertFalse(meta.isStandaloneModel());
        assertEquals("Q8_0", meta.getEffectiveQuantizationName());
        String desc = meta.describeGgufType();
        assertTrue(desc.contains("[mmproj-vision]"), desc);
        assertTrue(desc.contains("quant=Q8_0"), desc);
    }

    @Test
    void detectsAudioMmprojLoraControlVectorImatrixEmbeddingRerankerAndBigEndian() {
        Map<String, Object> audioKv = new HashMap<>();
        audioKv.put(GGUFHeader.KEY_GENERAL_ARCHITECTURE, "clip");
        audioKv.put("clip.has_vision_encoder", Boolean.TRUE);
        audioKv.put("clip.has_audio_encoder", Boolean.TRUE);
        GGMLMetadata va = GGMLMetadata.fromGGUF(GGUFHeader.builder().version(3).metadata(audioKv).build(), List.of());
        assertEquals("mmproj-vision+audio", va.getGeneralType());
        assertFalse(va.isStandaloneModel());

        Map<String, Object> loraKv = new HashMap<>();
        loraKv.put(GGUFHeader.KEY_GENERAL_TYPE, "adapter");
        loraKv.put(GGUFHeader.KEY_ADAPTER_TYPE, "lora");
        GGMLMetadata lora = GGMLMetadata.fromGGUF(GGUFHeader.builder().version(3).metadata(loraKv).build(), List.of());
        assertEquals("adapter:lora", lora.getGeneralType());
        assertFalse(lora.isStandaloneModel());

        Map<String, Object> imatrixKv = new HashMap<>();
        imatrixKv.put(GGUFHeader.KEY_GENERAL_TYPE, "imatrix");
        GGMLMetadata imat = GGMLMetadata.fromGGUF(GGUFHeader.builder().version(3).metadata(imatrixKv).build(), List.of());
        assertEquals("imatrix", imat.getGeneralType());
        assertFalse(imat.isStandaloneModel());

        Map<String, Object> rerankKv = new HashMap<>();
        rerankKv.put(GGUFHeader.KEY_GENERAL_ARCHITECTURE, "qwen3");
        rerankKv.put("qwen3.pooling_type", 4);
        GGMLMetadata rerank = GGMLMetadata.fromGGUF(GGUFHeader.builder().version(3).metadata(rerankKv).build(), List.of());
        assertEquals("reranker", rerank.getGeneralType());
        assertTrue(rerank.isStandaloneModel());

        // Big-endian GGUF magic ('FUGG') must give a clear error instead of "Unknown file format".
        byte[] bigEndianMagic = new byte[]{'F', 'U', 'G', 'G'};
        GGMLImportException ex = org.junit.jupiter.api.Assertions.assertThrows(
                GGMLImportException.class,
                () -> GGMLFormatDetector.detectFromMagic(bigEndianMagic, "s390x.gguf"));
        assertTrue(ex.getMessage().toLowerCase().contains("big-endian"), ex.getMessage());
    }

    @Test
    void dequantizesMxfp4BlockBitExact() {
        assertEquals(GGMLDataType.GGML_TYPE_MXFP4, GGMLDataType.fromTypeId(39));
        assertEquals(17L, GGMLDataType.GGML_TYPE_MXFP4.calculateStorageBytes(32));
        Dequantizer deq = DequantizerFactory.getDequantizer(GGMLDataType.GGML_TYPE_MXFP4);
        byte[] block = new byte[17];
        block[0] = (byte) 128; // E8M0 scale = 2^(128-127) = 2.0 (half = 1.0 * kvalues_mxfp4)
        // Byte 1: lo nibble = 0x2 (+1.0 * 2.0 = +2.0), hi nibble = 0x7 (+6.0 * 2.0 = +12.0)
        block[1] = (byte) ((0x7 << 4) | 0x2);
        // Byte 2: lo nibble = 0x9 (-0.5 * 2.0 = -1.0), hi nibble = 0xF (-6.0 * 2.0 = -12.0)
        block[2] = (byte) ((0xF << 4) | 0x9);

        float[] out = deq.dequantize(block, 32);
        assertEquals(2.0f, out[0], 1e-6f);
        assertEquals(12.0f, out[16], 1e-6f);
        assertEquals(-1.0f, out[1], 1e-6f);
        assertEquals(-12.0f, out[17], 1e-6f);
        assertEquals(0.0f, out[2], 1e-6f);
    }
}
