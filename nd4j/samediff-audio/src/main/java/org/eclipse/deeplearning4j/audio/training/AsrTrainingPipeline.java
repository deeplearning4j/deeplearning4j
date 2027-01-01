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

package org.eclipse.deeplearning4j.audio.training;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.audio.whisper.WhisperTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.config.TtsFineTuneConfig;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.SimpleListMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.MultiDataSet;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.dataset.curation.TokenizedTextDataIterator;
import org.nd4j.linalg.dataset.curation.audio.AudioDataProcessor;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.schedule.CosineWarmupSchedule;
import org.nd4j.linalg.schedule.ISchedule;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * End-to-end Audio-to-Text (ASR) fine-tuning pipeline for Whisper / Moonshine seq2seq
 * and Conformer-CTC models in SameDiff.
 *
 * <p>Handles audio resampling via {@code AudioResampler}, mel spectrogram feature extraction,
 * transcript tokenization (supporting {@link WhisperTokenizer}, generic {@link Tokenizer}, or
 * {@link TokenizedTextDataIterator.TokenizerFunction}), optional audio-encoder freezing,
 * optional LoRA/PEFT wrapping, and loading standard ASR datasets via {@link AsrDatasetLoader}.</p>
 */
@Slf4j
public class AsrTrainingPipeline {

    @Getter
    private final AsrTrainingConfig config;

    @Getter
    private final SameDiff model;

    @Getter
    private final PeftModel peftModel;

    private final AudioDataProcessor audioProcessor;

    @Getter
    private Tokenizer llmTokenizer;

    @Getter
    private TokenizedTextDataIterator.TokenizerFunction tokenizerFunction;

    private AsrTrainingPipeline(SameDiff baseModel, AsrTrainingConfig config) {
        this.config = config;
        TtsFineTuneConfig melCfg = TtsFineTuneConfig.builder()
                .sampleRate(config.getSampleRate())
                .numMelBins(config.getNumMelBins())
                .fftSize(config.getFftSize())
                .winLength(config.getFftSize())
                .hopLength(config.getHopLength())
                .fMin(0.0)
                .fMax(config.getSampleRate() / 2.0)
                .normalization(TtsFineTuneConfig.AudioNormalization.NONE)
                .build();
        this.audioProcessor = new AudioDataProcessor(melCfg);

        if (config.isFreezeAudioEncoder()) {
            freezeAudioEncoder(baseModel);
        }

        if (config.getPeftConfig() != null) {
            this.peftModel = PeftModel.fromPretrained(baseModel, config.getPeftConfig());
            this.model = this.peftModel.getModel();
            log.info("ASR pipeline: {} applied. Trainable params: {}/{}",
                    config.getPeftConfig().getPeftType(),
                    peftModel.getTrainableParameterCount(),
                    peftModel.getTotalParameterCount());
        } else {
            this.peftModel = null;
            this.model = baseModel;
        }
    }

    public static AsrTrainingPipeline create(SameDiff model, AsrTrainingConfig config) {
        Preconditions.checkNotNull(model, "model must not be null");
        Preconditions.checkNotNull(config, "config must not be null");
        config.validate();
        return new AsrTrainingPipeline(model, config);
    }

    public AsrTrainingPipeline withTokenizer(Tokenizer tokenizer) {
        this.llmTokenizer = tokenizer;
        this.tokenizerFunction = tokenizer == null ? null : text -> tokenizer.encode(text, false).getIds();
        return this;
    }

    public AsrTrainingPipeline withTokenizer(TokenizedTextDataIterator.TokenizerFunction tokenizerFn) {
        this.tokenizerFunction = tokenizerFn;
        return this;
    }

    /** Train using a pre-built {@link MultiDataSetIterator}. */
    public void train(MultiDataSetIterator data, int totalSteps) {
        Preconditions.checkNotNull(data, "data iterator must not be null");
        TrainingConfig tc = buildTrainingConfig(Math.max(1, totalSteps));
        model.setTrainingConfig(tc);

        for (int epoch = 0; epoch < config.getNumEpochs(); epoch++) {
            log.info("ASR epoch {}/{}", epoch + 1, config.getNumEpochs());
            model.fit(data, 1);
            data.reset();
        }
    }

    /** Train directly from in-memory {@link AsrTrainingExample} records. */
    public void train(List<AsrTrainingExample> examples) {
        Preconditions.checkArgument(examples != null && !examples.isEmpty(),
                "ASR examples must not be empty");
        List<MultiDataSet> batches = buildBatches(examples);
        int totalSteps = Math.max(1, batches.size() * config.getNumEpochs()
                / Math.max(1, config.getGradientAccumulationSteps()));
        train(new SimpleListMultiDataSetIterator(batches), totalSteps);
    }

    /**
     * Load ASR examples from NeMo/Whisper JSONL, LibriSpeech directory, Common Voice TSV,
     * HuggingFace Audio Parquet, or WebDataset {@code .tar} and train.
     */
    public void trainFromFile(File datasetSource) throws IOException {
        train(AsrDatasetLoader.load(datasetSource, config.getSampleRate()));
    }

    /** Merge PEFT adapters back into the base ASR model when PEFT was configured. */
    public SameDiff mergeAndExport() {
        return peftModel == null ? model : peftModel.mergeAndUnload();
    }

    /** Build {@link MultiDataSet} batches from raw ASR examples (exposed for inspection and testing). */
    public List<MultiDataSet> buildBatches(List<AsrTrainingExample> examples) {
        int maxSamples = (int) (config.getMaxAudioSec() * config.getSampleRate());
        int bs = config.getBatchSize();
        List<INDArray> batchMels = new ArrayList<>(bs);
        List<int[]> batchDecIn = new ArrayList<>(bs);
        List<int[]> batchLabels = new ArrayList<>(bs);
        List<MultiDataSet> result = new ArrayList<>();

        for (AsrTrainingExample ex : examples) {
            INDArray wav = AsrDatasetLoader.resampleIfNeeded(
                    ex.getAudioWaveform(), ex.getSampleRate(), config.getSampleRate());
            wav = truncateWaveform(wav, maxSamples);
            INDArray mel = audioProcessor.process(wav);
            if (mel.rank() == 2) {
                mel = mel.reshape(1, mel.size(0), mel.size(1));
            }
            int[] tokens = encodeTranscript(ex);
            int[] decIn;
            int[] labels;
            if (config.getObjective() == AsrTrainingConfig.Objective.SEQ2SEQ && tokens.length >= 2) {
                decIn = new int[tokens.length - 1];
                labels = new int[tokens.length - 1];
                System.arraycopy(tokens, 0, decIn, 0, decIn.length);
                System.arraycopy(tokens, 1, labels, 0, labels.length);
            } else {
                decIn = tokens;
                labels = tokens;
            }
            batchMels.add(mel);
            batchDecIn.add(decIn);
            batchLabels.add(labels);

            if (batchMels.size() == bs) {
                result.add(assembleBatch(batchMels, batchDecIn, batchLabels));
                batchMels.clear();
                batchDecIn.clear();
                batchLabels.clear();
            }
        }
        if (!batchMels.isEmpty()) {
            result.add(assembleBatch(batchMels, batchDecIn, batchLabels));
        }
        return result;
    }

    private MultiDataSet assembleBatch(List<INDArray> mels, List<int[]> decIns, List<int[]> labelSeqs) {
        int b = mels.size();
        long melBins = mels.get(0).size(1);
        long maxFrames = 1;
        long[] inputLengths = new long[b];
        for (int i = 0; i < b; i++) {
            long frames = mels.get(i).size(2);
            inputLengths[i] = frames;
            maxFrames = Math.max(maxFrames, frames);
        }
        INDArray melBatch = Nd4j.zeros(DataType.FLOAT, b, melBins, maxFrames);
        for (int i = 0; i < b; i++) {
            INDArray m = mels.get(i);
            melBatch.get(NDArrayIndex.point(i), NDArrayIndex.all(), NDArrayIndex.interval(0, m.size(2)))
                    .assign(m.reshape(melBins, m.size(2)));
        }

        int maxDecLen = 1;
        int maxLabLen = 1;
        long[] labelLengths = new long[b];
        for (int i = 0; i < b; i++) {
            maxDecLen = Math.max(maxDecLen, decIns.get(i).length);
            maxLabLen = Math.max(maxLabLen, labelSeqs.get(i).length);
            labelLengths[i] = labelSeqs.get(i).length;
        }
        INDArray decInArr = padIntSequences(decIns, maxDecLen, DataType.INT64);
        INDArray labelArr = padIntSequences(labelSeqs, maxLabLen, resolveLabelDataType());

        List<INDArray> features = new ArrayList<>();
        features.add(melBatch);
        if (hasPlaceholder("decoder_input_ids")) {
            features.add(decInArr);
        }
        if (hasPlaceholder("input_lengths")) {
            features.add(Nd4j.createFromArray(inputLengths).castTo(DataType.INT64));
        }
        if (hasPlaceholder("label_lengths")) {
            features.add(Nd4j.createFromArray(labelLengths).castTo(DataType.INT64));
        }

        return new org.nd4j.linalg.dataset.MultiDataSet(
                features.toArray(new INDArray[0]),
                new INDArray[]{labelArr});
    }

    private TrainingConfig buildTrainingConfig(int totalSteps) {
        ISchedule lrSchedule = new CosineWarmupSchedule(
                config.getLearningRate(), config.getMinLearningRate(),
                config.getWarmupSteps(), totalSteps);
        Adam adam = Adam.builder()
                .learningRateSchedule(lrSchedule)
                .beta1(0.9)
                .beta2(0.999)
                .epsilon(1e-8)
                .build();

        List<String> featureNames = new ArrayList<>();
        featureNames.add(hasPlaceholder("input_features") ? "input_features" : "mel_spectrogram");
        if (hasPlaceholder("decoder_input_ids")) {
            featureNames.add("decoder_input_ids");
        }
        if (hasPlaceholder("input_lengths")) {
            featureNames.add("input_lengths");
        }
        if (hasPlaceholder("label_lengths")) {
            featureNames.add("label_lengths");
        }

        TrainingConfig.Builder builder = TrainingConfig.builder()
                .updater(adam)
                .dataSetFeatureMapping(featureNames.toArray(new String[0]))
                .dataSetLabelMapping("labels")
                .computeDataType(config.getComputeDataType())
                .masterWeightDataType(DataType.FLOAT)
                .gradientAccumulationSteps(config.getGradientAccumulationSteps());
        if (config.getWeightDecay() > 0) {
            builder.weightDecay(config.getWeightDecay(), true);
        }
        return builder.build();
    }

    private int[] encodeTranscript(AsrTrainingExample ex) {
        int[] raw;
        if (llmTokenizer instanceof WhisperTokenizer) {
            WhisperTokenizer wt = (WhisperTokenizer) llmTokenizer;
            int[] prefix = wt.createPromptTokens(
                    ex.getLanguage() != null ? ex.getLanguage() : "en",
                    ex.getTask() != null ? ex.getTask() : "transcribe",
                    false);
            int[] body = wt.encode(ex.getTranscript(), false).getIds();
            raw = new int[prefix.length + body.length + 1];
            System.arraycopy(prefix, 0, raw, 0, prefix.length);
            System.arraycopy(body, 0, raw, prefix.length, body.length);
            raw[prefix.length + body.length] = wt.getEosTokenId();
        } else if (tokenizerFunction != null) {
            raw = tokenizerFunction.encode(ex.getTranscript());
        } else {
            byte[] utf8 = ex.getTranscript().getBytes(StandardCharsets.UTF_8);
            raw = new int[utf8.length + 2];
            raw[0] = 1; // BOS
            for (int i = 0; i < utf8.length; i++) {
                raw[i + 1] = (utf8[i] & 0xFF) + 3;
            }
            raw[utf8.length + 1] = 2; // EOS
        }
        int capped = Math.max(1, Math.min(raw.length, config.getMaxLabelLength()));
        int[] out = new int[capped];
        System.arraycopy(raw, 0, out, 0, capped);
        return out;
    }

    private static INDArray padIntSequences(List<int[]> seqs, int maxLen, DataType dtype) {
        long[] flat = new long[seqs.size() * maxLen];
        for (int b = 0; b < seqs.size(); b++) {
            int[] s = seqs.get(b);
            for (int t = 0; t < Math.min(s.length, maxLen); t++) {
                flat[b * maxLen + t] = s[t];
            }
        }
        return Nd4j.createFromArray(flat).castTo(dtype).reshape(seqs.size(), maxLen);
    }

    private DataType resolveLabelDataType() {
        SDVariable v = model.getVariable("labels");
        if (v != null && v.dataType() != null) {
            return v.dataType();
        }
        return DataType.INT64;
    }

    private boolean hasPlaceholder(String name) {
        SDVariable v = model.getVariable(name);
        return v != null && v.isPlaceHolder();
    }

    private void freezeAudioEncoder(SameDiff sd) {
        List<String> toFreeze = new ArrayList<>();
        for (String name : sd.variableNames()) {
            String lower = name.toLowerCase();
            if (lower.startsWith("encoder") || lower.startsWith("audio_encoder")
                    || lower.contains("/encoder/") || lower.contains(".encoder.")) {
                toFreeze.add(name);
            }
        }
        if (!toFreeze.isEmpty()) {
            sd.freezeVariables(toFreeze);
        }
    }

    private static INDArray truncateWaveform(INDArray waveform, int maxSamples) {
        if (waveform.rank() == 1) {
            return waveform.size(0) > maxSamples
                    ? waveform.get(NDArrayIndex.interval(0, maxSamples)) : waveform;
        }
        return waveform.size(1) > maxSamples
                ? waveform.get(NDArrayIndex.all(), NDArrayIndex.interval(0, maxSamples)) : waveform;
    }
}
