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

package org.nd4j.autodiff.samediff;

import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.api.OutAndGrad;
import org.nd4j.autodiff.samediff.config.RLAlignmentConfig;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.GradientUpdater;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.learning.config.IUpdater;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.*;

/**
 * Abstract base trainer for RL alignment methods.
 *
 * Provides training infrastructure that actually performs backpropagation and weight updates:
 * <ol>
 *   <li>Subclasses define their loss as SameDiff ops via {@link #buildLossGraph(SameDiff)}</li>
 *   <li>Subclasses prepare inputs (including external values like ref logprobs) via {@link #prepareInputs(Map)}</li>
 *   <li>{@link #trainStep(Map)} computes gradients via {@code calculateGradientsAndOutputs()} and applies updates</li>
 * </ol>
 *
 * Adam Gibson
 */
@Slf4j
public abstract class RLAlignmentTrainer<C extends RLAlignmentConfig> {

    @Getter
    protected final SameDiff policyModel;

    @Getter
    protected final SameDiff referenceModel;

    @Getter
    protected final C config;

    protected String lossVariableName;
    private Map<String, GradientUpdater> updaters;
    private Map<String, INDArray> masterWeights;
    private List<String> trainableParams;
    private boolean trainingInitialized = false;

    protected int totalSteps = 0;
    protected int totalEpochs = 0;

    protected RLAlignmentTrainer(SameDiff policyModel, SameDiff referenceModel, C config) {
        Preconditions.checkNotNull(policyModel, "Policy model must not be null");
        Preconditions.checkNotNull(config, "Config must not be null");
        if (config.isUseReferenceModel()) {
            Preconditions.checkNotNull(referenceModel, "Reference model must not be null when useReferenceModel=true");
        }
        config.validate();

        // Infer vocabSize from model's logit variable shape if not explicitly set
        if (config.getVocabSize() == 0) {
            String logitVar = config.getPolicyLogitVariable();
            SDVariable logits = (logitVar != null && !logitVar.isEmpty()) ? policyModel.getVariable(logitVar) : null;
            if (logits != null && logits.getArr() != null) {
                long[] shape = logits.getArr().shape();
                if (shape != null && shape.length >= 1) {
                    config.setVocabSize((int) shape[shape.length - 1]);
                    log.debug("Inferred vocabSize={} from logit variable '{}' shape {}",
                            config.getVocabSize(), logitVar, java.util.Arrays.toString(shape));
                }
            }
        }

        this.policyModel = policyModel;
        this.referenceModel = referenceModel;
        this.config = config;

        // If EMA updates the reference model, mark its trainable parameters mutable BEFORE the
        // first prepareInputs() forward pass seals referenceModel's DSP plan.
        if (config.getReferenceModelEmaDecay() > 0 && referenceModel != null) {
            List<String> emaRefParams = new ArrayList<>();
            for (SDVariable v : policyModel.variables()) {
                if (v.getVariableType() == VariableType.VARIABLE && referenceModel.hasVariable(v.name())) {
                    emaRefParams.add(v.name());
                }
            }
            referenceModel.markDynamicShapePlanInputsMutable(emaRefParams);
        }
    }

    /**
     * Initialize training: build loss graph, create gradient function, initialize updaters.
     * Called lazily on first trainStep.
     */
    private void initTraining() {
        if (trainingInitialized) return;

        // Build loss graph (subclass adds loss ops to the policy model)
        lossVariableName = buildLossGraph(policyModel);
        policyModel.addLossVariable(lossVariableName);

        // Collect trainable floating-point parameters
        trainableParams = new ArrayList<>();
        for (SDVariable v : policyModel.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE && v.dataType() != null && v.dataType().isFPType()) {
                trainableParams.add(v.name());
            }
        }

        // Initialize updaters (FP32 state + master weights for HALF/BFLOAT16 parameters so
        // Adam epsilon/g^2 never underflow to NaN)
        IUpdater updaterConfig = new Adam(config.getLearningRate());
        updaters = new LinkedHashMap<>();
        masterWeights = new LinkedHashMap<>();
        for (String paramName : trainableParams) {
            INDArray param = policyModel.getVariable(paramName).getArr();
            if (param == null) continue;
            DataType updaterDtype = SameDiff.resolveUpdaterDataType(param.dataType(), null);
            long numParams = param.length();
            long stateSize = updaterConfig.stateSize(numParams);
            INDArray stateView = stateSize > 0
                    ? Nd4j.createUninitialized(updaterDtype, 1, stateSize)
                    : Nd4j.empty(updaterDtype);
            GradientUpdater gu = updaterConfig.instantiate(stateView, true);
            updaters.put(paramName, gu);
            if (updaterDtype != param.dataType()) {
                masterWeights.put(paramName, param.castTo(updaterDtype));
            }
        }

        // Mark trainable parameters mutable on policyModel (propagating recursively to its gradFn)
        // so DSP plans never constant-fold weight-derived subgraphs across trainStep() iterations.
        policyModel.markDynamicShapePlanInputsMutable(trainableParams);
        if (config.getReferenceModelEmaDecay() > 0 && referenceModel != null) {
            List<String> emaRefParams = new ArrayList<>();
            for (String paramName : trainableParams) {
                if (referenceModel.hasVariable(paramName)) {
                    emaRefParams.add(paramName);
                }
            }
            referenceModel.markDynamicShapePlanInputsMutable(emaRefParams);
        }

        trainingInitialized = true;
        log.info("RL training initialized: {} trainable parameters, loss variable: {}",
                trainableParams.size(), lossVariableName);
    }

    /**
     * Perform a single training step with backpropagation and weight updates.
     *
     * @param inputs Raw input data map (method-specific keys)
     * @return The computed loss value
     */
    public double trainStep(Map<String, INDArray> inputs) {
        totalSteps++;

        // Subclass prepares all placeholders FIRST — this may infer vocabSize via
        // computeExternalLogProbs before the loss graph is built.
        Map<String, INDArray> placeholders = prepareInputs(inputs);

        // If vocabSize is still 0 after prepareInputs (e.g. ORPO has no reference model forward pass),
        // infer it by running a forward pass on the policy model using the prepared placeholders.
        if (config.getVocabSize() == 0) {
            String logitVar = config.getPolicyLogitVariable();
            // Find the model input variables that are present in placeholders
            Map<String, INDArray> policyInputs = new HashMap<>();
            for (SDVariable v : policyModel.variables()) {
                if (v.getVariableType() == VariableType.PLACEHOLDER && placeholders.containsKey(v.name())) {
                    policyInputs.put(v.name(), placeholders.get(v.name()));
                }
            }
            if (!policyInputs.isEmpty()) {
                try {
                    INDArray inferredLogits = policyModel.output(policyInputs, logitVar).get(logitVar);
                    if (inferredLogits != null) {
                        long[] shape = inferredLogits.shape();
                        if (shape != null && shape.length >= 1) {
                            config.setVocabSize((int) shape[shape.length - 1]);
                            log.debug("trainStep: inferred vocabSize={} from policy forward pass, logit shape {}",
                                    config.getVocabSize(), java.util.Arrays.toString(shape));
                        }
                    }
                } catch (Exception e) {
                    log.warn("trainStep: failed to infer vocabSize from policy forward pass: {}", e.getMessage());
                }
            }
        }

        // Now initialize training (builds the loss graph with the correct vocabSize).
        initTraining();

        // Forward + backward pass
        OutAndGrad oag = policyModel.calculateGradientsAndOutputs(
                placeholders,
                Collections.singletonList(lossVariableName),
                trainableParams
        );

        double lossValue = oag.getOutputs().get(lossVariableName).meanNumber().doubleValue();

        // Apply gradient updates (dup each gradient to avoid mutating DSP slot buffers in-place,
        // run low-precision updates via FP32 master weights, and sync updated weights to device
        // so GPU/CUDA DSP replay sees the new values).
        for (String paramName : trainableParams) {
            INDArray rawGrad = oag.getGradients().get(paramName);
            if (rawGrad == null) continue;

            INDArray paramArr = policyModel.getVariable(paramName).getArr();
            if (paramArr == null) continue;
            DataType paramDtype = paramArr.dataType();
            DataType updaterDtype = SameDiff.resolveUpdaterDataType(paramDtype, null);
            INDArray grad = rawGrad.dataType() == updaterDtype ? rawGrad.dup() : rawGrad.castTo(updaterDtype);
            try {
                // Gradient clipping
                grad = clipGradients(grad);

                // Apply updater (Adam, etc.)
                updaters.get(paramName).applyUpdater(grad, totalSteps, totalEpochs);

                // Update parameter (through FP32 master weight for HALF/BFLOAT16)
                if (updaterDtype != paramDtype) {
                    INDArray master = masterWeights.get(paramName);
                    if (master == null || master.wasClosed()) {
                        master = paramArr.castTo(updaterDtype);
                        masterWeights.put(paramName, master);
                    }
                    master.subi(grad);
                    INDArray narrowed = master.castTo(paramDtype);
                    try {
                        paramArr.assign(narrowed);
                    } finally {
                        if (!narrowed.wasClosed()) {
                            narrowed.close();
                        }
                    }
                } else {
                    paramArr.subi(grad);
                }
                paramArr.syncToDevice();
            } finally {
                if (!grad.wasClosed()) {
                    grad.close();
                }
            }
        }

        // EMA update of reference model
        if (config.getReferenceModelEmaDecay() > 0 && referenceModel != null) {
            maybeUpdateReferenceModel();
        }

        return lossValue;
    }

    /**
     * Build the loss computation graph in the policy model.
     * Subclasses add SameDiff ops (placeholders, log_softmax, loss formula, etc.)
     * and return the name of the scalar loss variable.
     *
     * @param sd The policy model's SameDiff instance
     * @return Name of the loss SDVariable
     */
    protected abstract String buildLossGraph(SameDiff sd);

    /**
     * Prepare all placeholder values for a training step.
     * Subclasses compute external values (reference logprobs, rewards, advantages)
     * and return a complete placeholder map including model inputs.
     *
     * @param rawInputs The raw inputs provided by the caller
     * @return Complete placeholder map for calculateGradients
     */
    protected abstract Map<String, INDArray> prepareInputs(Map<String, INDArray> rawInputs);

    /**
     * Build log probability computation ops in the SameDiff graph.
     * Uses log_softmax + one_hot to compute per-sequence log probabilities.
     * Logits must be 3D [batch, seq, vocab]. Models that produce 2D logits [batch, vocab]
     * should use the overload with {@code logitsAre2D=true}.
     *
     * @param sd        The SameDiff instance
     * @param prefix    Unique prefix for variable names
     * @param logits    Logit variable [batch, seq, vocab]
     * @param tokenIds  Token ID variable [batch, seq] (INT64)
     * @param vocabSize Vocabulary size
     * @return SDVariable of shape [batch] containing per-sequence summed log probabilities
     */
    protected SDVariable computeLogProbOps(SameDiff sd, String prefix, SDVariable logits,
                                           SDVariable tokenIds, int vocabSize) {
        // 2D [batch, vocab] policies (single distribution per example) must go through
        // the logitsAre2D reshape. Trust the config declaration first — an op-produced
        // logit variable has no static shape at graph-build time — and fall back to
        // static rank detection for graphs where the shape IS known.
        boolean logitsAre2D = config != null && config.isLogits2D();
        if (!logitsAre2D) {
            long[] logitShape = logits.getShape();
            logitsAre2D = logitShape != null && logitShape.length == 2;
        }
        return computeLogProbOps(sd, prefix, logits, tokenIds, vocabSize, logitsAre2D);
    }

    /**
     * Build log probability computation ops in the SameDiff graph.
     * Uses log_softmax + one_hot to compute per-sequence log probabilities.
     *
     * @param sd             The SameDiff instance
     * @param prefix         Unique prefix for variable names
     * @param logits         Logit variable [batch, seq, vocab] or [batch, vocab]
     * @param tokenIds       Token ID variable [batch, seq] (INT64)
     * @param vocabSize      Vocabulary size
     * @param logitsAre2D    When true, reshape logits from [batch, vocab] to [batch, 1, vocab].
     *                       Use this when the model produces a single distribution per sequence
     *                       (no seq dimension). When false (default), logits must already be 3D.
     * @return SDVariable of shape [batch] containing per-sequence summed log probabilities
     */
    protected SDVariable computeLogProbOps(SameDiff sd, String prefix, SDVariable logits,
                                           SDVariable tokenIds, int vocabSize, boolean logitsAre2D) {
        // Normalize to 3D [batch, seq, vocab]:
        //   - logitsAre2D=true: reshape [batch, vocab] to [batch, 1, vocab]
        //   - logitsAre2D=false: logits are already [batch, seq, vocab]; use as-is regardless
        //     of whether static shape is known (handles gather outputs whose shape is null)
        SDVariable logits3d;
        if (logitsAre2D) {
            // Explicitly requested 2D→3D expansion: reshape to [batch, 1, vocab]
            logits3d = sd.reshape(prefix + "_logits3d", logits, -1L, 1L, (long) vocabSize);
        } else {
            // Logits are already 3D [batch, seq, vocab] — use as-is.
            // This handles both static-shape-known nodes and computed nodes (e.g. gather output)
            // whose getShape() returns null.
            logits3d = logits;
        }
        if (logits3d.dataType() == DataType.HALF || logits3d.dataType() == DataType.BFLOAT16) {
            logits3d = logits3d.castTo(prefix + "_logits_fp32", DataType.FLOAT);
        }
        SDVariable logSM = sd.nn().logSoftmax(prefix + "_logsm", logits3d, -1);

        // Ensure tokenIds are 2D [batch, seq] — reshape 1D [seq] if needed
        long[] tokShape = tokenIds.getShape();
        SDVariable tokenIds2d;
        if (tokShape != null && tokShape.length == 1) {
            tokenIds2d = sd.reshape(prefix + "_tokids2d", tokenIds, 1L, -1L);
        } else {
            tokenIds2d = tokenIds;
        }

        SDVariable oh = sd.oneHot(prefix + "_oh", tokenIds2d, vocabSize);
        oh = oh.castTo(prefix + "_oh_cast", logSM.dataType());
        SDVariable tokenLP = logSM.mul(prefix + "_tokenlp", oh);
        SDVariable sumLast = tokenLP.sum(prefix + "_sumlast", -1);
        return sumLast.sum(prefix + "_seqlp", -1);
    }

    /**
     * Compute log probabilities externally (not in graph) for a model.
     * Used for reference model forward passes where gradients aren't needed.
     *
     * @param model    The model (typically the reference model)
     * @param inputs   Model inputs
     * @param tokens   Token IDs [batch, seq]
     * @param logitVar Name of the logit output variable
     * @param vocabSizeArg Vocabulary size
     * @return Per-sequence log probabilities [batch]
     */
    protected INDArray computeExternalLogProbs(SameDiff model, Map<String, INDArray> inputs,
                                               INDArray tokens, String logitVar, int vocabSizeArg) {
        INDArray logits = model.output(inputs, logitVar).get(logitVar);
        // Infer vocabSize from the logit output shape if not yet set
        int vocabSize = vocabSizeArg;
        if (vocabSize == 0 && logits != null) {
            long[] shape = logits.shape();
            if (shape != null && shape.length >= 1) {
                vocabSize = (int) shape[shape.length - 1];
                config.setVocabSize(vocabSize);
                log.debug("computeExternalLogProbs: inferred vocabSize={} from logit shape {}",
                        vocabSize, java.util.Arrays.toString(shape));
            }
        }
        // Ensure logits are 3D [batch, seq, vocab] in at least FP32 — if 2D [batch, vocab], add seq=1 dimension
        INDArray logits3d = logits.rank() == 2 ? logits.reshape(logits.size(0), 1, logits.size(1)) : logits;
        INDArray logitsFp = (logits3d.dataType() == DataType.FLOAT || logits3d.dataType() == DataType.DOUBLE)
                ? logits3d : logits3d.castTo(DataType.FLOAT);
        // Numerically stable log-softmax: (x - max(x)) - log(sum(exp(x - max(x))))
        // Avoids log(softmax(x)) underflowing to -Infinity on large LLM vocabularies.
        INDArray maxLogits = logitsFp.max(true, -1);
        INDArray shifted = logitsFp.sub(maxLogits);
        INDArray logSumExp = Transforms.log(Transforms.exp(shifted, true).sum(true, -1), false);
        INDArray logSM = shifted.subi(logSumExp);

        long batchSize = logits3d.size(0);
        long seqLen    = logits3d.size(1);
        // Tokens may be rank-1 [seq] or rank-2 [batch, seq]; normalize to rank-2
        INDArray tokens2d;
        if (tokens.rank() == 1) {
            tokens2d = tokens.reshape(1, tokens.length());
        } else {
            tokens2d = tokens;
        }
        // Use the actual seq length from tokens (may differ from logits' seq dim)
        long tokSeqLen = Math.min(seqLen, tokens2d.size(1));

        INDArray result = Nd4j.zeros(DataType.FLOAT, batchSize);

        for (int b = 0; b < batchSize; b++) {
            double sum = 0.0;
            for (int t = 0; t < tokSeqLen; t++) {
                int tok = (int) tokens2d.getLong(b, t);
                if (tok >= 0 && tok < vocabSize) {
                    sum += logSM.getDouble(b, t, tok);
                }
            }
            result.putScalar(b, sum);
        }
        return result;
    }

    /**
     * Clip gradients by global norm if configured.
     */
    protected INDArray clipGradients(INDArray gradients) {
        if (config.getMaxGradNorm() > 0) {
            double norm = gradients.norm2Number().doubleValue();
            if (norm > config.getMaxGradNorm()) {
                gradients.muli(config.getMaxGradNorm() / norm);
            }
        }
        return gradients;
    }

    /**
     * Normalize advantages to zero mean and unit variance.
     */
    protected INDArray normalizeAdvantages(INDArray advantages) {
        if (!config.isNormalizeAdvantages()) return advantages;
        double mean = advantages.meanNumber().doubleValue();
        double std = advantages.stdNumber().doubleValue();
        if (std < 1e-8) return advantages.sub(mean);
        return advantages.sub(mean).div(std + 1e-8);
    }

    /**
     * Update the reference model using exponential moving average of policy weights.
     */
    protected void maybeUpdateReferenceModel() {
        if (referenceModel == null) return;
        double decay = config.getReferenceModelEmaDecay();
        if (decay <= 0) return;

        List<String> updatedRefVars = new ArrayList<>();
        for (SDVariable policyVar : policyModel.variables()) {
            if (policyVar.getVariableType() == VariableType.VARIABLE) {
                SDVariable refVar = referenceModel.getVariable(policyVar.name());
                if (refVar != null && refVar.getArr() != null && policyVar.getArr() != null) {
                    updatedRefVars.add(refVar.name());
                }
            }
        }
        referenceModel.markDynamicShapePlanInputsMutable(updatedRefVars);
        for (String varName : updatedRefVars) {
            INDArray refArr = referenceModel.getVariable(varName).getArr();
            INDArray policyArr = policyModel.getVariable(varName).getArr();
            refArr.muli(decay).addi(policyArr.mul(1.0 - decay));
            refArr.syncToDevice();
        }
    }

    /**
     * Get forward pass outputs from a model.
     */
    protected Map<String, INDArray> getModelOutputs(SameDiff model, Map<String, INDArray> inputs, String... outputVars) {
        return model.output(inputs, outputVars);
    }
}
