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

//================== GENERATED CODE - DO NOT MODIFY THIS FILE ==================

package org.nd4j.linalg.factory.ops;

import static org.nd4j.linalg.factory.NDValidation.isSameType;

import org.nd4j.common.base.Preconditions;
import org.nd4j.enums.PadMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.LinearCopy;
import org.nd4j.linalg.api.ops.custom.WinPart;
import org.nd4j.linalg.api.ops.custom.WinUnpart;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAdd;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm;
import org.nd4j.linalg.api.ops.impl.scalar.LeakyReLU;
import org.nd4j.linalg.api.ops.impl.scalar.PRelu;
import org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinear;
import org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinearDerivative;
import org.nd4j.linalg.api.ops.impl.scalar.Relu6;
import org.nd4j.linalg.api.ops.impl.shape.FillAs;
import org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;
import org.nd4j.linalg.api.ops.impl.transforms.ReluLayer;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AddInplace;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ApplyAlibi;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AwqMatmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CReLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CTCGreedyDecoder;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1dWithPrefix;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CenterAndSharpen;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ColumnParallelLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DecoderMaskedMha;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.EmaUpdate;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FlashAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Matmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedAttentionProjection;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedBiasDropoutResidual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedMRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedNormQuantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedQkNormRope;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaNetBlock;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRuleWithPrefix;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GeGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulLora;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopKSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopPSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GroupedQueryAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheUpdate;
import org.nd4j.linalg.api.ops.impl.transforms.custom.KvScatter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.L2Normalize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySort;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByKey;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByValue;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTad;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByKey;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByValue;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LightningAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LinearAttentionDecode;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MLAAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Mamba2SSM;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MarlinMatmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MeanSquare;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MixtureOfExperts;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeGate;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeSharedExperts;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PerLayerEmbedding;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ProbabilityRowSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.QuantizedMatmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RelativePositionBias;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RowParallelLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RwkvWkv6;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RwkvWkv7;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Scale;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SelectiveScan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SlidingWindowAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SmoothQuant;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwiGLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ThresholdRelu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSampleProbabilities;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TurboQuantAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TwoWayCrossAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.VisionEmbeddingMerge;
import org.nd4j.linalg.api.ops.impl.transforms.custom.WindowedAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.Relu6Derivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SeluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftPlusBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.ThresholdReluBp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.GELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.HardSigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.HardTanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.LogSigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.RationalTanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.RectifiedTanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SoftPlus;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SoftSign;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Swish;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Tanh;
import org.nd4j.linalg.api.ops.random.impl.CustomDropOut;
import org.nd4j.linalg.factory.NDValidation;
import org.nd4j.linalg.factory.Nd4j;

public class NDNN {
  public NDNN() {
  }

  /**
   * Concatenates a ReLU which selects only the positive part of the activation with a ReLU which selects only the negative part of the activation. Note that as a result this non-linearity doubles the depth of the activations.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray cReLU(INDArray x) {
    NDValidation.validateNumerical("CReLU", "x", x);
    INDArray[] __tmp = Nd4j.exec(new CReLU(x));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Same-shape accumulate: out = accumulator + input. No broadcasting.
   *
   * @param accumulator Accumulator, same shape as input (NUMERIC type)
   * @param input Input to add, same shape as accumulator (NUMERIC type)
   * @return output accumulator + input (NUMERIC type)
   */
  public INDArray addInplace(INDArray accumulator, INDArray input) {
    NDValidation.validateNumerical("addInplace", "accumulator", accumulator);
    NDValidation.validateNumerical("addInplace", "input", input);
    INDArray[] __tmp = Nd4j.exec(new AddInplace(accumulator, input));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Applies Attention with Linear Biases (ALiBi) position encoding to attention scores.
   *
   * @param scores Attention scores [batch, num_heads, seq_len, kv_len] (NUMERIC type)
   * @param numHeads Number of attention heads
   * @return output Scores with ALiBi position bias applied (NUMERIC type)
   */
  public INDArray applyAlibi(INDArray scores, int numHeads) {
    NDValidation.validateNumerical("applyAlibi", "scores", scores);
    INDArray[] __tmp = Nd4j.exec(new ApplyAlibi(scores, numHeads));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Activation-aware Weight Quantization (AWQ) matrix multiplication.
   *
   * The packed weights come in one of two layouts, selected by their data type: one-byte
   * integer codes packed along K, or INT32 words in the AutoAWQ GEMM layout (4-bit codes,
   * eight output channels to a word, in AutoAWQ's nibble order), so a checkpoint's qweight
   * feeds in as stored. Each group of groupSize input channels dequantizes per output
   * channel by its scale and zero point (the middle of the code range when there are no
   * zeros). The zero points, a bias and numBits are inputs and arguments of the AwqMatmul
   * op class and of the native awq_matmul op; this signature uses the default 4 bits and
   * no zeros.
   *
   * @param input Input tensor [..., K] (NUMERIC type)
   * @param weightPacked AWQ-packed weight: one-byte integer codes [ceil(K * numBits / 8), N] packed along K, or INT32 AutoAWQ words [K, N / 8] (eight 4-bit output channels to a word, in AutoAWQ's nibble order) (NUMERIC type)
   * @param weightScale Per-group weight quantization scales [ceil(K / groupSize), N] (NUMERIC type)
   * @param groupSize Quantization group size
   * @return output Dequantized matmul result (NUMERIC type)
   */
  public INDArray awqMatmul(INDArray input, INDArray weightPacked, INDArray weightScale,
      int groupSize) {
    NDValidation.validateNumerical("awqMatmul", "input", input);
    NDValidation.validateNumerical("awqMatmul", "weightPacked", weightPacked);
    NDValidation.validateNumerical("awqMatmul", "weightScale", weightScale);
    INDArray[] __tmp = Nd4j.exec(new AwqMatmul(input, weightPacked, weightScale, groupSize));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Neural network batch normalization operation.
   * For details, see <a href="https://arxiv.org/abs/1502.03167">https://arxiv.org/abs/1502.03167</a>
   *
   * @param input Input variable. (NUMERIC type)
   * @param mean Mean value. For 1d axis, this should match input.size(axis) (NUMERIC type)
   * @param variance Variance value. For 1d axis, this should match input.size(axis) (NUMERIC type)
   * @param gamma Gamma value. For 1d axis, this should match input.size(axis) (NUMERIC type)
   * @param beta Beta value. For 1d axis, this should match input.size(axis) (NUMERIC type)
   * @param epsilon Epsilon constant for numerical stability (to avoid division by 0)
   * @param axis For 2d CNN activations: 1 for NCHW format activations, or 3 for NHWC format activations.
   * For 3d CNN activations: 1 for NCDHW format, 4 for NDHWC
   * For 1d/RNN activations: 1 for NCW format, 2 for NWC (Size: AtLeast(min=1))
   * @return output variable for batch normalization (NUMERIC type)
   */
  public INDArray batchNorm(INDArray input, INDArray mean, INDArray variance, INDArray gamma,
      INDArray beta, double epsilon, int... axis) {
    NDValidation.validateNumerical("batchNorm", "input", input);
    NDValidation.validateNumerical("batchNorm", "mean", mean);
    NDValidation.validateNumerical("batchNorm", "variance", variance);
    NDValidation.validateNumerical("batchNorm", "gamma", gamma);
    NDValidation.validateNumerical("batchNorm", "beta", beta);
    Preconditions.checkArgument(axis.length >= 1, "axis has incorrect size/length. Expected: axis.length >= 1, got %s", axis.length);
    INDArray[] __tmp = Nd4j.exec(new BatchNorm(input, mean, variance, gamma, beta, epsilon, axis));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Bias addition operation: a special case of addition, typically used with CNN 4D activations and a 1D bias vector
   *
   * @param input 4d input variable (NUMERIC type)
   * @param bias 1d bias (NUMERIC type)
   * @param nchw The format - nchw=true means [minibatch, channels, height, width] format; nchw=false - [minibatch, height, width, channels].
   * Unused for 2d inputs
   * @return output Output variable, after applying bias add operation (NUMERIC type)
   */
  public INDArray biasAdd(INDArray input, INDArray bias, boolean nchw) {
    NDValidation.validateNumerical("biasAdd", "input", input);
    NDValidation.validateNumerical("biasAdd", "bias", bias);
    INDArray[] __tmp = Nd4j.exec(new BiasAdd(input, bias, nchw));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * BiasAdd backward pass: gradients with respect to input and bias.
   *
   * @param input Input variable (NUMERIC type)
   * @param bias Bias variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @param nchw Data format: true for NCHW, false for NHWC
   * @return gradInput Gradient with respect to input (NUMERIC type)
   * @return gradBias Gradient with respect to bias (NUMERIC type)
   */
  public INDArray[] biasAddBp(INDArray input, INDArray bias, INDArray gradient, boolean nchw) {
    NDValidation.validateNumerical("biasAddBp", "input", input);
    NDValidation.validateNumerical("biasAddBp", "bias", bias);
    NDValidation.validateNumerical("biasAddBp", "gradient", gradient);
    return Nd4j.exec(new BiasAddGrad(input, bias, gradient, nchw));
  }

  /**
   * BiasAdd backward pass: gradients with respect to input and bias.
   *
   * @param input Input variable (NUMERIC type)
   * @param bias Bias variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return gradInput Gradient with respect to input (NUMERIC type)
   * @return gradBias Gradient with respect to bias (NUMERIC type)
   */
  public INDArray[] biasAddBp(INDArray input, INDArray bias, INDArray gradient) {
    NDValidation.validateNumerical("biasAddBp", "input", input);
    NDValidation.validateNumerical("biasAddBp", "bias", bias);
    NDValidation.validateNumerical("biasAddBp", "gradient", gradient);
    return Nd4j.exec(new BiasAddGrad(input, bias, gradient, true));
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @param bias Bias [dim] (NUMERIC type)
   * @param convStateIn Conv state for autoregressive decode [batch, dim, kernelSize-1] (NUMERIC type)
   * @param actualSequenceLength Scalar INT64 tensor containing the unpadded sequence length (NUMERIC type)
   * @param activation Activation function (0=none, 1=silu)
   * @param wFormat Weight format (0=[D,K] PyTorch/ONNX default, 1=[K,D] TensorFlow)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public INDArray[] causalConv1d(INDArray x, INDArray weight, INDArray bias, INDArray convStateIn,
      INDArray actualSequenceLength, int activation, int wFormat) {
    NDValidation.validateNumerical("causalConv1d", "x", x);
    NDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      NDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      NDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    if (actualSequenceLength != null) {
      NDValidation.validateNumerical("causalConv1d", "actualSequenceLength", actualSequenceLength);
    }
    return Nd4j.exec(new CausalConv1d(x, weight, bias, convStateIn, actualSequenceLength, activation, wFormat));
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public INDArray[] causalConv1d(INDArray x, INDArray weight) {
    NDValidation.validateNumerical("causalConv1d", "x", x);
    NDValidation.validateNumerical("causalConv1d", "weight", weight);
    return Nd4j.exec(new CausalConv1d(x, weight, null, null, null, 0, 0));
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @param bias Bias [dim] (NUMERIC type)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public INDArray[] causalConv1d(INDArray x, INDArray weight, INDArray bias) {
    NDValidation.validateNumerical("causalConv1d", "x", x);
    NDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      NDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    return Nd4j.exec(new CausalConv1d(x, weight, bias, null, null, 0, 0));
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @param bias Bias [dim] (NUMERIC type)
   * @param convStateIn Conv state for autoregressive decode [batch, dim, kernelSize-1] (NUMERIC type)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public INDArray[] causalConv1d(INDArray x, INDArray weight, INDArray bias, INDArray convStateIn) {
    NDValidation.validateNumerical("causalConv1d", "x", x);
    NDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      NDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      NDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    return Nd4j.exec(new CausalConv1d(x, weight, bias, convStateIn, null, 0, 0));
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @param bias Bias [dim] (NUMERIC type)
   * @param convStateIn Conv state for autoregressive decode [batch, dim, kernelSize-1] (NUMERIC type)
   * @param activation Activation function (0=none, 1=silu)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public INDArray[] causalConv1d(INDArray x, INDArray weight, INDArray bias, INDArray convStateIn,
      int activation) {
    NDValidation.validateNumerical("causalConv1d", "x", x);
    NDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      NDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      NDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    return Nd4j.exec(new CausalConv1d(x, weight, bias, convStateIn, null, activation, 0));
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @param bias Bias [dim] (NUMERIC type)
   * @param convStateIn Conv state for autoregressive decode [batch, dim, kernelSize-1] (NUMERIC type)
   * @param activation Activation function (0=none, 1=silu)
   * @param wFormat Weight format (0=[D,K] PyTorch/ONNX default, 1=[K,D] TensorFlow)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public INDArray[] causalConv1d(INDArray x, INDArray weight, INDArray bias, INDArray convStateIn,
      int activation, int wFormat) {
    NDValidation.validateNumerical("causalConv1d", "x", x);
    NDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      NDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      NDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    return Nd4j.exec(new CausalConv1d(x, weight, bias, convStateIn, null, activation, wFormat));
  }

  /**
   * Causal depthwise 1D convolution with per-prefix history checkpoints (accepted-prefix capture).
   *
   * Same convolution as causalConv1d, but requires the actualSequenceLength scalar and also produces a
   * time-leading prefix tensor whose slot t holds the retained raw-input history after consuming input
   * rows 0..t: the last (kernelSize-1) elements of concat(convStateIn, x[0:t+1]).
   * Used by bundled-MTP accepted-prefix state selection.
   *
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @param bias Bias [dim] (NUMERIC type)
   * @param convStateIn Conv state for autoregressive decode [batch, dim, kernelSize-1] (NUMERIC type)
   * @param actualSequenceLength Scalar INT64 tensor containing the unpadded sequence length (required) (NUMERIC type)
   * @param activation Activation function (0=none, 1=silu)
   * @param wFormat Weight format (0=[D,K] PyTorch/ONNX default, 1=[K,D] TensorFlow)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   * @return prefix Per-prefix histories [seqLen, batch, dim, kernelSize-1] (NUMERIC type)
   */
  public INDArray[] causalConv1dWithPrefix(INDArray x, INDArray weight, INDArray bias,
      INDArray convStateIn, INDArray actualSequenceLength, int activation, int wFormat) {
    NDValidation.validateNumerical("causalConv1dWithPrefix", "x", x);
    NDValidation.validateNumerical("causalConv1dWithPrefix", "weight", weight);
    if (bias != null) {
      NDValidation.validateNumerical("causalConv1dWithPrefix", "bias", bias);
    }
    if (convStateIn != null) {
      NDValidation.validateNumerical("causalConv1dWithPrefix", "convStateIn", convStateIn);
    }
    NDValidation.validateNumerical("causalConv1dWithPrefix", "actualSequenceLength", actualSequenceLength);
    return Nd4j.exec(new CausalConv1dWithPrefix(x, weight, bias, convStateIn, actualSequenceLength, activation, wFormat));
  }

  /**
   * DINOv2 centering and sharpening operation.
   * Prevents mode collapse in self-supervised learning by centering the teacher output
   * and applying temperature-based sharpening:
   *   output = softmax((input - center) / temperature)
   *
   * @param input Teacher output logits [batch, features] (NUMERIC type)
   * @param center Running center vector [features] (NUMERIC type)
   * @param temperature Sharpening temperature (typically 0.04-0.07)
   * @return output Sharpened probabilities [batch, features] (NUMERIC type)
   */
  public INDArray centerAndSharpen(INDArray input, INDArray center, double temperature) {
    NDValidation.validateNumerical("centerAndSharpen", "input", input);
    NDValidation.validateNumerical("centerAndSharpen", "center", center);
    INDArray[] __tmp = Nd4j.exec(new CenterAndSharpen(input, center, temperature));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * DINOv2 centering and sharpening operation.
   * Prevents mode collapse in self-supervised learning by centering the teacher output
   * and applying temperature-based sharpening:
   *   output = softmax((input - center) / temperature)
   *
   * @param input Teacher output logits [batch, features] (NUMERIC type)
   * @param center Running center vector [features] (NUMERIC type)
   * @return output Sharpened probabilities [batch, features] (NUMERIC type)
   */
  public INDArray centerAndSharpen(INDArray input, INDArray center) {
    NDValidation.validateNumerical("centerAndSharpen", "input", input);
    NDValidation.validateNumerical("centerAndSharpen", "center", center);
    INDArray[] __tmp = Nd4j.exec(new CenterAndSharpen(input, center, 0.07));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Column-parallel linear layer for tensor parallelism.
   * Splits weight columns across tensor parallel ranks.
   *
   * @param input Input tensor (NUMERIC type)
   * @param weight Weight matrix (NUMERIC type)
   * @param tpRank Tensor parallel rank
   * @param tpSize Tensor parallel world size
   * @param gatherOutput Whether to all-gather output
   * @return output Column-parallel linear output (NUMERIC type)
   */
  public INDArray columnParallelLinear(INDArray input, INDArray weight, int tpRank, int tpSize,
      boolean gatherOutput) {
    NDValidation.validateNumerical("columnParallelLinear", "input", input);
    NDValidation.validateNumerical("columnParallelLinear", "weight", weight);
    INDArray[] __tmp = Nd4j.exec(new ColumnParallelLinear(input, weight, tpRank, tpSize, gatherOutput));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * CTC Greedy Decoder - Connectionist Temporal Classification decoding.
   *
   * Performs greedy (best path) decoding on CTC output. Used in:
   * - OCR (Optical Character Recognition) - PaddleOCR, CRNN
   * - Speech recognition - DeepSpeech, Wav2Vec
   * - Handwriting recognition
   *
   * Algorithm:
   * 1. At each timestep, select the class with highest probability
   * 2. Optionally merge consecutive repeated characters
   * 3. Remove blank labels from the output
   *
   * For example, with mergeRepeated=true and blankIndex=0:
   * Input:  [0, 1, 1, 0, 2, 2, 2, 0] (0=blank, 1='a', 2='b')
   * Output: [1, 2] -&gt; "ab"
   *
   * Note: This is greedy decoding. For better accuracy with language models,
   * use beam search decoding instead.
   *
   * @param logits Log probabilities from CTC output. Shape: [batch, timeSteps, numClasses] (NUMERIC type)
   * @param mergeRepeated Whether to merge repeated characters in output
   * @param blankIndex Index of the blank label in the vocabulary
   * @return decoded Decoded sequences. Shape: [batch, timeSteps] (padded with blank) (NUMERIC type)
   * @return logProbability Log probability of decoded sequences. Shape: [batch] (NUMERIC type)
   */
  public INDArray[] ctcGreedyDecoder(INDArray logits, boolean mergeRepeated, int blankIndex) {
    NDValidation.validateNumerical("ctcGreedyDecoder", "logits", logits);
    return Nd4j.exec(new CTCGreedyDecoder(logits, null, mergeRepeated, blankIndex));
  }

  /**
   * CTC Greedy Decoder - Connectionist Temporal Classification decoding.
   *
   * Performs greedy (best path) decoding on CTC output. Used in:
   * - OCR (Optical Character Recognition) - PaddleOCR, CRNN
   * - Speech recognition - DeepSpeech, Wav2Vec
   * - Handwriting recognition
   *
   * Algorithm:
   * 1. At each timestep, select the class with highest probability
   * 2. Optionally merge consecutive repeated characters
   * 3. Remove blank labels from the output
   *
   * For example, with mergeRepeated=true and blankIndex=0:
   * Input:  [0, 1, 1, 0, 2, 2, 2, 0] (0=blank, 1='a', 2='b')
   * Output: [1, 2] -&gt; "ab"
   *
   * Note: This is greedy decoding. For better accuracy with language models,
   * use beam search decoding instead.
   *
   * @param logits Log probabilities from CTC output. Shape: [batch, timeSteps, numClasses] (NUMERIC type)
   * @param sequenceLength Optional actual sequence lengths. Shape: [batch] (NUMERIC type)
   * @param mergeRepeated Whether to merge repeated characters in output
   * @param blankIndex Index of the blank label in the vocabulary
   * @return decoded Decoded sequences. Shape: [batch, timeSteps] (padded with blank) (NUMERIC type)
   * @return logProbability Log probability of decoded sequences. Shape: [batch] (NUMERIC type)
   */
  public INDArray[] ctcGreedyDecoder(INDArray logits, INDArray sequenceLength,
      boolean mergeRepeated, int blankIndex) {
    NDValidation.validateNumerical("ctcGreedyDecoder", "logits", logits);
    if (sequenceLength != null) {
      NDValidation.validateNumerical("ctcGreedyDecoder", "sequenceLength", sequenceLength);
    }
    return Nd4j.exec(new CTCGreedyDecoder(logits, sequenceLength, mergeRepeated, blankIndex));
  }

  /**
   * Decoder-optimized masked multi-head attention.
   * Optimized for autoregressive decoding with incremental KV cache.
   *
   * @param query Query tensor (NUMERIC type)
   * @param key Key tensor (NUMERIC type)
   * @param value Value tensor (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param isCausal Whether to apply causal mask
   * @return output Attention output (NUMERIC type)
   */
  public INDArray decoderMaskedMha(INDArray query, INDArray key, INDArray value, int numHeads,
      boolean isCausal) {
    NDValidation.validateNumerical("decoderMaskedMha", "query", query);
    NDValidation.validateNumerical("decoderMaskedMha", "key", key);
    NDValidation.validateNumerical("decoderMaskedMha", "value", value);
    INDArray[] __tmp = Nd4j.exec(new DecoderMaskedMha(query, key, value, numHeads, isCausal));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Weight-Decomposed Low-Rank Adaptation (DoRA) fused matrix multiplication.
   * Decomposes weight into magnitude and direction, applies LoRA to direction only.
   *
   * @param input Input [batch, in_features] (NUMERIC type)
   * @param weight Base weight [out_features, in_features] (NUMERIC type)
   * @param loraA LoRA down-projection [r, in_features] (NUMERIC type)
   * @param loraB LoRA up-projection [out_features, r] (NUMERIC type)
   * @param magnitude Per-output magnitude [out_features] (NUMERIC type)
   * @param scaling LoRA scaling factor (default 1.0)
   * @return output DoRA result with weight-decomposed adaptation (NUMERIC type)
   */
  public INDArray doraMatMul(INDArray input, INDArray weight, INDArray loraA, INDArray loraB,
      INDArray magnitude, double scaling) {
    NDValidation.validateNumerical("doraMatMul", "input", input);
    NDValidation.validateNumerical("doraMatMul", "weight", weight);
    NDValidation.validateNumerical("doraMatMul", "loraA", loraA);
    NDValidation.validateNumerical("doraMatMul", "loraB", loraB);
    NDValidation.validateNumerical("doraMatMul", "magnitude", magnitude);
    INDArray[] __tmp = Nd4j.exec(new DoraMatMul(input, weight, loraA, loraB, magnitude, scaling));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * This operation performs dot product attention on the given timeseries input with the given queries
   * out = sum(similarity(k_i, q) * v_i)
   *
   * similarity(k, q) = softmax(k * q) where x * q is the dot product of x and q
   *
   * Optionally with normalization step:
   * similarity(k, q) = softmax(k * q / sqrt(size(q))
   *
   * See also "Attention is all you need" (https://arxiv.org/abs/1706.03762, p. 4, eq. 1)
   *
   * Note: This supports multiple queries at once, if only one query is available the queries vector still has to
   * be 3D but can have queryCount = 1
   *
   * Note: keys and values usually is the same array. If you want to use it as the same array, simply pass it for
   * both.
   *
   * Note: Queries, keys and values must either be all rank 3 or all rank 4 arrays. Mixing them doesn't work. The
   * output rank will depend on the input rank.
   *
   * @param queries input 3D array "queries" of shape [batchSize, featureKeys, queryCount]
   * or 4D array of shape [batchSize, numHeads, featureKeys, queryCount] (NUMERIC type)
   * @param keys input 3D array "keys" of shape [batchSize, featureKeys, timesteps]
   * or 4D array of shape [batchSize, numHeads, featureKeys, timesteps] (NUMERIC type)
   * @param values input 3D array "values" of shape [batchSize, featureValues, timesteps]
   * or 4D array of shape [batchSize, numHeads, featureValues, timesteps] (NUMERIC type)
   * @param mask OPTIONAL; array that defines which values should be skipped of shape [batchSize, timesteps] (NUMERIC type)
   * @param scaled normalization, false -&gt; do not apply normalization, true -&gt; apply normalization
   * @return output  Attention result arrays of shape [batchSize, featureValues, queryCount] or [batchSize, numHeads, featureValues, queryCount],
   * (optionally) Attention Weights of shape [batchSize, timesteps, queryCount] or [batchSize, numHeads, timesteps, queryCount] (NUMERIC type)
   */
  public INDArray dotProductAttention(INDArray queries, INDArray keys, INDArray values,
      INDArray mask, boolean scaled) {
    NDValidation.validateNumerical("dotProductAttention", "queries", queries);
    NDValidation.validateNumerical("dotProductAttention", "keys", keys);
    NDValidation.validateNumerical("dotProductAttention", "values", values);
    NDValidation.validateNumerical("dotProductAttention", "mask", mask);
    INDArray[] __tmp = Nd4j.exec(new DotProductAttention(queries, keys, values, mask, scaled, false));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dot product attention operation with flash attention and KV cache support.
   *
   * out = softmax(Q * K^T / scale + attentionBias) * V
   *
   * For 4D inputs [batch, seq, heads, dim], uses memory-efficient flash attention algorithm.
   * For 2D/3D inputs, uses standard attention computation.
   *
   * Flash attention features:
   * - O(N) memory complexity instead of O(N^2)
   * - Tiled computation with online softmax
   * - Supports grouped query attention (GQA) where numHeads &gt; numKvHeads
   * - Supports attention bias (relative position bias, ALiBi, etc.)
   *
   * KV Cache support for autoregressive generation:
   * - Pass keyCache and valueCache tensors with cachePosition
   * - Current K/V are written at cachePosition in-place, then full cache used for attention
   * - attentionBias masks zero-padded cache positions (set -1e9 beyond cachePosition)
   * - All tensor shapes are fixed after first decode step, enabling DSP replay
   *
   * Quantised KV caches (INT8-typed keyCache and valueCache; a row is its code bytes plus a FLOAT32 scale,
   * row-inline or in separate scale inputs):
   * - kvQuantFormat names the codes they hold: 0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4
   * - a row has headDim code bytes (INT8, FP8) or the compact ceil(headDim / 2) packed bytes (INT4)
   * - it must be the format the caches were quantised with; the op never infers it from the cache dtype
   * - the current keys/values may be a window of W &gt;= 1 rows [batch, W, numKvHeads, headDim]: row w is
   *   quantised in place at cachePosition + w (bit-exact with kvCacheQuantize) and query row w attends the
   *   history [0, cachePosition) plus the window rows up to its own position under the causal mask
   *
   * See "Attention is all you need" (https://arxiv.org/abs/1706.03762)
   * See "FlashAttention: Fast and Memory-Efficient Exact Attention" (https://arxiv.org/abs/2205.14135)
   *
   * @param queries Query tensor. Shape: [batchSize, numQueries, queryDim] or [batchSize, numQueries, numHeads, headDim] for flash attention (NUMERIC type)
   * @param values Value tensor. Shape: [batchSize, numValues, valueDim] or [batchSize, numValues, numHeads, headDim] (NUMERIC type)
   * @param keys Key tensor. Shape: [batchSize, numValues, keyDim] or [batchSize, numValues, numHeads, headDim] (NUMERIC type)
   * @param queryMask Query mask tensor (optional). Shape: [batchSize, numQueries] (NUMERIC type)
   * @param valueMask Value mask tensor (optional). Shape: [batchSize, numValues] (NUMERIC type)
   * @param scaleFactor Scaling factor applied to attention scores. 0 = auto (1/sqrt(headDim))
   * @param dropoutProbability Dropout probability applied to attention weights
   * @param useCausalMask Whether to apply causal mask for autoregressive tasks
   * @param training Whether in training mode (affects dropout)
   * @return output Output tensor. Shape: [batchSize, numQueries, valueDim] or [batchSize, numQueries, numHeads, headDim] (NUMERIC type)
   */
  public INDArray dotProductAttentionV2(INDArray queries, INDArray values, INDArray keys,
      INDArray queryMask, INDArray valueMask, double scaleFactor, double dropoutProbability,
      boolean useCausalMask, boolean training) {
    NDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    NDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    NDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    INDArray[] __tmp = Nd4j.exec(new DotProductAttentionV2(queries, values, keys, queryMask, valueMask, null, null, null, null, scaleFactor, dropoutProbability, useCausalMask, training, 0, 0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dot product attention operation with flash attention and KV cache support.
   *
   * out = softmax(Q * K^T / scale + attentionBias) * V
   *
   * For 4D inputs [batch, seq, heads, dim], uses memory-efficient flash attention algorithm.
   * For 2D/3D inputs, uses standard attention computation.
   *
   * Flash attention features:
   * - O(N) memory complexity instead of O(N^2)
   * - Tiled computation with online softmax
   * - Supports grouped query attention (GQA) where numHeads &gt; numKvHeads
   * - Supports attention bias (relative position bias, ALiBi, etc.)
   *
   * KV Cache support for autoregressive generation:
   * - Pass keyCache and valueCache tensors with cachePosition
   * - Current K/V are written at cachePosition in-place, then full cache used for attention
   * - attentionBias masks zero-padded cache positions (set -1e9 beyond cachePosition)
   * - All tensor shapes are fixed after first decode step, enabling DSP replay
   *
   * Quantised KV caches (INT8-typed keyCache and valueCache; a row is its code bytes plus a FLOAT32 scale,
   * row-inline or in separate scale inputs):
   * - kvQuantFormat names the codes they hold: 0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4
   * - a row has headDim code bytes (INT8, FP8) or the compact ceil(headDim / 2) packed bytes (INT4)
   * - it must be the format the caches were quantised with; the op never infers it from the cache dtype
   * - the current keys/values may be a window of W &gt;= 1 rows [batch, W, numKvHeads, headDim]: row w is
   *   quantised in place at cachePosition + w (bit-exact with kvCacheQuantize) and query row w attends the
   *   history [0, cachePosition) plus the window rows up to its own position under the causal mask
   *
   * See "Attention is all you need" (https://arxiv.org/abs/1706.03762)
   * See "FlashAttention: Fast and Memory-Efficient Exact Attention" (https://arxiv.org/abs/2205.14135)
   *
   * @param queries Query tensor. Shape: [batchSize, numQueries, queryDim] or [batchSize, numQueries, numHeads, headDim] for flash attention (NUMERIC type)
   * @param values Value tensor. Shape: [batchSize, numValues, valueDim] or [batchSize, numValues, numHeads, headDim] (NUMERIC type)
   * @param keys Key tensor. Shape: [batchSize, numValues, keyDim] or [batchSize, numValues, numHeads, headDim] (NUMERIC type)
   * @param queryMask Query mask tensor (optional). Shape: [batchSize, numQueries] (NUMERIC type)
   * @param valueMask Value mask tensor (optional). Shape: [batchSize, numValues] (NUMERIC type)
   * @param attentionBias Attention bias tensor (optional). Shape: [batchSize, numHeads, numQueries, numKeys] or broadcastable. Added to attention scores before softmax. When KV cache is active, placed at input[8] to mask zero-padded cache positions. (NUMERIC type)
   * @param scaleFactor Scaling factor applied to attention scores. 0 = auto (1/sqrt(headDim))
   * @param dropoutProbability Dropout probability applied to attention weights
   * @param useCausalMask Whether to apply causal mask for autoregressive tasks
   * @param training Whether in training mode (affects dropout)
   * @return output Output tensor. Shape: [batchSize, numQueries, valueDim] or [batchSize, numQueries, numHeads, headDim] (NUMERIC type)
   */
  public INDArray dotProductAttentionV2(INDArray queries, INDArray values, INDArray keys,
      INDArray queryMask, INDArray valueMask, INDArray attentionBias, double scaleFactor,
      double dropoutProbability, boolean useCausalMask, boolean training) {
    NDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    NDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    NDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    if (attentionBias != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "attentionBias", attentionBias);
    }
    INDArray[] __tmp = Nd4j.exec(new DotProductAttentionV2(queries, values, keys, queryMask, valueMask, null, null, null, attentionBias, scaleFactor, dropoutProbability, useCausalMask, training, 0, 0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dot product attention operation with flash attention and KV cache support.
   *
   * out = softmax(Q * K^T / scale + attentionBias) * V
   *
   * For 4D inputs [batch, seq, heads, dim], uses memory-efficient flash attention algorithm.
   * For 2D/3D inputs, uses standard attention computation.
   *
   * Flash attention features:
   * - O(N) memory complexity instead of O(N^2)
   * - Tiled computation with online softmax
   * - Supports grouped query attention (GQA) where numHeads &gt; numKvHeads
   * - Supports attention bias (relative position bias, ALiBi, etc.)
   *
   * KV Cache support for autoregressive generation:
   * - Pass keyCache and valueCache tensors with cachePosition
   * - Current K/V are written at cachePosition in-place, then full cache used for attention
   * - attentionBias masks zero-padded cache positions (set -1e9 beyond cachePosition)
   * - All tensor shapes are fixed after first decode step, enabling DSP replay
   *
   * Quantised KV caches (INT8-typed keyCache and valueCache; a row is its code bytes plus a FLOAT32 scale,
   * row-inline or in separate scale inputs):
   * - kvQuantFormat names the codes they hold: 0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4
   * - a row has headDim code bytes (INT8, FP8) or the compact ceil(headDim / 2) packed bytes (INT4)
   * - it must be the format the caches were quantised with; the op never infers it from the cache dtype
   * - the current keys/values may be a window of W &gt;= 1 rows [batch, W, numKvHeads, headDim]: row w is
   *   quantised in place at cachePosition + w (bit-exact with kvCacheQuantize) and query row w attends the
   *   history [0, cachePosition) plus the window rows up to its own position under the causal mask
   *
   * See "Attention is all you need" (https://arxiv.org/abs/1706.03762)
   * See "FlashAttention: Fast and Memory-Efficient Exact Attention" (https://arxiv.org/abs/2205.14135)
   *
   * @param queries Query tensor. Shape: [batchSize, numQueries, queryDim] or [batchSize, numQueries, numHeads, headDim] for flash attention (NUMERIC type)
   * @param values Value tensor. Shape: [batchSize, numValues, valueDim] or [batchSize, numValues, numHeads, headDim] (NUMERIC type)
   * @param keys Key tensor. Shape: [batchSize, numValues, keyDim] or [batchSize, numValues, numHeads, headDim] (NUMERIC type)
   * @param queryMask Query mask tensor (optional). Shape: [batchSize, numQueries] (NUMERIC type)
   * @param valueMask Value mask tensor (optional). Shape: [batchSize, numValues] (NUMERIC type)
   * @param keyCache Key cache tensor (optional). Shape: [batchSize, maxSeqLen, numKvHeads, headDim]. For in-place KV cache during autoregressive decoding. (NUMERIC type)
   * @param valueCache Value cache tensor (optional). Shape: [batchSize, maxSeqLen, numKvHeads, headDim]. For in-place KV cache during autoregressive decoding. (NUMERIC type)
   * @param cachePosition Cache write position (optional). Scalar INT64 tensor indicating where to write current K/V in the cache. Enables DSP replay with fixed graph shapes. (NUMERIC type)
   * @param attentionBias Attention bias tensor (optional). Shape: [batchSize, numHeads, numQueries, numKeys] or broadcastable. Added to attention scores before softmax. When KV cache is active, placed at input[8] to mask zero-padded cache positions. (NUMERIC type)
   * @param scaleFactor Scaling factor applied to attention scores. 0 = auto (1/sqrt(headDim))
   * @param dropoutProbability Dropout probability applied to attention weights
   * @param useCausalMask Whether to apply causal mask for autoregressive tasks
   * @param training Whether in training mode (affects dropout)
   * @return output Output tensor. Shape: [batchSize, numQueries, valueDim] or [batchSize, numQueries, numHeads, headDim] (NUMERIC type)
   */
  public INDArray dotProductAttentionV2(INDArray queries, INDArray values, INDArray keys,
      INDArray queryMask, INDArray valueMask, INDArray keyCache, INDArray valueCache,
      INDArray cachePosition, INDArray attentionBias, double scaleFactor, double dropoutProbability,
      boolean useCausalMask, boolean training) {
    NDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    NDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    NDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    if (keyCache != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "keyCache", keyCache);
    }
    if (valueCache != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "valueCache", valueCache);
    }
    if (cachePosition != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "cachePosition", cachePosition);
    }
    if (attentionBias != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "attentionBias", attentionBias);
    }
    INDArray[] __tmp = Nd4j.exec(new DotProductAttentionV2(queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias, scaleFactor, dropoutProbability, useCausalMask, training, 0, 0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dot product attention operation with flash attention and KV cache support.
   *
   * out = softmax(Q * K^T / scale + attentionBias) * V
   *
   * For 4D inputs [batch, seq, heads, dim], uses memory-efficient flash attention algorithm.
   * For 2D/3D inputs, uses standard attention computation.
   *
   * Flash attention features:
   * - O(N) memory complexity instead of O(N^2)
   * - Tiled computation with online softmax
   * - Supports grouped query attention (GQA) where numHeads &gt; numKvHeads
   * - Supports attention bias (relative position bias, ALiBi, etc.)
   *
   * KV Cache support for autoregressive generation:
   * - Pass keyCache and valueCache tensors with cachePosition
   * - Current K/V are written at cachePosition in-place, then full cache used for attention
   * - attentionBias masks zero-padded cache positions (set -1e9 beyond cachePosition)
   * - All tensor shapes are fixed after first decode step, enabling DSP replay
   *
   * Quantised KV caches (INT8-typed keyCache and valueCache; a row is its code bytes plus a FLOAT32 scale,
   * row-inline or in separate scale inputs):
   * - kvQuantFormat names the codes they hold: 0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4
   * - a row has headDim code bytes (INT8, FP8) or the compact ceil(headDim / 2) packed bytes (INT4)
   * - it must be the format the caches were quantised with; the op never infers it from the cache dtype
   * - the current keys/values may be a window of W &gt;= 1 rows [batch, W, numKvHeads, headDim]: row w is
   *   quantised in place at cachePosition + w (bit-exact with kvCacheQuantize) and query row w attends the
   *   history [0, cachePosition) plus the window rows up to its own position under the causal mask
   *
   * See "Attention is all you need" (https://arxiv.org/abs/1706.03762)
   * See "FlashAttention: Fast and Memory-Efficient Exact Attention" (https://arxiv.org/abs/2205.14135)
   *
   * @param queries Query tensor. Shape: [batchSize, numQueries, queryDim] or [batchSize, numQueries, numHeads, headDim] for flash attention (NUMERIC type)
   * @param values Value tensor. Shape: [batchSize, numValues, valueDim] or [batchSize, numValues, numHeads, headDim] (NUMERIC type)
   * @param keys Key tensor. Shape: [batchSize, numValues, keyDim] or [batchSize, numValues, numHeads, headDim] (NUMERIC type)
   * @param queryMask Query mask tensor (optional). Shape: [batchSize, numQueries] (NUMERIC type)
   * @param valueMask Value mask tensor (optional). Shape: [batchSize, numValues] (NUMERIC type)
   * @param keyCache Key cache tensor (optional). Shape: [batchSize, maxSeqLen, numKvHeads, headDim]. For in-place KV cache during autoregressive decoding. (NUMERIC type)
   * @param valueCache Value cache tensor (optional). Shape: [batchSize, maxSeqLen, numKvHeads, headDim]. For in-place KV cache during autoregressive decoding. (NUMERIC type)
   * @param cachePosition Cache write position (optional). Scalar INT64 tensor indicating where to write current K/V in the cache. Enables DSP replay with fixed graph shapes. (NUMERIC type)
   * @param attentionBias Attention bias tensor (optional). Shape: [batchSize, numHeads, numQueries, numKeys] or broadcastable. Added to attention scores before softmax. When KV cache is active, placed at input[8] to mask zero-padded cache positions. (NUMERIC type)
   * @param scaleFactor Scaling factor applied to attention scores. 0 = auto (1/sqrt(headDim))
   * @param dropoutProbability Dropout probability applied to attention weights
   * @param useCausalMask Whether to apply causal mask for autoregressive tasks
   * @param training Whether in training mode (affects dropout)
   * @param kvQuantFormat Code format of INT8-stored (quantised) key/value caches, native I_ARG(1), a KVQuantFormat value: 0 = INT8 (symmetric absmax / 127, the default), 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4 (two packed codes per byte, in the compact ceil(headDim / 2)-byte row). It must be the format the caches were quantised with (kv_cache_quantize): the op never infers it from the cache dtype, and rejects a format its readers do not decode or a non-INT8 format over caches that are not INT8-typed
   * @return output Output tensor. Shape: [batchSize, numQueries, valueDim] or [batchSize, numQueries, numHeads, headDim] (NUMERIC type)
   */
  public INDArray dotProductAttentionV2(INDArray queries, INDArray values, INDArray keys,
      INDArray queryMask, INDArray valueMask, INDArray keyCache, INDArray valueCache,
      INDArray cachePosition, INDArray attentionBias, double scaleFactor, double dropoutProbability,
      boolean useCausalMask, boolean training, int kvQuantFormat) {
    NDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    NDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    NDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    if (keyCache != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "keyCache", keyCache);
    }
    if (valueCache != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "valueCache", valueCache);
    }
    if (cachePosition != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "cachePosition", cachePosition);
    }
    if (attentionBias != null) {
      NDValidation.validateNumerical("dotProductAttentionV2", "attentionBias", attentionBias);
    }
    INDArray[] __tmp = Nd4j.exec(new DotProductAttentionV2(queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias, scaleFactor, dropoutProbability, useCausalMask, training, 0, kvQuantFormat));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dropout operation
   *
   * @param input Input array (NUMERIC type)
   * @param inverted Whether dropout should be inverted or not.
   * @param seed the seed for dropout
   * @param probabilityValue the probability of KEEPING a value (dropped values become 0; kept values are not rescaled). If inverted is true the keep probability is 1 - probabilityValue.
   * @return output Output (NUMERIC type)
   */
  public INDArray dropout(INDArray input, boolean inverted, int seed, double probabilityValue) {
    NDValidation.validateNumerical("dropout", "input", input);
    INDArray[] __tmp = Nd4j.exec(new CustomDropOut(input, inverted, seed, probabilityValue));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dropout operation
   *
   * @param input Input array (NUMERIC type)
   * @param inverted Whether dropout should be inverted or not.
   * @param probabilityValue the probability of KEEPING a value (dropped values become 0; kept values are not rescaled). If inverted is true the keep probability is 1 - probabilityValue.
   * @return output Output (NUMERIC type)
   */
  public INDArray dropout(INDArray input, boolean inverted, double probabilityValue) {
    NDValidation.validateNumerical("dropout", "input", input);
    INDArray[] __tmp = Nd4j.exec(new CustomDropOut(input, inverted, 0, probabilityValue));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dual Rotary Position Embedding (Gemma 4).
   *
   * Applies two different RoPE configurations depending on attention type:
   * - Standard RoPE (localFreqBase) for sliding-window (local) attention layers
   * - Proportional RoPE (globalFreqBase) for global full-context attention layers
   *
   * This enables longer context windows by using different position encoding
   * frequencies for local vs global attention. For each dimension pair (2i, 2i+1):
   *   theta_i = freqBase ^ (-2i / headDim) * freqScale
   *   output[2i]   = input[2i] * cos(pos * theta) - input[2i+1] * sin(pos * theta)
   *   output[2i+1] = input[2i] * sin(pos * theta) + input[2i+1] * cos(pos * theta)
   *
   * @param input Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even (NUMERIC type)
   * @param attentionType Attention type (0=local/sliding-window, 1=global/full-context)
   * @param positionOffset Position offset for KV cache continuation, the op's 64-bit iArg (the rotation computes in EXACT_DOUBLE_OR_FLOAT32 over the input and INT64)
   * @param localFreqBase RoPE frequency base for local/sliding-window layers
   * @param globalFreqBase RoPE frequency base for global/full-context layers
   * @param localFreqScale RoPE frequency scale for local layers
   * @param globalFreqScale RoPE frequency scale for global layers
   * @return output Output with rotary embeddings applied [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray dualRoPE(INDArray input, int attentionType, long positionOffset,
      double localFreqBase, double globalFreqBase, double localFreqScale, double globalFreqScale) {
    NDValidation.validateNumerical("dualRoPE", "input", input);
    INDArray[] __tmp = Nd4j.exec(new DualRoPE(input, null, attentionType, positionOffset, localFreqBase, globalFreqBase, localFreqScale, globalFreqScale));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dual Rotary Position Embedding (Gemma 4).
   *
   * Applies two different RoPE configurations depending on attention type:
   * - Standard RoPE (localFreqBase) for sliding-window (local) attention layers
   * - Proportional RoPE (globalFreqBase) for global full-context attention layers
   *
   * This enables longer context windows by using different position encoding
   * frequencies for local vs global attention. For each dimension pair (2i, 2i+1):
   *   theta_i = freqBase ^ (-2i / headDim) * freqScale
   *   output[2i]   = input[2i] * cos(pos * theta) - input[2i+1] * sin(pos * theta)
   *   output[2i+1] = input[2i] * sin(pos * theta) + input[2i+1] * cos(pos * theta)
   *
   * @param input Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even (NUMERIC type)
   * @param position Optional one-element base position for dynamic KV cache continuation, any integer or floating type (a floating position truncates to an integer). The rotation computes in EXACT_DOUBLE_OR_FLOAT32 over the input and this position's type (NUMERIC type)
   * @param attentionType Attention type (0=local/sliding-window, 1=global/full-context)
   * @param localFreqBase RoPE frequency base for local/sliding-window layers
   * @param globalFreqBase RoPE frequency base for global/full-context layers
   * @param localFreqScale RoPE frequency scale for local layers
   * @param globalFreqScale RoPE frequency scale for global layers
   * @return output Output with rotary embeddings applied [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray dualRoPE(INDArray input, INDArray position, int attentionType,
      double localFreqBase, double globalFreqBase, double localFreqScale, double globalFreqScale) {
    NDValidation.validateNumerical("dualRoPE", "input", input);
    if (position != null) {
      NDValidation.validateNumerical("dualRoPE", "position", position);
    }
    INDArray[] __tmp = Nd4j.exec(new DualRoPE(input, position, attentionType, 0, localFreqBase, globalFreqBase, localFreqScale, globalFreqScale));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dual Rotary Position Embedding (Gemma 4).
   *
   * Applies two different RoPE configurations depending on attention type:
   * - Standard RoPE (localFreqBase) for sliding-window (local) attention layers
   * - Proportional RoPE (globalFreqBase) for global full-context attention layers
   *
   * This enables longer context windows by using different position encoding
   * frequencies for local vs global attention. For each dimension pair (2i, 2i+1):
   *   theta_i = freqBase ^ (-2i / headDim) * freqScale
   *   output[2i]   = input[2i] * cos(pos * theta) - input[2i+1] * sin(pos * theta)
   *   output[2i+1] = input[2i] * sin(pos * theta) + input[2i+1] * cos(pos * theta)
   *
   * @param input Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even (NUMERIC type)
   * @return output Output with rotary embeddings applied [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray dualRoPE(INDArray input) {
    NDValidation.validateNumerical("dualRoPE", "input", input);
    INDArray[] __tmp = Nd4j.exec(new DualRoPE(input, null, 0, 0, 10000.0, 1000000.0, 1.0, 1.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dual Rotary Position Embedding (Gemma 4).
   *
   * Applies two different RoPE configurations depending on attention type:
   * - Standard RoPE (localFreqBase) for sliding-window (local) attention layers
   * - Proportional RoPE (globalFreqBase) for global full-context attention layers
   *
   * This enables longer context windows by using different position encoding
   * frequencies for local vs global attention. For each dimension pair (2i, 2i+1):
   *   theta_i = freqBase ^ (-2i / headDim) * freqScale
   *   output[2i]   = input[2i] * cos(pos * theta) - input[2i+1] * sin(pos * theta)
   *   output[2i+1] = input[2i] * sin(pos * theta) + input[2i+1] * cos(pos * theta)
   *
   * @param input Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even (NUMERIC type)
   * @param attentionType Attention type (0=local/sliding-window, 1=global/full-context)
   * @return output Output with rotary embeddings applied [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray dualRoPE(INDArray input, int attentionType) {
    NDValidation.validateNumerical("dualRoPE", "input", input);
    INDArray[] __tmp = Nd4j.exec(new DualRoPE(input, null, attentionType, 0, 10000.0, 1000000.0, 1.0, 1.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dual Rotary Position Embedding (Gemma 4).
   *
   * Applies two different RoPE configurations depending on attention type:
   * - Standard RoPE (localFreqBase) for sliding-window (local) attention layers
   * - Proportional RoPE (globalFreqBase) for global full-context attention layers
   *
   * This enables longer context windows by using different position encoding
   * frequencies for local vs global attention. For each dimension pair (2i, 2i+1):
   *   theta_i = freqBase ^ (-2i / headDim) * freqScale
   *   output[2i]   = input[2i] * cos(pos * theta) - input[2i+1] * sin(pos * theta)
   *   output[2i+1] = input[2i] * sin(pos * theta) + input[2i+1] * cos(pos * theta)
   *
   * @param input Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even (NUMERIC type)
   * @param attentionType Attention type (0=local/sliding-window, 1=global/full-context)
   * @param positionOffset Position offset for KV cache continuation, the op's 64-bit iArg (the rotation computes in EXACT_DOUBLE_OR_FLOAT32 over the input and INT64)
   * @return output Output with rotary embeddings applied [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray dualRoPE(INDArray input, int attentionType, long positionOffset) {
    NDValidation.validateNumerical("dualRoPE", "input", input);
    INDArray[] __tmp = Nd4j.exec(new DualRoPE(input, null, attentionType, positionOffset, 10000.0, 1000000.0, 1.0, 1.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise exponential linear unit (ELU) function:
   * out = x if x &gt; 0
   * out = a * (exp(x) - 1) if x &lt;= 0
   * with constant a = 1.0
   * <p>
   * See: <a href="https://arxiv.org/abs/1511.07289">https://arxiv.org/abs/1511.07289</a>
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray elu(INDArray x) {
    NDValidation.validateNumerical("elu", "x", x);
    INDArray[] __tmp = Nd4j.exec(new ELU(x));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * ELU backward pass: dOut/dIn given input, gradient at output and alpha.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @param alpha Alpha value
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray eluBp(INDArray x, INDArray gradient, double alpha) {
    NDValidation.validateNumerical("eluBp", "x", x);
    NDValidation.validateNumerical("eluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new EluBp(x, gradient, alpha));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * ELU backward pass: dOut/dIn given input, gradient at output and alpha.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray eluBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("eluBp", "x", x);
    NDValidation.validateNumerical("eluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new EluBp(x, gradient, 1.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Exponential Moving Average parameter update for DINOv2 teacher networks.
   * Computes: output = decay * shadow + (1 - decay) * model
   * Used in self-supervised learning to maintain a slowly-updated teacher model.
   *
   * @param model Current model parameters (student) (NUMERIC type)
   * @param shadow EMA shadow parameters (teacher) (NUMERIC type)
   * @param decay EMA decay factor (typically 0.996-0.9999)
   * @return output Updated shadow parameters (NUMERIC type)
   */
  public INDArray emaUpdate(INDArray model, INDArray shadow, double decay) {
    NDValidation.validateNumerical("emaUpdate", "model", model);
    NDValidation.validateNumerical("emaUpdate", "shadow", shadow);
    INDArray[] __tmp = Nd4j.exec(new EmaUpdate(model, shadow, decay));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Exponential Moving Average parameter update for DINOv2 teacher networks.
   * Computes: output = decay * shadow + (1 - decay) * model
   * Used in self-supervised learning to maintain a slowly-updated teacher model.
   *
   * @param model Current model parameters (student) (NUMERIC type)
   * @param shadow EMA shadow parameters (teacher) (NUMERIC type)
   * @return output Updated shadow parameters (NUMERIC type)
   */
  public INDArray emaUpdate(INDArray model, INDArray shadow) {
    NDValidation.validateNumerical("emaUpdate", "model", model);
    NDValidation.validateNumerical("emaUpdate", "shadow", shadow);
    INDArray[] __tmp = Nd4j.exec(new EmaUpdate(model, shadow, 0.999));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fills an output shaped like x with a constant scalar value.
   *
   * @param x Donor variable; only its shape is used (NUMERIC type)
   * @param value Fill value
   * @return output Array shaped like x, filled with value (NUMERIC type)
   */
  public INDArray fillAs(INDArray x, double value) {
    NDValidation.validateNumerical("fillAs", "x", x);
    INDArray[] __tmp = Nd4j.exec(new FillAs(x, value));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Flash Attention - Memory-efficient attention computation.
   *
   * Uses tiled computation with online softmax to achieve O(N) memory complexity
   * instead of O(N^2) for standard attention.
   *
   * Supports Grouped Query Attention (GQA) where numHeads &gt; numKvHeads,
   * allowing multiple query heads to share the same KV heads.
   *
   * out = softmax(Q * K^T / scale) * V
   *
   * See "FlashAttention: Fast and Memory-Efficient Exact Attention" (https://arxiv.org/abs/2205.14135)
   *
   * @param query Query tensor. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param key Key tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param value Value tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param scale Scaling factor. 0 = auto (1/sqrt(headDim))
   * @param isCausal Whether to apply causal masking
   * @param numHeads Number of query attention heads
   * @param numKvHeads Number of KV heads (0 = same as numHeads, for GQA use smaller value)
   * @return output Attention output. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray flashAttention(INDArray query, INDArray key, INDArray value, double scale,
      boolean isCausal, int numHeads, int numKvHeads) {
    NDValidation.validateNumerical("flashAttention", "query", query);
    NDValidation.validateNumerical("flashAttention", "key", key);
    NDValidation.validateNumerical("flashAttention", "value", value);
    INDArray[] __tmp = Nd4j.exec(new FlashAttention(query, key, value, scale, isCausal, numHeads, numKvHeads));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * FP8 matrix multiplication with per-tensor scaling.
   *
   * @param a First matrix (NUMERIC type)
   * @param b Second matrix (NUMERIC type)
   * @param scaleA Scale for matrix A (NUMERIC type)
   * @param scaleB Scale for matrix B (NUMERIC type)
   * @return output Scaled FP8 matmul result (NUMERIC type)
   */
  public INDArray fp8Matmul(INDArray a, INDArray b, INDArray scaleA, INDArray scaleB) {
    NDValidation.validateNumerical("fp8Matmul", "a", a);
    NDValidation.validateNumerical("fp8Matmul", "b", b);
    NDValidation.validateNumerical("fp8Matmul", "scaleA", scaleA);
    NDValidation.validateNumerical("fp8Matmul", "scaleB", scaleB);
    INDArray[] __tmp = Nd4j.exec(new Fp8Matmul(a, b, scaleA, scaleB));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused attention output projection.
   *
   * Fuses the attention output with its subsequent linear (O-projection) matmul:
   *   output = attentionOutput * wo + bias  (bias optional)
   *
   * The "fusion" value is at the graph level: the optimizer can eliminate the
   * intermediate variable between attention and projection, reducing memory peak.
   * On CUDA, MmulHelper routes to cuBLAS for the matmul, so no custom GEMM kernel
   * is needed.
   *
   * @param attentionOutput Attention output. Shape: [batch, seqLen, numHeads, headDim] or [batch, seqLen, hidden] (NUMERIC type)
   * @param wo Output projection weight. Shape: [hidden, outDim] or [numHeads * headDim, outDim] (NUMERIC type)
   * @return output Projected attention output. Shape: [batch, seqLen, outDim] (NUMERIC type)
   */
  public INDArray fusedAttentionProjection(INDArray attentionOutput, INDArray wo) {
    NDValidation.validateNumerical("fusedAttentionProjection", "attentionOutput", attentionOutput);
    NDValidation.validateNumerical("fusedAttentionProjection", "wo", wo);
    INDArray[] __tmp = Nd4j.exec(new FusedAttentionProjection(attentionOutput, wo, null));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused attention output projection.
   *
   * Fuses the attention output with its subsequent linear (O-projection) matmul:
   *   output = attentionOutput * wo + bias  (bias optional)
   *
   * The "fusion" value is at the graph level: the optimizer can eliminate the
   * intermediate variable between attention and projection, reducing memory peak.
   * On CUDA, MmulHelper routes to cuBLAS for the matmul, so no custom GEMM kernel
   * is needed.
   *
   * @param attentionOutput Attention output. Shape: [batch, seqLen, numHeads, headDim] or [batch, seqLen, hidden] (NUMERIC type)
   * @param wo Output projection weight. Shape: [hidden, outDim] or [numHeads * headDim, outDim] (NUMERIC type)
   * @param bias Optional output projection bias [outDim], or null (NUMERIC type)
   * @return output Projected attention output. Shape: [batch, seqLen, outDim] (NUMERIC type)
   */
  public INDArray fusedAttentionProjection(INDArray attentionOutput, INDArray wo, INDArray bias) {
    NDValidation.validateNumerical("fusedAttentionProjection", "attentionOutput", attentionOutput);
    NDValidation.validateNumerical("fusedAttentionProjection", "wo", wo);
    if (bias != null) {
      NDValidation.validateNumerical("fusedAttentionProjection", "bias", bias);
    }
    INDArray[] __tmp = Nd4j.exec(new FusedAttentionProjection(attentionOutput, wo, bias));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused bias addition, dropout, and residual connection in a single kernel.
   *
   * @param input Input tensor (NUMERIC type)
   * @param bias Bias tensor (NUMERIC type)
   * @param residual Residual connection tensor (NUMERIC type)
   * @param dropoutProb Dropout probability
   * @param training Whether in training mode
   * @return output dropout(input + bias) + residual (NUMERIC type)
   */
  public INDArray fusedBiasDropoutResidual(INDArray input, INDArray bias, INDArray residual,
      double dropoutProb, boolean training) {
    NDValidation.validateNumerical("fusedBiasDropoutResidual", "input", input);
    NDValidation.validateNumerical("fusedBiasDropoutResidual", "bias", bias);
    NDValidation.validateNumerical("fusedBiasDropoutResidual", "residual", residual);
    INDArray[] __tmp = Nd4j.exec(new FusedBiasDropoutResidual(input, bias, residual, dropoutProb, training));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Executes a fused chain of element-wise operations in a single kernel pass.
   * Intermediate values stay in registers instead of global memory. Replaces N separate kernel launches with 1.
   *
   * @param input Primary input array (NUMERIC type)
   * @param secondaryInputs Optional secondary input arrays for binary ops (add, sub, mul, div, leaky_relu, relu6) (NUMERIC type)
   * @param opCodes Op codes: 0=add, 1=sub, 2=mul, 3=div, 10=relu, 11=sigmoid, 12=tanh, 13=gelu, 14=exp, 15=log, 16=abs, 17=neg, 18=square, 19=sqrt, 20=swish, 21=silu, 22=mish, 30=clip, 31=leaky_relu (secondary=alpha), 42=relu6 (secondary=threshold, binary, not unary) (Size: AtLeast(min=1))
   * @return output Result of applying the fused element-wise chain (NUMERIC type)
   */
  public INDArray fusedElementwiseChain(INDArray input, INDArray[] secondaryInputs, int[] opCodes) {
    NDValidation.validateNumerical("fusedElementwiseChain", "input", input);
    NDValidation.validateNumerical("fusedElementwiseChain", "secondaryInputs", secondaryInputs);
    Preconditions.checkArgument(secondaryInputs.length >= 0, "secondaryInputs has incorrect size/length. Expected: secondaryInputs.length >= 0, got %s", secondaryInputs.length);
    Preconditions.checkArgument(opCodes.length >= 1, "opCodes has incorrect size/length. Expected: opCodes.length >= 1, got %s", opCodes.length);
    INDArray[] __tmp = Nd4j.exec(new FusedElementwiseChain(input, secondaryInputs, opCodes));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused Gaussian Error Linear Unit (GELU) activation function.
   *
   * @param input Input tensor (NUMERIC type)
   * @return output GELU(x) (NUMERIC type)
   */
  public INDArray fusedGelu(INDArray input) {
    NDValidation.validateNumerical("fusedGelu", "input", input);
    INDArray[] __tmp = Nd4j.exec(new FusedGELU(input));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fast (sigmoid-approximation) GELU backward pass: gradient of x * sigmoid(1.702 * x).
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray fusedGeluBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("fusedGeluBp", "x", x);
    NDValidation.validateNumerical("fusedGeluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new FusedGELUBp(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused GEMM + SwiGLU: combines two matrix multiplications with gated activation.
   *
   * @param input Input tensor (NUMERIC type)
   * @param wGate Gate projection weight (NUMERIC type)
   * @param wUp Up projection weight (NUMERIC type)
   * @return output SwiGLU(input @ wGate, input @ wUp) (NUMERIC type)
   */
  public INDArray fusedGemmSwiglu(INDArray input, INDArray wGate, INDArray wUp) {
    NDValidation.validateNumerical("fusedGemmSwiglu", "input", input);
    NDValidation.validateNumerical("fusedGemmSwiglu", "wGate", wGate);
    NDValidation.validateNumerical("fusedGemmSwiglu", "wUp", wUp);
    INDArray[] __tmp = Nd4j.exec(new FusedGemmSwiglu(input, wGate, wUp));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused layer normalization. Computes mean, variance, normalize, scale and shift in one pass.
   *
   * @param input Input tensor (NUMERIC type)
   * @param gamma Scale parameter (NUMERIC type)
   * @param beta Bias parameter (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output Layer-normalized output (NUMERIC type)
   */
  public INDArray fusedLayerNorm(INDArray input, INDArray gamma, INDArray beta, double epsilon) {
    NDValidation.validateNumerical("fusedLayerNorm", "input", input);
    NDValidation.validateNumerical("fusedLayerNorm", "gamma", gamma);
    NDValidation.validateNumerical("fusedLayerNorm", "beta", beta);
    INDArray[] __tmp = Nd4j.exec(new FusedLayerNorm(input, gamma, beta, epsilon));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused Multimodal Rotary Position Embedding (M-RoPE).
   *
   * Applies rotary embeddings with separate temporal/height/width position
   * encodings for multimodal models like Qwen3-VL and Qwen2.5-VL, as HF
   * transformers defines them. Element d is paired with d + head_dim/2; pair p
   * rotates by position * 1/freqBase^(2p/head_dim), where the position comes
   * from the temporal, height or width stream its section selects.
   *
   * Sections count rotation pairs and sum to head_dim/2 (HF mrope_section).
   * Contiguous layout (Qwen2-VL / Qwen2.5-VL): pairs [0, T) temporal, [T, T+H)
   * height, the rest width. Interleaved layout (Qwen3-VL): pair p is height when
   * {@code p % 3 == 1 and p < 3H}, width when {@code p % 3 == 2 and p < 3W}, otherwise temporal.
   * Qwen3-VL: head_dim 128, sections [24, 20, 20], freqBase 5000000.
   *
   * @param input Input tensor [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   * @param posT Temporal positions [batch, seq_len], integer or floating storage (NUMERIC type)
   * @param posH Height positions [batch, seq_len], integer or floating storage (NUMERIC type)
   * @param posW Width positions [batch, seq_len], integer or floating storage (NUMERIC type)
   * @param sectionT Rotation pairs driven by the temporal positions (HF mrope_section[0])
   * @param sectionH Rotation pairs driven by the height positions (HF mrope_section[1])
   * @param sectionW Rotation pairs driven by the width positions (HF mrope_section[2])
   * @param interleaved Interleaved section layout (Qwen3-VL) instead of contiguous sections (Qwen2-VL / Qwen2.5-VL)
   * @param freqBase RoPE base (HF rope_theta), used by both layouts
   * @return output Input with M-RoPE applied [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   */
  public INDArray fusedMRoPE(INDArray input, INDArray posT, INDArray posH, INDArray posW,
      int sectionT, int sectionH, int sectionW, boolean interleaved, double freqBase) {
    NDValidation.validateNumerical("fusedMRoPE", "input", input);
    NDValidation.validateNumerical("fusedMRoPE", "posT", posT);
    NDValidation.validateNumerical("fusedMRoPE", "posH", posH);
    NDValidation.validateNumerical("fusedMRoPE", "posW", posW);
    INDArray[] __tmp = Nd4j.exec(new FusedMRoPE(input, posT, posH, posW, sectionT, sectionH, sectionW, interleaved, freqBase));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused Multimodal Rotary Position Embedding (M-RoPE).
   *
   * Applies rotary embeddings with separate temporal/height/width position
   * encodings for multimodal models like Qwen3-VL and Qwen2.5-VL, as HF
   * transformers defines them. Element d is paired with d + head_dim/2; pair p
   * rotates by position * 1/freqBase^(2p/head_dim), where the position comes
   * from the temporal, height or width stream its section selects.
   *
   * Sections count rotation pairs and sum to head_dim/2 (HF mrope_section).
   * Contiguous layout (Qwen2-VL / Qwen2.5-VL): pairs [0, T) temporal, [T, T+H)
   * height, the rest width. Interleaved layout (Qwen3-VL): pair p is height when
   * {@code p % 3 == 1 and p < 3H}, width when {@code p % 3 == 2 and p < 3W}, otherwise temporal.
   * Qwen3-VL: head_dim 128, sections [24, 20, 20], freqBase 5000000.
   *
   * @param input Input tensor [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   * @param posT Temporal positions [batch, seq_len], integer or floating storage (NUMERIC type)
   * @param posH Height positions [batch, seq_len], integer or floating storage (NUMERIC type)
   * @param posW Width positions [batch, seq_len], integer or floating storage (NUMERIC type)
   * @return output Input with M-RoPE applied [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   */
  public INDArray fusedMRoPE(INDArray input, INDArray posT, INDArray posH, INDArray posW) {
    NDValidation.validateNumerical("fusedMRoPE", "input", input);
    NDValidation.validateNumerical("fusedMRoPE", "posT", posT);
    NDValidation.validateNumerical("fusedMRoPE", "posH", posH);
    NDValidation.validateNumerical("fusedMRoPE", "posW", posW);
    INDArray[] __tmp = Nd4j.exec(new FusedMRoPE(input, posT, posH, posW, 24, 20, 20, true, 5000000.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * RMSNorm over the last axis, scaled by gamma, followed by per-row symmetric quantization onto the grid
   * of the quantized data type: scale = max|row| / qmax, where qmax is the largest finite value of the
   * quantized type, and each code is row / scale rounded to the nearest value of the quantized type.
   * codes * scales reconstructs the normalized rows.
   *
   * @param input Input tensor; the last axis holds the features (NUMERIC type)
   * @param gamma Normalization scale, one value per feature (NUMERIC type)
   * @param epsilon Epsilon added to the mean square of each row
   * @param quantizedType Data type of the codes: a signed integer or floating type, FP8 included
   * @return codes Quantized codes, in the input's shape (NUMERIC type)
   * @return scales Per-row dequantization scales, in the input's shape without the last axis (NUMERIC type)
   */
  public INDArray[] fusedNormQuantize(INDArray input, INDArray gamma, double epsilon,
      DataType quantizedType) {
    NDValidation.validateNumerical("fusedNormQuantize", "input", input);
    NDValidation.validateNumerical("fusedNormQuantize", "gamma", gamma);
    return Nd4j.exec(new FusedNormQuantize(input, gamma, epsilon, quantizedType));
  }

  /**
   * Fused per-head RMSNorm + rotary position embedding of the queries and the keys
   * (QK-norm attention, e.g. Qwen3 / Gemma 3).
   *
   * Each output is fusedRoPE(rmsNorm(input, gamma, epsilon)) with the same rope type,
   * start position, frequency base/scale and rotated width, bit-identical to running
   * the two ops in turn, without materializing the normalized tensor.
   *
   * @param query Queries [batch, seqLen, numQHeads, headDim] (NUMERIC type)
   * @param key Keys [batch, seqLen, numKVHeads, headDim] (NUMERIC type)
   * @param gammaQ Query RMSNorm scale [headDim], any floating type (NUMERIC type)
   * @param gammaK Key RMSNorm scale [headDim], any floating type (NUMERIC type)
   * @param position Optional one-element start position for KV cache decode, any integer or floating type (a floating value truncates); replaces positionOffset (NUMERIC type)
   * @param ropeType fusedRoPE's RoPE variant: 0=standard (split-half), 1=NeoX (adjacent pairs), 2=GPT-J (split-half)
   * @param positionOffset Start position when no position input is given
   * @param rotaryDims Rotated width, even (0 = all head dims); the rest of the head is stored normalized
   * @param epsilon RMSNorm epsilon
   * @param freqBase Base frequency for RoPE computation
   * @param freqScale Frequency scale factor
   * @return queryOut Normalized, rotated queries (query shape and dtype) (NUMERIC type)
   * @return keyOut Normalized, rotated keys (key shape and dtype) (NUMERIC type)
   */
  public INDArray[] fusedQkNormRope(INDArray query, INDArray key, INDArray gammaQ, INDArray gammaK,
      INDArray position, int ropeType, long positionOffset, int rotaryDims, double epsilon,
      double freqBase, double freqScale) {
    NDValidation.validateNumerical("fusedQkNormRope", "query", query);
    NDValidation.validateNumerical("fusedQkNormRope", "key", key);
    NDValidation.validateNumerical("fusedQkNormRope", "gammaQ", gammaQ);
    NDValidation.validateNumerical("fusedQkNormRope", "gammaK", gammaK);
    if (position != null) {
      NDValidation.validateNumerical("fusedQkNormRope", "position", position);
    }
    return Nd4j.exec(new FusedQkNormRope(query, key, gammaQ, gammaK, position, ropeType, positionOffset, rotaryDims, epsilon, freqBase, freqScale));
  }

  /**
   * Fused per-head RMSNorm + rotary position embedding of the queries and the keys
   * (QK-norm attention, e.g. Qwen3 / Gemma 3).
   *
   * Each output is fusedRoPE(rmsNorm(input, gamma, epsilon)) with the same rope type,
   * start position, frequency base/scale and rotated width, bit-identical to running
   * the two ops in turn, without materializing the normalized tensor.
   *
   * @param query Queries [batch, seqLen, numQHeads, headDim] (NUMERIC type)
   * @param key Keys [batch, seqLen, numKVHeads, headDim] (NUMERIC type)
   * @param gammaQ Query RMSNorm scale [headDim], any floating type (NUMERIC type)
   * @param gammaK Key RMSNorm scale [headDim], any floating type (NUMERIC type)
   * @param ropeType fusedRoPE's RoPE variant: 0=standard (split-half), 1=NeoX (adjacent pairs), 2=GPT-J (split-half)
   * @param positionOffset Start position when no position input is given
   * @param rotaryDims Rotated width, even (0 = all head dims); the rest of the head is stored normalized
   * @param epsilon RMSNorm epsilon
   * @param freqBase Base frequency for RoPE computation
   * @param freqScale Frequency scale factor
   * @return queryOut Normalized, rotated queries (query shape and dtype) (NUMERIC type)
   * @return keyOut Normalized, rotated keys (key shape and dtype) (NUMERIC type)
   */
  public INDArray[] fusedQkNormRope(INDArray query, INDArray key, INDArray gammaQ, INDArray gammaK,
      int ropeType, long positionOffset, int rotaryDims, double epsilon, double freqBase,
      double freqScale) {
    NDValidation.validateNumerical("fusedQkNormRope", "query", query);
    NDValidation.validateNumerical("fusedQkNormRope", "key", key);
    NDValidation.validateNumerical("fusedQkNormRope", "gammaQ", gammaQ);
    NDValidation.validateNumerical("fusedQkNormRope", "gammaK", gammaK);
    return Nd4j.exec(new FusedQkNormRope(query, key, gammaQ, gammaK, null, ropeType, positionOffset, rotaryDims, epsilon, freqBase, freqScale));
  }

  /**
   * Fused per-head RMSNorm + rotary position embedding of the queries and the keys
   * (QK-norm attention, e.g. Qwen3 / Gemma 3).
   *
   * Each output is fusedRoPE(rmsNorm(input, gamma, epsilon)) with the same rope type,
   * start position, frequency base/scale and rotated width, bit-identical to running
   * the two ops in turn, without materializing the normalized tensor.
   *
   * @param query Queries [batch, seqLen, numQHeads, headDim] (NUMERIC type)
   * @param key Keys [batch, seqLen, numKVHeads, headDim] (NUMERIC type)
   * @param gammaQ Query RMSNorm scale [headDim], any floating type (NUMERIC type)
   * @param gammaK Key RMSNorm scale [headDim], any floating type (NUMERIC type)
   * @return queryOut Normalized, rotated queries (query shape and dtype) (NUMERIC type)
   * @return keyOut Normalized, rotated keys (key shape and dtype) (NUMERIC type)
   */
  public INDArray[] fusedQkNormRope(INDArray query, INDArray key, INDArray gammaQ,
      INDArray gammaK) {
    NDValidation.validateNumerical("fusedQkNormRope", "query", query);
    NDValidation.validateNumerical("fusedQkNormRope", "key", key);
    NDValidation.validateNumerical("fusedQkNormRope", "gammaQ", gammaQ);
    NDValidation.validateNumerical("fusedQkNormRope", "gammaK", gammaK);
    return Nd4j.exec(new FusedQkNormRope(query, key, gammaQ, gammaK, null, 0, 0, 0, 1.0E-5, 10000.0, 1.0));
  }

  /**
   * Fused RMSNorm + SwiGLU activation. Combines normalization and gated activation
   * into a single kernel for better memory efficiency.
   *
   * @param input Input tensor (NUMERIC type)
   * @param gamma RMS norm scale (NUMERIC type)
   * @param wGate Gate projection weight (NUMERIC type)
   * @param wUp Up projection weight (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output Result of fused RMSNorm + SwiGLU (NUMERIC type)
   */
  public INDArray fusedRmsNormSwiglu(INDArray input, INDArray gamma, INDArray wGate, INDArray wUp,
      double epsilon) {
    NDValidation.validateNumerical("fusedRmsNormSwiglu", "input", input);
    NDValidation.validateNumerical("fusedRmsNormSwiglu", "gamma", gamma);
    NDValidation.validateNumerical("fusedRmsNormSwiglu", "wGate", wGate);
    NDValidation.validateNumerical("fusedRmsNormSwiglu", "wUp", wUp);
    INDArray[] __tmp = Nd4j.exec(new FusedRmsNormSwiGLU(input, gamma, wGate, wUp, epsilon));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused Rotary Position Embedding (RoPE).
   *
   * Two modes:
   * 1. Precomputed cache: provide ropeCache with cos/sin values and startPosition
   * 2. Dynamic position: provide scalar positionOffset tensor for KV cache decode
   *    (enables DSP replay with fixed graph shapes)
   *
   * Supports RoPE variants: standard (LLaMA/Mistral), NeoX, GPT-J.
   *
   * @param input Input tensor [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   * @param ropeCache Precomputed RoPE cache (cos/sin) (NUMERIC type)
   * @param startPosition Start position for RoPE application
   * @return output Input with RoPE applied (NUMERIC type)
   */
  public INDArray fusedRoPE(INDArray input, INDArray ropeCache, int startPosition) {
    NDValidation.validateNumerical("fusedRoPE", "input", input);
    if (ropeCache != null) {
      NDValidation.validateNumerical("fusedRoPE", "ropeCache", ropeCache);
    }
    INDArray[] __tmp = Nd4j.exec(new FusedRoPE(input, ropeCache, null, startPosition, 0, 10000.0, 1.0, 0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused Rotary Position Embedding (RoPE).
   *
   * Two modes:
   * 1. Precomputed cache: provide ropeCache with cos/sin values and startPosition
   * 2. Dynamic position: provide scalar positionOffset tensor for KV cache decode
   *    (enables DSP replay with fixed graph shapes)
   *
   * Supports RoPE variants: standard (LLaMA/Mistral), NeoX, GPT-J.
   *
   * @param input Input tensor [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   * @param positionOffset Scalar INT64 tensor with dynamic position offset for KV cache decode (NUMERIC type)
   * @param ropeType RoPE variant: 0=standard (LLaMA), 1=NeoX, 2=GPT-J
   * @param freqBase Base frequency for RoPE computation
   * @param freqScale Frequency scale factor
   * @param rotaryDims Number of dimensions to rotate (0 = all head dims)
   * @return output Input with RoPE applied (NUMERIC type)
   */
  public INDArray fusedRoPE(INDArray input, INDArray positionOffset, int ropeType, double freqBase,
      double freqScale, int rotaryDims) {
    NDValidation.validateNumerical("fusedRoPE", "input", input);
    if (positionOffset != null) {
      NDValidation.validateNumerical("fusedRoPE", "positionOffset", positionOffset);
    }
    INDArray[] __tmp = Nd4j.exec(new FusedRoPE(input, null, positionOffset, 0, ropeType, freqBase, freqScale, rotaryDims));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Full Gated Delta Network (GDN) layer block.
   *
   * Fuses the complete GDN layer pipeline:
   *   1. Linear projection (QKV + beta + gate)
   *   2. Causal depthwise conv1d with SiLU activation
   *   3. Gated delta rule recurrent state update
   *   4. RMSNorm + Swish gate
   *   5. Output linear projection
   *
   * This is the building block for Gated Delta Network architectures
   * (arXiv:2412.06464, ICLR 2025).
   *
   * @param x Input tensor [batch, seqLen, modelDim] (NUMERIC type)
   * @param wqkv QKV projection weights [modelDim, qkvDim] (NUMERIC type)
   * @param wbeta Beta projection weights [modelDim, numHeads] (NUMERIC type)
   * @param wgate Gate projection weights [modelDim, numHeads] (NUMERIC type)
   * @param wout Output projection weights [numHeads*headDimV, modelDim] (NUMERIC type)
   * @param convWeight Causal conv1d weights [modelDim, kernelSize] (NUMERIC type)
   * @param convBias Causal conv1d bias [modelDim] (NUMERIC type)
   * @param recurrentStateIn Previous recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   * @param numHeads Number of attention heads (H)
   * @param headDimK Key head dimension (D_k)
   * @param headDimV Value head dimension (D_v)
   * @param rmsNormEpsilon RMSNorm epsilon
   * @return output Layer output [batch, seqLen, modelDim] (NUMERIC type)
   * @return recurrentStateOut Final recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   * @return convStateOut Final conv state [batch, modelDim, kernelSize-1] (NUMERIC type)
   */
  public INDArray[] gatedDeltaNetBlock(INDArray x, INDArray wqkv, INDArray wbeta, INDArray wgate,
      INDArray wout, INDArray convWeight, INDArray convBias, INDArray recurrentStateIn,
      int numHeads, int headDimK, int headDimV, double rmsNormEpsilon) {
    NDValidation.validateNumerical("gatedDeltaNetBlock", "x", x);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "wqkv", wqkv);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "wbeta", wbeta);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "wgate", wgate);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "wout", wout);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "convWeight", convWeight);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "convBias", convBias);
    if (recurrentStateIn != null) {
      NDValidation.validateNumerical("gatedDeltaNetBlock", "recurrentStateIn", recurrentStateIn);
    }
    return Nd4j.exec(new GatedDeltaNetBlock(x, wqkv, wbeta, wgate, wout, convWeight, convBias, recurrentStateIn, numHeads, headDimK, headDimV, rmsNormEpsilon));
  }

  /**
   * Full Gated Delta Network (GDN) layer block.
   *
   * Fuses the complete GDN layer pipeline:
   *   1. Linear projection (QKV + beta + gate)
   *   2. Causal depthwise conv1d with SiLU activation
   *   3. Gated delta rule recurrent state update
   *   4. RMSNorm + Swish gate
   *   5. Output linear projection
   *
   * This is the building block for Gated Delta Network architectures
   * (arXiv:2412.06464, ICLR 2025).
   *
   * @param x Input tensor [batch, seqLen, modelDim] (NUMERIC type)
   * @param wqkv QKV projection weights [modelDim, qkvDim] (NUMERIC type)
   * @param wbeta Beta projection weights [modelDim, numHeads] (NUMERIC type)
   * @param wgate Gate projection weights [modelDim, numHeads] (NUMERIC type)
   * @param wout Output projection weights [numHeads*headDimV, modelDim] (NUMERIC type)
   * @param convWeight Causal conv1d weights [modelDim, kernelSize] (NUMERIC type)
   * @param convBias Causal conv1d bias [modelDim] (NUMERIC type)
   * @param numHeads Number of attention heads (H)
   * @param headDimK Key head dimension (D_k)
   * @param headDimV Value head dimension (D_v)
   * @return output Layer output [batch, seqLen, modelDim] (NUMERIC type)
   * @return recurrentStateOut Final recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   * @return convStateOut Final conv state [batch, modelDim, kernelSize-1] (NUMERIC type)
   */
  public INDArray[] gatedDeltaNetBlock(INDArray x, INDArray wqkv, INDArray wbeta, INDArray wgate,
      INDArray wout, INDArray convWeight, INDArray convBias, int numHeads, int headDimK,
      int headDimV) {
    NDValidation.validateNumerical("gatedDeltaNetBlock", "x", x);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "wqkv", wqkv);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "wbeta", wbeta);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "wgate", wgate);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "wout", wout);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "convWeight", convWeight);
    NDValidation.validateNumerical("gatedDeltaNetBlock", "convBias", convBias);
    return Nd4j.exec(new GatedDeltaNetBlock(x, wqkv, wbeta, wgate, wout, convWeight, convBias, null, numHeads, headDimK, headDimV, 1.0E-5));
  }

  /**
   * Gated Delta Rule (arXiv:2412.06464, ICLR 2025, NVIDIA Research).
   *
   * Recurrent linear attention with gated exponential decay and delta update rule:
   *   S_t = exp(g_t) * S_{t-1} + beta_t * k_t (x) (v_t - exp(g_t) * S_{t-1}^T * k_t)
   *   output_t = S_t^T * q_t
   *
   * State shape: [batch, numHeads, headDimK, headDimV].
   * Used in Gated Delta Networks (Qwen3.5 and other production models).
   *
   * @param q Query tensor [batch, seqLen, numHeads, headDimK] (NUMERIC type)
   * @param k Key tensor [batch, seqLen, numHeads, headDimK] (L2-normalized) (NUMERIC type)
   * @param v Value tensor [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @param beta Per-step learning rate [batch, seqLen, numHeads] (NUMERIC type)
   * @param gate Decay gate (pre-exp) [batch, seqLen, numHeads] (NUMERIC type)
   * @param stateIn Previous recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   * @param actualSequenceLength Scalar INT64 tensor containing the unpadded sequence length (NUMERIC type)
   * @return output Attention output [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @return stateOut Final recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   */
  public INDArray[] gatedDeltaRule(INDArray q, INDArray k, INDArray v, INDArray beta, INDArray gate,
      INDArray stateIn, INDArray actualSequenceLength) {
    NDValidation.validateNumerical("gatedDeltaRule", "q", q);
    NDValidation.validateNumerical("gatedDeltaRule", "k", k);
    NDValidation.validateNumerical("gatedDeltaRule", "v", v);
    NDValidation.validateNumerical("gatedDeltaRule", "beta", beta);
    NDValidation.validateNumerical("gatedDeltaRule", "gate", gate);
    if (stateIn != null) {
      NDValidation.validateNumerical("gatedDeltaRule", "stateIn", stateIn);
    }
    if (actualSequenceLength != null) {
      NDValidation.validateNumerical("gatedDeltaRule", "actualSequenceLength", actualSequenceLength);
    }
    return Nd4j.exec(new GatedDeltaRule(q, k, v, beta, gate, stateIn, actualSequenceLength));
  }

  /**
   * Gated Delta Rule (arXiv:2412.06464, ICLR 2025, NVIDIA Research).
   *
   * Recurrent linear attention with gated exponential decay and delta update rule:
   *   S_t = exp(g_t) * S_{t-1} + beta_t * k_t (x) (v_t - exp(g_t) * S_{t-1}^T * k_t)
   *   output_t = S_t^T * q_t
   *
   * State shape: [batch, numHeads, headDimK, headDimV].
   * Used in Gated Delta Networks (Qwen3.5 and other production models).
   *
   * @param q Query tensor [batch, seqLen, numHeads, headDimK] (NUMERIC type)
   * @param k Key tensor [batch, seqLen, numHeads, headDimK] (L2-normalized) (NUMERIC type)
   * @param v Value tensor [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @param beta Per-step learning rate [batch, seqLen, numHeads] (NUMERIC type)
   * @param gate Decay gate (pre-exp) [batch, seqLen, numHeads] (NUMERIC type)
   * @param stateIn Previous recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   * @return output Attention output [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @return stateOut Final recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   */
  public INDArray[] gatedDeltaRule(INDArray q, INDArray k, INDArray v, INDArray beta, INDArray gate,
      INDArray stateIn) {
    NDValidation.validateNumerical("gatedDeltaRule", "q", q);
    NDValidation.validateNumerical("gatedDeltaRule", "k", k);
    NDValidation.validateNumerical("gatedDeltaRule", "v", v);
    NDValidation.validateNumerical("gatedDeltaRule", "beta", beta);
    NDValidation.validateNumerical("gatedDeltaRule", "gate", gate);
    if (stateIn != null) {
      NDValidation.validateNumerical("gatedDeltaRule", "stateIn", stateIn);
    }
    return Nd4j.exec(new GatedDeltaRule(q, k, v, beta, gate, stateIn, null));
  }

  /**
   * Gated Delta Rule (arXiv:2412.06464, ICLR 2025, NVIDIA Research).
   *
   * Recurrent linear attention with gated exponential decay and delta update rule:
   *   S_t = exp(g_t) * S_{t-1} + beta_t * k_t (x) (v_t - exp(g_t) * S_{t-1}^T * k_t)
   *   output_t = S_t^T * q_t
   *
   * State shape: [batch, numHeads, headDimK, headDimV].
   * Used in Gated Delta Networks (Qwen3.5 and other production models).
   *
   * @param q Query tensor [batch, seqLen, numHeads, headDimK] (NUMERIC type)
   * @param k Key tensor [batch, seqLen, numHeads, headDimK] (L2-normalized) (NUMERIC type)
   * @param v Value tensor [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @param beta Per-step learning rate [batch, seqLen, numHeads] (NUMERIC type)
   * @param gate Decay gate (pre-exp) [batch, seqLen, numHeads] (NUMERIC type)
   * @return output Attention output [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @return stateOut Final recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   */
  public INDArray[] gatedDeltaRule(INDArray q, INDArray k, INDArray v, INDArray beta,
      INDArray gate) {
    NDValidation.validateNumerical("gatedDeltaRule", "q", q);
    NDValidation.validateNumerical("gatedDeltaRule", "k", k);
    NDValidation.validateNumerical("gatedDeltaRule", "v", v);
    NDValidation.validateNumerical("gatedDeltaRule", "beta", beta);
    NDValidation.validateNumerical("gatedDeltaRule", "gate", gate);
    return Nd4j.exec(new GatedDeltaRule(q, k, v, beta, gate, null, null));
  }

  /**
   * Gated Delta Rule with per-timestep state checkpoints (accepted-prefix capture).
   *
   * Same recurrence as gatedDeltaRule, but requires the actualSequenceLength scalar and also produces a
   * time-leading prefix tensor whose slot t holds the recurrent state after consuming input rows 0..t,
   * for t from 0 through actualSequenceLength - 2. The state after the last consumed row is stateOut.
   * Used by bundled-MTP accepted-prefix state selection.
   *
   * @param q Query tensor [batch, seqLen, numHeads, headDimK] (NUMERIC type)
   * @param k Key tensor [batch, seqLen, numHeads, headDimK] (L2-normalized) (NUMERIC type)
   * @param v Value tensor [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @param beta Per-step learning rate [batch, seqLen, numHeads] (NUMERIC type)
   * @param gate Decay gate (pre-exp) [batch, seqLen, numHeads] (NUMERIC type)
   * @param stateIn Previous recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   * @param actualSequenceLength Scalar INT64 tensor containing the unpadded sequence length (required) (NUMERIC type)
   * @return output Attention output [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @return stateOut Final recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   * @return prefix Per-timestep states [seqLen, batch, numHeads, headDimK, headDimV] (NUMERIC type)
   */
  public INDArray[] gatedDeltaRuleWithPrefix(INDArray q, INDArray k, INDArray v, INDArray beta,
      INDArray gate, INDArray stateIn, INDArray actualSequenceLength) {
    NDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "q", q);
    NDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "k", k);
    NDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "v", v);
    NDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "beta", beta);
    NDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "gate", gate);
    if (stateIn != null) {
      NDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "stateIn", stateIn);
    }
    NDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "actualSequenceLength", actualSequenceLength);
    return Nd4j.exec(new GatedDeltaRuleWithPrefix(q, k, v, beta, gate, stateIn, actualSequenceLength));
  }

  /**
   * GeGLU gated activation: splits the last dimension in half into gate/up and computes
   * the tanh-GELU of gate times up.
   *
   * @param x Input variable; last dimension must be even (NUMERIC type)
   * @return output tanh-GELU(x[...,:half]) * x[...,half:] (NUMERIC type)
   */
  public INDArray geglu(INDArray x) {
    NDValidation.validateNumerical("geglu", "x", x);
    INDArray[] __tmp = Nd4j.exec(new GeGLU(x));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * GELU activation function - Gaussian Error Linear Units
   * For more details, see <i>Gaussian Error Linear Units (GELUs)</i> - <a href="https://arxiv.org/abs/1606.08415">https://arxiv.org/abs/1606.08415</a>
   * This method uses the sigmoid approximation
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray gelu(INDArray x) {
    NDValidation.validateNumerical("gelu", "x", x);
    return Nd4j.exec(new GELU(x));
  }

  /**
   * Runtime quantized matmul against GGML-packed weights: dequantizes the packed
   * weight on the fly (fp32 accumulation) without materializing a dense weight.
   *
   * @param activations Activations [M, K] or [B, S, K] (FLOAT32, HALF, BFLOAT16 or DOUBLE) (NUMERIC type)
   * @param packedWeights Packed GGML quantized weight bytes (INT8, rank 1) for a logical [N, K] weight (NUMERIC type)
   * @param quantType GGML quantization type: 4=Q8_0, 8=Q4_K, 10=Q6_K
   * @param n Number of weight rows (output columns)
   * @param k Inner dimension (must be divisible by the quant block size)
   * @param outputDtype Output dtype: 0=FLOAT32, 1=HALF, 2=BFLOAT16, 3=DOUBLE
   * @return output out = activations @ dequant(weight)^T, [M, N] or [B, S, N] (NUMERIC type)
   */
  public INDArray ggmlQMatMul(INDArray activations, INDArray packedWeights, int quantType, long n,
      long k, int outputDtype) {
    NDValidation.validateNumerical("ggmlQMatMul", "activations", activations);
    NDValidation.validateNumerical("ggmlQMatMul", "packedWeights", packedWeights);
    INDArray[] __tmp = Nd4j.exec(new GgmlQMatMul(activations, packedWeights, quantType, n, k, outputDtype));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused QLoRA op: runtime quantized base matmul (frozen GGML-packed weight) plus a
   * trainable low-rank LoRA residual, computed in a single op.
   *
   * @param activations Activations [M, K] or [B, S, K] (FLOAT32, HALF, BFLOAT16 or DOUBLE); the LoRA delta is stored in this dtype (NUMERIC type)
   * @param packedWeights Packed GGML quantized weight bytes (INT8) for a logical [N, K] weight (NUMERIC type)
   * @param loraA LoRA down-projection [rank, K] (NUMERIC type)
   * @param loraB LoRA up-projection [N, rank] (NUMERIC type)
   * @param scaling LoRA scaling factor
   * @param quantType GGML quantization type: 4=Q8_0, 8=Q4_K, 10=Q6_K
   * @param n Number of weight rows (output columns)
   * @param k Inner dimension
   * @param outputDtype Output dtype: 0=FLOAT32, 1=HALF, 2=BFLOAT16, 3=DOUBLE
   * @return output ggml_qmatmul(activations, weight) + scaling * (activations @ loraA^T) @ loraB^T (NUMERIC type)
   */
  public INDArray ggmlQMatMulLora(INDArray activations, INDArray packedWeights, INDArray loraA,
      INDArray loraB, double scaling, int quantType, long n, long k, int outputDtype) {
    NDValidation.validateNumerical("ggmlQMatMulLora", "activations", activations);
    NDValidation.validateNumerical("ggmlQMatMulLora", "packedWeights", packedWeights);
    NDValidation.validateNumerical("ggmlQMatMulLora", "loraA", loraA);
    NDValidation.validateNumerical("ggmlQMatMulLora", "loraB", loraB);
    INDArray[] __tmp = Nd4j.exec(new GgmlQMatMulLora(activations, packedWeights, loraA, loraB, scaling, quantType, n, k, outputDtype));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * GPU-accelerated top-K sampling for autoregressive text generation.
   *
   * @param logits Logit scores (NUMERIC type)
   * @param k Number of top candidates
   * @param temperature Sampling temperature
   * @return output Sampled token indices (NUMERIC type)
   */
  public INDArray gpuTopKSample(INDArray logits, int k, double temperature) {
    NDValidation.validateNumerical("gpuTopKSample", "logits", logits);
    INDArray[] __tmp = Nd4j.exec(new GpuTopKSample(logits, k, temperature));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * GPU-accelerated nucleus (top-P) sampling for autoregressive text generation.
   *
   * @param logits Logit scores (NUMERIC type)
   * @param p Cumulative probability threshold (nucleus)
   * @param temperature Sampling temperature
   * @return output Sampled token indices (NUMERIC type)
   */
  public INDArray gpuTopPSample(INDArray logits, double p, double temperature) {
    NDValidation.validateNumerical("gpuTopPSample", "logits", logits);
    INDArray[] __tmp = Nd4j.exec(new GpuTopPSample(logits, p, temperature));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Grouped Query Attention (GQA) - Efficient attention with shared KV heads.
   *
   * Multiple query heads share the same key-value heads, reducing memory and
   * computation while maintaining model quality. Used in LLaMA 2, Mistral, etc.
   *
   * numHeads must be divisible by numKvHeads. Each KV head is repeated
   * (numHeads / numKvHeads) times to match query heads.
   *
   * Special cases:
   * - numKvHeads == numHeads: Standard Multi-Head Attention (MHA)
   * - numKvHeads == 1: Multi-Query Attention (MQA)
   *
   * See "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
   *
   * @param query Query tensor. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param key Key tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param value Value tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param scale Scaling factor. 0 = auto (1/sqrt(headDim))
   * @param isCausal Whether to apply causal masking
   * @param numHeads Number of query attention heads
   * @param numKvHeads Number of KV heads (must divide numHeads evenly)
   * @return output Attention output. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray groupedQueryAttention(INDArray query, INDArray key, INDArray value, double scale,
      boolean isCausal, int numHeads, int numKvHeads) {
    NDValidation.validateNumerical("groupedQueryAttention", "query", query);
    NDValidation.validateNumerical("groupedQueryAttention", "key", key);
    NDValidation.validateNumerical("groupedQueryAttention", "value", value);
    INDArray[] __tmp = Nd4j.exec(new GroupedQueryAttention(query, key, value, scale, isCausal, numHeads, numKvHeads));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise hard sigmoid function:
   * out[i] = 0 if in[i] &lt;= -2.5
   * out[i] = 0.2*in[i]+0.5 if -2.5 &lt; in[i] &lt; 2.5
   * out[i] = 1 if in[i] &gt;= 2.5
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray hardSigmoid(INDArray x) {
    NDValidation.validateNumerical("hardSigmoid", "x", x);
    return Nd4j.exec(new HardSigmoid(x));
  }

  /**
   * Hard sigmoid backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray hardSigmoidBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("hardSigmoidBp", "x", x);
    NDValidation.validateNumerical("hardSigmoidBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new HardSigmoidBp(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise hard tanh function:
   * out[i] = -1 if in[i] &lt;= -1
   * out[i] = in[i] if -1 &lt; in[i] &lt; 1
   * out[i] = 1 if in[i] &gt;= 1
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray hardTanh(INDArray x) {
    NDValidation.validateNumerical("hardTanh", "x", x);
    return Nd4j.exec(new HardTanh(x));
  }

  /**
   * Hard tanh backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray hardTanhBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("hardTanhBp", "x", x);
    NDValidation.validateNumerical("hardTanhBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new HardTanhBp(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Derivative (dOut/dIn) of the element-wise hard Tanh function - hardTanh(INDArray)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray hardTanhDerivative(INDArray x) {
    NDValidation.validateNumerical("hardTanhDerivative", "x", x);
    return Nd4j.exec(new HardTanhDerivative(x));
  }

  /**
   * Dequantizes quantized KV cache tensors back to floating point.
   *
   * @param input Quantized key or value tensor, rows of the format's code bytes (rowLen for INT8/FP8, the compact ceil(rowLen / 2) packed bytes for INT4) (NUMERIC type)
   * @param scale Quantization scales, one per row (NUMERIC type)
   * @param quantType Quantization type (0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4)
   * @return output Dequantized tensor [..., rowLen] (NUMERIC type)
   */
  public INDArray kvCacheDequantize(INDArray input, INDArray scale, int quantType) {
    NDValidation.validateNumerical("kvCacheDequantize", "input", input);
    NDValidation.validateNumerical("kvCacheDequantize", "scale", scale);
    INDArray[] __tmp = Nd4j.exec(new KVCacheDequantize(input, scale, quantType, 0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Dequantizes quantized KV cache tensors back to floating point.
   *
   * @param input Quantized key or value tensor, rows of the format's code bytes (rowLen for INT8/FP8, the compact ceil(rowLen / 2) packed bytes for INT4) (NUMERIC type)
   * @param scale Quantization scales, one per row (NUMERIC type)
   * @param quantType Quantization type (0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4)
   * @param rowLen Elements per output row. Required (greater than 0) for INT4, whose ceil(rowLen / 2) packed bytes hold both 2k - 1 and 2k elements; 0 means the quantized row width, which INT8/FP8 rows state (one code per element)
   * @return output Dequantized tensor [..., rowLen] (NUMERIC type)
   */
  public INDArray kvCacheDequantize(INDArray input, INDArray scale, int quantType, long rowLen) {
    NDValidation.validateNumerical("kvCacheDequantize", "input", input);
    NDValidation.validateNumerical("kvCacheDequantize", "scale", scale);
    INDArray[] __tmp = Nd4j.exec(new KVCacheDequantize(input, scale, quantType, rowLen));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Quantizes KV cache tensors for memory-efficient inference. The quantized tensor is the input shape
   * with the last dimension replaced by the row's code bytes (rowLen for INT8/FP8, ceil(rowLen / 2) for
   * INT4), plus 4 for the float32 scale when inlineScale is set.
   *
   * @param input Key or value tensor to quantize (NUMERIC type)
   * @param quantType Quantization type
   * @param inlineScale Row-inline layout: each output row holds its code bytes (rowLen for INT8/FP8, the compact ceil(rowLen / 2) packed bytes for INT4) followed by its float32 scale
   * @return output Quantized tensor (NUMERIC type)
   */
  public INDArray kvCacheQuantize(INDArray input, int quantType, boolean inlineScale) {
    NDValidation.validateNumerical("kvCacheQuantize", "input", input);
    INDArray[] __tmp = Nd4j.exec(new KVCacheQuantize(input, quantType, inlineScale));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * KV Cache Update - Updates key-value cache for autoregressive generation.
   *
   * During LLM inference, past key-value pairs are cached to avoid redundant
   * computation during token-by-token generation. This operation efficiently
   * inserts new keys/values at the specified position.
   *
   * Usage pattern:
   * 1. Initialize cache with zeros: [batch, maxSeqLen, numKvHeads, headDim]
   * 2. For each new token, compute new K/V and update cache
   * 3. Use full cached K/V for attention computation
   *
   * Returns updated keyCache and valueCache tensors.
   *
   * @param keyCache Existing key cache. Shape: [batch, maxSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param valueCache Existing value cache. Shape: [batch, maxSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param newKeys New keys to insert. Shape: [batch, newSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param newValues New values to insert. Shape: [batch, newSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param startPosition Position in cache where new keys/values should be inserted
   * @return updatedKeyCache Updated key cache (NUMERIC type)
   * @return updatedValueCache Updated value cache (NUMERIC type)
   */
  public INDArray[] kvCacheUpdate(INDArray keyCache, INDArray valueCache, INDArray newKeys,
      INDArray newValues, int startPosition) {
    NDValidation.validateNumerical("kvCacheUpdate", "keyCache", keyCache);
    NDValidation.validateNumerical("kvCacheUpdate", "valueCache", valueCache);
    NDValidation.validateNumerical("kvCacheUpdate", "newKeys", newKeys);
    NDValidation.validateNumerical("kvCacheUpdate", "newValues", newValues);
    return Nd4j.exec(new KVCacheUpdate(keyCache, valueCache, newKeys, newValues, startPosition));
  }

  /**
   * Batch KV cache scatter update for LLM autoregressive decoding.
   *
   * Copies a single time-step slice from each present KV tensor into the
   * corresponding static KV buffer at a given cache position. Replaces N
   * individual Java view+assign calls with a single native kernel launch.
   *
   * The present tensor has shape [batch, heads, seqLen, dim] where the new
   * token's KV entry is at the last sequence position. This entry is extracted
   * and written into the static buffer at cachePos.
   *
   * For multiple pairs, inputs are ordered as:
   * [present_0, ..., present_{N-1}, static_0, ..., static_{N-1}]
   *
   * @param present Present KV tensor from decoder output. Shape: [batch, heads, seqLen, dim] (NUMERIC type)
   * @param staticBuffer Static KV cache buffer. Shape: [batch, heads, maxKvLen, dim]. Updated in-place. (NUMERIC type)
   * @param cachePos Position in static buffer to write the new entry
   * @return output The updated static buffer: same shape and type as staticBuffer (in-place) (NUMERIC type)
   */
  public INDArray kvScatter(INDArray present, INDArray staticBuffer, long cachePos) {
    NDValidation.validateNumerical("kvScatter", "present", present);
    NDValidation.validateNumerical("kvScatter", "staticBuffer", staticBuffer);
    INDArray[] __tmp = Nd4j.exec(new KvScatter(present, staticBuffer, cachePos, 1));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Batch KV cache scatter update for LLM autoregressive decoding.
   *
   * Copies a single time-step slice from each present KV tensor into the
   * corresponding static KV buffer at a given cache position. Replaces N
   * individual Java view+assign calls with a single native kernel launch.
   *
   * The present tensor has shape [batch, heads, seqLen, dim] where the new
   * token's KV entry is at the last sequence position. This entry is extracted
   * and written into the static buffer at cachePos.
   *
   * For multiple pairs, inputs are ordered as:
   * [present_0, ..., present_{N-1}, static_0, ..., static_{N-1}]
   *
   * @param present Present KV tensor from decoder output. Shape: [batch, heads, seqLen, dim] (NUMERIC type)
   * @param staticBuffer Static KV cache buffer. Shape: [batch, heads, maxKvLen, dim]. Updated in-place. (NUMERIC type)
   * @param cachePos Position in static buffer to write the new entry
   * @param numPairs Number of present/static KV pairs. When &gt; 1, inputs are [present_0..N-1, static_0..N-1]
   * @return output The updated static buffer: same shape and type as staticBuffer (in-place) (NUMERIC type)
   */
  public INDArray kvScatter(INDArray present, INDArray staticBuffer, long cachePos, int numPairs) {
    NDValidation.validateNumerical("kvScatter", "present", present);
    NDValidation.validateNumerical("kvScatter", "staticBuffer", staticBuffer);
    INDArray[] __tmp = Nd4j.exec(new KvScatter(present, staticBuffer, cachePos, numPairs));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * L2 normalization along the last dimension (native op l2_normalize):
   *
   * output = input / sqrt(sum(input^2, axis=-1) + eps)
   *
   * @param input Input variable, {@code rank >= 1} (NUMERIC type)
   * @param eps Added to the sum of squares before the square root
   * @return output Input scaled to unit L2 norm along the last dimension (NUMERIC type)
   */
  public INDArray l2Normalize(INDArray input, double eps) {
    NDValidation.validateNumerical("l2Normalize", "input", input);
    INDArray[] __tmp = Nd4j.exec(new L2Normalize(input, eps));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * L2 normalization along the last dimension (native op l2_normalize):
   *
   * output = input / sqrt(sum(input^2, axis=-1) + eps)
   *
   * @param input Input variable, {@code rank >= 1} (NUMERIC type)
   * @return output Input scaled to unit L2 norm along the last dimension (NUMERIC type)
   */
  public INDArray l2Normalize(INDArray input) {
    NDValidation.validateNumerical("l2Normalize", "input", input);
    INDArray[] __tmp = Nd4j.exec(new L2Normalize(input, 1.0E-12));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Apply Layer Normalization
   *
   * y = gain * standardize(x) + bias
   *
   * @param input Input variable (NUMERIC type)
   * @param gain Gain (NUMERIC type)
   * @param bias Bias (NUMERIC type)
   * @param channelsFirst For 2D input - unused. True for NCHW (minibatch, channels, height, width), false for NHWC data
   * @param dimensions Dimensions to perform layer norm over - dimension=1 for 2d/MLP data, dimension=1,2,3 for CNNs (Size: AtLeast(min=1))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray layerNorm(INDArray input, INDArray gain, INDArray bias, boolean channelsFirst,
      long... dimensions) {
    NDValidation.validateNumerical("layerNorm", "input", input);
    NDValidation.validateNumerical("layerNorm", "gain", gain);
    if (bias != null) {
      NDValidation.validateNumerical("layerNorm", "bias", bias);
    }
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    INDArray[] __tmp = Nd4j.exec(new LayerNorm(input, gain, bias, channelsFirst, dimensions));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Apply Layer Normalization
   *
   * y = gain * standardize(x) + bias
   *
   * @param input Input variable (NUMERIC type)
   * @param gain Gain (NUMERIC type)
   * @param channelsFirst For 2D input - unused. True for NCHW (minibatch, channels, height, width), false for NHWC data
   * @param dimensions Dimensions to perform layer norm over - dimension=1 for 2d/MLP data, dimension=1,2,3 for CNNs (Size: AtLeast(min=1))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray layerNorm(INDArray input, INDArray gain, boolean channelsFirst,
      long... dimensions) {
    NDValidation.validateNumerical("layerNorm", "input", input);
    NDValidation.validateNumerical("layerNorm", "gain", gain);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    INDArray[] __tmp = Nd4j.exec(new LayerNorm(input, gain, null, channelsFirst, dimensions));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise leaky ReLU function:
   * out = x if x &gt;= 0.0
   * out = alpha * x if x &lt; 0.0
   * Alpha value is most commonly set to 0.01
   *
   * @param x Input variable (NUMERIC type)
   * @param alpha Cutoff - commonly 0.01
   * @return output Output variable (NUMERIC type)
   */
  public INDArray leakyRelu(INDArray x, double alpha) {
    NDValidation.validateNumerical("leakyRelu", "x", x);
    return Nd4j.exec(new LeakyReLU(x, alpha));
  }

  /**
   * Leaky ReLU backward pass: dOut/dIn given input, gradient at output and alpha. Distinct
   * from leakyReluDerivative, which takes only the input (local derivative, no gradient).
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @param alpha Cutoff - commonly 0.01
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray leakyReluBp(INDArray x, INDArray gradient, double alpha) {
    NDValidation.validateNumerical("leakyReluBp", "x", x);
    NDValidation.validateNumerical("leakyReluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new LeakyReLUBp(x, gradient, alpha));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Leaky ReLU backward pass: dOut/dIn given input, gradient at output and alpha. Distinct
   * from leakyReluDerivative, which takes only the input (local derivative, no gradient).
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray leakyReluBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("leakyReluBp", "x", x);
    NDValidation.validateNumerical("leakyReluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new LeakyReLUBp(x, gradient, 0.01));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Leaky ReLU derivative: dOut/dIn given input.
   *
   * @param x Input variable (NUMERIC type)
   * @param alpha Cutoff - commonly 0.01
   * @return output Output variable (NUMERIC type)
   */
  public INDArray leakyReluDerivative(INDArray x, double alpha) {
    NDValidation.validateNumerical("leakyReluDerivative", "x", x);
    return Nd4j.exec(new LeakyReLUDerivative(x, alpha));
  }

  /**
   * Whole-array sort, in native key order.
   *
   * @param input Array to sort (NUMERIC type)
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public INDArray legacySort(INDArray input) {
    NDValidation.validateNumerical("legacySort", "input", input);
    INDArray[] __tmp = Nd4j.exec(new LegacySort(input, false));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Whole-array sort, in native key order.
   *
   * @param input Array to sort (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public INDArray legacySort(INDArray input, boolean descending) {
    NDValidation.validateNumerical("legacySort", "input", input);
    INDArray[] __tmp = Nd4j.exec(new LegacySort(input, descending));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Whole-array key/value pair sort, ordered by the keys array.
   *
   * @param keys Keys - drives the sort order (NUMERIC type)
   * @param values Values - carried along, reordered to match keys (NUMERIC type)
   * @return keysOut Keys, sorted (NUMERIC type)
   * @return valuesOut Values, reordered to match sorted keys (NUMERIC type)
   */
  public INDArray[] legacySortByKey(INDArray keys, INDArray values) {
    NDValidation.validateNumerical("legacySortByKey", "keys", keys);
    NDValidation.validateNumerical("legacySortByKey", "values", values);
    return Nd4j.exec(new LegacySortByKey(keys, values, false));
  }

  /**
   * Whole-array key/value pair sort, ordered by the keys array.
   *
   * @param keys Keys - drives the sort order (NUMERIC type)
   * @param values Values - carried along, reordered to match keys (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @return keysOut Keys, sorted (NUMERIC type)
   * @return valuesOut Values, reordered to match sorted keys (NUMERIC type)
   */
  public INDArray[] legacySortByKey(INDArray keys, INDArray values, boolean descending) {
    NDValidation.validateNumerical("legacySortByKey", "keys", keys);
    NDValidation.validateNumerical("legacySortByKey", "values", values);
    return Nd4j.exec(new LegacySortByKey(keys, values, descending));
  }

  /**
   * Whole-array key/value pair sort, ordered by the values array.
   *
   * @param keys Keys - carried along, reordered to match sorted values (NUMERIC type)
   * @param values Values - drives the sort order (NUMERIC type)
   * @return keysOut Keys, reordered to match sorted values (NUMERIC type)
   * @return valuesOut Values, sorted (NUMERIC type)
   */
  public INDArray[] legacySortByValue(INDArray keys, INDArray values) {
    NDValidation.validateNumerical("legacySortByValue", "keys", keys);
    NDValidation.validateNumerical("legacySortByValue", "values", values);
    return Nd4j.exec(new LegacySortByValue(keys, values, false));
  }

  /**
   * Whole-array key/value pair sort, ordered by the values array.
   *
   * @param keys Keys - carried along, reordered to match sorted values (NUMERIC type)
   * @param values Values - drives the sort order (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @return keysOut Keys, reordered to match sorted values (NUMERIC type)
   * @return valuesOut Values, sorted (NUMERIC type)
   */
  public INDArray[] legacySortByValue(INDArray keys, INDArray values, boolean descending) {
    NDValidation.validateNumerical("legacySortByValue", "keys", keys);
    NDValidation.validateNumerical("legacySortByValue", "values", values);
    return Nd4j.exec(new LegacySortByValue(keys, values, descending));
  }

  /**
   * Per-TAD sort along the given dimensions, in native key order.
   *
   * @param input Array to sort (NUMERIC type)
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public INDArray legacySortTad(INDArray input, long... dimensions) {
    NDValidation.validateNumerical("legacySortTad", "input", input);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    INDArray[] __tmp = Nd4j.exec(new LegacySortTad(input, false, dimensions));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Per-TAD sort along the given dimensions, in native key order.
   *
   * @param input Array to sort (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public INDArray legacySortTad(INDArray input, boolean descending, long... dimensions) {
    NDValidation.validateNumerical("legacySortTad", "input", input);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    INDArray[] __tmp = Nd4j.exec(new LegacySortTad(input, descending, dimensions));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Per-TAD key/value pair sort along the given dimensions, ordered by the keys array.
   *
   * @param keys Keys - drives the sort order (NUMERIC type)
   * @param values Values - carried along, reordered to match keys (NUMERIC type)
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return keysOut Keys, sorted (NUMERIC type)
   * @return valuesOut Values, reordered to match sorted keys (NUMERIC type)
   */
  public INDArray[] legacySortTadByKey(INDArray keys, INDArray values, long... dimensions) {
    NDValidation.validateNumerical("legacySortTadByKey", "keys", keys);
    NDValidation.validateNumerical("legacySortTadByKey", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return Nd4j.exec(new LegacySortTadByKey(keys, values, false, dimensions));
  }

  /**
   * Per-TAD key/value pair sort along the given dimensions, ordered by the keys array.
   *
   * @param keys Keys - drives the sort order (NUMERIC type)
   * @param values Values - carried along, reordered to match keys (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return keysOut Keys, sorted (NUMERIC type)
   * @return valuesOut Values, reordered to match sorted keys (NUMERIC type)
   */
  public INDArray[] legacySortTadByKey(INDArray keys, INDArray values, boolean descending,
      long... dimensions) {
    NDValidation.validateNumerical("legacySortTadByKey", "keys", keys);
    NDValidation.validateNumerical("legacySortTadByKey", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return Nd4j.exec(new LegacySortTadByKey(keys, values, descending, dimensions));
  }

  /**
   * Per-TAD key/value pair sort along the given dimensions, ordered by the values array.
   *
   * @param keys Keys - carried along, reordered to match sorted values (NUMERIC type)
   * @param values Values - drives the sort order (NUMERIC type)
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return keysOut Keys, reordered to match sorted values (NUMERIC type)
   * @return valuesOut Values, sorted (NUMERIC type)
   */
  public INDArray[] legacySortTadByValue(INDArray keys, INDArray values, long... dimensions) {
    NDValidation.validateNumerical("legacySortTadByValue", "keys", keys);
    NDValidation.validateNumerical("legacySortTadByValue", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return Nd4j.exec(new LegacySortTadByValue(keys, values, false, dimensions));
  }

  /**
   * Per-TAD key/value pair sort along the given dimensions, ordered by the values array.
   *
   * @param keys Keys - carried along, reordered to match sorted values (NUMERIC type)
   * @param values Values - drives the sort order (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return keysOut Keys, reordered to match sorted values (NUMERIC type)
   * @return valuesOut Values, sorted (NUMERIC type)
   */
  public INDArray[] legacySortTadByValue(INDArray keys, INDArray values, boolean descending,
      long... dimensions) {
    NDValidation.validateNumerical("legacySortTadByValue", "keys", keys);
    NDValidation.validateNumerical("legacySortTadByValue", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return Nd4j.exec(new LegacySortTadByValue(keys, values, descending, dimensions));
  }

  /**
   * Lightning Attention — O(N) linear attention with per-head exponential decay
   * via intra/inter-chunk decomposition.
   *
   * Based on Lightning Attention-2 (https://arxiv.org/abs/2405.17381).
   *
   * The algorithm decomposes each chunk into:
   *   Inter-chunk: O_inter = Q_i @ S_{i-1}
   *   Intra-chunk: A = tril(Q_i @ K_i^T) * decay_mask; O_intra = A @ V_i
   *   State update: S_i = decay^C * S_{i-1} + K_i^T @ V_i
   *   Combined:     O_i = O_inter + O_intra
   *
   * State shape: [batch, numHeads, headDim, headDim].
   *
   * @param query Query tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param key Key tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param value Value tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param decayRates Per-head scalar decay rate [numHeads] float32 (NUMERIC type)
   * @param state Recurrent state [batch, numHeads, headDim, headDim] (in-place update) (NUMERIC type)
   * @param isCausal Whether to apply causal masking (0=no, 1=yes)
   * @return output Attention output [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray lightningAttention(INDArray query, INDArray key, INDArray value,
      INDArray decayRates, INDArray state, int isCausal) {
    NDValidation.validateNumerical("lightningAttention", "query", query);
    NDValidation.validateNumerical("lightningAttention", "key", key);
    NDValidation.validateNumerical("lightningAttention", "value", value);
    NDValidation.validateNumerical("lightningAttention", "decayRates", decayRates);
    NDValidation.validateNumerical("lightningAttention", "state", state);
    INDArray[] __tmp = Nd4j.exec(new LightningAttention(query, key, value, decayRates, state, isCausal));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Lightning Attention — O(N) linear attention with per-head exponential decay
   * via intra/inter-chunk decomposition.
   *
   * Based on Lightning Attention-2 (https://arxiv.org/abs/2405.17381).
   *
   * The algorithm decomposes each chunk into:
   *   Inter-chunk: O_inter = Q_i @ S_{i-1}
   *   Intra-chunk: A = tril(Q_i @ K_i^T) * decay_mask; O_intra = A @ V_i
   *   State update: S_i = decay^C * S_{i-1} + K_i^T @ V_i
   *   Combined:     O_i = O_inter + O_intra
   *
   * State shape: [batch, numHeads, headDim, headDim].
   *
   * @param query Query tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param key Key tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param value Value tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param decayRates Per-head scalar decay rate [numHeads] float32 (NUMERIC type)
   * @param state Recurrent state [batch, numHeads, headDim, headDim] (in-place update) (NUMERIC type)
   * @return output Attention output [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray lightningAttention(INDArray query, INDArray key, INDArray value,
      INDArray decayRates, INDArray state) {
    NDValidation.validateNumerical("lightningAttention", "query", query);
    NDValidation.validateNumerical("lightningAttention", "key", key);
    NDValidation.validateNumerical("lightningAttention", "value", value);
    NDValidation.validateNumerical("lightningAttention", "decayRates", decayRates);
    NDValidation.validateNumerical("lightningAttention", "state", state);
    INDArray[] __tmp = Nd4j.exec(new LightningAttention(query, key, value, decayRates, state, 1));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Linear layer operation: out = mmul(in,w) + bias
   * Note that bias array is optional
   *
   * @param input Input data (NUMERIC type)
   * @param weights Weights variable, shape [nIn, nOut] (NUMERIC type)
   * @param bias Optional bias variable (may be null) (NUMERIC type)
   * @param transposeA Whether to transpose input or not
   * @param transposeB Whether to transpose second input or not
   * @param transposeC Whether to transpose result or not
   * @return output Output variable (NUMERIC type)
   */
  public INDArray linear(INDArray input, INDArray weights, INDArray bias, boolean transposeA,
      boolean transposeB, boolean transposeC) {
    NDValidation.validateNumerical("linear", "input", input);
    NDValidation.validateNumerical("linear", "weights", weights);
    NDValidation.validateNumerical("linear", "bias", bias);
    INDArray[] __tmp = Nd4j.exec(new XwPlusB(input, weights, bias, transposeA, transposeB, transposeC));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Linear layer operation: out = mmul(in,w) + bias
   * Note that bias array is optional
   *
   * @param input Input data (NUMERIC type)
   * @param weights Weights variable, shape [nIn, nOut] (NUMERIC type)
   * @param bias Optional bias variable (may be null) (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray linear(INDArray input, INDArray weights, INDArray bias) {
    NDValidation.validateNumerical("linear", "input", input);
    NDValidation.validateNumerical("linear", "weights", weights);
    NDValidation.validateNumerical("linear", "bias", bias);
    INDArray[] __tmp = Nd4j.exec(new XwPlusB(input, weights, bias, false, false, false));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Linear Attention Decode — single-token decode step for linear attention.
   *
   * Implements the recurrent form of linear attention:
   *   state_new = exp(-decay[h]) * state_old + k (x) v   (rank-1 outer-product update)
   *   output    = q @ state_new                            (matrix-vector product)
   *
   * State is always stored and computed as float32 regardless of input dtype.
   * State shape: [batch, numHeads, headDimV, headDimK].
   *
   * @param query Query tensor [batch, 1, numHeads, headDimK] (NUMERIC type)
   * @param key Key tensor [batch, 1, numHeads, headDimK] (NUMERIC type)
   * @param value Value tensor [batch, 1, numHeads, headDimV] (NUMERIC type)
   * @param decayRates Per-head log-decay magnitude [numHeads] float32 (NUMERIC type)
   * @param state Recurrent state [batch, numHeads, headDimV, headDimK] float32 (in-place update) (NUMERIC type)
   * @return output Decode output [batch, 1, numHeads, headDimV] (NUMERIC type)
   */
  public INDArray linearAttentionDecode(INDArray query, INDArray key, INDArray value,
      INDArray decayRates, INDArray state) {
    NDValidation.validateNumerical("linearAttentionDecode", "query", query);
    NDValidation.validateNumerical("linearAttentionDecode", "key", key);
    NDValidation.validateNumerical("linearAttentionDecode", "value", value);
    NDValidation.validateNumerical("linearAttentionDecode", "decayRates", decayRates);
    NDValidation.validateNumerical("linearAttentionDecode", "state", state);
    INDArray[] __tmp = Nd4j.exec(new LinearAttentionDecode(query, key, value, decayRates, state));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Raw copy of the input's whole backing buffer, from offset 0, into an output of the given shape.
   * The copy covers min(input bytes, output bytes) and does not follow view strides.
   *
   * @param input Source tensor (NUMERIC type)
   * @param shape 1-D shape of the output (INT type)
   * @return output Output of the given shape, in the input's type (NUMERIC type)
   */
  public INDArray linearCopy(INDArray input, INDArray shape) {
    NDValidation.validateNumerical("linearCopy", "input", input);
    NDValidation.validateInteger("linearCopy", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new LinearCopy(input, shape));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise sigmoid function: out[i] = log(sigmoid(in[i]))
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray logSigmoid(INDArray x) {
    NDValidation.validateNumerical("logSigmoid", "x", x);
    return Nd4j.exec(new LogSigmoid(x));
  }

  /**
   * Log softmax activation
   *
   * @param x  (NUMERIC type)
   * @return output  (NUMERIC type)
   */
  public INDArray logSoftmax(INDArray x) {
    NDValidation.validateNumerical("logSoftmax", "x", x);
    INDArray[] __tmp = Nd4j.exec(new LogSoftMax(x));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Log softmax activation
   *
   * @param x Input (NUMERIC type)
   * @param dimension Dimension along which to apply log softmax
   * @return output Output - log(softmax(input)) (NUMERIC type)
   */
  public INDArray logSoftmax(INDArray x, int dimension) {
    NDValidation.validateNumerical("logSoftmax", "x", x);
    INDArray[] __tmp = Nd4j.exec(new LogSoftMax(x, dimension));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Low-Rank Hadamard Product (LoHa) fused matrix multiplication.
   * Uses Hadamard product of two low-rank matrices as the adapter.
   *
   * @param input Input [batch, in_features] (NUMERIC type)
   * @param weight Base weight [out_features, in_features] (NUMERIC type)
   * @param lohaA1 First Hadamard factor A [dim, in_features] (NUMERIC type)
   * @param lohaB1 First Hadamard factor B [out_features, dim] (NUMERIC type)
   * @param lohaA2 Second Hadamard factor A [dim, in_features] (NUMERIC type)
   * @param lohaB2 Second Hadamard factor B [out_features, dim] (NUMERIC type)
   * @param scaling Scaling factor (default 1.0)
   * @param transposeWeight Whether to transpose weight (default true)
   * @return output LoHa result (NUMERIC type)
   */
  public INDArray lohaMatMul(INDArray input, INDArray weight, INDArray lohaA1, INDArray lohaB1,
      INDArray lohaA2, INDArray lohaB2, double scaling, boolean transposeWeight) {
    NDValidation.validateNumerical("lohaMatMul", "input", input);
    NDValidation.validateNumerical("lohaMatMul", "weight", weight);
    NDValidation.validateNumerical("lohaMatMul", "lohaA1", lohaA1);
    NDValidation.validateNumerical("lohaMatMul", "lohaB1", lohaB1);
    NDValidation.validateNumerical("lohaMatMul", "lohaA2", lohaA2);
    NDValidation.validateNumerical("lohaMatMul", "lohaB2", lohaB2);
    INDArray[] __tmp = Nd4j.exec(new LohaMatMul(input, weight, lohaA1, lohaB1, lohaA2, lohaB2, scaling, transposeWeight));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Low-Rank Kronecker Product (LoKr) fused matrix multiplication.
   * Uses Kronecker product of matrices as the adapter.
   *
   * @param input Input [batch, in_features] (NUMERIC type)
   * @param weight Base weight [out_features, in_features] (NUMERIC type)
   * @param lokrC Kronecker factor C [f1, f2] (NUMERIC type)
   * @param lokrA Kronecker factor A [dim, d2] (NUMERIC type)
   * @param lokrB Kronecker factor B [d1, dim] (NUMERIC type)
   * @param factor1 First Kronecker factor dimension
   * @param factor2 Second Kronecker factor dimension
   * @param scaling Scaling factor (default 1.0)
   * @param transposeWeight Whether to transpose weight (default true)
   * @return output LoKr result (NUMERIC type)
   */
  public INDArray lokrMatMul(INDArray input, INDArray weight, INDArray lokrC, INDArray lokrA,
      INDArray lokrB, int factor1, int factor2, double scaling, boolean transposeWeight) {
    NDValidation.validateNumerical("lokrMatMul", "input", input);
    NDValidation.validateNumerical("lokrMatMul", "weight", weight);
    NDValidation.validateNumerical("lokrMatMul", "lokrC", lokrC);
    NDValidation.validateNumerical("lokrMatMul", "lokrA", lokrA);
    NDValidation.validateNumerical("lokrMatMul", "lokrB", lokrB);
    INDArray[] __tmp = Nd4j.exec(new LokrMatMul(input, weight, lokrC, lokrA, lokrB, factor1, factor2, scaling, transposeWeight));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Low-Rank Adaptation (LoRA) fused matrix multiplication.
   * Computes base weight matmul + low-rank adapter in a single operation.
   *
   * @param input Input [batch, in_features] (NUMERIC type)
   * @param weight Base weight [out_features, in_features] (NUMERIC type)
   * @param loraA LoRA down-projection [r, in_features] (NUMERIC type)
   * @param loraB LoRA up-projection [out_features, r] (NUMERIC type)
   * @param scaling LoRA scaling factor (default 1.0)
   * @param transposeWeight Whether to transpose weight (default true)
   * @return output Result: input @ weight^T + scaling * input @ loraA^T @ loraB^T (NUMERIC type)
   */
  public INDArray loraMatMul(INDArray input, INDArray weight, INDArray loraA, INDArray loraB,
      double scaling, boolean transposeWeight) {
    NDValidation.validateNumerical("loraMatMul", "input", input);
    NDValidation.validateNumerical("loraMatMul", "weight", weight);
    NDValidation.validateNumerical("loraMatMul", "loraA", loraA);
    NDValidation.validateNumerical("loraMatMul", "loraB", loraB);
    INDArray[] __tmp = Nd4j.exec(new LoraMatMul(input, weight, loraA, loraB, scaling, transposeWeight));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Mamba-2 State Space Model (SSD) - head-structured recurrence.
   *
   * Implements the Mamba-2 SSD recurrence with scalar per-head decay:
   *   h_t = exp(A * dt) * h_{t-1} + (B * dt) outer x_t
   *   y_t = C * h_t + D * x_t
   *
   * Unlike Mamba-1 (selective_scan) which uses per-element diagonal state,
   * Mamba-2 uses head-structured state for improved hardware utilization.
   *
   * See "Transformers are SSMs: Generalized Models and Efficient Algorithms Through
   * Structured State Space Duality" (https://arxiv.org/abs/2405.21060)
   *
   * @param x Input tensor [batch, seqLen, D] where D = numHeads * headDim (NUMERIC type)
   * @param A Per-head scalar decay in log-space [numHeads] (NUMERIC type)
   * @param B Input-dependent state expansion [batch, seqLen, stateDim] (NUMERIC type)
   * @param C Input-dependent state contraction [batch, seqLen, stateDim] (NUMERIC type)
   * @param dt Discretization timestep (post-softplus) [batch, seqLen, numHeads] (NUMERIC type)
   * @param numHeads Number of SSM heads (H)
   * @param headDim Dimension per head (P = D/H)
   * @param stateDim State dimension (N)
   * @return output SSM output [batch, seqLen, D] (NUMERIC type)
   * @return stateOut Final recurrent state [batch, numHeads, stateDim, headDim] (NUMERIC type)
   */
  public INDArray[] mamba2Ssm(INDArray x, INDArray A, INDArray B, INDArray C, INDArray dt,
      int numHeads, int headDim, int stateDim) {
    NDValidation.validateNumerical("mamba2Ssm", "x", x);
    NDValidation.validateNumerical("mamba2Ssm", "A", A);
    NDValidation.validateNumerical("mamba2Ssm", "B", B);
    NDValidation.validateNumerical("mamba2Ssm", "C", C);
    NDValidation.validateNumerical("mamba2Ssm", "dt", dt);
    return Nd4j.exec(new Mamba2SSM(x, A, B, C, dt, numHeads, headDim, stateDim));
  }

  /**
   * INT4 matrix multiplication with row-major nibble-packed weights (the marlinGemm helper's
   * implemented contract). Each group of groupSize input channels dequantizes by its
   * per-output-channel scale, the zero point being the middle of the code range, 8:
   * W[k, n] = (code(k, n) - 8) * scales[k / groupSize, n]. On CUDA the GEMM accumulates in
   * FP32; the CPU reference computes in FLOAT32. The input, packed weights, scales and
   * output must be dense row-major. The Marlin kernel's own pre-permuted tile format is
   * a different layout, served by ADR-0123's tensor-core mainloop instead of this op.
   *
   * @param input Input activations [M, K], FLOAT32 or HALF (NUMERIC type)
   * @param weightPacked Row-major nibble-packed INT4 codes [K, N / 2]: the byte at flat (k * N + n) / 2 holds the code of element (k, n) in its low nibble when k * N + n is even and its high nibble when odd (N even) (NUMERIC type)
   * @param weightScale Per-group scales [ceil(K / groupSize), N] of the input's data type (one group when {@code groupSize <= 0}) (NUMERIC type)
   * @param groupSize Elements per quantization group; -1 for one per-channel group
   * @return output Matmul result [M, N] in the input's data type (NUMERIC type)
   */
  public INDArray marlinMatmul(INDArray input, INDArray weightPacked, INDArray weightScale,
      int groupSize) {
    NDValidation.validateNumerical("marlinMatmul", "input", input);
    NDValidation.validateNumerical("marlinMatmul", "weightPacked", weightPacked);
    NDValidation.validateNumerical("marlinMatmul", "weightScale", weightScale);
    INDArray[] __tmp = Nd4j.exec(new MarlinMatmul(input, weightPacked, weightScale, groupSize));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Computes the mean of squared values. Used in RMSNorm and similar operations.
   *
   * @param input Input tensor (NUMERIC type)
   * @return output Mean of squared values (NUMERIC type)
   */
  public INDArray meanSquare(INDArray input) {
    NDValidation.validateNumerical("meanSquare", "input", input);
    INDArray[] __tmp = Nd4j.exec(new MeanSquare(input));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Mixture of Experts (MoE) Layer.
   *
   * Implements sparse MoE routing where each token is processed by only the top-k
   * selected experts out of a larger pool. This enables scaling model capacity
   * without proportionally increasing computation.
   *
   * Used in large language models like:
   * - DeepSeek (DeepSeekMoE)
   * - Mixtral (Mistral AI)
   * - Switch Transformer (Google)
   * - GShard (Google)
   *
   * The router computes expert selection probabilities:
   * router_probs = softmax(input @ routerWeights)
   *
   * Top-k experts are selected and their outputs are weighted by normalized probs:
   * output = sum(normalized_prob[i] * expert[i](input) for i in top_k)
   *
   * Capacity: with a positive capacityFactor each expert takes at most
   * ceil(capacityFactor * tokens * topK / numExperts) tokens (tokens = batch * seqLen).
   * Tokens are visited in ascending flat order and an expert keeps the first tokens that
   * selected it; a dropped assignment contributes nothing (its score is neither redistributed
   * nor renormalized), so a token that lost every expert outputs zeros. The default is
   * unlimited.
   *
   * The router logits, the softmax, the top-k scores, each expert's dot products and the
   * weighted sum accumulate in the accumulator type (double for DOUBLE, float otherwise) and
   * are rounded to the input's type once, when stored. The native op also accepts a
   * returnRouterLogits boolean argument that appends the router logits as a fourth output;
   * this signature does not expose it.
   *
   * Benefits:
   * - Scales model capacity with sublinear compute increase
   * - Enables very large models with efficient inference
   * - Supports expert parallelism across devices
   *
   * @param input Input embeddings. Shape: [batch, seqLen, hiddenSize] (NUMERIC type)
   * @param routerWeights Router projection weights. Shape: [hiddenSize, numExperts] (NUMERIC type)
   * @param expertWeights Expert weight matrices. Shape: [numExperts, hiddenSize, expertHiddenSize]; expertHiddenSize must equal hiddenSize (each expert's result is added into the hiddenSize-wide output element for element) (NUMERIC type)
   * @param numExperts Total number of experts
   * @param topK Number of experts to route to per token
   * @return output Combined expert outputs. Shape: [batch, seqLen, hiddenSize] (NUMERIC type)
   * @return routerProbs Router probabilities: the softmax of the router logits over every expert, before the top-k selection, any renormalization and any capacity drop. Shape: [batch, seqLen, numExperts] (NUMERIC type)
   * @return expertIndices Selected expert indices (INT64), descending by router probability, the lower expert index first among equal probabilities; an assignment dropped by the capacity is still listed. Shape: [batch, seqLen, topK] (NUMERIC type)
   */
  public INDArray[] mixtureOfExperts(INDArray input, INDArray routerWeights, INDArray expertWeights,
      int numExperts, int topK) {
    NDValidation.validateNumerical("mixtureOfExperts", "input", input);
    NDValidation.validateNumerical("mixtureOfExperts", "routerWeights", routerWeights);
    NDValidation.validateNumerical("mixtureOfExperts", "expertWeights", expertWeights);
    return Nd4j.exec(new MixtureOfExperts(input, routerWeights, expertWeights, null, numExperts, topK, false, 0.0));
  }

  /**
   * Mixture of Experts (MoE) Layer.
   *
   * Implements sparse MoE routing where each token is processed by only the top-k
   * selected experts out of a larger pool. This enables scaling model capacity
   * without proportionally increasing computation.
   *
   * Used in large language models like:
   * - DeepSeek (DeepSeekMoE)
   * - Mixtral (Mistral AI)
   * - Switch Transformer (Google)
   * - GShard (Google)
   *
   * The router computes expert selection probabilities:
   * router_probs = softmax(input @ routerWeights)
   *
   * Top-k experts are selected and their outputs are weighted by normalized probs:
   * output = sum(normalized_prob[i] * expert[i](input) for i in top_k)
   *
   * Capacity: with a positive capacityFactor each expert takes at most
   * ceil(capacityFactor * tokens * topK / numExperts) tokens (tokens = batch * seqLen).
   * Tokens are visited in ascending flat order and an expert keeps the first tokens that
   * selected it; a dropped assignment contributes nothing (its score is neither redistributed
   * nor renormalized), so a token that lost every expert outputs zeros. The default is
   * unlimited.
   *
   * The router logits, the softmax, the top-k scores, each expert's dot products and the
   * weighted sum accumulate in the accumulator type (double for DOUBLE, float otherwise) and
   * are rounded to the input's type once, when stored. The native op also accepts a
   * returnRouterLogits boolean argument that appends the router logits as a fourth output;
   * this signature does not expose it.
   *
   * Benefits:
   * - Scales model capacity with sublinear compute increase
   * - Enables very large models with efficient inference
   * - Supports expert parallelism across devices
   *
   * @param input Input embeddings. Shape: [batch, seqLen, hiddenSize] (NUMERIC type)
   * @param routerWeights Router projection weights. Shape: [hiddenSize, numExperts] (NUMERIC type)
   * @param expertWeights Expert weight matrices. Shape: [numExperts, hiddenSize, expertHiddenSize]; expertHiddenSize must equal hiddenSize (each expert's result is added into the hiddenSize-wide output element for element) (NUMERIC type)
   * @param expertBias Optional expert biases. Shape: [numExperts, expertHiddenSize] (NUMERIC type)
   * @param numExperts Total number of experts
   * @param topK Number of experts to route to per token
   * @param normalizeProbs Whether to normalize router probabilities for selected experts. Default false is the gradient-safe choice (normalizing amplifies gradients by ~numExperts/topK).
   * @param capacityFactor Per-expert capacity factor. A value &lt;= 0 (the default) is unlimited: every token applies every expert the router selected for it. A positive value bounds each expert to ceil(capacityFactor * tokens * topK / numExperts) tokens, tokens = batch * seqLen: the lowest token indices keep their slots and an assignment past its expert's capacity contributes nothing for that token and expert
   * @return output Combined expert outputs. Shape: [batch, seqLen, hiddenSize] (NUMERIC type)
   * @return routerProbs Router probabilities: the softmax of the router logits over every expert, before the top-k selection, any renormalization and any capacity drop. Shape: [batch, seqLen, numExperts] (NUMERIC type)
   * @return expertIndices Selected expert indices (INT64), descending by router probability, the lower expert index first among equal probabilities; an assignment dropped by the capacity is still listed. Shape: [batch, seqLen, topK] (NUMERIC type)
   */
  public INDArray[] mixtureOfExperts(INDArray input, INDArray routerWeights, INDArray expertWeights,
      INDArray expertBias, int numExperts, int topK, boolean normalizeProbs,
      double capacityFactor) {
    NDValidation.validateNumerical("mixtureOfExperts", "input", input);
    NDValidation.validateNumerical("mixtureOfExperts", "routerWeights", routerWeights);
    NDValidation.validateNumerical("mixtureOfExperts", "expertWeights", expertWeights);
    if (expertBias != null) {
      NDValidation.validateNumerical("mixtureOfExperts", "expertBias", expertBias);
    }
    return Nd4j.exec(new MixtureOfExperts(input, routerWeights, expertWeights, expertBias, numExperts, topK, normalizeProbs, capacityFactor));
  }

  /**
   * Multi-head Latent Attention (MLA) from DeepSeek-V2.
   * Uses low-rank KV compression for efficient long-context inference.
   *
   * @param input Input hidden states (NUMERIC type)
   * @param kvDownProj KV down-projection weight (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param latentDim Latent dimension for compressed KV
   * @return output Attention output (NUMERIC type)
   */
  public INDArray mlaAttention(INDArray input, INDArray kvDownProj, int numHeads, int latentDim) {
    NDValidation.validateNumerical("mlaAttention", "input", input);
    NDValidation.validateNumerical("mlaAttention", "kvDownProj", kvDownProj);
    INDArray[] __tmp = Nd4j.exec(new MLAAttention(input, kvDownProj, numHeads, latentDim));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Mixture of Experts (MoE) gating/routing function.
   * Selects top-K experts and computes routing weights.
   *
   * @param input Input hidden states (NUMERIC type)
   * @param gateWeights Router gate weights (NUMERIC type)
   * @param numExperts Number of experts
   * @param topK Top-K experts to select
   * @return output Gating weights and expert indices (NUMERIC type)
   */
  public INDArray moeGate(INDArray input, INDArray gateWeights, int numExperts, int topK) {
    NDValidation.validateNumerical("moeGate", "input", input);
    NDValidation.validateNumerical("moeGate", "gateWeights", gateWeights);
    INDArray[] __tmp = Nd4j.exec(new MoeGate(input, gateWeights, numExperts, topK));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Mixture of Experts with Shared Experts (IBM Granite 4.0 pattern).
   *
   * Extends MoE with an always-on shared expert pathway. The shared expert
   * processes every token unconditionally using SwiGLU activation, while
   * routed experts are selected via top-K gating.
   *
   * output = shared_expert(input) + weighted_sum(routed_experts(input))
   *
   * where shared_expert uses SwiGLU:
   * shared_out = down_proj(silu(gate_proj(x)) * up_proj(x))
   *
   * Capacity: with a positive capacityFactor each routed expert takes at most
   * ceil(capacityFactor * tokens * topK / numRoutedExperts) tokens (tokens = batch * seqLen).
   * Tokens are visited in ascending flat order and an expert keeps the first tokens that
   * selected it; a dropped assignment contributes nothing (its score is neither redistributed
   * nor renormalized) and the shared expert is never limited. The default is unlimited.
   *
   * Used in:
   * - IBM Granite 4.0 (granitemoeshared architecture)
   * - DeepSeek V2/V3 (shared expert variant)
   *
   * @param input Input embeddings. Shape: [batch, seqLen, hiddenSize] (NUMERIC type)
   * @param routerWeights Router projection weights. Shape: [hiddenSize, numRoutedExperts] (NUMERIC type)
   * @param routedExpertWeights Routed expert weight matrices. Shape: [numRoutedExperts, hiddenSize, expertHidden] (NUMERIC type)
   * @param sharedGateProj Shared expert gate projection. Shape: [hiddenSize, sharedIntermediateSize] (NUMERIC type)
   * @param sharedUpProj Shared expert up projection. Shape: [hiddenSize, sharedIntermediateSize] (NUMERIC type)
   * @param sharedDownProj Shared expert down projection. Shape: [sharedIntermediateSize, hiddenSize] (NUMERIC type)
   * @param numRoutedExperts Number of routed experts
   * @param topK Number of experts to route to per token
   * @return output Combined shared + routed expert outputs. Shape: [batch, seqLen, hiddenSize] (NUMERIC type)
   * @return routerProbs Router probabilities: the softmax over every routed expert, before the selection, the renormalization and any capacity drop. Shape: [batch, seqLen, numRoutedExperts] (NUMERIC type)
   * @return expertIndices Selected expert indices (INT64), descending by router probability, the lower expert index first among equal probabilities; an assignment dropped by the capacity is still listed. Shape: [batch, seqLen, topK] (NUMERIC type)
   */
  public INDArray[] moeSharedExperts(INDArray input, INDArray routerWeights,
      INDArray routedExpertWeights, INDArray sharedGateProj, INDArray sharedUpProj,
      INDArray sharedDownProj, int numRoutedExperts, int topK) {
    NDValidation.validateNumerical("moeSharedExperts", "input", input);
    NDValidation.validateNumerical("moeSharedExperts", "routerWeights", routerWeights);
    NDValidation.validateNumerical("moeSharedExperts", "routedExpertWeights", routedExpertWeights);
    NDValidation.validateNumerical("moeSharedExperts", "sharedGateProj", sharedGateProj);
    NDValidation.validateNumerical("moeSharedExperts", "sharedUpProj", sharedUpProj);
    NDValidation.validateNumerical("moeSharedExperts", "sharedDownProj", sharedDownProj);
    return Nd4j.exec(new MoeSharedExperts(input, routerWeights, routedExpertWeights, sharedGateProj, sharedUpProj, sharedDownProj, null, numRoutedExperts, topK, false, 0.0));
  }

  /**
   * Mixture of Experts with Shared Experts (IBM Granite 4.0 pattern).
   *
   * Extends MoE with an always-on shared expert pathway. The shared expert
   * processes every token unconditionally using SwiGLU activation, while
   * routed experts are selected via top-K gating.
   *
   * output = shared_expert(input) + weighted_sum(routed_experts(input))
   *
   * where shared_expert uses SwiGLU:
   * shared_out = down_proj(silu(gate_proj(x)) * up_proj(x))
   *
   * Capacity: with a positive capacityFactor each routed expert takes at most
   * ceil(capacityFactor * tokens * topK / numRoutedExperts) tokens (tokens = batch * seqLen).
   * Tokens are visited in ascending flat order and an expert keeps the first tokens that
   * selected it; a dropped assignment contributes nothing (its score is neither redistributed
   * nor renormalized) and the shared expert is never limited. The default is unlimited.
   *
   * Used in:
   * - IBM Granite 4.0 (granitemoeshared architecture)
   * - DeepSeek V2/V3 (shared expert variant)
   *
   * @param input Input embeddings. Shape: [batch, seqLen, hiddenSize] (NUMERIC type)
   * @param routerWeights Router projection weights. Shape: [hiddenSize, numRoutedExperts] (NUMERIC type)
   * @param routedExpertWeights Routed expert weight matrices. Shape: [numRoutedExperts, hiddenSize, expertHidden] (NUMERIC type)
   * @param sharedGateProj Shared expert gate projection. Shape: [hiddenSize, sharedIntermediateSize] (NUMERIC type)
   * @param sharedUpProj Shared expert up projection. Shape: [hiddenSize, sharedIntermediateSize] (NUMERIC type)
   * @param sharedDownProj Shared expert down projection. Shape: [sharedIntermediateSize, hiddenSize] (NUMERIC type)
   * @param routedExpertBias Optional routed expert biases (NUMERIC type)
   * @param numRoutedExperts Number of routed experts
   * @param topK Number of experts to route to per token
   * @param normalizeProbs Whether to normalize router probabilities for selected experts. Default false is the gradient-safe choice (normalizing amplifies gradients by ~numRoutedExperts/topK).
   * @param capacityFactor Per-expert capacity factor. A value &lt;= 0 (the default) is unlimited: every token applies every routed expert the router selected for it. A positive value bounds each routed expert to ceil(capacityFactor * tokens * topK / numRoutedExperts) tokens, tokens = batch * seqLen: the lowest token indices keep their slots and an assignment past its expert's capacity contributes nothing for that token and expert. The shared expert is never limited
   * @return output Combined shared + routed expert outputs. Shape: [batch, seqLen, hiddenSize] (NUMERIC type)
   * @return routerProbs Router probabilities: the softmax over every routed expert, before the selection, the renormalization and any capacity drop. Shape: [batch, seqLen, numRoutedExperts] (NUMERIC type)
   * @return expertIndices Selected expert indices (INT64), descending by router probability, the lower expert index first among equal probabilities; an assignment dropped by the capacity is still listed. Shape: [batch, seqLen, topK] (NUMERIC type)
   */
  public INDArray[] moeSharedExperts(INDArray input, INDArray routerWeights,
      INDArray routedExpertWeights, INDArray sharedGateProj, INDArray sharedUpProj,
      INDArray sharedDownProj, INDArray routedExpertBias, int numRoutedExperts, int topK,
      boolean normalizeProbs, double capacityFactor) {
    NDValidation.validateNumerical("moeSharedExperts", "input", input);
    NDValidation.validateNumerical("moeSharedExperts", "routerWeights", routerWeights);
    NDValidation.validateNumerical("moeSharedExperts", "routedExpertWeights", routedExpertWeights);
    NDValidation.validateNumerical("moeSharedExperts", "sharedGateProj", sharedGateProj);
    NDValidation.validateNumerical("moeSharedExperts", "sharedUpProj", sharedUpProj);
    NDValidation.validateNumerical("moeSharedExperts", "sharedDownProj", sharedDownProj);
    if (routedExpertBias != null) {
      NDValidation.validateNumerical("moeSharedExperts", "routedExpertBias", routedExpertBias);
    }
    return Nd4j.exec(new MoeSharedExperts(input, routerWeights, routedExpertWeights, sharedGateProj, sharedUpProj, sharedDownProj, routedExpertBias, numRoutedExperts, topK, normalizeProbs, capacityFactor));
  }

  /**
   * Multi-head attention (ONNX-compatible).
   *
   * Takes pre-projected Q, K, V tensors and computes multi-head attention:
   *   output = concat(head_1, ..., head_h)
   *   head_i = softmax(Q_i * K_i^T / scale + attnBias) * V_i
   *
   * Supports:
   * - Grouped Query Attention (GQA) when numKvHeads &lt; numHeads
   * - KV cache concatenation (past + current → present)
   * - In-place KV cache write via cachePosition
   * - Causal masking for autoregressive decoding
   * - Fused GQA decode kernel for seqQ=1
   *
   * See "Attention Is All You Need" (https://arxiv.org/abs/1706.03762)
   *
   * @param query Query tensor [batch, seqQ, hidden] (NUMERIC type)
   * @param key Key tensor [batch, seqKV, hidden] (NUMERIC type)
   * @param value Value tensor [batch, seqKV, hidden] (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param scale Scale factor (0 = auto: 1/sqrt(headDim))
   * @param useCausalMask Whether to apply causal masking
   * @return output Attention output [batch, seqQ, hidden] (NUMERIC type)
   * @return presentKey Present key (past + new) [batch, numHeads, totalSeq, headDim] (NUMERIC type)
   * @return presentValue Present value (past + new) [batch, numHeads, totalSeq, headDim] (NUMERIC type)
   */
  public INDArray[] multiHeadAttention(INDArray query, INDArray key, INDArray value, int numHeads,
      double scale, boolean useCausalMask) {
    NDValidation.validateNumerical("multiHeadAttention", "query", query);
    NDValidation.validateNumerical("multiHeadAttention", "key", key);
    NDValidation.validateNumerical("multiHeadAttention", "value", value);
    return Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, null, null, null, numHeads, scale, useCausalMask));
  }

  /**
   * Multi-head attention (ONNX-compatible).
   *
   * Takes pre-projected Q, K, V tensors and computes multi-head attention:
   *   output = concat(head_1, ..., head_h)
   *   head_i = softmax(Q_i * K_i^T / scale + attnBias) * V_i
   *
   * Supports:
   * - Grouped Query Attention (GQA) when numKvHeads &lt; numHeads
   * - KV cache concatenation (past + current → present)
   * - In-place KV cache write via cachePosition
   * - Causal masking for autoregressive decoding
   * - Fused GQA decode kernel for seqQ=1
   *
   * See "Attention Is All You Need" (https://arxiv.org/abs/1706.03762)
   *
   * @param query Query tensor [batch, seqQ, hidden] (NUMERIC type)
   * @param key Key tensor [batch, seqKV, hidden] (NUMERIC type)
   * @param value Value tensor [batch, seqKV, hidden] (NUMERIC type)
   * @param attnBias Optional attention bias [batch, numHeads, seqQ, seqKV] or null (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param scale Scale factor (0 = auto: 1/sqrt(headDim))
   * @param useCausalMask Whether to apply causal masking
   * @return output Attention output [batch, seqQ, hidden] (NUMERIC type)
   * @return presentKey Present key (past + new) [batch, numHeads, totalSeq, headDim] (NUMERIC type)
   * @return presentValue Present value (past + new) [batch, numHeads, totalSeq, headDim] (NUMERIC type)
   */
  public INDArray[] multiHeadAttention(INDArray query, INDArray key, INDArray value,
      INDArray attnBias, int numHeads, double scale, boolean useCausalMask) {
    NDValidation.validateNumerical("multiHeadAttention", "query", query);
    NDValidation.validateNumerical("multiHeadAttention", "key", key);
    NDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (attnBias != null) {
      NDValidation.validateNumerical("multiHeadAttention", "attnBias", attnBias);
    }
    return Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, attnBias, null, null, null, numHeads, scale, useCausalMask));
  }

  /**
   * Multi-head attention (ONNX-compatible).
   *
   * Takes pre-projected Q, K, V tensors and computes multi-head attention:
   *   output = concat(head_1, ..., head_h)
   *   head_i = softmax(Q_i * K_i^T / scale + attnBias) * V_i
   *
   * Supports:
   * - Grouped Query Attention (GQA) when numKvHeads &lt; numHeads
   * - KV cache concatenation (past + current → present)
   * - In-place KV cache write via cachePosition
   * - Causal masking for autoregressive decoding
   * - Fused GQA decode kernel for seqQ=1
   *
   * See "Attention Is All You Need" (https://arxiv.org/abs/1706.03762)
   *
   * @param query Query tensor [batch, seqQ, hidden] (NUMERIC type)
   * @param key Key tensor [batch, seqKV, hidden] (NUMERIC type)
   * @param value Value tensor [batch, seqKV, hidden] (NUMERIC type)
   * @param pastKey Optional past key [batch, numHeads, pastSeq, headDim] or null (NUMERIC type)
   * @param pastValue Optional past value [batch, numHeads, pastSeq, headDim] or null (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param scale Scale factor (0 = auto: 1/sqrt(headDim))
   * @param useCausalMask Whether to apply causal masking
   * @return output Attention output [batch, seqQ, hidden] (NUMERIC type)
   * @return presentKey Present key (past + new) [batch, numHeads, totalSeq, headDim] (NUMERIC type)
   * @return presentValue Present value (past + new) [batch, numHeads, totalSeq, headDim] (NUMERIC type)
   */
  public INDArray[] multiHeadAttention(INDArray query, INDArray key, INDArray value,
      INDArray pastKey, INDArray pastValue, int numHeads, double scale, boolean useCausalMask) {
    NDValidation.validateNumerical("multiHeadAttention", "query", query);
    NDValidation.validateNumerical("multiHeadAttention", "key", key);
    NDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (pastKey != null) {
      NDValidation.validateNumerical("multiHeadAttention", "pastKey", pastKey);
    }
    if (pastValue != null) {
      NDValidation.validateNumerical("multiHeadAttention", "pastValue", pastValue);
    }
    return Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, pastKey, pastValue, null, numHeads, scale, useCausalMask));
  }

  /**
   * Multi-head attention (ONNX-compatible).
   *
   * Takes pre-projected Q, K, V tensors and computes multi-head attention:
   *   output = concat(head_1, ..., head_h)
   *   head_i = softmax(Q_i * K_i^T / scale + attnBias) * V_i
   *
   * Supports:
   * - Grouped Query Attention (GQA) when numKvHeads &lt; numHeads
   * - KV cache concatenation (past + current → present)
   * - In-place KV cache write via cachePosition
   * - Causal masking for autoregressive decoding
   * - Fused GQA decode kernel for seqQ=1
   *
   * See "Attention Is All You Need" (https://arxiv.org/abs/1706.03762)
   *
   * @param query Query tensor [batch, seqQ, hidden] (NUMERIC type)
   * @param key Key tensor [batch, seqKV, hidden] (NUMERIC type)
   * @param value Value tensor [batch, seqKV, hidden] (NUMERIC type)
   * @param attnBias Optional attention bias [batch, numHeads, seqQ, seqKV] or null (NUMERIC type)
   * @param pastKey Optional past key [batch, numHeads, pastSeq, headDim] or null (NUMERIC type)
   * @param pastValue Optional past value [batch, numHeads, pastSeq, headDim] or null (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param scale Scale factor (0 = auto: 1/sqrt(headDim))
   * @param useCausalMask Whether to apply causal masking
   * @return output Attention output [batch, seqQ, hidden] (NUMERIC type)
   * @return presentKey Present key (past + new) [batch, numHeads, totalSeq, headDim] (NUMERIC type)
   * @return presentValue Present value (past + new) [batch, numHeads, totalSeq, headDim] (NUMERIC type)
   */
  public INDArray[] multiHeadAttention(INDArray query, INDArray key, INDArray value,
      INDArray attnBias, INDArray pastKey, INDArray pastValue, int numHeads, double scale,
      boolean useCausalMask) {
    NDValidation.validateNumerical("multiHeadAttention", "query", query);
    NDValidation.validateNumerical("multiHeadAttention", "key", key);
    NDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (attnBias != null) {
      NDValidation.validateNumerical("multiHeadAttention", "attnBias", attnBias);
    }
    if (pastKey != null) {
      NDValidation.validateNumerical("multiHeadAttention", "pastKey", pastKey);
    }
    if (pastValue != null) {
      NDValidation.validateNumerical("multiHeadAttention", "pastValue", pastValue);
    }
    return Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, attnBias, pastKey, pastValue, null, numHeads, scale, useCausalMask));
  }

  /**
   * Multi-head attention (ONNX-compatible).
   *
   * Takes pre-projected Q, K, V tensors and computes multi-head attention:
   *   output = concat(head_1, ..., head_h)
   *   head_i = softmax(Q_i * K_i^T / scale + attnBias) * V_i
   *
   * Supports:
   * - Grouped Query Attention (GQA) when numKvHeads &lt; numHeads
   * - KV cache concatenation (past + current → present)
   * - In-place KV cache write via cachePosition
   * - Causal masking for autoregressive decoding
   * - Fused GQA decode kernel for seqQ=1
   *
   * See "Attention Is All You Need" (https://arxiv.org/abs/1706.03762)
   *
   * @param query Query tensor [batch, seqQ, hidden] (NUMERIC type)
   * @param key Key tensor [batch, seqKV, hidden] (NUMERIC type)
   * @param value Value tensor [batch, seqKV, hidden] (NUMERIC type)
   * @param attnBias Optional attention bias [batch, numHeads, seqQ, seqKV] or null (NUMERIC type)
   * @param pastKey Optional past key [batch, numHeads, pastSeq, headDim] or null (NUMERIC type)
   * @param pastValue Optional past value [batch, numHeads, pastSeq, headDim] or null (NUMERIC type)
   * @param cachePosition Optional cache position [1] INT64 scalar for in-place KV write mode, or null (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param scale Scale factor (0 = auto: 1/sqrt(headDim))
   * @param useCausalMask Whether to apply causal masking
   * @return output Attention output [batch, seqQ, hidden] (NUMERIC type)
   * @return presentKey Present key (past + new) [batch, numHeads, totalSeq, headDim] (NUMERIC type)
   * @return presentValue Present value (past + new) [batch, numHeads, totalSeq, headDim] (NUMERIC type)
   */
  public INDArray[] multiHeadAttention(INDArray query, INDArray key, INDArray value,
      INDArray attnBias, INDArray pastKey, INDArray pastValue, INDArray cachePosition, int numHeads,
      double scale, boolean useCausalMask) {
    NDValidation.validateNumerical("multiHeadAttention", "query", query);
    NDValidation.validateNumerical("multiHeadAttention", "key", key);
    NDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (attnBias != null) {
      NDValidation.validateNumerical("multiHeadAttention", "attnBias", attnBias);
    }
    if (pastKey != null) {
      NDValidation.validateNumerical("multiHeadAttention", "pastKey", pastKey);
    }
    if (pastValue != null) {
      NDValidation.validateNumerical("multiHeadAttention", "pastValue", pastValue);
    }
    if (cachePosition != null) {
      NDValidation.validateNumerical("multiHeadAttention", "cachePosition", cachePosition);
    }
    return Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, attnBias, pastKey, pastValue, cachePosition, numHeads, scale, useCausalMask));
  }

  /**
   * This performs multi-headed dot product attention on the given timeseries input
   * out = concat(head_1, head_2, ..., head_n) * Wo
   * head_i = dot_product_attention(Wq_i*q, Wk_i*k, Wv_i*v)
   *
   * Optionally with normalization when calculating the attention for each head.
   *
   * See also "Attention is all you need" (https://arxiv.org/abs/1706.03762, pp. 4,5, "3.2.2 Multi-Head Attention")
   *
   * This makes use of dot_product_attention OP support for rank 4 inputs.
   * see dotProductAttention(INDArray, INDArray, INDArray, INDArray, boolean, boolean)
   *
   * @param queries input 3D array "queries" of shape [batchSize, featureKeys, queryCount] (NUMERIC type)
   * @param keys input 3D array "keys" of shape [batchSize, featureKeys, timesteps] (NUMERIC type)
   * @param values input 3D array "values" of shape [batchSize, featureValues, timesteps] (NUMERIC type)
   * @param Wq input query projection weights of shape [numHeads, projectedKeys, featureKeys] (NUMERIC type)
   * @param Wk input key projection weights of shape [numHeads, projectedKeys, featureKeys] (NUMERIC type)
   * @param Wv input value projection weights of shape [numHeads, projectedValues, featureValues] (NUMERIC type)
   * @param Wo output projection weights of shape [numHeads * projectedValues, outSize] (NUMERIC type)
   * @param mask OPTIONAL; array that defines which values should be skipped of shape [batchSize, timesteps] (NUMERIC type)
   * @param scaled normalization, false -&gt; do not apply normalization, true -&gt; apply normalization
   * @return output Attention result arrays of shape [batchSize, outSize, queryCount]
   * (optionally) Attention Weights of shape [batchSize, numHeads, timesteps, queryCount] (NUMERIC type)
   */
  public INDArray multiHeadDotProductAttention(INDArray queries, INDArray keys, INDArray values,
      INDArray Wq, INDArray Wk, INDArray Wv, INDArray Wo, INDArray mask, boolean scaled) {
    NDValidation.validateNumerical("multiHeadDotProductAttention", "queries", queries);
    NDValidation.validateNumerical("multiHeadDotProductAttention", "keys", keys);
    NDValidation.validateNumerical("multiHeadDotProductAttention", "values", values);
    NDValidation.validateNumerical("multiHeadDotProductAttention", "Wq", Wq);
    NDValidation.validateNumerical("multiHeadDotProductAttention", "Wk", Wk);
    NDValidation.validateNumerical("multiHeadDotProductAttention", "Wv", Wv);
    NDValidation.validateNumerical("multiHeadDotProductAttention", "Wo", Wo);
    NDValidation.validateNumerical("multiHeadDotProductAttention", "mask", mask);
    INDArray[] __tmp = Nd4j.exec(new MultiHeadDotProductAttention(queries, keys, values, Wq, Wk, Wv, Wo, mask, scaled, false));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Multi-adapter LoRA matrix multiplication. Selects different LoRA adapters per batch element.
   *
   * @param input Input tensor (NUMERIC type)
   * @param baseWeight Base weight matrix (NUMERIC type)
   * @param loraAWeights Stacked LoRA A weights (NUMERIC type)
   * @param loraBWeights Stacked LoRA B weights (NUMERIC type)
   * @param adapterIds Adapter selection indices (NUMERIC type)
   * @param scaling LoRA scaling factor
   * @return output Result with per-sample adapter selection (NUMERIC type)
   */
  public INDArray multiLoraMatmul(INDArray input, INDArray baseWeight, INDArray loraAWeights,
      INDArray loraBWeights, INDArray adapterIds, double scaling) {
    NDValidation.validateNumerical("multiLoraMatmul", "input", input);
    NDValidation.validateNumerical("multiLoraMatmul", "baseWeight", baseWeight);
    NDValidation.validateNumerical("multiLoraMatmul", "loraAWeights", loraAWeights);
    NDValidation.validateNumerical("multiLoraMatmul", "loraBWeights", loraBWeights);
    NDValidation.validateNumerical("multiLoraMatmul", "adapterIds", adapterIds);
    INDArray[] __tmp = Nd4j.exec(new MultiLoraMatmul(input, baseWeight, loraAWeights, loraBWeights, adapterIds, scaling));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Padding operation
   *
   * @param input Input tensor (NUMERIC type)
   * @param padding Padding value (NUMERIC type)
   * @param PadMode Padding format
   * @param constant Padding constant
   * @return output Padded input (NUMERIC type)
   */
  public INDArray pad(INDArray input, INDArray padding, PadMode PadMode, double constant) {
    NDValidation.validateNumerical("pad", "input", input);
    NDValidation.validateNumerical("pad", "padding", padding);
    INDArray[] __tmp = Nd4j.exec(new Pad(input, padding, PadMode, constant));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Padding operation
   *
   * @param input Input tensor (NUMERIC type)
   * @param padding Padding value (NUMERIC type)
   * @param constant Padding constant
   * @return output Padded input (NUMERIC type)
   */
  public INDArray pad(INDArray input, INDArray padding, double constant) {
    NDValidation.validateNumerical("pad", "input", input);
    NDValidation.validateNumerical("pad", "padding", padding);
    INDArray[] __tmp = Nd4j.exec(new Pad(input, padding, PadMode.CONSTANT, constant));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Per-Layer Embedding (Gemma 4).
   *
   * Adds a per-layer residual from a second embedding table to the hidden states:
   *   output = hiddenStates + pleWeight[tokenIds] * scale
   *
   * Each decoder layer receives a small additive signal from a dedicated
   * embedding table indexed by the original token IDs. This is computed once
   * before multimodal features merge into the embedding sequence, since PLE
   * relies on token IDs that are lost once multimodal features replace placeholders.
   *
   * @param hiddenStates Hidden states [batch, seqLen, hiddenDim] (NUMERIC type)
   * @param pleWeight Per-layer embedding table [vocabSize, hiddenDim] (NUMERIC type)
   * @param tokenIds Token IDs [batch, seqLen] (INT type)
   * @param scale Scale factor for the embedding addition
   * @return output Output [batch, seqLen, hiddenDim] (NUMERIC type)
   */
  public INDArray perLayerEmbedding(INDArray hiddenStates, INDArray pleWeight, INDArray tokenIds,
      double scale) {
    NDValidation.validateNumerical("perLayerEmbedding", "hiddenStates", hiddenStates);
    NDValidation.validateNumerical("perLayerEmbedding", "pleWeight", pleWeight);
    NDValidation.validateInteger("perLayerEmbedding", "tokenIds", tokenIds);
    INDArray[] __tmp = Nd4j.exec(new PerLayerEmbedding(hiddenStates, pleWeight, tokenIds, scale));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Per-Layer Embedding (Gemma 4).
   *
   * Adds a per-layer residual from a second embedding table to the hidden states:
   *   output = hiddenStates + pleWeight[tokenIds] * scale
   *
   * Each decoder layer receives a small additive signal from a dedicated
   * embedding table indexed by the original token IDs. This is computed once
   * before multimodal features merge into the embedding sequence, since PLE
   * relies on token IDs that are lost once multimodal features replace placeholders.
   *
   * @param hiddenStates Hidden states [batch, seqLen, hiddenDim] (NUMERIC type)
   * @param pleWeight Per-layer embedding table [vocabSize, hiddenDim] (NUMERIC type)
   * @param tokenIds Token IDs [batch, seqLen] (INT type)
   * @return output Output [batch, seqLen, hiddenDim] (NUMERIC type)
   */
  public INDArray perLayerEmbedding(INDArray hiddenStates, INDArray pleWeight, INDArray tokenIds) {
    NDValidation.validateNumerical("perLayerEmbedding", "hiddenStates", hiddenStates);
    NDValidation.validateNumerical("perLayerEmbedding", "pleWeight", pleWeight);
    NDValidation.validateInteger("perLayerEmbedding", "tokenIds", tokenIds);
    INDArray[] __tmp = Nd4j.exec(new PerLayerEmbedding(hiddenStates, pleWeight, tokenIds, 1.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * GELU activation function - Gaussian Error Linear Units
   * For more details, see <i>Gaussian Error Linear Units (GELUs)</i> - <a href="https://arxiv.org/abs/1606.08415">https://arxiv.org/abs/1606.08415</a>
   * This method uses the precise method
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray preciseGelu(INDArray x) {
    NDValidation.validateNumerical("preciseGelu", "x", x);
    return Nd4j.exec(new PreciseGELU(x));
  }

  /**
   * PReLU (Parameterized Rectified Linear Unit) operation.  Like LeakyReLU with a learnable alpha:
   * out[i] = in[i] if in[i] &gt;= 0
   * out[i] = in[i] * alpha[i] otherwise
   *
   * sharedAxes allows you to share learnable parameters along axes.
   * For example, if the input has shape [batchSize, channels, height, width]
   * and you want each channel to have its own cutoff, use sharedAxes = [2, 3] and an
   * alpha with shape [channels].
   *
   * @param input Input data (NUMERIC type)
   * @param alpha The cutoff variable.  Note that the batch dimension (the 0th, whether it is batch or not) should not be part of alpha. (NUMERIC type)
   * @param sharedAxes Which axes to share cutoff parameters along. (Size: AtLeast(min=1))
   * @return output Output (NUMERIC type)
   */
  public INDArray prelu(INDArray input, INDArray alpha, int... sharedAxes) {
    NDValidation.validateNumerical("prelu", "input", input);
    NDValidation.validateNumerical("prelu", "alpha", alpha);
    Preconditions.checkArgument(sharedAxes.length >= 1, "sharedAxes has incorrect size/length. Expected: sharedAxes.length >= 1, got %s", sharedAxes.length);
    INDArray[] __tmp = Nd4j.exec(new PRelu(input, alpha, sharedAxes));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * One token per probability row by the index-order inverse CDF (ADR-0188): the first
   * index, in vocabulary order, whose running mass of strictly positive weights reaches
   * u * totalMass — the draw token_sample makes. The uniforms are the decode sampler's
   * own Philox stream rows firstRow + i, drawn inside the op from the root seed.
   *
   * @param probabilities C-ordered floating probability weights, rows * vocab elements of any rank. Non-negative; a zero weight is never drawn. (NUMERIC type)
   * @param rootSeed The resolved step root of the decode sampler's Philox stream (positive).
   * @param firstRow The stream row of element 0 (0 = the scalar sampler's own row; 1..K+1 = verification; 64+slot = drafts).
   * @return tokens Drawn token per row, INT64 [rows] (0 when a row has no positive weight). (LONG type)
   */
  public INDArray probabilityRowSample(INDArray probabilities, long rootSeed, long firstRow) {
    NDValidation.validateNumerical("probabilityRowSample", "probabilities", probabilities);
    INDArray[] __tmp = Nd4j.exec(new ProbabilityRowSample(probabilities, rootSeed, firstRow));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Quantized matrix multiplication. Supports mixed precision (float/int) inputs.
   *
   * @param a First matrix (NUMERIC type)
   * @param b Second matrix (NUMERIC type)
   * @return output Matrix product (NUMERIC type)
   */
  public INDArray quantizedMatmul(INDArray a, INDArray b) {
    NDValidation.validateNumerical("quantizedMatmul", "a", a);
    NDValidation.validateNumerical("quantizedMatmul", "b", b);
    INDArray[] __tmp = Nd4j.exec(new QuantizedMatmul(a, b));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Rational tanh approximation activation function.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray rationalTanh(INDArray x) {
    NDValidation.validateNumerical("rationalTanh", "x", x);
    return Nd4j.exec(new RationalTanh(x));
  }

  /**
   * Rectified tanh activation: max(0, tanh(x)).
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray rectifiedTanh(INDArray x) {
    NDValidation.validateNumerical("rectifiedTanh", "x", x);
    return Nd4j.exec(new RectifiedTanh(x));
  }

  /**
   * Rectified tanh backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray rectifiedTanhBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("rectifiedTanhBp", "x", x);
    NDValidation.validateNumerical("rectifiedTanhBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new RectifiedTanhBp(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * ReGLU gated activation: splits the last dimension in half into gate/up and computes
   * ReLU(gate) * up.
   *
   * @param x Input variable; last dimension must be even (NUMERIC type)
   * @return output ReLU(x[...,:half]) * x[...,half:] (NUMERIC type)
   */
  public INDArray reglu(INDArray x) {
    NDValidation.validateNumerical("reglu", "x", x);
    INDArray[] __tmp = Nd4j.exec(new ReGLU(x));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Relative Position Bias - Compute relative position bias for attention.
   *
   * Supports two modes:
   * 1. Learned bias (Swin/SAM style): Looks up bias values from a learned table
   *    based on relative positions between query and key positions.
   *
   * 2. ALiBi (Attention with Linear Biases): Computes linear position-based bias
   *    without learned parameters. More efficient for very long sequences.
   *
   * For learned bias mode:
   * - biasTable shape: [(2*windowSize-1)^2, numHeads] for 2D
   * - Output is gathered based on relative position indices
   *
   * For ALiBi mode:
   * - the first input is the sequence length: a rank-0 scalar's VALUE is the sequence length
   *   (the output shape depends on that value); a tensor of rank 1 or more contributes its
   *   first extent
   * - Computes m_h * (j - i) where m_h = 2^(-8*h/H)
   *
   * Reference: "Swin Transformer" (Liu et al., 2021)
   *            "Train Short, Test Long" (Press et al., 2021) for ALiBi
   *
   * @param biasTable Learned bias table. Shape: [numRelativePositions, numHeads] for learned mode, or the sequence length for ALiBi mode (a rank-0 scalar's value is the sequence length; a tensor of rank 1 or more contributes its first extent) (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param windowSize Window size for 2D position encoding (used if generating index)
   * @return output Position bias. Shape: [numHeads, windowSize^2, windowSize^2] or [numHeads, seqLen, seqLen] (NUMERIC type)
   */
  public INDArray relativePositionBias(INDArray biasTable, int numHeads, int windowSize) {
    NDValidation.validateNumerical("relativePositionBias", "biasTable", biasTable);
    INDArray[] __tmp = Nd4j.exec(new RelativePositionBias(biasTable, null, numHeads, windowSize, false));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Relative Position Bias - Compute relative position bias for attention.
   *
   * Supports two modes:
   * 1. Learned bias (Swin/SAM style): Looks up bias values from a learned table
   *    based on relative positions between query and key positions.
   *
   * 2. ALiBi (Attention with Linear Biases): Computes linear position-based bias
   *    without learned parameters. More efficient for very long sequences.
   *
   * For learned bias mode:
   * - biasTable shape: [(2*windowSize-1)^2, numHeads] for 2D
   * - Output is gathered based on relative position indices
   *
   * For ALiBi mode:
   * - the first input is the sequence length: a rank-0 scalar's VALUE is the sequence length
   *   (the output shape depends on that value); a tensor of rank 1 or more contributes its
   *   first extent
   * - Computes m_h * (j - i) where m_h = 2^(-8*h/H)
   *
   * Reference: "Swin Transformer" (Liu et al., 2021)
   *            "Train Short, Test Long" (Press et al., 2021) for ALiBi
   *
   * @param biasTable Learned bias table. Shape: [numRelativePositions, numHeads] for learned mode, or the sequence length for ALiBi mode (a rank-0 scalar's value is the sequence length; a tensor of rank 1 or more contributes its first extent) (NUMERIC type)
   * @param relativePositionIndex Optional precomputed relative position index. Shape: [windowSize^2, windowSize^2] (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param windowSize Window size for 2D position encoding (used if generating index)
   * @return output Position bias. Shape: [numHeads, windowSize^2, windowSize^2] or [numHeads, seqLen, seqLen] (NUMERIC type)
   */
  public INDArray relativePositionBias(INDArray biasTable, INDArray relativePositionIndex,
      int numHeads, int windowSize) {
    NDValidation.validateNumerical("relativePositionBias", "biasTable", biasTable);
    if (relativePositionIndex != null) {
      NDValidation.validateNumerical("relativePositionBias", "relativePositionIndex", relativePositionIndex);
    }
    INDArray[] __tmp = Nd4j.exec(new RelativePositionBias(biasTable, relativePositionIndex, numHeads, windowSize, false));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise rectified linear function with specified cutoff:
   * out[i] = in[i] if in[i] &gt;= cutoff
   * out[i] = 0 otherwise
   *
   * @param x Input (NUMERIC type)
   * @param cutoff Cutoff value for ReLU operation - x &gt; cutoff ? x : 0. Usually 0
   * @return output Output (NUMERIC type)
   */
  public INDArray relu(INDArray x, double cutoff) {
    NDValidation.validateNumerical("relu", "x", x);
    return Nd4j.exec(new RectifiedLinear(x, cutoff));
  }

  /**
   * Element-wise "rectified linear 6" function with specified cutoff:
   * out[i] = min(max(in, cutoff), 6)
   *
   * @param x Input (NUMERIC type)
   * @param cutoff Cutoff value for ReLU operation. Usually 0
   * @return output Output (NUMERIC type)
   */
  public INDArray relu6(INDArray x, double cutoff) {
    NDValidation.validateNumerical("relu6", "x", x);
    return Nd4j.exec(new Relu6(x, cutoff));
  }

  /**
   * ReLU6 backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray relu6Bp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("relu6Bp", "x", x);
    NDValidation.validateNumerical("relu6Bp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new Relu6Derivative(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * ReLU backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray reluBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("reluBp", "x", x);
    NDValidation.validateNumerical("reluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new RectifiedLinearDerivative(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * ReLU (Rectified Linear Unit) layer operation: out = relu(mmul(in,w) + bias)
   *
   *
   * @param input Input data (NUMERIC type)
   * @param weights Weights variable (NUMERIC type)
   * @param bias  Bias variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray reluLayer(INDArray input, INDArray weights, INDArray bias) {
    NDValidation.validateNumerical("reluLayer", "input", input);
    NDValidation.validateNumerical("reluLayer", "weights", weights);
    NDValidation.validateNumerical("reluLayer", "bias", bias);
    INDArray[] __tmp = Nd4j.exec(new ReluLayer(input, weights, bias));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Reshapes a tensor, returning a view of the input's memory when the target shape can be expressed over
   * the input's strides, and copying into a new buffer otherwise. A -1 in shape is inferred from the
   * element count. A zero extent is refused for an input that has elements.
   *
   * @param input Input tensor (NUMERIC type)
   * @param shape Target shape (NUMERIC type)
   * @param allowZero ONNX Reshape's allowzero: when true a 0 in shape is a literal zero extent (and shape may not also hold a -1); when false a 0 copies the input's extent at that position
   * @return output Reshaped array: a view of the input when possible, otherwise a copy (NUMERIC type)
   */
  public INDArray reshapeNoCopy(INDArray input, INDArray shape, boolean allowZero) {
    NDValidation.validateNumerical("reshapeNoCopy", "input", input);
    NDValidation.validateNumerical("reshapeNoCopy", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new ReshapeNoCopy(input, shape, allowZero));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Reshapes a tensor, returning a view of the input's memory when the target shape can be expressed over
   * the input's strides, and copying into a new buffer otherwise. A -1 in shape is inferred from the
   * element count. A zero extent is refused for an input that has elements.
   *
   * @param input Input tensor (NUMERIC type)
   * @param shape Target shape (NUMERIC type)
   * @return output Reshaped array: a view of the input when possible, otherwise a copy (NUMERIC type)
   */
  public INDArray reshapeNoCopy(INDArray input, INDArray shape) {
    NDValidation.validateNumerical("reshapeNoCopy", "input", input);
    NDValidation.validateNumerical("reshapeNoCopy", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new ReshapeNoCopy(input, shape, false));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Root Mean Square Layer Normalization (RMSNorm):
   *
   * output = input * rsqrt(mean(input^2, axis=-1) + epsilon) * gamma
   *
   * If gamma is not provided, only RMS normalization is applied.
   *
   * @param input Input variable (NUMERIC type)
   * @param gamma Scale/gain vector (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output RMS normalized output (NUMERIC type)
   */
  public INDArray rmsNorm(INDArray input, INDArray gamma, double epsilon) {
    NDValidation.validateNumerical("rmsNorm", "input", input);
    if (gamma != null) {
      NDValidation.validateNumerical("rmsNorm", "gamma", gamma);
    }
    INDArray[] __tmp = Nd4j.exec(new RmsNorm(input, gamma, epsilon));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Root Mean Square Layer Normalization (RMSNorm):
   *
   * output = input * rsqrt(mean(input^2, axis=-1) + epsilon) * gamma
   *
   * If gamma is not provided, only RMS normalization is applied.
   *
   * @param input Input variable (NUMERIC type)
   * @param gamma Scale/gain vector (NUMERIC type)
   * @return output RMS normalized output (NUMERIC type)
   */
  public INDArray rmsNorm(INDArray input, INDArray gamma) {
    NDValidation.validateNumerical("rmsNorm", "input", input);
    if (gamma != null) {
      NDValidation.validateNumerical("rmsNorm", "gamma", gamma);
    }
    INDArray[] __tmp = Nd4j.exec(new RmsNorm(input, gamma, 1.0E-5));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Root Mean Square Layer Normalization (RMSNorm):
   *
   * output = input * rsqrt(mean(input^2, axis=-1) + epsilon) * gamma
   *
   * If gamma is not provided, only RMS normalization is applied.
   *
   * @param input Input variable (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output RMS normalized output (NUMERIC type)
   */
  public INDArray rmsNorm(INDArray input, double epsilon) {
    NDValidation.validateNumerical("rmsNorm", "input", input);
    INDArray[] __tmp = Nd4j.exec(new RmsNorm(input, null, epsilon));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Root Mean Square Layer Normalization (RMSNorm):
   *
   * output = input * rsqrt(mean(input^2, axis=-1) + epsilon) * gamma
   *
   * If gamma is not provided, only RMS normalization is applied.
   *
   * @param input Input variable (NUMERIC type)
   * @return output RMS normalized output (NUMERIC type)
   */
  public INDArray rmsNorm(INDArray input) {
    NDValidation.validateNumerical("rmsNorm", "input", input);
    INDArray[] __tmp = Nd4j.exec(new RmsNorm(input, null, 1.0E-5));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * RmsNorm backward pass (no gamma): gradient with respect to input.
   *
   * @param input Input variable (NUMERIC type)
   * @param gradOut Gradient at the output (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return gradInput Gradient with respect to input (NUMERIC type)
   */
  public INDArray rmsNormBp(INDArray input, INDArray gradOut, double epsilon) {
    NDValidation.validateNumerical("rmsNormBp", "input", input);
    NDValidation.validateNumerical("rmsNormBp", "gradOut", gradOut);
    INDArray[] __tmp = Nd4j.exec(new RmsNormBp(input, gradOut, epsilon));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused RMSNorm + Linear (MatMul) operation:
   * Computes matmul(rms_norm(x, gamma, eps), W) without materializing the intermediate
   * normalized tensor. Common in transformer models where RMSNorm feeds directly into
   * Q/K/V projections or FFN layers.
   *
   * @param input Input variable [batch, ..., features] (NUMERIC type)
   * @param gamma RMSNorm scale weights [features] (NUMERIC type)
   * @param weights Weight matrix [features, outFeatures] (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output Result of rms_norm(input, gamma, eps) @ weights (NUMERIC type)
   */
  public INDArray rmsNormLinear(INDArray input, INDArray gamma, INDArray weights, double epsilon) {
    NDValidation.validateNumerical("rmsNormLinear", "input", input);
    NDValidation.validateNumerical("rmsNormLinear", "gamma", gamma);
    NDValidation.validateNumerical("rmsNormLinear", "weights", weights);
    INDArray[] __tmp = Nd4j.exec(new RmsNormLinear(input, gamma, weights, epsilon));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused RMSNorm + Linear (MatMul) operation:
   * Computes matmul(rms_norm(x, gamma, eps), W) without materializing the intermediate
   * normalized tensor. Common in transformer models where RMSNorm feeds directly into
   * Q/K/V projections or FFN layers.
   *
   * @param input Input variable [batch, ..., features] (NUMERIC type)
   * @param gamma RMSNorm scale weights [features] (NUMERIC type)
   * @param weights Weight matrix [features, outFeatures] (NUMERIC type)
   * @return output Result of rms_norm(input, gamma, eps) @ weights (NUMERIC type)
   */
  public INDArray rmsNormLinear(INDArray input, INDArray gamma, INDArray weights) {
    NDValidation.validateNumerical("rmsNormLinear", "input", input);
    NDValidation.validateNumerical("rmsNormLinear", "gamma", gamma);
    NDValidation.validateNumerical("rmsNormLinear", "weights", weights);
    INDArray[] __tmp = Nd4j.exec(new RmsNormLinear(input, gamma, weights, 1.0E-6));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Applies Rotary Position Embedding (RoPE) to the input tensor.
   * Encodes position information by rotating pairs of dimensions in the input.
   *
   * @param input Input tensor [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   * @param mode RoPE mode (default 0)
   * @param nPast Number of past tokens (default 0)
   * @param nDims Dimension subset for rotation (default last dim)
   * @param freqBase Frequency base (default 10000.0)
   * @param freqScale Frequency scale (default 1.0)
   * @return output Output with rotary position embeddings applied (NUMERIC type)
   */
  public INDArray rope(INDArray input, int mode, int nPast, int nDims, double freqBase,
      double freqScale) {
    NDValidation.validateNumerical("rope", "input", input);
    INDArray[] __tmp = Nd4j.exec(new RoPE(input, mode, nPast, nDims, freqBase, freqScale));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Row-parallel linear layer for tensor parallelism.
   * Splits weight rows across tensor parallel ranks.
   *
   * @param input Input tensor (NUMERIC type)
   * @param weight Weight matrix (NUMERIC type)
   * @param tpRank Tensor parallel rank
   * @param tpSize Tensor parallel world size
   * @param reduceOutput Whether to all-reduce output
   * @return output Row-parallel linear output (NUMERIC type)
   */
  public INDArray rowParallelLinear(INDArray input, INDArray weight, int tpRank, int tpSize,
      boolean reduceOutput) {
    NDValidation.validateNumerical("rowParallelLinear", "input", input);
    NDValidation.validateNumerical("rowParallelLinear", "weight", weight);
    INDArray[] __tmp = Nd4j.exec(new RowParallelLinear(input, weight, tpRank, tpSize, reduceOutput));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * RWKV-6 WKV recurrence (linear attention with per-row time-decay and an
   * additive time-first bonus).
   *
   * Per time step t, per state row r:
   *   state_t[r, c] = td[r] * state_{t-1}[r, c] + k[r] * v[c]
   *   y_t[c]        = sum_r ( r_t[r] * state_t[r, c] + tf[r] * k[r] * v[c] )
   *
   * Unlike mamba2_ssm/gated_delta_rule, td is a per-row vector rather than a
   * single shared scalar decay, and tf is an output-only additive bonus that
   * never participates in the state update itself.
   *
   * State shape: [batch, numHeads, stateDim, stateDim].
   *
   * @param k Key tensor [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param v Value tensor [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param r Receptance tensor [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param tf Time-first bonus [numHeads, stateDim], folded additively into the output only (NUMERIC type)
   * @param td Time-decay [batch, seqLen, numHeads, stateDim], applied per state row (NUMERIC type)
   * @param state Initial recurrent state [batch, numHeads, stateDim, stateDim] (NUMERIC type)
   * @return output WKV output [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @return stateOut Final recurrent state [batch, numHeads, stateDim, stateDim] (NUMERIC type)
   */
  public INDArray[] rwkvWkv6(INDArray k, INDArray v, INDArray r, INDArray tf, INDArray td,
      INDArray state) {
    NDValidation.validateNumerical("rwkvWkv6", "k", k);
    NDValidation.validateNumerical("rwkvWkv6", "v", v);
    NDValidation.validateNumerical("rwkvWkv6", "r", r);
    NDValidation.validateNumerical("rwkvWkv6", "tf", tf);
    NDValidation.validateNumerical("rwkvWkv6", "td", td);
    NDValidation.validateNumerical("rwkvWkv6", "state", state);
    return Nd4j.exec(new RwkvWkv6(k, v, r, tf, td, state));
  }

  /**
   * RWKV-7 WKV recurrence, a generalized delta rule.
   *
   * Per time step t, per state row r, an independent state-feeding
   * pre-reduction folds the pre-update state across rows before the update
   * combines two outer-product terms:
   *   sa[c]         = sum_i ( a[i] * state_{t-1}[i, c] )
   *   state_t[r, c] = w[r] * state_{t-1}[r, c] + k[r] * v[c] + b[r] * sa[c]
   *   y_t[c]        = sum_r ( r_t[r] * state_t[r, c] )
   *
   * Unlike RWKV-6, the output reads the post-update state and there is no
   * additive output bonus term.
   *
   * State shape: [batch, numHeads, stateDim, stateDim].
   *
   * @param r Receptance tensor [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param w Per-row decay tensor [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param k Key tensor [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param v Value tensor [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param a State-feeding pre-reduction weight [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param b Second update-term row weight [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param state Initial recurrent state [batch, numHeads, stateDim, stateDim] (NUMERIC type)
   * @return output WKV output [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @return stateOut Final recurrent state [batch, numHeads, stateDim, stateDim] (NUMERIC type)
   */
  public INDArray[] rwkvWkv7(INDArray r, INDArray w, INDArray k, INDArray v, INDArray a, INDArray b,
      INDArray state) {
    NDValidation.validateNumerical("rwkvWkv7", "r", r);
    NDValidation.validateNumerical("rwkvWkv7", "w", w);
    NDValidation.validateNumerical("rwkvWkv7", "k", k);
    NDValidation.validateNumerical("rwkvWkv7", "v", v);
    NDValidation.validateNumerical("rwkvWkv7", "a", a);
    NDValidation.validateNumerical("rwkvWkv7", "b", b);
    NDValidation.validateNumerical("rwkvWkv7", "state", state);
    return Nd4j.exec(new RwkvWkv7(r, w, k, v, a, b, state));
  }

  /**
   * Elementwise scalar multiply: out = x * scale.
   *
   * @param x Input variable (NUMERIC type)
   * @param scale Scalar multiplier
   * @return output x * scale (NUMERIC type)
   */
  public INDArray scale(INDArray x, double scale) {
    NDValidation.validateNumerical("scale", "x", x);
    INDArray[] __tmp = Nd4j.exec(new Scale(x, scale));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Elementwise scalar multiply: out = x * scale.
   *
   * @param x Input variable (NUMERIC type)
   * @return output x * scale (NUMERIC type)
   */
  public INDArray scale(INDArray x) {
    NDValidation.validateNumerical("scale", "x", x);
    INDArray[] __tmp = Nd4j.exec(new Scale(x, 1.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Selective scan (S6/Mamba) operation for state space models. Consumes the
   * discretized SSM inputs x, a, b, c, d (and an optional initial hidden state h0).
   *
   * @param x Input sequence [B, L, D] (NUMERIC type)
   * @param a Discretized state transition [B, L, S] (NUMERIC type)
   * @param b Input projection [B, L, S] (NUMERIC type)
   * @param c Output projection [B, L, S] (NUMERIC type)
   * @param d Skip connection weight [D] (NUMERIC type)
   * @param h0 Optional initial hidden state [B, D, S] (may be null) (NUMERIC type)
   * @return output Selective scan output [B, L, D] (NUMERIC type)
   */
  public INDArray selectiveScan(INDArray x, INDArray a, INDArray b, INDArray c, INDArray d,
      INDArray h0) {
    NDValidation.validateNumerical("selectiveScan", "x", x);
    NDValidation.validateNumerical("selectiveScan", "a", a);
    NDValidation.validateNumerical("selectiveScan", "b", b);
    NDValidation.validateNumerical("selectiveScan", "c", c);
    NDValidation.validateNumerical("selectiveScan", "d", d);
    if (h0 != null) {
      NDValidation.validateNumerical("selectiveScan", "h0", h0);
    }
    INDArray[] __tmp = Nd4j.exec(new SelectiveScan(x, a, b, c, d, h0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Selective scan (S6/Mamba) operation for state space models. Consumes the
   * discretized SSM inputs x, a, b, c, d (and an optional initial hidden state h0).
   *
   * @param x Input sequence [B, L, D] (NUMERIC type)
   * @param a Discretized state transition [B, L, S] (NUMERIC type)
   * @param b Input projection [B, L, S] (NUMERIC type)
   * @param c Output projection [B, L, S] (NUMERIC type)
   * @param d Skip connection weight [D] (NUMERIC type)
   * @return output Selective scan output [B, L, D] (NUMERIC type)
   */
  public INDArray selectiveScan(INDArray x, INDArray a, INDArray b, INDArray c, INDArray d) {
    NDValidation.validateNumerical("selectiveScan", "x", x);
    NDValidation.validateNumerical("selectiveScan", "a", a);
    NDValidation.validateNumerical("selectiveScan", "b", b);
    NDValidation.validateNumerical("selectiveScan", "c", c);
    NDValidation.validateNumerical("selectiveScan", "d", d);
    INDArray[] __tmp = Nd4j.exec(new SelectiveScan(x, a, b, c, d, null));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise SeLU function - Scaled exponential Lineal Unit: see <a href="https://arxiv.org/abs/1706.02515">Self-Normalizing Neural Networks</a>
   *
   * out[i] = scale * in[i] if in[i] &gt; 0, or scale * alpha * (exp(in[i])-1) if in[i] &lt;= 0
   * Uses default scale and alpha values.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray selu(INDArray x) {
    NDValidation.validateNumerical("selu", "x", x);
    INDArray[] __tmp = Nd4j.exec(new SELU(x));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * SELU backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray seluBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("seluBp", "x", x);
    NDValidation.validateNumerical("seluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new SeluBp(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Shared KV Attention (Gemma 4).
   *
   * Grouped-query attention where K/V come from a donor layer rather than
   * being projected from the current hidden state. The last N layers reuse
   * K/V tensors produced by an earlier layer (the last non-shared layer of
   * the same attention type: sliding or full). This reduces memory and
   * compute with minimal quality impact.
   *
   * Supports causal masking and optional sliding window for local attention.
   *
   * @param query Query [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param sharedKey Key from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param sharedValue Value from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param mask Attention mask [batch, 1, seqLen, kvSeqLen] (NUMERIC type)
   * @param numHeads Number of query heads
   * @param numKvHeads Number of key-value heads (for GQA)
   * @param causal Causal masking (0=bidirectional, 1=causal)
   * @param slidingWindowSize Sliding window size (0=disabled)
   * @param scale Attention scale (0=auto: 1/sqrt(headDim))
   * @return output Attention output [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray sharedKvAttention(INDArray query, INDArray sharedKey, INDArray sharedValue,
      INDArray mask, int numHeads, int numKvHeads, int causal, int slidingWindowSize,
      double scale) {
    NDValidation.validateNumerical("sharedKvAttention", "query", query);
    NDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    NDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    if (mask != null) {
      NDValidation.validateNumerical("sharedKvAttention", "mask", mask);
    }
    INDArray[] __tmp = Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue, mask, numHeads, numKvHeads, causal, slidingWindowSize, scale));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Shared KV Attention (Gemma 4).
   *
   * Grouped-query attention where K/V come from a donor layer rather than
   * being projected from the current hidden state. The last N layers reuse
   * K/V tensors produced by an earlier layer (the last non-shared layer of
   * the same attention type: sliding or full). This reduces memory and
   * compute with minimal quality impact.
   *
   * Supports causal masking and optional sliding window for local attention.
   *
   * @param query Query [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param sharedKey Key from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param sharedValue Value from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param numHeads Number of query heads
   * @param numKvHeads Number of key-value heads (for GQA)
   * @return output Attention output [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray sharedKvAttention(INDArray query, INDArray sharedKey, INDArray sharedValue,
      int numHeads, int numKvHeads) {
    NDValidation.validateNumerical("sharedKvAttention", "query", query);
    NDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    NDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    INDArray[] __tmp = Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue, null, numHeads, numKvHeads, 1, 0, 0.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Shared KV Attention (Gemma 4).
   *
   * Grouped-query attention where K/V come from a donor layer rather than
   * being projected from the current hidden state. The last N layers reuse
   * K/V tensors produced by an earlier layer (the last non-shared layer of
   * the same attention type: sliding or full). This reduces memory and
   * compute with minimal quality impact.
   *
   * Supports causal masking and optional sliding window for local attention.
   *
   * @param query Query [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param sharedKey Key from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param sharedValue Value from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param mask Attention mask [batch, 1, seqLen, kvSeqLen] (NUMERIC type)
   * @param numHeads Number of query heads
   * @param numKvHeads Number of key-value heads (for GQA)
   * @return output Attention output [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray sharedKvAttention(INDArray query, INDArray sharedKey, INDArray sharedValue,
      INDArray mask, int numHeads, int numKvHeads) {
    NDValidation.validateNumerical("sharedKvAttention", "query", query);
    NDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    NDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    if (mask != null) {
      NDValidation.validateNumerical("sharedKvAttention", "mask", mask);
    }
    INDArray[] __tmp = Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue, mask, numHeads, numKvHeads, 1, 0, 0.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Shared KV Attention (Gemma 4).
   *
   * Grouped-query attention where K/V come from a donor layer rather than
   * being projected from the current hidden state. The last N layers reuse
   * K/V tensors produced by an earlier layer (the last non-shared layer of
   * the same attention type: sliding or full). This reduces memory and
   * compute with minimal quality impact.
   *
   * Supports causal masking and optional sliding window for local attention.
   *
   * @param query Query [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param sharedKey Key from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param sharedValue Value from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param mask Attention mask [batch, 1, seqLen, kvSeqLen] (NUMERIC type)
   * @param numHeads Number of query heads
   * @param numKvHeads Number of key-value heads (for GQA)
   * @param causal Causal masking (0=bidirectional, 1=causal)
   * @param slidingWindowSize Sliding window size (0=disabled)
   * @return output Attention output [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray sharedKvAttention(INDArray query, INDArray sharedKey, INDArray sharedValue,
      INDArray mask, int numHeads, int numKvHeads, int causal, int slidingWindowSize) {
    NDValidation.validateNumerical("sharedKvAttention", "query", query);
    NDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    NDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    if (mask != null) {
      NDValidation.validateNumerical("sharedKvAttention", "mask", mask);
    }
    INDArray[] __tmp = Nd4j.exec(new SharedKvAttention(query, sharedKey, sharedValue, mask, numHeads, numKvHeads, causal, slidingWindowSize, 0.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise sigmoid function: out[i] = 1.0/(1+exp(-in[i]))
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray sigmoid(INDArray x) {
    NDValidation.validateNumerical("sigmoid", "x", x);
    INDArray[] __tmp = Nd4j.exec(new Sigmoid(x));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Sigmoid backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray sigmoidBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("sigmoidBp", "x", x);
    NDValidation.validateNumerical("sigmoidBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new SigmoidDerivative(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise sigmoid function derivative: dL/dIn given input and dL/dOut
   *
   * @param x Input Variable (NUMERIC type)
   * @param wrt Gradient at the output - dL/dOut. Must have same shape as the input (NUMERIC type)
   * @return output Output (gradient at input of sigmoid) (NUMERIC type)
   */
  public INDArray sigmoidDerivative(INDArray x, INDArray wrt) {
    NDValidation.validateNumerical("sigmoidDerivative", "x", x);
    NDValidation.validateNumerical("sigmoidDerivative", "wrt", wrt);
    INDArray[] __tmp = Nd4j.exec(new SigmoidDerivative(x, wrt));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * SiLU (Sigmoid Linear Unit) activation function, also known as Swish.
   * Computes f(x) = x * sigmoid(x).
   *
   * @param input Input tensor (NUMERIC type)
   * @return output SiLU(x) = x * sigmoid(x) (NUMERIC type)
   */
  public INDArray silu(INDArray input) {
    NDValidation.validateNumerical("silu", "input", input);
    INDArray[] __tmp = Nd4j.exec(new SiLU(input));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * SiLU (x * sigmoid(x)) backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray siluBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("siluBp", "x", x);
    NDValidation.validateNumerical("siluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new SiLUBp(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused Skip (Residual Add) + RMS Normalization:
   *   hidden = input + skip [+ bias]
   *   output = hidden * rsqrt(mean(hidden^2) + eps) * gamma
   *
   * @param input Input variable [batch, ..., features] (NUMERIC type)
   * @param skip Residual/skip connection variable [batch, ..., features] (NUMERIC type)
   * @param gamma Scale/gain vector [features] (NUMERIC type)
   * @param bias Bias vector [features] (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output Fused skip + RMS normalized output (NUMERIC type)
   */
  public INDArray skipRmsNorm(INDArray input, INDArray skip, INDArray gamma, INDArray bias,
      double epsilon) {
    NDValidation.validateNumerical("skipRmsNorm", "input", input);
    NDValidation.validateNumerical("skipRmsNorm", "skip", skip);
    NDValidation.validateNumerical("skipRmsNorm", "gamma", gamma);
    if (bias != null) {
      NDValidation.validateNumerical("skipRmsNorm", "bias", bias);
    }
    INDArray[] __tmp = Nd4j.exec(new SkipRmsNorm(input, skip, gamma, bias, epsilon));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Fused Skip (Residual Add) + RMS Normalization:
   *   hidden = input + skip [+ bias]
   *   output = hidden * rsqrt(mean(hidden^2) + eps) * gamma
   *
   * @param input Input variable [batch, ..., features] (NUMERIC type)
   * @param skip Residual/skip connection variable [batch, ..., features] (NUMERIC type)
   * @param gamma Scale/gain vector [features] (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output Fused skip + RMS normalized output (NUMERIC type)
   */
  public INDArray skipRmsNorm(INDArray input, INDArray skip, INDArray gamma, double epsilon) {
    NDValidation.validateNumerical("skipRmsNorm", "input", input);
    NDValidation.validateNumerical("skipRmsNorm", "skip", skip);
    NDValidation.validateNumerical("skipRmsNorm", "gamma", gamma);
    INDArray[] __tmp = Nd4j.exec(new SkipRmsNorm(input, skip, gamma, null, epsilon));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Sliding Window Attention - Efficient attention for long sequences.
   *
   * Each token only attends to a fixed window of previous tokens, enabling
   * efficient processing of very long sequences. Used in Mistral and other
   * modern LLMs for handling long contexts.
   *
   * Benefits:
   * - O(N * windowSize) complexity instead of O(N^2)
   * - Memory efficient for long sequences
   * - Supports very long context lengths (e.g., 32K with 4K window)
   *
   * The attention mask is automatically applied to restrict each position
   * to only attend to positions within [pos - windowSize, pos].
   *
   * @param query Query tensor. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param key Key tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param value Value tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param windowSize Sliding window size - tokens can only attend to this many previous positions
   * @param numHeads Number of query attention heads
   * @param numKvHeads Number of KV heads (0 = same as numHeads)
   * @param scale Scaling factor. 0 = auto (1/sqrt(headDim))
   * @return output Attention output. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public INDArray slidingWindowAttention(INDArray query, INDArray key, INDArray value,
      int windowSize, int numHeads, int numKvHeads, double scale) {
    NDValidation.validateNumerical("slidingWindowAttention", "query", query);
    NDValidation.validateNumerical("slidingWindowAttention", "key", key);
    NDValidation.validateNumerical("slidingWindowAttention", "value", value);
    INDArray[] __tmp = Nd4j.exec(new SlidingWindowAttention(query, key, value, windowSize, numHeads, numKvHeads, scale));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * SmoothQuant: migrates quantization difficulty from activations to weights.
   *
   * @param input Input tensor (NUMERIC type)
   * @param smoothScale Smooth quantization scale (NUMERIC type)
   * @return output Smoothly quantized output (NUMERIC type)
   */
  public INDArray smoothQuant(INDArray input, INDArray smoothScale) {
    NDValidation.validateNumerical("smoothQuant", "input", input);
    NDValidation.validateNumerical("smoothQuant", "smoothScale", smoothScale);
    INDArray[] __tmp = Nd4j.exec(new SmoothQuant(input, smoothScale));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * SoftPlus backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray softPlusBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("softPlusBp", "x", x);
    NDValidation.validateNumerical("softPlusBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new SoftPlusBp(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * SoftSign backward pass: dOut/dIn given input and gradient at output. Distinct from
   * softSignDerivative, which takes only the input (local derivative, no gradient).
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray softSignBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("softSignBp", "x", x);
    NDValidation.validateNumerical("softSignBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new SoftSignBp(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Softmax activation, along the specified dimension
   *
   * @param x Input (NUMERIC type)
   * @param dimension Dimension along which to apply softmax
   * @return output Output variable (NUMERIC type)
   */
  public INDArray softmax(INDArray x, int dimension) {
    NDValidation.validateNumerical("softmax", "x", x);
    INDArray[] __tmp = Nd4j.exec(new SoftMax(x, dimension));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Softmax activation, along the specified dimension
   *
   * @param x Input (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray softmax(INDArray x) {
    NDValidation.validateNumerical("softmax", "x", x);
    INDArray[] __tmp = Nd4j.exec(new SoftMax(x, -1));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise softplus function: out = log(exp(x) + 1)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray softplus(INDArray x) {
    NDValidation.validateNumerical("softplus", "x", x);
    INDArray[] __tmp = Nd4j.exec(new SoftPlus(x));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise softsign function: out = x / (abs(x) + 1)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray softsign(INDArray x) {
    NDValidation.validateNumerical("softsign", "x", x);
    return Nd4j.exec(new SoftSign(x));
  }

  /**
   * Element-wise derivative (dOut/dIn) of the softsign function softsign(INDArray)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output (NUMERIC type)
   */
  public INDArray softsignDerivative(INDArray x) {
    NDValidation.validateNumerical("softsignDerivative", "x", x);
    return Nd4j.exec(new SoftSignDerivative(x));
  }

  /**
   * Sampled speculative verification (ADR-0188): accept draft r iff
   * u_r &lt; min(1, p_r(d_r) / q_r(d_r)); the first rejection ends the window; the emitted
   * token is the index-order draw over the normalized residual max(0, p_a - q_a) of the
   * rejected row, or over p_K when every draft was accepted. The committed sequence is
   * distributed exactly as K+1 non-speculative samples from p, for any drafter. The
   * uniforms are the decode sampler's Philox rows base + r / base + K, drawn inside the
   * op from the root seed.
   *
   * @param targetProbs The processed target distributions [1, K+1, vocab] (FLOAT; row r judges draft r, row K is the bonus row). (NUMERIC type)
   * @param draftTokenIds The drafts [K] of any integer type (INT64 / UINT64 included); the first negative id ends the proposal early, an unsigned id {@code >= 2^63} saturates beyond every vocab and is rejected. (LONG type)
   * @param rootSeed The resolved step root of the decode sampler's Philox stream (positive).
   * @param rowBase The accept-test stream row (default 1: rows base + r for the K+1 tests, base + K for the single draw).
   * @return tokens INT64 [1, K+1]: accepted drafts at [0, accepted), the residual / bonus token at index accepted, -1 after that. (LONG type)
   * @return accepted INT64 [1]: the number of accepted DRAFT tokens (excludes the residual / bonus token). (LONG type)
   */
  public INDArray[] speculativeVerify(INDArray targetProbs, INDArray draftTokenIds, long rootSeed,
      long rowBase) {
    NDValidation.validateNumerical("speculativeVerify", "targetProbs", targetProbs);
    NDValidation.validateInteger("speculativeVerify", "draftTokenIds", draftTokenIds);
    return Nd4j.exec(new SpeculativeVerify(targetProbs, null, draftTokenIds, rootSeed, rowBase));
  }

  /**
   * Sampled speculative verification (ADR-0188): accept draft r iff
   * u_r &lt; min(1, p_r(d_r) / q_r(d_r)); the first rejection ends the window; the emitted
   * token is the index-order draw over the normalized residual max(0, p_a - q_a) of the
   * rejected row, or over p_K when every draft was accepted. The committed sequence is
   * distributed exactly as K+1 non-speculative samples from p, for any drafter. The
   * uniforms are the decode sampler's Philox rows base + r / base + K, drawn inside the
   * op from the root seed.
   *
   * @param targetProbs The processed target distributions [1, K+1, vocab] (FLOAT; row r judges draft r, row K is the bonus row). (NUMERIC type)
   * @param draftProbs Optional draft distributions [1, K, vocab] of the same dtype; absent when the drafts are deterministic proposals (point masses). (NUMERIC type)
   * @param draftTokenIds The drafts [K] of any integer type (INT64 / UINT64 included); the first negative id ends the proposal early, an unsigned id {@code >= 2^63} saturates beyond every vocab and is rejected. (LONG type)
   * @param rootSeed The resolved step root of the decode sampler's Philox stream (positive).
   * @param rowBase The accept-test stream row (default 1: rows base + r for the K+1 tests, base + K for the single draw).
   * @return tokens INT64 [1, K+1]: accepted drafts at [0, accepted), the residual / bonus token at index accepted, -1 after that. (LONG type)
   * @return accepted INT64 [1]: the number of accepted DRAFT tokens (excludes the residual / bonus token). (LONG type)
   */
  public INDArray[] speculativeVerify(INDArray targetProbs, INDArray draftProbs,
      INDArray draftTokenIds, long rootSeed, long rowBase) {
    NDValidation.validateNumerical("speculativeVerify", "targetProbs", targetProbs);
    if (draftProbs != null) {
      NDValidation.validateNumerical("speculativeVerify", "draftProbs", draftProbs);
    }
    NDValidation.validateInteger("speculativeVerify", "draftTokenIds", draftTokenIds);
    return Nd4j.exec(new SpeculativeVerify(targetProbs, draftProbs, draftTokenIds, rootSeed, rowBase));
  }

  /**
   * Squared ReLU activation function: out = max(0, x)^2.
   * Used in Nemotron and other NVIDIA model architectures.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray squaredRelu(INDArray x) {
    NDValidation.validateNumerical("squaredRelu", "x", x);
    INDArray[] __tmp = Nd4j.exec(new SquaredReLU(x));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Squared ReLU backward pass: dIn = dOut * 2 * x * (x &gt; 0).
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray squaredReluBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("squaredReluBp", "x", x);
    NDValidation.validateNumerical("squaredReluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new SquaredReLUBp(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * SwiGLU gated activation: splits the last dimension in half into gate/up and computes
   * SiLU(gate) * up.
   *
   * @param x Input variable; last dimension must be even (NUMERIC type)
   * @return output SiLU(x[...,:half]) * x[...,half:] (NUMERIC type)
   */
  public INDArray swiglu(INDArray x) {
    NDValidation.validateNumerical("swiglu", "x", x);
    INDArray[] __tmp = Nd4j.exec(new SwiGLU(x));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Element-wise "swish" function: out = x * sigmoid(b*x) with b=1.0
   * See: <a href="https://arxiv.org/abs/1710.05941">https://arxiv.org/abs/1710.05941</a>
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray swish(INDArray x) {
    NDValidation.validateNumerical("swish", "x", x);
    return Nd4j.exec(new Swish(x));
  }

  /**
   * Fused Swish-Mul: computes swish(input) * gate in a single kernel.
   * Used in SwiGLU and similar gated architectures.
   *
   * @param input Input tensor (NUMERIC type)
   * @param gate Gate tensor (NUMERIC type)
   * @return output swish(input) * gate (NUMERIC type)
   */
  public INDArray swishMul(INDArray input, INDArray gate) {
    NDValidation.validateNumerical("swishMul", "input", input);
    NDValidation.validateNumerical("swishMul", "gate", gate);
    INDArray[] __tmp = Nd4j.exec(new SwishMul(input, gate));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Elementwise tanh (hyperbolic tangent) operation: out = tanh(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray tanh(INDArray x) {
    NDValidation.validateNumerical("tanh", "x", x);
    return Nd4j.exec(new Tanh(x));
  }

  /**
   * Tanh backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray tanhBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("tanhBp", "x", x);
    NDValidation.validateNumerical("tanhBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new TanhDerivative(x, gradient));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Thresholded ReLU activation: out = x if x &gt; cutoff, 0 otherwise.
   *
   * @param x Input variable (NUMERIC type)
   * @param cutoff Cutoff value, below which values are set to 0
   * @return output Output variable (NUMERIC type)
   */
  public INDArray thresholdedRelu(INDArray x, double cutoff) {
    NDValidation.validateNumerical("thresholdedRelu", "x", x);
    INDArray[] __tmp = Nd4j.exec(new ThresholdRelu(x, cutoff));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Thresholded ReLU activation: out = x if x &gt; cutoff, 0 otherwise.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray thresholdedRelu(INDArray x) {
    NDValidation.validateNumerical("thresholdedRelu", "x", x);
    INDArray[] __tmp = Nd4j.exec(new ThresholdRelu(x, 0.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Thresholded ReLU backward pass: dOut/dIn given input, gradient at output and cutoff theta.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @param theta Cutoff value
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray thresholdedReluBp(INDArray x, INDArray gradient, double theta) {
    NDValidation.validateNumerical("thresholdedReluBp", "x", x);
    NDValidation.validateNumerical("thresholdedReluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new ThresholdReluBp(x, gradient, theta));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Thresholded ReLU backward pass: dOut/dIn given input, gradient at output and cutoff theta.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public INDArray thresholdedReluBp(INDArray x, INDArray gradient) {
    NDValidation.validateNumerical("thresholdedReluBp", "x", x);
    NDValidation.validateNumerical("thresholdedReluBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new ThresholdReluBp(x, gradient, 0.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Token sampling for LLM inference.
   *
   * Full sampling pipeline in a single native GPU call:
   *   temperature scaling -&gt; top-K filtering -&gt; softmax -&gt; top-P filtering -&gt; sample/argmax
   *
   * For greedy decoding (temperature=0 or no top-k/top-p), performs GPU-side argmax
   * with shared-memory reduction — avoids transferring the full logits tensor to host.
   *
   * Supports rank 1 [vocabSize], rank 2 [batch, vocabSize], and rank 3
   * [batch, seqLen, vocabSize] inputs. For rank 3, the last sequence position
   * is automatically extracted for sampling.
   *
   * @param logits Logits tensor. Shape: [vocabSize], [batch, vocabSize], or [batch, seqLen, vocabSize]. For rank-3, samples from the last sequence position. (NUMERIC type)
   * @return output Sampled token indices. Shape: [batch] or scalar (LONG type)
   */
  public INDArray tokenSample(INDArray logits) {
    NDValidation.validateNumerical("tokenSample", "logits", logits);
    INDArray[] __tmp = Nd4j.exec(new TokenSample(logits, 0.0, 0, 0.0, 0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Token sampling for LLM inference.
   *
   * Full sampling pipeline in a single native GPU call:
   *   temperature scaling -&gt; top-K filtering -&gt; softmax -&gt; top-P filtering -&gt; sample/argmax
   *
   * For greedy decoding (temperature=0 or no top-k/top-p), performs GPU-side argmax
   * with shared-memory reduction — avoids transferring the full logits tensor to host.
   *
   * Supports rank 1 [vocabSize], rank 2 [batch, vocabSize], and rank 3
   * [batch, seqLen, vocabSize] inputs. For rank 3, the last sequence position
   * is automatically extracted for sampling.
   *
   * @param logits Logits tensor. Shape: [vocabSize], [batch, vocabSize], or [batch, seqLen, vocabSize]. For rank-3, samples from the last sequence position. (NUMERIC type)
   * @param temperature Temperature for sampling. 0 = greedy (argmax)
   * @param topK Top-K filtering: keep only top K logits. 0 = disabled
   * @param topP Top-P (nucleus) filtering threshold. 0 = disabled
   * @param seed Random seed for sampling. A positive seed fixes the draw; otherwise it comes from the generator of the execution context and advances it
   * @return output Sampled token indices. Shape: [batch] or scalar (LONG type)
   */
  public INDArray tokenSample(INDArray logits, double temperature, int topK, double topP,
      long seed) {
    NDValidation.validateNumerical("tokenSample", "logits", logits);
    INDArray[] __tmp = Nd4j.exec(new TokenSample(logits, temperature, topK, topP, seed));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * The processed probability rows of the token_sample pipeline (ADR-0188):
   * temperature scaling -&gt; top-K with ties kept -&gt; softmax -&gt; top-P with ties kept,
   * stored per row as the kept weights renormalized over the kept tokens. A masked
   * column weighs exactly 0. Sampling a token by inverse CDF over this row with a
   * uniform in [0,1) is exactly what token_sample's draw does, which is why
   * speculativeVerify's target rows and a stochastic drafter's rows are these rows.
   *
   * @param logits Logits tensor. Shape: [vocabSize], [batch, vocabSize], or [batch, seqLen, vocabSize]. For rank 3, the rows are the last sequence position. (NUMERIC type)
   * @param temperature Temperature for the distribution. 0 = greedy one-hot of the argmax
   * @param topK Top-K filtering: keep only the top K weights (ties kept). 0 = disabled
   * @param topP Top-P (nucleus) filtering threshold (ties kept). 0 = disabled
   * @return probabilities The kept weights renormalized over the kept tokens, FLOAT32 [rows, vocabSize] C order. A row that keeps nothing stores all zeros. (NUMERIC type)
   */
  public INDArray tokenSampleProbabilities(INDArray logits, double temperature, int topK,
      double topP) {
    NDValidation.validateNumerical("tokenSampleProbabilities", "logits", logits);
    INDArray[] __tmp = Nd4j.exec(new TokenSampleProbabilities(logits, null, temperature, topK, topP));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * The processed probability rows of the token_sample pipeline (ADR-0188):
   * temperature scaling -&gt; top-K with ties kept -&gt; softmax -&gt; top-P with ties kept,
   * stored per row as the kept weights renormalized over the kept tokens. A masked
   * column weighs exactly 0. Sampling a token by inverse CDF over this row with a
   * uniform in [0,1) is exactly what token_sample's draw does, which is why
   * speculativeVerify's target rows and a stochastic drafter's rows are these rows.
   *
   * @param logits Logits tensor. Shape: [vocabSize], [batch, vocabSize], or [batch, seqLen, vocabSize]. For rank 3, the rows are the last sequence position. (NUMERIC type)
   * @param tokenMask Optional packed INT32 allow-bitmask: a column whose bit is clear weighs exactly 0. [ceil(vocabSize/32)] shared by every row, or [rows, ceil(vocabSize/32)]. (INT type)
   * @param temperature Temperature for the distribution. 0 = greedy one-hot of the argmax
   * @param topK Top-K filtering: keep only the top K weights (ties kept). 0 = disabled
   * @param topP Top-P (nucleus) filtering threshold (ties kept). 0 = disabled
   * @return probabilities The kept weights renormalized over the kept tokens, FLOAT32 [rows, vocabSize] C order. A row that keeps nothing stores all zeros. (NUMERIC type)
   */
  public INDArray tokenSampleProbabilities(INDArray logits, INDArray tokenMask, double temperature,
      int topK, double topP) {
    NDValidation.validateNumerical("tokenSampleProbabilities", "logits", logits);
    if (tokenMask != null) {
      NDValidation.validateInteger("tokenSampleProbabilities", "tokenMask", tokenMask);
    }
    INDArray[] __tmp = Nd4j.exec(new TokenSampleProbabilities(logits, tokenMask, temperature, topK, topP));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Find values and indices for the largest k entries along the last dimension.<br>
   *
   * @param input Input data (NUMERIC type)
   * @param k The number of values to return
   * @param sorted Whether to return the values sorted or not
   * @return output the top k values in the input (NUMERIC type)
   * @return indices the indices of the top k values (NUMERIC type)
   */
  public INDArray[] topK(INDArray input, double k, boolean sorted) {
    NDValidation.validateNumerical("topK", "input", input);
    return Nd4j.exec(new TopK(input, k, sorted));
  }

  /**
   * TurboQuant asymmetric attention with compressed keys.
   *
   * Computes scaled dot-product attention using compressed key representations
   * from TurboQuant's two-stage quantization (ICLR 2026). The asymmetric inner
   * product estimator combines MSE reconstruction with QJL correction:
   *
   *   score(q, k) ≈ &lt;q, k_mse&gt; + ||r|| * sqrt(π/2)/m * &lt;S@q, signs&gt;
   *
   * Keys use full two-stage compression (MSE + QJL) for asymmetric attention.
   * Values use MSE-only decompression (error averages out in softmax-weighted sum).
   *
   * @param query Query tensor [B, H, Sq, D] (NUMERIC type)
   * @param kMse MSE-reconstructed keys [B, H, Sk, D] (NUMERIC type)
   * @param qjlSigns QJL sign bits [B, H, Sk, D] INT8 (INT type)
   * @param residualNorms Residual L2 norms [B, H, Sk] (NUMERIC type)
   * @param qjlMatrix QJL projection matrix [D, D] (NUMERIC type)
   * @param values Dequantized values [B, H, Sk, D] (NUMERIC type)
   * @param attentionMask Attention mask [B, 1, 1, Sk] (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param headDim Dimension per head
   * @param scale Attention scale (0 = auto: 1/sqrt(headDim))
   * @return output Attention output [B, H, Sq, D] (NUMERIC type)
   */
  public INDArray turboQuantAttention(INDArray query, INDArray kMse, INDArray qjlSigns,
      INDArray residualNorms, INDArray qjlMatrix, INDArray values, INDArray attentionMask,
      int numHeads, int headDim, double scale) {
    NDValidation.validateNumerical("turboQuantAttention", "query", query);
    NDValidation.validateNumerical("turboQuantAttention", "kMse", kMse);
    NDValidation.validateInteger("turboQuantAttention", "qjlSigns", qjlSigns);
    NDValidation.validateNumerical("turboQuantAttention", "residualNorms", residualNorms);
    NDValidation.validateNumerical("turboQuantAttention", "qjlMatrix", qjlMatrix);
    NDValidation.validateNumerical("turboQuantAttention", "values", values);
    NDValidation.validateNumerical("turboQuantAttention", "attentionMask", attentionMask);
    INDArray[] __tmp = Nd4j.exec(new TurboQuantAttention(query, kMse, qjlSigns, residualNorms, qjlMatrix, values, attentionMask, numHeads, headDim, scale));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * TurboQuant asymmetric attention with compressed keys.
   *
   * Computes scaled dot-product attention using compressed key representations
   * from TurboQuant's two-stage quantization (ICLR 2026). The asymmetric inner
   * product estimator combines MSE reconstruction with QJL correction:
   *
   *   score(q, k) ≈ &lt;q, k_mse&gt; + ||r|| * sqrt(π/2)/m * &lt;S@q, signs&gt;
   *
   * Keys use full two-stage compression (MSE + QJL) for asymmetric attention.
   * Values use MSE-only decompression (error averages out in softmax-weighted sum).
   *
   * @param query Query tensor [B, H, Sq, D] (NUMERIC type)
   * @param kMse MSE-reconstructed keys [B, H, Sk, D] (NUMERIC type)
   * @param qjlSigns QJL sign bits [B, H, Sk, D] INT8 (INT type)
   * @param residualNorms Residual L2 norms [B, H, Sk] (NUMERIC type)
   * @param qjlMatrix QJL projection matrix [D, D] (NUMERIC type)
   * @param values Dequantized values [B, H, Sk, D] (NUMERIC type)
   * @param attentionMask Attention mask [B, 1, 1, Sk] (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param headDim Dimension per head
   * @return output Attention output [B, H, Sq, D] (NUMERIC type)
   */
  public INDArray turboQuantAttention(INDArray query, INDArray kMse, INDArray qjlSigns,
      INDArray residualNorms, INDArray qjlMatrix, INDArray values, INDArray attentionMask,
      int numHeads, int headDim) {
    NDValidation.validateNumerical("turboQuantAttention", "query", query);
    NDValidation.validateNumerical("turboQuantAttention", "kMse", kMse);
    NDValidation.validateInteger("turboQuantAttention", "qjlSigns", qjlSigns);
    NDValidation.validateNumerical("turboQuantAttention", "residualNorms", residualNorms);
    NDValidation.validateNumerical("turboQuantAttention", "qjlMatrix", qjlMatrix);
    NDValidation.validateNumerical("turboQuantAttention", "values", values);
    NDValidation.validateNumerical("turboQuantAttention", "attentionMask", attentionMask);
    INDArray[] __tmp = Nd4j.exec(new TurboQuantAttention(query, kMse, qjlSigns, residualNorms, qjlMatrix, values, attentionMask, numHeads, headDim, 0.0));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * SAM-style Two-Way Cross Attention.
   * Bidirectional cross-attention where tokens attend to image features and
   * image features attend to tokens simultaneously:
   *   tokenOutput = softmax(tokenQ @ imageK^T * scale) @ imageV
   *   imageOutput = softmax(imageQ @ tokenK^T * scale) @ tokenV
   *
   * @param tokenQuery Token queries [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @param tokenKey Token keys [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @param tokenValue Token values [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @param imageQuery Image queries [batch, imageSeqLen, embedDim] (NUMERIC type)
   * @param imageKey Image keys [batch, imageSeqLen, embedDim] (NUMERIC type)
   * @param imageValue Image values [batch, imageSeqLen, embedDim] (NUMERIC type)
   * @param scale Attention scale factor (default: 1/sqrt(embedDim))
   * @return tokenOutput Attended token embeddings [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @return imageOutput Attended image embeddings [batch, imageSeqLen, embedDim] (NUMERIC type)
   */
  public INDArray[] twoWayCrossAttention(INDArray tokenQuery, INDArray tokenKey,
      INDArray tokenValue, INDArray imageQuery, INDArray imageKey, INDArray imageValue,
      double scale) {
    NDValidation.validateNumerical("twoWayCrossAttention", "tokenQuery", tokenQuery);
    NDValidation.validateNumerical("twoWayCrossAttention", "tokenKey", tokenKey);
    NDValidation.validateNumerical("twoWayCrossAttention", "tokenValue", tokenValue);
    NDValidation.validateNumerical("twoWayCrossAttention", "imageQuery", imageQuery);
    NDValidation.validateNumerical("twoWayCrossAttention", "imageKey", imageKey);
    NDValidation.validateNumerical("twoWayCrossAttention", "imageValue", imageValue);
    return Nd4j.exec(new TwoWayCrossAttention(tokenQuery, tokenKey, tokenValue, imageQuery, imageKey, imageValue, scale));
  }

  /**
   * SAM-style Two-Way Cross Attention.
   * Bidirectional cross-attention where tokens attend to image features and
   * image features attend to tokens simultaneously:
   *   tokenOutput = softmax(tokenQ @ imageK^T * scale) @ imageV
   *   imageOutput = softmax(imageQ @ tokenK^T * scale) @ tokenV
   *
   * @param tokenQuery Token queries [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @param tokenKey Token keys [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @param tokenValue Token values [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @param imageQuery Image queries [batch, imageSeqLen, embedDim] (NUMERIC type)
   * @param imageKey Image keys [batch, imageSeqLen, embedDim] (NUMERIC type)
   * @param imageValue Image values [batch, imageSeqLen, embedDim] (NUMERIC type)
   * @return tokenOutput Attended token embeddings [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @return imageOutput Attended image embeddings [batch, imageSeqLen, embedDim] (NUMERIC type)
   */
  public INDArray[] twoWayCrossAttention(INDArray tokenQuery, INDArray tokenKey,
      INDArray tokenValue, INDArray imageQuery, INDArray imageKey, INDArray imageValue) {
    NDValidation.validateNumerical("twoWayCrossAttention", "tokenQuery", tokenQuery);
    NDValidation.validateNumerical("twoWayCrossAttention", "tokenKey", tokenKey);
    NDValidation.validateNumerical("twoWayCrossAttention", "tokenValue", tokenValue);
    NDValidation.validateNumerical("twoWayCrossAttention", "imageQuery", imageQuery);
    NDValidation.validateNumerical("twoWayCrossAttention", "imageKey", imageKey);
    NDValidation.validateNumerical("twoWayCrossAttention", "imageValue", imageValue);
    return Nd4j.exec(new TwoWayCrossAttention(tokenQuery, tokenKey, tokenValue, imageQuery, imageKey, imageValue, 0.0));
  }

  /**
   * Typical-p (entropy-deviation) logit filter.
   *
   * Masks tokens whose information content -log(p) deviates most from the distribution
   * entropy H, keeping the most typical tokens (smallest |-log(p) - H|) until their
   * cumulative probability mass reaches typicalP. Masked positions are set to -inf.
   *
   * @param logits Logits tensor. Shape: [vocabSize] or [batch, vocabSize] (NUMERIC type)
   * @param typicalP Cumulative mass of the most-typical tokens to keep. 1.0 = off (no-op)
   * @return output Filtered logits (masked positions set to -inf). Same shape and type as input. (NUMERIC type)
   */
  public INDArray typicalPFilter(INDArray logits, double typicalP) {
    NDValidation.validateNumerical("typicalPFilter", "logits", logits);
    INDArray[] __tmp = Nd4j.exec(new TypicalPFilter(logits, typicalP));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Scatter vision embeddings into text embeddings at target token positions.
   *
   * Replaces positions in the text embedding sequence where the token ID
   * matches targetTokenId with sequential vision embeddings. Uses a two-pass
   * approach on CUDA (prefix sum + scatter) that runs entirely on device
   * with no host round-trips.
   *
   * Used by VLMs (SmolVLM2, Qwen3-VL, MiniCPM-V, LLaVA) to merge vision
   * encoder output into the language model's input embedding sequence.
   *
   * @param textEmbeddings Text token embeddings [batch, seqLen, hiddenDim] (NUMERIC type)
   * @param visionEmbeddings Vision token embeddings [batch, visionTokens, hiddenDim] (NUMERIC type)
   * @param tokenIds Token ID array [batch, seqLen] (INT type)
   * @param targetTokenId The token ID to replace with vision embeddings
   * @return output Merged embeddings [batch, seqLen, hiddenDim] (NUMERIC type)
   */
  public INDArray visionEmbeddingMerge(INDArray textEmbeddings, INDArray visionEmbeddings,
      INDArray tokenIds, long targetTokenId) {
    NDValidation.validateNumerical("visionEmbeddingMerge", "textEmbeddings", textEmbeddings);
    NDValidation.validateNumerical("visionEmbeddingMerge", "visionEmbeddings", visionEmbeddings);
    NDValidation.validateInteger("visionEmbeddingMerge", "tokenIds", tokenIds);
    INDArray[] __tmp = Nd4j.exec(new VisionEmbeddingMerge(textEmbeddings, visionEmbeddings, tokenIds, targetTokenId));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Swin window partition: splits NHWC images into non-overlapping square windows. winUnpart is the inverse.
   *
   * @param input Images [N, H, W, C], H and W divisible by the window size (NUMERIC type)
   * @param windowSize Side length w of each square window
   * @return output Windows [N*(H/w)*(W/w), w, w, C], ordered by image, window row, window column (NUMERIC type)
   */
  public INDArray winPart(INDArray input, int windowSize) {
    NDValidation.validateNumerical("winPart", "input", input);
    INDArray[] __tmp = Nd4j.exec(new WinPart(input, windowSize));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Swin window unpartition: reassembles square windows into NHWC images, the inverse of winPart.
   *
   * @param input Windows [numWindows, w, w, C], numWindows a multiple of (H/w)*(W/w) (NUMERIC type)
   * @param windowSize Side length w of each square window
   * @param height Image height H, a positive multiple of the window size
   * @param width Image width W, a positive multiple of the window size
   * @return output Images [numWindows/((H/w)*(W/w)), H, W, C] (NUMERIC type)
   */
  public INDArray winUnpart(INDArray input, int windowSize, int height, int width) {
    NDValidation.validateNumerical("winUnpart", "input", input);
    INDArray[] __tmp = Nd4j.exec(new WinUnpart(input, windowSize, height, width));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Windowed Attention - Local/Sliding Window Attention.
   *
   * Implements windowed attention mechanisms used in efficient transformers like
   * Longformer, BigBird, Swin Transformer, and SAM (Segment Anything Model).
   *
   * Supports both:
   * - 1D windowed attention: for sequences [batch, seqLen, heads, dim]
   * - 2D windowed attention: for images [batch, height, width, heads, dim]
   *
   * Shifted window attention (shiftSize &gt; 0) enables cross-window connections
   * as used in Swin Transformer.
   *
   * Benefits:
   * - O(N * windowSize) complexity instead of O(N^2)
   * - Efficient for long sequences and high-resolution images
   * - Supports relative position bias for position-aware attention
   *
   * @param query Query tensor. Shape: [batch, seqLen, numHeads, headDim] for 1D or [batch, height, width, numHeads, headDim] for 2D (NUMERIC type)
   * @param key Key tensor. Same shape as query (NUMERIC type)
   * @param value Value tensor. Same shape as query (NUMERIC type)
   * @param windowSize Size of attention window
   * @param numHeads Number of attention heads
   * @return output Attention output. Same shape as query (NUMERIC type)
   */
  public INDArray windowedAttention(INDArray query, INDArray key, INDArray value, int windowSize,
      int numHeads) {
    NDValidation.validateNumerical("windowedAttention", "query", query);
    NDValidation.validateNumerical("windowedAttention", "key", key);
    NDValidation.validateNumerical("windowedAttention", "value", value);
    INDArray[] __tmp = Nd4j.exec(new WindowedAttention(query, key, value, null, null, windowSize, numHeads, 0, 0.0, false));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Windowed Attention - Local/Sliding Window Attention.
   *
   * Implements windowed attention mechanisms used in efficient transformers like
   * Longformer, BigBird, Swin Transformer, and SAM (Segment Anything Model).
   *
   * Supports both:
   * - 1D windowed attention: for sequences [batch, seqLen, heads, dim]
   * - 2D windowed attention: for images [batch, height, width, heads, dim]
   *
   * Shifted window attention (shiftSize &gt; 0) enables cross-window connections
   * as used in Swin Transformer.
   *
   * Benefits:
   * - O(N * windowSize) complexity instead of O(N^2)
   * - Efficient for long sequences and high-resolution images
   * - Supports relative position bias for position-aware attention
   *
   * @param query Query tensor. Shape: [batch, seqLen, numHeads, headDim] for 1D or [batch, height, width, numHeads, headDim] for 2D (NUMERIC type)
   * @param key Key tensor. Same shape as query (NUMERIC type)
   * @param value Value tensor. Same shape as query (NUMERIC type)
   * @param relativePositionBias Optional relative position bias. Shape: [numHeads, windowSize, windowSize] (NUMERIC type)
   * @param attentionMask Optional attention mask (NUMERIC type)
   * @param windowSize Size of attention window
   * @param numHeads Number of attention heads
   * @param shiftSize Shift size for shifted window attention (Swin style). 0 = no shift
   * @param scale Attention scale factor. 0 = auto (1/sqrt(headDim))
   * @param returnWeights Whether to return attention weights
   * @return output Attention output. Same shape as query (NUMERIC type)
   */
  public INDArray windowedAttention(INDArray query, INDArray key, INDArray value,
      INDArray relativePositionBias, INDArray attentionMask, int windowSize, int numHeads,
      int shiftSize, double scale, boolean returnWeights) {
    NDValidation.validateNumerical("windowedAttention", "query", query);
    NDValidation.validateNumerical("windowedAttention", "key", key);
    NDValidation.validateNumerical("windowedAttention", "value", value);
    if (relativePositionBias != null) {
      NDValidation.validateNumerical("windowedAttention", "relativePositionBias", relativePositionBias);
    }
    if (attentionMask != null) {
      NDValidation.validateNumerical("windowedAttention", "attentionMask", attentionMask);
    }
    INDArray[] __tmp = Nd4j.exec(new WindowedAttention(query, key, value, relativePositionBias, attentionMask, windowSize, numHeads, shiftSize, scale, returnWeights));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }

  /**
   * Exclude Top Choices (XTC) logit filter.
   *
   * With probability xtcProbability: among tokens whose softmax probability &gt;= xtcThreshold,
   * if at least two qualify, mask all EXCEPT the lowest-probability one — encouraging
   * diversity. Otherwise the logits are unchanged. Stochastic; a positive seed fixes the draw.
   *
   * @param logits Logits tensor. Shape: [vocabSize] or [batch, vocabSize] (NUMERIC type)
   * @param xtcProbability Probability of applying XTC. 0.0 = off
   * @param xtcThreshold Per-token probability threshold to qualify for exclusion. Must be &lt; 0.5
   * @param seed Random seed for the stochastic apply/skip draw. A positive seed fixes the draw; otherwise it comes from the generator of the execution context and advances it
   * @return output Filtered logits (masked positions set to -inf). Same shape and type as input. (NUMERIC type)
   */
  public INDArray xtcFilter(INDArray logits, double xtcProbability, double xtcThreshold,
      long seed) {
    NDValidation.validateNumerical("xtcFilter", "logits", logits);
    INDArray[] __tmp = Nd4j.exec(new XtcFilter(logits, xtcProbability, xtcThreshold, seed));
    try {
      return __tmp[0];
    } finally {
      if(__tmp != null) {
        for(int __i = 1; __i < __tmp.length; __i++) {
          if(__tmp[__i] != null) {
            __tmp[__i].close();
          }
        }
      }
    }
  }
}
