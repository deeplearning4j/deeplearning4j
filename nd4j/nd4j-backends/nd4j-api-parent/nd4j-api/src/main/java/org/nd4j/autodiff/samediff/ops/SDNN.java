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

package org.nd4j.autodiff.samediff.ops;

import static org.nd4j.autodiff.samediff.ops.SDValidation.isSameType;

import java.lang.String;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.enums.PadMode;
import org.nd4j.linalg.api.buffer.DataType;

public class SDNN extends SDOps {
  public SDNN(SameDiff sameDiff) {
    super(sameDiff);
  }

  /**
   * Concatenates a ReLU which selects only the positive part of the activation with a ReLU which selects only the negative part of the activation. Note that as a result this non-linearity doubles the depth of the activations.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cReLU(SDVariable x) {
    SDValidation.validateNumerical("CReLU", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CReLU(sd,x).outputVariable();
  }

  /**
   * Concatenates a ReLU which selects only the positive part of the activation with a ReLU which selects only the negative part of the activation. Note that as a result this non-linearity doubles the depth of the activations.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cReLU(String name, SDVariable x) {
    SDValidation.validateNumerical("CReLU", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CReLU(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Same-shape accumulate: out = accumulator + input. No broadcasting.
   *
   * @param accumulator Accumulator, same shape as input (NUMERIC type)
   * @param input Input to add, same shape as accumulator (NUMERIC type)
   * @return output accumulator + input (NUMERIC type)
   */
  public SDVariable addInplace(SDVariable accumulator, SDVariable input) {
    SDValidation.validateNumerical("addInplace", "accumulator", accumulator);
    SDValidation.validateNumerical("addInplace", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.AddInplace(sd,accumulator, input).outputVariable();
  }

  /**
   * Same-shape accumulate: out = accumulator + input. No broadcasting.
   *
   * @param name name May be null. Name for the output variable
   * @param accumulator Accumulator, same shape as input (NUMERIC type)
   * @param input Input to add, same shape as accumulator (NUMERIC type)
   * @return output accumulator + input (NUMERIC type)
   */
  public SDVariable addInplace(String name, SDVariable accumulator, SDVariable input) {
    SDValidation.validateNumerical("addInplace", "accumulator", accumulator);
    SDValidation.validateNumerical("addInplace", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.AddInplace(sd,accumulator, input).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Applies Attention with Linear Biases (ALiBi) position encoding to attention scores.
   *
   * @param scores Attention scores [batch, num_heads, seq_len, kv_len] (NUMERIC type)
   * @param numHeads Number of attention heads
   * @return output Scores with ALiBi position bias applied (NUMERIC type)
   */
  public SDVariable applyAlibi(SDVariable scores, int numHeads) {
    SDValidation.validateNumerical("applyAlibi", "scores", scores);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.ApplyAlibi(sd,scores, numHeads).outputVariable();
  }

  /**
   * Applies Attention with Linear Biases (ALiBi) position encoding to attention scores.
   *
   * @param name name May be null. Name for the output variable
   * @param scores Attention scores [batch, num_heads, seq_len, kv_len] (NUMERIC type)
   * @param numHeads Number of attention heads
   * @return output Scores with ALiBi position bias applied (NUMERIC type)
   */
  public SDVariable applyAlibi(String name, SDVariable scores, int numHeads) {
    SDValidation.validateNumerical("applyAlibi", "scores", scores);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.ApplyAlibi(sd,scores, numHeads).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable awqMatmul(SDVariable input, SDVariable weightPacked, SDVariable weightScale,
      int groupSize) {
    SDValidation.validateNumerical("awqMatmul", "input", input);
    SDValidation.validateNumerical("awqMatmul", "weightPacked", weightPacked);
    SDValidation.validateNumerical("awqMatmul", "weightScale", weightScale);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.AwqMatmul(sd,input, weightPacked, weightScale, groupSize).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input tensor [..., K] (NUMERIC type)
   * @param weightPacked AWQ-packed weight: one-byte integer codes [ceil(K * numBits / 8), N] packed along K, or INT32 AutoAWQ words [K, N / 8] (eight 4-bit output channels to a word, in AutoAWQ's nibble order) (NUMERIC type)
   * @param weightScale Per-group weight quantization scales [ceil(K / groupSize), N] (NUMERIC type)
   * @param groupSize Quantization group size
   * @return output Dequantized matmul result (NUMERIC type)
   */
  public SDVariable awqMatmul(String name, SDVariable input, SDVariable weightPacked,
      SDVariable weightScale, int groupSize) {
    SDValidation.validateNumerical("awqMatmul", "input", input);
    SDValidation.validateNumerical("awqMatmul", "weightPacked", weightPacked);
    SDValidation.validateNumerical("awqMatmul", "weightScale", weightScale);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.AwqMatmul(sd,input, weightPacked, weightScale, groupSize).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable batchNorm(SDVariable input, SDVariable mean, SDVariable variance,
      SDVariable gamma, SDVariable beta, double epsilon, int... axis) {
    SDValidation.validateNumerical("batchNorm", "input", input);
    SDValidation.validateNumerical("batchNorm", "mean", mean);
    SDValidation.validateNumerical("batchNorm", "variance", variance);
    SDValidation.validateNumerical("batchNorm", "gamma", gamma);
    SDValidation.validateNumerical("batchNorm", "beta", beta);
    Preconditions.checkArgument(axis.length >= 1, "axis has incorrect size/length. Expected: axis.length >= 1, got %s", axis.length);
    return new org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm(sd,input, mean, variance, gamma, beta, epsilon, axis).outputVariable();
  }

  /**
   * Neural network batch normalization operation.
   * For details, see <a href="https://arxiv.org/abs/1502.03167">https://arxiv.org/abs/1502.03167</a>
   *
   * @param name name May be null. Name for the output variable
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
  public SDVariable batchNorm(String name, SDVariable input, SDVariable mean, SDVariable variance,
      SDVariable gamma, SDVariable beta, double epsilon, int... axis) {
    SDValidation.validateNumerical("batchNorm", "input", input);
    SDValidation.validateNumerical("batchNorm", "mean", mean);
    SDValidation.validateNumerical("batchNorm", "variance", variance);
    SDValidation.validateNumerical("batchNorm", "gamma", gamma);
    SDValidation.validateNumerical("batchNorm", "beta", beta);
    Preconditions.checkArgument(axis.length >= 1, "axis has incorrect size/length. Expected: axis.length >= 1, got %s", axis.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm(sd,input, mean, variance, gamma, beta, epsilon, axis).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable biasAdd(SDVariable input, SDVariable bias, boolean nchw) {
    SDValidation.validateNumerical("biasAdd", "input", input);
    SDValidation.validateNumerical("biasAdd", "bias", bias);
    return new org.nd4j.linalg.api.ops.impl.broadcast.BiasAdd(sd,input, bias, nchw).outputVariable();
  }

  /**
   * Bias addition operation: a special case of addition, typically used with CNN 4D activations and a 1D bias vector
   *
   * @param name name May be null. Name for the output variable
   * @param input 4d input variable (NUMERIC type)
   * @param bias 1d bias (NUMERIC type)
   * @param nchw The format - nchw=true means [minibatch, channels, height, width] format; nchw=false - [minibatch, height, width, channels].
   * Unused for 2d inputs
   * @return output Output variable, after applying bias add operation (NUMERIC type)
   */
  public SDVariable biasAdd(String name, SDVariable input, SDVariable bias, boolean nchw) {
    SDValidation.validateNumerical("biasAdd", "input", input);
    SDValidation.validateNumerical("biasAdd", "bias", bias);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.broadcast.BiasAdd(sd,input, bias, nchw).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] biasAddBp(SDVariable input, SDVariable bias, SDVariable gradient,
      boolean nchw) {
    SDValidation.validateNumerical("biasAddBp", "input", input);
    SDValidation.validateNumerical("biasAddBp", "bias", bias);
    SDValidation.validateNumerical("biasAddBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad(sd,input, bias, gradient, nchw).outputVariables();
  }

  /**
   * BiasAdd backward pass: gradients with respect to input and bias.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param input Input variable (NUMERIC type)
   * @param bias Bias variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @param nchw Data format: true for NCHW, false for NHWC
   * @return gradInput Gradient with respect to input (NUMERIC type)
   * @return gradBias Gradient with respect to bias (NUMERIC type)
   */
  public SDVariable[] biasAddBp(String[] names, SDVariable input, SDVariable bias,
      SDVariable gradient, boolean nchw) {
    SDValidation.validateNumerical("biasAddBp", "input", input);
    SDValidation.validateNumerical("biasAddBp", "bias", bias);
    SDValidation.validateNumerical("biasAddBp", "gradient", gradient);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad(sd,input, bias, gradient, nchw).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] biasAddBp(SDVariable input, SDVariable bias, SDVariable gradient) {
    SDValidation.validateNumerical("biasAddBp", "input", input);
    SDValidation.validateNumerical("biasAddBp", "bias", bias);
    SDValidation.validateNumerical("biasAddBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad(sd,input, bias, gradient, true).outputVariables();
  }

  /**
   * BiasAdd backward pass: gradients with respect to input and bias.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param input Input variable (NUMERIC type)
   * @param bias Bias variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return gradInput Gradient with respect to input (NUMERIC type)
   * @return gradBias Gradient with respect to bias (NUMERIC type)
   */
  public SDVariable[] biasAddBp(String[] names, SDVariable input, SDVariable bias,
      SDVariable gradient) {
    SDValidation.validateNumerical("biasAddBp", "input", input);
    SDValidation.validateNumerical("biasAddBp", "bias", bias);
    SDValidation.validateNumerical("biasAddBp", "gradient", gradient);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad(sd,input, bias, gradient, true).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] causalConv1d(SDVariable x, SDVariable weight, SDVariable bias,
      SDVariable convStateIn, SDVariable actualSequenceLength, int activation, int wFormat) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      SDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    if (actualSequenceLength != null) {
      SDValidation.validateNumerical("causalConv1d", "actualSequenceLength", actualSequenceLength);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, bias, convStateIn, actualSequenceLength, activation, wFormat).outputVariables();
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] causalConv1d(String[] names, SDVariable x, SDVariable weight, SDVariable bias,
      SDVariable convStateIn, SDVariable actualSequenceLength, int activation, int wFormat) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      SDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    if (actualSequenceLength != null) {
      SDValidation.validateNumerical("causalConv1d", "actualSequenceLength", actualSequenceLength);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, bias, convStateIn, actualSequenceLength, activation, wFormat).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] causalConv1d(SDVariable x, SDVariable weight) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, null, null, null, 0, 0).outputVariables();
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public SDVariable[] causalConv1d(String[] names, SDVariable x, SDVariable weight) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, null, null, null, 0, 0).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] causalConv1d(SDVariable x, SDVariable weight, SDVariable bias) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, bias, null, null, 0, 0).outputVariables();
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @param bias Bias [dim] (NUMERIC type)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public SDVariable[] causalConv1d(String[] names, SDVariable x, SDVariable weight,
      SDVariable bias) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, bias, null, null, 0, 0).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] causalConv1d(SDVariable x, SDVariable weight, SDVariable bias,
      SDVariable convStateIn) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      SDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, bias, convStateIn, null, 0, 0).outputVariables();
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @param bias Bias [dim] (NUMERIC type)
   * @param convStateIn Conv state for autoregressive decode [batch, dim, kernelSize-1] (NUMERIC type)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public SDVariable[] causalConv1d(String[] names, SDVariable x, SDVariable weight, SDVariable bias,
      SDVariable convStateIn) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      SDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, bias, convStateIn, null, 0, 0).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] causalConv1d(SDVariable x, SDVariable weight, SDVariable bias,
      SDVariable convStateIn, int activation) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      SDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, bias, convStateIn, null, activation, 0).outputVariables();
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @param bias Bias [dim] (NUMERIC type)
   * @param convStateIn Conv state for autoregressive decode [batch, dim, kernelSize-1] (NUMERIC type)
   * @param activation Activation function (0=none, 1=silu)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public SDVariable[] causalConv1d(String[] names, SDVariable x, SDVariable weight, SDVariable bias,
      SDVariable convStateIn, int activation) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      SDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, bias, convStateIn, null, activation, 0).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] causalConv1d(SDVariable x, SDVariable weight, SDVariable bias,
      SDVariable convStateIn, int activation, int wFormat) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      SDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, bias, convStateIn, null, activation, wFormat).outputVariables();
  }

  /**
   * Causal depthwise 1D convolution with state for autoregressive decoding.
   *
   * Performs a causal (left-padded) depthwise 1D convolution.
   * Used in Gated Delta Networks (GDN) and Mamba architectures.
   * The state output preserves the last (kernelSize-1) input elements
   * for use as initial state in the next autoregressive step.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x Input sequence [batch, seqLen, dim] (NUMERIC type)
   * @param weight Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1) (NUMERIC type)
   * @param bias Bias [dim] (NUMERIC type)
   * @param convStateIn Conv state for autoregressive decode [batch, dim, kernelSize-1] (NUMERIC type)
   * @param activation Activation function (0=none, 1=silu)
   * @param wFormat Weight format (0=[D,K] PyTorch/ONNX default, 1=[K,D] TensorFlow)
   * @return output Convolved output [batch, seqLen, dim] (NUMERIC type)
   * @return stateOut Updated conv state [batch, dim, kernelSize-1] (NUMERIC type)
   */
  public SDVariable[] causalConv1d(String[] names, SDVariable x, SDVariable weight, SDVariable bias,
      SDVariable convStateIn, int activation, int wFormat) {
    SDValidation.validateNumerical("causalConv1d", "x", x);
    SDValidation.validateNumerical("causalConv1d", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1d", "bias", bias);
    }
    if (convStateIn != null) {
      SDValidation.validateNumerical("causalConv1d", "convStateIn", convStateIn);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d(sd,x, weight, bias, convStateIn, null, activation, wFormat).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] causalConv1dWithPrefix(SDVariable x, SDVariable weight, SDVariable bias,
      SDVariable convStateIn, SDVariable actualSequenceLength, int activation, int wFormat) {
    SDValidation.validateNumerical("causalConv1dWithPrefix", "x", x);
    SDValidation.validateNumerical("causalConv1dWithPrefix", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1dWithPrefix", "bias", bias);
    }
    if (convStateIn != null) {
      SDValidation.validateNumerical("causalConv1dWithPrefix", "convStateIn", convStateIn);
    }
    SDValidation.validateNumerical("causalConv1dWithPrefix", "actualSequenceLength", actualSequenceLength);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1dWithPrefix(sd,x, weight, bias, convStateIn, actualSequenceLength, activation, wFormat).outputVariables();
  }

  /**
   * Causal depthwise 1D convolution with per-prefix history checkpoints (accepted-prefix capture).
   *
   * Same convolution as causalConv1d, but requires the actualSequenceLength scalar and also produces a
   * time-leading prefix tensor whose slot t holds the retained raw-input history after consuming input
   * rows 0..t: the last (kernelSize-1) elements of concat(convStateIn, x[0:t+1]).
   * Used by bundled-MTP accepted-prefix state selection.
   *
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] causalConv1dWithPrefix(String[] names, SDVariable x, SDVariable weight,
      SDVariable bias, SDVariable convStateIn, SDVariable actualSequenceLength, int activation,
      int wFormat) {
    SDValidation.validateNumerical("causalConv1dWithPrefix", "x", x);
    SDValidation.validateNumerical("causalConv1dWithPrefix", "weight", weight);
    if (bias != null) {
      SDValidation.validateNumerical("causalConv1dWithPrefix", "bias", bias);
    }
    if (convStateIn != null) {
      SDValidation.validateNumerical("causalConv1dWithPrefix", "convStateIn", convStateIn);
    }
    SDValidation.validateNumerical("causalConv1dWithPrefix", "actualSequenceLength", actualSequenceLength);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1dWithPrefix(sd,x, weight, bias, convStateIn, actualSequenceLength, activation, wFormat).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable centerAndSharpen(SDVariable input, SDVariable center, double temperature) {
    SDValidation.validateNumerical("centerAndSharpen", "input", input);
    SDValidation.validateNumerical("centerAndSharpen", "center", center);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CenterAndSharpen(sd,input, center, temperature).outputVariable();
  }

  /**
   * DINOv2 centering and sharpening operation.
   * Prevents mode collapse in self-supervised learning by centering the teacher output
   * and applying temperature-based sharpening:
   *   output = softmax((input - center) / temperature)
   *
   * @param name name May be null. Name for the output variable
   * @param input Teacher output logits [batch, features] (NUMERIC type)
   * @param center Running center vector [features] (NUMERIC type)
   * @param temperature Sharpening temperature (typically 0.04-0.07)
   * @return output Sharpened probabilities [batch, features] (NUMERIC type)
   */
  public SDVariable centerAndSharpen(String name, SDVariable input, SDVariable center,
      double temperature) {
    SDValidation.validateNumerical("centerAndSharpen", "input", input);
    SDValidation.validateNumerical("centerAndSharpen", "center", center);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CenterAndSharpen(sd,input, center, temperature).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable centerAndSharpen(SDVariable input, SDVariable center) {
    SDValidation.validateNumerical("centerAndSharpen", "input", input);
    SDValidation.validateNumerical("centerAndSharpen", "center", center);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CenterAndSharpen(sd,input, center, 0.07).outputVariable();
  }

  /**
   * DINOv2 centering and sharpening operation.
   * Prevents mode collapse in self-supervised learning by centering the teacher output
   * and applying temperature-based sharpening:
   *   output = softmax((input - center) / temperature)
   *
   * @param name name May be null. Name for the output variable
   * @param input Teacher output logits [batch, features] (NUMERIC type)
   * @param center Running center vector [features] (NUMERIC type)
   * @return output Sharpened probabilities [batch, features] (NUMERIC type)
   */
  public SDVariable centerAndSharpen(String name, SDVariable input, SDVariable center) {
    SDValidation.validateNumerical("centerAndSharpen", "input", input);
    SDValidation.validateNumerical("centerAndSharpen", "center", center);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CenterAndSharpen(sd,input, center, 0.07).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable columnParallelLinear(SDVariable input, SDVariable weight, int tpRank,
      int tpSize, boolean gatherOutput) {
    SDValidation.validateNumerical("columnParallelLinear", "input", input);
    SDValidation.validateNumerical("columnParallelLinear", "weight", weight);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.ColumnParallelLinear(sd,input, weight, tpRank, tpSize, gatherOutput).outputVariable();
  }

  /**
   * Column-parallel linear layer for tensor parallelism.
   * Splits weight columns across tensor parallel ranks.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param weight Weight matrix (NUMERIC type)
   * @param tpRank Tensor parallel rank
   * @param tpSize Tensor parallel world size
   * @param gatherOutput Whether to all-gather output
   * @return output Column-parallel linear output (NUMERIC type)
   */
  public SDVariable columnParallelLinear(String name, SDVariable input, SDVariable weight,
      int tpRank, int tpSize, boolean gatherOutput) {
    SDValidation.validateNumerical("columnParallelLinear", "input", input);
    SDValidation.validateNumerical("columnParallelLinear", "weight", weight);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.ColumnParallelLinear(sd,input, weight, tpRank, tpSize, gatherOutput).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] ctcGreedyDecoder(SDVariable logits, boolean mergeRepeated, int blankIndex) {
    SDValidation.validateNumerical("ctcGreedyDecoder", "logits", logits);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CTCGreedyDecoder(sd,logits, null, mergeRepeated, blankIndex).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
   * @param logits Log probabilities from CTC output. Shape: [batch, timeSteps, numClasses] (NUMERIC type)
   * @param mergeRepeated Whether to merge repeated characters in output
   * @param blankIndex Index of the blank label in the vocabulary
   * @return decoded Decoded sequences. Shape: [batch, timeSteps] (padded with blank) (NUMERIC type)
   * @return logProbability Log probability of decoded sequences. Shape: [batch] (NUMERIC type)
   */
  public SDVariable[] ctcGreedyDecoder(String[] names, SDVariable logits, boolean mergeRepeated,
      int blankIndex) {
    SDValidation.validateNumerical("ctcGreedyDecoder", "logits", logits);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CTCGreedyDecoder(sd,logits, null, mergeRepeated, blankIndex).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] ctcGreedyDecoder(SDVariable logits, SDVariable sequenceLength,
      boolean mergeRepeated, int blankIndex) {
    SDValidation.validateNumerical("ctcGreedyDecoder", "logits", logits);
    if (sequenceLength != null) {
      SDValidation.validateNumerical("ctcGreedyDecoder", "sequenceLength", sequenceLength);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CTCGreedyDecoder(sd,logits, sequenceLength, mergeRepeated, blankIndex).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
   * @param logits Log probabilities from CTC output. Shape: [batch, timeSteps, numClasses] (NUMERIC type)
   * @param sequenceLength Optional actual sequence lengths. Shape: [batch] (NUMERIC type)
   * @param mergeRepeated Whether to merge repeated characters in output
   * @param blankIndex Index of the blank label in the vocabulary
   * @return decoded Decoded sequences. Shape: [batch, timeSteps] (padded with blank) (NUMERIC type)
   * @return logProbability Log probability of decoded sequences. Shape: [batch] (NUMERIC type)
   */
  public SDVariable[] ctcGreedyDecoder(String[] names, SDVariable logits, SDVariable sequenceLength,
      boolean mergeRepeated, int blankIndex) {
    SDValidation.validateNumerical("ctcGreedyDecoder", "logits", logits);
    if (sequenceLength != null) {
      SDValidation.validateNumerical("ctcGreedyDecoder", "sequenceLength", sequenceLength);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CTCGreedyDecoder(sd,logits, sequenceLength, mergeRepeated, blankIndex).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable decoderMaskedMha(SDVariable query, SDVariable key, SDVariable value,
      int numHeads, boolean isCausal) {
    SDValidation.validateNumerical("decoderMaskedMha", "query", query);
    SDValidation.validateNumerical("decoderMaskedMha", "key", key);
    SDValidation.validateNumerical("decoderMaskedMha", "value", value);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DecoderMaskedMha(sd,query, key, value, numHeads, isCausal).outputVariable();
  }

  /**
   * Decoder-optimized masked multi-head attention.
   * Optimized for autoregressive decoding with incremental KV cache.
   *
   * @param name name May be null. Name for the output variable
   * @param query Query tensor (NUMERIC type)
   * @param key Key tensor (NUMERIC type)
   * @param value Value tensor (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param isCausal Whether to apply causal mask
   * @return output Attention output (NUMERIC type)
   */
  public SDVariable decoderMaskedMha(String name, SDVariable query, SDVariable key,
      SDVariable value, int numHeads, boolean isCausal) {
    SDValidation.validateNumerical("decoderMaskedMha", "query", query);
    SDValidation.validateNumerical("decoderMaskedMha", "key", key);
    SDValidation.validateNumerical("decoderMaskedMha", "value", value);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DecoderMaskedMha(sd,query, key, value, numHeads, isCausal).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable doraMatMul(SDVariable input, SDVariable weight, SDVariable loraA,
      SDVariable loraB, SDVariable magnitude, double scaling) {
    SDValidation.validateNumerical("doraMatMul", "input", input);
    SDValidation.validateNumerical("doraMatMul", "weight", weight);
    SDValidation.validateNumerical("doraMatMul", "loraA", loraA);
    SDValidation.validateNumerical("doraMatMul", "loraB", loraB);
    SDValidation.validateNumerical("doraMatMul", "magnitude", magnitude);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMul(sd,input, weight, loraA, loraB, magnitude, scaling).outputVariable();
  }

  /**
   * Weight-Decomposed Low-Rank Adaptation (DoRA) fused matrix multiplication.
   * Decomposes weight into magnitude and direction, applies LoRA to direction only.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input [batch, in_features] (NUMERIC type)
   * @param weight Base weight [out_features, in_features] (NUMERIC type)
   * @param loraA LoRA down-projection [r, in_features] (NUMERIC type)
   * @param loraB LoRA up-projection [out_features, r] (NUMERIC type)
   * @param magnitude Per-output magnitude [out_features] (NUMERIC type)
   * @param scaling LoRA scaling factor (default 1.0)
   * @return output DoRA result with weight-decomposed adaptation (NUMERIC type)
   */
  public SDVariable doraMatMul(String name, SDVariable input, SDVariable weight, SDVariable loraA,
      SDVariable loraB, SDVariable magnitude, double scaling) {
    SDValidation.validateNumerical("doraMatMul", "input", input);
    SDValidation.validateNumerical("doraMatMul", "weight", weight);
    SDValidation.validateNumerical("doraMatMul", "loraA", loraA);
    SDValidation.validateNumerical("doraMatMul", "loraB", loraB);
    SDValidation.validateNumerical("doraMatMul", "magnitude", magnitude);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMul(sd,input, weight, loraA, loraB, magnitude, scaling).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dotProductAttention(SDVariable queries, SDVariable keys, SDVariable values,
      SDVariable mask, boolean scaled) {
    SDValidation.validateNumerical("dotProductAttention", "queries", queries);
    SDValidation.validateNumerical("dotProductAttention", "keys", keys);
    SDValidation.validateNumerical("dotProductAttention", "values", values);
    SDValidation.validateNumerical("dotProductAttention", "mask", mask);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttention(sd,queries, keys, values, mask, scaled, false).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable dotProductAttention(String name, SDVariable queries, SDVariable keys,
      SDVariable values, SDVariable mask, boolean scaled) {
    SDValidation.validateNumerical("dotProductAttention", "queries", queries);
    SDValidation.validateNumerical("dotProductAttention", "keys", keys);
    SDValidation.validateNumerical("dotProductAttention", "values", values);
    SDValidation.validateNumerical("dotProductAttention", "mask", mask);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttention(sd,queries, keys, values, mask, scaled, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dotProductAttentionV2(SDVariable queries, SDVariable values, SDVariable keys,
      SDVariable queryMask, SDVariable valueMask, double scaleFactor, double dropoutProbability,
      boolean useCausalMask, boolean training) {
    SDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    SDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    SDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(sd,queries, values, keys, queryMask, valueMask, null, null, null, null, scaleFactor, dropoutProbability, useCausalMask, training, 0, 0).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable dotProductAttentionV2(String name, SDVariable queries, SDVariable values,
      SDVariable keys, SDVariable queryMask, SDVariable valueMask, double scaleFactor,
      double dropoutProbability, boolean useCausalMask, boolean training) {
    SDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    SDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    SDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(sd,queries, values, keys, queryMask, valueMask, null, null, null, null, scaleFactor, dropoutProbability, useCausalMask, training, 0, 0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dotProductAttentionV2(SDVariable queries, SDVariable values, SDVariable keys,
      SDVariable queryMask, SDVariable valueMask, SDVariable attentionBias, double scaleFactor,
      double dropoutProbability, boolean useCausalMask, boolean training) {
    SDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    SDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    SDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    if (attentionBias != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "attentionBias", attentionBias);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(sd,queries, values, keys, queryMask, valueMask, null, null, null, attentionBias, scaleFactor, dropoutProbability, useCausalMask, training, 0, 0).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable dotProductAttentionV2(String name, SDVariable queries, SDVariable values,
      SDVariable keys, SDVariable queryMask, SDVariable valueMask, SDVariable attentionBias,
      double scaleFactor, double dropoutProbability, boolean useCausalMask, boolean training) {
    SDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    SDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    SDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    if (attentionBias != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "attentionBias", attentionBias);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(sd,queries, values, keys, queryMask, valueMask, null, null, null, attentionBias, scaleFactor, dropoutProbability, useCausalMask, training, 0, 0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dotProductAttentionV2(SDVariable queries, SDVariable values, SDVariable keys,
      SDVariable queryMask, SDVariable valueMask, SDVariable keyCache, SDVariable valueCache,
      SDVariable cachePosition, SDVariable attentionBias, double scaleFactor,
      double dropoutProbability, boolean useCausalMask, boolean training) {
    SDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    SDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    SDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    if (keyCache != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "keyCache", keyCache);
    }
    if (valueCache != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueCache", valueCache);
    }
    if (cachePosition != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "cachePosition", cachePosition);
    }
    if (attentionBias != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "attentionBias", attentionBias);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(sd,queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias, scaleFactor, dropoutProbability, useCausalMask, training, 0, 0).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable dotProductAttentionV2(String name, SDVariable queries, SDVariable values,
      SDVariable keys, SDVariable queryMask, SDVariable valueMask, SDVariable keyCache,
      SDVariable valueCache, SDVariable cachePosition, SDVariable attentionBias, double scaleFactor,
      double dropoutProbability, boolean useCausalMask, boolean training) {
    SDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    SDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    SDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    if (keyCache != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "keyCache", keyCache);
    }
    if (valueCache != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueCache", valueCache);
    }
    if (cachePosition != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "cachePosition", cachePosition);
    }
    if (attentionBias != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "attentionBias", attentionBias);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(sd,queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias, scaleFactor, dropoutProbability, useCausalMask, training, 0, 0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dotProductAttentionV2(SDVariable queries, SDVariable values, SDVariable keys,
      SDVariable queryMask, SDVariable valueMask, SDVariable keyCache, SDVariable valueCache,
      SDVariable cachePosition, SDVariable attentionBias, double scaleFactor,
      double dropoutProbability, boolean useCausalMask, boolean training, int kvQuantFormat) {
    SDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    SDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    SDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    if (keyCache != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "keyCache", keyCache);
    }
    if (valueCache != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueCache", valueCache);
    }
    if (cachePosition != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "cachePosition", cachePosition);
    }
    if (attentionBias != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "attentionBias", attentionBias);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(sd,queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias, scaleFactor, dropoutProbability, useCausalMask, training, 0, kvQuantFormat).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable dotProductAttentionV2(String name, SDVariable queries, SDVariable values,
      SDVariable keys, SDVariable queryMask, SDVariable valueMask, SDVariable keyCache,
      SDVariable valueCache, SDVariable cachePosition, SDVariable attentionBias, double scaleFactor,
      double dropoutProbability, boolean useCausalMask, boolean training, int kvQuantFormat) {
    SDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    SDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    SDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    if (keyCache != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "keyCache", keyCache);
    }
    if (valueCache != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueCache", valueCache);
    }
    if (cachePosition != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "cachePosition", cachePosition);
    }
    if (attentionBias != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "attentionBias", attentionBias);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(sd,queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias, scaleFactor, dropoutProbability, useCausalMask, training, 0, kvQuantFormat).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Multi-head dot-product attention with in-place KV cache, KV quantization format, and optional
   * native sliding window size ({@code windowSize > 0} masks keys outside the window natively
   * without graph-built mask tensors).
   */
  public SDVariable dotProductAttentionV2(String name, SDVariable queries, SDVariable values,
      SDVariable keys, SDVariable queryMask, SDVariable valueMask, SDVariable keyCache,
      SDVariable valueCache, SDVariable cachePosition, SDVariable attentionBias, double scaleFactor,
      double dropoutProbability, boolean useCausalMask, boolean training, int kvQuantFormat,
      int windowSize) {
    SDValidation.validateNumerical("dotProductAttentionV2", "queries", queries);
    SDValidation.validateNumerical("dotProductAttentionV2", "values", values);
    SDValidation.validateNumerical("dotProductAttentionV2", "keys", keys);
    if (queryMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "queryMask", queryMask);
    }
    if (valueMask != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueMask", valueMask);
    }
    if (keyCache != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "keyCache", keyCache);
    }
    if (valueCache != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "valueCache", valueCache);
    }
    if (cachePosition != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "cachePosition", cachePosition);
    }
    if (attentionBias != null) {
      SDValidation.validateNumerical("dotProductAttentionV2", "attentionBias", attentionBias);
    }
    SDVariable out = new org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2(
        sd, queries, values, keys, queryMask, valueMask, keyCache, valueCache, cachePosition,
        attentionBias, scaleFactor, dropoutProbability, useCausalMask, training, 0, kvQuantFormat)
        .setWindowSize(windowSize).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dropout(SDVariable input, boolean inverted, int seed, double probabilityValue) {
    SDValidation.validateNumerical("dropout", "input", input);
    return new org.nd4j.linalg.api.ops.random.impl.CustomDropOut(sd,input, inverted, seed, probabilityValue).outputVariable();
  }

  /**
   * Dropout operation
   *
   * @param name name May be null. Name for the output variable
   * @param input Input array (NUMERIC type)
   * @param inverted Whether dropout should be inverted or not.
   * @param seed the seed for dropout
   * @param probabilityValue the probability of KEEPING a value (dropped values become 0; kept values are not rescaled). If inverted is true the keep probability is 1 - probabilityValue.
   * @return output Output (NUMERIC type)
   */
  public SDVariable dropout(String name, SDVariable input, boolean inverted, int seed,
      double probabilityValue) {
    SDValidation.validateNumerical("dropout", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.random.impl.CustomDropOut(sd,input, inverted, seed, probabilityValue).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Dropout operation
   *
   * @param input Input array (NUMERIC type)
   * @param inverted Whether dropout should be inverted or not.
   * @param probabilityValue the probability of KEEPING a value (dropped values become 0; kept values are not rescaled). If inverted is true the keep probability is 1 - probabilityValue.
   * @return output Output (NUMERIC type)
   */
  public SDVariable dropout(SDVariable input, boolean inverted, double probabilityValue) {
    SDValidation.validateNumerical("dropout", "input", input);
    return new org.nd4j.linalg.api.ops.random.impl.CustomDropOut(sd,input, inverted, 0, probabilityValue).outputVariable();
  }

  /**
   * Dropout operation
   *
   * @param name name May be null. Name for the output variable
   * @param input Input array (NUMERIC type)
   * @param inverted Whether dropout should be inverted or not.
   * @param probabilityValue the probability of KEEPING a value (dropped values become 0; kept values are not rescaled). If inverted is true the keep probability is 1 - probabilityValue.
   * @return output Output (NUMERIC type)
   */
  public SDVariable dropout(String name, SDVariable input, boolean inverted,
      double probabilityValue) {
    SDValidation.validateNumerical("dropout", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.random.impl.CustomDropOut(sd,input, inverted, 0, probabilityValue).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dualRoPE(SDVariable input, int attentionType, long positionOffset,
      double localFreqBase, double globalFreqBase, double localFreqScale, double globalFreqScale) {
    SDValidation.validateNumerical("dualRoPE", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE(sd,input, null, attentionType, positionOffset, localFreqBase, globalFreqBase, localFreqScale, globalFreqScale).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even (NUMERIC type)
   * @param attentionType Attention type (0=local/sliding-window, 1=global/full-context)
   * @param positionOffset Position offset for KV cache continuation, the op's 64-bit iArg (the rotation computes in EXACT_DOUBLE_OR_FLOAT32 over the input and INT64)
   * @param localFreqBase RoPE frequency base for local/sliding-window layers
   * @param globalFreqBase RoPE frequency base for global/full-context layers
   * @param localFreqScale RoPE frequency scale for local layers
   * @param globalFreqScale RoPE frequency scale for global layers
   * @return output Output with rotary embeddings applied [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable dualRoPE(String name, SDVariable input, int attentionType, long positionOffset,
      double localFreqBase, double globalFreqBase, double localFreqScale, double globalFreqScale) {
    SDValidation.validateNumerical("dualRoPE", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE(sd,input, null, attentionType, positionOffset, localFreqBase, globalFreqBase, localFreqScale, globalFreqScale).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dualRoPE(SDVariable input, SDVariable position, int attentionType,
      double localFreqBase, double globalFreqBase, double localFreqScale, double globalFreqScale) {
    SDValidation.validateNumerical("dualRoPE", "input", input);
    if (position != null) {
      SDValidation.validateNumerical("dualRoPE", "position", position);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE(sd,input, position, attentionType, 0, localFreqBase, globalFreqBase, localFreqScale, globalFreqScale).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even (NUMERIC type)
   * @param position Optional one-element base position for dynamic KV cache continuation, any integer or floating type (a floating position truncates to an integer). The rotation computes in EXACT_DOUBLE_OR_FLOAT32 over the input and this position's type (NUMERIC type)
   * @param attentionType Attention type (0=local/sliding-window, 1=global/full-context)
   * @param localFreqBase RoPE frequency base for local/sliding-window layers
   * @param globalFreqBase RoPE frequency base for global/full-context layers
   * @param localFreqScale RoPE frequency scale for local layers
   * @param globalFreqScale RoPE frequency scale for global layers
   * @return output Output with rotary embeddings applied [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable dualRoPE(String name, SDVariable input, SDVariable position, int attentionType,
      double localFreqBase, double globalFreqBase, double localFreqScale, double globalFreqScale) {
    SDValidation.validateNumerical("dualRoPE", "input", input);
    if (position != null) {
      SDValidation.validateNumerical("dualRoPE", "position", position);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE(sd,input, position, attentionType, 0, localFreqBase, globalFreqBase, localFreqScale, globalFreqScale).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dualRoPE(SDVariable input) {
    SDValidation.validateNumerical("dualRoPE", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE(sd,input, null, 0, 0, 10000.0, 1000000.0, 1.0, 1.0).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even (NUMERIC type)
   * @return output Output with rotary embeddings applied [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable dualRoPE(String name, SDVariable input) {
    SDValidation.validateNumerical("dualRoPE", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE(sd,input, null, 0, 0, 10000.0, 1000000.0, 1.0, 1.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dualRoPE(SDVariable input, int attentionType) {
    SDValidation.validateNumerical("dualRoPE", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE(sd,input, null, attentionType, 0, 10000.0, 1000000.0, 1.0, 1.0).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even (NUMERIC type)
   * @param attentionType Attention type (0=local/sliding-window, 1=global/full-context)
   * @return output Output with rotary embeddings applied [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable dualRoPE(String name, SDVariable input, int attentionType) {
    SDValidation.validateNumerical("dualRoPE", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE(sd,input, null, attentionType, 0, 10000.0, 1000000.0, 1.0, 1.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable dualRoPE(SDVariable input, int attentionType, long positionOffset) {
    SDValidation.validateNumerical("dualRoPE", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE(sd,input, null, attentionType, positionOffset, 10000.0, 1000000.0, 1.0, 1.0).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even (NUMERIC type)
   * @param attentionType Attention type (0=local/sliding-window, 1=global/full-context)
   * @param positionOffset Position offset for KV cache continuation, the op's 64-bit iArg (the rotation computes in EXACT_DOUBLE_OR_FLOAT32 over the input and INT64)
   * @return output Output with rotary embeddings applied [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable dualRoPE(String name, SDVariable input, int attentionType,
      long positionOffset) {
    SDValidation.validateNumerical("dualRoPE", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE(sd,input, null, attentionType, positionOffset, 10000.0, 1000000.0, 1.0, 1.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable elu(SDVariable x) {
    SDValidation.validateNumerical("elu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.ELU(sd,x).outputVariable();
  }

  /**
   * Element-wise exponential linear unit (ELU) function:
   * out = x if x &gt; 0
   * out = a * (exp(x) - 1) if x &lt;= 0
   * with constant a = 1.0
   * <p>
   * See: <a href="https://arxiv.org/abs/1511.07289">https://arxiv.org/abs/1511.07289</a>
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable elu(String name, SDVariable x) {
    SDValidation.validateNumerical("elu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.ELU(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * ELU backward pass: dOut/dIn given input, gradient at output and alpha.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @param alpha Alpha value
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable eluBp(SDVariable x, SDVariable gradient, double alpha) {
    SDValidation.validateNumerical("eluBp", "x", x);
    SDValidation.validateNumerical("eluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp(sd,x, gradient, alpha).outputVariable();
  }

  /**
   * ELU backward pass: dOut/dIn given input, gradient at output and alpha.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @param alpha Alpha value
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable eluBp(String name, SDVariable x, SDVariable gradient, double alpha) {
    SDValidation.validateNumerical("eluBp", "x", x);
    SDValidation.validateNumerical("eluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp(sd,x, gradient, alpha).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * ELU backward pass: dOut/dIn given input, gradient at output and alpha.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable eluBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("eluBp", "x", x);
    SDValidation.validateNumerical("eluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp(sd,x, gradient, 1.0).outputVariable();
  }

  /**
   * ELU backward pass: dOut/dIn given input, gradient at output and alpha.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable eluBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("eluBp", "x", x);
    SDValidation.validateNumerical("eluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp(sd,x, gradient, 1.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable emaUpdate(SDVariable model, SDVariable shadow, double decay) {
    SDValidation.validateNumerical("emaUpdate", "model", model);
    SDValidation.validateNumerical("emaUpdate", "shadow", shadow);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.EmaUpdate(sd,model, shadow, decay).outputVariable();
  }

  /**
   * Exponential Moving Average parameter update for DINOv2 teacher networks.
   * Computes: output = decay * shadow + (1 - decay) * model
   * Used in self-supervised learning to maintain a slowly-updated teacher model.
   *
   * @param name name May be null. Name for the output variable
   * @param model Current model parameters (student) (NUMERIC type)
   * @param shadow EMA shadow parameters (teacher) (NUMERIC type)
   * @param decay EMA decay factor (typically 0.996-0.9999)
   * @return output Updated shadow parameters (NUMERIC type)
   */
  public SDVariable emaUpdate(String name, SDVariable model, SDVariable shadow, double decay) {
    SDValidation.validateNumerical("emaUpdate", "model", model);
    SDValidation.validateNumerical("emaUpdate", "shadow", shadow);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.EmaUpdate(sd,model, shadow, decay).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable emaUpdate(SDVariable model, SDVariable shadow) {
    SDValidation.validateNumerical("emaUpdate", "model", model);
    SDValidation.validateNumerical("emaUpdate", "shadow", shadow);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.EmaUpdate(sd,model, shadow, 0.999).outputVariable();
  }

  /**
   * Exponential Moving Average parameter update for DINOv2 teacher networks.
   * Computes: output = decay * shadow + (1 - decay) * model
   * Used in self-supervised learning to maintain a slowly-updated teacher model.
   *
   * @param name name May be null. Name for the output variable
   * @param model Current model parameters (student) (NUMERIC type)
   * @param shadow EMA shadow parameters (teacher) (NUMERIC type)
   * @return output Updated shadow parameters (NUMERIC type)
   */
  public SDVariable emaUpdate(String name, SDVariable model, SDVariable shadow) {
    SDValidation.validateNumerical("emaUpdate", "model", model);
    SDValidation.validateNumerical("emaUpdate", "shadow", shadow);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.EmaUpdate(sd,model, shadow, 0.999).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Fills an output shaped like x with a constant scalar value.
   *
   * @param x Donor variable; only its shape is used (NUMERIC type)
   * @param value Fill value
   * @return output Array shaped like x, filled with value (NUMERIC type)
   */
  public SDVariable fillAs(SDVariable x, double value) {
    SDValidation.validateNumerical("fillAs", "x", x);
    return new org.nd4j.linalg.api.ops.impl.shape.FillAs(sd,x, value).outputVariable();
  }

  /**
   * Fills an output shaped like x with a constant scalar value.
   *
   * @param name name May be null. Name for the output variable
   * @param x Donor variable; only its shape is used (NUMERIC type)
   * @param value Fill value
   * @return output Array shaped like x, filled with value (NUMERIC type)
   */
  public SDVariable fillAs(String name, SDVariable x, double value) {
    SDValidation.validateNumerical("fillAs", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.FillAs(sd,x, value).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable flashAttention(SDVariable query, SDVariable key, SDVariable value, double scale,
      boolean isCausal, int numHeads, int numKvHeads) {
    SDValidation.validateNumerical("flashAttention", "query", query);
    SDValidation.validateNumerical("flashAttention", "key", key);
    SDValidation.validateNumerical("flashAttention", "value", value);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FlashAttention(sd,query, key, value, scale, isCausal, numHeads, numKvHeads).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param query Query tensor. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param key Key tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param value Value tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param scale Scaling factor. 0 = auto (1/sqrt(headDim))
   * @param isCausal Whether to apply causal masking
   * @param numHeads Number of query attention heads
   * @param numKvHeads Number of KV heads (0 = same as numHeads, for GQA use smaller value)
   * @return output Attention output. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable flashAttention(String name, SDVariable query, SDVariable key, SDVariable value,
      double scale, boolean isCausal, int numHeads, int numKvHeads) {
    SDValidation.validateNumerical("flashAttention", "query", query);
    SDValidation.validateNumerical("flashAttention", "key", key);
    SDValidation.validateNumerical("flashAttention", "value", value);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FlashAttention(sd,query, key, value, scale, isCausal, numHeads, numKvHeads).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable fp8Matmul(SDVariable a, SDVariable b, SDVariable scaleA, SDVariable scaleB) {
    SDValidation.validateNumerical("fp8Matmul", "a", a);
    SDValidation.validateNumerical("fp8Matmul", "b", b);
    SDValidation.validateNumerical("fp8Matmul", "scaleA", scaleA);
    SDValidation.validateNumerical("fp8Matmul", "scaleB", scaleB);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Matmul(sd,a, b, scaleA, scaleB).outputVariable();
  }

  /**
   * FP8 matrix multiplication with per-tensor scaling.
   *
   * @param name name May be null. Name for the output variable
   * @param a First matrix (NUMERIC type)
   * @param b Second matrix (NUMERIC type)
   * @param scaleA Scale for matrix A (NUMERIC type)
   * @param scaleB Scale for matrix B (NUMERIC type)
   * @return output Scaled FP8 matmul result (NUMERIC type)
   */
  public SDVariable fp8Matmul(String name, SDVariable a, SDVariable b, SDVariable scaleA,
      SDVariable scaleB) {
    SDValidation.validateNumerical("fp8Matmul", "a", a);
    SDValidation.validateNumerical("fp8Matmul", "b", b);
    SDValidation.validateNumerical("fp8Matmul", "scaleA", scaleA);
    SDValidation.validateNumerical("fp8Matmul", "scaleB", scaleB);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Matmul(sd,a, b, scaleA, scaleB).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable fusedAttentionProjection(SDVariable attentionOutput, SDVariable wo) {
    SDValidation.validateNumerical("fusedAttentionProjection", "attentionOutput", attentionOutput);
    SDValidation.validateNumerical("fusedAttentionProjection", "wo", wo);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedAttentionProjection(sd,attentionOutput, wo, null).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param attentionOutput Attention output. Shape: [batch, seqLen, numHeads, headDim] or [batch, seqLen, hidden] (NUMERIC type)
   * @param wo Output projection weight. Shape: [hidden, outDim] or [numHeads * headDim, outDim] (NUMERIC type)
   * @return output Projected attention output. Shape: [batch, seqLen, outDim] (NUMERIC type)
   */
  public SDVariable fusedAttentionProjection(String name, SDVariable attentionOutput,
      SDVariable wo) {
    SDValidation.validateNumerical("fusedAttentionProjection", "attentionOutput", attentionOutput);
    SDValidation.validateNumerical("fusedAttentionProjection", "wo", wo);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedAttentionProjection(sd,attentionOutput, wo, null).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable fusedAttentionProjection(SDVariable attentionOutput, SDVariable wo,
      SDVariable bias) {
    SDValidation.validateNumerical("fusedAttentionProjection", "attentionOutput", attentionOutput);
    SDValidation.validateNumerical("fusedAttentionProjection", "wo", wo);
    if (bias != null) {
      SDValidation.validateNumerical("fusedAttentionProjection", "bias", bias);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedAttentionProjection(sd,attentionOutput, wo, bias).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param attentionOutput Attention output. Shape: [batch, seqLen, numHeads, headDim] or [batch, seqLen, hidden] (NUMERIC type)
   * @param wo Output projection weight. Shape: [hidden, outDim] or [numHeads * headDim, outDim] (NUMERIC type)
   * @param bias Optional output projection bias [outDim], or null (NUMERIC type)
   * @return output Projected attention output. Shape: [batch, seqLen, outDim] (NUMERIC type)
   */
  public SDVariable fusedAttentionProjection(String name, SDVariable attentionOutput, SDVariable wo,
      SDVariable bias) {
    SDValidation.validateNumerical("fusedAttentionProjection", "attentionOutput", attentionOutput);
    SDValidation.validateNumerical("fusedAttentionProjection", "wo", wo);
    if (bias != null) {
      SDValidation.validateNumerical("fusedAttentionProjection", "bias", bias);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedAttentionProjection(sd,attentionOutput, wo, bias).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable fusedBiasDropoutResidual(SDVariable input, SDVariable bias, SDVariable residual,
      double dropoutProb, boolean training) {
    SDValidation.validateNumerical("fusedBiasDropoutResidual", "input", input);
    SDValidation.validateNumerical("fusedBiasDropoutResidual", "bias", bias);
    SDValidation.validateNumerical("fusedBiasDropoutResidual", "residual", residual);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedBiasDropoutResidual(sd,input, bias, residual, dropoutProb, training).outputVariable();
  }

  /**
   * Fused bias addition, dropout, and residual connection in a single kernel.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param bias Bias tensor (NUMERIC type)
   * @param residual Residual connection tensor (NUMERIC type)
   * @param dropoutProb Dropout probability
   * @param training Whether in training mode
   * @return output dropout(input + bias) + residual (NUMERIC type)
   */
  public SDVariable fusedBiasDropoutResidual(String name, SDVariable input, SDVariable bias,
      SDVariable residual, double dropoutProb, boolean training) {
    SDValidation.validateNumerical("fusedBiasDropoutResidual", "input", input);
    SDValidation.validateNumerical("fusedBiasDropoutResidual", "bias", bias);
    SDValidation.validateNumerical("fusedBiasDropoutResidual", "residual", residual);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedBiasDropoutResidual(sd,input, bias, residual, dropoutProb, training).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable fusedElementwiseChain(SDVariable input, SDVariable[] secondaryInputs,
      int[] opCodes) {
    SDValidation.validateNumerical("fusedElementwiseChain", "input", input);
    SDValidation.validateNumerical("fusedElementwiseChain", "secondaryInputs", secondaryInputs);
    Preconditions.checkArgument(secondaryInputs.length >= 0, "secondaryInputs has incorrect size/length. Expected: secondaryInputs.length >= 0, got %s", secondaryInputs.length);
    Preconditions.checkArgument(opCodes.length >= 1, "opCodes has incorrect size/length. Expected: opCodes.length >= 1, got %s", opCodes.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain(sd,input, secondaryInputs, opCodes).outputVariable();
  }

  /**
   * Executes a fused chain of element-wise operations in a single kernel pass.
   * Intermediate values stay in registers instead of global memory. Replaces N separate kernel launches with 1.
   *
   * @param name name May be null. Name for the output variable
   * @param input Primary input array (NUMERIC type)
   * @param secondaryInputs Optional secondary input arrays for binary ops (add, sub, mul, div, leaky_relu, relu6) (NUMERIC type)
   * @param opCodes Op codes: 0=add, 1=sub, 2=mul, 3=div, 10=relu, 11=sigmoid, 12=tanh, 13=gelu, 14=exp, 15=log, 16=abs, 17=neg, 18=square, 19=sqrt, 20=swish, 21=silu, 22=mish, 30=clip, 31=leaky_relu (secondary=alpha), 42=relu6 (secondary=threshold, binary, not unary) (Size: AtLeast(min=1))
   * @return output Result of applying the fused element-wise chain (NUMERIC type)
   */
  public SDVariable fusedElementwiseChain(String name, SDVariable input,
      SDVariable[] secondaryInputs, int[] opCodes) {
    SDValidation.validateNumerical("fusedElementwiseChain", "input", input);
    SDValidation.validateNumerical("fusedElementwiseChain", "secondaryInputs", secondaryInputs);
    Preconditions.checkArgument(secondaryInputs.length >= 0, "secondaryInputs has incorrect size/length. Expected: secondaryInputs.length >= 0, got %s", secondaryInputs.length);
    Preconditions.checkArgument(opCodes.length >= 1, "opCodes has incorrect size/length. Expected: opCodes.length >= 1, got %s", opCodes.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain(sd,input, secondaryInputs, opCodes).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Fused Gaussian Error Linear Unit (GELU) activation function.
   *
   * @param input Input tensor (NUMERIC type)
   * @return output GELU(x) (NUMERIC type)
   */
  public SDVariable fusedGelu(SDVariable input) {
    SDValidation.validateNumerical("fusedGelu", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELU(sd,input).outputVariable();
  }

  /**
   * Fused Gaussian Error Linear Unit (GELU) activation function.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @return output GELU(x) (NUMERIC type)
   */
  public SDVariable fusedGelu(String name, SDVariable input) {
    SDValidation.validateNumerical("fusedGelu", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELU(sd,input).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Fast (sigmoid-approximation) GELU backward pass: gradient of x * sigmoid(1.702 * x).
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable fusedGeluBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("fusedGeluBp", "x", x);
    SDValidation.validateNumerical("fusedGeluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELUBp(sd,x, gradient).outputVariable();
  }

  /**
   * Fast (sigmoid-approximation) GELU backward pass: gradient of x * sigmoid(1.702 * x).
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable fusedGeluBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("fusedGeluBp", "x", x);
    SDValidation.validateNumerical("fusedGeluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELUBp(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Fused GEMM + SwiGLU: combines two matrix multiplications with gated activation.
   *
   * @param input Input tensor (NUMERIC type)
   * @param wGate Gate projection weight (NUMERIC type)
   * @param wUp Up projection weight (NUMERIC type)
   * @return output SwiGLU(input @ wGate, input @ wUp) (NUMERIC type)
   */
  public SDVariable fusedGemmSwiglu(SDVariable input, SDVariable wGate, SDVariable wUp) {
    SDValidation.validateNumerical("fusedGemmSwiglu", "input", input);
    SDValidation.validateNumerical("fusedGemmSwiglu", "wGate", wGate);
    SDValidation.validateNumerical("fusedGemmSwiglu", "wUp", wUp);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu(sd,input, wGate, wUp).outputVariable();
  }

  /**
   * Fused GEMM + SwiGLU: combines two matrix multiplications with gated activation.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param wGate Gate projection weight (NUMERIC type)
   * @param wUp Up projection weight (NUMERIC type)
   * @return output SwiGLU(input @ wGate, input @ wUp) (NUMERIC type)
   */
  public SDVariable fusedGemmSwiglu(String name, SDVariable input, SDVariable wGate,
      SDVariable wUp) {
    SDValidation.validateNumerical("fusedGemmSwiglu", "input", input);
    SDValidation.validateNumerical("fusedGemmSwiglu", "wGate", wGate);
    SDValidation.validateNumerical("fusedGemmSwiglu", "wUp", wUp);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu(sd,input, wGate, wUp).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable fusedLayerNorm(SDVariable input, SDVariable gamma, SDVariable beta,
      double epsilon) {
    SDValidation.validateNumerical("fusedLayerNorm", "input", input);
    SDValidation.validateNumerical("fusedLayerNorm", "gamma", gamma);
    SDValidation.validateNumerical("fusedLayerNorm", "beta", beta);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNorm(sd,input, gamma, beta, epsilon).outputVariable();
  }

  /**
   * Fused layer normalization. Computes mean, variance, normalize, scale and shift in one pass.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param gamma Scale parameter (NUMERIC type)
   * @param beta Bias parameter (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output Layer-normalized output (NUMERIC type)
   */
  public SDVariable fusedLayerNorm(String name, SDVariable input, SDVariable gamma, SDVariable beta,
      double epsilon) {
    SDValidation.validateNumerical("fusedLayerNorm", "input", input);
    SDValidation.validateNumerical("fusedLayerNorm", "gamma", gamma);
    SDValidation.validateNumerical("fusedLayerNorm", "beta", beta);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNorm(sd,input, gamma, beta, epsilon).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable fusedMRoPE(SDVariable input, SDVariable posT, SDVariable posH, SDVariable posW,
      int sectionT, int sectionH, int sectionW, boolean interleaved, double freqBase) {
    SDValidation.validateNumerical("fusedMRoPE", "input", input);
    SDValidation.validateNumerical("fusedMRoPE", "posT", posT);
    SDValidation.validateNumerical("fusedMRoPE", "posH", posH);
    SDValidation.validateNumerical("fusedMRoPE", "posW", posW);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedMRoPE(sd,input, posT, posH, posW, sectionT, sectionH, sectionW, interleaved, freqBase).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable fusedMRoPE(String name, SDVariable input, SDVariable posT, SDVariable posH,
      SDVariable posW, int sectionT, int sectionH, int sectionW, boolean interleaved,
      double freqBase) {
    SDValidation.validateNumerical("fusedMRoPE", "input", input);
    SDValidation.validateNumerical("fusedMRoPE", "posT", posT);
    SDValidation.validateNumerical("fusedMRoPE", "posH", posH);
    SDValidation.validateNumerical("fusedMRoPE", "posW", posW);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedMRoPE(sd,input, posT, posH, posW, sectionT, sectionH, sectionW, interleaved, freqBase).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable fusedMRoPE(SDVariable input, SDVariable posT, SDVariable posH,
      SDVariable posW) {
    SDValidation.validateNumerical("fusedMRoPE", "input", input);
    SDValidation.validateNumerical("fusedMRoPE", "posT", posT);
    SDValidation.validateNumerical("fusedMRoPE", "posH", posH);
    SDValidation.validateNumerical("fusedMRoPE", "posW", posW);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedMRoPE(sd,input, posT, posH, posW, 24, 20, 20, true, 5000000.0).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input tensor [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   * @param posT Temporal positions [batch, seq_len], integer or floating storage (NUMERIC type)
   * @param posH Height positions [batch, seq_len], integer or floating storage (NUMERIC type)
   * @param posW Width positions [batch, seq_len], integer or floating storage (NUMERIC type)
   * @return output Input with M-RoPE applied [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   */
  public SDVariable fusedMRoPE(String name, SDVariable input, SDVariable posT, SDVariable posH,
      SDVariable posW) {
    SDValidation.validateNumerical("fusedMRoPE", "input", input);
    SDValidation.validateNumerical("fusedMRoPE", "posT", posT);
    SDValidation.validateNumerical("fusedMRoPE", "posH", posH);
    SDValidation.validateNumerical("fusedMRoPE", "posW", posW);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedMRoPE(sd,input, posT, posH, posW, 24, 20, 20, true, 5000000.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] fusedNormQuantize(SDVariable input, SDVariable gamma, double epsilon,
      DataType quantizedType) {
    SDValidation.validateNumerical("fusedNormQuantize", "input", input);
    SDValidation.validateNumerical("fusedNormQuantize", "gamma", gamma);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedNormQuantize(sd,input, gamma, epsilon, quantizedType).outputVariables();
  }

  /**
   * RMSNorm over the last axis, scaled by gamma, followed by per-row symmetric quantization onto the grid
   * of the quantized data type: scale = max|row| / qmax, where qmax is the largest finite value of the
   * quantized type, and each code is row / scale rounded to the nearest value of the quantized type.
   * codes * scales reconstructs the normalized rows.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param input Input tensor; the last axis holds the features (NUMERIC type)
   * @param gamma Normalization scale, one value per feature (NUMERIC type)
   * @param epsilon Epsilon added to the mean square of each row
   * @param quantizedType Data type of the codes: a signed integer or floating type, FP8 included
   * @return codes Quantized codes, in the input's shape (NUMERIC type)
   * @return scales Per-row dequantization scales, in the input's shape without the last axis (NUMERIC type)
   */
  public SDVariable[] fusedNormQuantize(String[] names, SDVariable input, SDVariable gamma,
      double epsilon, DataType quantizedType) {
    SDValidation.validateNumerical("fusedNormQuantize", "input", input);
    SDValidation.validateNumerical("fusedNormQuantize", "gamma", gamma);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedNormQuantize(sd,input, gamma, epsilon, quantizedType).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] fusedQkNormRope(SDVariable query, SDVariable key, SDVariable gammaQ,
      SDVariable gammaK, SDVariable position, int ropeType, long positionOffset, int rotaryDims,
      double epsilon, double freqBase, double freqScale) {
    SDValidation.validateNumerical("fusedQkNormRope", "query", query);
    SDValidation.validateNumerical("fusedQkNormRope", "key", key);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaQ", gammaQ);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaK", gammaK);
    if (position != null) {
      SDValidation.validateNumerical("fusedQkNormRope", "position", position);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedQkNormRope(sd,query, key, gammaQ, gammaK, position, ropeType, positionOffset, rotaryDims, epsilon, freqBase, freqScale).outputVariables();
  }

  /**
   * Fused per-head RMSNorm + rotary position embedding of the queries and the keys
   * (QK-norm attention, e.g. Qwen3 / Gemma 3).
   *
   * Each output is fusedRoPE(rmsNorm(input, gamma, epsilon)) with the same rope type,
   * start position, frequency base/scale and rotated width, bit-identical to running
   * the two ops in turn, without materializing the normalized tensor.
   *
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] fusedQkNormRope(String[] names, SDVariable query, SDVariable key,
      SDVariable gammaQ, SDVariable gammaK, SDVariable position, int ropeType, long positionOffset,
      int rotaryDims, double epsilon, double freqBase, double freqScale) {
    SDValidation.validateNumerical("fusedQkNormRope", "query", query);
    SDValidation.validateNumerical("fusedQkNormRope", "key", key);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaQ", gammaQ);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaK", gammaK);
    if (position != null) {
      SDValidation.validateNumerical("fusedQkNormRope", "position", position);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedQkNormRope(sd,query, key, gammaQ, gammaK, position, ropeType, positionOffset, rotaryDims, epsilon, freqBase, freqScale).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] fusedQkNormRope(SDVariable query, SDVariable key, SDVariable gammaQ,
      SDVariable gammaK, int ropeType, long positionOffset, int rotaryDims, double epsilon,
      double freqBase, double freqScale) {
    SDValidation.validateNumerical("fusedQkNormRope", "query", query);
    SDValidation.validateNumerical("fusedQkNormRope", "key", key);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaQ", gammaQ);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaK", gammaK);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedQkNormRope(sd,query, key, gammaQ, gammaK, null, ropeType, positionOffset, rotaryDims, epsilon, freqBase, freqScale).outputVariables();
  }

  /**
   * Fused per-head RMSNorm + rotary position embedding of the queries and the keys
   * (QK-norm attention, e.g. Qwen3 / Gemma 3).
   *
   * Each output is fusedRoPE(rmsNorm(input, gamma, epsilon)) with the same rope type,
   * start position, frequency base/scale and rotated width, bit-identical to running
   * the two ops in turn, without materializing the normalized tensor.
   *
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] fusedQkNormRope(String[] names, SDVariable query, SDVariable key,
      SDVariable gammaQ, SDVariable gammaK, int ropeType, long positionOffset, int rotaryDims,
      double epsilon, double freqBase, double freqScale) {
    SDValidation.validateNumerical("fusedQkNormRope", "query", query);
    SDValidation.validateNumerical("fusedQkNormRope", "key", key);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaQ", gammaQ);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaK", gammaK);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedQkNormRope(sd,query, key, gammaQ, gammaK, null, ropeType, positionOffset, rotaryDims, epsilon, freqBase, freqScale).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] fusedQkNormRope(SDVariable query, SDVariable key, SDVariable gammaQ,
      SDVariable gammaK) {
    SDValidation.validateNumerical("fusedQkNormRope", "query", query);
    SDValidation.validateNumerical("fusedQkNormRope", "key", key);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaQ", gammaQ);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaK", gammaK);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedQkNormRope(sd,query, key, gammaQ, gammaK, null, 0, 0, 0, 1.0E-5, 10000.0, 1.0).outputVariables();
  }

  /**
   * Fused per-head RMSNorm + rotary position embedding of the queries and the keys
   * (QK-norm attention, e.g. Qwen3 / Gemma 3).
   *
   * Each output is fusedRoPE(rmsNorm(input, gamma, epsilon)) with the same rope type,
   * start position, frequency base/scale and rotated width, bit-identical to running
   * the two ops in turn, without materializing the normalized tensor.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param query Queries [batch, seqLen, numQHeads, headDim] (NUMERIC type)
   * @param key Keys [batch, seqLen, numKVHeads, headDim] (NUMERIC type)
   * @param gammaQ Query RMSNorm scale [headDim], any floating type (NUMERIC type)
   * @param gammaK Key RMSNorm scale [headDim], any floating type (NUMERIC type)
   * @return queryOut Normalized, rotated queries (query shape and dtype) (NUMERIC type)
   * @return keyOut Normalized, rotated keys (key shape and dtype) (NUMERIC type)
   */
  public SDVariable[] fusedQkNormRope(String[] names, SDVariable query, SDVariable key,
      SDVariable gammaQ, SDVariable gammaK) {
    SDValidation.validateNumerical("fusedQkNormRope", "query", query);
    SDValidation.validateNumerical("fusedQkNormRope", "key", key);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaQ", gammaQ);
    SDValidation.validateNumerical("fusedQkNormRope", "gammaK", gammaK);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedQkNormRope(sd,query, key, gammaQ, gammaK, null, 0, 0, 0, 1.0E-5, 10000.0, 1.0).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable fusedRmsNormSwiglu(SDVariable input, SDVariable gamma, SDVariable wGate,
      SDVariable wUp, double epsilon) {
    SDValidation.validateNumerical("fusedRmsNormSwiglu", "input", input);
    SDValidation.validateNumerical("fusedRmsNormSwiglu", "gamma", gamma);
    SDValidation.validateNumerical("fusedRmsNormSwiglu", "wGate", wGate);
    SDValidation.validateNumerical("fusedRmsNormSwiglu", "wUp", wUp);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLU(sd,input, gamma, wGate, wUp, epsilon).outputVariable();
  }

  /**
   * Fused RMSNorm + SwiGLU activation. Combines normalization and gated activation
   * into a single kernel for better memory efficiency.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param gamma RMS norm scale (NUMERIC type)
   * @param wGate Gate projection weight (NUMERIC type)
   * @param wUp Up projection weight (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output Result of fused RMSNorm + SwiGLU (NUMERIC type)
   */
  public SDVariable fusedRmsNormSwiglu(String name, SDVariable input, SDVariable gamma,
      SDVariable wGate, SDVariable wUp, double epsilon) {
    SDValidation.validateNumerical("fusedRmsNormSwiglu", "input", input);
    SDValidation.validateNumerical("fusedRmsNormSwiglu", "gamma", gamma);
    SDValidation.validateNumerical("fusedRmsNormSwiglu", "wGate", wGate);
    SDValidation.validateNumerical("fusedRmsNormSwiglu", "wUp", wUp);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLU(sd,input, gamma, wGate, wUp, epsilon).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable fusedRoPE(SDVariable input, SDVariable ropeCache, int startPosition) {
    SDValidation.validateNumerical("fusedRoPE", "input", input);
    if (ropeCache != null) {
      SDValidation.validateNumerical("fusedRoPE", "ropeCache", ropeCache);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE(sd,input, ropeCache, null, startPosition, 0, 10000.0, 1.0, 0).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input tensor [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   * @param ropeCache Precomputed RoPE cache (cos/sin) (NUMERIC type)
   * @param startPosition Start position for RoPE application
   * @return output Input with RoPE applied (NUMERIC type)
   */
  public SDVariable fusedRoPE(String name, SDVariable input, SDVariable ropeCache,
      int startPosition) {
    SDValidation.validateNumerical("fusedRoPE", "input", input);
    if (ropeCache != null) {
      SDValidation.validateNumerical("fusedRoPE", "ropeCache", ropeCache);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE(sd,input, ropeCache, null, startPosition, 0, 10000.0, 1.0, 0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable fusedRoPE(SDVariable input, SDVariable positionOffset, int ropeType,
      double freqBase, double freqScale, int rotaryDims) {
    SDValidation.validateNumerical("fusedRoPE", "input", input);
    if (positionOffset != null) {
      SDValidation.validateNumerical("fusedRoPE", "positionOffset", positionOffset);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE(sd,input, null, positionOffset, 0, ropeType, freqBase, freqScale, rotaryDims).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input tensor [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   * @param positionOffset Scalar INT64 tensor with dynamic position offset for KV cache decode (NUMERIC type)
   * @param ropeType RoPE variant: 0=standard (LLaMA), 1=NeoX, 2=GPT-J
   * @param freqBase Base frequency for RoPE computation
   * @param freqScale Frequency scale factor
   * @param rotaryDims Number of dimensions to rotate (0 = all head dims)
   * @return output Input with RoPE applied (NUMERIC type)
   */
  public SDVariable fusedRoPE(String name, SDVariable input, SDVariable positionOffset,
      int ropeType, double freqBase, double freqScale, int rotaryDims) {
    SDValidation.validateNumerical("fusedRoPE", "input", input);
    if (positionOffset != null) {
      SDValidation.validateNumerical("fusedRoPE", "positionOffset", positionOffset);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE(sd,input, null, positionOffset, 0, ropeType, freqBase, freqScale, rotaryDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] gatedDeltaNetBlock(SDVariable x, SDVariable wqkv, SDVariable wbeta,
      SDVariable wgate, SDVariable wout, SDVariable convWeight, SDVariable convBias,
      SDVariable recurrentStateIn, int numHeads, int headDimK, int headDimV,
      double rmsNormEpsilon) {
    SDValidation.validateNumerical("gatedDeltaNetBlock", "x", x);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wqkv", wqkv);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wbeta", wbeta);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wgate", wgate);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wout", wout);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "convWeight", convWeight);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "convBias", convBias);
    if (recurrentStateIn != null) {
      SDValidation.validateNumerical("gatedDeltaNetBlock", "recurrentStateIn", recurrentStateIn);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaNetBlock(sd,x, wqkv, wbeta, wgate, wout, convWeight, convBias, recurrentStateIn, numHeads, headDimK, headDimV, rmsNormEpsilon).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] gatedDeltaNetBlock(String[] names, SDVariable x, SDVariable wqkv,
      SDVariable wbeta, SDVariable wgate, SDVariable wout, SDVariable convWeight,
      SDVariable convBias, SDVariable recurrentStateIn, int numHeads, int headDimK, int headDimV,
      double rmsNormEpsilon) {
    SDValidation.validateNumerical("gatedDeltaNetBlock", "x", x);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wqkv", wqkv);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wbeta", wbeta);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wgate", wgate);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wout", wout);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "convWeight", convWeight);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "convBias", convBias);
    if (recurrentStateIn != null) {
      SDValidation.validateNumerical("gatedDeltaNetBlock", "recurrentStateIn", recurrentStateIn);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaNetBlock(sd,x, wqkv, wbeta, wgate, wout, convWeight, convBias, recurrentStateIn, numHeads, headDimK, headDimV, rmsNormEpsilon).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] gatedDeltaNetBlock(SDVariable x, SDVariable wqkv, SDVariable wbeta,
      SDVariable wgate, SDVariable wout, SDVariable convWeight, SDVariable convBias, int numHeads,
      int headDimK, int headDimV) {
    SDValidation.validateNumerical("gatedDeltaNetBlock", "x", x);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wqkv", wqkv);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wbeta", wbeta);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wgate", wgate);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wout", wout);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "convWeight", convWeight);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "convBias", convBias);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaNetBlock(sd,x, wqkv, wbeta, wgate, wout, convWeight, convBias, null, numHeads, headDimK, headDimV, 1.0E-5).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] gatedDeltaNetBlock(String[] names, SDVariable x, SDVariable wqkv,
      SDVariable wbeta, SDVariable wgate, SDVariable wout, SDVariable convWeight,
      SDVariable convBias, int numHeads, int headDimK, int headDimV) {
    SDValidation.validateNumerical("gatedDeltaNetBlock", "x", x);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wqkv", wqkv);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wbeta", wbeta);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wgate", wgate);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "wout", wout);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "convWeight", convWeight);
    SDValidation.validateNumerical("gatedDeltaNetBlock", "convBias", convBias);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaNetBlock(sd,x, wqkv, wbeta, wgate, wout, convWeight, convBias, null, numHeads, headDimK, headDimV, 1.0E-5).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] gatedDeltaRule(SDVariable q, SDVariable k, SDVariable v, SDVariable beta,
      SDVariable gate, SDVariable stateIn, SDVariable actualSequenceLength) {
    SDValidation.validateNumerical("gatedDeltaRule", "q", q);
    SDValidation.validateNumerical("gatedDeltaRule", "k", k);
    SDValidation.validateNumerical("gatedDeltaRule", "v", v);
    SDValidation.validateNumerical("gatedDeltaRule", "beta", beta);
    SDValidation.validateNumerical("gatedDeltaRule", "gate", gate);
    if (stateIn != null) {
      SDValidation.validateNumerical("gatedDeltaRule", "stateIn", stateIn);
    }
    if (actualSequenceLength != null) {
      SDValidation.validateNumerical("gatedDeltaRule", "actualSequenceLength", actualSequenceLength);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule(sd,q, k, v, beta, gate, stateIn, actualSequenceLength).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] gatedDeltaRule(String[] names, SDVariable q, SDVariable k, SDVariable v,
      SDVariable beta, SDVariable gate, SDVariable stateIn, SDVariable actualSequenceLength) {
    SDValidation.validateNumerical("gatedDeltaRule", "q", q);
    SDValidation.validateNumerical("gatedDeltaRule", "k", k);
    SDValidation.validateNumerical("gatedDeltaRule", "v", v);
    SDValidation.validateNumerical("gatedDeltaRule", "beta", beta);
    SDValidation.validateNumerical("gatedDeltaRule", "gate", gate);
    if (stateIn != null) {
      SDValidation.validateNumerical("gatedDeltaRule", "stateIn", stateIn);
    }
    if (actualSequenceLength != null) {
      SDValidation.validateNumerical("gatedDeltaRule", "actualSequenceLength", actualSequenceLength);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule(sd,q, k, v, beta, gate, stateIn, actualSequenceLength).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] gatedDeltaRule(SDVariable q, SDVariable k, SDVariable v, SDVariable beta,
      SDVariable gate, SDVariable stateIn) {
    SDValidation.validateNumerical("gatedDeltaRule", "q", q);
    SDValidation.validateNumerical("gatedDeltaRule", "k", k);
    SDValidation.validateNumerical("gatedDeltaRule", "v", v);
    SDValidation.validateNumerical("gatedDeltaRule", "beta", beta);
    SDValidation.validateNumerical("gatedDeltaRule", "gate", gate);
    if (stateIn != null) {
      SDValidation.validateNumerical("gatedDeltaRule", "stateIn", stateIn);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule(sd,q, k, v, beta, gate, stateIn, null).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
   * @param q Query tensor [batch, seqLen, numHeads, headDimK] (NUMERIC type)
   * @param k Key tensor [batch, seqLen, numHeads, headDimK] (L2-normalized) (NUMERIC type)
   * @param v Value tensor [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @param beta Per-step learning rate [batch, seqLen, numHeads] (NUMERIC type)
   * @param gate Decay gate (pre-exp) [batch, seqLen, numHeads] (NUMERIC type)
   * @param stateIn Previous recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   * @return output Attention output [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @return stateOut Final recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   */
  public SDVariable[] gatedDeltaRule(String[] names, SDVariable q, SDVariable k, SDVariable v,
      SDVariable beta, SDVariable gate, SDVariable stateIn) {
    SDValidation.validateNumerical("gatedDeltaRule", "q", q);
    SDValidation.validateNumerical("gatedDeltaRule", "k", k);
    SDValidation.validateNumerical("gatedDeltaRule", "v", v);
    SDValidation.validateNumerical("gatedDeltaRule", "beta", beta);
    SDValidation.validateNumerical("gatedDeltaRule", "gate", gate);
    if (stateIn != null) {
      SDValidation.validateNumerical("gatedDeltaRule", "stateIn", stateIn);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule(sd,q, k, v, beta, gate, stateIn, null).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] gatedDeltaRule(SDVariable q, SDVariable k, SDVariable v, SDVariable beta,
      SDVariable gate) {
    SDValidation.validateNumerical("gatedDeltaRule", "q", q);
    SDValidation.validateNumerical("gatedDeltaRule", "k", k);
    SDValidation.validateNumerical("gatedDeltaRule", "v", v);
    SDValidation.validateNumerical("gatedDeltaRule", "beta", beta);
    SDValidation.validateNumerical("gatedDeltaRule", "gate", gate);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule(sd,q, k, v, beta, gate, null, null).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
   * @param q Query tensor [batch, seqLen, numHeads, headDimK] (NUMERIC type)
   * @param k Key tensor [batch, seqLen, numHeads, headDimK] (L2-normalized) (NUMERIC type)
   * @param v Value tensor [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @param beta Per-step learning rate [batch, seqLen, numHeads] (NUMERIC type)
   * @param gate Decay gate (pre-exp) [batch, seqLen, numHeads] (NUMERIC type)
   * @return output Attention output [batch, seqLen, numHeads, headDimV] (NUMERIC type)
   * @return stateOut Final recurrent state [batch, numHeads, headDimK, headDimV] (NUMERIC type)
   */
  public SDVariable[] gatedDeltaRule(String[] names, SDVariable q, SDVariable k, SDVariable v,
      SDVariable beta, SDVariable gate) {
    SDValidation.validateNumerical("gatedDeltaRule", "q", q);
    SDValidation.validateNumerical("gatedDeltaRule", "k", k);
    SDValidation.validateNumerical("gatedDeltaRule", "v", v);
    SDValidation.validateNumerical("gatedDeltaRule", "beta", beta);
    SDValidation.validateNumerical("gatedDeltaRule", "gate", gate);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule(sd,q, k, v, beta, gate, null, null).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] gatedDeltaRuleWithPrefix(SDVariable q, SDVariable k, SDVariable v,
      SDVariable beta, SDVariable gate, SDVariable stateIn, SDVariable actualSequenceLength) {
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "q", q);
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "k", k);
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "v", v);
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "beta", beta);
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "gate", gate);
    if (stateIn != null) {
      SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "stateIn", stateIn);
    }
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "actualSequenceLength", actualSequenceLength);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRuleWithPrefix(sd,q, k, v, beta, gate, stateIn, actualSequenceLength).outputVariables();
  }

  /**
   * Gated Delta Rule with per-timestep state checkpoints (accepted-prefix capture).
   *
   * Same recurrence as gatedDeltaRule, but requires the actualSequenceLength scalar and also produces a
   * time-leading prefix tensor whose slot t holds the recurrent state after consuming input rows 0..t,
   * for t from 0 through actualSequenceLength - 2. The state after the last consumed row is stateOut.
   * Used by bundled-MTP accepted-prefix state selection.
   *
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] gatedDeltaRuleWithPrefix(String[] names, SDVariable q, SDVariable k,
      SDVariable v, SDVariable beta, SDVariable gate, SDVariable stateIn,
      SDVariable actualSequenceLength) {
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "q", q);
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "k", k);
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "v", v);
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "beta", beta);
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "gate", gate);
    if (stateIn != null) {
      SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "stateIn", stateIn);
    }
    SDValidation.validateNumerical("gatedDeltaRuleWithPrefix", "actualSequenceLength", actualSequenceLength);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRuleWithPrefix(sd,q, k, v, beta, gate, stateIn, actualSequenceLength).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * GeGLU gated activation: splits the last dimension in half into gate/up and computes
   * the tanh-GELU of gate times up.
   *
   * @param x Input variable; last dimension must be even (NUMERIC type)
   * @return output tanh-GELU(x[...,:half]) * x[...,half:] (NUMERIC type)
   */
  public SDVariable geglu(SDVariable x) {
    SDValidation.validateNumerical("geglu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GeGLU(sd,x).outputVariable();
  }

  /**
   * GeGLU gated activation: splits the last dimension in half into gate/up and computes
   * the tanh-GELU of gate times up.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable; last dimension must be even (NUMERIC type)
   * @return output tanh-GELU(x[...,:half]) * x[...,half:] (NUMERIC type)
   */
  public SDVariable geglu(String name, SDVariable x) {
    SDValidation.validateNumerical("geglu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GeGLU(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * GELU activation function - Gaussian Error Linear Units
   * For more details, see <i>Gaussian Error Linear Units (GELUs)</i> - <a href="https://arxiv.org/abs/1606.08415">https://arxiv.org/abs/1606.08415</a>
   * This method uses the sigmoid approximation
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable gelu(SDVariable x) {
    SDValidation.validateNumerical("gelu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.GELU(sd,x).outputVariable();
  }

  /**
   * GELU activation function - Gaussian Error Linear Units
   * For more details, see <i>Gaussian Error Linear Units (GELUs)</i> - <a href="https://arxiv.org/abs/1606.08415">https://arxiv.org/abs/1606.08415</a>
   * This method uses the sigmoid approximation
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable gelu(String name, SDVariable x) {
    SDValidation.validateNumerical("gelu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.GELU(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable ggmlQMatMul(SDVariable activations, SDVariable packedWeights, int quantType,
      long n, long k, int outputDtype) {
    SDValidation.validateNumerical("ggmlQMatMul", "activations", activations);
    SDValidation.validateNumerical("ggmlQMatMul", "packedWeights", packedWeights);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul(sd,activations, packedWeights, quantType, n, k, outputDtype).outputVariable();
  }

  /**
   * Runtime quantized matmul against GGML-packed weights: dequantizes the packed
   * weight on the fly (fp32 accumulation) without materializing a dense weight.
   *
   * @param name name May be null. Name for the output variable
   * @param activations Activations [M, K] or [B, S, K] (FLOAT32, HALF, BFLOAT16 or DOUBLE) (NUMERIC type)
   * @param packedWeights Packed GGML quantized weight bytes (INT8, rank 1) for a logical [N, K] weight (NUMERIC type)
   * @param quantType GGML quantization type: 4=Q8_0, 8=Q4_K, 10=Q6_K
   * @param n Number of weight rows (output columns)
   * @param k Inner dimension (must be divisible by the quant block size)
   * @param outputDtype Output dtype: 0=FLOAT32, 1=HALF, 2=BFLOAT16, 3=DOUBLE
   * @return output out = activations @ dequant(weight)^T, [M, N] or [B, S, N] (NUMERIC type)
   */
  public SDVariable ggmlQMatMul(String name, SDVariable activations, SDVariable packedWeights,
      int quantType, long n, long k, int outputDtype) {
    SDValidation.validateNumerical("ggmlQMatMul", "activations", activations);
    SDValidation.validateNumerical("ggmlQMatMul", "packedWeights", packedWeights);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul(sd,activations, packedWeights, quantType, n, k, outputDtype).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable ggmlQMatMulLora(SDVariable activations, SDVariable packedWeights,
      SDVariable loraA, SDVariable loraB, double scaling, int quantType, long n, long k,
      int outputDtype) {
    SDValidation.validateNumerical("ggmlQMatMulLora", "activations", activations);
    SDValidation.validateNumerical("ggmlQMatMulLora", "packedWeights", packedWeights);
    SDValidation.validateNumerical("ggmlQMatMulLora", "loraA", loraA);
    SDValidation.validateNumerical("ggmlQMatMulLora", "loraB", loraB);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulLora(sd,activations, packedWeights, loraA, loraB, scaling, quantType, n, k, outputDtype).outputVariable();
  }

  /**
   * Fused QLoRA op: runtime quantized base matmul (frozen GGML-packed weight) plus a
   * trainable low-rank LoRA residual, computed in a single op.
   *
   * @param name name May be null. Name for the output variable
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
  public SDVariable ggmlQMatMulLora(String name, SDVariable activations, SDVariable packedWeights,
      SDVariable loraA, SDVariable loraB, double scaling, int quantType, long n, long k,
      int outputDtype) {
    SDValidation.validateNumerical("ggmlQMatMulLora", "activations", activations);
    SDValidation.validateNumerical("ggmlQMatMulLora", "packedWeights", packedWeights);
    SDValidation.validateNumerical("ggmlQMatMulLora", "loraA", loraA);
    SDValidation.validateNumerical("ggmlQMatMulLora", "loraB", loraB);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulLora(sd,activations, packedWeights, loraA, loraB, scaling, quantType, n, k, outputDtype).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * GPU-accelerated top-K sampling for autoregressive text generation.
   *
   * @param logits Logit scores (NUMERIC type)
   * @param k Number of top candidates
   * @param temperature Sampling temperature
   * @return output Sampled token indices (NUMERIC type)
   */
  public SDVariable gpuTopKSample(SDVariable logits, int k, double temperature) {
    SDValidation.validateNumerical("gpuTopKSample", "logits", logits);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopKSample(sd,logits, k, temperature).outputVariable();
  }

  /**
   * GPU-accelerated top-K sampling for autoregressive text generation.
   *
   * @param name name May be null. Name for the output variable
   * @param logits Logit scores (NUMERIC type)
   * @param k Number of top candidates
   * @param temperature Sampling temperature
   * @return output Sampled token indices (NUMERIC type)
   */
  public SDVariable gpuTopKSample(String name, SDVariable logits, int k, double temperature) {
    SDValidation.validateNumerical("gpuTopKSample", "logits", logits);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopKSample(sd,logits, k, temperature).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * GPU-accelerated nucleus (top-P) sampling for autoregressive text generation.
   *
   * @param logits Logit scores (NUMERIC type)
   * @param p Cumulative probability threshold (nucleus)
   * @param temperature Sampling temperature
   * @return output Sampled token indices (NUMERIC type)
   */
  public SDVariable gpuTopPSample(SDVariable logits, double p, double temperature) {
    SDValidation.validateNumerical("gpuTopPSample", "logits", logits);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopPSample(sd,logits, p, temperature).outputVariable();
  }

  /**
   * GPU-accelerated nucleus (top-P) sampling for autoregressive text generation.
   *
   * @param name name May be null. Name for the output variable
   * @param logits Logit scores (NUMERIC type)
   * @param p Cumulative probability threshold (nucleus)
   * @param temperature Sampling temperature
   * @return output Sampled token indices (NUMERIC type)
   */
  public SDVariable gpuTopPSample(String name, SDVariable logits, double p, double temperature) {
    SDValidation.validateNumerical("gpuTopPSample", "logits", logits);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopPSample(sd,logits, p, temperature).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable groupedQueryAttention(SDVariable query, SDVariable key, SDVariable value,
      double scale, boolean isCausal, int numHeads, int numKvHeads) {
    SDValidation.validateNumerical("groupedQueryAttention", "query", query);
    SDValidation.validateNumerical("groupedQueryAttention", "key", key);
    SDValidation.validateNumerical("groupedQueryAttention", "value", value);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.GroupedQueryAttention(sd,query, key, value, scale, isCausal, numHeads, numKvHeads).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param query Query tensor. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param key Key tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param value Value tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param scale Scaling factor. 0 = auto (1/sqrt(headDim))
   * @param isCausal Whether to apply causal masking
   * @param numHeads Number of query attention heads
   * @param numKvHeads Number of KV heads (must divide numHeads evenly)
   * @return output Attention output. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable groupedQueryAttention(String name, SDVariable query, SDVariable key,
      SDVariable value, double scale, boolean isCausal, int numHeads, int numKvHeads) {
    SDValidation.validateNumerical("groupedQueryAttention", "query", query);
    SDValidation.validateNumerical("groupedQueryAttention", "key", key);
    SDValidation.validateNumerical("groupedQueryAttention", "value", value);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.GroupedQueryAttention(sd,query, key, value, scale, isCausal, numHeads, numKvHeads).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable hardSigmoid(SDVariable x) {
    SDValidation.validateNumerical("hardSigmoid", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.HardSigmoid(sd,x).outputVariable();
  }

  /**
   * Element-wise hard sigmoid function:
   * out[i] = 0 if in[i] &lt;= -2.5
   * out[i] = 0.2*in[i]+0.5 if -2.5 &lt; in[i] &lt; 2.5
   * out[i] = 1 if in[i] &gt;= 2.5
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable hardSigmoid(String name, SDVariable x) {
    SDValidation.validateNumerical("hardSigmoid", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.HardSigmoid(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Hard sigmoid backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable hardSigmoidBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("hardSigmoidBp", "x", x);
    SDValidation.validateNumerical("hardSigmoidBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidBp(sd,x, gradient).outputVariable();
  }

  /**
   * Hard sigmoid backward pass: dOut/dIn given input and gradient at output.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable hardSigmoidBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("hardSigmoidBp", "x", x);
    SDValidation.validateNumerical("hardSigmoidBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidBp(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable hardTanh(SDVariable x) {
    SDValidation.validateNumerical("hardTanh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.HardTanh(sd,x).outputVariable();
  }

  /**
   * Element-wise hard tanh function:
   * out[i] = -1 if in[i] &lt;= -1
   * out[i] = in[i] if -1 &lt; in[i] &lt; 1
   * out[i] = 1 if in[i] &gt;= 1
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable hardTanh(String name, SDVariable x) {
    SDValidation.validateNumerical("hardTanh", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.HardTanh(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Hard tanh backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable hardTanhBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("hardTanhBp", "x", x);
    SDValidation.validateNumerical("hardTanhBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhBp(sd,x, gradient).outputVariable();
  }

  /**
   * Hard tanh backward pass: dOut/dIn given input and gradient at output.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable hardTanhBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("hardTanhBp", "x", x);
    SDValidation.validateNumerical("hardTanhBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhBp(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Derivative (dOut/dIn) of the element-wise hard Tanh function - hardTanh(INDArray)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable hardTanhDerivative(SDVariable x) {
    SDValidation.validateNumerical("hardTanhDerivative", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhDerivative(sd,x).outputVariable();
  }

  /**
   * Derivative (dOut/dIn) of the element-wise hard Tanh function - hardTanh(INDArray)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable hardTanhDerivative(String name, SDVariable x) {
    SDValidation.validateNumerical("hardTanhDerivative", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhDerivative(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Dequantizes quantized KV cache tensors back to floating point.
   *
   * @param input Quantized key or value tensor, rows of the format's code bytes (rowLen for INT8/FP8, the compact ceil(rowLen / 2) packed bytes for INT4) (NUMERIC type)
   * @param scale Quantization scales, one per row (NUMERIC type)
   * @param quantType Quantization type (0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4)
   * @return output Dequantized tensor [..., rowLen] (NUMERIC type)
   */
  public SDVariable kvCacheDequantize(SDVariable input, SDVariable scale, int quantType) {
    SDValidation.validateNumerical("kvCacheDequantize", "input", input);
    SDValidation.validateNumerical("kvCacheDequantize", "scale", scale);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize(sd,input, scale, quantType, 0).outputVariable();
  }

  /**
   * Dequantizes quantized KV cache tensors back to floating point.
   *
   * @param name name May be null. Name for the output variable
   * @param input Quantized key or value tensor, rows of the format's code bytes (rowLen for INT8/FP8, the compact ceil(rowLen / 2) packed bytes for INT4) (NUMERIC type)
   * @param scale Quantization scales, one per row (NUMERIC type)
   * @param quantType Quantization type (0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4)
   * @return output Dequantized tensor [..., rowLen] (NUMERIC type)
   */
  public SDVariable kvCacheDequantize(String name, SDVariable input, SDVariable scale,
      int quantType) {
    SDValidation.validateNumerical("kvCacheDequantize", "input", input);
    SDValidation.validateNumerical("kvCacheDequantize", "scale", scale);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize(sd,input, scale, quantType, 0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable kvCacheDequantize(SDVariable input, SDVariable scale, int quantType,
      long rowLen) {
    SDValidation.validateNumerical("kvCacheDequantize", "input", input);
    SDValidation.validateNumerical("kvCacheDequantize", "scale", scale);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize(sd,input, scale, quantType, rowLen).outputVariable();
  }

  /**
   * Dequantizes quantized KV cache tensors back to floating point.
   *
   * @param name name May be null. Name for the output variable
   * @param input Quantized key or value tensor, rows of the format's code bytes (rowLen for INT8/FP8, the compact ceil(rowLen / 2) packed bytes for INT4) (NUMERIC type)
   * @param scale Quantization scales, one per row (NUMERIC type)
   * @param quantType Quantization type (0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4)
   * @param rowLen Elements per output row. Required (greater than 0) for INT4, whose ceil(rowLen / 2) packed bytes hold both 2k - 1 and 2k elements; 0 means the quantized row width, which INT8/FP8 rows state (one code per element)
   * @return output Dequantized tensor [..., rowLen] (NUMERIC type)
   */
  public SDVariable kvCacheDequantize(String name, SDVariable input, SDVariable scale,
      int quantType, long rowLen) {
    SDValidation.validateNumerical("kvCacheDequantize", "input", input);
    SDValidation.validateNumerical("kvCacheDequantize", "scale", scale);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize(sd,input, scale, quantType, rowLen).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable kvCacheQuantize(SDVariable input, int quantType, boolean inlineScale) {
    SDValidation.validateNumerical("kvCacheQuantize", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize(sd,input, quantType, inlineScale).outputVariable();
  }

  /**
   * Quantizes KV cache tensors for memory-efficient inference. The quantized tensor is the input shape
   * with the last dimension replaced by the row's code bytes (rowLen for INT8/FP8, ceil(rowLen / 2) for
   * INT4), plus 4 for the float32 scale when inlineScale is set.
   *
   * @param name name May be null. Name for the output variable
   * @param input Key or value tensor to quantize (NUMERIC type)
   * @param quantType Quantization type
   * @param inlineScale Row-inline layout: each output row holds its code bytes (rowLen for INT8/FP8, the compact ceil(rowLen / 2) packed bytes for INT4) followed by its float32 scale
   * @return output Quantized tensor (NUMERIC type)
   */
  public SDVariable kvCacheQuantize(String name, SDVariable input, int quantType,
      boolean inlineScale) {
    SDValidation.validateNumerical("kvCacheQuantize", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize(sd,input, quantType, inlineScale).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] kvCacheUpdate(SDVariable keyCache, SDVariable valueCache, SDVariable newKeys,
      SDVariable newValues, int startPosition) {
    SDValidation.validateNumerical("kvCacheUpdate", "keyCache", keyCache);
    SDValidation.validateNumerical("kvCacheUpdate", "valueCache", valueCache);
    SDValidation.validateNumerical("kvCacheUpdate", "newKeys", newKeys);
    SDValidation.validateNumerical("kvCacheUpdate", "newValues", newValues);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheUpdate(sd,keyCache, valueCache, newKeys, newValues, startPosition).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
   * @param keyCache Existing key cache. Shape: [batch, maxSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param valueCache Existing value cache. Shape: [batch, maxSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param newKeys New keys to insert. Shape: [batch, newSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param newValues New values to insert. Shape: [batch, newSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param startPosition Position in cache where new keys/values should be inserted
   * @return updatedKeyCache Updated key cache (NUMERIC type)
   * @return updatedValueCache Updated value cache (NUMERIC type)
   */
  public SDVariable[] kvCacheUpdate(String[] names, SDVariable keyCache, SDVariable valueCache,
      SDVariable newKeys, SDVariable newValues, int startPosition) {
    SDValidation.validateNumerical("kvCacheUpdate", "keyCache", keyCache);
    SDValidation.validateNumerical("kvCacheUpdate", "valueCache", valueCache);
    SDValidation.validateNumerical("kvCacheUpdate", "newKeys", newKeys);
    SDValidation.validateNumerical("kvCacheUpdate", "newValues", newValues);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheUpdate(sd,keyCache, valueCache, newKeys, newValues, startPosition).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable kvScatter(SDVariable present, SDVariable staticBuffer, long cachePos) {
    SDValidation.validateNumerical("kvScatter", "present", present);
    SDValidation.validateNumerical("kvScatter", "staticBuffer", staticBuffer);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.KvScatter(sd,present, staticBuffer, cachePos, 1).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param present Present KV tensor from decoder output. Shape: [batch, heads, seqLen, dim] (NUMERIC type)
   * @param staticBuffer Static KV cache buffer. Shape: [batch, heads, maxKvLen, dim]. Updated in-place. (NUMERIC type)
   * @param cachePos Position in static buffer to write the new entry
   * @return output The updated static buffer: same shape and type as staticBuffer (in-place) (NUMERIC type)
   */
  public SDVariable kvScatter(String name, SDVariable present, SDVariable staticBuffer,
      long cachePos) {
    SDValidation.validateNumerical("kvScatter", "present", present);
    SDValidation.validateNumerical("kvScatter", "staticBuffer", staticBuffer);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.KvScatter(sd,present, staticBuffer, cachePos, 1).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable kvScatter(SDVariable present, SDVariable staticBuffer, long cachePos,
      int numPairs) {
    SDValidation.validateNumerical("kvScatter", "present", present);
    SDValidation.validateNumerical("kvScatter", "staticBuffer", staticBuffer);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.KvScatter(sd,present, staticBuffer, cachePos, numPairs).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param present Present KV tensor from decoder output. Shape: [batch, heads, seqLen, dim] (NUMERIC type)
   * @param staticBuffer Static KV cache buffer. Shape: [batch, heads, maxKvLen, dim]. Updated in-place. (NUMERIC type)
   * @param cachePos Position in static buffer to write the new entry
   * @param numPairs Number of present/static KV pairs. When &gt; 1, inputs are [present_0..N-1, static_0..N-1]
   * @return output The updated static buffer: same shape and type as staticBuffer (in-place) (NUMERIC type)
   */
  public SDVariable kvScatter(String name, SDVariable present, SDVariable staticBuffer,
      long cachePos, int numPairs) {
    SDValidation.validateNumerical("kvScatter", "present", present);
    SDValidation.validateNumerical("kvScatter", "staticBuffer", staticBuffer);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.KvScatter(sd,present, staticBuffer, cachePos, numPairs).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable l2Normalize(SDVariable input, double eps) {
    SDValidation.validateNumerical("l2Normalize", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.L2Normalize(sd,input, eps).outputVariable();
  }

  /**
   * L2 normalization along the last dimension (native op l2_normalize):
   *
   * output = input / sqrt(sum(input^2, axis=-1) + eps)
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable, {@code rank >= 1} (NUMERIC type)
   * @param eps Added to the sum of squares before the square root
   * @return output Input scaled to unit L2 norm along the last dimension (NUMERIC type)
   */
  public SDVariable l2Normalize(String name, SDVariable input, double eps) {
    SDValidation.validateNumerical("l2Normalize", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.L2Normalize(sd,input, eps).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * L2 normalization along the last dimension (native op l2_normalize):
   *
   * output = input / sqrt(sum(input^2, axis=-1) + eps)
   *
   * @param input Input variable, {@code rank >= 1} (NUMERIC type)
   * @return output Input scaled to unit L2 norm along the last dimension (NUMERIC type)
   */
  public SDVariable l2Normalize(SDVariable input) {
    SDValidation.validateNumerical("l2Normalize", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.L2Normalize(sd,input, 1.0E-12).outputVariable();
  }

  /**
   * L2 normalization along the last dimension (native op l2_normalize):
   *
   * output = input / sqrt(sum(input^2, axis=-1) + eps)
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable, {@code rank >= 1} (NUMERIC type)
   * @return output Input scaled to unit L2 norm along the last dimension (NUMERIC type)
   */
  public SDVariable l2Normalize(String name, SDVariable input) {
    SDValidation.validateNumerical("l2Normalize", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.L2Normalize(sd,input, 1.0E-12).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable layerNorm(SDVariable input, SDVariable gain, SDVariable bias,
      boolean channelsFirst, long... dimensions) {
    SDValidation.validateNumerical("layerNorm", "input", input);
    SDValidation.validateNumerical("layerNorm", "gain", gain);
    if (bias != null) {
      SDValidation.validateNumerical("layerNorm", "bias", bias);
    }
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNorm(sd,input, gain, bias, channelsFirst, dimensions).outputVariable();
  }

  /**
   * Apply Layer Normalization
   *
   * y = gain * standardize(x) + bias
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable (NUMERIC type)
   * @param gain Gain (NUMERIC type)
   * @param bias Bias (NUMERIC type)
   * @param channelsFirst For 2D input - unused. True for NCHW (minibatch, channels, height, width), false for NHWC data
   * @param dimensions Dimensions to perform layer norm over - dimension=1 for 2d/MLP data, dimension=1,2,3 for CNNs (Size: AtLeast(min=1))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable layerNorm(String name, SDVariable input, SDVariable gain, SDVariable bias,
      boolean channelsFirst, long... dimensions) {
    SDValidation.validateNumerical("layerNorm", "input", input);
    SDValidation.validateNumerical("layerNorm", "gain", gain);
    if (bias != null) {
      SDValidation.validateNumerical("layerNorm", "bias", bias);
    }
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNorm(sd,input, gain, bias, channelsFirst, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable layerNorm(SDVariable input, SDVariable gain, boolean channelsFirst,
      long... dimensions) {
    SDValidation.validateNumerical("layerNorm", "input", input);
    SDValidation.validateNumerical("layerNorm", "gain", gain);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNorm(sd,input, gain, null, channelsFirst, dimensions).outputVariable();
  }

  /**
   * Apply Layer Normalization
   *
   * y = gain * standardize(x) + bias
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable (NUMERIC type)
   * @param gain Gain (NUMERIC type)
   * @param channelsFirst For 2D input - unused. True for NCHW (minibatch, channels, height, width), false for NHWC data
   * @param dimensions Dimensions to perform layer norm over - dimension=1 for 2d/MLP data, dimension=1,2,3 for CNNs (Size: AtLeast(min=1))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable layerNorm(String name, SDVariable input, SDVariable gain, boolean channelsFirst,
      long... dimensions) {
    SDValidation.validateNumerical("layerNorm", "input", input);
    SDValidation.validateNumerical("layerNorm", "gain", gain);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNorm(sd,input, gain, null, channelsFirst, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable leakyRelu(SDVariable x, double alpha) {
    SDValidation.validateNumerical("leakyRelu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.LeakyReLU(sd,x, alpha).outputVariable();
  }

  /**
   * Element-wise leaky ReLU function:
   * out = x if x &gt;= 0.0
   * out = alpha * x if x &lt; 0.0
   * Alpha value is most commonly set to 0.01
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param alpha Cutoff - commonly 0.01
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable leakyRelu(String name, SDVariable x, double alpha) {
    SDValidation.validateNumerical("leakyRelu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.LeakyReLU(sd,x, alpha).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable leakyReluBp(SDVariable x, SDVariable gradient, double alpha) {
    SDValidation.validateNumerical("leakyReluBp", "x", x);
    SDValidation.validateNumerical("leakyReluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp(sd,x, gradient, alpha).outputVariable();
  }

  /**
   * Leaky ReLU backward pass: dOut/dIn given input, gradient at output and alpha. Distinct
   * from leakyReluDerivative, which takes only the input (local derivative, no gradient).
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @param alpha Cutoff - commonly 0.01
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable leakyReluBp(String name, SDVariable x, SDVariable gradient, double alpha) {
    SDValidation.validateNumerical("leakyReluBp", "x", x);
    SDValidation.validateNumerical("leakyReluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp(sd,x, gradient, alpha).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Leaky ReLU backward pass: dOut/dIn given input, gradient at output and alpha. Distinct
   * from leakyReluDerivative, which takes only the input (local derivative, no gradient).
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable leakyReluBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("leakyReluBp", "x", x);
    SDValidation.validateNumerical("leakyReluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp(sd,x, gradient, 0.01).outputVariable();
  }

  /**
   * Leaky ReLU backward pass: dOut/dIn given input, gradient at output and alpha. Distinct
   * from leakyReluDerivative, which takes only the input (local derivative, no gradient).
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable leakyReluBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("leakyReluBp", "x", x);
    SDValidation.validateNumerical("leakyReluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp(sd,x, gradient, 0.01).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Leaky ReLU derivative: dOut/dIn given input.
   *
   * @param x Input variable (NUMERIC type)
   * @param alpha Cutoff - commonly 0.01
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable leakyReluDerivative(SDVariable x, double alpha) {
    SDValidation.validateNumerical("leakyReluDerivative", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUDerivative(sd,x, alpha).outputVariable();
  }

  /**
   * Leaky ReLU derivative: dOut/dIn given input.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param alpha Cutoff - commonly 0.01
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable leakyReluDerivative(String name, SDVariable x, double alpha) {
    SDValidation.validateNumerical("leakyReluDerivative", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUDerivative(sd,x, alpha).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Whole-array sort, in native key order.
   *
   * @param input Array to sort (NUMERIC type)
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public SDVariable legacySort(SDVariable input) {
    SDValidation.validateNumerical("legacySort", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySort(sd,input, false).outputVariable();
  }

  /**
   * Whole-array sort, in native key order.
   *
   * @param name name May be null. Name for the output variable
   * @param input Array to sort (NUMERIC type)
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public SDVariable legacySort(String name, SDVariable input) {
    SDValidation.validateNumerical("legacySort", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySort(sd,input, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Whole-array sort, in native key order.
   *
   * @param input Array to sort (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public SDVariable legacySort(SDVariable input, boolean descending) {
    SDValidation.validateNumerical("legacySort", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySort(sd,input, descending).outputVariable();
  }

  /**
   * Whole-array sort, in native key order.
   *
   * @param name name May be null. Name for the output variable
   * @param input Array to sort (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public SDVariable legacySort(String name, SDVariable input, boolean descending) {
    SDValidation.validateNumerical("legacySort", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySort(sd,input, descending).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Whole-array key/value pair sort, ordered by the keys array.
   *
   * @param keys Keys - drives the sort order (NUMERIC type)
   * @param values Values - carried along, reordered to match keys (NUMERIC type)
   * @return keysOut Keys, sorted (NUMERIC type)
   * @return valuesOut Values, reordered to match sorted keys (NUMERIC type)
   */
  public SDVariable[] legacySortByKey(SDVariable keys, SDVariable values) {
    SDValidation.validateNumerical("legacySortByKey", "keys", keys);
    SDValidation.validateNumerical("legacySortByKey", "values", values);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByKey(sd,keys, values, false).outputVariables();
  }

  /**
   * Whole-array key/value pair sort, ordered by the keys array.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param keys Keys - drives the sort order (NUMERIC type)
   * @param values Values - carried along, reordered to match keys (NUMERIC type)
   * @return keysOut Keys, sorted (NUMERIC type)
   * @return valuesOut Values, reordered to match sorted keys (NUMERIC type)
   */
  public SDVariable[] legacySortByKey(String[] names, SDVariable keys, SDVariable values) {
    SDValidation.validateNumerical("legacySortByKey", "keys", keys);
    SDValidation.validateNumerical("legacySortByKey", "values", values);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByKey(sd,keys, values, false).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] legacySortByKey(SDVariable keys, SDVariable values, boolean descending) {
    SDValidation.validateNumerical("legacySortByKey", "keys", keys);
    SDValidation.validateNumerical("legacySortByKey", "values", values);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByKey(sd,keys, values, descending).outputVariables();
  }

  /**
   * Whole-array key/value pair sort, ordered by the keys array.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param keys Keys - drives the sort order (NUMERIC type)
   * @param values Values - carried along, reordered to match keys (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @return keysOut Keys, sorted (NUMERIC type)
   * @return valuesOut Values, reordered to match sorted keys (NUMERIC type)
   */
  public SDVariable[] legacySortByKey(String[] names, SDVariable keys, SDVariable values,
      boolean descending) {
    SDValidation.validateNumerical("legacySortByKey", "keys", keys);
    SDValidation.validateNumerical("legacySortByKey", "values", values);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByKey(sd,keys, values, descending).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Whole-array key/value pair sort, ordered by the values array.
   *
   * @param keys Keys - carried along, reordered to match sorted values (NUMERIC type)
   * @param values Values - drives the sort order (NUMERIC type)
   * @return keysOut Keys, reordered to match sorted values (NUMERIC type)
   * @return valuesOut Values, sorted (NUMERIC type)
   */
  public SDVariable[] legacySortByValue(SDVariable keys, SDVariable values) {
    SDValidation.validateNumerical("legacySortByValue", "keys", keys);
    SDValidation.validateNumerical("legacySortByValue", "values", values);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByValue(sd,keys, values, false).outputVariables();
  }

  /**
   * Whole-array key/value pair sort, ordered by the values array.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param keys Keys - carried along, reordered to match sorted values (NUMERIC type)
   * @param values Values - drives the sort order (NUMERIC type)
   * @return keysOut Keys, reordered to match sorted values (NUMERIC type)
   * @return valuesOut Values, sorted (NUMERIC type)
   */
  public SDVariable[] legacySortByValue(String[] names, SDVariable keys, SDVariable values) {
    SDValidation.validateNumerical("legacySortByValue", "keys", keys);
    SDValidation.validateNumerical("legacySortByValue", "values", values);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByValue(sd,keys, values, false).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] legacySortByValue(SDVariable keys, SDVariable values, boolean descending) {
    SDValidation.validateNumerical("legacySortByValue", "keys", keys);
    SDValidation.validateNumerical("legacySortByValue", "values", values);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByValue(sd,keys, values, descending).outputVariables();
  }

  /**
   * Whole-array key/value pair sort, ordered by the values array.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param keys Keys - carried along, reordered to match sorted values (NUMERIC type)
   * @param values Values - drives the sort order (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @return keysOut Keys, reordered to match sorted values (NUMERIC type)
   * @return valuesOut Values, sorted (NUMERIC type)
   */
  public SDVariable[] legacySortByValue(String[] names, SDVariable keys, SDVariable values,
      boolean descending) {
    SDValidation.validateNumerical("legacySortByValue", "keys", keys);
    SDValidation.validateNumerical("legacySortByValue", "values", values);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortByValue(sd,keys, values, descending).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Per-TAD sort along the given dimensions, in native key order.
   *
   * @param input Array to sort (NUMERIC type)
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public SDVariable legacySortTad(SDVariable input, long... dimensions) {
    SDValidation.validateNumerical("legacySortTad", "input", input);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTad(sd,input, false, dimensions).outputVariable();
  }

  /**
   * Per-TAD sort along the given dimensions, in native key order.
   *
   * @param name name May be null. Name for the output variable
   * @param input Array to sort (NUMERIC type)
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public SDVariable legacySortTad(String name, SDVariable input, long... dimensions) {
    SDValidation.validateNumerical("legacySortTad", "input", input);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTad(sd,input, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Per-TAD sort along the given dimensions, in native key order.
   *
   * @param input Array to sort (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public SDVariable legacySortTad(SDVariable input, boolean descending, long... dimensions) {
    SDValidation.validateNumerical("legacySortTad", "input", input);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTad(sd,input, descending, dimensions).outputVariable();
  }

  /**
   * Per-TAD sort along the given dimensions, in native key order.
   *
   * @param name name May be null. Name for the output variable
   * @param input Array to sort (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return output Sorted array, same shape and dtype as the input (NUMERIC type)
   */
  public SDVariable legacySortTad(String name, SDVariable input, boolean descending,
      long... dimensions) {
    SDValidation.validateNumerical("legacySortTad", "input", input);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTad(sd,input, descending, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] legacySortTadByKey(SDVariable keys, SDVariable values, long... dimensions) {
    SDValidation.validateNumerical("legacySortTadByKey", "keys", keys);
    SDValidation.validateNumerical("legacySortTadByKey", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByKey(sd,keys, values, false, dimensions).outputVariables();
  }

  /**
   * Per-TAD key/value pair sort along the given dimensions, ordered by the keys array.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param keys Keys - drives the sort order (NUMERIC type)
   * @param values Values - carried along, reordered to match keys (NUMERIC type)
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return keysOut Keys, sorted (NUMERIC type)
   * @return valuesOut Values, reordered to match sorted keys (NUMERIC type)
   */
  public SDVariable[] legacySortTadByKey(String[] names, SDVariable keys, SDVariable values,
      long... dimensions) {
    SDValidation.validateNumerical("legacySortTadByKey", "keys", keys);
    SDValidation.validateNumerical("legacySortTadByKey", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByKey(sd,keys, values, false, dimensions).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] legacySortTadByKey(SDVariable keys, SDVariable values, boolean descending,
      long... dimensions) {
    SDValidation.validateNumerical("legacySortTadByKey", "keys", keys);
    SDValidation.validateNumerical("legacySortTadByKey", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByKey(sd,keys, values, descending, dimensions).outputVariables();
  }

  /**
   * Per-TAD key/value pair sort along the given dimensions, ordered by the keys array.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param keys Keys - drives the sort order (NUMERIC type)
   * @param values Values - carried along, reordered to match keys (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return keysOut Keys, sorted (NUMERIC type)
   * @return valuesOut Values, reordered to match sorted keys (NUMERIC type)
   */
  public SDVariable[] legacySortTadByKey(String[] names, SDVariable keys, SDVariable values,
      boolean descending, long... dimensions) {
    SDValidation.validateNumerical("legacySortTadByKey", "keys", keys);
    SDValidation.validateNumerical("legacySortTadByKey", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByKey(sd,keys, values, descending, dimensions).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] legacySortTadByValue(SDVariable keys, SDVariable values, long... dimensions) {
    SDValidation.validateNumerical("legacySortTadByValue", "keys", keys);
    SDValidation.validateNumerical("legacySortTadByValue", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByValue(sd,keys, values, false, dimensions).outputVariables();
  }

  /**
   * Per-TAD key/value pair sort along the given dimensions, ordered by the values array.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param keys Keys - carried along, reordered to match sorted values (NUMERIC type)
   * @param values Values - drives the sort order (NUMERIC type)
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return keysOut Keys, reordered to match sorted values (NUMERIC type)
   * @return valuesOut Values, sorted (NUMERIC type)
   */
  public SDVariable[] legacySortTadByValue(String[] names, SDVariable keys, SDVariable values,
      long... dimensions) {
    SDValidation.validateNumerical("legacySortTadByValue", "keys", keys);
    SDValidation.validateNumerical("legacySortTadByValue", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByValue(sd,keys, values, false, dimensions).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] legacySortTadByValue(SDVariable keys, SDVariable values, boolean descending,
      long... dimensions) {
    SDValidation.validateNumerical("legacySortTadByValue", "keys", keys);
    SDValidation.validateNumerical("legacySortTadByValue", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByValue(sd,keys, values, descending, dimensions).outputVariables();
  }

  /**
   * Per-TAD key/value pair sort along the given dimensions, ordered by the values array.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param keys Keys - carried along, reordered to match sorted values (NUMERIC type)
   * @param values Values - drives the sort order (NUMERIC type)
   * @param descending Whether to sort in descending order
   * @param dimensions Dimensions to sort along (Size: AtLeast(min=1))
   * @return keysOut Keys, reordered to match sorted values (NUMERIC type)
   * @return valuesOut Values, sorted (NUMERIC type)
   */
  public SDVariable[] legacySortTadByValue(String[] names, SDVariable keys, SDVariable values,
      boolean descending, long... dimensions) {
    SDValidation.validateNumerical("legacySortTadByValue", "keys", keys);
    SDValidation.validateNumerical("legacySortTadByValue", "values", values);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LegacySortTadByValue(sd,keys, values, descending, dimensions).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable lightningAttention(SDVariable query, SDVariable key, SDVariable value,
      SDVariable decayRates, SDVariable state, int isCausal) {
    SDValidation.validateNumerical("lightningAttention", "query", query);
    SDValidation.validateNumerical("lightningAttention", "key", key);
    SDValidation.validateNumerical("lightningAttention", "value", value);
    SDValidation.validateNumerical("lightningAttention", "decayRates", decayRates);
    SDValidation.validateNumerical("lightningAttention", "state", state);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LightningAttention(sd,query, key, value, decayRates, state, isCausal).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param query Query tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param key Key tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param value Value tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param decayRates Per-head scalar decay rate [numHeads] float32 (NUMERIC type)
   * @param state Recurrent state [batch, numHeads, headDim, headDim] (in-place update) (NUMERIC type)
   * @param isCausal Whether to apply causal masking (0=no, 1=yes)
   * @return output Attention output [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable lightningAttention(String name, SDVariable query, SDVariable key,
      SDVariable value, SDVariable decayRates, SDVariable state, int isCausal) {
    SDValidation.validateNumerical("lightningAttention", "query", query);
    SDValidation.validateNumerical("lightningAttention", "key", key);
    SDValidation.validateNumerical("lightningAttention", "value", value);
    SDValidation.validateNumerical("lightningAttention", "decayRates", decayRates);
    SDValidation.validateNumerical("lightningAttention", "state", state);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LightningAttention(sd,query, key, value, decayRates, state, isCausal).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable lightningAttention(SDVariable query, SDVariable key, SDVariable value,
      SDVariable decayRates, SDVariable state) {
    SDValidation.validateNumerical("lightningAttention", "query", query);
    SDValidation.validateNumerical("lightningAttention", "key", key);
    SDValidation.validateNumerical("lightningAttention", "value", value);
    SDValidation.validateNumerical("lightningAttention", "decayRates", decayRates);
    SDValidation.validateNumerical("lightningAttention", "state", state);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LightningAttention(sd,query, key, value, decayRates, state, 1).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param query Query tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param key Key tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param value Value tensor [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param decayRates Per-head scalar decay rate [numHeads] float32 (NUMERIC type)
   * @param state Recurrent state [batch, numHeads, headDim, headDim] (in-place update) (NUMERIC type)
   * @return output Attention output [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable lightningAttention(String name, SDVariable query, SDVariable key,
      SDVariable value, SDVariable decayRates, SDVariable state) {
    SDValidation.validateNumerical("lightningAttention", "query", query);
    SDValidation.validateNumerical("lightningAttention", "key", key);
    SDValidation.validateNumerical("lightningAttention", "value", value);
    SDValidation.validateNumerical("lightningAttention", "decayRates", decayRates);
    SDValidation.validateNumerical("lightningAttention", "state", state);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LightningAttention(sd,query, key, value, decayRates, state, 1).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable linear(SDVariable input, SDVariable weights, SDVariable bias,
      boolean transposeA, boolean transposeB, boolean transposeC) {
    SDValidation.validateNumerical("linear", "input", input);
    SDValidation.validateNumerical("linear", "weights", weights);
    SDValidation.validateNumerical("linear", "bias", bias);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB(sd,input, weights, bias, transposeA, transposeB, transposeC).outputVariable();
  }

  /**
   * Linear layer operation: out = mmul(in,w) + bias
   * Note that bias array is optional
   *
   * @param name name May be null. Name for the output variable
   * @param input Input data (NUMERIC type)
   * @param weights Weights variable, shape [nIn, nOut] (NUMERIC type)
   * @param bias Optional bias variable (may be null) (NUMERIC type)
   * @param transposeA Whether to transpose input or not
   * @param transposeB Whether to transpose second input or not
   * @param transposeC Whether to transpose result or not
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable linear(String name, SDVariable input, SDVariable weights, SDVariable bias,
      boolean transposeA, boolean transposeB, boolean transposeC) {
    SDValidation.validateNumerical("linear", "input", input);
    SDValidation.validateNumerical("linear", "weights", weights);
    SDValidation.validateNumerical("linear", "bias", bias);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB(sd,input, weights, bias, transposeA, transposeB, transposeC).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable linear(SDVariable input, SDVariable weights, SDVariable bias) {
    SDValidation.validateNumerical("linear", "input", input);
    SDValidation.validateNumerical("linear", "weights", weights);
    SDValidation.validateNumerical("linear", "bias", bias);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB(sd,input, weights, bias, false, false, false).outputVariable();
  }

  /**
   * Linear layer operation: out = mmul(in,w) + bias
   * Note that bias array is optional
   *
   * @param name name May be null. Name for the output variable
   * @param input Input data (NUMERIC type)
   * @param weights Weights variable, shape [nIn, nOut] (NUMERIC type)
   * @param bias Optional bias variable (may be null) (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable linear(String name, SDVariable input, SDVariable weights, SDVariable bias) {
    SDValidation.validateNumerical("linear", "input", input);
    SDValidation.validateNumerical("linear", "weights", weights);
    SDValidation.validateNumerical("linear", "bias", bias);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB(sd,input, weights, bias, false, false, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable linearAttentionDecode(SDVariable query, SDVariable key, SDVariable value,
      SDVariable decayRates, SDVariable state) {
    SDValidation.validateNumerical("linearAttentionDecode", "query", query);
    SDValidation.validateNumerical("linearAttentionDecode", "key", key);
    SDValidation.validateNumerical("linearAttentionDecode", "value", value);
    SDValidation.validateNumerical("linearAttentionDecode", "decayRates", decayRates);
    SDValidation.validateNumerical("linearAttentionDecode", "state", state);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LinearAttentionDecode(sd,query, key, value, decayRates, state).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param query Query tensor [batch, 1, numHeads, headDimK] (NUMERIC type)
   * @param key Key tensor [batch, 1, numHeads, headDimK] (NUMERIC type)
   * @param value Value tensor [batch, 1, numHeads, headDimV] (NUMERIC type)
   * @param decayRates Per-head log-decay magnitude [numHeads] float32 (NUMERIC type)
   * @param state Recurrent state [batch, numHeads, headDimV, headDimK] float32 (in-place update) (NUMERIC type)
   * @return output Decode output [batch, 1, numHeads, headDimV] (NUMERIC type)
   */
  public SDVariable linearAttentionDecode(String name, SDVariable query, SDVariable key,
      SDVariable value, SDVariable decayRates, SDVariable state) {
    SDValidation.validateNumerical("linearAttentionDecode", "query", query);
    SDValidation.validateNumerical("linearAttentionDecode", "key", key);
    SDValidation.validateNumerical("linearAttentionDecode", "value", value);
    SDValidation.validateNumerical("linearAttentionDecode", "decayRates", decayRates);
    SDValidation.validateNumerical("linearAttentionDecode", "state", state);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LinearAttentionDecode(sd,query, key, value, decayRates, state).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Raw copy of the input's whole backing buffer, from offset 0, into an output of the given shape.
   * The copy covers min(input bytes, output bytes) and does not follow view strides.
   *
   * @param input Source tensor (NUMERIC type)
   * @param shape 1-D shape of the output (INT type)
   * @return output Output of the given shape, in the input's type (NUMERIC type)
   */
  public SDVariable linearCopy(SDVariable input, SDVariable shape) {
    SDValidation.validateNumerical("linearCopy", "input", input);
    SDValidation.validateInteger("linearCopy", "shape", shape);
    return new org.nd4j.linalg.api.ops.custom.LinearCopy(sd,input, shape).outputVariable();
  }

  /**
   * Raw copy of the input's whole backing buffer, from offset 0, into an output of the given shape.
   * The copy covers min(input bytes, output bytes) and does not follow view strides.
   *
   * @param name name May be null. Name for the output variable
   * @param input Source tensor (NUMERIC type)
   * @param shape 1-D shape of the output (INT type)
   * @return output Output of the given shape, in the input's type (NUMERIC type)
   */
  public SDVariable linearCopy(String name, SDVariable input, SDVariable shape) {
    SDValidation.validateNumerical("linearCopy", "input", input);
    SDValidation.validateInteger("linearCopy", "shape", shape);
    SDVariable out =  new org.nd4j.linalg.api.ops.custom.LinearCopy(sd,input, shape).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise sigmoid function: out[i] = log(sigmoid(in[i]))
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable logSigmoid(SDVariable x) {
    SDValidation.validateNumerical("logSigmoid", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.LogSigmoid(sd,x).outputVariable();
  }

  /**
   * Element-wise sigmoid function: out[i] = log(sigmoid(in[i]))
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable logSigmoid(String name, SDVariable x) {
    SDValidation.validateNumerical("logSigmoid", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.LogSigmoid(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Log softmax activation
   *
   * @param x  (NUMERIC type)
   * @return output  (NUMERIC type)
   */
  public SDVariable logSoftmax(SDVariable x) {
    SDValidation.validateNumerical("logSoftmax", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax(sd,x).outputVariable();
  }

  /**
   * Log softmax activation
   *
   * @param name name May be null. Name for the output variable
   * @param x  (NUMERIC type)
   * @return output  (NUMERIC type)
   */
  public SDVariable logSoftmax(String name, SDVariable x) {
    SDValidation.validateNumerical("logSoftmax", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Log softmax activation
   *
   * @param x Input (NUMERIC type)
   * @param dimension Dimension along which to apply log softmax
   * @return output Output - log(softmax(input)) (NUMERIC type)
   */
  public SDVariable logSoftmax(SDVariable x, int dimension) {
    SDValidation.validateNumerical("logSoftmax", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax(sd,x, dimension).outputVariable();
  }

  /**
   * Log softmax activation
   *
   * @param name name May be null. Name for the output variable
   * @param x Input (NUMERIC type)
   * @param dimension Dimension along which to apply log softmax
   * @return output Output - log(softmax(input)) (NUMERIC type)
   */
  public SDVariable logSoftmax(String name, SDVariable x, int dimension) {
    SDValidation.validateNumerical("logSoftmax", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax(sd,x, dimension).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable lohaMatMul(SDVariable input, SDVariable weight, SDVariable lohaA1,
      SDVariable lohaB1, SDVariable lohaA2, SDVariable lohaB2, double scaling,
      boolean transposeWeight) {
    SDValidation.validateNumerical("lohaMatMul", "input", input);
    SDValidation.validateNumerical("lohaMatMul", "weight", weight);
    SDValidation.validateNumerical("lohaMatMul", "lohaA1", lohaA1);
    SDValidation.validateNumerical("lohaMatMul", "lohaB1", lohaB1);
    SDValidation.validateNumerical("lohaMatMul", "lohaA2", lohaA2);
    SDValidation.validateNumerical("lohaMatMul", "lohaB2", lohaB2);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMul(sd,input, weight, lohaA1, lohaB1, lohaA2, lohaB2, scaling, transposeWeight).outputVariable();
  }

  /**
   * Low-Rank Hadamard Product (LoHa) fused matrix multiplication.
   * Uses Hadamard product of two low-rank matrices as the adapter.
   *
   * @param name name May be null. Name for the output variable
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
  public SDVariable lohaMatMul(String name, SDVariable input, SDVariable weight, SDVariable lohaA1,
      SDVariable lohaB1, SDVariable lohaA2, SDVariable lohaB2, double scaling,
      boolean transposeWeight) {
    SDValidation.validateNumerical("lohaMatMul", "input", input);
    SDValidation.validateNumerical("lohaMatMul", "weight", weight);
    SDValidation.validateNumerical("lohaMatMul", "lohaA1", lohaA1);
    SDValidation.validateNumerical("lohaMatMul", "lohaB1", lohaB1);
    SDValidation.validateNumerical("lohaMatMul", "lohaA2", lohaA2);
    SDValidation.validateNumerical("lohaMatMul", "lohaB2", lohaB2);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMul(sd,input, weight, lohaA1, lohaB1, lohaA2, lohaB2, scaling, transposeWeight).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable lokrMatMul(SDVariable input, SDVariable weight, SDVariable lokrC,
      SDVariable lokrA, SDVariable lokrB, int factor1, int factor2, double scaling,
      boolean transposeWeight) {
    SDValidation.validateNumerical("lokrMatMul", "input", input);
    SDValidation.validateNumerical("lokrMatMul", "weight", weight);
    SDValidation.validateNumerical("lokrMatMul", "lokrC", lokrC);
    SDValidation.validateNumerical("lokrMatMul", "lokrA", lokrA);
    SDValidation.validateNumerical("lokrMatMul", "lokrB", lokrB);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMul(sd,input, weight, lokrC, lokrA, lokrB, factor1, factor2, scaling, transposeWeight).outputVariable();
  }

  /**
   * Low-Rank Kronecker Product (LoKr) fused matrix multiplication.
   * Uses Kronecker product of matrices as the adapter.
   *
   * @param name name May be null. Name for the output variable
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
  public SDVariable lokrMatMul(String name, SDVariable input, SDVariable weight, SDVariable lokrC,
      SDVariable lokrA, SDVariable lokrB, int factor1, int factor2, double scaling,
      boolean transposeWeight) {
    SDValidation.validateNumerical("lokrMatMul", "input", input);
    SDValidation.validateNumerical("lokrMatMul", "weight", weight);
    SDValidation.validateNumerical("lokrMatMul", "lokrC", lokrC);
    SDValidation.validateNumerical("lokrMatMul", "lokrA", lokrA);
    SDValidation.validateNumerical("lokrMatMul", "lokrB", lokrB);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMul(sd,input, weight, lokrC, lokrA, lokrB, factor1, factor2, scaling, transposeWeight).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable loraMatMul(SDVariable input, SDVariable weight, SDVariable loraA,
      SDVariable loraB, double scaling, boolean transposeWeight) {
    SDValidation.validateNumerical("loraMatMul", "input", input);
    SDValidation.validateNumerical("loraMatMul", "weight", weight);
    SDValidation.validateNumerical("loraMatMul", "loraA", loraA);
    SDValidation.validateNumerical("loraMatMul", "loraB", loraB);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMul(sd,input, weight, loraA, loraB, scaling, transposeWeight).outputVariable();
  }

  /**
   * Low-Rank Adaptation (LoRA) fused matrix multiplication.
   * Computes base weight matmul + low-rank adapter in a single operation.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input [batch, in_features] (NUMERIC type)
   * @param weight Base weight [out_features, in_features] (NUMERIC type)
   * @param loraA LoRA down-projection [r, in_features] (NUMERIC type)
   * @param loraB LoRA up-projection [out_features, r] (NUMERIC type)
   * @param scaling LoRA scaling factor (default 1.0)
   * @param transposeWeight Whether to transpose weight (default true)
   * @return output Result: input @ weight^T + scaling * input @ loraA^T @ loraB^T (NUMERIC type)
   */
  public SDVariable loraMatMul(String name, SDVariable input, SDVariable weight, SDVariable loraA,
      SDVariable loraB, double scaling, boolean transposeWeight) {
    SDValidation.validateNumerical("loraMatMul", "input", input);
    SDValidation.validateNumerical("loraMatMul", "weight", weight);
    SDValidation.validateNumerical("loraMatMul", "loraA", loraA);
    SDValidation.validateNumerical("loraMatMul", "loraB", loraB);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMul(sd,input, weight, loraA, loraB, scaling, transposeWeight).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] mamba2Ssm(SDVariable x, SDVariable A, SDVariable B, SDVariable C,
      SDVariable dt, int numHeads, int headDim, int stateDim) {
    SDValidation.validateNumerical("mamba2Ssm", "x", x);
    SDValidation.validateNumerical("mamba2Ssm", "A", A);
    SDValidation.validateNumerical("mamba2Ssm", "B", B);
    SDValidation.validateNumerical("mamba2Ssm", "C", C);
    SDValidation.validateNumerical("mamba2Ssm", "dt", dt);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.Mamba2SSM(sd,x, A, B, C, dt, numHeads, headDim, stateDim).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] mamba2Ssm(String[] names, SDVariable x, SDVariable A, SDVariable B,
      SDVariable C, SDVariable dt, int numHeads, int headDim, int stateDim) {
    SDValidation.validateNumerical("mamba2Ssm", "x", x);
    SDValidation.validateNumerical("mamba2Ssm", "A", A);
    SDValidation.validateNumerical("mamba2Ssm", "B", B);
    SDValidation.validateNumerical("mamba2Ssm", "C", C);
    SDValidation.validateNumerical("mamba2Ssm", "dt", dt);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.Mamba2SSM(sd,x, A, B, C, dt, numHeads, headDim, stateDim).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable marlinMatmul(SDVariable input, SDVariable weightPacked, SDVariable weightScale,
      int groupSize) {
    SDValidation.validateNumerical("marlinMatmul", "input", input);
    SDValidation.validateNumerical("marlinMatmul", "weightPacked", weightPacked);
    SDValidation.validateNumerical("marlinMatmul", "weightScale", weightScale);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MarlinMatmul(sd,input, weightPacked, weightScale, groupSize).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input activations [M, K], FLOAT32 or HALF (NUMERIC type)
   * @param weightPacked Row-major nibble-packed INT4 codes [K, N / 2]: the byte at flat (k * N + n) / 2 holds the code of element (k, n) in its low nibble when k * N + n is even and its high nibble when odd (N even) (NUMERIC type)
   * @param weightScale Per-group scales [ceil(K / groupSize), N] of the input's data type (one group when {@code groupSize <= 0}) (NUMERIC type)
   * @param groupSize Elements per quantization group; -1 for one per-channel group
   * @return output Matmul result [M, N] in the input's data type (NUMERIC type)
   */
  public SDVariable marlinMatmul(String name, SDVariable input, SDVariable weightPacked,
      SDVariable weightScale, int groupSize) {
    SDValidation.validateNumerical("marlinMatmul", "input", input);
    SDValidation.validateNumerical("marlinMatmul", "weightPacked", weightPacked);
    SDValidation.validateNumerical("marlinMatmul", "weightScale", weightScale);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MarlinMatmul(sd,input, weightPacked, weightScale, groupSize).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Computes the mean of squared values. Used in RMSNorm and similar operations.
   *
   * @param input Input tensor (NUMERIC type)
   * @return output Mean of squared values (NUMERIC type)
   */
  public SDVariable meanSquare(SDVariable input) {
    SDValidation.validateNumerical("meanSquare", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MeanSquare(sd,input).outputVariable();
  }

  /**
   * Computes the mean of squared values. Used in RMSNorm and similar operations.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @return output Mean of squared values (NUMERIC type)
   */
  public SDVariable meanSquare(String name, SDVariable input) {
    SDValidation.validateNumerical("meanSquare", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MeanSquare(sd,input).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] mixtureOfExperts(SDVariable input, SDVariable routerWeights,
      SDVariable expertWeights, int numExperts, int topK) {
    SDValidation.validateNumerical("mixtureOfExperts", "input", input);
    SDValidation.validateNumerical("mixtureOfExperts", "routerWeights", routerWeights);
    SDValidation.validateNumerical("mixtureOfExperts", "expertWeights", expertWeights);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MixtureOfExperts(sd,input, routerWeights, expertWeights, null, numExperts, topK, false, 0.0).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
   * @param input Input embeddings. Shape: [batch, seqLen, hiddenSize] (NUMERIC type)
   * @param routerWeights Router projection weights. Shape: [hiddenSize, numExperts] (NUMERIC type)
   * @param expertWeights Expert weight matrices. Shape: [numExperts, hiddenSize, expertHiddenSize]; expertHiddenSize must equal hiddenSize (each expert's result is added into the hiddenSize-wide output element for element) (NUMERIC type)
   * @param numExperts Total number of experts
   * @param topK Number of experts to route to per token
   * @return output Combined expert outputs. Shape: [batch, seqLen, hiddenSize] (NUMERIC type)
   * @return routerProbs Router probabilities: the softmax of the router logits over every expert, before the top-k selection, any renormalization and any capacity drop. Shape: [batch, seqLen, numExperts] (NUMERIC type)
   * @return expertIndices Selected expert indices (INT64), descending by router probability, the lower expert index first among equal probabilities; an assignment dropped by the capacity is still listed. Shape: [batch, seqLen, topK] (NUMERIC type)
   */
  public SDVariable[] mixtureOfExperts(String[] names, SDVariable input, SDVariable routerWeights,
      SDVariable expertWeights, int numExperts, int topK) {
    SDValidation.validateNumerical("mixtureOfExperts", "input", input);
    SDValidation.validateNumerical("mixtureOfExperts", "routerWeights", routerWeights);
    SDValidation.validateNumerical("mixtureOfExperts", "expertWeights", expertWeights);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MixtureOfExperts(sd,input, routerWeights, expertWeights, null, numExperts, topK, false, 0.0).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] mixtureOfExperts(SDVariable input, SDVariable routerWeights,
      SDVariable expertWeights, SDVariable expertBias, int numExperts, int topK,
      boolean normalizeProbs, double capacityFactor) {
    SDValidation.validateNumerical("mixtureOfExperts", "input", input);
    SDValidation.validateNumerical("mixtureOfExperts", "routerWeights", routerWeights);
    SDValidation.validateNumerical("mixtureOfExperts", "expertWeights", expertWeights);
    if (expertBias != null) {
      SDValidation.validateNumerical("mixtureOfExperts", "expertBias", expertBias);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MixtureOfExperts(sd,input, routerWeights, expertWeights, expertBias, numExperts, topK, normalizeProbs, capacityFactor).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] mixtureOfExperts(String[] names, SDVariable input, SDVariable routerWeights,
      SDVariable expertWeights, SDVariable expertBias, int numExperts, int topK,
      boolean normalizeProbs, double capacityFactor) {
    SDValidation.validateNumerical("mixtureOfExperts", "input", input);
    SDValidation.validateNumerical("mixtureOfExperts", "routerWeights", routerWeights);
    SDValidation.validateNumerical("mixtureOfExperts", "expertWeights", expertWeights);
    if (expertBias != null) {
      SDValidation.validateNumerical("mixtureOfExperts", "expertBias", expertBias);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MixtureOfExperts(sd,input, routerWeights, expertWeights, expertBias, numExperts, topK, normalizeProbs, capacityFactor).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable mlaAttention(SDVariable input, SDVariable kvDownProj, int numHeads,
      int latentDim) {
    SDValidation.validateNumerical("mlaAttention", "input", input);
    SDValidation.validateNumerical("mlaAttention", "kvDownProj", kvDownProj);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MLAAttention(sd,input, kvDownProj, numHeads, latentDim).outputVariable();
  }

  /**
   * Multi-head Latent Attention (MLA) from DeepSeek-V2.
   * Uses low-rank KV compression for efficient long-context inference.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input hidden states (NUMERIC type)
   * @param kvDownProj KV down-projection weight (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param latentDim Latent dimension for compressed KV
   * @return output Attention output (NUMERIC type)
   */
  public SDVariable mlaAttention(String name, SDVariable input, SDVariable kvDownProj, int numHeads,
      int latentDim) {
    SDValidation.validateNumerical("mlaAttention", "input", input);
    SDValidation.validateNumerical("mlaAttention", "kvDownProj", kvDownProj);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MLAAttention(sd,input, kvDownProj, numHeads, latentDim).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable moeGate(SDVariable input, SDVariable gateWeights, int numExperts, int topK) {
    SDValidation.validateNumerical("moeGate", "input", input);
    SDValidation.validateNumerical("moeGate", "gateWeights", gateWeights);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeGate(sd,input, gateWeights, numExperts, topK).outputVariable();
  }

  /**
   * Mixture of Experts (MoE) gating/routing function.
   * Selects top-K experts and computes routing weights.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input hidden states (NUMERIC type)
   * @param gateWeights Router gate weights (NUMERIC type)
   * @param numExperts Number of experts
   * @param topK Top-K experts to select
   * @return output Gating weights and expert indices (NUMERIC type)
   */
  public SDVariable moeGate(String name, SDVariable input, SDVariable gateWeights, int numExperts,
      int topK) {
    SDValidation.validateNumerical("moeGate", "input", input);
    SDValidation.validateNumerical("moeGate", "gateWeights", gateWeights);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeGate(sd,input, gateWeights, numExperts, topK).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] moeSharedExperts(SDVariable input, SDVariable routerWeights,
      SDVariable routedExpertWeights, SDVariable sharedGateProj, SDVariable sharedUpProj,
      SDVariable sharedDownProj, int numRoutedExperts, int topK) {
    SDValidation.validateNumerical("moeSharedExperts", "input", input);
    SDValidation.validateNumerical("moeSharedExperts", "routerWeights", routerWeights);
    SDValidation.validateNumerical("moeSharedExperts", "routedExpertWeights", routedExpertWeights);
    SDValidation.validateNumerical("moeSharedExperts", "sharedGateProj", sharedGateProj);
    SDValidation.validateNumerical("moeSharedExperts", "sharedUpProj", sharedUpProj);
    SDValidation.validateNumerical("moeSharedExperts", "sharedDownProj", sharedDownProj);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeSharedExperts(sd,input, routerWeights, routedExpertWeights, sharedGateProj, sharedUpProj, sharedDownProj, null, numRoutedExperts, topK, false, 0.0).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] moeSharedExperts(String[] names, SDVariable input, SDVariable routerWeights,
      SDVariable routedExpertWeights, SDVariable sharedGateProj, SDVariable sharedUpProj,
      SDVariable sharedDownProj, int numRoutedExperts, int topK) {
    SDValidation.validateNumerical("moeSharedExperts", "input", input);
    SDValidation.validateNumerical("moeSharedExperts", "routerWeights", routerWeights);
    SDValidation.validateNumerical("moeSharedExperts", "routedExpertWeights", routedExpertWeights);
    SDValidation.validateNumerical("moeSharedExperts", "sharedGateProj", sharedGateProj);
    SDValidation.validateNumerical("moeSharedExperts", "sharedUpProj", sharedUpProj);
    SDValidation.validateNumerical("moeSharedExperts", "sharedDownProj", sharedDownProj);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeSharedExperts(sd,input, routerWeights, routedExpertWeights, sharedGateProj, sharedUpProj, sharedDownProj, null, numRoutedExperts, topK, false, 0.0).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] moeSharedExperts(SDVariable input, SDVariable routerWeights,
      SDVariable routedExpertWeights, SDVariable sharedGateProj, SDVariable sharedUpProj,
      SDVariable sharedDownProj, SDVariable routedExpertBias, int numRoutedExperts, int topK,
      boolean normalizeProbs, double capacityFactor) {
    SDValidation.validateNumerical("moeSharedExperts", "input", input);
    SDValidation.validateNumerical("moeSharedExperts", "routerWeights", routerWeights);
    SDValidation.validateNumerical("moeSharedExperts", "routedExpertWeights", routedExpertWeights);
    SDValidation.validateNumerical("moeSharedExperts", "sharedGateProj", sharedGateProj);
    SDValidation.validateNumerical("moeSharedExperts", "sharedUpProj", sharedUpProj);
    SDValidation.validateNumerical("moeSharedExperts", "sharedDownProj", sharedDownProj);
    if (routedExpertBias != null) {
      SDValidation.validateNumerical("moeSharedExperts", "routedExpertBias", routedExpertBias);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeSharedExperts(sd,input, routerWeights, routedExpertWeights, sharedGateProj, sharedUpProj, sharedDownProj, routedExpertBias, numRoutedExperts, topK, normalizeProbs, capacityFactor).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] moeSharedExperts(String[] names, SDVariable input, SDVariable routerWeights,
      SDVariable routedExpertWeights, SDVariable sharedGateProj, SDVariable sharedUpProj,
      SDVariable sharedDownProj, SDVariable routedExpertBias, int numRoutedExperts, int topK,
      boolean normalizeProbs, double capacityFactor) {
    SDValidation.validateNumerical("moeSharedExperts", "input", input);
    SDValidation.validateNumerical("moeSharedExperts", "routerWeights", routerWeights);
    SDValidation.validateNumerical("moeSharedExperts", "routedExpertWeights", routedExpertWeights);
    SDValidation.validateNumerical("moeSharedExperts", "sharedGateProj", sharedGateProj);
    SDValidation.validateNumerical("moeSharedExperts", "sharedUpProj", sharedUpProj);
    SDValidation.validateNumerical("moeSharedExperts", "sharedDownProj", sharedDownProj);
    if (routedExpertBias != null) {
      SDValidation.validateNumerical("moeSharedExperts", "routedExpertBias", routedExpertBias);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MoeSharedExperts(sd,input, routerWeights, routedExpertWeights, sharedGateProj, sharedUpProj, sharedDownProj, routedExpertBias, numRoutedExperts, topK, normalizeProbs, capacityFactor).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] multiHeadAttention(SDVariable query, SDVariable key, SDVariable value,
      int numHeads, double scale, boolean useCausalMask) {
    SDValidation.validateNumerical("multiHeadAttention", "query", query);
    SDValidation.validateNumerical("multiHeadAttention", "key", key);
    SDValidation.validateNumerical("multiHeadAttention", "value", value);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(sd,query, key, value, null, null, null, null, numHeads, scale, useCausalMask).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] multiHeadAttention(String[] names, SDVariable query, SDVariable key,
      SDVariable value, int numHeads, double scale, boolean useCausalMask) {
    SDValidation.validateNumerical("multiHeadAttention", "query", query);
    SDValidation.validateNumerical("multiHeadAttention", "key", key);
    SDValidation.validateNumerical("multiHeadAttention", "value", value);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(sd,query, key, value, null, null, null, null, numHeads, scale, useCausalMask).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] multiHeadAttention(SDVariable query, SDVariable key, SDVariable value,
      SDVariable attnBias, int numHeads, double scale, boolean useCausalMask) {
    SDValidation.validateNumerical("multiHeadAttention", "query", query);
    SDValidation.validateNumerical("multiHeadAttention", "key", key);
    SDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (attnBias != null) {
      SDValidation.validateNumerical("multiHeadAttention", "attnBias", attnBias);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(sd,query, key, value, attnBias, null, null, null, numHeads, scale, useCausalMask).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] multiHeadAttention(String[] names, SDVariable query, SDVariable key,
      SDVariable value, SDVariable attnBias, int numHeads, double scale, boolean useCausalMask) {
    SDValidation.validateNumerical("multiHeadAttention", "query", query);
    SDValidation.validateNumerical("multiHeadAttention", "key", key);
    SDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (attnBias != null) {
      SDValidation.validateNumerical("multiHeadAttention", "attnBias", attnBias);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(sd,query, key, value, attnBias, null, null, null, numHeads, scale, useCausalMask).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] multiHeadAttention(SDVariable query, SDVariable key, SDVariable value,
      SDVariable pastKey, SDVariable pastValue, int numHeads, double scale, boolean useCausalMask) {
    SDValidation.validateNumerical("multiHeadAttention", "query", query);
    SDValidation.validateNumerical("multiHeadAttention", "key", key);
    SDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (pastKey != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastKey", pastKey);
    }
    if (pastValue != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastValue", pastValue);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(sd,query, key, value, null, pastKey, pastValue, null, numHeads, scale, useCausalMask).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] multiHeadAttention(String[] names, SDVariable query, SDVariable key,
      SDVariable value, SDVariable pastKey, SDVariable pastValue, int numHeads, double scale,
      boolean useCausalMask) {
    SDValidation.validateNumerical("multiHeadAttention", "query", query);
    SDValidation.validateNumerical("multiHeadAttention", "key", key);
    SDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (pastKey != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastKey", pastKey);
    }
    if (pastValue != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastValue", pastValue);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(sd,query, key, value, null, pastKey, pastValue, null, numHeads, scale, useCausalMask).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] multiHeadAttention(SDVariable query, SDVariable key, SDVariable value,
      SDVariable attnBias, SDVariable pastKey, SDVariable pastValue, int numHeads, double scale,
      boolean useCausalMask) {
    SDValidation.validateNumerical("multiHeadAttention", "query", query);
    SDValidation.validateNumerical("multiHeadAttention", "key", key);
    SDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (attnBias != null) {
      SDValidation.validateNumerical("multiHeadAttention", "attnBias", attnBias);
    }
    if (pastKey != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastKey", pastKey);
    }
    if (pastValue != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastValue", pastValue);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(sd,query, key, value, attnBias, pastKey, pastValue, null, numHeads, scale, useCausalMask).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] multiHeadAttention(String[] names, SDVariable query, SDVariable key,
      SDVariable value, SDVariable attnBias, SDVariable pastKey, SDVariable pastValue, int numHeads,
      double scale, boolean useCausalMask) {
    SDValidation.validateNumerical("multiHeadAttention", "query", query);
    SDValidation.validateNumerical("multiHeadAttention", "key", key);
    SDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (attnBias != null) {
      SDValidation.validateNumerical("multiHeadAttention", "attnBias", attnBias);
    }
    if (pastKey != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastKey", pastKey);
    }
    if (pastValue != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastValue", pastValue);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(sd,query, key, value, attnBias, pastKey, pastValue, null, numHeads, scale, useCausalMask).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] multiHeadAttention(SDVariable query, SDVariable key, SDVariable value,
      SDVariable attnBias, SDVariable pastKey, SDVariable pastValue, SDVariable cachePosition,
      int numHeads, double scale, boolean useCausalMask) {
    SDValidation.validateNumerical("multiHeadAttention", "query", query);
    SDValidation.validateNumerical("multiHeadAttention", "key", key);
    SDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (attnBias != null) {
      SDValidation.validateNumerical("multiHeadAttention", "attnBias", attnBias);
    }
    if (pastKey != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastKey", pastKey);
    }
    if (pastValue != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastValue", pastValue);
    }
    if (cachePosition != null) {
      SDValidation.validateNumerical("multiHeadAttention", "cachePosition", cachePosition);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(sd,query, key, value, attnBias, pastKey, pastValue, cachePosition, numHeads, scale, useCausalMask).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] multiHeadAttention(String[] names, SDVariable query, SDVariable key,
      SDVariable value, SDVariable attnBias, SDVariable pastKey, SDVariable pastValue,
      SDVariable cachePosition, int numHeads, double scale, boolean useCausalMask) {
    SDValidation.validateNumerical("multiHeadAttention", "query", query);
    SDValidation.validateNumerical("multiHeadAttention", "key", key);
    SDValidation.validateNumerical("multiHeadAttention", "value", value);
    if (attnBias != null) {
      SDValidation.validateNumerical("multiHeadAttention", "attnBias", attnBias);
    }
    if (pastKey != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastKey", pastKey);
    }
    if (pastValue != null) {
      SDValidation.validateNumerical("multiHeadAttention", "pastValue", pastValue);
    }
    if (cachePosition != null) {
      SDValidation.validateNumerical("multiHeadAttention", "cachePosition", cachePosition);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(sd,query, key, value, attnBias, pastKey, pastValue, cachePosition, numHeads, scale, useCausalMask).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable multiHeadDotProductAttention(SDVariable queries, SDVariable keys,
      SDVariable values, SDVariable Wq, SDVariable Wk, SDVariable Wv, SDVariable Wo,
      SDVariable mask, boolean scaled) {
    SDValidation.validateNumerical("multiHeadDotProductAttention", "queries", queries);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "keys", keys);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "values", values);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "Wq", Wq);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "Wk", Wk);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "Wv", Wv);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "Wo", Wo);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "mask", mask);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttention(sd,queries, keys, values, Wq, Wk, Wv, Wo, mask, scaled, false).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable multiHeadDotProductAttention(String name, SDVariable queries, SDVariable keys,
      SDVariable values, SDVariable Wq, SDVariable Wk, SDVariable Wv, SDVariable Wo,
      SDVariable mask, boolean scaled) {
    SDValidation.validateNumerical("multiHeadDotProductAttention", "queries", queries);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "keys", keys);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "values", values);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "Wq", Wq);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "Wk", Wk);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "Wv", Wv);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "Wo", Wo);
    SDValidation.validateNumerical("multiHeadDotProductAttention", "mask", mask);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttention(sd,queries, keys, values, Wq, Wk, Wv, Wo, mask, scaled, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable multiLoraMatmul(SDVariable input, SDVariable baseWeight,
      SDVariable loraAWeights, SDVariable loraBWeights, SDVariable adapterIds, double scaling) {
    SDValidation.validateNumerical("multiLoraMatmul", "input", input);
    SDValidation.validateNumerical("multiLoraMatmul", "baseWeight", baseWeight);
    SDValidation.validateNumerical("multiLoraMatmul", "loraAWeights", loraAWeights);
    SDValidation.validateNumerical("multiLoraMatmul", "loraBWeights", loraBWeights);
    SDValidation.validateNumerical("multiLoraMatmul", "adapterIds", adapterIds);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmul(sd,input, baseWeight, loraAWeights, loraBWeights, adapterIds, scaling).outputVariable();
  }

  /**
   * Multi-adapter LoRA matrix multiplication. Selects different LoRA adapters per batch element.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param baseWeight Base weight matrix (NUMERIC type)
   * @param loraAWeights Stacked LoRA A weights (NUMERIC type)
   * @param loraBWeights Stacked LoRA B weights (NUMERIC type)
   * @param adapterIds Adapter selection indices (NUMERIC type)
   * @param scaling LoRA scaling factor
   * @return output Result with per-sample adapter selection (NUMERIC type)
   */
  public SDVariable multiLoraMatmul(String name, SDVariable input, SDVariable baseWeight,
      SDVariable loraAWeights, SDVariable loraBWeights, SDVariable adapterIds, double scaling) {
    SDValidation.validateNumerical("multiLoraMatmul", "input", input);
    SDValidation.validateNumerical("multiLoraMatmul", "baseWeight", baseWeight);
    SDValidation.validateNumerical("multiLoraMatmul", "loraAWeights", loraAWeights);
    SDValidation.validateNumerical("multiLoraMatmul", "loraBWeights", loraBWeights);
    SDValidation.validateNumerical("multiLoraMatmul", "adapterIds", adapterIds);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmul(sd,input, baseWeight, loraAWeights, loraBWeights, adapterIds, scaling).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable pad(SDVariable input, SDVariable padding, PadMode PadMode, double constant) {
    SDValidation.validateNumerical("pad", "input", input);
    SDValidation.validateNumerical("pad", "padding", padding);
    return new org.nd4j.linalg.api.ops.impl.transforms.Pad(sd,input, padding, PadMode, constant).outputVariable();
  }

  /**
   * Padding operation
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param padding Padding value (NUMERIC type)
   * @param PadMode Padding format
   * @param constant Padding constant
   * @return output Padded input (NUMERIC type)
   */
  public SDVariable pad(String name, SDVariable input, SDVariable padding, PadMode PadMode,
      double constant) {
    SDValidation.validateNumerical("pad", "input", input);
    SDValidation.validateNumerical("pad", "padding", padding);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.Pad(sd,input, padding, PadMode, constant).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Padding operation
   *
   * @param input Input tensor (NUMERIC type)
   * @param padding Padding value (NUMERIC type)
   * @param constant Padding constant
   * @return output Padded input (NUMERIC type)
   */
  public SDVariable pad(SDVariable input, SDVariable padding, double constant) {
    SDValidation.validateNumerical("pad", "input", input);
    SDValidation.validateNumerical("pad", "padding", padding);
    return new org.nd4j.linalg.api.ops.impl.transforms.Pad(sd,input, padding, PadMode.CONSTANT, constant).outputVariable();
  }

  /**
   * Padding operation
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param padding Padding value (NUMERIC type)
   * @param constant Padding constant
   * @return output Padded input (NUMERIC type)
   */
  public SDVariable pad(String name, SDVariable input, SDVariable padding, double constant) {
    SDValidation.validateNumerical("pad", "input", input);
    SDValidation.validateNumerical("pad", "padding", padding);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.Pad(sd,input, padding, PadMode.CONSTANT, constant).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable perLayerEmbedding(SDVariable hiddenStates, SDVariable pleWeight,
      SDVariable tokenIds, double scale) {
    SDValidation.validateNumerical("perLayerEmbedding", "hiddenStates", hiddenStates);
    SDValidation.validateNumerical("perLayerEmbedding", "pleWeight", pleWeight);
    SDValidation.validateInteger("perLayerEmbedding", "tokenIds", tokenIds);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.PerLayerEmbedding(sd,hiddenStates, pleWeight, tokenIds, scale).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param hiddenStates Hidden states [batch, seqLen, hiddenDim] (NUMERIC type)
   * @param pleWeight Per-layer embedding table [vocabSize, hiddenDim] (NUMERIC type)
   * @param tokenIds Token IDs [batch, seqLen] (INT type)
   * @param scale Scale factor for the embedding addition
   * @return output Output [batch, seqLen, hiddenDim] (NUMERIC type)
   */
  public SDVariable perLayerEmbedding(String name, SDVariable hiddenStates, SDVariable pleWeight,
      SDVariable tokenIds, double scale) {
    SDValidation.validateNumerical("perLayerEmbedding", "hiddenStates", hiddenStates);
    SDValidation.validateNumerical("perLayerEmbedding", "pleWeight", pleWeight);
    SDValidation.validateInteger("perLayerEmbedding", "tokenIds", tokenIds);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.PerLayerEmbedding(sd,hiddenStates, pleWeight, tokenIds, scale).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable perLayerEmbedding(SDVariable hiddenStates, SDVariable pleWeight,
      SDVariable tokenIds) {
    SDValidation.validateNumerical("perLayerEmbedding", "hiddenStates", hiddenStates);
    SDValidation.validateNumerical("perLayerEmbedding", "pleWeight", pleWeight);
    SDValidation.validateInteger("perLayerEmbedding", "tokenIds", tokenIds);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.PerLayerEmbedding(sd,hiddenStates, pleWeight, tokenIds, 1.0).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param hiddenStates Hidden states [batch, seqLen, hiddenDim] (NUMERIC type)
   * @param pleWeight Per-layer embedding table [vocabSize, hiddenDim] (NUMERIC type)
   * @param tokenIds Token IDs [batch, seqLen] (INT type)
   * @return output Output [batch, seqLen, hiddenDim] (NUMERIC type)
   */
  public SDVariable perLayerEmbedding(String name, SDVariable hiddenStates, SDVariable pleWeight,
      SDVariable tokenIds) {
    SDValidation.validateNumerical("perLayerEmbedding", "hiddenStates", hiddenStates);
    SDValidation.validateNumerical("perLayerEmbedding", "pleWeight", pleWeight);
    SDValidation.validateInteger("perLayerEmbedding", "tokenIds", tokenIds);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.PerLayerEmbedding(sd,hiddenStates, pleWeight, tokenIds, 1.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * GELU activation function - Gaussian Error Linear Units
   * For more details, see <i>Gaussian Error Linear Units (GELUs)</i> - <a href="https://arxiv.org/abs/1606.08415">https://arxiv.org/abs/1606.08415</a>
   * This method uses the precise method
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable preciseGelu(SDVariable x) {
    SDValidation.validateNumerical("preciseGelu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELU(sd,x).outputVariable();
  }

  /**
   * GELU activation function - Gaussian Error Linear Units
   * For more details, see <i>Gaussian Error Linear Units (GELUs)</i> - <a href="https://arxiv.org/abs/1606.08415">https://arxiv.org/abs/1606.08415</a>
   * This method uses the precise method
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable preciseGelu(String name, SDVariable x) {
    SDValidation.validateNumerical("preciseGelu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELU(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable prelu(SDVariable input, SDVariable alpha, int... sharedAxes) {
    SDValidation.validateNumerical("prelu", "input", input);
    SDValidation.validateNumerical("prelu", "alpha", alpha);
    Preconditions.checkArgument(sharedAxes.length >= 1, "sharedAxes has incorrect size/length. Expected: sharedAxes.length >= 1, got %s", sharedAxes.length);
    return new org.nd4j.linalg.api.ops.impl.scalar.PRelu(sd,input, alpha, sharedAxes).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param input Input data (NUMERIC type)
   * @param alpha The cutoff variable.  Note that the batch dimension (the 0th, whether it is batch or not) should not be part of alpha. (NUMERIC type)
   * @param sharedAxes Which axes to share cutoff parameters along. (Size: AtLeast(min=1))
   * @return output Output (NUMERIC type)
   */
  public SDVariable prelu(String name, SDVariable input, SDVariable alpha, int... sharedAxes) {
    SDValidation.validateNumerical("prelu", "input", input);
    SDValidation.validateNumerical("prelu", "alpha", alpha);
    Preconditions.checkArgument(sharedAxes.length >= 1, "sharedAxes has incorrect size/length. Expected: sharedAxes.length >= 1, got %s", sharedAxes.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.PRelu(sd,input, alpha, sharedAxes).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable probabilityRowSample(SDVariable probabilities, long rootSeed, long firstRow) {
    SDValidation.validateNumerical("probabilityRowSample", "probabilities", probabilities);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.ProbabilityRowSample(sd,probabilities, rootSeed, firstRow).outputVariable();
  }

  /**
   * One token per probability row by the index-order inverse CDF (ADR-0188): the first
   * index, in vocabulary order, whose running mass of strictly positive weights reaches
   * u * totalMass — the draw token_sample makes. The uniforms are the decode sampler's
   * own Philox stream rows firstRow + i, drawn inside the op from the root seed.
   *
   * @param name name May be null. Name for the output variable
   * @param probabilities C-ordered floating probability weights, rows * vocab elements of any rank. Non-negative; a zero weight is never drawn. (NUMERIC type)
   * @param rootSeed The resolved step root of the decode sampler's Philox stream (positive).
   * @param firstRow The stream row of element 0 (0 = the scalar sampler's own row; 1..K+1 = verification; 64+slot = drafts).
   * @return tokens Drawn token per row, INT64 [rows] (0 when a row has no positive weight). (LONG type)
   */
  public SDVariable probabilityRowSample(String name, SDVariable probabilities, long rootSeed,
      long firstRow) {
    SDValidation.validateNumerical("probabilityRowSample", "probabilities", probabilities);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.ProbabilityRowSample(sd,probabilities, rootSeed, firstRow).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Quantized matrix multiplication. Supports mixed precision (float/int) inputs.
   *
   * @param a First matrix (NUMERIC type)
   * @param b Second matrix (NUMERIC type)
   * @return output Matrix product (NUMERIC type)
   */
  public SDVariable quantizedMatmul(SDVariable a, SDVariable b) {
    SDValidation.validateNumerical("quantizedMatmul", "a", a);
    SDValidation.validateNumerical("quantizedMatmul", "b", b);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.QuantizedMatmul(sd,a, b).outputVariable();
  }

  /**
   * Quantized matrix multiplication. Supports mixed precision (float/int) inputs.
   *
   * @param name name May be null. Name for the output variable
   * @param a First matrix (NUMERIC type)
   * @param b Second matrix (NUMERIC type)
   * @return output Matrix product (NUMERIC type)
   */
  public SDVariable quantizedMatmul(String name, SDVariable a, SDVariable b) {
    SDValidation.validateNumerical("quantizedMatmul", "a", a);
    SDValidation.validateNumerical("quantizedMatmul", "b", b);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.QuantizedMatmul(sd,a, b).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Rational tanh approximation activation function.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rationalTanh(SDVariable x) {
    SDValidation.validateNumerical("rationalTanh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.RationalTanh(sd,x).outputVariable();
  }

  /**
   * Rational tanh approximation activation function.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rationalTanh(String name, SDVariable x) {
    SDValidation.validateNumerical("rationalTanh", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.RationalTanh(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Rectified tanh activation: max(0, tanh(x)).
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rectifiedTanh(SDVariable x) {
    SDValidation.validateNumerical("rectifiedTanh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.RectifiedTanh(sd,x).outputVariable();
  }

  /**
   * Rectified tanh activation: max(0, tanh(x)).
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rectifiedTanh(String name, SDVariable x) {
    SDValidation.validateNumerical("rectifiedTanh", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.RectifiedTanh(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Rectified tanh backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable rectifiedTanhBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("rectifiedTanhBp", "x", x);
    SDValidation.validateNumerical("rectifiedTanhBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhBp(sd,x, gradient).outputVariable();
  }

  /**
   * Rectified tanh backward pass: dOut/dIn given input and gradient at output.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable rectifiedTanhBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("rectifiedTanhBp", "x", x);
    SDValidation.validateNumerical("rectifiedTanhBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhBp(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * ReGLU gated activation: splits the last dimension in half into gate/up and computes
   * ReLU(gate) * up.
   *
   * @param x Input variable; last dimension must be even (NUMERIC type)
   * @return output ReLU(x[...,:half]) * x[...,half:] (NUMERIC type)
   */
  public SDVariable reglu(SDVariable x) {
    SDValidation.validateNumerical("reglu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.ReGLU(sd,x).outputVariable();
  }

  /**
   * ReGLU gated activation: splits the last dimension in half into gate/up and computes
   * ReLU(gate) * up.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable; last dimension must be even (NUMERIC type)
   * @return output ReLU(x[...,:half]) * x[...,half:] (NUMERIC type)
   */
  public SDVariable reglu(String name, SDVariable x) {
    SDValidation.validateNumerical("reglu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.ReGLU(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable relativePositionBias(SDVariable biasTable, int numHeads, int windowSize) {
    SDValidation.validateNumerical("relativePositionBias", "biasTable", biasTable);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RelativePositionBias(sd,biasTable, null, numHeads, windowSize, false).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param biasTable Learned bias table. Shape: [numRelativePositions, numHeads] for learned mode, or the sequence length for ALiBi mode (a rank-0 scalar's value is the sequence length; a tensor of rank 1 or more contributes its first extent) (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param windowSize Window size for 2D position encoding (used if generating index)
   * @return output Position bias. Shape: [numHeads, windowSize^2, windowSize^2] or [numHeads, seqLen, seqLen] (NUMERIC type)
   */
  public SDVariable relativePositionBias(String name, SDVariable biasTable, int numHeads,
      int windowSize) {
    SDValidation.validateNumerical("relativePositionBias", "biasTable", biasTable);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RelativePositionBias(sd,biasTable, null, numHeads, windowSize, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable relativePositionBias(SDVariable biasTable, SDVariable relativePositionIndex,
      int numHeads, int windowSize) {
    SDValidation.validateNumerical("relativePositionBias", "biasTable", biasTable);
    if (relativePositionIndex != null) {
      SDValidation.validateNumerical("relativePositionBias", "relativePositionIndex", relativePositionIndex);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RelativePositionBias(sd,biasTable, relativePositionIndex, numHeads, windowSize, false).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param biasTable Learned bias table. Shape: [numRelativePositions, numHeads] for learned mode, or the sequence length for ALiBi mode (a rank-0 scalar's value is the sequence length; a tensor of rank 1 or more contributes its first extent) (NUMERIC type)
   * @param relativePositionIndex Optional precomputed relative position index. Shape: [windowSize^2, windowSize^2] (NUMERIC type)
   * @param numHeads Number of attention heads
   * @param windowSize Window size for 2D position encoding (used if generating index)
   * @return output Position bias. Shape: [numHeads, windowSize^2, windowSize^2] or [numHeads, seqLen, seqLen] (NUMERIC type)
   */
  public SDVariable relativePositionBias(String name, SDVariable biasTable,
      SDVariable relativePositionIndex, int numHeads, int windowSize) {
    SDValidation.validateNumerical("relativePositionBias", "biasTable", biasTable);
    if (relativePositionIndex != null) {
      SDValidation.validateNumerical("relativePositionBias", "relativePositionIndex", relativePositionIndex);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RelativePositionBias(sd,biasTable, relativePositionIndex, numHeads, windowSize, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable relu(SDVariable x, double cutoff) {
    SDValidation.validateNumerical("relu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinear(sd,x, cutoff).outputVariable();
  }

  /**
   * Element-wise rectified linear function with specified cutoff:
   * out[i] = in[i] if in[i] &gt;= cutoff
   * out[i] = 0 otherwise
   *
   * @param name name May be null. Name for the output variable
   * @param x Input (NUMERIC type)
   * @param cutoff Cutoff value for ReLU operation - x &gt; cutoff ? x : 0. Usually 0
   * @return output Output (NUMERIC type)
   */
  public SDVariable relu(String name, SDVariable x, double cutoff) {
    SDValidation.validateNumerical("relu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinear(sd,x, cutoff).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise "rectified linear 6" function with specified cutoff:
   * out[i] = min(max(in, cutoff), 6)
   *
   * @param x Input (NUMERIC type)
   * @param cutoff Cutoff value for ReLU operation. Usually 0
   * @return output Output (NUMERIC type)
   */
  public SDVariable relu6(SDVariable x, double cutoff) {
    SDValidation.validateNumerical("relu6", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.Relu6(sd,x, cutoff).outputVariable();
  }

  /**
   * Element-wise "rectified linear 6" function with specified cutoff:
   * out[i] = min(max(in, cutoff), 6)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input (NUMERIC type)
   * @param cutoff Cutoff value for ReLU operation. Usually 0
   * @return output Output (NUMERIC type)
   */
  public SDVariable relu6(String name, SDVariable x, double cutoff) {
    SDValidation.validateNumerical("relu6", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.Relu6(sd,x, cutoff).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * ReLU6 backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable relu6Bp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("relu6Bp", "x", x);
    SDValidation.validateNumerical("relu6Bp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.Relu6Derivative(sd,x, gradient).outputVariable();
  }

  /**
   * ReLU6 backward pass: dOut/dIn given input and gradient at output.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable relu6Bp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("relu6Bp", "x", x);
    SDValidation.validateNumerical("relu6Bp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.Relu6Derivative(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * ReLU backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable reluBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("reluBp", "x", x);
    SDValidation.validateNumerical("reluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinearDerivative(sd,x, gradient).outputVariable();
  }

  /**
   * ReLU backward pass: dOut/dIn given input and gradient at output.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable reluBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("reluBp", "x", x);
    SDValidation.validateNumerical("reluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinearDerivative(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable reluLayer(SDVariable input, SDVariable weights, SDVariable bias) {
    SDValidation.validateNumerical("reluLayer", "input", input);
    SDValidation.validateNumerical("reluLayer", "weights", weights);
    SDValidation.validateNumerical("reluLayer", "bias", bias);
    return new org.nd4j.linalg.api.ops.impl.transforms.ReluLayer(sd,input, weights, bias).outputVariable();
  }

  /**
   * ReLU (Rectified Linear Unit) layer operation: out = relu(mmul(in,w) + bias)
   *
   *
   * @param name name May be null. Name for the output variable
   * @param input Input data (NUMERIC type)
   * @param weights Weights variable (NUMERIC type)
   * @param bias  Bias variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable reluLayer(String name, SDVariable input, SDVariable weights, SDVariable bias) {
    SDValidation.validateNumerical("reluLayer", "input", input);
    SDValidation.validateNumerical("reluLayer", "weights", weights);
    SDValidation.validateNumerical("reluLayer", "bias", bias);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.ReluLayer(sd,input, weights, bias).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable reshapeNoCopy(SDVariable input, SDVariable shape, boolean allowZero) {
    SDValidation.validateNumerical("reshapeNoCopy", "input", input);
    SDValidation.validateNumerical("reshapeNoCopy", "shape", shape);
    return new org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy(sd,input, shape, allowZero).outputVariable();
  }

  /**
   * Reshapes a tensor, returning a view of the input's memory when the target shape can be expressed over
   * the input's strides, and copying into a new buffer otherwise. A -1 in shape is inferred from the
   * element count. A zero extent is refused for an input that has elements.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param shape Target shape (NUMERIC type)
   * @param allowZero ONNX Reshape's allowzero: when true a 0 in shape is a literal zero extent (and shape may not also hold a -1); when false a 0 copies the input's extent at that position
   * @return output Reshaped array: a view of the input when possible, otherwise a copy (NUMERIC type)
   */
  public SDVariable reshapeNoCopy(String name, SDVariable input, SDVariable shape,
      boolean allowZero) {
    SDValidation.validateNumerical("reshapeNoCopy", "input", input);
    SDValidation.validateNumerical("reshapeNoCopy", "shape", shape);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy(sd,input, shape, allowZero).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable reshapeNoCopy(SDVariable input, SDVariable shape) {
    SDValidation.validateNumerical("reshapeNoCopy", "input", input);
    SDValidation.validateNumerical("reshapeNoCopy", "shape", shape);
    return new org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy(sd,input, shape, false).outputVariable();
  }

  /**
   * Reshapes a tensor, returning a view of the input's memory when the target shape can be expressed over
   * the input's strides, and copying into a new buffer otherwise. A -1 in shape is inferred from the
   * element count. A zero extent is refused for an input that has elements.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param shape Target shape (NUMERIC type)
   * @return output Reshaped array: a view of the input when possible, otherwise a copy (NUMERIC type)
   */
  public SDVariable reshapeNoCopy(String name, SDVariable input, SDVariable shape) {
    SDValidation.validateNumerical("reshapeNoCopy", "input", input);
    SDValidation.validateNumerical("reshapeNoCopy", "shape", shape);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy(sd,input, shape, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable rmsNorm(SDVariable input, SDVariable gamma, double epsilon) {
    SDValidation.validateNumerical("rmsNorm", "input", input);
    if (gamma != null) {
      SDValidation.validateNumerical("rmsNorm", "gamma", gamma);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm(sd,input, gamma, epsilon).outputVariable();
  }

  /**
   * Root Mean Square Layer Normalization (RMSNorm):
   *
   * output = input * rsqrt(mean(input^2, axis=-1) + epsilon) * gamma
   *
   * If gamma is not provided, only RMS normalization is applied.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable (NUMERIC type)
   * @param gamma Scale/gain vector (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output RMS normalized output (NUMERIC type)
   */
  public SDVariable rmsNorm(String name, SDVariable input, SDVariable gamma, double epsilon) {
    SDValidation.validateNumerical("rmsNorm", "input", input);
    if (gamma != null) {
      SDValidation.validateNumerical("rmsNorm", "gamma", gamma);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm(sd,input, gamma, epsilon).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable rmsNorm(SDVariable input, SDVariable gamma) {
    SDValidation.validateNumerical("rmsNorm", "input", input);
    if (gamma != null) {
      SDValidation.validateNumerical("rmsNorm", "gamma", gamma);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm(sd,input, gamma, 1.0E-5).outputVariable();
  }

  /**
   * Root Mean Square Layer Normalization (RMSNorm):
   *
   * output = input * rsqrt(mean(input^2, axis=-1) + epsilon) * gamma
   *
   * If gamma is not provided, only RMS normalization is applied.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable (NUMERIC type)
   * @param gamma Scale/gain vector (NUMERIC type)
   * @return output RMS normalized output (NUMERIC type)
   */
  public SDVariable rmsNorm(String name, SDVariable input, SDVariable gamma) {
    SDValidation.validateNumerical("rmsNorm", "input", input);
    if (gamma != null) {
      SDValidation.validateNumerical("rmsNorm", "gamma", gamma);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm(sd,input, gamma, 1.0E-5).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable rmsNorm(SDVariable input, double epsilon) {
    SDValidation.validateNumerical("rmsNorm", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm(sd,input, null, epsilon).outputVariable();
  }

  /**
   * Root Mean Square Layer Normalization (RMSNorm):
   *
   * output = input * rsqrt(mean(input^2, axis=-1) + epsilon) * gamma
   *
   * If gamma is not provided, only RMS normalization is applied.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output RMS normalized output (NUMERIC type)
   */
  public SDVariable rmsNorm(String name, SDVariable input, double epsilon) {
    SDValidation.validateNumerical("rmsNorm", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm(sd,input, null, epsilon).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable rmsNorm(SDVariable input) {
    SDValidation.validateNumerical("rmsNorm", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm(sd,input, null, 1.0E-5).outputVariable();
  }

  /**
   * Root Mean Square Layer Normalization (RMSNorm):
   *
   * output = input * rsqrt(mean(input^2, axis=-1) + epsilon) * gamma
   *
   * If gamma is not provided, only RMS normalization is applied.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable (NUMERIC type)
   * @return output RMS normalized output (NUMERIC type)
   */
  public SDVariable rmsNorm(String name, SDVariable input) {
    SDValidation.validateNumerical("rmsNorm", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm(sd,input, null, 1.0E-5).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * RmsNorm backward pass (no gamma): gradient with respect to input.
   *
   * @param input Input variable (NUMERIC type)
   * @param gradOut Gradient at the output (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return gradInput Gradient with respect to input (NUMERIC type)
   */
  public SDVariable rmsNormBp(SDVariable input, SDVariable gradOut, double epsilon) {
    SDValidation.validateNumerical("rmsNormBp", "input", input);
    SDValidation.validateNumerical("rmsNormBp", "gradOut", gradOut);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormBp(sd,input, gradOut, epsilon).outputVariable();
  }

  /**
   * RmsNorm backward pass (no gamma): gradient with respect to input.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable (NUMERIC type)
   * @param gradOut Gradient at the output (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return gradInput Gradient with respect to input (NUMERIC type)
   */
  public SDVariable rmsNormBp(String name, SDVariable input, SDVariable gradOut, double epsilon) {
    SDValidation.validateNumerical("rmsNormBp", "input", input);
    SDValidation.validateNumerical("rmsNormBp", "gradOut", gradOut);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormBp(sd,input, gradOut, epsilon).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable rmsNormLinear(SDVariable input, SDVariable gamma, SDVariable weights,
      double epsilon) {
    SDValidation.validateNumerical("rmsNormLinear", "input", input);
    SDValidation.validateNumerical("rmsNormLinear", "gamma", gamma);
    SDValidation.validateNumerical("rmsNormLinear", "weights", weights);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear(sd,input, gamma, weights, epsilon).outputVariable();
  }

  /**
   * Fused RMSNorm + Linear (MatMul) operation:
   * Computes matmul(rms_norm(x, gamma, eps), W) without materializing the intermediate
   * normalized tensor. Common in transformer models where RMSNorm feeds directly into
   * Q/K/V projections or FFN layers.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable [batch, ..., features] (NUMERIC type)
   * @param gamma RMSNorm scale weights [features] (NUMERIC type)
   * @param weights Weight matrix [features, outFeatures] (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output Result of rms_norm(input, gamma, eps) @ weights (NUMERIC type)
   */
  public SDVariable rmsNormLinear(String name, SDVariable input, SDVariable gamma,
      SDVariable weights, double epsilon) {
    SDValidation.validateNumerical("rmsNormLinear", "input", input);
    SDValidation.validateNumerical("rmsNormLinear", "gamma", gamma);
    SDValidation.validateNumerical("rmsNormLinear", "weights", weights);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear(sd,input, gamma, weights, epsilon).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable rmsNormLinear(SDVariable input, SDVariable gamma, SDVariable weights) {
    SDValidation.validateNumerical("rmsNormLinear", "input", input);
    SDValidation.validateNumerical("rmsNormLinear", "gamma", gamma);
    SDValidation.validateNumerical("rmsNormLinear", "weights", weights);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear(sd,input, gamma, weights, 1.0E-6).outputVariable();
  }

  /**
   * Fused RMSNorm + Linear (MatMul) operation:
   * Computes matmul(rms_norm(x, gamma, eps), W) without materializing the intermediate
   * normalized tensor. Common in transformer models where RMSNorm feeds directly into
   * Q/K/V projections or FFN layers.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable [batch, ..., features] (NUMERIC type)
   * @param gamma RMSNorm scale weights [features] (NUMERIC type)
   * @param weights Weight matrix [features, outFeatures] (NUMERIC type)
   * @return output Result of rms_norm(input, gamma, eps) @ weights (NUMERIC type)
   */
  public SDVariable rmsNormLinear(String name, SDVariable input, SDVariable gamma,
      SDVariable weights) {
    SDValidation.validateNumerical("rmsNormLinear", "input", input);
    SDValidation.validateNumerical("rmsNormLinear", "gamma", gamma);
    SDValidation.validateNumerical("rmsNormLinear", "weights", weights);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear(sd,input, gamma, weights, 1.0E-6).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable rope(SDVariable input, int mode, int nPast, int nDims, double freqBase,
      double freqScale) {
    SDValidation.validateNumerical("rope", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RoPE(sd,input, mode, nPast, nDims, freqBase, freqScale).outputVariable();
  }

  /**
   * Applies Rotary Position Embedding (RoPE) to the input tensor.
   * Encodes position information by rotating pairs of dimensions in the input.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor [batch, seq_len, num_heads, head_dim] (NUMERIC type)
   * @param mode RoPE mode (default 0)
   * @param nPast Number of past tokens (default 0)
   * @param nDims Dimension subset for rotation (default last dim)
   * @param freqBase Frequency base (default 10000.0)
   * @param freqScale Frequency scale (default 1.0)
   * @return output Output with rotary position embeddings applied (NUMERIC type)
   */
  public SDVariable rope(String name, SDVariable input, int mode, int nPast, int nDims,
      double freqBase, double freqScale) {
    SDValidation.validateNumerical("rope", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RoPE(sd,input, mode, nPast, nDims, freqBase, freqScale).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable rowParallelLinear(SDVariable input, SDVariable weight, int tpRank, int tpSize,
      boolean reduceOutput) {
    SDValidation.validateNumerical("rowParallelLinear", "input", input);
    SDValidation.validateNumerical("rowParallelLinear", "weight", weight);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RowParallelLinear(sd,input, weight, tpRank, tpSize, reduceOutput).outputVariable();
  }

  /**
   * Row-parallel linear layer for tensor parallelism.
   * Splits weight rows across tensor parallel ranks.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param weight Weight matrix (NUMERIC type)
   * @param tpRank Tensor parallel rank
   * @param tpSize Tensor parallel world size
   * @param reduceOutput Whether to all-reduce output
   * @return output Row-parallel linear output (NUMERIC type)
   */
  public SDVariable rowParallelLinear(String name, SDVariable input, SDVariable weight, int tpRank,
      int tpSize, boolean reduceOutput) {
    SDValidation.validateNumerical("rowParallelLinear", "input", input);
    SDValidation.validateNumerical("rowParallelLinear", "weight", weight);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RowParallelLinear(sd,input, weight, tpRank, tpSize, reduceOutput).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] rwkvWkv6(SDVariable k, SDVariable v, SDVariable r, SDVariable tf,
      SDVariable td, SDVariable state) {
    SDValidation.validateNumerical("rwkvWkv6", "k", k);
    SDValidation.validateNumerical("rwkvWkv6", "v", v);
    SDValidation.validateNumerical("rwkvWkv6", "r", r);
    SDValidation.validateNumerical("rwkvWkv6", "tf", tf);
    SDValidation.validateNumerical("rwkvWkv6", "td", td);
    SDValidation.validateNumerical("rwkvWkv6", "state", state);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RwkvWkv6(sd,k, v, r, tf, td, state).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
   * @param k Key tensor [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param v Value tensor [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param r Receptance tensor [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @param tf Time-first bonus [numHeads, stateDim], folded additively into the output only (NUMERIC type)
   * @param td Time-decay [batch, seqLen, numHeads, stateDim], applied per state row (NUMERIC type)
   * @param state Initial recurrent state [batch, numHeads, stateDim, stateDim] (NUMERIC type)
   * @return output WKV output [batch, seqLen, numHeads, stateDim] (NUMERIC type)
   * @return stateOut Final recurrent state [batch, numHeads, stateDim, stateDim] (NUMERIC type)
   */
  public SDVariable[] rwkvWkv6(String[] names, SDVariable k, SDVariable v, SDVariable r,
      SDVariable tf, SDVariable td, SDVariable state) {
    SDValidation.validateNumerical("rwkvWkv6", "k", k);
    SDValidation.validateNumerical("rwkvWkv6", "v", v);
    SDValidation.validateNumerical("rwkvWkv6", "r", r);
    SDValidation.validateNumerical("rwkvWkv6", "tf", tf);
    SDValidation.validateNumerical("rwkvWkv6", "td", td);
    SDValidation.validateNumerical("rwkvWkv6", "state", state);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RwkvWkv6(sd,k, v, r, tf, td, state).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] rwkvWkv7(SDVariable r, SDVariable w, SDVariable k, SDVariable v, SDVariable a,
      SDVariable b, SDVariable state) {
    SDValidation.validateNumerical("rwkvWkv7", "r", r);
    SDValidation.validateNumerical("rwkvWkv7", "w", w);
    SDValidation.validateNumerical("rwkvWkv7", "k", k);
    SDValidation.validateNumerical("rwkvWkv7", "v", v);
    SDValidation.validateNumerical("rwkvWkv7", "a", a);
    SDValidation.validateNumerical("rwkvWkv7", "b", b);
    SDValidation.validateNumerical("rwkvWkv7", "state", state);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RwkvWkv7(sd,r, w, k, v, a, b, state).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] rwkvWkv7(String[] names, SDVariable r, SDVariable w, SDVariable k,
      SDVariable v, SDVariable a, SDVariable b, SDVariable state) {
    SDValidation.validateNumerical("rwkvWkv7", "r", r);
    SDValidation.validateNumerical("rwkvWkv7", "w", w);
    SDValidation.validateNumerical("rwkvWkv7", "k", k);
    SDValidation.validateNumerical("rwkvWkv7", "v", v);
    SDValidation.validateNumerical("rwkvWkv7", "a", a);
    SDValidation.validateNumerical("rwkvWkv7", "b", b);
    SDValidation.validateNumerical("rwkvWkv7", "state", state);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RwkvWkv7(sd,r, w, k, v, a, b, state).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Elementwise scalar multiply: out = x * scale.
   *
   * @param x Input variable (NUMERIC type)
   * @param scale Scalar multiplier
   * @return output x * scale (NUMERIC type)
   */
  public SDVariable scale(SDVariable x, double scale) {
    SDValidation.validateNumerical("scale", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.Scale(sd,x, scale).outputVariable();
  }

  /**
   * Elementwise scalar multiply: out = x * scale.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param scale Scalar multiplier
   * @return output x * scale (NUMERIC type)
   */
  public SDVariable scale(String name, SDVariable x, double scale) {
    SDValidation.validateNumerical("scale", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.Scale(sd,x, scale).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise scalar multiply: out = x * scale.
   *
   * @param x Input variable (NUMERIC type)
   * @return output x * scale (NUMERIC type)
   */
  public SDVariable scale(SDVariable x) {
    SDValidation.validateNumerical("scale", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.Scale(sd,x, 1.0).outputVariable();
  }

  /**
   * Elementwise scalar multiply: out = x * scale.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output x * scale (NUMERIC type)
   */
  public SDVariable scale(String name, SDVariable x) {
    SDValidation.validateNumerical("scale", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.Scale(sd,x, 1.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable selectiveScan(SDVariable x, SDVariable a, SDVariable b, SDVariable c,
      SDVariable d, SDVariable h0) {
    SDValidation.validateNumerical("selectiveScan", "x", x);
    SDValidation.validateNumerical("selectiveScan", "a", a);
    SDValidation.validateNumerical("selectiveScan", "b", b);
    SDValidation.validateNumerical("selectiveScan", "c", c);
    SDValidation.validateNumerical("selectiveScan", "d", d);
    if (h0 != null) {
      SDValidation.validateNumerical("selectiveScan", "h0", h0);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SelectiveScan(sd,x, a, b, c, d, h0).outputVariable();
  }

  /**
   * Selective scan (S6/Mamba) operation for state space models. Consumes the
   * discretized SSM inputs x, a, b, c, d (and an optional initial hidden state h0).
   *
   * @param name name May be null. Name for the output variable
   * @param x Input sequence [B, L, D] (NUMERIC type)
   * @param a Discretized state transition [B, L, S] (NUMERIC type)
   * @param b Input projection [B, L, S] (NUMERIC type)
   * @param c Output projection [B, L, S] (NUMERIC type)
   * @param d Skip connection weight [D] (NUMERIC type)
   * @param h0 Optional initial hidden state [B, D, S] (may be null) (NUMERIC type)
   * @return output Selective scan output [B, L, D] (NUMERIC type)
   */
  public SDVariable selectiveScan(String name, SDVariable x, SDVariable a, SDVariable b,
      SDVariable c, SDVariable d, SDVariable h0) {
    SDValidation.validateNumerical("selectiveScan", "x", x);
    SDValidation.validateNumerical("selectiveScan", "a", a);
    SDValidation.validateNumerical("selectiveScan", "b", b);
    SDValidation.validateNumerical("selectiveScan", "c", c);
    SDValidation.validateNumerical("selectiveScan", "d", d);
    if (h0 != null) {
      SDValidation.validateNumerical("selectiveScan", "h0", h0);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SelectiveScan(sd,x, a, b, c, d, h0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable selectiveScan(SDVariable x, SDVariable a, SDVariable b, SDVariable c,
      SDVariable d) {
    SDValidation.validateNumerical("selectiveScan", "x", x);
    SDValidation.validateNumerical("selectiveScan", "a", a);
    SDValidation.validateNumerical("selectiveScan", "b", b);
    SDValidation.validateNumerical("selectiveScan", "c", c);
    SDValidation.validateNumerical("selectiveScan", "d", d);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SelectiveScan(sd,x, a, b, c, d, null).outputVariable();
  }

  /**
   * Selective scan (S6/Mamba) operation for state space models. Consumes the
   * discretized SSM inputs x, a, b, c, d (and an optional initial hidden state h0).
   *
   * @param name name May be null. Name for the output variable
   * @param x Input sequence [B, L, D] (NUMERIC type)
   * @param a Discretized state transition [B, L, S] (NUMERIC type)
   * @param b Input projection [B, L, S] (NUMERIC type)
   * @param c Output projection [B, L, S] (NUMERIC type)
   * @param d Skip connection weight [D] (NUMERIC type)
   * @return output Selective scan output [B, L, D] (NUMERIC type)
   */
  public SDVariable selectiveScan(String name, SDVariable x, SDVariable a, SDVariable b,
      SDVariable c, SDVariable d) {
    SDValidation.validateNumerical("selectiveScan", "x", x);
    SDValidation.validateNumerical("selectiveScan", "a", a);
    SDValidation.validateNumerical("selectiveScan", "b", b);
    SDValidation.validateNumerical("selectiveScan", "c", c);
    SDValidation.validateNumerical("selectiveScan", "d", d);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SelectiveScan(sd,x, a, b, c, d, null).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable selu(SDVariable x) {
    SDValidation.validateNumerical("selu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.SELU(sd,x).outputVariable();
  }

  /**
   * Element-wise SeLU function - Scaled exponential Lineal Unit: see <a href="https://arxiv.org/abs/1706.02515">Self-Normalizing Neural Networks</a>
   *
   * out[i] = scale * in[i] if in[i] &gt; 0, or scale * alpha * (exp(in[i])-1) if in[i] &lt;= 0
   * Uses default scale and alpha values.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable selu(String name, SDVariable x) {
    SDValidation.validateNumerical("selu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.SELU(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * SELU backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable seluBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("seluBp", "x", x);
    SDValidation.validateNumerical("seluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.SeluBp(sd,x, gradient).outputVariable();
  }

  /**
   * SELU backward pass: dOut/dIn given input and gradient at output.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable seluBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("seluBp", "x", x);
    SDValidation.validateNumerical("seluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.SeluBp(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable sharedKvAttention(SDVariable query, SDVariable sharedKey,
      SDVariable sharedValue, SDVariable mask, int numHeads, int numKvHeads, int causal,
      int slidingWindowSize, double scale) {
    SDValidation.validateNumerical("sharedKvAttention", "query", query);
    SDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    SDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    if (mask != null) {
      SDValidation.validateNumerical("sharedKvAttention", "mask", mask);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention(sd,query, sharedKey, sharedValue, mask, numHeads, numKvHeads, causal, slidingWindowSize, scale).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable sharedKvAttention(String name, SDVariable query, SDVariable sharedKey,
      SDVariable sharedValue, SDVariable mask, int numHeads, int numKvHeads, int causal,
      int slidingWindowSize, double scale) {
    SDValidation.validateNumerical("sharedKvAttention", "query", query);
    SDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    SDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    if (mask != null) {
      SDValidation.validateNumerical("sharedKvAttention", "mask", mask);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention(sd,query, sharedKey, sharedValue, mask, numHeads, numKvHeads, causal, slidingWindowSize, scale).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable sharedKvAttention(SDVariable query, SDVariable sharedKey,
      SDVariable sharedValue, int numHeads, int numKvHeads) {
    SDValidation.validateNumerical("sharedKvAttention", "query", query);
    SDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    SDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention(sd,query, sharedKey, sharedValue, null, numHeads, numKvHeads, 1, 0, 0.0).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param query Query [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param sharedKey Key from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param sharedValue Value from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param numHeads Number of query heads
   * @param numKvHeads Number of key-value heads (for GQA)
   * @return output Attention output [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable sharedKvAttention(String name, SDVariable query, SDVariable sharedKey,
      SDVariable sharedValue, int numHeads, int numKvHeads) {
    SDValidation.validateNumerical("sharedKvAttention", "query", query);
    SDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    SDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention(sd,query, sharedKey, sharedValue, null, numHeads, numKvHeads, 1, 0, 0.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable sharedKvAttention(SDVariable query, SDVariable sharedKey,
      SDVariable sharedValue, SDVariable mask, int numHeads, int numKvHeads) {
    SDValidation.validateNumerical("sharedKvAttention", "query", query);
    SDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    SDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    if (mask != null) {
      SDValidation.validateNumerical("sharedKvAttention", "mask", mask);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention(sd,query, sharedKey, sharedValue, mask, numHeads, numKvHeads, 1, 0, 0.0).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param query Query [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param sharedKey Key from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param sharedValue Value from donor layer [batch, kvSeqLen, numKvHeads, headDim] (NUMERIC type)
   * @param mask Attention mask [batch, 1, seqLen, kvSeqLen] (NUMERIC type)
   * @param numHeads Number of query heads
   * @param numKvHeads Number of key-value heads (for GQA)
   * @return output Attention output [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable sharedKvAttention(String name, SDVariable query, SDVariable sharedKey,
      SDVariable sharedValue, SDVariable mask, int numHeads, int numKvHeads) {
    SDValidation.validateNumerical("sharedKvAttention", "query", query);
    SDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    SDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    if (mask != null) {
      SDValidation.validateNumerical("sharedKvAttention", "mask", mask);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention(sd,query, sharedKey, sharedValue, mask, numHeads, numKvHeads, 1, 0, 0.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable sharedKvAttention(SDVariable query, SDVariable sharedKey,
      SDVariable sharedValue, SDVariable mask, int numHeads, int numKvHeads, int causal,
      int slidingWindowSize) {
    SDValidation.validateNumerical("sharedKvAttention", "query", query);
    SDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    SDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    if (mask != null) {
      SDValidation.validateNumerical("sharedKvAttention", "mask", mask);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention(sd,query, sharedKey, sharedValue, mask, numHeads, numKvHeads, causal, slidingWindowSize, 0.0).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable sharedKvAttention(String name, SDVariable query, SDVariable sharedKey,
      SDVariable sharedValue, SDVariable mask, int numHeads, int numKvHeads, int causal,
      int slidingWindowSize) {
    SDValidation.validateNumerical("sharedKvAttention", "query", query);
    SDValidation.validateNumerical("sharedKvAttention", "sharedKey", sharedKey);
    SDValidation.validateNumerical("sharedKvAttention", "sharedValue", sharedValue);
    if (mask != null) {
      SDValidation.validateNumerical("sharedKvAttention", "mask", mask);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention(sd,query, sharedKey, sharedValue, mask, numHeads, numKvHeads, causal, slidingWindowSize, 0.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise sigmoid function: out[i] = 1.0/(1+exp(-in[i]))
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sigmoid(SDVariable x) {
    SDValidation.validateNumerical("sigmoid", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Sigmoid(sd,x).outputVariable();
  }

  /**
   * Element-wise sigmoid function: out[i] = 1.0/(1+exp(-in[i]))
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sigmoid(String name, SDVariable x) {
    SDValidation.validateNumerical("sigmoid", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Sigmoid(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sigmoid backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable sigmoidBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("sigmoidBp", "x", x);
    SDValidation.validateNumerical("sigmoidBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative(sd,x, gradient).outputVariable();
  }

  /**
   * Sigmoid backward pass: dOut/dIn given input and gradient at output.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable sigmoidBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("sigmoidBp", "x", x);
    SDValidation.validateNumerical("sigmoidBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise sigmoid function derivative: dL/dIn given input and dL/dOut
   *
   * @param x Input Variable (NUMERIC type)
   * @param wrt Gradient at the output - dL/dOut. Must have same shape as the input (NUMERIC type)
   * @return output Output (gradient at input of sigmoid) (NUMERIC type)
   */
  public SDVariable sigmoidDerivative(SDVariable x, SDVariable wrt) {
    SDValidation.validateNumerical("sigmoidDerivative", "x", x);
    SDValidation.validateNumerical("sigmoidDerivative", "wrt", wrt);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative(sd,x, wrt).outputVariable();
  }

  /**
   * Element-wise sigmoid function derivative: dL/dIn given input and dL/dOut
   *
   * @param name name May be null. Name for the output variable
   * @param x Input Variable (NUMERIC type)
   * @param wrt Gradient at the output - dL/dOut. Must have same shape as the input (NUMERIC type)
   * @return output Output (gradient at input of sigmoid) (NUMERIC type)
   */
  public SDVariable sigmoidDerivative(String name, SDVariable x, SDVariable wrt) {
    SDValidation.validateNumerical("sigmoidDerivative", "x", x);
    SDValidation.validateNumerical("sigmoidDerivative", "wrt", wrt);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative(sd,x, wrt).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * SiLU (Sigmoid Linear Unit) activation function, also known as Swish.
   * Computes f(x) = x * sigmoid(x).
   *
   * @param input Input tensor (NUMERIC type)
   * @return output SiLU(x) = x * sigmoid(x) (NUMERIC type)
   */
  public SDVariable silu(SDVariable input) {
    SDValidation.validateNumerical("silu", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SiLU(sd,input).outputVariable();
  }

  /**
   * SiLU (Sigmoid Linear Unit) activation function, also known as Swish.
   * Computes f(x) = x * sigmoid(x).
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @return output SiLU(x) = x * sigmoid(x) (NUMERIC type)
   */
  public SDVariable silu(String name, SDVariable input) {
    SDValidation.validateNumerical("silu", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SiLU(sd,input).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * SiLU (x * sigmoid(x)) backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable siluBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("siluBp", "x", x);
    SDValidation.validateNumerical("siluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SiLUBp(sd,x, gradient).outputVariable();
  }

  /**
   * SiLU (x * sigmoid(x)) backward pass: dOut/dIn given input and gradient at output.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable siluBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("siluBp", "x", x);
    SDValidation.validateNumerical("siluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SiLUBp(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable skipRmsNorm(SDVariable input, SDVariable skip, SDVariable gamma,
      SDVariable bias, double epsilon) {
    SDValidation.validateNumerical("skipRmsNorm", "input", input);
    SDValidation.validateNumerical("skipRmsNorm", "skip", skip);
    SDValidation.validateNumerical("skipRmsNorm", "gamma", gamma);
    if (bias != null) {
      SDValidation.validateNumerical("skipRmsNorm", "bias", bias);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm(sd,input, skip, gamma, bias, epsilon).outputVariable();
  }

  /**
   * Fused Skip (Residual Add) + RMS Normalization:
   *   hidden = input + skip [+ bias]
   *   output = hidden * rsqrt(mean(hidden^2) + eps) * gamma
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable [batch, ..., features] (NUMERIC type)
   * @param skip Residual/skip connection variable [batch, ..., features] (NUMERIC type)
   * @param gamma Scale/gain vector [features] (NUMERIC type)
   * @param bias Bias vector [features] (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output Fused skip + RMS normalized output (NUMERIC type)
   */
  public SDVariable skipRmsNorm(String name, SDVariable input, SDVariable skip, SDVariable gamma,
      SDVariable bias, double epsilon) {
    SDValidation.validateNumerical("skipRmsNorm", "input", input);
    SDValidation.validateNumerical("skipRmsNorm", "skip", skip);
    SDValidation.validateNumerical("skipRmsNorm", "gamma", gamma);
    if (bias != null) {
      SDValidation.validateNumerical("skipRmsNorm", "bias", bias);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm(sd,input, skip, gamma, bias, epsilon).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable skipRmsNorm(SDVariable input, SDVariable skip, SDVariable gamma,
      double epsilon) {
    SDValidation.validateNumerical("skipRmsNorm", "input", input);
    SDValidation.validateNumerical("skipRmsNorm", "skip", skip);
    SDValidation.validateNumerical("skipRmsNorm", "gamma", gamma);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm(sd,input, skip, gamma, null, epsilon).outputVariable();
  }

  /**
   * Fused Skip (Residual Add) + RMS Normalization:
   *   hidden = input + skip [+ bias]
   *   output = hidden * rsqrt(mean(hidden^2) + eps) * gamma
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable [batch, ..., features] (NUMERIC type)
   * @param skip Residual/skip connection variable [batch, ..., features] (NUMERIC type)
   * @param gamma Scale/gain vector [features] (NUMERIC type)
   * @param epsilon Epsilon for numerical stability
   * @return output Fused skip + RMS normalized output (NUMERIC type)
   */
  public SDVariable skipRmsNorm(String name, SDVariable input, SDVariable skip, SDVariable gamma,
      double epsilon) {
    SDValidation.validateNumerical("skipRmsNorm", "input", input);
    SDValidation.validateNumerical("skipRmsNorm", "skip", skip);
    SDValidation.validateNumerical("skipRmsNorm", "gamma", gamma);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm(sd,input, skip, gamma, null, epsilon).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable slidingWindowAttention(SDVariable query, SDVariable key, SDVariable value,
      int windowSize, int numHeads, int numKvHeads, double scale) {
    SDValidation.validateNumerical("slidingWindowAttention", "query", query);
    SDValidation.validateNumerical("slidingWindowAttention", "key", key);
    SDValidation.validateNumerical("slidingWindowAttention", "value", value);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SlidingWindowAttention(sd,query, key, value, windowSize, numHeads, numKvHeads, scale).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param query Query tensor. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   * @param key Key tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param value Value tensor. Shape: [batch, seqLen, numKvHeads, headDim] (NUMERIC type)
   * @param windowSize Sliding window size - tokens can only attend to this many previous positions
   * @param numHeads Number of query attention heads
   * @param numKvHeads Number of KV heads (0 = same as numHeads)
   * @param scale Scaling factor. 0 = auto (1/sqrt(headDim))
   * @return output Attention output. Shape: [batch, seqLen, numHeads, headDim] (NUMERIC type)
   */
  public SDVariable slidingWindowAttention(String name, SDVariable query, SDVariable key,
      SDVariable value, int windowSize, int numHeads, int numKvHeads, double scale) {
    SDValidation.validateNumerical("slidingWindowAttention", "query", query);
    SDValidation.validateNumerical("slidingWindowAttention", "key", key);
    SDValidation.validateNumerical("slidingWindowAttention", "value", value);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SlidingWindowAttention(sd,query, key, value, windowSize, numHeads, numKvHeads, scale).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * SmoothQuant: migrates quantization difficulty from activations to weights.
   *
   * @param input Input tensor (NUMERIC type)
   * @param smoothScale Smooth quantization scale (NUMERIC type)
   * @return output Smoothly quantized output (NUMERIC type)
   */
  public SDVariable smoothQuant(SDVariable input, SDVariable smoothScale) {
    SDValidation.validateNumerical("smoothQuant", "input", input);
    SDValidation.validateNumerical("smoothQuant", "smoothScale", smoothScale);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SmoothQuant(sd,input, smoothScale).outputVariable();
  }

  /**
   * SmoothQuant: migrates quantization difficulty from activations to weights.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param smoothScale Smooth quantization scale (NUMERIC type)
   * @return output Smoothly quantized output (NUMERIC type)
   */
  public SDVariable smoothQuant(String name, SDVariable input, SDVariable smoothScale) {
    SDValidation.validateNumerical("smoothQuant", "input", input);
    SDValidation.validateNumerical("smoothQuant", "smoothScale", smoothScale);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SmoothQuant(sd,input, smoothScale).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * SoftPlus backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable softPlusBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("softPlusBp", "x", x);
    SDValidation.validateNumerical("softPlusBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftPlusBp(sd,x, gradient).outputVariable();
  }

  /**
   * SoftPlus backward pass: dOut/dIn given input and gradient at output.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable softPlusBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("softPlusBp", "x", x);
    SDValidation.validateNumerical("softPlusBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftPlusBp(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * SoftSign backward pass: dOut/dIn given input and gradient at output. Distinct from
   * softSignDerivative, which takes only the input (local derivative, no gradient).
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable softSignBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("softSignBp", "x", x);
    SDValidation.validateNumerical("softSignBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignBp(sd,x, gradient).outputVariable();
  }

  /**
   * SoftSign backward pass: dOut/dIn given input and gradient at output. Distinct from
   * softSignDerivative, which takes only the input (local derivative, no gradient).
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable softSignBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("softSignBp", "x", x);
    SDValidation.validateNumerical("softSignBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignBp(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Softmax activation, along the specified dimension
   *
   * @param x Input (NUMERIC type)
   * @param dimension Dimension along which to apply softmax
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable softmax(SDVariable x, int dimension) {
    SDValidation.validateNumerical("softmax", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax(sd,x, dimension).outputVariable();
  }

  /**
   * Softmax activation, along the specified dimension
   *
   * @param name name May be null. Name for the output variable
   * @param x Input (NUMERIC type)
   * @param dimension Dimension along which to apply softmax
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable softmax(String name, SDVariable x, int dimension) {
    SDValidation.validateNumerical("softmax", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax(sd,x, dimension).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Softmax activation, along the specified dimension
   *
   * @param x Input (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable softmax(SDVariable x) {
    SDValidation.validateNumerical("softmax", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax(sd,x, -1).outputVariable();
  }

  /**
   * Softmax activation, along the specified dimension
   *
   * @param name name May be null. Name for the output variable
   * @param x Input (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable softmax(String name, SDVariable x) {
    SDValidation.validateNumerical("softmax", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax(sd,x, -1).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise softplus function: out = log(exp(x) + 1)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable softplus(SDVariable x) {
    SDValidation.validateNumerical("softplus", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.SoftPlus(sd,x).outputVariable();
  }

  /**
   * Element-wise softplus function: out = log(exp(x) + 1)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable softplus(String name, SDVariable x) {
    SDValidation.validateNumerical("softplus", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.SoftPlus(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise softsign function: out = x / (abs(x) + 1)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable softsign(SDVariable x) {
    SDValidation.validateNumerical("softsign", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.SoftSign(sd,x).outputVariable();
  }

  /**
   * Element-wise softsign function: out = x / (abs(x) + 1)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable softsign(String name, SDVariable x) {
    SDValidation.validateNumerical("softsign", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.SoftSign(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise derivative (dOut/dIn) of the softsign function softsign(INDArray)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output (NUMERIC type)
   */
  public SDVariable softsignDerivative(SDVariable x) {
    SDValidation.validateNumerical("softsignDerivative", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignDerivative(sd,x).outputVariable();
  }

  /**
   * Element-wise derivative (dOut/dIn) of the softsign function softsign(INDArray)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output (NUMERIC type)
   */
  public SDVariable softsignDerivative(String name, SDVariable x) {
    SDValidation.validateNumerical("softsignDerivative", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignDerivative(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] speculativeVerify(SDVariable targetProbs, SDVariable draftTokenIds,
      long rootSeed, long rowBase) {
    SDValidation.validateNumerical("speculativeVerify", "targetProbs", targetProbs);
    SDValidation.validateInteger("speculativeVerify", "draftTokenIds", draftTokenIds);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify(sd,targetProbs, null, draftTokenIds, rootSeed, rowBase).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
   * @param targetProbs The processed target distributions [1, K+1, vocab] (FLOAT; row r judges draft r, row K is the bonus row). (NUMERIC type)
   * @param draftTokenIds The drafts [K] of any integer type (INT64 / UINT64 included); the first negative id ends the proposal early, an unsigned id {@code >= 2^63} saturates beyond every vocab and is rejected. (LONG type)
   * @param rootSeed The resolved step root of the decode sampler's Philox stream (positive).
   * @param rowBase The accept-test stream row (default 1: rows base + r for the K+1 tests, base + K for the single draw).
   * @return tokens INT64 [1, K+1]: accepted drafts at [0, accepted), the residual / bonus token at index accepted, -1 after that. (LONG type)
   * @return accepted INT64 [1]: the number of accepted DRAFT tokens (excludes the residual / bonus token). (LONG type)
   */
  public SDVariable[] speculativeVerify(String[] names, SDVariable targetProbs,
      SDVariable draftTokenIds, long rootSeed, long rowBase) {
    SDValidation.validateNumerical("speculativeVerify", "targetProbs", targetProbs);
    SDValidation.validateInteger("speculativeVerify", "draftTokenIds", draftTokenIds);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify(sd,targetProbs, null, draftTokenIds, rootSeed, rowBase).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] speculativeVerify(SDVariable targetProbs, SDVariable draftProbs,
      SDVariable draftTokenIds, long rootSeed, long rowBase) {
    SDValidation.validateNumerical("speculativeVerify", "targetProbs", targetProbs);
    if (draftProbs != null) {
      SDValidation.validateNumerical("speculativeVerify", "draftProbs", draftProbs);
    }
    SDValidation.validateInteger("speculativeVerify", "draftTokenIds", draftTokenIds);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify(sd,targetProbs, draftProbs, draftTokenIds, rootSeed, rowBase).outputVariables();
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
   * @param names names May be null. Arrays of names for the output variables.
   * @param targetProbs The processed target distributions [1, K+1, vocab] (FLOAT; row r judges draft r, row K is the bonus row). (NUMERIC type)
   * @param draftProbs Optional draft distributions [1, K, vocab] of the same dtype; absent when the drafts are deterministic proposals (point masses). (NUMERIC type)
   * @param draftTokenIds The drafts [K] of any integer type (INT64 / UINT64 included); the first negative id ends the proposal early, an unsigned id {@code >= 2^63} saturates beyond every vocab and is rejected. (LONG type)
   * @param rootSeed The resolved step root of the decode sampler's Philox stream (positive).
   * @param rowBase The accept-test stream row (default 1: rows base + r for the K+1 tests, base + K for the single draw).
   * @return tokens INT64 [1, K+1]: accepted drafts at [0, accepted), the residual / bonus token at index accepted, -1 after that. (LONG type)
   * @return accepted INT64 [1]: the number of accepted DRAFT tokens (excludes the residual / bonus token). (LONG type)
   */
  public SDVariable[] speculativeVerify(String[] names, SDVariable targetProbs,
      SDVariable draftProbs, SDVariable draftTokenIds, long rootSeed, long rowBase) {
    SDValidation.validateNumerical("speculativeVerify", "targetProbs", targetProbs);
    if (draftProbs != null) {
      SDValidation.validateNumerical("speculativeVerify", "draftProbs", draftProbs);
    }
    SDValidation.validateInteger("speculativeVerify", "draftTokenIds", draftTokenIds);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SpeculativeVerify(sd,targetProbs, draftProbs, draftTokenIds, rootSeed, rowBase).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Squared ReLU activation function: out = max(0, x)^2.
   * Used in Nemotron and other NVIDIA model architectures.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable squaredRelu(SDVariable x) {
    SDValidation.validateNumerical("squaredRelu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLU(sd,x).outputVariable();
  }

  /**
   * Squared ReLU activation function: out = max(0, x)^2.
   * Used in Nemotron and other NVIDIA model architectures.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable squaredRelu(String name, SDVariable x) {
    SDValidation.validateNumerical("squaredRelu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLU(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Squared ReLU backward pass: dIn = dOut * 2 * x * (x &gt; 0).
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable squaredReluBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("squaredReluBp", "x", x);
    SDValidation.validateNumerical("squaredReluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLUBp(sd,x, gradient).outputVariable();
  }

  /**
   * Squared ReLU backward pass: dIn = dOut * 2 * x * (x &gt; 0).
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable squaredReluBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("squaredReluBp", "x", x);
    SDValidation.validateNumerical("squaredReluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLUBp(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * SwiGLU gated activation: splits the last dimension in half into gate/up and computes
   * SiLU(gate) * up.
   *
   * @param x Input variable; last dimension must be even (NUMERIC type)
   * @return output SiLU(x[...,:half]) * x[...,half:] (NUMERIC type)
   */
  public SDVariable swiglu(SDVariable x) {
    SDValidation.validateNumerical("swiglu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SwiGLU(sd,x).outputVariable();
  }

  /**
   * SwiGLU gated activation: splits the last dimension in half into gate/up and computes
   * SiLU(gate) * up.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable; last dimension must be even (NUMERIC type)
   * @return output SiLU(x[...,:half]) * x[...,half:] (NUMERIC type)
   */
  public SDVariable swiglu(String name, SDVariable x) {
    SDValidation.validateNumerical("swiglu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SwiGLU(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise "swish" function: out = x * sigmoid(b*x) with b=1.0
   * See: <a href="https://arxiv.org/abs/1710.05941">https://arxiv.org/abs/1710.05941</a>
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable swish(SDVariable x) {
    SDValidation.validateNumerical("swish", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Swish(sd,x).outputVariable();
  }

  /**
   * Element-wise "swish" function: out = x * sigmoid(b*x) with b=1.0
   * See: <a href="https://arxiv.org/abs/1710.05941">https://arxiv.org/abs/1710.05941</a>
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable swish(String name, SDVariable x) {
    SDValidation.validateNumerical("swish", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Swish(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Fused Swish-Mul: computes swish(input) * gate in a single kernel.
   * Used in SwiGLU and similar gated architectures.
   *
   * @param input Input tensor (NUMERIC type)
   * @param gate Gate tensor (NUMERIC type)
   * @return output swish(input) * gate (NUMERIC type)
   */
  public SDVariable swishMul(SDVariable input, SDVariable gate) {
    SDValidation.validateNumerical("swishMul", "input", input);
    SDValidation.validateNumerical("swishMul", "gate", gate);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul(sd,input, gate).outputVariable();
  }

  /**
   * Fused Swish-Mul: computes swish(input) * gate in a single kernel.
   * Used in SwiGLU and similar gated architectures.
   *
   * @param name name May be null. Name for the output variable
   * @param input Input tensor (NUMERIC type)
   * @param gate Gate tensor (NUMERIC type)
   * @return output swish(input) * gate (NUMERIC type)
   */
  public SDVariable swishMul(String name, SDVariable input, SDVariable gate) {
    SDValidation.validateNumerical("swishMul", "input", input);
    SDValidation.validateNumerical("swishMul", "gate", gate);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul(sd,input, gate).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise tanh (hyperbolic tangent) operation: out = tanh(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable tanh(SDVariable x) {
    SDValidation.validateNumerical("tanh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Tanh(sd,x).outputVariable();
  }

  /**
   * Elementwise tanh (hyperbolic tangent) operation: out = tanh(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable tanh(String name, SDVariable x) {
    SDValidation.validateNumerical("tanh", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Tanh(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Tanh backward pass: dOut/dIn given input and gradient at output.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable tanhBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("tanhBp", "x", x);
    SDValidation.validateNumerical("tanhBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative(sd,x, gradient).outputVariable();
  }

  /**
   * Tanh backward pass: dOut/dIn given input and gradient at output.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable tanhBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("tanhBp", "x", x);
    SDValidation.validateNumerical("tanhBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative(sd,x, gradient).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Thresholded ReLU activation: out = x if x &gt; cutoff, 0 otherwise.
   *
   * @param x Input variable (NUMERIC type)
   * @param cutoff Cutoff value, below which values are set to 0
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable thresholdedRelu(SDVariable x, double cutoff) {
    SDValidation.validateNumerical("thresholdedRelu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.ThresholdRelu(sd,x, cutoff).outputVariable();
  }

  /**
   * Thresholded ReLU activation: out = x if x &gt; cutoff, 0 otherwise.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param cutoff Cutoff value, below which values are set to 0
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable thresholdedRelu(String name, SDVariable x, double cutoff) {
    SDValidation.validateNumerical("thresholdedRelu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.ThresholdRelu(sd,x, cutoff).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Thresholded ReLU activation: out = x if x &gt; cutoff, 0 otherwise.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable thresholdedRelu(SDVariable x) {
    SDValidation.validateNumerical("thresholdedRelu", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.ThresholdRelu(sd,x, 0.0).outputVariable();
  }

  /**
   * Thresholded ReLU activation: out = x if x &gt; cutoff, 0 otherwise.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable thresholdedRelu(String name, SDVariable x) {
    SDValidation.validateNumerical("thresholdedRelu", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.ThresholdRelu(sd,x, 0.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Thresholded ReLU backward pass: dOut/dIn given input, gradient at output and cutoff theta.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @param theta Cutoff value
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable thresholdedReluBp(SDVariable x, SDVariable gradient, double theta) {
    SDValidation.validateNumerical("thresholdedReluBp", "x", x);
    SDValidation.validateNumerical("thresholdedReluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.ThresholdReluBp(sd,x, gradient, theta).outputVariable();
  }

  /**
   * Thresholded ReLU backward pass: dOut/dIn given input, gradient at output and cutoff theta.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @param theta Cutoff value
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable thresholdedReluBp(String name, SDVariable x, SDVariable gradient,
      double theta) {
    SDValidation.validateNumerical("thresholdedReluBp", "x", x);
    SDValidation.validateNumerical("thresholdedReluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.ThresholdReluBp(sd,x, gradient, theta).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Thresholded ReLU backward pass: dOut/dIn given input, gradient at output and cutoff theta.
   *
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable thresholdedReluBp(SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("thresholdedReluBp", "x", x);
    SDValidation.validateNumerical("thresholdedReluBp", "gradient", gradient);
    return new org.nd4j.linalg.api.ops.impl.transforms.gradient.ThresholdReluBp(sd,x, gradient, 0.0).outputVariable();
  }

  /**
   * Thresholded ReLU backward pass: dOut/dIn given input, gradient at output and cutoff theta.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (NUMERIC type)
   */
  public SDVariable thresholdedReluBp(String name, SDVariable x, SDVariable gradient) {
    SDValidation.validateNumerical("thresholdedReluBp", "x", x);
    SDValidation.validateNumerical("thresholdedReluBp", "gradient", gradient);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.gradient.ThresholdReluBp(sd,x, gradient, 0.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable tokenSample(SDVariable logits) {
    SDValidation.validateNumerical("tokenSample", "logits", logits);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample(sd,logits, 0.0, 0, 0.0, 0).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param logits Logits tensor. Shape: [vocabSize], [batch, vocabSize], or [batch, seqLen, vocabSize]. For rank-3, samples from the last sequence position. (NUMERIC type)
   * @return output Sampled token indices. Shape: [batch] or scalar (LONG type)
   */
  public SDVariable tokenSample(String name, SDVariable logits) {
    SDValidation.validateNumerical("tokenSample", "logits", logits);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample(sd,logits, 0.0, 0, 0.0, 0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable tokenSample(SDVariable logits, double temperature, int topK, double topP,
      long seed) {
    SDValidation.validateNumerical("tokenSample", "logits", logits);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample(sd,logits, temperature, topK, topP, seed).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param logits Logits tensor. Shape: [vocabSize], [batch, vocabSize], or [batch, seqLen, vocabSize]. For rank-3, samples from the last sequence position. (NUMERIC type)
   * @param temperature Temperature for sampling. 0 = greedy (argmax)
   * @param topK Top-K filtering: keep only top K logits. 0 = disabled
   * @param topP Top-P (nucleus) filtering threshold. 0 = disabled
   * @param seed Random seed for sampling. A positive seed fixes the draw; otherwise it comes from the generator of the execution context and advances it
   * @return output Sampled token indices. Shape: [batch] or scalar (LONG type)
   */
  public SDVariable tokenSample(String name, SDVariable logits, double temperature, int topK,
      double topP, long seed) {
    SDValidation.validateNumerical("tokenSample", "logits", logits);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample(sd,logits, temperature, topK, topP, seed).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable tokenSampleProbabilities(SDVariable logits, double temperature, int topK,
      double topP) {
    SDValidation.validateNumerical("tokenSampleProbabilities", "logits", logits);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSampleProbabilities(sd,logits, null, temperature, topK, topP).outputVariable();
  }

  /**
   * The processed probability rows of the token_sample pipeline (ADR-0188):
   * temperature scaling -&gt; top-K with ties kept -&gt; softmax -&gt; top-P with ties kept,
   * stored per row as the kept weights renormalized over the kept tokens. A masked
   * column weighs exactly 0. Sampling a token by inverse CDF over this row with a
   * uniform in [0,1) is exactly what token_sample's draw does, which is why
   * speculativeVerify's target rows and a stochastic drafter's rows are these rows.
   *
   * @param name name May be null. Name for the output variable
   * @param logits Logits tensor. Shape: [vocabSize], [batch, vocabSize], or [batch, seqLen, vocabSize]. For rank 3, the rows are the last sequence position. (NUMERIC type)
   * @param temperature Temperature for the distribution. 0 = greedy one-hot of the argmax
   * @param topK Top-K filtering: keep only the top K weights (ties kept). 0 = disabled
   * @param topP Top-P (nucleus) filtering threshold (ties kept). 0 = disabled
   * @return probabilities The kept weights renormalized over the kept tokens, FLOAT32 [rows, vocabSize] C order. A row that keeps nothing stores all zeros. (NUMERIC type)
   */
  public SDVariable tokenSampleProbabilities(String name, SDVariable logits, double temperature,
      int topK, double topP) {
    SDValidation.validateNumerical("tokenSampleProbabilities", "logits", logits);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSampleProbabilities(sd,logits, null, temperature, topK, topP).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable tokenSampleProbabilities(SDVariable logits, SDVariable tokenMask,
      double temperature, int topK, double topP) {
    SDValidation.validateNumerical("tokenSampleProbabilities", "logits", logits);
    if (tokenMask != null) {
      SDValidation.validateInteger("tokenSampleProbabilities", "tokenMask", tokenMask);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSampleProbabilities(sd,logits, tokenMask, temperature, topK, topP).outputVariable();
  }

  /**
   * The processed probability rows of the token_sample pipeline (ADR-0188):
   * temperature scaling -&gt; top-K with ties kept -&gt; softmax -&gt; top-P with ties kept,
   * stored per row as the kept weights renormalized over the kept tokens. A masked
   * column weighs exactly 0. Sampling a token by inverse CDF over this row with a
   * uniform in [0,1) is exactly what token_sample's draw does, which is why
   * speculativeVerify's target rows and a stochastic drafter's rows are these rows.
   *
   * @param name name May be null. Name for the output variable
   * @param logits Logits tensor. Shape: [vocabSize], [batch, vocabSize], or [batch, seqLen, vocabSize]. For rank 3, the rows are the last sequence position. (NUMERIC type)
   * @param tokenMask Optional packed INT32 allow-bitmask: a column whose bit is clear weighs exactly 0. [ceil(vocabSize/32)] shared by every row, or [rows, ceil(vocabSize/32)]. (INT type)
   * @param temperature Temperature for the distribution. 0 = greedy one-hot of the argmax
   * @param topK Top-K filtering: keep only the top K weights (ties kept). 0 = disabled
   * @param topP Top-P (nucleus) filtering threshold (ties kept). 0 = disabled
   * @return probabilities The kept weights renormalized over the kept tokens, FLOAT32 [rows, vocabSize] C order. A row that keeps nothing stores all zeros. (NUMERIC type)
   */
  public SDVariable tokenSampleProbabilities(String name, SDVariable logits, SDVariable tokenMask,
      double temperature, int topK, double topP) {
    SDValidation.validateNumerical("tokenSampleProbabilities", "logits", logits);
    if (tokenMask != null) {
      SDValidation.validateInteger("tokenSampleProbabilities", "tokenMask", tokenMask);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSampleProbabilities(sd,logits, tokenMask, temperature, topK, topP).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] topK(SDVariable input, double k, boolean sorted) {
    SDValidation.validateNumerical("topK", "input", input);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.TopK(sd,input, k, sorted).outputVariables();
  }

  /**
   * Find values and indices for the largest k entries along the last dimension.<br>
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param input Input data (NUMERIC type)
   * @param k The number of values to return
   * @param sorted Whether to return the values sorted or not
   * @return output the top k values in the input (NUMERIC type)
   * @return indices the indices of the top k values (NUMERIC type)
   */
  public SDVariable[] topK(String[] names, SDVariable input, double k, boolean sorted) {
    SDValidation.validateNumerical("topK", "input", input);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.TopK(sd,input, k, sorted).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable turboQuantAttention(SDVariable query, SDVariable kMse, SDVariable qjlSigns,
      SDVariable residualNorms, SDVariable qjlMatrix, SDVariable values, SDVariable attentionMask,
      int numHeads, int headDim, double scale) {
    SDValidation.validateNumerical("turboQuantAttention", "query", query);
    SDValidation.validateNumerical("turboQuantAttention", "kMse", kMse);
    SDValidation.validateInteger("turboQuantAttention", "qjlSigns", qjlSigns);
    SDValidation.validateNumerical("turboQuantAttention", "residualNorms", residualNorms);
    SDValidation.validateNumerical("turboQuantAttention", "qjlMatrix", qjlMatrix);
    SDValidation.validateNumerical("turboQuantAttention", "values", values);
    SDValidation.validateNumerical("turboQuantAttention", "attentionMask", attentionMask);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.TurboQuantAttention(sd,query, kMse, qjlSigns, residualNorms, qjlMatrix, values, attentionMask, numHeads, headDim, scale).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable turboQuantAttention(String name, SDVariable query, SDVariable kMse,
      SDVariable qjlSigns, SDVariable residualNorms, SDVariable qjlMatrix, SDVariable values,
      SDVariable attentionMask, int numHeads, int headDim, double scale) {
    SDValidation.validateNumerical("turboQuantAttention", "query", query);
    SDValidation.validateNumerical("turboQuantAttention", "kMse", kMse);
    SDValidation.validateInteger("turboQuantAttention", "qjlSigns", qjlSigns);
    SDValidation.validateNumerical("turboQuantAttention", "residualNorms", residualNorms);
    SDValidation.validateNumerical("turboQuantAttention", "qjlMatrix", qjlMatrix);
    SDValidation.validateNumerical("turboQuantAttention", "values", values);
    SDValidation.validateNumerical("turboQuantAttention", "attentionMask", attentionMask);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.TurboQuantAttention(sd,query, kMse, qjlSigns, residualNorms, qjlMatrix, values, attentionMask, numHeads, headDim, scale).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable turboQuantAttention(SDVariable query, SDVariable kMse, SDVariable qjlSigns,
      SDVariable residualNorms, SDVariable qjlMatrix, SDVariable values, SDVariable attentionMask,
      int numHeads, int headDim) {
    SDValidation.validateNumerical("turboQuantAttention", "query", query);
    SDValidation.validateNumerical("turboQuantAttention", "kMse", kMse);
    SDValidation.validateInteger("turboQuantAttention", "qjlSigns", qjlSigns);
    SDValidation.validateNumerical("turboQuantAttention", "residualNorms", residualNorms);
    SDValidation.validateNumerical("turboQuantAttention", "qjlMatrix", qjlMatrix);
    SDValidation.validateNumerical("turboQuantAttention", "values", values);
    SDValidation.validateNumerical("turboQuantAttention", "attentionMask", attentionMask);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.TurboQuantAttention(sd,query, kMse, qjlSigns, residualNorms, qjlMatrix, values, attentionMask, numHeads, headDim, 0.0).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable turboQuantAttention(String name, SDVariable query, SDVariable kMse,
      SDVariable qjlSigns, SDVariable residualNorms, SDVariable qjlMatrix, SDVariable values,
      SDVariable attentionMask, int numHeads, int headDim) {
    SDValidation.validateNumerical("turboQuantAttention", "query", query);
    SDValidation.validateNumerical("turboQuantAttention", "kMse", kMse);
    SDValidation.validateInteger("turboQuantAttention", "qjlSigns", qjlSigns);
    SDValidation.validateNumerical("turboQuantAttention", "residualNorms", residualNorms);
    SDValidation.validateNumerical("turboQuantAttention", "qjlMatrix", qjlMatrix);
    SDValidation.validateNumerical("turboQuantAttention", "values", values);
    SDValidation.validateNumerical("turboQuantAttention", "attentionMask", attentionMask);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.TurboQuantAttention(sd,query, kMse, qjlSigns, residualNorms, qjlMatrix, values, attentionMask, numHeads, headDim, 0.0).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable[] twoWayCrossAttention(SDVariable tokenQuery, SDVariable tokenKey,
      SDVariable tokenValue, SDVariable imageQuery, SDVariable imageKey, SDVariable imageValue,
      double scale) {
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenQuery", tokenQuery);
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenKey", tokenKey);
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenValue", tokenValue);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageQuery", imageQuery);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageKey", imageKey);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageValue", imageValue);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.TwoWayCrossAttention(sd,tokenQuery, tokenKey, tokenValue, imageQuery, imageKey, imageValue, scale).outputVariables();
  }

  /**
   * SAM-style Two-Way Cross Attention.
   * Bidirectional cross-attention where tokens attend to image features and
   * image features attend to tokens simultaneously:
   *   tokenOutput = softmax(tokenQ @ imageK^T * scale) @ imageV
   *   imageOutput = softmax(imageQ @ tokenK^T * scale) @ tokenV
   *
   * @param names names May be null. Arrays of names for the output variables.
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
  public SDVariable[] twoWayCrossAttention(String[] names, SDVariable tokenQuery,
      SDVariable tokenKey, SDVariable tokenValue, SDVariable imageQuery, SDVariable imageKey,
      SDVariable imageValue, double scale) {
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenQuery", tokenQuery);
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenKey", tokenKey);
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenValue", tokenValue);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageQuery", imageQuery);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageKey", imageKey);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageValue", imageValue);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.TwoWayCrossAttention(sd,tokenQuery, tokenKey, tokenValue, imageQuery, imageKey, imageValue, scale).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable[] twoWayCrossAttention(SDVariable tokenQuery, SDVariable tokenKey,
      SDVariable tokenValue, SDVariable imageQuery, SDVariable imageKey, SDVariable imageValue) {
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenQuery", tokenQuery);
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenKey", tokenKey);
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenValue", tokenValue);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageQuery", imageQuery);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageKey", imageKey);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageValue", imageValue);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.TwoWayCrossAttention(sd,tokenQuery, tokenKey, tokenValue, imageQuery, imageKey, imageValue, 0.0).outputVariables();
  }

  /**
   * SAM-style Two-Way Cross Attention.
   * Bidirectional cross-attention where tokens attend to image features and
   * image features attend to tokens simultaneously:
   *   tokenOutput = softmax(tokenQ @ imageK^T * scale) @ imageV
   *   imageOutput = softmax(imageQ @ tokenK^T * scale) @ tokenV
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param tokenQuery Token queries [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @param tokenKey Token keys [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @param tokenValue Token values [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @param imageQuery Image queries [batch, imageSeqLen, embedDim] (NUMERIC type)
   * @param imageKey Image keys [batch, imageSeqLen, embedDim] (NUMERIC type)
   * @param imageValue Image values [batch, imageSeqLen, embedDim] (NUMERIC type)
   * @return tokenOutput Attended token embeddings [batch, tokenSeqLen, embedDim] (NUMERIC type)
   * @return imageOutput Attended image embeddings [batch, imageSeqLen, embedDim] (NUMERIC type)
   */
  public SDVariable[] twoWayCrossAttention(String[] names, SDVariable tokenQuery,
      SDVariable tokenKey, SDVariable tokenValue, SDVariable imageQuery, SDVariable imageKey,
      SDVariable imageValue) {
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenQuery", tokenQuery);
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenKey", tokenKey);
    SDValidation.validateNumerical("twoWayCrossAttention", "tokenValue", tokenValue);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageQuery", imageQuery);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageKey", imageKey);
    SDValidation.validateNumerical("twoWayCrossAttention", "imageValue", imageValue);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.TwoWayCrossAttention(sd,tokenQuery, tokenKey, tokenValue, imageQuery, imageKey, imageValue, 0.0).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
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
  public SDVariable typicalPFilter(SDVariable logits, double typicalP) {
    SDValidation.validateNumerical("typicalPFilter", "logits", logits);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter(sd,logits, typicalP).outputVariable();
  }

  /**
   * Typical-p (entropy-deviation) logit filter.
   *
   * Masks tokens whose information content -log(p) deviates most from the distribution
   * entropy H, keeping the most typical tokens (smallest |-log(p) - H|) until their
   * cumulative probability mass reaches typicalP. Masked positions are set to -inf.
   *
   * @param name name May be null. Name for the output variable
   * @param logits Logits tensor. Shape: [vocabSize] or [batch, vocabSize] (NUMERIC type)
   * @param typicalP Cumulative mass of the most-typical tokens to keep. 1.0 = off (no-op)
   * @return output Filtered logits (masked positions set to -inf). Same shape and type as input. (NUMERIC type)
   */
  public SDVariable typicalPFilter(String name, SDVariable logits, double typicalP) {
    SDValidation.validateNumerical("typicalPFilter", "logits", logits);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter(sd,logits, typicalP).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable visionEmbeddingMerge(SDVariable textEmbeddings, SDVariable visionEmbeddings,
      SDVariable tokenIds, long targetTokenId) {
    SDValidation.validateNumerical("visionEmbeddingMerge", "textEmbeddings", textEmbeddings);
    SDValidation.validateNumerical("visionEmbeddingMerge", "visionEmbeddings", visionEmbeddings);
    SDValidation.validateInteger("visionEmbeddingMerge", "tokenIds", tokenIds);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.VisionEmbeddingMerge(sd,textEmbeddings, visionEmbeddings, tokenIds, targetTokenId).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param textEmbeddings Text token embeddings [batch, seqLen, hiddenDim] (NUMERIC type)
   * @param visionEmbeddings Vision token embeddings [batch, visionTokens, hiddenDim] (NUMERIC type)
   * @param tokenIds Token ID array [batch, seqLen] (INT type)
   * @param targetTokenId The token ID to replace with vision embeddings
   * @return output Merged embeddings [batch, seqLen, hiddenDim] (NUMERIC type)
   */
  public SDVariable visionEmbeddingMerge(String name, SDVariable textEmbeddings,
      SDVariable visionEmbeddings, SDVariable tokenIds, long targetTokenId) {
    SDValidation.validateNumerical("visionEmbeddingMerge", "textEmbeddings", textEmbeddings);
    SDValidation.validateNumerical("visionEmbeddingMerge", "visionEmbeddings", visionEmbeddings);
    SDValidation.validateInteger("visionEmbeddingMerge", "tokenIds", tokenIds);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.VisionEmbeddingMerge(sd,textEmbeddings, visionEmbeddings, tokenIds, targetTokenId).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Swin window partition: splits NHWC images into non-overlapping square windows. winUnpart is the inverse.
   *
   * @param input Images [N, H, W, C], H and W divisible by the window size (NUMERIC type)
   * @param windowSize Side length w of each square window
   * @return output Windows [N*(H/w)*(W/w), w, w, C], ordered by image, window row, window column (NUMERIC type)
   */
  public SDVariable winPart(SDVariable input, int windowSize) {
    SDValidation.validateNumerical("winPart", "input", input);
    return new org.nd4j.linalg.api.ops.custom.WinPart(sd,input, windowSize).outputVariable();
  }

  /**
   * Swin window partition: splits NHWC images into non-overlapping square windows. winUnpart is the inverse.
   *
   * @param name name May be null. Name for the output variable
   * @param input Images [N, H, W, C], H and W divisible by the window size (NUMERIC type)
   * @param windowSize Side length w of each square window
   * @return output Windows [N*(H/w)*(W/w), w, w, C], ordered by image, window row, window column (NUMERIC type)
   */
  public SDVariable winPart(String name, SDVariable input, int windowSize) {
    SDValidation.validateNumerical("winPart", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.custom.WinPart(sd,input, windowSize).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable winUnpart(SDVariable input, int windowSize, int height, int width) {
    SDValidation.validateNumerical("winUnpart", "input", input);
    return new org.nd4j.linalg.api.ops.custom.WinUnpart(sd,input, windowSize, height, width).outputVariable();
  }

  /**
   * Swin window unpartition: reassembles square windows into NHWC images, the inverse of winPart.
   *
   * @param name name May be null. Name for the output variable
   * @param input Windows [numWindows, w, w, C], numWindows a multiple of (H/w)*(W/w) (NUMERIC type)
   * @param windowSize Side length w of each square window
   * @param height Image height H, a positive multiple of the window size
   * @param width Image width W, a positive multiple of the window size
   * @return output Images [numWindows/((H/w)*(W/w)), H, W, C] (NUMERIC type)
   */
  public SDVariable winUnpart(String name, SDVariable input, int windowSize, int height,
      int width) {
    SDValidation.validateNumerical("winUnpart", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.custom.WinUnpart(sd,input, windowSize, height, width).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable windowedAttention(SDVariable query, SDVariable key, SDVariable value,
      int windowSize, int numHeads) {
    SDValidation.validateNumerical("windowedAttention", "query", query);
    SDValidation.validateNumerical("windowedAttention", "key", key);
    SDValidation.validateNumerical("windowedAttention", "value", value);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.WindowedAttention(sd,query, key, value, null, null, windowSize, numHeads, 0, 0.0, false).outputVariable();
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
   * @param name name May be null. Name for the output variable
   * @param query Query tensor. Shape: [batch, seqLen, numHeads, headDim] for 1D or [batch, height, width, numHeads, headDim] for 2D (NUMERIC type)
   * @param key Key tensor. Same shape as query (NUMERIC type)
   * @param value Value tensor. Same shape as query (NUMERIC type)
   * @param windowSize Size of attention window
   * @param numHeads Number of attention heads
   * @return output Attention output. Same shape as query (NUMERIC type)
   */
  public SDVariable windowedAttention(String name, SDVariable query, SDVariable key,
      SDVariable value, int windowSize, int numHeads) {
    SDValidation.validateNumerical("windowedAttention", "query", query);
    SDValidation.validateNumerical("windowedAttention", "key", key);
    SDValidation.validateNumerical("windowedAttention", "value", value);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.WindowedAttention(sd,query, key, value, null, null, windowSize, numHeads, 0, 0.0, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable windowedAttention(SDVariable query, SDVariable key, SDVariable value,
      SDVariable relativePositionBias, SDVariable attentionMask, int windowSize, int numHeads,
      int shiftSize, double scale, boolean returnWeights) {
    SDValidation.validateNumerical("windowedAttention", "query", query);
    SDValidation.validateNumerical("windowedAttention", "key", key);
    SDValidation.validateNumerical("windowedAttention", "value", value);
    if (relativePositionBias != null) {
      SDValidation.validateNumerical("windowedAttention", "relativePositionBias", relativePositionBias);
    }
    if (attentionMask != null) {
      SDValidation.validateNumerical("windowedAttention", "attentionMask", attentionMask);
    }
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.WindowedAttention(sd,query, key, value, relativePositionBias, attentionMask, windowSize, numHeads, shiftSize, scale, returnWeights).outputVariable();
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
   * @param name name May be null. Name for the output variable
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
  public SDVariable windowedAttention(String name, SDVariable query, SDVariable key,
      SDVariable value, SDVariable relativePositionBias, SDVariable attentionMask, int windowSize,
      int numHeads, int shiftSize, double scale, boolean returnWeights) {
    SDValidation.validateNumerical("windowedAttention", "query", query);
    SDValidation.validateNumerical("windowedAttention", "key", key);
    SDValidation.validateNumerical("windowedAttention", "value", value);
    if (relativePositionBias != null) {
      SDValidation.validateNumerical("windowedAttention", "relativePositionBias", relativePositionBias);
    }
    if (attentionMask != null) {
      SDValidation.validateNumerical("windowedAttention", "attentionMask", attentionMask);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.WindowedAttention(sd,query, key, value, relativePositionBias, attentionMask, windowSize, numHeads, shiftSize, scale, returnWeights).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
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
  public SDVariable xtcFilter(SDVariable logits, double xtcProbability, double xtcThreshold,
      long seed) {
    SDValidation.validateNumerical("xtcFilter", "logits", logits);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter(sd,logits, xtcProbability, xtcThreshold, seed).outputVariable();
  }

  /**
   * Exclude Top Choices (XTC) logit filter.
   *
   * With probability xtcProbability: among tokens whose softmax probability &gt;= xtcThreshold,
   * if at least two qualify, mask all EXCEPT the lowest-probability one — encouraging
   * diversity. Otherwise the logits are unchanged. Stochastic; a positive seed fixes the draw.
   *
   * @param name name May be null. Name for the output variable
   * @param logits Logits tensor. Shape: [vocabSize] or [batch, vocabSize] (NUMERIC type)
   * @param xtcProbability Probability of applying XTC. 0.0 = off
   * @param xtcThreshold Per-token probability threshold to qualify for exclusion. Must be &lt; 0.5
   * @param seed Random seed for the stochastic apply/skip draw. A positive seed fixes the draw; otherwise it comes from the generator of the execution context and advances it
   * @return output Filtered logits (masked positions set to -inf). Same shape and type as input. (NUMERIC type)
   */
  public SDVariable xtcFilter(String name, SDVariable logits, double xtcProbability,
      double xtcThreshold, long seed) {
    SDValidation.validateNumerical("xtcFilter", "logits", logits);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter(sd,logits, xtcProbability, xtcThreshold, seed).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }
}
