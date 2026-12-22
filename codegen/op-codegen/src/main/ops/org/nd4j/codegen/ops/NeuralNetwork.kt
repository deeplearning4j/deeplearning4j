/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.codegen.ops

import org.nd4j.codegen.api.AtLeast
import org.nd4j.codegen.api.DataType.*
import org.nd4j.codegen.api.Language
import org.nd4j.codegen.api.doc.DocScope
import org.nd4j.codegen.dsl.*
import org.nd4j.codegen.mixins.transformStrict

fun NN() = Namespace("NN") {
    val convPkg = "org.nd4j.linalg.api.ops.impl.layers.convolution"

    Op("batchNorm") {
        javaPackage = convPkg
        Input(NUMERIC, "input") { description = "Input variable." }
        Input(NUMERIC, "mean") { description = "Mean value. For 1d axis, this should match input.size(axis)" }
        Input(NUMERIC, "variance") { description = "Variance value. For 1d axis, this should match input.size(axis)" }
        Input(NUMERIC, "gamma") { description = "Gamma value. For 1d axis, this should match input.size(axis)" }
        Input(NUMERIC, "beta") { description = "Beta value. For 1d axis, this should match input.size(axis)" }
        Arg(NUMERIC, "epsilon") { description = "Epsilon constant for numerical stability (to avoid division by 0)" }
        Arg(INT, "axis") {
            count = AtLeast(1)
            description = "For 2d CNN activations: 1 for NCHW format activations, or 3 for NHWC format activations.\n" +
                    "For 3d CNN activations: 1 for NCDHW format, 4 for NDHWC\n" +
                    "For 1d/RNN activations: 1 for NCW format, 2 for NWC"
        }

        Output(NUMERIC, "output") { description = "variable for batch normalization" }

        Doc(Language.ANY, DocScope.ALL) {
            """
            Neural network batch normalization operation.
            For details, see <a href="https://arxiv.org/abs/1502.03167">https://arxiv.org/abs/1502.03167</a>
            """.trimIndent()
        }
    }

    Op("biasAdd") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.broadcast"
        Input(NUMERIC, "input") { description = "4d input variable" }
        Input(NUMERIC, "bias") { description = "1d bias" }
        Arg(BOOL, "nchw") { description = "The format - nchw=true means [minibatch, channels, height, width] format; nchw=false - [minibatch, height, width, channels].\n" +
                "Unused for 2d inputs" }

        Output(NUMERIC, "output") { description = "Output variable, after applying bias add operation" }

        Doc(Language.ANY, DocScope.ALL) {
            """
            Bias addition operation: a special case of addition, typically used with CNN 4D activations and a 1D bias vector
            """.trimIndent()
        }
    }

    Op("dropout") {
        javaPackage = "org.nd4j.linalg.api.ops.random.impl"
        javaOpClass = "CustomDropOut"
        Input(NUMERIC, "input") { description = "Input array" }
        Arg(BOOL, "inverted") { description = "Whether dropout should be inverted or not." }
        Arg(INT, "seed") { description = "the seed for dropout"; defaultValue = 0 }
        Arg(NUMERIC,"probabilityValue") { description = "the probability of KEEPING a value (dropped values become 0; kept values are not rescaled). If inverted is true the keep probability is 1 - probabilityValue."}
        Output(NUMERIC, "output") { description = "Output" }

        Doc(Language.ANY, DocScope.ALL) {
            """
                Dropout operation
            """.trimIndent()
        }
    }



    Op("elu", transformStrict) {
        javaOpClass = "ELU"
        legacy = false
        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise exponential linear unit (ELU) function:
             out = x if x &gt; 0
             out = a * (exp(x) - 1) if x &lt;= 0
             with constant a = 1.0
             <p>
             See: <a href="https://arxiv.org/abs/1511.07289">https://arxiv.org/abs/1511.07289</a>
            """.trimIndent()
        }
    }

    Op("gelu", transformStrict) {
        javaOpClass = "GELU"

        Doc(Language.ANY, DocScope.ALL) {
            """
             GELU activation function - Gaussian Error Linear Units
             For more details, see <i>Gaussian Error Linear Units (GELUs)</i> - <a href="https://arxiv.org/abs/1606.08415">https://arxiv.org/abs/1606.08415</a>
             This method uses the sigmoid approximation
            """.trimIndent()
        }
    }

    Op("hardSigmoid", transformStrict) {
        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise hard sigmoid function:
             out[i] = 0 if in[i] &lt;= -2.5
             out[i] = 0.2*in[i]+0.5 if -2.5 &lt; in[i] &lt; 2.5
             out[i] = 1 if in[i] &gt;= 2.5
            """.trimIndent()
        }
    }

    Op("hardTanh", transformStrict) {
        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise hard tanh function:
             out[i] = -1 if in[i] &lt;= -1
             out[i] = in[i] if -1 &lt; in[i] &lt; 1
             out[i] = 1 if in[i] &gt;= 1
            """.trimIndent()
        }
    }

    Op("hardTanhDerivative") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        legacy = true
        Input(NUMERIC, "x") { description = "Input variable" }
        Output(NUMERIC, "output"){ description = "Output variable" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Derivative (dOut/dIn) of the element-wise hard Tanh function - hardTanh(%INPUT_TYPE%)
            """.trimIndent()
        }
    }

    Op("leakyRelu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.scalar"
        javaOpClass = "LeakyReLU"
        legacy = true
        Input(NUMERIC, "x") { description = "Input variable" }
        Arg(NUMERIC, "alpha") { description = "Cutoff - commonly 0.01" }

        Output(NUMERIC, "output") { description = "Output variable" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise leaky ReLU function:
             out = x if x &gt;= 0.0
             out = alpha * x if x &lt; 0.0
             Alpha value is most commonly set to 0.01
            """.trimIndent()
        }
    }

    Op("lrelu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "LRelu"
        Input(NUMERIC, "x") { description = "Input variable" }
        Arg(FLOATING_POINT, "alpha") { description = "Negative slope - commonly 0.01"; defaultValue = 0.01 }

        Output(NUMERIC, "output") { description = "Output variable, x's type" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             The lrelu declarable: element-wise leaky ReLU with alpha as its tArg 0:
             out = x if x &gt;= 0.0
             out = alpha * x if x &lt; 0.0
             Distinct from leakyRelu, the legacy scalar op running the same functor.
            """.trimIndent()
        }
    }

    Op("leakyReluDerivative") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "LeakyReLUDerivative"
        legacy = true
        Input(NUMERIC, "x") { description = "Input variable" }
        Arg(FLOATING_POINT, "alpha") { description = "Cutoff - commonly 0.01" }

        Output(NUMERIC, "output") { description = "Output variable" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Leaky ReLU derivative: dOut/dIn given input.
            """.trimIndent()
        }
    }

    Op("CReLU") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "CReLU"
        Input(NUMERIC, "x") { description = "Input variable" }
        Output(NUMERIC, "output") { description = "Output variable" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Concatenates a ReLU which selects only the positive part of the activation with a ReLU which selects only the negative part of the activation. Note that as a result this non-linearity doubles the depth of the activations.
            """.trimIndent()
        }
    }

    Op("linear") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "XwPlusB"
        Input(NUMERIC, "input") { description = "Input data" }
        Input(NUMERIC, "weights") { description = "Weights variable, shape [nIn, nOut]" }
        Input(NUMERIC, "bias") { description = "Optional bias variable (may be null)" /*; optional = true*/ }
        Arg(BOOL,"transposeA") { description = "Whether to transpose input or not"; defaultValue= false}
        Arg(BOOL,"transposeB") { description = "Whether to transpose second input or not"; defaultValue= false}
        Arg(BOOL,"transposeC") { description = "Whether to transpose result or not"; defaultValue= false}
        Output(NUMERIC, "output") { description = "Output variable" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Linear layer operation: out = mmul(in,w) + bias
             Note that bias array is optional
            """.trimIndent()
        }
    }


    Op("logSigmoid", transformStrict) {
        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise sigmoid function: out[i] = log(sigmoid(in[i]))
            """.trimIndent()
        }
    }

    Op("logSoftmax") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "LogSoftMax"
        Input(NUMERIC, "x") { description = "" }
        Output(NUMERIC, "output") { description = "" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Log softmax activation
            """.trimIndent()
        }
    }

    Op("logSoftmax") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "LogSoftMax"
        Input(NUMERIC, "x") { description = "Input" }
        Arg(INT, "dimension") { description = "Dimension along which to apply log softmax" }
        Output(NUMERIC, "output") { description = "Output - log(softmax(input))" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Log softmax activation
            """.trimIndent()
        }
    }

    Op("relu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.scalar"
        javaOpClass = "RectifiedLinear"
        legacy = true
        Input(NUMERIC, "x") { description = "Input" }
        Arg(NUMERIC, "cutoff") { description = "Cutoff value for ReLU operation - x &gt; cutoff ? x : 0. Usually 0" }
        Output(NUMERIC, "output") { description = "Output" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise rectified linear function with specified cutoff:
             out[i] = in[i] if in[i] &gt;= cutoff
             out[i] = 0 otherwise
            """.trimIndent()
        }
    }

    Op("relu6") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.scalar"
        legacy = true
        Input(NUMERIC, "x") { description = "Input" }
        Arg(NUMERIC, "cutoff") { description = "Cutoff value for ReLU operation. Usually 0" }
        Output(NUMERIC, "output") { description = "Output" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise "rectified linear 6" function with specified cutoff:
             out[i] = min(max(in, cutoff), 6)
            """.trimIndent()
        }
    }

    Op("reluLayer") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms"
        Input(NUMERIC, "input") { description = "Input data" }
        Input(NUMERIC, "weights") { description = "Weights variable" }
        Input(NUMERIC, "bias") { description = " Bias variable" }
        Output(NUMERIC, "output") { description = "Output variable" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             ReLU (Rectified Linear Unit) layer operation: out = relu(mmul(in,w) + bias)
           
            """.trimIndent()
        }
    }

    Op("preciseGelu", transformStrict) {
        javaOpClass = "PreciseGELU"

        Doc(Language.ANY, DocScope.ALL) {
            """
             GELU activation function - Gaussian Error Linear Units
             For more details, see <i>Gaussian Error Linear Units (GELUs)</i> - <a href="https://arxiv.org/abs/1606.08415">https://arxiv.org/abs/1606.08415</a>
             This method uses the precise method
            """.trimIndent()
        }
    }

    Op("prelu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.scalar"
        javaOpClass = "PRelu"
        Input(NUMERIC, "input") { description = "Input data" }
        Input(NUMERIC, "alpha") { description = "The cutoff variable.  Note that the batch dimension (the 0th, whether it is batch or not) should not be part of alpha." }
        Arg(INT, "sharedAxes") { count = AtLeast(1); description = "Which axes to share cutoff parameters along." }

        Output(NUMERIC, "output") { description = "Output" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             PReLU (Parameterized Rectified Linear Unit) operation.  Like LeakyReLU with a learnable alpha:
             out[i] = in[i] if in[i] &gt;= 0
             out[i] = in[i] * alpha[i] otherwise
            
             sharedAxes allows you to share learnable parameters along axes.
             For example, if the input has shape [batchSize, channels, height, width]
             and you want each channel to have its own cutoff, use sharedAxes = [2, 3] and an
             alpha with shape [channels].
            """.trimIndent()
        }
    }

    Op("selu", transformStrict) {
        javaOpClass = "SELU"
        legacy = false
        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise SeLU function - Scaled exponential Lineal Unit: see <a href="https://arxiv.org/abs/1706.02515">Self-Normalizing Neural Networks</a>
             
             out[i] = scale * in[i] if in[i] &gt; 0, or scale * alpha * (exp(in[i])-1) if in[i] &lt;= 0
             Uses default scale and alpha values.
            """.trimIndent()
        }
    }

    Op("sigmoid", transformStrict) {
        legacy = false
        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise sigmoid function: out[i] = 1.0/(1+exp(-in[i]))
            """.trimIndent()
        }
    }

    Op("sigmoidDerivative") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        Input(NUMERIC, "x") { description = "Input Variable" }
        Input(NUMERIC, "wrt") { description = "Gradient at the output - dL/dOut. Must have same shape as the input" }
        Output(NUMERIC, "output") { description = "Output (gradient at input of sigmoid)" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise sigmoid function derivative: dL/dIn given input and dL/dOut
            """.trimIndent()
        }
    }

    Op("softmax") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SoftMax"
        Input(NUMERIC, "x") { description = "Input" }
        Arg(INT, "dimension") { description = "Dimension along which to apply softmax"; defaultValue = -1 }
        Output(NUMERIC, "output") { description = "Output variable" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Softmax activation, along the specified dimension
            """.trimIndent()
        }
    }



    Op("softplus", transformStrict) {
        javaOpClass = "SoftPlus"
        legacy = false
        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise softplus function: out = log(exp(x) + 1)
            """.trimIndent()
        }
    }

    Op("softsign", transformStrict) {
        javaOpClass = "SoftSign"
        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise softsign function: out = x / (abs(x) + 1)
            """.trimIndent()
        }
    }

    Op("softsignDerivative") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "SoftSignDerivative"
        legacy = true
        Input(NUMERIC, "x") { description = "Input variable" }
        Output(NUMERIC, "output") { description = "Output" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise derivative (dOut/dIn) of the softsign function softsign(%INPUT_TYPE%)
            """.trimIndent()
        }
    }

    Op("swish", transformStrict) {
        Doc(Language.ANY, DocScope.ALL) {
            """
             Element-wise "swish" function: out = x * sigmoid(b*x) with b=1.0
             See: <a href="https://arxiv.org/abs/1710.05941">https://arxiv.org/abs/1710.05941</a>
            """.trimIndent()
        }
    }

    Op("layerNorm") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val input = Input(NUMERIC, "input") { description = "Input variable" }
        val g = Input(NUMERIC, "gain") { description = "Gain" }
        Input(NUMERIC, "bias") { description = "Bias"; defaultValue = null}
        val ch = Arg(BOOL, "channelsFirst") { description = "For 2D input - unused. True for NCHW (minibatch, channels, height, width), false for NHWC data" }
        val dim = Arg(LONG, "dimensions") { count = AtLeast(1); description = "Dimensions to perform layer norm over - dimension=1 for 2d/MLP data, dimension=1,2,3 for CNNs" }

        Output(NUMERIC, "output") { description = "Output variable" }

        AllParamSignature()
        Signature(input, g, ch, dim)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Apply Layer Normalization
            
             y = gain * standardize(x) + bias
            """.trimIndent()
        }
    }

    Op("rmsNorm") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "RmsNorm"
        val input = Input(NUMERIC, "input") { description = "Input variable" }
        val gamma = Input(NUMERIC, "gamma") { description = "Scale/gain vector"; defaultValue = null }
        val epsilon = Arg(FLOATING_POINT, "epsilon") { defaultValue = 1e-5; description = "Epsilon for numerical stability" }

        Output(NUMERIC, "output") { description = "RMS normalized output" }

        AllParamSignature()
        Signature(input, gamma)
        Signature(input, epsilon)
        Signature(input)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Root Mean Square Layer Normalization (RMSNorm):

             output = input * rsqrt(mean(input^2, axis=-1) + epsilon) * gamma

             If gamma is not provided, only RMS normalization is applied.
            """.trimIndent()
        }
    }

    Op("l2Normalize") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "L2Normalize"
        val input = Input(NUMERIC, "input") { description = "Input variable, {@code rank >= 1}" }
        Arg(FLOATING_POINT, "eps") { defaultValue = 1e-12; description = "Added to the sum of squares before the square root" }

        Output(NUMERIC, "output") { description = "Input scaled to unit L2 norm along the last dimension" }

        AllParamSignature()
        Signature(input)

        Doc(Language.ANY, DocScope.ALL) {
            """
             L2 normalization along the last dimension (native op l2_normalize):

             output = input / sqrt(sum(input^2, axis=-1) + eps)
            """.trimIndent()
        }
    }

    Op("rmsNormLinear") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "RmsNormLinear"
        val input = Input(NUMERIC, "input") { description = "Input variable [batch, ..., features]" }
        val gamma = Input(NUMERIC, "gamma") { description = "RMSNorm scale weights [features]" }
        val weights = Input(NUMERIC, "weights") { description = "Weight matrix [features, outFeatures]" }
        val epsilon = Arg(FLOATING_POINT, "epsilon") { defaultValue = 1e-6; description = "Epsilon for numerical stability" }

        Output(NUMERIC, "output") { description = "Result of rms_norm(input, gamma, eps) @ weights" }

        Signature(input, gamma, weights, epsilon)
        Signature(input, gamma, weights)

        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused RMSNorm + Linear (MatMul) operation:
                Computes matmul(rms_norm(x, gamma, eps), W) without materializing the intermediate
                normalized tensor. Common in transformer models where RMSNorm feeds directly into
                Q/K/V projections or FFN layers.
            """.trimIndent()
        }
    }

    Op("skipRmsNorm") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SkipRmsNorm"
        val input = Input(NUMERIC, "input") { description = "Input variable [batch, ..., features]" }
        val skip = Input(NUMERIC, "skip") { description = "Residual/skip connection variable [batch, ..., features]" }
        val gamma = Input(NUMERIC, "gamma") { description = "Scale/gain vector [features]" }
        val bias = Input(NUMERIC, "bias") { description = "Bias vector [features]"; defaultValue = null }
        val epsilon = Arg(FLOATING_POINT, "epsilon") { defaultValue = 1e-5; description = "Epsilon for numerical stability" }

        Output(NUMERIC, "output") { description = "Fused skip + RMS normalized output" }

        Signature(input, skip, gamma, bias, epsilon)
        Signature(input, skip, gamma, epsilon)

        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused Skip (Residual Add) + RMS Normalization:
                  hidden = input + skip [+ bias]
                  output = hidden * rsqrt(mean(hidden^2) + eps) * gamma
            """.trimIndent()
        }
    }

    Op("dotProductAttentionV2") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val q = Input(NUMERIC, "queries") { description = "Query tensor. Shape: [batchSize, numQueries, queryDim] or [batchSize, numQueries, numHeads, headDim] for flash attention" }
        val v = Input(NUMERIC, "values") { description = "Value tensor. Shape: [batchSize, numValues, valueDim] or [batchSize, numValues, numHeads, headDim]" }
        val k = Input(NUMERIC, "keys") { description = "Key tensor. Shape: [batchSize, numValues, keyDim] or [batchSize, numValues, numHeads, headDim]" }
        val queryMask = Input(NUMERIC, "queryMask") { description = "Query mask tensor (optional). Shape: [batchSize, numQueries]"; defaultValue = null }
        val valueMask = Input(NUMERIC, "valueMask") { description = "Value mask tensor (optional). Shape: [batchSize, numValues]"; defaultValue = null }
        val keyCache = Input(NUMERIC, "keyCache") { description = "Key cache tensor (optional). Shape: [batchSize, maxSeqLen, numKvHeads, headDim]. For in-place KV cache during autoregressive decoding."; defaultValue = null }
        val valueCache = Input(NUMERIC, "valueCache") { description = "Value cache tensor (optional). Shape: [batchSize, maxSeqLen, numKvHeads, headDim]. For in-place KV cache during autoregressive decoding."; defaultValue = null }
        val cachePosition = Input(NUMERIC, "cachePosition") { description = "Cache write position (optional). Scalar INT64 tensor indicating where to write current K/V in the cache. Enables DSP replay with fixed graph shapes."; defaultValue = null }
        val attentionBias = Input(NUMERIC, "attentionBias") { description = "Attention bias tensor (optional). Shape: [batchSize, numHeads, numQueries, numKeys] or broadcastable. Added to attention scores before softmax. When KV cache is active, placed at input[8] to mask zero-padded cache positions."; defaultValue = null }

        val s = Arg(FLOATING_POINT, "scaleFactor") { defaultValue = 0.0; description = "Scaling factor applied to attention scores. 0 = auto (1/sqrt(headDim))" }
        val dropout = Arg(FLOATING_POINT, "dropoutProbability") { defaultValue = 0.0; description = "Dropout probability applied to attention weights" }
        val useCausalMask = Arg(BOOL, "useCausalMask") { defaultValue = false; description = "Whether to apply causal mask for autoregressive tasks" }
        val training = Arg(BOOL, "training") { defaultValue = false; description = "Whether in training mode (affects dropout)" }
        // Integer arguments, declared in the native I_ARG order of dot_product_attention_v2: I_ARG(0) = kvCachePosition
        // (legacy, in no Signature: it keeps its default), I_ARG(1) = kvQuantFormat. They are declared after the
        // existing arguments so the generated call is (..., training, kvCachePosition, kvQuantFormat).
        Arg(INT, "kvCachePosition") { defaultValue = 0; description = "Legacy KV cache write position, native I_ARG(0). The native op never reads it (the write position is the cachePosition input), so leave it at 0" }
        val kvQuantFormat = Arg(INT, "kvQuantFormat") { defaultValue = 0; description = "Code format of INT8-stored (quantised) key/value caches, native I_ARG(1), a KVQuantFormat value: 0 = INT8 (symmetric absmax / 127, the default), 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4 (two packed codes per byte, in the compact ceil(headDim / 2)-byte row). It must be the format the caches were quantised with (kv_cache_quantize): the op never infers it from the cache dtype, and rejects a format its readers do not decode or a non-INT8 format over caches that are not INT8-typed" }

        Output(NUMERIC, "output") { description = "Output tensor. Shape: [batchSize, numQueries, valueDim] or [batchSize, numQueries, numHeads, headDim]" }

        // Standard signature without attention bias or KV cache (backward compatible)
        Signature(q, v, k, queryMask, valueMask, s, dropout, useCausalMask, training)
        // Signature with attention bias only (no KV cache)
        Signature(q, v, k, queryMask, valueMask, attentionBias, s, dropout, useCausalMask, training)
        // Full signature with KV cache + attention bias for autoregressive decoding
        Signature(q, v, k, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias, s, dropout, useCausalMask, training)
        // Full KV cache signature plus the code format of quantised (INT8-stored) key/value caches
        Signature(q, v, k, queryMask, valueMask, keyCache, valueCache, cachePosition, attentionBias, s, dropout, useCausalMask, training, kvQuantFormat)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Dot product attention operation with flash attention and KV cache support.

             out = softmax(Q * K^T / scale + attentionBias) * V

             For 4D inputs [batch, seq, heads, dim], uses memory-efficient flash attention algorithm.
             For 2D/3D inputs, uses standard attention computation.

             Flash attention features:
             - O(N) memory complexity instead of O(N^2)
             - Tiled computation with online softmax
             - Supports grouped query attention (GQA) where numHeads &gt; numKvHeads
             - Supports attention bias (relative position bias, ALiBi, etc.)

             KV Cache support for autoregressive generation:
             - Pass keyCache and valueCache tensors with cachePosition
             - Current K/V are written at cachePosition in-place, then full cache used for attention
             - attentionBias masks zero-padded cache positions (set -1e9 beyond cachePosition)
             - All tensor shapes are fixed after first decode step, enabling DSP replay

             Quantised KV caches (INT8-typed keyCache and valueCache; a row is its code bytes plus a FLOAT32 scale,
             row-inline or in separate scale inputs):
             - kvQuantFormat names the codes they hold: 0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4
             - a row has headDim code bytes (INT8, FP8) or the compact ceil(headDim / 2) packed bytes (INT4)
             - it must be the format the caches were quantised with; the op never infers it from the cache dtype
             - the current keys/values may be a window of W &gt;= 1 rows [batch, W, numKvHeads, headDim]: row w is
               quantised in place at cachePosition + w (bit-exact with kvCacheQuantize) and query row w attends the
               history [0, cachePosition) plus the window rows up to its own position under the causal mask

             See "Attention is all you need" (https://arxiv.org/abs/1706.03762)
             See "FlashAttention: Fast and Memory-Efficient Exact Attention" (https://arxiv.org/abs/2205.14135)
            """.trimIndent()
        }
    }

    Op("dotProductAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val q = Input(NUMERIC, "queries") { description = "input 3D array \"queries\" of shape [batchSize, featureKeys, queryCount]\n" +
                "or 4D array of shape [batchSize, numHeads, featureKeys, queryCount]" }
        val k = Input(NUMERIC, "keys") { description = "input 3D array \"keys\" of shape [batchSize, featureKeys, timesteps]\n" +
                "or 4D array of shape [batchSize, numHeads, featureKeys, timesteps]" }
        val v = Input(NUMERIC, "values") { description = "input 3D array \"values\" of shape [batchSize, featureValues, timesteps]\n" +
                "or 4D array of shape [batchSize, numHeads, featureValues, timesteps]" }
        val m = Input(NUMERIC, "mask") { description = "OPTIONAL; array that defines which values should be skipped of shape [batchSize, timesteps]" }
        val s = Arg(BOOL, "scaled") { description = "normalization, false -&gt; do not apply normalization, true -&gt; apply normalization" }
        Arg(BOOL, "withWeights") { defaultValue = false; description = "withWeights return attention weights as well, false -&gt; only one output, true -&gt; two outputs" }

        Output(NUMERIC, "output") { description = " Attention result arrays of shape [batchSize, featureValues, queryCount] or [batchSize, numHeads, featureValues, queryCount],\n" +
                "(optionally) Attention Weights of shape [batchSize, timesteps, queryCount] or [batchSize, numHeads, timesteps, queryCount]" }

        Signature(q, k, v, m, s)

        Doc(Language.ANY, DocScope.ALL) {
            """
             This operation performs dot product attention on the given timeseries input with the given queries
             out = sum(similarity(k_i, q) * v_i)
            
             similarity(k, q) = softmax(k * q) where x * q is the dot product of x and q
            
             Optionally with normalization step:
             similarity(k, q) = softmax(k * q / sqrt(size(q))
            
             See also "Attention is all you need" (https://arxiv.org/abs/1706.03762, p. 4, eq. 1)
            
             Note: This supports multiple queries at once, if only one query is available the queries vector still has to
             be 3D but can have queryCount = 1
            
             Note: keys and values usually is the same array. If you want to use it as the same array, simply pass it for
             both.
            
             Note: Queries, keys and values must either be all rank 3 or all rank 4 arrays. Mixing them doesn't work. The
             output rank will depend on the input rank.
            """.trimIndent()
        }
    }



    Op("multiHeadDotProductAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val q = Input(NUMERIC, "queries") { description = "input 3D array \"queries\" of shape [batchSize, featureKeys, queryCount]" }
        val k = Input(NUMERIC, "keys") { description = "input 3D array \"keys\" of shape [batchSize, featureKeys, timesteps]" }
        val v = Input(NUMERIC, "values") { description = "input 3D array \"values\" of shape [batchSize, featureValues, timesteps]" }
        val wq = Input(NUMERIC, "Wq") { description = "input query projection weights of shape [numHeads, projectedKeys, featureKeys]" }
        val wk = Input(NUMERIC, "Wk") { description = "input key projection weights of shape [numHeads, projectedKeys, featureKeys]" }
        val wv = Input(NUMERIC, "Wv") { description = "input value projection weights of shape [numHeads, projectedValues, featureValues]" }
        val wo = Input(NUMERIC, "Wo") { description = "output projection weights of shape [numHeads * projectedValues, outSize]" }
        val m = Input(NUMERIC, "mask") { description = "OPTIONAL; array that defines which values should be skipped of shape [batchSize, timesteps]" }
        val s = Arg(BOOL, "scaled") { description = "normalization, false -&gt; do not apply normalization, true -&gt; apply normalization" }
        Arg(BOOL, "withWeights") { defaultValue = false; description = "return attention weights as well, false -&gt; only one output, true -&gt; two outputs" }

        Output(NUMERIC, "output") { description = "Attention result arrays of shape [batchSize, outSize, queryCount]\n" +
                "(optionally) Attention Weights of shape [batchSize, numHeads, timesteps, queryCount]" }

        Signature(q, k, v, wq, wk, wv, wo, m, s)

        Doc(Language.ANY, DocScope.ALL) {
            """
             This performs multi-headed dot product attention on the given timeseries input
             out = concat(head_1, head_2, ..., head_n) * Wo
             head_i = dot_product_attention(Wq_i*q, Wk_i*k, Wv_i*v)
            
             Optionally with normalization when calculating the attention for each head.
            
             See also "Attention is all you need" (https://arxiv.org/abs/1706.03762, pp. 4,5, "3.2.2 Multi-Head Attention")
            
             This makes use of dot_product_attention OP support for rank 4 inputs.
             see dotProductAttention(%INPUT_TYPE%, %INPUT_TYPE%, %INPUT_TYPE%, %INPUT_TYPE%, boolean, boolean)
            """.trimIndent()
        }
    }

    Op("flashAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val q = Input(NUMERIC, "query") { description = "Query tensor. Shape: [batch, seqLen, numHeads, headDim]" }
        val k = Input(NUMERIC, "key") { description = "Key tensor. Shape: [batch, seqLen, numKvHeads, headDim]" }
        val v = Input(NUMERIC, "value") { description = "Value tensor. Shape: [batch, seqLen, numKvHeads, headDim]" }

        val scale = Arg(FLOATING_POINT, "scale") { defaultValue = 0.0; description = "Scaling factor. 0 = auto (1/sqrt(headDim))" }
        val isCausal = Arg(BOOL, "isCausal") { defaultValue = true; description = "Whether to apply causal masking" }
        val numHeads = Arg(INT, "numHeads") { description = "Number of query attention heads" }
        val numKvHeads = Arg(INT, "numKvHeads") { defaultValue = 0; description = "Number of KV heads (0 = same as numHeads, for GQA use smaller value)" }

        Output(NUMERIC, "output") { description = "Attention output. Shape: [batch, seqLen, numHeads, headDim]" }

        Signature(q, k, v, scale, isCausal, numHeads, numKvHeads)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Flash Attention - Memory-efficient attention computation.

             Uses tiled computation with online softmax to achieve O(N) memory complexity
             instead of O(N^2) for standard attention.

             Supports Grouped Query Attention (GQA) where numHeads &gt; numKvHeads,
             allowing multiple query heads to share the same KV heads.

             out = softmax(Q * K^T / scale) * V

             See "FlashAttention: Fast and Memory-Efficient Exact Attention" (https://arxiv.org/abs/2205.14135)
            """.trimIndent()
        }
    }

    Op("groupedQueryAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val q = Input(NUMERIC, "query") { description = "Query tensor. Shape: [batch, seqLen, numHeads, headDim]" }
        val k = Input(NUMERIC, "key") { description = "Key tensor. Shape: [batch, seqLen, numKvHeads, headDim]" }
        val v = Input(NUMERIC, "value") { description = "Value tensor. Shape: [batch, seqLen, numKvHeads, headDim]" }

        val scale = Arg(FLOATING_POINT, "scale") { defaultValue = 0.0; description = "Scaling factor. 0 = auto (1/sqrt(headDim))" }
        val isCausal = Arg(BOOL, "isCausal") { defaultValue = true; description = "Whether to apply causal masking" }
        val numHeads = Arg(INT, "numHeads") { description = "Number of query attention heads" }
        val numKvHeads = Arg(INT, "numKvHeads") { description = "Number of KV heads (must divide numHeads evenly)" }

        Output(NUMERIC, "output") { description = "Attention output. Shape: [batch, seqLen, numHeads, headDim]" }

        Signature(q, k, v, scale, isCausal, numHeads, numKvHeads)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Grouped Query Attention (GQA) - Efficient attention with shared KV heads.

             Multiple query heads share the same key-value heads, reducing memory and
             computation while maintaining model quality. Used in LLaMA 2, Mistral, etc.

             numHeads must be divisible by numKvHeads. Each KV head is repeated
             (numHeads / numKvHeads) times to match query heads.

             Special cases:
             - numKvHeads == numHeads: Standard Multi-Head Attention (MHA)
             - numKvHeads == 1: Multi-Query Attention (MQA)

             See "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
            """.trimIndent()
        }
    }

    Op("kvCacheUpdate") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "KVCacheUpdate"
        val keyCache = Input(NUMERIC, "keyCache") { description = "Existing key cache. Shape: [batch, maxSeqLen, numKvHeads, headDim]" }
        val valueCache = Input(NUMERIC, "valueCache") { description = "Existing value cache. Shape: [batch, maxSeqLen, numKvHeads, headDim]" }
        val newKeys = Input(NUMERIC, "newKeys") { description = "New keys to insert. Shape: [batch, newSeqLen, numKvHeads, headDim]" }
        val newValues = Input(NUMERIC, "newValues") { description = "New values to insert. Shape: [batch, newSeqLen, numKvHeads, headDim]" }

        val startPosition = Arg(INT, "startPosition") { defaultValue = 0; description = "Position in cache where new keys/values should be inserted" }

        Output(NUMERIC, "updatedKeyCache") { description = "Updated key cache" }
        Output(NUMERIC, "updatedValueCache") { description = "Updated value cache" }

        Signature(keyCache, valueCache, newKeys, newValues, startPosition)

        Doc(Language.ANY, DocScope.ALL) {
            """
             KV Cache Update - Updates key-value cache for autoregressive generation.

             During LLM inference, past key-value pairs are cached to avoid redundant
             computation during token-by-token generation. This operation efficiently
             inserts new keys/values at the specified position.

             Usage pattern:
             1. Initialize cache with zeros: [batch, maxSeqLen, numKvHeads, headDim]
             2. For each new token, compute new K/V and update cache
             3. Use full cached K/V for attention computation

             Returns updated keyCache and valueCache tensors.
            """.trimIndent()
        }
    }

    Op("slidingWindowAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val q = Input(NUMERIC, "query") { description = "Query tensor. Shape: [batch, seqLen, numHeads, headDim]" }
        val k = Input(NUMERIC, "key") { description = "Key tensor. Shape: [batch, seqLen, numKvHeads, headDim]" }
        val v = Input(NUMERIC, "value") { description = "Value tensor. Shape: [batch, seqLen, numKvHeads, headDim]" }

        val windowSize = Arg(INT, "windowSize") { defaultValue = 4096; description = "Sliding window size - tokens can only attend to this many previous positions" }
        val numHeads = Arg(INT, "numHeads") { description = "Number of query attention heads" }
        val numKvHeads = Arg(INT, "numKvHeads") { defaultValue = 0; description = "Number of KV heads (0 = same as numHeads)" }
        val scale = Arg(FLOATING_POINT, "scale") { defaultValue = 0.0; description = "Scaling factor. 0 = auto (1/sqrt(headDim))" }

        Output(NUMERIC, "output") { description = "Attention output. Shape: [batch, seqLen, numHeads, headDim]" }

        Signature(q, k, v, windowSize, numHeads, numKvHeads, scale)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Sliding Window Attention - Efficient attention for long sequences.

             Each token only attends to a fixed window of previous tokens, enabling
             efficient processing of very long sequences. Used in Mistral and other
             modern LLMs for handling long contexts.

             Benefits:
             - O(N * windowSize) complexity instead of O(N^2)
             - Memory efficient for long sequences
             - Supports very long context lengths (e.g., 32K with 4K window)

             The attention mask is automatically applied to restrict each position
             to only attend to positions within [pos - windowSize, pos].
            """.trimIndent()
        }
    }

    Op("pad") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms"
        Input(NUMERIC, "input") { description = "Input tensor"}
        Input(NUMERIC, "padding") { description = "Padding value" }
        Arg(ENUM, "PadMode") { possibleValues = listOf("CONSTANT", "REFLECT", "SYMMETRIC"); description = "Padding format"; defaultValue="CONSTANT" }
        Arg(NUMERIC, "constant") { description = "Padding constant" }

        Output(NUMERIC, "output"){ description = "Padded input" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Padding operation
            """.trimIndent()
        }
    }



    Op("topK") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        Input(NUMERIC, "input") { description = "Input data" }
        Arg(NUMERIC, "k") { description = "The number of values to return" }
        Arg(BOOL, "sorted") { description = "Whether to return the values sorted or not" }
        Output(NUMERIC, "output") { description = "the top k values in the input" }
        Output(NUMERIC, "indices") { description = "the indices of the top k values" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Find values and indices for the largest k entries along the last dimension.<br>
            """.trimIndent()
        }
    }

    Op("legacySort") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val input = Input(NUMERIC, "input") { description = "Array to sort" }
        val descending = Arg(BOOL, "descending") { defaultValue = false; description = "Whether to sort in descending order" }
        Output(NUMERIC, "output") { description = "Sorted array, same shape and dtype as the input" }

        Signature(input)
        Signature(input, descending)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Whole-array sort, in native key order.
            """.trimIndent()
        }
    }

    Op("legacySortTad") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val input = Input(NUMERIC, "input") { description = "Array to sort" }
        val descending = Arg(BOOL, "descending") { defaultValue = false; description = "Whether to sort in descending order" }
        val dimensions = Arg(LONG, "dimensions") { count = AtLeast(1); isVargarg = true; description = "Dimensions to sort along" }
        Output(NUMERIC, "output") { description = "Sorted array, same shape and dtype as the input" }

        Signature(input, dimensions)
        Signature(input, descending, dimensions)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Per-TAD sort along the given dimensions, in native key order.
            """.trimIndent()
        }
    }

    Op("legacySortByKey") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val keys = Input(NUMERIC, "keys") { description = "Keys - drives the sort order" }
        val values = Input(NUMERIC, "values") { description = "Values - carried along, reordered to match keys" }
        val descending = Arg(BOOL, "descending") { defaultValue = false; description = "Whether to sort in descending order" }
        Output(NUMERIC, "keysOut") { description = "Keys, sorted" }
        Output(NUMERIC, "valuesOut") { description = "Values, reordered to match sorted keys" }

        Signature(keys, values)
        Signature(keys, values, descending)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Whole-array key/value pair sort, ordered by the keys array.
            """.trimIndent()
        }
    }

    Op("legacySortByValue") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val keys = Input(NUMERIC, "keys") { description = "Keys - carried along, reordered to match sorted values" }
        val values = Input(NUMERIC, "values") { description = "Values - drives the sort order" }
        val descending = Arg(BOOL, "descending") { defaultValue = false; description = "Whether to sort in descending order" }
        Output(NUMERIC, "keysOut") { description = "Keys, reordered to match sorted values" }
        Output(NUMERIC, "valuesOut") { description = "Values, sorted" }

        Signature(keys, values)
        Signature(keys, values, descending)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Whole-array key/value pair sort, ordered by the values array.
            """.trimIndent()
        }
    }

    Op("legacySortTadByKey") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val keys = Input(NUMERIC, "keys") { description = "Keys - drives the sort order" }
        val values = Input(NUMERIC, "values") { description = "Values - carried along, reordered to match keys" }
        val descending = Arg(BOOL, "descending") { defaultValue = false; description = "Whether to sort in descending order" }
        val dimensions = Arg(LONG, "dimensions") { count = AtLeast(1); isVargarg = true; description = "Dimensions to sort along" }
        Output(NUMERIC, "keysOut") { description = "Keys, sorted" }
        Output(NUMERIC, "valuesOut") { description = "Values, reordered to match sorted keys" }

        Signature(keys, values, dimensions)
        Signature(keys, values, descending, dimensions)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Per-TAD key/value pair sort along the given dimensions, ordered by the keys array.
            """.trimIndent()
        }
    }

    Op("legacySortTadByValue") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val keys = Input(NUMERIC, "keys") { description = "Keys - carried along, reordered to match sorted values" }
        val values = Input(NUMERIC, "values") { description = "Values - drives the sort order" }
        val descending = Arg(BOOL, "descending") { defaultValue = false; description = "Whether to sort in descending order" }
        val dimensions = Arg(LONG, "dimensions") { count = AtLeast(1); isVargarg = true; description = "Dimensions to sort along" }
        Output(NUMERIC, "keysOut") { description = "Keys, reordered to match sorted values" }
        Output(NUMERIC, "valuesOut") { description = "Values, sorted" }

        Signature(keys, values, dimensions)
        Signature(keys, values, descending, dimensions)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Per-TAD key/value pair sort along the given dimensions, ordered by the values array.
            """.trimIndent()
        }
    }

    Op("windowedAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val q = Input(NUMERIC, "query") { description = "Query tensor. Shape: [batch, seqLen, numHeads, headDim] for 1D or [batch, height, width, numHeads, headDim] for 2D" }
        val k = Input(NUMERIC, "key") { description = "Key tensor. Same shape as query" }
        val v = Input(NUMERIC, "value") { description = "Value tensor. Same shape as query" }
        val rpb = Input(NUMERIC, "relativePositionBias") { description = "Optional relative position bias. Shape: [numHeads, windowSize, windowSize]"; defaultValue = null }
        val mask = Input(NUMERIC, "attentionMask") { description = "Optional attention mask"; defaultValue = null }

        val windowSize = Arg(INT, "windowSize") { description = "Size of attention window" }
        val numHeads = Arg(INT, "numHeads") { description = "Number of attention heads" }
        val shiftSize = Arg(INT, "shiftSize") { defaultValue = 0; description = "Shift size for shifted window attention (Swin style). 0 = no shift" }
        val scale = Arg(FLOATING_POINT, "scale") { defaultValue = 0.0; description = "Attention scale factor. 0 = auto (1/sqrt(headDim))" }
        val returnWeights = Arg(BOOL, "returnWeights") { defaultValue = false; description = "Whether to return attention weights" }

        Output(NUMERIC, "output") { description = "Attention output. Same shape as query" }

        Signature(q, k, v, windowSize, numHeads)
        Signature(q, k, v, rpb, mask, windowSize, numHeads, shiftSize, scale, returnWeights)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Windowed Attention - Local/Sliding Window Attention.

             Implements windowed attention mechanisms used in efficient transformers like
             Longformer, BigBird, Swin Transformer, and SAM (Segment Anything Model).

             Supports both:
             - 1D windowed attention: for sequences [batch, seqLen, heads, dim]
             - 2D windowed attention: for images [batch, height, width, heads, dim]

             Shifted window attention (shiftSize &gt; 0) enables cross-window connections
             as used in Swin Transformer.

             Benefits:
             - O(N * windowSize) complexity instead of O(N^2)
             - Efficient for long sequences and high-resolution images
             - Supports relative position bias for position-aware attention
            """.trimIndent()
        }
    }

    Op("relativePositionBias") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val biasTable = Input(NUMERIC, "biasTable") { description = "Learned bias table. Shape: [numRelativePositions, numHeads] for learned mode, or the sequence length for ALiBi mode (a rank-0 scalar's value is the sequence length; a tensor of rank 1 or more contributes its first extent)" }
        val relPosIndex = Input(NUMERIC, "relativePositionIndex") { description = "Optional precomputed relative position index. Shape: [windowSize^2, windowSize^2]"; defaultValue = null }

        val numHeads = Arg(INT, "numHeads") { description = "Number of attention heads" }
        val windowSize = Arg(INT, "windowSize") { defaultValue = 0; description = "Window size for 2D position encoding (used if generating index)" }
        val useAlibi = Arg(BOOL, "useAlibi") { defaultValue = false; description = "Use ALiBi (Attention with Linear Biases) instead of learned bias" }

        Output(NUMERIC, "output") { description = "Position bias. Shape: [numHeads, windowSize^2, windowSize^2] or [numHeads, seqLen, seqLen]" }

        Signature(biasTable, numHeads, windowSize)
        Signature(biasTable, relPosIndex, numHeads, windowSize)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Relative Position Bias - Compute relative position bias for attention.

             Supports two modes:
             1. Learned bias (Swin/SAM style): Looks up bias values from a learned table
                based on relative positions between query and key positions.

             2. ALiBi (Attention with Linear Biases): Computes linear position-based bias
                without learned parameters. More efficient for very long sequences.

             For learned bias mode:
             - biasTable shape: [(2*windowSize-1)^2, numHeads] for 2D
             - Output is gathered based on relative position indices

             For ALiBi mode:
             - the first input is the sequence length: a rank-0 scalar's VALUE is the sequence length
               (the output shape depends on that value); a tensor of rank 1 or more contributes its
               first extent
             - Computes m_h * (j - i) where m_h = 2^(-8*h/H)

             Reference: "Swin Transformer" (Liu et al., 2021)
                        "Train Short, Test Long" (Press et al., 2021) for ALiBi
            """.trimIndent()
        }
    }

    Op("mixtureOfExperts") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val input = Input(NUMERIC, "input") { description = "Input embeddings. Shape: [batch, seqLen, hiddenSize]" }
        val routerWeights = Input(NUMERIC, "routerWeights") { description = "Router projection weights. Shape: [hiddenSize, numExperts]" }
        val expertWeights = Input(NUMERIC, "expertWeights") { description = "Expert weight matrices. Shape: [numExperts, hiddenSize, expertHiddenSize]; expertHiddenSize must equal hiddenSize (each expert's result is added into the hiddenSize-wide output element for element)" }
        val expertBias = Input(NUMERIC, "expertBias") { description = "Optional expert biases. Shape: [numExperts, expertHiddenSize]"; defaultValue = null }

        val numExperts = Arg(INT, "numExperts") { description = "Total number of experts" }
        val topK = Arg(INT, "topK") { defaultValue = 2; description = "Number of experts to route to per token" }
        val normalizeProbs = Arg(BOOL, "normalizeProbs") { defaultValue = false; description = "Whether to normalize router probabilities for selected experts. Default false is the gradient-safe choice (normalizing amplifies gradients by ~numExperts/topK)." }
        val capacityFactor = Arg(FLOATING_POINT, "capacityFactor") { defaultValue = 0.0; description = "Per-expert capacity factor. A value &lt;= 0 (the default) is unlimited: every token applies every expert the router selected for it. A positive value bounds each expert to ceil(capacityFactor * tokens * topK / numExperts) tokens, tokens = batch * seqLen: the lowest token indices keep their slots and an assignment past its expert's capacity contributes nothing for that token and expert" }

        Output(NUMERIC, "output") { description = "Combined expert outputs. Shape: [batch, seqLen, hiddenSize]" }
        Output(NUMERIC, "routerProbs") { description = "Router probabilities: the softmax of the router logits over every expert, before the top-k selection, any renormalization and any capacity drop. Shape: [batch, seqLen, numExperts]" }
        Output(NUMERIC, "expertIndices") { description = "Selected expert indices (INT64), descending by router probability, the lower expert index first among equal probabilities; an assignment dropped by the capacity is still listed. Shape: [batch, seqLen, topK]" }

        Signature(input, routerWeights, expertWeights, numExperts, topK)
        Signature(input, routerWeights, expertWeights, expertBias, numExperts, topK, normalizeProbs, capacityFactor)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Mixture of Experts (MoE) Layer.

             Implements sparse MoE routing where each token is processed by only the top-k
             selected experts out of a larger pool. This enables scaling model capacity
             without proportionally increasing computation.

             Used in large language models like:
             - DeepSeek (DeepSeekMoE)
             - Mixtral (Mistral AI)
             - Switch Transformer (Google)
             - GShard (Google)

             The router computes expert selection probabilities:
             router_probs = softmax(input @ routerWeights)

             Top-k experts are selected and their outputs are weighted by normalized probs:
             output = sum(normalized_prob[i] * expert[i](input) for i in top_k)

             Capacity: with a positive capacityFactor each expert takes at most
             ceil(capacityFactor * tokens * topK / numExperts) tokens (tokens = batch * seqLen).
             Tokens are visited in ascending flat order and an expert keeps the first tokens that
             selected it; a dropped assignment contributes nothing (its score is neither redistributed
             nor renormalized), so a token that lost every expert outputs zeros. The default is
             unlimited.

             The router logits, the softmax, the top-k scores, each expert's dot products and the
             weighted sum accumulate in the accumulator type (double for DOUBLE, float otherwise) and
             are rounded to the input's type once, when stored. The native op also accepts a
             returnRouterLogits boolean argument that appends the router logits as a fourth output;
             this signature does not expose it.

             Benefits:
             - Scales model capacity with sublinear compute increase
             - Enables very large models with efficient inference
             - Supports expert parallelism across devices
            """.trimIndent()
        }
    }

    Op("moeSharedExperts") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "MoeSharedExperts"
        val input = Input(NUMERIC, "input") { description = "Input embeddings. Shape: [batch, seqLen, hiddenSize]" }
        val routerWeights = Input(NUMERIC, "routerWeights") { description = "Router projection weights. Shape: [hiddenSize, numRoutedExperts]" }
        val routedExpertWeights = Input(NUMERIC, "routedExpertWeights") { description = "Routed expert weight matrices. Shape: [numRoutedExperts, hiddenSize, expertHidden]" }
        val sharedGateProj = Input(NUMERIC, "sharedGateProj") { description = "Shared expert gate projection. Shape: [hiddenSize, sharedIntermediateSize]" }
        val sharedUpProj = Input(NUMERIC, "sharedUpProj") { description = "Shared expert up projection. Shape: [hiddenSize, sharedIntermediateSize]" }
        val sharedDownProj = Input(NUMERIC, "sharedDownProj") { description = "Shared expert down projection. Shape: [sharedIntermediateSize, hiddenSize]" }
        val routedExpertBias = Input(NUMERIC, "routedExpertBias") { description = "Optional routed expert biases"; defaultValue = null }

        val numRoutedExperts = Arg(INT, "numRoutedExperts") { description = "Number of routed experts" }
        val topK = Arg(INT, "topK") { defaultValue = 2; description = "Number of experts to route to per token" }
        val normalizeProbs = Arg(BOOL, "normalizeProbs") { defaultValue = false; description = "Whether to normalize router probabilities for selected experts. Default false is the gradient-safe choice (normalizing amplifies gradients by ~numRoutedExperts/topK)." }
        val capacityFactor = Arg(FLOATING_POINT, "capacityFactor") { defaultValue = 0.0; description = "Per-expert capacity factor. A value &lt;= 0 (the default) is unlimited: every token applies every routed expert the router selected for it. A positive value bounds each routed expert to ceil(capacityFactor * tokens * topK / numRoutedExperts) tokens, tokens = batch * seqLen: the lowest token indices keep their slots and an assignment past its expert's capacity contributes nothing for that token and expert. The shared expert is never limited" }

        Output(NUMERIC, "output") { description = "Combined shared + routed expert outputs. Shape: [batch, seqLen, hiddenSize]" }
        Output(NUMERIC, "routerProbs") { description = "Router probabilities: the softmax over every routed expert, before the selection, the renormalization and any capacity drop. Shape: [batch, seqLen, numRoutedExperts]" }
        Output(NUMERIC, "expertIndices") { description = "Selected expert indices (INT64), descending by router probability, the lower expert index first among equal probabilities; an assignment dropped by the capacity is still listed. Shape: [batch, seqLen, topK]" }

        Signature(input, routerWeights, routedExpertWeights, sharedGateProj, sharedUpProj, sharedDownProj, numRoutedExperts, topK)
        Signature(input, routerWeights, routedExpertWeights, sharedGateProj, sharedUpProj, sharedDownProj, routedExpertBias, numRoutedExperts, topK, normalizeProbs, capacityFactor)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Mixture of Experts with Shared Experts (IBM Granite 4.0 pattern).

             Extends MoE with an always-on shared expert pathway. The shared expert
             processes every token unconditionally using SwiGLU activation, while
             routed experts are selected via top-K gating.

             output = shared_expert(input) + weighted_sum(routed_experts(input))

             where shared_expert uses SwiGLU:
             shared_out = down_proj(silu(gate_proj(x)) * up_proj(x))

             Capacity: with a positive capacityFactor each routed expert takes at most
             ceil(capacityFactor * tokens * topK / numRoutedExperts) tokens (tokens = batch * seqLen).
             Tokens are visited in ascending flat order and an expert keeps the first tokens that
             selected it; a dropped assignment contributes nothing (its score is neither redistributed
             nor renormalized) and the shared expert is never limited. The default is unlimited.

             Used in:
             - IBM Granite 4.0 (granitemoeshared architecture)
             - DeepSeek V2/V3 (shared expert variant)
            """.trimIndent()
        }
    }

    Op("ctcGreedyDecoder") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "CTCGreedyDecoder"
        val logits = Input(NUMERIC, "logits") { description = "Log probabilities from CTC output. Shape: [batch, timeSteps, numClasses]" }
        val sequenceLength = Input(NUMERIC, "sequenceLength") { description = "Optional actual sequence lengths. Shape: [batch]"; defaultValue = null }

        val mergeRepeated = Arg(BOOL, "mergeRepeated") { defaultValue = true; description = "Whether to merge repeated characters in output" }
        val blankIndex = Arg(INT, "blankIndex") { defaultValue = 0; description = "Index of the blank label in the vocabulary" }

        Output(NUMERIC, "decoded") { description = "Decoded sequences. Shape: [batch, timeSteps] (padded with blank)" }
        Output(NUMERIC, "logProbability") { description = "Log probability of decoded sequences. Shape: [batch]" }

        Signature(logits, mergeRepeated, blankIndex)
        Signature(logits, sequenceLength, mergeRepeated, blankIndex)

        Doc(Language.ANY, DocScope.ALL) {
            """
             CTC Greedy Decoder - Connectionist Temporal Classification decoding.

             Performs greedy (best path) decoding on CTC output. Used in:
             - OCR (Optical Character Recognition) - PaddleOCR, CRNN
             - Speech recognition - DeepSpeech, Wav2Vec
             - Handwriting recognition

             Algorithm:
             1. At each timestep, select the class with highest probability
             2. Optionally merge consecutive repeated characters
             3. Remove blank labels from the output

             For example, with mergeRepeated=true and blankIndex=0:
             Input:  [0, 1, 1, 0, 2, 2, 2, 0] (0=blank, 1='a', 2='b')
             Output: [1, 2] -&gt; "ab"

             Note: This is greedy decoding. For better accuracy with language models,
             use beam search decoding instead.
            """.trimIndent()
        }
    }

    Op("emaUpdate") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "EmaUpdate"
        Input(NUMERIC, "model") { description = "Current model parameters (student)" }
        Input(NUMERIC, "shadow") { description = "EMA shadow parameters (teacher)" }
        Arg(NUMERIC, "decay") { description = "EMA decay factor (typically 0.996-0.9999)"; defaultValue = 0.999 }
        Output(NUMERIC, "output") { description = "Updated shadow parameters" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Exponential Moving Average parameter update for DINOv2 teacher networks.
             Computes: output = decay * shadow + (1 - decay) * model
             Used in self-supervised learning to maintain a slowly-updated teacher model.
            """.trimIndent()
        }
    }

    Op("centerAndSharpen") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "CenterAndSharpen"
        Input(NUMERIC, "input") { description = "Teacher output logits [batch, features]" }
        Input(NUMERIC, "center") { description = "Running center vector [features]" }
        Arg(NUMERIC, "temperature") { description = "Sharpening temperature (typically 0.04-0.07)"; defaultValue = 0.07 }
        Output(NUMERIC, "output") { description = "Sharpened probabilities [batch, features]" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             DINOv2 centering and sharpening operation.
             Prevents mode collapse in self-supervised learning by centering the teacher output
             and applying temperature-based sharpening:
               output = softmax((input - center) / temperature)
            """.trimIndent()
        }
    }

    Op("twoWayCrossAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "TwoWayCrossAttention"
        Input(NUMERIC, "tokenQuery") { description = "Token queries [batch, tokenSeqLen, embedDim]" }
        Input(NUMERIC, "tokenKey") { description = "Token keys [batch, tokenSeqLen, embedDim]" }
        Input(NUMERIC, "tokenValue") { description = "Token values [batch, tokenSeqLen, embedDim]" }
        Input(NUMERIC, "imageQuery") { description = "Image queries [batch, imageSeqLen, embedDim]" }
        Input(NUMERIC, "imageKey") { description = "Image keys [batch, imageSeqLen, embedDim]" }
        Input(NUMERIC, "imageValue") { description = "Image values [batch, imageSeqLen, embedDim]" }
        Arg(NUMERIC, "scale") { description = "Attention scale factor (default: 1/sqrt(embedDim))"; defaultValue = 0.0 }
        Output(NUMERIC, "tokenOutput") { description = "Attended token embeddings [batch, tokenSeqLen, embedDim]" }
        Output(NUMERIC, "imageOutput") { description = "Attended image embeddings [batch, imageSeqLen, embedDim]" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             SAM-style Two-Way Cross Attention.
             Bidirectional cross-attention where tokens attend to image features and
             image features attend to tokens simultaneously:
               tokenOutput = softmax(tokenQ @ imageK^T * scale) @ imageV
               imageOutput = softmax(imageQ @ tokenK^T * scale) @ tokenV
            """.trimIndent()
        }
    }

    Op("tokenSample") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "TokenSample"
        val logits = Input(NUMERIC, "logits") { description = "Logits tensor. Shape: [vocabSize], [batch, vocabSize], or [batch, seqLen, vocabSize]. For rank-3, samples from the last sequence position." }
        val temperature = Arg(FLOATING_POINT, "temperature") { defaultValue = 0.0; description = "Temperature for sampling. 0 = greedy (argmax)" }
        val topK = Arg(INT, "topK") { defaultValue = 0; description = "Top-K filtering: keep only top K logits. 0 = disabled" }
        val topP = Arg(FLOATING_POINT, "topP") { defaultValue = 0.0; description = "Top-P (nucleus) filtering threshold. 0 = disabled" }
        val seed = Arg(LONG, "seed") { defaultValue = 0; description = "Random seed for sampling. A positive seed fixes the draw; otherwise it comes from the generator of the execution context and advances it" }

        Output(LONG, "output") { description = "Sampled token indices. Shape: [batch] or scalar" }

        Signature(logits)
        Signature(logits, temperature, topK, topP, seed)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Token sampling for LLM inference.

             Full sampling pipeline in a single native GPU call:
               temperature scaling -&gt; top-K filtering -&gt; softmax -&gt; top-P filtering -&gt; sample/argmax

             For greedy decoding (temperature=0 or no top-k/top-p), performs GPU-side argmax
             with shared-memory reduction — avoids transferring the full logits tensor to host.

             Supports rank 1 [vocabSize], rank 2 [batch, vocabSize], and rank 3
             [batch, seqLen, vocabSize] inputs. For rank 3, the last sequence position
             is automatically extracted for sampling.
            """.trimIndent()
        }
    }

    Op("tokenSampleProbabilities") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "TokenSampleProbabilities"
        val logits = Input(NUMERIC, "logits") { description = "Logits tensor. Shape: [vocabSize], [batch, vocabSize], or [batch, seqLen, vocabSize]. For rank 3, the rows are the last sequence position." }
        val tokenMask = Input(INT, "tokenMask") { description = "Optional packed INT32 allow-bitmask: a column whose bit is clear weighs exactly 0. [ceil(vocabSize/32)] shared by every row, or [rows, ceil(vocabSize/32)]."; defaultValue = null }
        val temperature = Arg(FLOATING_POINT, "temperature") { defaultValue = 0.0; description = "Temperature for the distribution. 0 = greedy one-hot of the argmax" }
        val topK = Arg(INT, "topK") { defaultValue = 0; description = "Top-K filtering: keep only the top K weights (ties kept). 0 = disabled" }
        val topP = Arg(FLOATING_POINT, "topP") { defaultValue = 0.0; description = "Top-P (nucleus) filtering threshold (ties kept). 0 = disabled" }

        Output(NUMERIC, "probabilities") { description = "The kept weights renormalized over the kept tokens, FLOAT32 [rows, vocabSize] C order. A row that keeps nothing stores all zeros." }

        Signature(logits, temperature, topK, topP)
        Signature(logits, tokenMask, temperature, topK, topP)

        Doc(Language.ANY, DocScope.ALL) {
            """
             The processed probability rows of the token_sample pipeline (ADR-0188):
             temperature scaling -&gt; top-K with ties kept -&gt; softmax -&gt; top-P with ties kept,
             stored per row as the kept weights renormalized over the kept tokens. A masked
             column weighs exactly 0. Sampling a token by inverse CDF over this row with a
             uniform in [0,1) is exactly what token_sample's draw does, which is why
             speculativeVerify's target rows and a stochastic drafter's rows are these rows.
            """.trimIndent()
        }
    }

    Op("probabilityRowSample") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "ProbabilityRowSample"
        val probabilities = Input(NUMERIC, "probabilities") { description = "C-ordered floating probability weights, rows * vocab elements of any rank. Non-negative; a zero weight is never drawn." }
        val rootSeed = Arg(LONG, "rootSeed") { description = "The resolved step root of the decode sampler's Philox stream (positive)." }
        val firstRow = Arg(LONG, "firstRow") { description = "The stream row of element 0 (0 = the scalar sampler's own row; 1..K+1 = verification; 64+slot = drafts)." }

        Output(LONG, "tokens") { description = "Drawn token per row, INT64 [rows] (0 when a row has no positive weight)." }

        Signature(probabilities, rootSeed, firstRow)

        Doc(Language.ANY, DocScope.ALL) {
            """
             One token per probability row by the index-order inverse CDF (ADR-0188): the first
             index, in vocabulary order, whose running mass of strictly positive weights reaches
             u * totalMass — the draw token_sample makes. The uniforms are the decode sampler's
             own Philox stream rows firstRow + i, drawn inside the op from the root seed.
            """.trimIndent()
        }
    }

    Op("speculativeVerify") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SpeculativeVerify"
        val targetProbs = Input(NUMERIC, "targetProbs") { description = "The processed target distributions [1, K+1, vocab] (FLOAT; row r judges draft r, row K is the bonus row)." }
        val draftProbs = Input(NUMERIC, "draftProbs") { description = "Optional draft distributions [1, K, vocab] of the same dtype; absent when the drafts are deterministic proposals (point masses)."; defaultValue = null }
        val draftTokenIds = Input(LONG, "draftTokenIds") { description = "The drafts [K] of any integer type (INT64 / UINT64 included); the first negative id ends the proposal early, an unsigned id {@code >= 2^63} saturates beyond every vocab and is rejected." }
        val rootSeed = Arg(LONG, "rootSeed") { description = "The resolved step root of the decode sampler's Philox stream (positive)." }
        val rowBase = Arg(LONG, "rowBase") { defaultValue = 1; description = "The accept-test stream row (default 1: rows base + r for the K+1 tests, base + K for the single draw)." }

        Output(LONG, "tokens") { description = "INT64 [1, K+1]: accepted drafts at [0, accepted), the residual / bonus token at index accepted, -1 after that." }
        Output(LONG, "accepted") { description = "INT64 [1]: the number of accepted DRAFT tokens (excludes the residual / bonus token)." }

        Signature(targetProbs, draftTokenIds, rootSeed, rowBase)
        Signature(targetProbs, draftProbs, draftTokenIds, rootSeed, rowBase)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Sampled speculative verification (ADR-0188): accept draft r iff
             u_r &lt; min(1, p_r(d_r) / q_r(d_r)); the first rejection ends the window; the emitted
             token is the index-order draw over the normalized residual max(0, p_a - q_a) of the
             rejected row, or over p_K when every draft was accepted. The committed sequence is
             distributed exactly as K+1 non-speculative samples from p, for any drafter. The
             uniforms are the decode sampler's Philox rows base + r / base + K, drawn inside the
             op from the root seed.
            """.trimIndent()
        }
    }

    Op("typicalPFilter") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "TypicalPFilter"
        val logits = Input(NUMERIC, "logits") { description = "Logits tensor. Shape: [vocabSize] or [batch, vocabSize]" }
        val typicalP = Arg(FLOATING_POINT, "typicalP") { defaultValue = 1.0; description = "Cumulative mass of the most-typical tokens to keep. 1.0 = off (no-op)" }
        Output(NUMERIC, "output") { description = "Filtered logits (masked positions set to -inf). Same shape and type as input." }
        Signature(logits, typicalP)
        Doc(Language.ANY, DocScope.ALL) {
            """
             Typical-p (entropy-deviation) logit filter.

             Masks tokens whose information content -log(p) deviates most from the distribution
             entropy H, keeping the most typical tokens (smallest |-log(p) - H|) until their
             cumulative probability mass reaches typicalP. Masked positions are set to -inf.
            """.trimIndent()
        }
    }

    Op("xtcFilter") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "XtcFilter"
        val logits = Input(NUMERIC, "logits") { description = "Logits tensor. Shape: [vocabSize] or [batch, vocabSize]" }
        val xtcProbability = Arg(FLOATING_POINT, "xtcProbability") { defaultValue = 0.0; description = "Probability of applying XTC. 0.0 = off" }
        val xtcThreshold = Arg(FLOATING_POINT, "xtcThreshold") { defaultValue = 0.1; description = "Per-token probability threshold to qualify for exclusion. Must be &lt; 0.5" }
        val seed = Arg(LONG, "seed") { defaultValue = 0; description = "Random seed for the stochastic apply/skip draw. A positive seed fixes the draw; otherwise it comes from the generator of the execution context and advances it" }
        Output(NUMERIC, "output") { description = "Filtered logits (masked positions set to -inf). Same shape and type as input." }
        Signature(logits, xtcProbability, xtcThreshold, seed)
        Doc(Language.ANY, DocScope.ALL) {
            """
             Exclude Top Choices (XTC) logit filter.

             With probability xtcProbability: among tokens whose softmax probability &gt;= xtcThreshold,
             if at least two qualify, mask all EXCEPT the lowest-probability one — encouraging
             diversity. Otherwise the logits are unchanged. Stochastic; a positive seed fixes the draw.
            """.trimIndent()
        }
    }

    Op("kvScatter") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "KvScatter"
        val present = Input(NUMERIC, "present") { description = "Present KV tensor from decoder output. Shape: [batch, heads, seqLen, dim]" }
        val staticBuf = Input(NUMERIC, "staticBuffer") { description = "Static KV cache buffer. Shape: [batch, heads, maxKvLen, dim]. Updated in-place." }

        val cachePos = Arg(LONG, "cachePos") { description = "Position in static buffer to write the new entry" }
        val numPairs = Arg(INT, "numPairs") { defaultValue = 1; description = "Number of present/static KV pairs. When &gt; 1, inputs are [present_0..N-1, static_0..N-1]" }

        Output(NUMERIC, "output") { description = "The updated static buffer: same shape and type as staticBuffer (in-place)" }

        Signature(present, staticBuf, cachePos)
        Signature(present, staticBuf, cachePos, numPairs)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Batch KV cache scatter update for LLM autoregressive decoding.

             Copies a single time-step slice from each present KV tensor into the
             corresponding static KV buffer at a given cache position. Replaces N
             individual Java view+assign calls with a single native kernel launch.

             The present tensor has shape [batch, heads, seqLen, dim] where the new
             token's KV entry is at the last sequence position. This entry is extracted
             and written into the static buffer at cachePos.

             For multiple pairs, inputs are ordered as:
             [present_0, ..., present_{N-1}, static_0, ..., static_{N-1}]
            """.trimIndent()
        }
    }

    Alias(Math(), "tanh")

    Op("fusedElementwiseChain") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedElementwiseChain"

        Input(NUMERIC, "input") { description = "Primary input array" }
        Input(NUMERIC, "secondaryInputs") {
            count = AtLeast(0)
            description = "Optional secondary input arrays for binary ops (add, sub, mul, div, leaky_relu, relu6)"
        }
        Arg(INT, "opCodes") {
            count = AtLeast(1)
            description = "Op codes: 0=add, 1=sub, 2=mul, 3=div, 10=relu, 11=sigmoid, 12=tanh, 13=gelu, 14=exp, 15=log, 16=abs, 17=neg, 18=square, 19=sqrt, 20=swish, 21=silu, 22=mish, 30=clip, 31=leaky_relu (secondary=alpha), 42=relu6 (secondary=threshold, binary, not unary)"
        }

        Output(NUMERIC, "output"){ description = "Result of applying the fused element-wise chain" }

        Doc(Language.ANY, DocScope.ALL){
            """
                Executes a fused chain of element-wise operations in a single kernel pass.
                Intermediate values stay in registers instead of global memory. Replaces N separate kernel launches with 1.
            """.trimIndent()
        }
    }

    Op("rope") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "RoPE"
        Input(NUMERIC, "input") { description = "Input tensor [batch, seq_len, num_heads, head_dim]" }
        Arg(INT, "mode") { description = "RoPE mode (default 0)" }
        Arg(INT, "nPast") { description = "Number of past tokens (default 0)" }
        Arg(INT, "nDims") { description = "Dimension subset for rotation (default last dim)" }
        Arg(FLOATING_POINT, "freqBase") { description = "Frequency base (default 10000.0)" }
        Arg(FLOATING_POINT, "freqScale") { description = "Frequency scale (default 1.0)" }
        Output(NUMERIC, "output") { description = "Output with rotary position embeddings applied" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Applies Rotary Position Embedding (RoPE) to the input tensor.
                Encodes position information by rotating pairs of dimensions in the input.
            """.trimIndent()
        }
    }

    Op("silu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SiLU"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Output(NUMERIC, "output") { description = "SiLU(x) = x * sigmoid(x)" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                SiLU (Sigmoid Linear Unit) activation function, also known as Swish.
                Computes f(x) = x * sigmoid(x).
            """.trimIndent()
        }
    }

    Op("applyAlibi") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "ApplyAlibi"
        Input(NUMERIC, "scores") { description = "Attention scores [batch, num_heads, seq_len, kv_len]" }
        Arg(INT, "numHeads") { description = "Number of attention heads" }
        Output(NUMERIC, "output") { description = "Scores with ALiBi position bias applied" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Applies Attention with Linear Biases (ALiBi) position encoding to attention scores.
            """.trimIndent()
        }
    }

    Op("quantizedMatmul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "QuantizedMatmul"
        Input(NUMERIC, "a") { description = "First matrix" }
        Input(NUMERIC, "b") { description = "Second matrix" }
        Output(NUMERIC, "output") { description = "Matrix product" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Quantized matrix multiplication. Supports mixed precision (float/int) inputs.
            """.trimIndent()
        }
    }

    Op("loraMatMul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "LoraMatMul"
        Input(NUMERIC, "input") { description = "Input [batch, in_features]" }
        Input(NUMERIC, "weight") { description = "Base weight [out_features, in_features]" }
        Input(NUMERIC, "loraA") { description = "LoRA down-projection [r, in_features]" }
        Input(NUMERIC, "loraB") { description = "LoRA up-projection [out_features, r]" }
        Arg(FLOATING_POINT, "scaling") { description = "LoRA scaling factor (default 1.0)" }
        Arg(BOOL, "transposeWeight") { description = "Whether to transpose weight (default true)" }
        Output(NUMERIC, "output") { description = "Result: input @ weight^T + scaling * input @ loraA^T @ loraB^T" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Low-Rank Adaptation (LoRA) fused matrix multiplication.
                Computes base weight matmul + low-rank adapter in a single operation.
            """.trimIndent()
        }
    }

    Op("doraMatMul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "DoraMatMul"
        Input(NUMERIC, "input") { description = "Input [batch, in_features]" }
        Input(NUMERIC, "weight") { description = "Base weight [out_features, in_features]" }
        Input(NUMERIC, "loraA") { description = "LoRA down-projection [r, in_features]" }
        Input(NUMERIC, "loraB") { description = "LoRA up-projection [out_features, r]" }
        Input(NUMERIC, "magnitude") { description = "Per-output magnitude [out_features]" }
        Arg(FLOATING_POINT, "scaling") { description = "LoRA scaling factor (default 1.0)" }
        Output(NUMERIC, "output") { description = "DoRA result with weight-decomposed adaptation" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Weight-Decomposed Low-Rank Adaptation (DoRA) fused matrix multiplication.
                Decomposes weight into magnitude and direction, applies LoRA to direction only.
            """.trimIndent()
        }
    }

    Op("lohaMatMul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "LohaMatMul"
        Input(NUMERIC, "input") { description = "Input [batch, in_features]" }
        Input(NUMERIC, "weight") { description = "Base weight [out_features, in_features]" }
        Input(NUMERIC, "lohaA1") { description = "First Hadamard factor A [dim, in_features]" }
        Input(NUMERIC, "lohaB1") { description = "First Hadamard factor B [out_features, dim]" }
        Input(NUMERIC, "lohaA2") { description = "Second Hadamard factor A [dim, in_features]" }
        Input(NUMERIC, "lohaB2") { description = "Second Hadamard factor B [out_features, dim]" }
        Arg(FLOATING_POINT, "scaling") { description = "Scaling factor (default 1.0)" }
        Arg(BOOL, "transposeWeight") { description = "Whether to transpose weight (default true)" }
        Output(NUMERIC, "output") { description = "LoHa result" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Low-Rank Hadamard Product (LoHa) fused matrix multiplication.
                Uses Hadamard product of two low-rank matrices as the adapter.
            """.trimIndent()
        }
    }

    Op("lokrMatMul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "LokrMatMul"
        Input(NUMERIC, "input") { description = "Input [batch, in_features]" }
        Input(NUMERIC, "weight") { description = "Base weight [out_features, in_features]" }
        Input(NUMERIC, "lokrC") { description = "Kronecker factor C [f1, f2]" }
        Input(NUMERIC, "lokrA") { description = "Kronecker factor A [dim, d2]" }
        Input(NUMERIC, "lokrB") { description = "Kronecker factor B [d1, dim]" }
        Arg(INT, "factor1") { description = "First Kronecker factor dimension" }
        Arg(INT, "factor2") { description = "Second Kronecker factor dimension" }
        Arg(FLOATING_POINT, "scaling") { description = "Scaling factor (default 1.0)" }
        Arg(BOOL, "transposeWeight") { description = "Whether to transpose weight (default true)" }
        Output(NUMERIC, "output") { description = "LoKr result" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Low-Rank Kronecker Product (LoKr) fused matrix multiplication.
                Uses Kronecker product of matrices as the adapter.
            """.trimIndent()
        }
    }

    Op("multiLoraMatmul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "MultiLoraMatmul"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Input(NUMERIC, "baseWeight") { description = "Base weight matrix" }
        Input(NUMERIC, "loraAWeights") { description = "Stacked LoRA A weights" }
        Input(NUMERIC, "loraBWeights") { description = "Stacked LoRA B weights" }
        Input(NUMERIC, "adapterIds") { description = "Adapter selection indices" }
        Arg(FLOATING_POINT, "scaling") { description = "LoRA scaling factor" }
        Output(NUMERIC, "output") { description = "Result with per-sample adapter selection" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Multi-adapter LoRA matrix multiplication. Selects different LoRA adapters per batch element.
            """.trimIndent()
        }
    }

    Op("ggmlQMatMul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "GgmlQMatMul"
        Input(NUMERIC, "activations") { description = "Activations [M, K] or [B, S, K] (FLOAT32, HALF, BFLOAT16 or DOUBLE)" }
        Input(NUMERIC, "packedWeights") { description = "Packed GGML quantized weight bytes (INT8, rank 1) for a logical [N, K] weight" }
        Arg(INT, "quantType") { description = "GGML quantization type: 4=Q8_0, 8=Q4_K, 10=Q6_K" }
        Arg(LONG, "n") { description = "Number of weight rows (output columns)" }
        Arg(LONG, "k") { description = "Inner dimension (must be divisible by the quant block size)" }
        Arg(INT, "outputDtype") { description = "Output dtype: 0=FLOAT32, 1=HALF, 2=BFLOAT16, 3=DOUBLE" }
        Output(NUMERIC, "output") { description = "out = activations @ dequant(weight)^T, [M, N] or [B, S, N]" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Runtime quantized matmul against GGML-packed weights: dequantizes the packed
                weight on the fly (fp32 accumulation) without materializing a dense weight.
            """.trimIndent()
        }
    }

    Op("ggmlQMatMulLora") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "GgmlQMatMulLora"
        Input(NUMERIC, "activations") { description = "Activations [M, K] or [B, S, K] (FLOAT32, HALF, BFLOAT16 or DOUBLE); the LoRA delta is stored in this dtype" }
        Input(NUMERIC, "packedWeights") { description = "Packed GGML quantized weight bytes (INT8) for a logical [N, K] weight" }
        Input(NUMERIC, "loraA") { description = "LoRA down-projection [rank, K]" }
        Input(NUMERIC, "loraB") { description = "LoRA up-projection [N, rank]" }
        Arg(FLOATING_POINT, "scaling") { description = "LoRA scaling factor" }
        Arg(INT, "quantType") { description = "GGML quantization type: 4=Q8_0, 8=Q4_K, 10=Q6_K" }
        Arg(LONG, "n") { description = "Number of weight rows (output columns)" }
        Arg(LONG, "k") { description = "Inner dimension" }
        Arg(INT, "outputDtype") { description = "Output dtype: 0=FLOAT32, 1=HALF, 2=BFLOAT16, 3=DOUBLE" }
        Output(NUMERIC, "output") { description = "ggml_qmatmul(activations, weight) + scaling * (activations @ loraA^T) @ loraB^T" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused QLoRA op: runtime quantized base matmul (frozen GGML-packed weight) plus a
                trainable low-rank LoRA residual, computed in a single op.
            """.trimIndent()
        }
    }

    Op("kvCacheQuantize") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "KVCacheQuantize"
        Input(NUMERIC, "input") { description = "Key or value tensor to quantize" }
        Arg(INT, "quantType") { description = "Quantization type" }
        Arg(BOOL, "inlineScale") { description = "Row-inline layout: each output row holds its code bytes (rowLen for INT8/FP8, the compact ceil(rowLen / 2) packed bytes for INT4) followed by its float32 scale" }
        Output(NUMERIC, "output") { description = "Quantized tensor" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Quantizes KV cache tensors for memory-efficient inference. The quantized tensor is the input shape
                with the last dimension replaced by the row's code bytes (rowLen for INT8/FP8, ceil(rowLen / 2) for
                INT4), plus 4 for the float32 scale when inlineScale is set.
            """.trimIndent()
        }
    }

    Op("kvCacheDequantize") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "KVCacheDequantize"
        val input = Input(NUMERIC, "input") { description = "Quantized key or value tensor, rows of the format's code bytes (rowLen for INT8/FP8, the compact ceil(rowLen / 2) packed bytes for INT4)" }
        val scale = Input(NUMERIC, "scale") { description = "Quantization scales, one per row" }
        val quantType = Arg(INT, "quantType") { description = "Quantization type (0 = INT8, 1 = FP8_E4M3, 2 = FP8_E5M2, 3 = INT4)" }
        val rowLen = Arg(LONG, "rowLen") { defaultValue = 0; description = "Elements per output row. Required (greater than 0) for INT4, whose ceil(rowLen / 2) packed bytes hold both 2k - 1 and 2k elements; 0 means the quantized row width, which INT8/FP8 rows state (one code per element)" }
        Output(NUMERIC, "output") { description = "Dequantized tensor [..., rowLen]" }
        // INT8/FP8: the output row length is the quantized row width; INT4 has to name it
        Signature(input, scale, quantType)
        Signature(input, scale, quantType, rowLen)
        Doc(Language.ANY, DocScope.ALL) {
            """
                Dequantizes quantized KV cache tensors back to floating point.
            """.trimIndent()
        }
    }

    Op("fusedRmsNormSwiglu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedRmsNormSwiGLU"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Input(NUMERIC, "gamma") { description = "RMS norm scale" }
        Input(NUMERIC, "wGate") { description = "Gate projection weight" }
        Input(NUMERIC, "wUp") { description = "Up projection weight" }
        Arg(FLOATING_POINT, "epsilon") { description = "Epsilon for numerical stability" }
        Output(NUMERIC, "output") { description = "Result of fused RMSNorm + SwiGLU" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused RMSNorm + SwiGLU activation. Combines normalization and gated activation
                into a single kernel for better memory efficiency.
            """.trimIndent()
        }
    }

    Op("fusedRoPE") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedRoPE"
        val ropeInput = Input(NUMERIC, "input") { description = "Input tensor [batch, seq_len, num_heads, head_dim]" }
        val ropeCache = Input(NUMERIC, "ropeCache") { description = "Precomputed RoPE cache (cos/sin)"; defaultValue = null }
        val positionOffset = Input(NUMERIC, "positionOffset") { description = "Scalar INT64 tensor with dynamic position offset for KV cache decode"; defaultValue = null }
        val startPosition = Arg(INT, "startPosition") { description = "Start position for RoPE application"; defaultValue = 0 }
        val ropeType = Arg(INT, "ropeType") { description = "RoPE variant: 0=standard (LLaMA), 1=NeoX, 2=GPT-J"; defaultValue = 0 }
        val freqBase = Arg(FLOATING_POINT, "freqBase") { description = "Base frequency for RoPE computation"; defaultValue = 10000.0 }
        val freqScale = Arg(FLOATING_POINT, "freqScale") { description = "Frequency scale factor"; defaultValue = 1.0 }
        val rotaryDims = Arg(INT, "rotaryDims") { description = "Number of dimensions to rotate (0 = all head dims)"; defaultValue = 0 }
        Output(NUMERIC, "output") { description = "Input with RoPE applied" }

        // Precomputed cache path (original): input + ropeCache + startPosition
        Signature(ropeInput, ropeCache, startPosition)
        // Dynamic position path: input + positionOffset + ropeType + freqBase + freqScale + rotaryDims
        Signature(ropeInput, positionOffset, ropeType, freqBase, freqScale, rotaryDims)

        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused Rotary Position Embedding (RoPE).

                Two modes:
                1. Precomputed cache: provide ropeCache with cos/sin values and startPosition
                2. Dynamic position: provide scalar positionOffset tensor for KV cache decode
                   (enables DSP replay with fixed graph shapes)

                Supports RoPE variants: standard (LLaMA/Mistral), NeoX, GPT-J.
            """.trimIndent()
        }
    }

    Op("fusedQkNormRope") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedQkNormRope"
        val query = Input(NUMERIC, "query") { description = "Queries [batch, seqLen, numQHeads, headDim]" }
        val key = Input(NUMERIC, "key") { description = "Keys [batch, seqLen, numKVHeads, headDim]" }
        val gammaQ = Input(NUMERIC, "gammaQ") { description = "Query RMSNorm scale [headDim], any floating type" }
        val gammaK = Input(NUMERIC, "gammaK") { description = "Key RMSNorm scale [headDim], any floating type" }
        val position = Input(NUMERIC, "position") { description = "Optional one-element start position for KV cache decode, any integer or floating type (a floating value truncates); replaces positionOffset"; defaultValue = null }
        val ropeType = Arg(INT, "ropeType") { description = "fusedRoPE's RoPE variant: 0=standard (split-half), 1=NeoX (adjacent pairs), 2=GPT-J (split-half)"; defaultValue = 0 }
        val positionOffset = Arg(LONG, "positionOffset") { description = "Start position when no position input is given"; defaultValue = 0 }
        val rotaryDims = Arg(INT, "rotaryDims") { description = "Rotated width, even (0 = all head dims); the rest of the head is stored normalized"; defaultValue = 0 }
        val epsilon = Arg(FLOATING_POINT, "epsilon") { description = "RMSNorm epsilon"; defaultValue = 1e-5 }
        val freqBase = Arg(FLOATING_POINT, "freqBase") { description = "Base frequency for RoPE computation"; defaultValue = 10000.0 }
        val freqScale = Arg(FLOATING_POINT, "freqScale") { description = "Frequency scale factor"; defaultValue = 1.0 }

        Output(NUMERIC, "queryOut") { description = "Normalized, rotated queries (query shape and dtype)" }
        Output(NUMERIC, "keyOut") { description = "Normalized, rotated keys (key shape and dtype)" }

        AllParamSignature()
        Signature(query, key, gammaQ, gammaK, ropeType, positionOffset, rotaryDims, epsilon, freqBase, freqScale)
        Signature(query, key, gammaQ, gammaK)

        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused per-head RMSNorm + rotary position embedding of the queries and the keys
                (QK-norm attention, e.g. Qwen3 / Gemma 3).

                Each output is fusedRoPE(rmsNorm(input, gamma, epsilon)) with the same rope type,
                start position, frequency base/scale and rotated width, bit-identical to running
                the two ops in turn, without materializing the normalized tensor.
            """.trimIndent()
        }
    }

    Op("fusedLayerNorm") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedLayerNorm"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Input(NUMERIC, "gamma") { description = "Scale parameter" }
        Input(NUMERIC, "beta") { description = "Bias parameter" }
        Arg(FLOATING_POINT, "epsilon") { description = "Epsilon for numerical stability" }
        Output(NUMERIC, "output") { description = "Layer-normalized output" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused layer normalization. Computes mean, variance, normalize, scale and shift in one pass.
            """.trimIndent()
        }
    }

    Op("fusedGelu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedGELU"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Output(NUMERIC, "output") { description = "GELU(x)" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused Gaussian Error Linear Unit (GELU) activation function.
            """.trimIndent()
        }
    }

    Op("swishMul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SwishMul"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Input(NUMERIC, "gate") { description = "Gate tensor" }
        Output(NUMERIC, "output") { description = "swish(input) * gate" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused Swish-Mul: computes swish(input) * gate in a single kernel.
                Used in SwiGLU and similar gated architectures.
            """.trimIndent()
        }
    }

    Op("fusedGemmSwiglu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedGemmSwiglu"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Input(NUMERIC, "wGate") { description = "Gate projection weight" }
        Input(NUMERIC, "wUp") { description = "Up projection weight" }
        Output(NUMERIC, "output") { description = "SwiGLU(input @ wGate, input @ wUp)" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused GEMM + SwiGLU: combines two matrix multiplications with gated activation.
            """.trimIndent()
        }
    }

    Op("fusedBiasDropoutResidual") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedBiasDropoutResidual"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Input(NUMERIC, "bias") { description = "Bias tensor" }
        Input(NUMERIC, "residual") { description = "Residual connection tensor" }
        Arg(FLOATING_POINT, "dropoutProb") { description = "Dropout probability" }
        Arg(BOOL, "training") { description = "Whether in training mode" }
        Output(NUMERIC, "output") { description = "dropout(input + bias) + residual" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Fused bias addition, dropout, and residual connection in a single kernel.
            """.trimIndent()
        }
    }

    Op("columnParallelLinear") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "ColumnParallelLinear"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Input(NUMERIC, "weight") { description = "Weight matrix" }
        Arg(INT, "tpRank") { description = "Tensor parallel rank" }
        Arg(INT, "tpSize") { description = "Tensor parallel world size" }
        Arg(BOOL, "gatherOutput") { description = "Whether to all-gather output" }
        Output(NUMERIC, "output") { description = "Column-parallel linear output" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Column-parallel linear layer for tensor parallelism.
                Splits weight columns across tensor parallel ranks.
            """.trimIndent()
        }
    }

    Op("rowParallelLinear") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "RowParallelLinear"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Input(NUMERIC, "weight") { description = "Weight matrix" }
        Arg(INT, "tpRank") { description = "Tensor parallel rank" }
        Arg(INT, "tpSize") { description = "Tensor parallel world size" }
        Arg(BOOL, "reduceOutput") { description = "Whether to all-reduce output" }
        Output(NUMERIC, "output") { description = "Row-parallel linear output" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Row-parallel linear layer for tensor parallelism.
                Splits weight rows across tensor parallel ranks.
            """.trimIndent()
        }
    }

    Op("moeGate") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "MoeGate"
        Input(NUMERIC, "input") { description = "Input hidden states" }
        Input(NUMERIC, "gateWeights") { description = "Router gate weights" }
        Arg(INT, "numExperts") { description = "Number of experts" }
        Arg(INT, "topK") { description = "Top-K experts to select" }
        Output(NUMERIC, "output") { description = "Gating weights and expert indices" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Mixture of Experts (MoE) gating/routing function.
                Selects top-K experts and computes routing weights.
            """.trimIndent()
        }
    }

    Op("smoothQuant") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SmoothQuant"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Input(NUMERIC, "smoothScale") { description = "Smooth quantization scale" }
        Output(NUMERIC, "output") { description = "Smoothly quantized output" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                SmoothQuant: migrates quantization difficulty from activations to weights.
            """.trimIndent()
        }
    }

    Op("selectiveScan") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SelectiveScan"
        Input(NUMERIC, "x") { description = "Input sequence [B, L, D]" }
        Input(NUMERIC, "a") { description = "Discretized state transition [B, L, S]" }
        Input(NUMERIC, "b") { description = "Input projection [B, L, S]" }
        Input(NUMERIC, "c") { description = "Output projection [B, L, S]" }
        Input(NUMERIC, "d") { description = "Skip connection weight [D]" }
        Input(NUMERIC, "h0") { description = "Optional initial hidden state [B, D, S] (may be null)"; defaultValue = null }
        Output(NUMERIC, "output") { description = "Selective scan output [B, L, D]" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Selective scan (S6/Mamba) operation for state space models. Consumes the
                discretized SSM inputs x, a, b, c, d (and an optional initial hidden state h0).
            """.trimIndent()
        }
    }

    Op("gpuTopKSample") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "GpuTopKSample"
        Input(NUMERIC, "logits") { description = "Logit scores" }
        Arg(INT, "k") { description = "Number of top candidates" }
        Arg(FLOATING_POINT, "temperature") { description = "Sampling temperature" }
        Output(NUMERIC, "output") { description = "Sampled token indices" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                GPU-accelerated top-K sampling for autoregressive text generation.
            """.trimIndent()
        }
    }

    Op("gpuTopPSample") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "GpuTopPSample"
        Input(NUMERIC, "logits") { description = "Logit scores" }
        Arg(FLOATING_POINT, "p") { description = "Cumulative probability threshold (nucleus)" }
        Arg(FLOATING_POINT, "temperature") { description = "Sampling temperature" }
        Output(NUMERIC, "output") { description = "Sampled token indices" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                GPU-accelerated nucleus (top-P) sampling for autoregressive text generation.
            """.trimIndent()
        }
    }

    Op("meanSquare") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "MeanSquare"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Output(NUMERIC, "output") { description = "Mean of squared values" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Computes the mean of squared values. Used in RMSNorm and similar operations.
            """.trimIndent()
        }
    }

    Op("decoderMaskedMha") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "DecoderMaskedMha"
        Input(NUMERIC, "query") { description = "Query tensor" }
        Input(NUMERIC, "key") { description = "Key tensor" }
        Input(NUMERIC, "value") { description = "Value tensor" }
        Arg(INT, "numHeads") { description = "Number of attention heads" }
        Arg(BOOL, "isCausal") { description = "Whether to apply causal mask" }
        Output(NUMERIC, "output") { description = "Attention output" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Decoder-optimized masked multi-head attention.
                Optimized for autoregressive decoding with incremental KV cache.
            """.trimIndent()
        }
    }

    Op("mlaAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "MLAAttention"
        Input(NUMERIC, "input") { description = "Input hidden states" }
        Input(NUMERIC, "kvDownProj") { description = "KV down-projection weight" }
        Arg(INT, "numHeads") { description = "Number of attention heads" }
        Arg(INT, "latentDim") { description = "Latent dimension for compressed KV" }
        Output(NUMERIC, "output") { description = "Attention output" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Multi-head Latent Attention (MLA) from DeepSeek-V2.
                Uses low-rank KV compression for efficient long-context inference.
            """.trimIndent()
        }
    }

    Op("awqMatmul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "AwqMatmul"
        Input(NUMERIC, "input") { description = "Input tensor [..., K]" }
        Input(NUMERIC, "weightPacked") { description = "AWQ-packed weight: one-byte integer codes [ceil(K * numBits / 8), N] packed along K, or INT32 AutoAWQ words [K, N / 8] (eight 4-bit output channels to a word, in AutoAWQ's nibble order)" }
        Input(NUMERIC, "weightScale") { description = "Per-group weight quantization scales [ceil(K / groupSize), N]" }
        Arg(INT, "groupSize") { description = "Quantization group size" }
        Output(NUMERIC, "output") { description = "Dequantized matmul result" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Activation-aware Weight Quantization (AWQ) matrix multiplication.

                The packed weights come in one of two layouts, selected by their data type: one-byte
                integer codes packed along K, or INT32 words in the AutoAWQ GEMM layout (4-bit codes,
                eight output channels to a word, in AutoAWQ's nibble order), so a checkpoint's qweight
                feeds in as stored. Each group of groupSize input channels dequantizes per output
                channel by its scale and zero point (the middle of the code range when there are no
                zeros). The zero points, a bias and numBits are inputs and arguments of the AwqMatmul
                op class and of the native awq_matmul op; this signature uses the default 4 bits and
                no zeros.
            """.trimIndent()
        }
    }

    Op("marlinMatmul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "MarlinMatmul"
        Input(NUMERIC, "input") { description = "Input activations [M, K], FLOAT32 or HALF" }
        Input(NUMERIC, "weightPacked") { description = "Row-major nibble-packed INT4 codes [K, N / 2]: the byte at flat (k * N + n) / 2 holds the code of element (k, n) in its low nibble when k * N + n is even and its high nibble when odd (N even)" }
        Input(NUMERIC, "weightScale") { description = "Per-group scales [ceil(K / groupSize), N] of the input's data type (one group when {@code groupSize <= 0})" }
        Arg(INT, "groupSize") { description = "Elements per quantization group; -1 for one per-channel group" }
        Output(NUMERIC, "output") { description = "Matmul result [M, N] in the input's data type" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                INT4 matrix multiplication with row-major nibble-packed weights (the marlinGemm helper's
                implemented contract). Each group of groupSize input channels dequantizes by its
                per-output-channel scale, the zero point being the middle of the code range, 8:
                W[k, n] = (code(k, n) - 8) * scales[k / groupSize, n]. On CUDA the GEMM accumulates in
                FP32; the CPU reference computes in FLOAT32. The input, packed weights, scales and
                output must be dense row-major. The Marlin kernel's own pre-permuted tile format is
                a different layout, served by ADR-0123's tensor-core mainloop instead of this op.
            """.trimIndent()
        }
    }

    Op("fp8Matmul") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "Fp8Matmul"
        Input(NUMERIC, "a") { description = "First matrix" }
        Input(NUMERIC, "b") { description = "Second matrix" }
        Input(NUMERIC, "scaleA") { description = "Scale for matrix A" }
        Input(NUMERIC, "scaleB") { description = "Scale for matrix B" }
        Output(NUMERIC, "output") { description = "Scaled FP8 matmul result" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                FP8 matrix multiplication with per-tensor scaling.
            """.trimIndent()
        }
    }

    Op("fusedNormQuantize") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedNormQuantize"
        Input(NUMERIC, "input") { description = "Input tensor; the last axis holds the features" }
        Input(NUMERIC, "gamma") { description = "Normalization scale, one value per feature" }
        Arg(FLOATING_POINT, "epsilon") { description = "Epsilon added to the mean square of each row" }
        Arg(DATA_TYPE, "quantizedType") { description = "Data type of the codes: a signed integer or floating type, FP8 included" }
        Output(NUMERIC, "codes") { description = "Quantized codes, in the input's shape" }
        Output(NUMERIC, "scales") { description = "Per-row dequantization scales, in the input's shape without the last axis" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                RMSNorm over the last axis, scaled by gamma, followed by per-row symmetric quantization onto the grid
                of the quantized data type: scale = max|row| / qmax, where qmax is the largest finite value of the
                quantized type, and each code is row / scale rounded to the nearest value of the quantized type.
                codes * scales reconstructs the normalized rows.
            """.trimIndent()
        }
    }

    Op("linearCopy") {
        javaPackage = "org.nd4j.linalg.api.ops.custom"
        javaOpClass = "LinearCopy"
        Input(NUMERIC, "input") { description = "Source tensor" }
        Input(INT, "shape") { description = "1-D shape of the output" }
        Output(NUMERIC, "output") { description = "Output of the given shape, in the input's type" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Raw copy of the input's whole backing buffer, from offset 0, into an output of the given shape.
                The copy covers min(input bytes, output bytes) and does not follow view strides.
            """.trimIndent()
        }
    }

    Op("winPart") {
        javaPackage = "org.nd4j.linalg.api.ops.custom"
        javaOpClass = "WinPart"
        Input(NUMERIC, "input") { description = "Images [N, H, W, C], H and W divisible by the window size" }
        Arg(INT, "windowSize") { description = "Side length w of each square window" }
        Output(NUMERIC, "output") { description = "Windows [N*(H/w)*(W/w), w, w, C], ordered by image, window row, window column" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Swin window partition: splits NHWC images into non-overlapping square windows. winUnpart is the inverse.
            """.trimIndent()
        }
    }

    Op("winUnpart") {
        javaPackage = "org.nd4j.linalg.api.ops.custom"
        javaOpClass = "WinUnpart"
        Input(NUMERIC, "input") { description = "Windows [numWindows, w, w, C], numWindows a multiple of (H/w)*(W/w)" }
        Arg(INT, "windowSize") { description = "Side length w of each square window" }
        Arg(INT, "height") { description = "Image height H, a positive multiple of the window size" }
        Arg(INT, "width") { description = "Image width W, a positive multiple of the window size" }
        Output(NUMERIC, "output") { description = "Images [numWindows/((H/w)*(W/w)), H, W, C]" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Swin window unpartition: reassembles square windows into NHWC images, the inverse of winPart.
            """.trimIndent()
        }
    }

    Op("reshapeNoCopy") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.shape"
        javaOpClass = "ReshapeNoCopy"
        Input(NUMERIC, "input") { description = "Input tensor" }
        Input(NUMERIC, "shape") { description = "Target shape" }
        Arg(BOOL, "allowZero") { defaultValue = false; description = "ONNX Reshape's allowzero: when true a 0 in shape is a literal zero extent (and shape may not also hold a -1); when false a 0 copies the input's extent at that position" }
        Output(NUMERIC, "output") { description = "Reshaped array: a view of the input when possible, otherwise a copy" }
        Doc(Language.ANY, DocScope.ALL) {
            """
                Reshapes a tensor, returning a view of the input's memory when the target shape can be expressed over
                the input's strides, and copying into a new buffer otherwise. A -1 in shape is inferred from the
                element count. A zero extent is refused for an input that has elements.
            """.trimIndent()
        }
    }

    Op("gatedDeltaRule") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "GatedDeltaRule"
        val q = Input(NUMERIC, "q") { description = "Query tensor [batch, seqLen, numHeads, headDimK]" }
        val k = Input(NUMERIC, "k") { description = "Key tensor [batch, seqLen, numHeads, headDimK] (L2-normalized)" }
        val v = Input(NUMERIC, "v") { description = "Value tensor [batch, seqLen, numHeads, headDimV]" }
        val beta = Input(NUMERIC, "beta") { description = "Per-step learning rate [batch, seqLen, numHeads]" }
        val gate = Input(NUMERIC, "gate") { description = "Decay gate (pre-exp) [batch, seqLen, numHeads]" }
        val stateIn = Input(NUMERIC, "stateIn") { description = "Previous recurrent state [batch, numHeads, headDimK, headDimV]"; defaultValue = null }
        val actualSequenceLength = Input(NUMERIC, "actualSequenceLength") { description = "Scalar INT64 tensor containing the unpadded sequence length"; defaultValue = null }

        Output(NUMERIC, "output") { description = "Attention output [batch, seqLen, numHeads, headDimV]" }
        Output(NUMERIC, "stateOut") { description = "Final recurrent state [batch, numHeads, headDimK, headDimV]" }

        AllParamSignature()
        Signature(q, k, v, beta, gate, stateIn)
        Signature(q, k, v, beta, gate)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Gated Delta Rule (arXiv:2412.06464, ICLR 2025, NVIDIA Research).

             Recurrent linear attention with gated exponential decay and delta update rule:
               S_t = exp(g_t) * S_{t-1} + beta_t * k_t (x) (v_t - exp(g_t) * S_{t-1}^T * k_t)
               output_t = S_t^T * q_t

             State shape: [batch, numHeads, headDimK, headDimV].
             Used in Gated Delta Networks (Qwen3.5 and other production models).
            """.trimIndent()
        }
    }

    Op("causalConv1d") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "CausalConv1d"
        val x = Input(NUMERIC, "x") { description = "Input sequence [batch, seqLen, dim]" }
        val weight = Input(NUMERIC, "weight") { description = "Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1)" }
        val bias = Input(NUMERIC, "bias") { description = "Bias [dim]"; defaultValue = null }
        val stateIn = Input(NUMERIC, "convStateIn") { description = "Conv state for autoregressive decode [batch, dim, kernelSize-1]"; defaultValue = null }
        val actualSequenceLength = Input(NUMERIC, "actualSequenceLength") { description = "Scalar INT64 tensor containing the unpadded sequence length"; defaultValue = null }
        val activation = Arg(INT, "activation") { description = "Activation function (0=none, 1=silu)"; defaultValue = 0 }
        val wFormat = Arg(INT, "wFormat") { description = "Weight format (0=[D,K] PyTorch/ONNX default, 1=[K,D] TensorFlow)"; defaultValue = 0 }

        Output(NUMERIC, "output") { description = "Convolved output [batch, seqLen, dim]" }
        Output(NUMERIC, "stateOut") { description = "Updated conv state [batch, dim, kernelSize-1]" }

        AllParamSignature()
        Signature(x, weight)
        Signature(x, weight, bias)
        Signature(x, weight, bias, stateIn)
        Signature(x, weight, bias, stateIn, activation)
        Signature(x, weight, bias, stateIn, activation, wFormat)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Causal depthwise 1D convolution with state for autoregressive decoding.

             Performs a causal (left-padded) depthwise 1D convolution.
             Used in Gated Delta Networks (GDN) and Mamba architectures.
             The state output preserves the last (kernelSize-1) input elements
             for use as initial state in the next autoregressive step.
            """.trimIndent()
        }
    }

    Op("causalConv1dWithPrefix") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "CausalConv1dWithPrefix"
        Input(NUMERIC, "x") { description = "Input sequence [batch, seqLen, dim]" }
        Input(NUMERIC, "weight") { description = "Depthwise conv weights [dim, kernelSize] (wFormat=0) or [kernelSize, dim] (wFormat=1)" }
        Input(NUMERIC, "bias") { description = "Bias [dim]"; defaultValue = null }
        Input(NUMERIC, "convStateIn") { description = "Conv state for autoregressive decode [batch, dim, kernelSize-1]"; defaultValue = null }
        Input(NUMERIC, "actualSequenceLength") { description = "Scalar INT64 tensor containing the unpadded sequence length (required)" }
        Arg(INT, "activation") { description = "Activation function (0=none, 1=silu)"; defaultValue = 0 }
        Arg(INT, "wFormat") { description = "Weight format (0=[D,K] PyTorch/ONNX default, 1=[K,D] TensorFlow)"; defaultValue = 0 }

        Output(NUMERIC, "output") { description = "Convolved output [batch, seqLen, dim]" }
        Output(NUMERIC, "stateOut") { description = "Updated conv state [batch, dim, kernelSize-1]" }
        Output(NUMERIC, "prefix") { description = "Per-prefix histories [seqLen, batch, dim, kernelSize-1]" }

        AllParamSignature()

        Doc(Language.ANY, DocScope.ALL) {
            """
             Causal depthwise 1D convolution with per-prefix history checkpoints (accepted-prefix capture).

             Same convolution as causalConv1d, but requires the actualSequenceLength scalar and also produces a
             time-leading prefix tensor whose slot t holds the retained raw-input history after consuming input
             rows 0..t: the last (kernelSize-1) elements of concat(convStateIn, x[0:t+1]).
             Used by bundled-MTP accepted-prefix state selection.
            """.trimIndent()
        }
    }

    Op("gatedDeltaRuleWithPrefix") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "GatedDeltaRuleWithPrefix"
        Input(NUMERIC, "q") { description = "Query tensor [batch, seqLen, numHeads, headDimK]" }
        Input(NUMERIC, "k") { description = "Key tensor [batch, seqLen, numHeads, headDimK] (L2-normalized)" }
        Input(NUMERIC, "v") { description = "Value tensor [batch, seqLen, numHeads, headDimV]" }
        Input(NUMERIC, "beta") { description = "Per-step learning rate [batch, seqLen, numHeads]" }
        Input(NUMERIC, "gate") { description = "Decay gate (pre-exp) [batch, seqLen, numHeads]" }
        Input(NUMERIC, "stateIn") { description = "Previous recurrent state [batch, numHeads, headDimK, headDimV]"; defaultValue = null }
        Input(NUMERIC, "actualSequenceLength") { description = "Scalar INT64 tensor containing the unpadded sequence length (required)" }

        Output(NUMERIC, "output") { description = "Attention output [batch, seqLen, numHeads, headDimV]" }
        Output(NUMERIC, "stateOut") { description = "Final recurrent state [batch, numHeads, headDimK, headDimV]" }
        Output(NUMERIC, "prefix") { description = "Per-timestep states [seqLen, batch, numHeads, headDimK, headDimV]" }

        AllParamSignature()

        Doc(Language.ANY, DocScope.ALL) {
            """
             Gated Delta Rule with per-timestep state checkpoints (accepted-prefix capture).

             Same recurrence as gatedDeltaRule, but requires the actualSequenceLength scalar and also produces a
             time-leading prefix tensor whose slot t holds the recurrent state after consuming input rows 0..t,
             for t from 0 through actualSequenceLength - 2. The state after the last consumed row is stateOut.
             Used by bundled-MTP accepted-prefix state selection.
            """.trimIndent()
        }
    }

    Op("gatedDeltaNetBlock") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "GatedDeltaNetBlock"
        val x = Input(NUMERIC, "x") { description = "Input tensor [batch, seqLen, modelDim]" }
        val wqkv = Input(NUMERIC, "wqkv") { description = "QKV projection weights [modelDim, qkvDim]" }
        val wbeta = Input(NUMERIC, "wbeta") { description = "Beta projection weights [modelDim, numHeads]" }
        val wgate = Input(NUMERIC, "wgate") { description = "Gate projection weights [modelDim, numHeads]" }
        val wout = Input(NUMERIC, "wout") { description = "Output projection weights [numHeads*headDimV, modelDim]" }
        val convWeight = Input(NUMERIC, "convWeight") { description = "Causal conv1d weights [modelDim, kernelSize]" }
        val convBias = Input(NUMERIC, "convBias") { description = "Causal conv1d bias [modelDim]" }
        val stateIn = Input(NUMERIC, "recurrentStateIn") { description = "Previous recurrent state [batch, numHeads, headDimK, headDimV]"; defaultValue = null }
        val numHeads = Arg(INT, "numHeads") { description = "Number of attention heads (H)" }
        val headDimK = Arg(INT, "headDimK") { description = "Key head dimension (D_k)" }
        val headDimV = Arg(INT, "headDimV") { description = "Value head dimension (D_v)" }
        val rmsNormEpsilon = Arg(FLOATING_POINT, "rmsNormEpsilon") { description = "RMSNorm epsilon"; defaultValue = 1e-5 }

        Output(NUMERIC, "output") { description = "Layer output [batch, seqLen, modelDim]" }
        Output(NUMERIC, "recurrentStateOut") { description = "Final recurrent state [batch, numHeads, headDimK, headDimV]" }
        Output(NUMERIC, "convStateOut") { description = "Final conv state [batch, modelDim, kernelSize-1]" }

        AllParamSignature()
        Signature(x, wqkv, wbeta, wgate, wout, convWeight, convBias, numHeads, headDimK, headDimV)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Full Gated Delta Network (GDN) layer block.

             Fuses the complete GDN layer pipeline:
               1. Linear projection (QKV + beta + gate)
               2. Causal depthwise conv1d with SiLU activation
               3. Gated delta rule recurrent state update
               4. RMSNorm + Swish gate
               5. Output linear projection

             This is the building block for Gated Delta Network architectures
             (arXiv:2412.06464, ICLR 2025).
            """.trimIndent()
        }
    }

    Op("perLayerEmbedding") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "PerLayerEmbedding"
        val hiddenStates = Input(NUMERIC, "hiddenStates") { description = "Hidden states [batch, seqLen, hiddenDim]" }
        val pleWeight = Input(NUMERIC, "pleWeight") { description = "Per-layer embedding table [vocabSize, hiddenDim]" }
        val tokenIds = Input(INT, "tokenIds") { description = "Token IDs [batch, seqLen]" }
        val scale = Arg(FLOATING_POINT, "scale") { description = "Scale factor for the embedding addition"; defaultValue = 1.0 }

        Output(NUMERIC, "output") { description = "Output [batch, seqLen, hiddenDim]" }

        AllParamSignature()
        Signature(hiddenStates, pleWeight, tokenIds)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Per-Layer Embedding (Gemma 4).

             Adds a per-layer residual from a second embedding table to the hidden states:
               output = hiddenStates + pleWeight[tokenIds] * scale

             Each decoder layer receives a small additive signal from a dedicated
             embedding table indexed by the original token IDs. This is computed once
             before multimodal features merge into the embedding sequence, since PLE
             relies on token IDs that are lost once multimodal features replace placeholders.
            """.trimIndent()
        }
    }

    Op("sharedKvAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SharedKvAttention"
        val query = Input(NUMERIC, "query") { description = "Query [batch, seqLen, numHeads, headDim]" }
        val sharedKey = Input(NUMERIC, "sharedKey") { description = "Key from donor layer [batch, kvSeqLen, numKvHeads, headDim]" }
        val sharedValue = Input(NUMERIC, "sharedValue") { description = "Value from donor layer [batch, kvSeqLen, numKvHeads, headDim]" }
        val mask = Input(NUMERIC, "mask") { description = "Attention mask [batch, 1, seqLen, kvSeqLen]"; defaultValue = null }
        val numHeads = Arg(INT, "numHeads") { description = "Number of query heads" }
        val numKvHeads = Arg(INT, "numKvHeads") { description = "Number of key-value heads (for GQA)" }
        val causal = Arg(INT, "causal") { description = "Causal masking (0=bidirectional, 1=causal)"; defaultValue = 1 }
        val slidingWindowSize = Arg(INT, "slidingWindowSize") { description = "Sliding window size (0=disabled)"; defaultValue = 0 }
        val scale = Arg(FLOATING_POINT, "scale") { description = "Attention scale (0=auto: 1/sqrt(headDim))"; defaultValue = 0.0 }

        Output(NUMERIC, "output") { description = "Attention output [batch, seqLen, numHeads, headDim]" }

        AllParamSignature()
        Signature(query, sharedKey, sharedValue, numHeads, numKvHeads)
        Signature(query, sharedKey, sharedValue, mask, numHeads, numKvHeads)
        Signature(query, sharedKey, sharedValue, mask, numHeads, numKvHeads, causal, slidingWindowSize)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Shared KV Attention (Gemma 4).

             Grouped-query attention where K/V come from a donor layer rather than
             being projected from the current hidden state. The last N layers reuse
             K/V tensors produced by an earlier layer (the last non-shared layer of
             the same attention type: sliding or full). This reduces memory and
             compute with minimal quality impact.

             Supports causal masking and optional sliding window for local attention.
            """.trimIndent()
        }
    }

    Op("dualRoPE") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "DualRoPE"
        val input = Input(NUMERIC, "input") { description = "Input tensor [batch, seqLen, numHeads, headDim] - headDim must be even" }
        val position = Input(NUMERIC, "position") { description = "Optional one-element base position for dynamic KV cache continuation, any integer or floating type (a floating position truncates to an integer). The rotation computes in EXACT_DOUBLE_OR_FLOAT32 over the input and this position's type"; defaultValue = null }
        val attentionType = Arg(INT, "attentionType") { description = "Attention type (0=local/sliding-window, 1=global/full-context)"; defaultValue = 0 }
        val positionOffset = Arg(LONG, "positionOffset") { description = "Position offset for KV cache continuation, the op's 64-bit iArg (the rotation computes in EXACT_DOUBLE_OR_FLOAT32 over the input and INT64)"; defaultValue = 0 }
        val localFreqBase = Arg(FLOATING_POINT, "localFreqBase") { description = "RoPE frequency base for local/sliding-window layers"; defaultValue = 10000.0 }
        val globalFreqBase = Arg(FLOATING_POINT, "globalFreqBase") { description = "RoPE frequency base for global/full-context layers"; defaultValue = 1000000.0 }
        val localFreqScale = Arg(FLOATING_POINT, "localFreqScale") { description = "RoPE frequency scale for local layers"; defaultValue = 1.0 }
        val globalFreqScale = Arg(FLOATING_POINT, "globalFreqScale") { description = "RoPE frequency scale for global layers"; defaultValue = 1.0 }

        Output(NUMERIC, "output") { description = "Output with rotary embeddings applied [batch, seqLen, numHeads, headDim]" }

        Signature(input, attentionType, positionOffset, localFreqBase, globalFreqBase, localFreqScale, globalFreqScale)
        Signature(input, position, attentionType, localFreqBase, globalFreqBase, localFreqScale, globalFreqScale)
        Signature(input)
        Signature(input, attentionType)
        Signature(input, attentionType, positionOffset)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Dual Rotary Position Embedding (Gemma 4).

             Applies two different RoPE configurations depending on attention type:
             - Standard RoPE (localFreqBase) for sliding-window (local) attention layers
             - Proportional RoPE (globalFreqBase) for global full-context attention layers

             This enables longer context windows by using different position encoding
             frequencies for local vs global attention. For each dimension pair (2i, 2i+1):
               theta_i = freqBase ^ (-2i / headDim) * freqScale
               output[2i]   = input[2i] * cos(pos * theta) - input[2i+1] * sin(pos * theta)
               output[2i+1] = input[2i] * sin(pos * theta) + input[2i+1] * cos(pos * theta)
            """.trimIndent()
        }
    }

    Op("turboQuantAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "TurboQuantAttention"

        val query = Input(NUMERIC, "query") { description = "Query tensor [B, H, Sq, D]" }
        val kMse = Input(NUMERIC, "kMse") { description = "MSE-reconstructed keys [B, H, Sk, D]" }
        val qjlSigns = Input(INT, "qjlSigns") { description = "QJL sign bits [B, H, Sk, D] INT8" }
        val residualNorms = Input(NUMERIC, "residualNorms") { description = "Residual L2 norms [B, H, Sk]" }
        val qjlMatrix = Input(NUMERIC, "qjlMatrix") { description = "QJL projection matrix [D, D]" }
        val values = Input(NUMERIC, "values") { description = "Dequantized values [B, H, Sk, D]" }
        val attentionMask = Input(NUMERIC, "attentionMask") { description = "Attention mask [B, 1, 1, Sk]" }
        val numHeads = Arg(INT, "numHeads") { description = "Number of attention heads" }
        val headDim = Arg(INT, "headDim") { description = "Dimension per head" }
        val scale = Arg(FLOATING_POINT, "scale") { description = "Attention scale (0 = auto: 1/sqrt(headDim))"; defaultValue = 0.0 }

        Output(NUMERIC, "output") { description = "Attention output [B, H, Sq, D]" }

        AllParamSignature()
        Signature(query, kMse, qjlSigns, residualNorms, qjlMatrix, values, attentionMask, numHeads, headDim)

        Doc(Language.ANY, DocScope.ALL) {
            """
             TurboQuant asymmetric attention with compressed keys.

             Computes scaled dot-product attention using compressed key representations
             from TurboQuant's two-stage quantization (ICLR 2026). The asymmetric inner
             product estimator combines MSE reconstruction with QJL correction:

               score(q, k) ≈ &lt;q, k_mse&gt; + ||r|| * sqrt(π/2)/m * &lt;S@q, signs&gt;

             Keys use full two-stage compression (MSE + QJL) for asymmetric attention.
             Values use MSE-only decompression (error averages out in softmax-weighted sum).
            """.trimIndent()
        }
    }

    Op("squaredRelu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SquaredReLU"
        Input(NUMERIC, "x") { description = "Input variable" }
        Output(NUMERIC, "output") { description = "Output variable" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Squared ReLU activation function: out = max(0, x)^2.
             Used in Nemotron and other NVIDIA model architectures.
            """.trimIndent()
        }
    }

    Op("multiHeadAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "OnnxMultiHeadAttention"
        val query = Input(NUMERIC, "query") { description = "Query tensor [batch, seqQ, hidden]" }
        val key = Input(NUMERIC, "key") { description = "Key tensor [batch, seqKV, hidden]" }
        val value = Input(NUMERIC, "value") { description = "Value tensor [batch, seqKV, hidden]" }
        val attnBias = Input(NUMERIC, "attnBias") { description = "Optional attention bias [batch, numHeads, seqQ, seqKV] or null"; defaultValue = null }
        val pastKey = Input(NUMERIC, "pastKey") { description = "Optional past key [batch, numHeads, pastSeq, headDim] or null"; defaultValue = null }
        val pastValue = Input(NUMERIC, "pastValue") { description = "Optional past value [batch, numHeads, pastSeq, headDim] or null"; defaultValue = null }
        val cachePosition = Input(NUMERIC, "cachePosition") { description = "Optional cache position [1] INT64 scalar for in-place KV write mode, or null"; defaultValue = null }

        val numHeads = Arg(INT, "numHeads") { description = "Number of attention heads" }
        val scale = Arg(FLOATING_POINT, "scale") { defaultValue = 0.0; description = "Scale factor (0 = auto: 1/sqrt(headDim))" }
        val useCausalMask = Arg(BOOL, "useCausalMask") { defaultValue = false; description = "Whether to apply causal masking" }

        Output(NUMERIC, "output") { description = "Attention output [batch, seqQ, hidden]" }
        Output(NUMERIC, "presentKey") { description = "Present key (past + new) [batch, numHeads, totalSeq, headDim]" }
        Output(NUMERIC, "presentValue") { description = "Present value (past + new) [batch, numHeads, totalSeq, headDim]" }

        // Basic: Q, K, V + config args (no past KV, no bias)
        Signature(query, key, value, numHeads, scale, useCausalMask)
        // With attention bias (no past KV)
        Signature(query, key, value, attnBias, numHeads, scale, useCausalMask)
        // With past KV (no bias)
        Signature(query, key, value, pastKey, pastValue, numHeads, scale, useCausalMask)
        // Full: Q, K, V, bias, past KV
        Signature(query, key, value, attnBias, pastKey, pastValue, numHeads, scale, useCausalMask)
        // Full with cache position for in-place KV write
        Signature(query, key, value, attnBias, pastKey, pastValue, cachePosition, numHeads, scale, useCausalMask)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Multi-head attention (ONNX-compatible).

             Takes pre-projected Q, K, V tensors and computes multi-head attention:
               output = concat(head_1, ..., head_h)
               head_i = softmax(Q_i * K_i^T / scale + attnBias) * V_i

             Supports:
             - Grouped Query Attention (GQA) when numKvHeads &lt; numHeads
             - KV cache concatenation (past + current → present)
             - In-place KV cache write via cachePosition
             - Causal masking for autoregressive decoding
             - Fused GQA decode kernel for seqQ=1

             See "Attention Is All You Need" (https://arxiv.org/abs/1706.03762)
            """.trimIndent()
        }
    }

    Op("fusedAttentionProjection") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        val attentionOutput = Input(NUMERIC, "attentionOutput") { description = "Attention output. Shape: [batch, seqLen, numHeads, headDim] or [batch, seqLen, hidden]" }
        val wo = Input(NUMERIC, "wo") { description = "Output projection weight. Shape: [hidden, outDim] or [numHeads * headDim, outDim]" }
        val bias = Input(NUMERIC, "bias") { description = "Optional output projection bias [outDim], or null"; defaultValue = null }

        Output(NUMERIC, "output") { description = "Projected attention output. Shape: [batch, seqLen, outDim]" }

        Signature(attentionOutput, wo)
        Signature(attentionOutput, wo, bias)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Fused attention output projection.

             Fuses the attention output with its subsequent linear (O-projection) matmul:
               output = attentionOutput * wo + bias  (bias optional)

             The "fusion" value is at the graph level: the optimizer can eliminate the
             intermediate variable between attention and projection, reducing memory peak.
             On CUDA, MmulHelper routes to cuBLAS for the matmul, so no custom GEMM kernel
             is needed.
            """.trimIndent()
        }
    }

    Op("mamba2Ssm") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "Mamba2SSM"
        val x = Input(NUMERIC, "x") { description = "Input tensor [batch, seqLen, D] where D = numHeads * headDim" }
        val a = Input(NUMERIC, "A") { description = "Per-head scalar decay in log-space [numHeads]" }
        val b = Input(NUMERIC, "B") { description = "Input-dependent state expansion [batch, seqLen, stateDim]" }
        val c = Input(NUMERIC, "C") { description = "Input-dependent state contraction [batch, seqLen, stateDim]" }
        val dt = Input(NUMERIC, "dt") { description = "Discretization timestep (post-softplus) [batch, seqLen, numHeads]" }

        val numHeads = Arg(INT, "numHeads") { description = "Number of SSM heads (H)" }
        val headDim = Arg(INT, "headDim") { description = "Dimension per head (P = D/H)" }
        val stateDim = Arg(INT, "stateDim") { description = "State dimension (N)" }

        Output(NUMERIC, "output") { description = "SSM output [batch, seqLen, D]" }
        Output(NUMERIC, "stateOut") { description = "Final recurrent state [batch, numHeads, stateDim, headDim]" }

        Signature(x, a, b, c, dt, numHeads, headDim, stateDim)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Mamba-2 State Space Model (SSD) - head-structured recurrence.

             Implements the Mamba-2 SSD recurrence with scalar per-head decay:
               h_t = exp(A * dt) * h_{t-1} + (B * dt) outer x_t
               y_t = C * h_t + D * x_t

             Unlike Mamba-1 (selective_scan) which uses per-element diagonal state,
             Mamba-2 uses head-structured state for improved hardware utilization.

             See "Transformers are SSMs: Generalized Models and Efficient Algorithms Through
             Structured State Space Duality" (https://arxiv.org/abs/2405.21060)
            """.trimIndent()
        }
    }

    Op("rwkvWkv6") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "RwkvWkv6"
        val k = Input(NUMERIC, "k") { description = "Key tensor [batch, seqLen, numHeads, stateDim]" }
        val v = Input(NUMERIC, "v") { description = "Value tensor [batch, seqLen, numHeads, stateDim]" }
        val r = Input(NUMERIC, "r") { description = "Receptance tensor [batch, seqLen, numHeads, stateDim]" }
        val tf = Input(NUMERIC, "tf") { description = "Time-first bonus [numHeads, stateDim], folded additively into the output only" }
        val td = Input(NUMERIC, "td") { description = "Time-decay [batch, seqLen, numHeads, stateDim], applied per state row" }
        val state = Input(NUMERIC, "state") { description = "Initial recurrent state [batch, numHeads, stateDim, stateDim]" }

        Output(NUMERIC, "output") { description = "WKV output [batch, seqLen, numHeads, stateDim]" }
        Output(NUMERIC, "stateOut") { description = "Final recurrent state [batch, numHeads, stateDim, stateDim]" }

        Signature(k, v, r, tf, td, state)

        Doc(Language.ANY, DocScope.ALL) {
            """
             RWKV-6 WKV recurrence (linear attention with per-row time-decay and an
             additive time-first bonus).

             Per time step t, per state row r:
               state_t[r, c] = td[r] * state_{t-1}[r, c] + k[r] * v[c]
               y_t[c]        = sum_r ( r_t[r] * state_t[r, c] + tf[r] * k[r] * v[c] )

             Unlike mamba2_ssm/gated_delta_rule, td is a per-row vector rather than a
             single shared scalar decay, and tf is an output-only additive bonus that
             never participates in the state update itself.

             State shape: [batch, numHeads, stateDim, stateDim].
            """.trimIndent()
        }
    }

    Op("rwkvWkv7") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "RwkvWkv7"
        val r = Input(NUMERIC, "r") { description = "Receptance tensor [batch, seqLen, numHeads, stateDim]" }
        val w = Input(NUMERIC, "w") { description = "Per-row decay tensor [batch, seqLen, numHeads, stateDim]" }
        val k = Input(NUMERIC, "k") { description = "Key tensor [batch, seqLen, numHeads, stateDim]" }
        val v = Input(NUMERIC, "v") { description = "Value tensor [batch, seqLen, numHeads, stateDim]" }
        val a = Input(NUMERIC, "a") { description = "State-feeding pre-reduction weight [batch, seqLen, numHeads, stateDim]" }
        val b = Input(NUMERIC, "b") { description = "Second update-term row weight [batch, seqLen, numHeads, stateDim]" }
        val state = Input(NUMERIC, "state") { description = "Initial recurrent state [batch, numHeads, stateDim, stateDim]" }

        Output(NUMERIC, "output") { description = "WKV output [batch, seqLen, numHeads, stateDim]" }
        Output(NUMERIC, "stateOut") { description = "Final recurrent state [batch, numHeads, stateDim, stateDim]" }

        Signature(r, w, k, v, a, b, state)

        Doc(Language.ANY, DocScope.ALL) {
            """
             RWKV-7 WKV recurrence, a generalized delta rule.

             Per time step t, per state row r, an independent state-feeding
             pre-reduction folds the pre-update state across rows before the update
             combines two outer-product terms:
               sa[c]         = sum_i ( a[i] * state_{t-1}[i, c] )
               state_t[r, c] = w[r] * state_{t-1}[r, c] + k[r] * v[c] + b[r] * sa[c]
               y_t[c]        = sum_r ( r_t[r] * state_t[r, c] )

             Unlike RWKV-6, the output reads the post-update state and there is no
             additive output bonus term.

             State shape: [batch, numHeads, stateDim, stateDim].
            """.trimIndent()
        }
    }

    Op("lightningAttention") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "LightningAttention"
        val q = Input(NUMERIC, "query") { description = "Query tensor [batch, seqLen, numHeads, headDim]" }
        val k = Input(NUMERIC, "key") { description = "Key tensor [batch, seqLen, numHeads, headDim]" }
        val v = Input(NUMERIC, "value") { description = "Value tensor [batch, seqLen, numHeads, headDim]" }
        val decayRates = Input(NUMERIC, "decayRates") { description = "Per-head scalar decay rate [numHeads] float32" }
        val state = Input(NUMERIC, "state") { description = "Recurrent state [batch, numHeads, headDim, headDim] (in-place update)" }
        val isCausal = Arg(INT, "isCausal") { description = "Whether to apply causal masking (0=no, 1=yes)"; defaultValue = 1 }

        Output(NUMERIC, "output") { description = "Attention output [batch, seqLen, numHeads, headDim]" }

        AllParamSignature()
        Signature(q, k, v, decayRates, state)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Lightning Attention — O(N) linear attention with per-head exponential decay
             via intra/inter-chunk decomposition.

             Based on Lightning Attention-2 (https://arxiv.org/abs/2405.17381).

             The algorithm decomposes each chunk into:
               Inter-chunk: O_inter = Q_i @ S_{i-1}
               Intra-chunk: A = tril(Q_i @ K_i^T) * decay_mask; O_intra = A @ V_i
               State update: S_i = decay^C * S_{i-1} + K_i^T @ V_i
               Combined:     O_i = O_inter + O_intra

             State shape: [batch, numHeads, headDim, headDim].
            """.trimIndent()
        }
    }

    Op("linearAttentionDecode") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "LinearAttentionDecode"
        val q = Input(NUMERIC, "query") { description = "Query tensor [batch, 1, numHeads, headDimK]" }
        val k = Input(NUMERIC, "key") { description = "Key tensor [batch, 1, numHeads, headDimK]" }
        val v = Input(NUMERIC, "value") { description = "Value tensor [batch, 1, numHeads, headDimV]" }
        val decayRates = Input(NUMERIC, "decayRates") { description = "Per-head log-decay magnitude [numHeads] float32" }
        val state = Input(NUMERIC, "state") { description = "Recurrent state [batch, numHeads, headDimV, headDimK] float32 (in-place update)" }

        Output(NUMERIC, "output") { description = "Decode output [batch, 1, numHeads, headDimV]" }

        AllParamSignature()

        Doc(Language.ANY, DocScope.ALL) {
            """
             Linear Attention Decode — single-token decode step for linear attention.

             Implements the recurrent form of linear attention:
               state_new = exp(-decay[h]) * state_old + k (x) v   (rank-1 outer-product update)
               output    = q @ state_new                            (matrix-vector product)

             State is always stored and computed as float32 regardless of input dtype.
             State shape: [batch, numHeads, headDimV, headDimK].
            """.trimIndent()
        }
    }

    Op("fusedMRoPE") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedMRoPE"
        val input = Input(NUMERIC, "input") { description = "Input tensor [batch, seq_len, num_heads, head_dim]" }
        val posT = Input(NUMERIC, "posT") { description = "Temporal positions [batch, seq_len], integer or floating storage" }
        val posH = Input(NUMERIC, "posH") { description = "Height positions [batch, seq_len], integer or floating storage" }
        val posW = Input(NUMERIC, "posW") { description = "Width positions [batch, seq_len], integer or floating storage" }
        Arg(INT, "sectionT") { defaultValue = 24; description = "Rotation pairs driven by the temporal positions (HF mrope_section[0])" }
        Arg(INT, "sectionH") { defaultValue = 20; description = "Rotation pairs driven by the height positions (HF mrope_section[1])" }
        Arg(INT, "sectionW") { defaultValue = 20; description = "Rotation pairs driven by the width positions (HF mrope_section[2])" }
        Arg(BOOL, "interleaved") { defaultValue = true; description = "Interleaved section layout (Qwen3-VL) instead of contiguous sections (Qwen2-VL / Qwen2.5-VL)" }
        Arg(NUMERIC, "freqBase") { defaultValue = 5000000.0; description = "RoPE base (HF rope_theta), used by both layouts" }

        Output(NUMERIC, "output") { description = "Input with M-RoPE applied [batch, seq_len, num_heads, head_dim]" }

        AllParamSignature()
        Signature(input, posT, posH, posW)

        Doc(Language.ANY, DocScope.ALL) {
            """
             Fused Multimodal Rotary Position Embedding (M-RoPE).

             Applies rotary embeddings with separate temporal/height/width position
             encodings for multimodal models like Qwen3-VL and Qwen2.5-VL, as HF
             transformers defines them. Element d is paired with d + head_dim/2; pair p
             rotates by position * 1/freqBase^(2p/head_dim), where the position comes
             from the temporal, height or width stream its section selects.

             Sections count rotation pairs and sum to head_dim/2 (HF mrope_section).
             Contiguous layout (Qwen2-VL / Qwen2.5-VL): pairs [0, T) temporal, [T, T+H)
             height, the rest width. Interleaved layout (Qwen3-VL): pair p is height when
             {@code p % 3 == 1 and p < 3H}, width when {@code p % 3 == 2 and p < 3W}, otherwise temporal.
             Qwen3-VL: head_dim 128, sections [24, 20, 20], freqBase 5000000.
            """.trimIndent()
        }
    }

    Op("visionEmbeddingMerge") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "VisionEmbeddingMerge"
        Input(NUMERIC, "textEmbeddings") { description = "Text token embeddings [batch, seqLen, hiddenDim]" }
        Input(NUMERIC, "visionEmbeddings") { description = "Vision token embeddings [batch, visionTokens, hiddenDim]" }
        Input(INT, "tokenIds") { description = "Token ID array [batch, seqLen]" }
        Arg(LONG, "targetTokenId") { description = "The token ID to replace with vision embeddings" }

        Output(NUMERIC, "output") { description = "Merged embeddings [batch, seqLen, hiddenDim]" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Scatter vision embeddings into text embeddings at target token positions.

             Replaces positions in the text embedding sequence where the token ID
             matches targetTokenId with sequential vision embeddings. Uses a two-pass
             approach on CUDA (prefix sum + scatter) that runs entirely on device
             with no host round-trips.

             Used by VLMs (SmolVLM2, Qwen3-VL, MiniCPM-V, LLaVA) to merge vision
             encoder output into the language model's input embedding sequence.
            """.trimIndent()
        }
    }

    Op("rectifiedTanh", transformStrict) {
        javaOpClass = "RectifiedTanh"
        Doc(Language.ANY, DocScope.ALL) {
            """
             Rectified tanh activation: max(0, tanh(x)).
            """.trimIndent()
        }
    }

    Op("rationalTanh", transformStrict) {
        javaOpClass = "RationalTanh"
        Doc(Language.ANY, DocScope.ALL) {
            """
             Rational tanh approximation activation function.
            """.trimIndent()
        }
    }

    Op("thresholdedRelu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "ThresholdRelu"
        Input(NUMERIC, "x") { description = "Input variable" }
        Arg(FLOATING_POINT, "cutoff") { description = "Cutoff value, below which values are set to 0"; defaultValue = 0.0 }
        Output(NUMERIC, "output") { description = "Output variable" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Thresholded ReLU activation: out = x if x &gt; cutoff, 0 otherwise.
            """.trimIndent()
        }
    }

    Op("swiglu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SwiGLU"
        Input(NUMERIC, "x") { description = "Input variable; last dimension must be even" }
        Output(NUMERIC, "output") { description = "SiLU(x[...,:half]) * x[...,half:]" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             SwiGLU gated activation: splits the last dimension in half into gate/up and computes
             SiLU(gate) * up.
            """.trimIndent()
        }
    }

    Op("geglu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "GeGLU"
        Input(NUMERIC, "x") { description = "Input variable; last dimension must be even" }
        Output(NUMERIC, "output") { description = "tanh-GELU(x[...,:half]) * x[...,half:]" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             GeGLU gated activation: splits the last dimension in half into gate/up and computes
             the tanh-GELU of gate times up.
            """.trimIndent()
        }
    }

    Op("reglu") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "ReGLU"
        Input(NUMERIC, "x") { description = "Input variable; last dimension must be even" }
        Output(NUMERIC, "output") { description = "ReLU(x[...,:half]) * x[...,half:]" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             ReGLU gated activation: splits the last dimension in half into gate/up and computes
             ReLU(gate) * up.
            """.trimIndent()
        }
    }

    Op("scale") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "Scale"
        Input(NUMERIC, "x") { description = "Input variable" }
        Arg(FLOATING_POINT, "scale") { description = "Scalar multiplier"; defaultValue = 1.0 }
        Output(NUMERIC, "output") { description = "x * scale" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Elementwise scalar multiply: out = x * scale.
            """.trimIndent()
        }
    }

    Op("addInplace") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "AddInplace"
        Input(NUMERIC, "accumulator") { description = "Accumulator, same shape as input" }
        Input(NUMERIC, "input") { description = "Input to add, same shape as accumulator" }
        Output(NUMERIC, "output") { description = "accumulator + input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Same-shape accumulate: out = accumulator + input. No broadcasting.
            """.trimIndent()
        }
    }

    Op("reluBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.scalar"
        javaOpClass = "RectifiedLinearDerivative"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             ReLU backward pass: dOut/dIn given input and gradient at output.
            """.trimIndent()
        }
    }

    Op("relu6Bp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "Relu6Derivative"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             ReLU6 backward pass: dOut/dIn given input and gradient at output.
            """.trimIndent()
        }
    }

    Op("thresholdedReluBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "ThresholdReluBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Arg(FLOATING_POINT, "theta") { description = "Cutoff value"; defaultValue = 0.0 }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Thresholded ReLU backward pass: dOut/dIn given input, gradient at output and cutoff theta.
            """.trimIndent()
        }
    }

    Op("sigmoidBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "SigmoidDerivative"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Sigmoid backward pass: dOut/dIn given input and gradient at output.
            """.trimIndent()
        }
    }

    Op("tanhBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "TanhDerivative"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Tanh backward pass: dOut/dIn given input and gradient at output.
            """.trimIndent()
        }
    }

    Op("eluBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "EluBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Arg(FLOATING_POINT, "alpha") { description = "Alpha value"; defaultValue = 1.0 }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             ELU backward pass: dOut/dIn given input, gradient at output and alpha.
            """.trimIndent()
        }
    }

    Op("seluBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "SeluBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             SELU backward pass: dOut/dIn given input and gradient at output.
            """.trimIndent()
        }
    }

    Op("leakyReluBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "LeakyReLUBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Arg(FLOATING_POINT, "alpha") { description = "Cutoff - commonly 0.01"; defaultValue = 0.01 }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Leaky ReLU backward pass: dOut/dIn given input, gradient at output and alpha. Distinct
             from leakyReluDerivative, which takes only the input (local derivative, no gradient).
            """.trimIndent()
        }
    }

    Op("softPlusBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "SoftPlusBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             SoftPlus backward pass: dOut/dIn given input and gradient at output.
            """.trimIndent()
        }
    }

    Op("softSignBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "SoftSignBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             SoftSign backward pass: dOut/dIn given input and gradient at output. Distinct from
             softSignDerivative, which takes only the input (local derivative, no gradient).
            """.trimIndent()
        }
    }

    Op("hardSigmoidBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "HardSigmoidBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Hard sigmoid backward pass: dOut/dIn given input and gradient at output.
            """.trimIndent()
        }
    }

    Op("hardTanhBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "HardTanhBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Hard tanh backward pass: dOut/dIn given input and gradient at output.
            """.trimIndent()
        }
    }

    Op("siluBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SiLUBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             SiLU (x * sigmoid(x)) backward pass: dOut/dIn given input and gradient at output.
            """.trimIndent()
        }
    }

    Op("fusedGeluBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "FusedGELUBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Fast (sigmoid-approximation) GELU backward pass: gradient of x * sigmoid(1.702 * x).
            """.trimIndent()
        }
    }

    Op("rectifiedTanhBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.gradient"
        javaOpClass = "RectifiedTanhBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Rectified tanh backward pass: dOut/dIn given input and gradient at output.
            """.trimIndent()
        }
    }

    Op("squaredReluBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "SquaredReLUBp"
        Input(NUMERIC, "x") { description = "Input variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Output(NUMERIC, "output") { description = "Gradient at the input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Squared ReLU backward pass: dIn = dOut * 2 * x * (x &gt; 0).
            """.trimIndent()
        }
    }

    Op("biasAddBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.broadcast"
        javaOpClass = "BiasAddGrad"
        Input(NUMERIC, "input") { description = "Input variable" }
        Input(NUMERIC, "bias") { description = "Bias variable" }
        Input(NUMERIC, "gradient") { description = "Gradient at the output" }
        Arg(BOOL, "nchw") { description = "Data format: true for NCHW, false for NHWC"; defaultValue = true }
        Output(NUMERIC, "gradInput") { description = "Gradient with respect to input" }
        Output(NUMERIC, "gradBias") { description = "Gradient with respect to bias" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             BiasAdd backward pass: gradients with respect to input and bias.
            """.trimIndent()
        }
    }

    Op("rmsNormBp") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms.custom"
        javaOpClass = "RmsNormBp"
        Input(NUMERIC, "input") { description = "Input variable" }
        Input(NUMERIC, "gradOut") { description = "Gradient at the output" }
        Arg(FLOATING_POINT, "epsilon") { description = "Epsilon for numerical stability" }
        Output(NUMERIC, "gradInput") { description = "Gradient with respect to input" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             RmsNorm backward pass (no gamma): gradient with respect to input.
            """.trimIndent()
        }
    }

    Op("fillAs") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.shape"
        javaOpClass = "FillAs"
        Input(NUMERIC, "x") { description = "Donor variable; only its shape is used" }
        Arg(FLOATING_POINT, "value") { description = "Fill value" }
        Output(NUMERIC, "output") { description = "Array shaped like x, filled with value" }
        Doc(Language.ANY, DocScope.ALL) {
            """
             Fills an output shaped like x with a constant scalar value.
            """.trimIndent()
        }
    }
}
