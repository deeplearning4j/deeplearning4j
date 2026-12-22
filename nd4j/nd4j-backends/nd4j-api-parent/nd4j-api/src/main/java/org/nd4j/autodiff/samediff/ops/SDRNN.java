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
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMConfiguration;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.GRUWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMWeights;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.SRUWeights;

public class SDRNN extends SDOps {
  public SDRNN(SameDiff sameDiff) {
    super(sameDiff);
  }

  /**
   * The Elman RNN cell, time-major or batch-major. Same cell as staticRnn:
   * h_t = tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU]).
   *
   * @param x input [time, bS, nIn] when timeMajor, else [bS, time, nIn] (NUMERIC type)
   * @param Wx input-to-hidden weights, [nIn, numUnits] (NUMERIC type)
   * @param Wh hidden-to-hidden weights, [numUnits, numUnits] (NUMERIC type)
   * @param b biases, [2*numUnits] (NUMERIC type)
   * @param h0 optional initial cell output (at time step = 0) [bS, numUnits] (NUMERIC type)
   * @param maxTimeStep optional per-batch-row [bS] integer step limit: {@code timesteps >= maxTimeStep[batch]} are masked (NUMERIC type)
   * @param timeMajor if true, x/h are [time, bS, numUnits]; if false, [bS, time, numUnits]
   * @return h cell outputs [time, bS, numUnits] or [bS, time, numUnits], depends on timeMajor (NUMERIC type)
   * @return hFinal final cell output [bS, numUnits] (NUMERIC type)
   */
  public SDVariable[] dynamicRnn(SDVariable x, SDVariable Wx, SDVariable Wh, SDVariable b,
      SDVariable h0, SDVariable maxTimeStep, boolean timeMajor) {
    SDValidation.validateNumerical("dynamicRnn", "x", x);
    SDValidation.validateNumerical("dynamicRnn", "Wx", Wx);
    SDValidation.validateNumerical("dynamicRnn", "Wh", Wh);
    SDValidation.validateNumerical("dynamicRnn", "b", b);
    if (h0 != null) {
      SDValidation.validateNumerical("dynamicRnn", "h0", h0);
    }
    if (maxTimeStep != null) {
      SDValidation.validateNumerical("dynamicRnn", "maxTimeStep", maxTimeStep);
    }
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.DynamicRnn(sd,x, Wx, Wh, b, h0, maxTimeStep, timeMajor).outputVariables();
  }

  /**
   * The Elman RNN cell, time-major or batch-major. Same cell as staticRnn:
   * h_t = tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU]).
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x input [time, bS, nIn] when timeMajor, else [bS, time, nIn] (NUMERIC type)
   * @param Wx input-to-hidden weights, [nIn, numUnits] (NUMERIC type)
   * @param Wh hidden-to-hidden weights, [numUnits, numUnits] (NUMERIC type)
   * @param b biases, [2*numUnits] (NUMERIC type)
   * @param h0 optional initial cell output (at time step = 0) [bS, numUnits] (NUMERIC type)
   * @param maxTimeStep optional per-batch-row [bS] integer step limit: {@code timesteps >= maxTimeStep[batch]} are masked (NUMERIC type)
   * @param timeMajor if true, x/h are [time, bS, numUnits]; if false, [bS, time, numUnits]
   * @return h cell outputs [time, bS, numUnits] or [bS, time, numUnits], depends on timeMajor (NUMERIC type)
   * @return hFinal final cell output [bS, numUnits] (NUMERIC type)
   */
  public SDVariable[] dynamicRnn(String[] names, SDVariable x, SDVariable Wx, SDVariable Wh,
      SDVariable b, SDVariable h0, SDVariable maxTimeStep, boolean timeMajor) {
    SDValidation.validateNumerical("dynamicRnn", "x", x);
    SDValidation.validateNumerical("dynamicRnn", "Wx", Wx);
    SDValidation.validateNumerical("dynamicRnn", "Wh", Wh);
    SDValidation.validateNumerical("dynamicRnn", "b", b);
    if (h0 != null) {
      SDValidation.validateNumerical("dynamicRnn", "h0", h0);
    }
    if (maxTimeStep != null) {
      SDValidation.validateNumerical("dynamicRnn", "maxTimeStep", maxTimeStep);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.DynamicRnn(sd,x, Wx, Wh, b, h0, maxTimeStep, timeMajor).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * The Elman RNN cell, time-major or batch-major. Same cell as staticRnn:
   * h_t = tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU]).
   *
   * @param x input [time, bS, nIn] when timeMajor, else [bS, time, nIn] (NUMERIC type)
   * @param Wx input-to-hidden weights, [nIn, numUnits] (NUMERIC type)
   * @param Wh hidden-to-hidden weights, [numUnits, numUnits] (NUMERIC type)
   * @param b biases, [2*numUnits] (NUMERIC type)
   * @return h cell outputs [time, bS, numUnits] or [bS, time, numUnits], depends on timeMajor (NUMERIC type)
   * @return hFinal final cell output [bS, numUnits] (NUMERIC type)
   */
  public SDVariable[] dynamicRnn(SDVariable x, SDVariable Wx, SDVariable Wh, SDVariable b) {
    SDValidation.validateNumerical("dynamicRnn", "x", x);
    SDValidation.validateNumerical("dynamicRnn", "Wx", Wx);
    SDValidation.validateNumerical("dynamicRnn", "Wh", Wh);
    SDValidation.validateNumerical("dynamicRnn", "b", b);
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.DynamicRnn(sd,x, Wx, Wh, b, null, null, false).outputVariables();
  }

  /**
   * The Elman RNN cell, time-major or batch-major. Same cell as staticRnn:
   * h_t = tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU]).
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x input [time, bS, nIn] when timeMajor, else [bS, time, nIn] (NUMERIC type)
   * @param Wx input-to-hidden weights, [nIn, numUnits] (NUMERIC type)
   * @param Wh hidden-to-hidden weights, [numUnits, numUnits] (NUMERIC type)
   * @param b biases, [2*numUnits] (NUMERIC type)
   * @return h cell outputs [time, bS, numUnits] or [bS, time, numUnits], depends on timeMajor (NUMERIC type)
   * @return hFinal final cell output [bS, numUnits] (NUMERIC type)
   */
  public SDVariable[] dynamicRnn(String[] names, SDVariable x, SDVariable Wx, SDVariable Wh,
      SDVariable b) {
    SDValidation.validateNumerical("dynamicRnn", "x", x);
    SDValidation.validateNumerical("dynamicRnn", "Wx", Wx);
    SDValidation.validateNumerical("dynamicRnn", "Wh", Wh);
    SDValidation.validateNumerical("dynamicRnn", "b", b);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.DynamicRnn(sd,x, Wx, Wh, b, null, null, false).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * The GRU operation. Gated Recurrent Unit - Cho et al. 2014.
   *
   *
   *
   * @param x input [time, bS, nIn] (NUMERIC type)
   * @param hLast initial cell output (at time step = 0) [bS, nOut] (NUMERIC type)
   * @param Wx input-to-hidden  weights, [nIn, 3*nOut] (NUMERIC type)
   * @param Wh hidden-to-hidden weights, [nOut, 3*nOut] (NUMERIC type)
   * @param biases biases, [3*nOut] (NUMERIC type)
   * @return h cell outputs [time, bS, nOut], that is per each time step (NUMERIC type)
   */
  public SDVariable gru(SDVariable x, SDVariable hLast, SDVariable Wx, SDVariable Wh,
      SDVariable biases) {
    SDValidation.validateNumerical("gru", "x", x);
    SDValidation.validateNumerical("gru", "hLast", hLast);
    SDValidation.validateNumerical("gru", "Wx", Wx);
    SDValidation.validateNumerical("gru", "Wh", Wh);
    SDValidation.validateNumerical("gru", "biases", biases);
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU(sd,x, hLast, Wx, Wh, biases).outputVariable();
  }

  /**
   * The GRU operation. Gated Recurrent Unit - Cho et al. 2014.
   *
   *
   *
   * @param name name May be null. Name for the output variable
   * @param x input [time, bS, nIn] (NUMERIC type)
   * @param hLast initial cell output (at time step = 0) [bS, nOut] (NUMERIC type)
   * @param Wx input-to-hidden  weights, [nIn, 3*nOut] (NUMERIC type)
   * @param Wh hidden-to-hidden weights, [nOut, 3*nOut] (NUMERIC type)
   * @param biases biases, [3*nOut] (NUMERIC type)
   * @return h cell outputs [time, bS, nOut], that is per each time step (NUMERIC type)
   */
  public SDVariable gru(String name, SDVariable x, SDVariable hLast, SDVariable Wx, SDVariable Wh,
      SDVariable biases) {
    SDValidation.validateNumerical("gru", "x", x);
    SDValidation.validateNumerical("gru", "hLast", hLast);
    SDValidation.validateNumerical("gru", "Wx", Wx);
    SDValidation.validateNumerical("gru", "Wh", Wh);
    SDValidation.validateNumerical("gru", "biases", biases);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU(sd,x, hLast, Wx, Wh, biases).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The GRU cell.  Does a single time step operation
   *
   * @param x Input, with shape [batchSize, inSize] (NUMERIC type)
   * @param hLast Output of the previous cell/time step, with shape [batchSize, numUnits] (NUMERIC type)
   * @param GRUWeights Configuration Object
   * @return r Reset gate output (NUMERIC type)
   * @return u Update gate output (NUMERIC type)
   * @return c Cell gate output (NUMERIC type)
   * @return h Cell output (NUMERIC type)
   */
  public SDVariable[] gruCell(SDVariable x, SDVariable hLast, GRUWeights GRUWeights) {
    SDValidation.validateNumerical("gruCell", "x", x);
    SDValidation.validateNumerical("gruCell", "hLast", hLast);
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUCell(sd,x, hLast, GRUWeights).outputVariables();
  }

  /**
   * The GRU cell.  Does a single time step operation
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x Input, with shape [batchSize, inSize] (NUMERIC type)
   * @param hLast Output of the previous cell/time step, with shape [batchSize, numUnits] (NUMERIC type)
   * @param GRUWeights Configuration Object
   * @return r Reset gate output (NUMERIC type)
   * @return u Update gate output (NUMERIC type)
   * @return c Cell gate output (NUMERIC type)
   * @return h Cell output (NUMERIC type)
   */
  public SDVariable[] gruCell(String[] names, SDVariable x, SDVariable hLast,
      GRUWeights GRUWeights) {
    SDValidation.validateNumerical("gruCell", "x", x);
    SDValidation.validateNumerical("gruCell", "hLast", hLast);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUCell(sd,x, hLast, GRUWeights).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Configurable GRU using the existing lstmLayer activation implementations. Does not alter the legacy gru overload.
   *
   * @param x Sequence-major input [time,batch,input] (NUMERIC type)
   * @param hLast Initial state [batch,hidden] (NUMERIC type)
   * @param Wx Input weights [input,3*hidden], gates [r,u,c] (NUMERIC type)
   * @param Wh Recurrent weights [hidden,3*hidden], gates [r,u,c] (NUMERIC type)
   * @param biases Combined biases [3*hidden] (NUMERIC type)
   * @param recurrentCellBias Optional recurrent candidate bias [hidden]; may be null (NUMERIC type)
   * @param sequenceLengths Optional integer [batch] lengths in [0,time]; may be null (INT type)
   * @param linearBeforeReset Select reset-after-linear versus reset-before-linear
   * @param gateActivation lstmLayer activation ID 0..10 (default sigmoid=2)
   * @param candidateActivation lstmLayer activation ID 0..10 (default tanh=0)
   * @param clip Preactivation clipping threshold; -1 disables, 0 clips to zero
   * @param gateAlpha Gate activation alpha
   * @param gateBeta Gate activation beta
   * @param candidateAlpha Candidate activation alpha
   * @param candidateBeta Candidate activation beta
   * @return h [time,batch,hidden]; zero outside each valid prefix (NUMERIC type)
   */
  public SDVariable gruWithOptions(SDVariable x, SDVariable hLast, SDVariable Wx, SDVariable Wh,
      SDVariable biases, SDVariable recurrentCellBias, SDVariable sequenceLengths,
      boolean linearBeforeReset, int gateActivation, int candidateActivation, double clip,
      double gateAlpha, double gateBeta, double candidateAlpha, double candidateBeta) {
    SDValidation.validateNumerical("gruWithOptions", "x", x);
    SDValidation.validateNumerical("gruWithOptions", "hLast", hLast);
    SDValidation.validateNumerical("gruWithOptions", "Wx", Wx);
    SDValidation.validateNumerical("gruWithOptions", "Wh", Wh);
    SDValidation.validateNumerical("gruWithOptions", "biases", biases);
    if (recurrentCellBias != null) {
      SDValidation.validateNumerical("gruWithOptions", "recurrentCellBias", recurrentCellBias);
    }
    if (sequenceLengths != null) {
      SDValidation.validateInteger("gruWithOptions", "sequenceLengths", sequenceLengths);
    }
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU(sd,x, hLast, Wx, Wh, biases, recurrentCellBias, sequenceLengths, linearBeforeReset, gateActivation, candidateActivation, clip, gateAlpha, gateBeta, candidateAlpha, candidateBeta).outputVariable();
  }

  /**
   * Configurable GRU using the existing lstmLayer activation implementations. Does not alter the legacy gru overload.
   *
   * @param name name May be null. Name for the output variable
   * @param x Sequence-major input [time,batch,input] (NUMERIC type)
   * @param hLast Initial state [batch,hidden] (NUMERIC type)
   * @param Wx Input weights [input,3*hidden], gates [r,u,c] (NUMERIC type)
   * @param Wh Recurrent weights [hidden,3*hidden], gates [r,u,c] (NUMERIC type)
   * @param biases Combined biases [3*hidden] (NUMERIC type)
   * @param recurrentCellBias Optional recurrent candidate bias [hidden]; may be null (NUMERIC type)
   * @param sequenceLengths Optional integer [batch] lengths in [0,time]; may be null (INT type)
   * @param linearBeforeReset Select reset-after-linear versus reset-before-linear
   * @param gateActivation lstmLayer activation ID 0..10 (default sigmoid=2)
   * @param candidateActivation lstmLayer activation ID 0..10 (default tanh=0)
   * @param clip Preactivation clipping threshold; -1 disables, 0 clips to zero
   * @param gateAlpha Gate activation alpha
   * @param gateBeta Gate activation beta
   * @param candidateAlpha Candidate activation alpha
   * @param candidateBeta Candidate activation beta
   * @return h [time,batch,hidden]; zero outside each valid prefix (NUMERIC type)
   */
  public SDVariable gruWithOptions(String name, SDVariable x, SDVariable hLast, SDVariable Wx,
      SDVariable Wh, SDVariable biases, SDVariable recurrentCellBias, SDVariable sequenceLengths,
      boolean linearBeforeReset, int gateActivation, int candidateActivation, double clip,
      double gateAlpha, double gateBeta, double candidateAlpha, double candidateBeta) {
    SDValidation.validateNumerical("gruWithOptions", "x", x);
    SDValidation.validateNumerical("gruWithOptions", "hLast", hLast);
    SDValidation.validateNumerical("gruWithOptions", "Wx", Wx);
    SDValidation.validateNumerical("gruWithOptions", "Wh", Wh);
    SDValidation.validateNumerical("gruWithOptions", "biases", biases);
    if (recurrentCellBias != null) {
      SDValidation.validateNumerical("gruWithOptions", "recurrentCellBias", recurrentCellBias);
    }
    if (sequenceLengths != null) {
      SDValidation.validateInteger("gruWithOptions", "sequenceLengths", sequenceLengths);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU(sd,x, hLast, Wx, Wh, biases, recurrentCellBias, sequenceLengths, linearBeforeReset, gateActivation, candidateActivation, clip, gateAlpha, gateBeta, candidateAlpha, candidateBeta).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Configurable GRU using the existing lstmLayer activation implementations. Does not alter the legacy gru overload.
   *
   * @param x Sequence-major input [time,batch,input] (NUMERIC type)
   * @param hLast Initial state [batch,hidden] (NUMERIC type)
   * @param Wx Input weights [input,3*hidden], gates [r,u,c] (NUMERIC type)
   * @param Wh Recurrent weights [hidden,3*hidden], gates [r,u,c] (NUMERIC type)
   * @param biases Combined biases [3*hidden] (NUMERIC type)
   * @param linearBeforeReset Select reset-after-linear versus reset-before-linear
   * @param gateActivation lstmLayer activation ID 0..10 (default sigmoid=2)
   * @param candidateActivation lstmLayer activation ID 0..10 (default tanh=0)
   * @param clip Preactivation clipping threshold; -1 disables, 0 clips to zero
   * @param gateAlpha Gate activation alpha
   * @param gateBeta Gate activation beta
   * @param candidateAlpha Candidate activation alpha
   * @param candidateBeta Candidate activation beta
   * @return h [time,batch,hidden]; zero outside each valid prefix (NUMERIC type)
   */
  public SDVariable gruWithOptions(SDVariable x, SDVariable hLast, SDVariable Wx, SDVariable Wh,
      SDVariable biases, boolean linearBeforeReset, int gateActivation, int candidateActivation,
      double clip, double gateAlpha, double gateBeta, double candidateAlpha, double candidateBeta) {
    SDValidation.validateNumerical("gruWithOptions", "x", x);
    SDValidation.validateNumerical("gruWithOptions", "hLast", hLast);
    SDValidation.validateNumerical("gruWithOptions", "Wx", Wx);
    SDValidation.validateNumerical("gruWithOptions", "Wh", Wh);
    SDValidation.validateNumerical("gruWithOptions", "biases", biases);
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU(sd,x, hLast, Wx, Wh, biases, null, null, linearBeforeReset, gateActivation, candidateActivation, clip, gateAlpha, gateBeta, candidateAlpha, candidateBeta).outputVariable();
  }

  /**
   * Configurable GRU using the existing lstmLayer activation implementations. Does not alter the legacy gru overload.
   *
   * @param name name May be null. Name for the output variable
   * @param x Sequence-major input [time,batch,input] (NUMERIC type)
   * @param hLast Initial state [batch,hidden] (NUMERIC type)
   * @param Wx Input weights [input,3*hidden], gates [r,u,c] (NUMERIC type)
   * @param Wh Recurrent weights [hidden,3*hidden], gates [r,u,c] (NUMERIC type)
   * @param biases Combined biases [3*hidden] (NUMERIC type)
   * @param linearBeforeReset Select reset-after-linear versus reset-before-linear
   * @param gateActivation lstmLayer activation ID 0..10 (default sigmoid=2)
   * @param candidateActivation lstmLayer activation ID 0..10 (default tanh=0)
   * @param clip Preactivation clipping threshold; -1 disables, 0 clips to zero
   * @param gateAlpha Gate activation alpha
   * @param gateBeta Gate activation beta
   * @param candidateAlpha Candidate activation alpha
   * @param candidateBeta Candidate activation beta
   * @return h [time,batch,hidden]; zero outside each valid prefix (NUMERIC type)
   */
  public SDVariable gruWithOptions(String name, SDVariable x, SDVariable hLast, SDVariable Wx,
      SDVariable Wh, SDVariable biases, boolean linearBeforeReset, int gateActivation,
      int candidateActivation, double clip, double gateAlpha, double gateBeta,
      double candidateAlpha, double candidateBeta) {
    SDValidation.validateNumerical("gruWithOptions", "x", x);
    SDValidation.validateNumerical("gruWithOptions", "hLast", hLast);
    SDValidation.validateNumerical("gruWithOptions", "Wx", Wx);
    SDValidation.validateNumerical("gruWithOptions", "Wh", Wh);
    SDValidation.validateNumerical("gruWithOptions", "biases", biases);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU(sd,x, hLast, Wx, Wh, biases, null, null, linearBeforeReset, gateActivation, candidateActivation, clip, gateAlpha, gateBeta, candidateAlpha, candidateBeta).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The LSTM cell.  Does a single time step operation.
   *
   * @param x Input, with shape [batchSize, inSize] (NUMERIC type)
   * @param cLast Previous cell state, with shape [batchSize, numUnits] (NUMERIC type)
   * @param yLast revious cell output, with shape [batchSize, numUnits] (NUMERIC type)
   * @param LSTMWeights Configuration Object
   * @param LSTMConfiguration Configuration Object
   * @return i Output - input modulation gate activations [batchSize, numUnits]. (NUMERIC type)
   * @return c Output - Activations, cell state (pre tanh) [batchSize, numUnits]. (NUMERIC type)
   * @return f Output - forget gate activations [batchSize, numUnits]. (NUMERIC type)
   * @return o Output - output gate activations [batchSize, numUnits]. (NUMERIC type)
   * @return z Output - input gate activations [batchSize, numUnits]. (NUMERIC type)
   * @return h Cell state, post tanh [batchSize, numUnits]. (NUMERIC type)
   * @return y Current cell output [batchSize, numUnits]. (NUMERIC type)
   */
  public SDVariable[] lstmCell(SDVariable x, SDVariable cLast, SDVariable yLast,
      LSTMWeights LSTMWeights, LSTMConfiguration LSTMConfiguration) {
    SDValidation.validateNumerical("lstmCell", "x", x);
    SDValidation.validateNumerical("lstmCell", "cLast", cLast);
    SDValidation.validateNumerical("lstmCell", "yLast", yLast);
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlockCell(sd,x, cLast, yLast, LSTMWeights, LSTMConfiguration).outputVariables();
  }

  /**
   * The LSTM cell.  Does a single time step operation.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x Input, with shape [batchSize, inSize] (NUMERIC type)
   * @param cLast Previous cell state, with shape [batchSize, numUnits] (NUMERIC type)
   * @param yLast revious cell output, with shape [batchSize, numUnits] (NUMERIC type)
   * @param LSTMWeights Configuration Object
   * @param LSTMConfiguration Configuration Object
   * @return i Output - input modulation gate activations [batchSize, numUnits]. (NUMERIC type)
   * @return c Output - Activations, cell state (pre tanh) [batchSize, numUnits]. (NUMERIC type)
   * @return f Output - forget gate activations [batchSize, numUnits]. (NUMERIC type)
   * @return o Output - output gate activations [batchSize, numUnits]. (NUMERIC type)
   * @return z Output - input gate activations [batchSize, numUnits]. (NUMERIC type)
   * @return h Cell state, post tanh [batchSize, numUnits]. (NUMERIC type)
   * @return y Current cell output [batchSize, numUnits]. (NUMERIC type)
   */
  public SDVariable[] lstmCell(String[] names, SDVariable x, SDVariable cLast, SDVariable yLast,
      LSTMWeights LSTMWeights, LSTMConfiguration LSTMConfiguration) {
    SDValidation.validateNumerical("lstmCell", "x", x);
    SDValidation.validateNumerical("lstmCell", "cLast", cLast);
    SDValidation.validateNumerical("lstmCell", "yLast", yLast);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlockCell(sd,x, cLast, yLast, LSTMWeights, LSTMConfiguration).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Long Short-Term Memory layer - Hochreiter 1997.
   * SUPPORTS following data formats:
   * for unidirectional:
   * TNS: shapes [timeLength, numExamples, inOutSize]
   * NST: shapes [numExamples, inOutSize, timeLength]
   * NTS: shapes [numExamples, timeLength, inOutSize]
   * for bidirectional:
   * T2NS: shapes [timeLength, 2, numExamples, inOutSize] (for ONNX)
   * SUPPORTS following direction modes:
   * FWD: forward
   * BWD: backward
   * BIDIR_SUM: bidirectional sum
   * BIDIR_CONCAT: bidirectional concat
   * BIDIR_EXTRA_DIM: bidirectional extra output dim (in conjunction with format dataFormat - T2NS)
   * You may use different gate configurations:
   * specify gate/cell/out aplha/beta and numbers of activations for gate/cell/out described in activations enum
   * ("RELU","SIGMOID","AFFINE","LEAKY_RELU","THRESHHOLD_RELU","SCALED_TAHN","HARD_SIGMOID","ELU","SOFTSIGN","SOFTPLUS")
   * Also this layer supports MKLDNN (DNNL) and cuDNN acceleration
   *
   * @param x  Input, with shape dependent on the data format (in config). (NUMERIC type)
   * @param cLast Previous/initial cell state, with shape [batchSize, numUnits] (NUMERIC type)
   * @param yLast Previous/initial cell output, with shape [batchSize, numUnits] (NUMERIC type)
   * @param maxTSLength maxTSLength with shape [batchSize] (NUMERIC type)
   * @param LSTMLayerWeights Configuration Object
   * @param LSTMLayerConfig Configuration Object
   * @return output The layer's outputs - full time series (NUMERIC type)
   * @return yLast The layer's outputs - last time step activations (yLast) (NUMERIC type)
   * @return cLast The layer's outputs - last time step cell state (cLast) (NUMERIC type)
   */
  public SDVariable[] lstmLayer(SDVariable x, SDVariable cLast, SDVariable yLast,
      SDVariable maxTSLength, LSTMLayerWeights LSTMLayerWeights, LSTMLayerConfig LSTMLayerConfig) {
    SDValidation.validateNumerical("lstmLayer", "x", x);
    if (cLast != null) {
      SDValidation.validateNumerical("lstmLayer", "cLast", cLast);
    }
    if (yLast != null) {
      SDValidation.validateNumerical("lstmLayer", "yLast", yLast);
    }
    if (maxTSLength != null) {
      SDValidation.validateNumerical("lstmLayer", "maxTSLength", maxTSLength);
    }
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer(sd,x, cLast, yLast, maxTSLength, LSTMLayerWeights, LSTMLayerConfig).outputVariables();
  }

  /**
   * Long Short-Term Memory layer - Hochreiter 1997.
   * SUPPORTS following data formats:
   * for unidirectional:
   * TNS: shapes [timeLength, numExamples, inOutSize]
   * NST: shapes [numExamples, inOutSize, timeLength]
   * NTS: shapes [numExamples, timeLength, inOutSize]
   * for bidirectional:
   * T2NS: shapes [timeLength, 2, numExamples, inOutSize] (for ONNX)
   * SUPPORTS following direction modes:
   * FWD: forward
   * BWD: backward
   * BIDIR_SUM: bidirectional sum
   * BIDIR_CONCAT: bidirectional concat
   * BIDIR_EXTRA_DIM: bidirectional extra output dim (in conjunction with format dataFormat - T2NS)
   * You may use different gate configurations:
   * specify gate/cell/out aplha/beta and numbers of activations for gate/cell/out described in activations enum
   * ("RELU","SIGMOID","AFFINE","LEAKY_RELU","THRESHHOLD_RELU","SCALED_TAHN","HARD_SIGMOID","ELU","SOFTSIGN","SOFTPLUS")
   * Also this layer supports MKLDNN (DNNL) and cuDNN acceleration
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x  Input, with shape dependent on the data format (in config). (NUMERIC type)
   * @param cLast Previous/initial cell state, with shape [batchSize, numUnits] (NUMERIC type)
   * @param yLast Previous/initial cell output, with shape [batchSize, numUnits] (NUMERIC type)
   * @param maxTSLength maxTSLength with shape [batchSize] (NUMERIC type)
   * @param LSTMLayerWeights Configuration Object
   * @param LSTMLayerConfig Configuration Object
   * @return output The layer's outputs - full time series (NUMERIC type)
   * @return yLast The layer's outputs - last time step activations (yLast) (NUMERIC type)
   * @return cLast The layer's outputs - last time step cell state (cLast) (NUMERIC type)
   */
  public SDVariable[] lstmLayer(String[] names, SDVariable x, SDVariable cLast, SDVariable yLast,
      SDVariable maxTSLength, LSTMLayerWeights LSTMLayerWeights, LSTMLayerConfig LSTMLayerConfig) {
    SDValidation.validateNumerical("lstmLayer", "x", x);
    if (cLast != null) {
      SDValidation.validateNumerical("lstmLayer", "cLast", cLast);
    }
    if (yLast != null) {
      SDValidation.validateNumerical("lstmLayer", "yLast", yLast);
    }
    if (maxTSLength != null) {
      SDValidation.validateNumerical("lstmLayer", "maxTSLength", maxTSLength);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer(sd,x, cLast, yLast, maxTSLength, LSTMLayerWeights, LSTMLayerConfig).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Long Short-Term Memory layer - Hochreiter 1997.
   * SUPPORTS following data formats:
   * for unidirectional:
   * TNS: shapes [timeLength, numExamples, inOutSize]
   * NST: shapes [numExamples, inOutSize, timeLength]
   * NTS: shapes [numExamples, timeLength, inOutSize]
   * for bidirectional:
   * T2NS: shapes [timeLength, 2, numExamples, inOutSize] (for ONNX)
   * SUPPORTS following direction modes:
   * FWD: forward
   * BWD: backward
   * BIDIR_SUM: bidirectional sum
   * BIDIR_CONCAT: bidirectional concat
   * BIDIR_EXTRA_DIM: bidirectional extra output dim (in conjunction with format dataFormat - T2NS)
   * You may use different gate configurations:
   * specify gate/cell/out aplha/beta and numbers of activations for gate/cell/out described in activations enum
   * ("RELU","SIGMOID","AFFINE","LEAKY_RELU","THRESHHOLD_RELU","SCALED_TAHN","HARD_SIGMOID","ELU","SOFTSIGN","SOFTPLUS")
   * Also this layer supports MKLDNN (DNNL) and cuDNN acceleration
   *
   * @param x  Input, with shape dependent on the data format (in config). (NUMERIC type)
   * @param LSTMLayerWeights Configuration Object
   * @param LSTMLayerConfig Configuration Object
   * @return output The layer's outputs - full time series (NUMERIC type)
   * @return yLast The layer's outputs - last time step activations (yLast) (NUMERIC type)
   * @return cLast The layer's outputs - last time step cell state (cLast) (NUMERIC type)
   */
  public SDVariable[] lstmLayer(SDVariable x, LSTMLayerWeights LSTMLayerWeights,
      LSTMLayerConfig LSTMLayerConfig) {
    SDValidation.validateNumerical("lstmLayer", "x", x);
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer(sd,x, null, null, null, LSTMLayerWeights, LSTMLayerConfig).outputVariables();
  }

  /**
   * Long Short-Term Memory layer - Hochreiter 1997.
   * SUPPORTS following data formats:
   * for unidirectional:
   * TNS: shapes [timeLength, numExamples, inOutSize]
   * NST: shapes [numExamples, inOutSize, timeLength]
   * NTS: shapes [numExamples, timeLength, inOutSize]
   * for bidirectional:
   * T2NS: shapes [timeLength, 2, numExamples, inOutSize] (for ONNX)
   * SUPPORTS following direction modes:
   * FWD: forward
   * BWD: backward
   * BIDIR_SUM: bidirectional sum
   * BIDIR_CONCAT: bidirectional concat
   * BIDIR_EXTRA_DIM: bidirectional extra output dim (in conjunction with format dataFormat - T2NS)
   * You may use different gate configurations:
   * specify gate/cell/out aplha/beta and numbers of activations for gate/cell/out described in activations enum
   * ("RELU","SIGMOID","AFFINE","LEAKY_RELU","THRESHHOLD_RELU","SCALED_TAHN","HARD_SIGMOID","ELU","SOFTSIGN","SOFTPLUS")
   * Also this layer supports MKLDNN (DNNL) and cuDNN acceleration
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x  Input, with shape dependent on the data format (in config). (NUMERIC type)
   * @param LSTMLayerWeights Configuration Object
   * @param LSTMLayerConfig Configuration Object
   * @return output The layer's outputs - full time series (NUMERIC type)
   * @return yLast The layer's outputs - last time step activations (yLast) (NUMERIC type)
   * @return cLast The layer's outputs - last time step cell state (cLast) (NUMERIC type)
   */
  public SDVariable[] lstmLayer(String[] names, SDVariable x, LSTMLayerWeights LSTMLayerWeights,
      LSTMLayerConfig LSTMLayerConfig) {
    SDValidation.validateNumerical("lstmLayer", "x", x);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer(sd,x, null, null, null, LSTMLayerWeights, LSTMLayerConfig).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * The LSTM block
   *
   * @param maxTSLength  (NUMERIC type)
   * @param x  Input, with shape dependent on the data format (in config). (NUMERIC type)
   * @param cLast Previous/initial cell state, with shape [batchSize, numUnits] (NUMERIC type)
   * @param yLast Previous/initial cell output, with shape [batchSize, numUnits] (NUMERIC type)
   * @param LSTMWeights Configuration Object
   * @param LSTMConfiguration Configuration Object
   * @return output The layer's outputs. (NUMERIC type)
   */
  public SDVariable lstmblock(SDVariable maxTSLength, SDVariable x, SDVariable cLast,
      SDVariable yLast, LSTMWeights LSTMWeights, LSTMConfiguration LSTMConfiguration) {
    if (maxTSLength != null) {
      SDValidation.validateNumerical("lstmblock", "maxTSLength", maxTSLength);
    }
    SDValidation.validateNumerical("lstmblock", "x", x);
    if (cLast != null) {
      SDValidation.validateNumerical("lstmblock", "cLast", cLast);
    }
    if (yLast != null) {
      SDValidation.validateNumerical("lstmblock", "yLast", yLast);
    }
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlock(sd,maxTSLength, x, cLast, yLast, LSTMWeights, LSTMConfiguration).outputVariable();
  }

  /**
   * The LSTM block
   *
   * @param name name May be null. Name for the output variable
   * @param maxTSLength  (NUMERIC type)
   * @param x  Input, with shape dependent on the data format (in config). (NUMERIC type)
   * @param cLast Previous/initial cell state, with shape [batchSize, numUnits] (NUMERIC type)
   * @param yLast Previous/initial cell output, with shape [batchSize, numUnits] (NUMERIC type)
   * @param LSTMWeights Configuration Object
   * @param LSTMConfiguration Configuration Object
   * @return output The layer's outputs. (NUMERIC type)
   */
  public SDVariable lstmblock(String name, SDVariable maxTSLength, SDVariable x, SDVariable cLast,
      SDVariable yLast, LSTMWeights LSTMWeights, LSTMConfiguration LSTMConfiguration) {
    if (maxTSLength != null) {
      SDValidation.validateNumerical("lstmblock", "maxTSLength", maxTSLength);
    }
    SDValidation.validateNumerical("lstmblock", "x", x);
    if (cLast != null) {
      SDValidation.validateNumerical("lstmblock", "cLast", cLast);
    }
    if (yLast != null) {
      SDValidation.validateNumerical("lstmblock", "yLast", yLast);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlock(sd,maxTSLength, x, cLast, yLast, LSTMWeights, LSTMConfiguration).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The LSTM block
   *
   * @param x  Input, with shape dependent on the data format (in config). (NUMERIC type)
   * @param LSTMWeights Configuration Object
   * @param LSTMConfiguration Configuration Object
   * @return output The layer's outputs. (NUMERIC type)
   */
  public SDVariable lstmblock(SDVariable x, LSTMWeights LSTMWeights,
      LSTMConfiguration LSTMConfiguration) {
    SDValidation.validateNumerical("lstmblock", "x", x);
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlock(sd,null, x, null, null, LSTMWeights, LSTMConfiguration).outputVariable();
  }

  /**
   * The LSTM block
   *
   * @param name name May be null. Name for the output variable
   * @param x  Input, with shape dependent on the data format (in config). (NUMERIC type)
   * @param LSTMWeights Configuration Object
   * @param LSTMConfiguration Configuration Object
   * @return output The layer's outputs. (NUMERIC type)
   */
  public SDVariable lstmblock(String name, SDVariable x, LSTMWeights LSTMWeights,
      LSTMConfiguration LSTMConfiguration) {
    SDValidation.validateNumerical("lstmblock", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlock(sd,null, x, null, null, LSTMWeights, LSTMConfiguration).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The SRU layer.  Does a single time step operation.
   *
   * @param x Input, with shape [batchSize, inSize] (NUMERIC type)
   * @param initialC Initial cell state, with shape [batchSize, inSize] (NUMERIC type)
   * @param mask An optional dropout mask, with shape [batchSize, inSize] (NUMERIC type)
   * @param SRUWeights Configuration Object
   * @return output The cell's outputs.. (NUMERIC type)
   */
  public SDVariable sru(SDVariable x, SDVariable initialC, SDVariable mask, SRUWeights SRUWeights) {
    SDValidation.validateNumerical("sru", "x", x);
    SDValidation.validateNumerical("sru", "initialC", initialC);
    if (mask != null) {
      SDValidation.validateNumerical("sru", "mask", mask);
    }
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU(sd,x, initialC, mask, SRUWeights).outputVariable();
  }

  /**
   * The SRU layer.  Does a single time step operation.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input, with shape [batchSize, inSize] (NUMERIC type)
   * @param initialC Initial cell state, with shape [batchSize, inSize] (NUMERIC type)
   * @param mask An optional dropout mask, with shape [batchSize, inSize] (NUMERIC type)
   * @param SRUWeights Configuration Object
   * @return output The cell's outputs.. (NUMERIC type)
   */
  public SDVariable sru(String name, SDVariable x, SDVariable initialC, SDVariable mask,
      SRUWeights SRUWeights) {
    SDValidation.validateNumerical("sru", "x", x);
    SDValidation.validateNumerical("sru", "initialC", initialC);
    if (mask != null) {
      SDValidation.validateNumerical("sru", "mask", mask);
    }
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU(sd,x, initialC, mask, SRUWeights).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The SRU layer.  Does a single time step operation.
   *
   * @param x Input, with shape [batchSize, inSize] (NUMERIC type)
   * @param initialC Initial cell state, with shape [batchSize, inSize] (NUMERIC type)
   * @param SRUWeights Configuration Object
   * @return output The cell's outputs.. (NUMERIC type)
   */
  public SDVariable sru(SDVariable x, SDVariable initialC, SRUWeights SRUWeights) {
    SDValidation.validateNumerical("sru", "x", x);
    SDValidation.validateNumerical("sru", "initialC", initialC);
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU(sd,x, initialC, null, SRUWeights).outputVariable();
  }

  /**
   * The SRU layer.  Does a single time step operation.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input, with shape [batchSize, inSize] (NUMERIC type)
   * @param initialC Initial cell state, with shape [batchSize, inSize] (NUMERIC type)
   * @param SRUWeights Configuration Object
   * @return output The cell's outputs.. (NUMERIC type)
   */
  public SDVariable sru(String name, SDVariable x, SDVariable initialC, SRUWeights SRUWeights) {
    SDValidation.validateNumerical("sru", "x", x);
    SDValidation.validateNumerical("sru", "initialC", initialC);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU(sd,x, initialC, null, SRUWeights).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The SRU layer.  Does a single time step operation.
   *
   * @param x Input, with shape [batchSize, inSize] (NUMERIC type)
   * @param cLast Previous cell state, with shape [batchSize, inSize] (NUMERIC type)
   * @param SRUWeights Configuration Object
   * @return output The cell's outputs. (NUMERIC type)
   */
  public SDVariable sruCell(SDVariable x, SDVariable cLast, SRUWeights SRUWeights) {
    SDValidation.validateNumerical("sruCell", "x", x);
    SDValidation.validateNumerical("sruCell", "cLast", cLast);
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUCell(sd,x, cLast, SRUWeights).outputVariable();
  }

  /**
   * The SRU layer.  Does a single time step operation.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input, with shape [batchSize, inSize] (NUMERIC type)
   * @param cLast Previous cell state, with shape [batchSize, inSize] (NUMERIC type)
   * @param SRUWeights Configuration Object
   * @return output The cell's outputs. (NUMERIC type)
   */
  public SDVariable sruCell(String name, SDVariable x, SDVariable cLast, SRUWeights SRUWeights) {
    SDValidation.validateNumerical("sruCell", "x", x);
    SDValidation.validateNumerical("sruCell", "cLast", cLast);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUCell(sd,x, cLast, SRUWeights).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The Elman RNN cell, time-major only. h_t = tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU]).
   *
   * @param x input [time, bS, nIn] (NUMERIC type)
   * @param Wx input-to-hidden weights, [nIn, numUnits] (NUMERIC type)
   * @param Wh hidden-to-hidden weights, [numUnits, numUnits] (NUMERIC type)
   * @param b biases, [2*numUnits] (NUMERIC type)
   * @param h0 optional initial cell output (at time step = 0) [bS, numUnits] (NUMERIC type)
   * @param maxTimeStep optional per-batch-row [bS] integer step limit: {@code timesteps >= maxTimeStep[batch]} are masked (NUMERIC type)
   * @return h cell outputs [time, bS, numUnits], that is per each time step (NUMERIC type)
   * @return hFinal final cell output [bS, numUnits] (NUMERIC type)
   */
  public SDVariable[] staticRnn(SDVariable x, SDVariable Wx, SDVariable Wh, SDVariable b,
      SDVariable h0, SDVariable maxTimeStep) {
    SDValidation.validateNumerical("staticRnn", "x", x);
    SDValidation.validateNumerical("staticRnn", "Wx", Wx);
    SDValidation.validateNumerical("staticRnn", "Wh", Wh);
    SDValidation.validateNumerical("staticRnn", "b", b);
    if (h0 != null) {
      SDValidation.validateNumerical("staticRnn", "h0", h0);
    }
    if (maxTimeStep != null) {
      SDValidation.validateNumerical("staticRnn", "maxTimeStep", maxTimeStep);
    }
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.StaticRnn(sd,x, Wx, Wh, b, h0, maxTimeStep).outputVariables();
  }

  /**
   * The Elman RNN cell, time-major only. h_t = tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU]).
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x input [time, bS, nIn] (NUMERIC type)
   * @param Wx input-to-hidden weights, [nIn, numUnits] (NUMERIC type)
   * @param Wh hidden-to-hidden weights, [numUnits, numUnits] (NUMERIC type)
   * @param b biases, [2*numUnits] (NUMERIC type)
   * @param h0 optional initial cell output (at time step = 0) [bS, numUnits] (NUMERIC type)
   * @param maxTimeStep optional per-batch-row [bS] integer step limit: {@code timesteps >= maxTimeStep[batch]} are masked (NUMERIC type)
   * @return h cell outputs [time, bS, numUnits], that is per each time step (NUMERIC type)
   * @return hFinal final cell output [bS, numUnits] (NUMERIC type)
   */
  public SDVariable[] staticRnn(String[] names, SDVariable x, SDVariable Wx, SDVariable Wh,
      SDVariable b, SDVariable h0, SDVariable maxTimeStep) {
    SDValidation.validateNumerical("staticRnn", "x", x);
    SDValidation.validateNumerical("staticRnn", "Wx", Wx);
    SDValidation.validateNumerical("staticRnn", "Wh", Wh);
    SDValidation.validateNumerical("staticRnn", "b", b);
    if (h0 != null) {
      SDValidation.validateNumerical("staticRnn", "h0", h0);
    }
    if (maxTimeStep != null) {
      SDValidation.validateNumerical("staticRnn", "maxTimeStep", maxTimeStep);
    }
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.StaticRnn(sd,x, Wx, Wh, b, h0, maxTimeStep).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * The Elman RNN cell, time-major only. h_t = tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU]).
   *
   * @param x input [time, bS, nIn] (NUMERIC type)
   * @param Wx input-to-hidden weights, [nIn, numUnits] (NUMERIC type)
   * @param Wh hidden-to-hidden weights, [numUnits, numUnits] (NUMERIC type)
   * @param b biases, [2*numUnits] (NUMERIC type)
   * @return h cell outputs [time, bS, numUnits], that is per each time step (NUMERIC type)
   * @return hFinal final cell output [bS, numUnits] (NUMERIC type)
   */
  public SDVariable[] staticRnn(SDVariable x, SDVariable Wx, SDVariable Wh, SDVariable b) {
    SDValidation.validateNumerical("staticRnn", "x", x);
    SDValidation.validateNumerical("staticRnn", "Wx", Wx);
    SDValidation.validateNumerical("staticRnn", "Wh", Wh);
    SDValidation.validateNumerical("staticRnn", "b", b);
    return new org.nd4j.linalg.api.ops.impl.layers.recurrent.StaticRnn(sd,x, Wx, Wh, b, null, null).outputVariables();
  }

  /**
   * The Elman RNN cell, time-major only. h_t = tanh((x_t*Wx + b[0:nU]) + h_{t-1}*Wh + b[nU:2nU]).
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x input [time, bS, nIn] (NUMERIC type)
   * @param Wx input-to-hidden weights, [nIn, numUnits] (NUMERIC type)
   * @param Wh hidden-to-hidden weights, [numUnits, numUnits] (NUMERIC type)
   * @param b biases, [2*numUnits] (NUMERIC type)
   * @return h cell outputs [time, bS, numUnits], that is per each time step (NUMERIC type)
   * @return hFinal final cell output [bS, numUnits] (NUMERIC type)
   */
  public SDVariable[] staticRnn(String[] names, SDVariable x, SDVariable Wx, SDVariable Wh,
      SDVariable b) {
    SDValidation.validateNumerical("staticRnn", "x", x);
    SDValidation.validateNumerical("staticRnn", "Wx", Wx);
    SDValidation.validateNumerical("staticRnn", "Wh", Wh);
    SDValidation.validateNumerical("staticRnn", "b", b);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.layers.recurrent.StaticRnn(sd,x, Wx, Wh, b, null, null).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }
}
