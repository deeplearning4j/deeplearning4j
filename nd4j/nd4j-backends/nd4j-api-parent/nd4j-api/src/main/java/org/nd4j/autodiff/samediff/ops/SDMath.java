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
import org.nd4j.enums.PartitionMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.indexing.conditions.Condition;

public class SDMath extends SDOps {
  public SDMath(SameDiff sameDiff) {
    super(sameDiff);
  }

  /**
   * Clips tensor values to a maximum average L2-norm.
   *
   * @param x Input variable (NUMERIC type)
   * @param clipValue Value for clipping
   * @param dimensions Dimensions to reduce over (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable clipByAvgNorm(SDVariable x, double clipValue, long... dimensions) {
    SDValidation.validateNumerical("ClipByAvgNorm", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByAvgNorm(sd,x, clipValue, dimensions).outputVariable();
  }

  /**
   * Clips tensor values to a maximum average L2-norm.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param clipValue Value for clipping
   * @param dimensions Dimensions to reduce over (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable clipByAvgNorm(String name, SDVariable x, double clipValue, long... dimensions) {
    SDValidation.validateNumerical("ClipByAvgNorm", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByAvgNorm(sd,x, clipValue, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Looks up ids in a list of embedding tensors.
   *
   *
   * @param x Input tensor (NUMERIC type)
   * @param indices A Tensor containing the ids to be looked up. (INT type)
   * @param PartitionMode partition_mode == 0 - i.e. 'mod' , 1 - 'div'
   * @return output Shifted output (NUMERIC type)
   */
  public SDVariable embeddingLookup(SDVariable x, SDVariable[] indices,
      PartitionMode PartitionMode) {
    SDValidation.validateNumerical("EmbeddingLookup", "x", x);
    SDValidation.validateInteger("EmbeddingLookup", "indices", indices);
    Preconditions.checkArgument(indices.length >= 1, "indices has incorrect size/length. Expected: indices.length >= 1, got %s", indices.length);
    return new org.nd4j.linalg.api.ops.impl.shape.tensorops.EmbeddingLookup(sd,x, indices, PartitionMode).outputVariable();
  }

  /**
   * Looks up ids in a list of embedding tensors.
   *
   *
   * @param name name May be null. Name for the output variable
   * @param x Input tensor (NUMERIC type)
   * @param indices A Tensor containing the ids to be looked up. (INT type)
   * @param PartitionMode partition_mode == 0 - i.e. 'mod' , 1 - 'div'
   * @return output Shifted output (NUMERIC type)
   */
  public SDVariable embeddingLookup(String name, SDVariable x, SDVariable[] indices,
      PartitionMode PartitionMode) {
    SDValidation.validateNumerical("EmbeddingLookup", "x", x);
    SDValidation.validateInteger("EmbeddingLookup", "indices", indices);
    Preconditions.checkArgument(indices.length >= 1, "indices has incorrect size/length. Expected: indices.length >= 1, got %s", indices.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.tensorops.EmbeddingLookup(sd,x, indices, PartitionMode).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Return array of max elements indices with along tensor dimensions
   *
   * @param x Input tensor (NUMERIC type)
   * @param dataType Data type
   * @return output Array max elements indices with along dimensions. (INT type)
   */
  public SDVariable mergeMaxIndex(SDVariable[] x, DataType dataType) {
    SDValidation.validateNumerical("MergeMaxIndex", "x", x);
    Preconditions.checkArgument(x.length >= 1, "x has incorrect size/length. Expected: x.length >= 1, got %s", x.length);
    return new org.nd4j.linalg.api.ops.impl.shape.MergeMaxIndex(sd,x, dataType).outputVariable();
  }

  /**
   * Return array of max elements indices with along tensor dimensions
   *
   * @param name name May be null. Name for the output variable
   * @param x Input tensor (NUMERIC type)
   * @param dataType Data type
   * @return output Array max elements indices with along dimensions. (INT type)
   */
  public SDVariable mergeMaxIndex(String name, SDVariable[] x, DataType dataType) {
    SDValidation.validateNumerical("MergeMaxIndex", "x", x);
    Preconditions.checkArgument(x.length >= 1, "x has incorrect size/length. Expected: x.length >= 1, got %s", x.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.MergeMaxIndex(sd,x, dataType).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Return array of max elements indices with along tensor dimensions
   *
   * @param x Input tensor (NUMERIC type)
   * @return output Array max elements indices with along dimensions. (INT type)
   */
  public SDVariable mergeMaxIndex(SDVariable... x) {
    SDValidation.validateNumerical("MergeMaxIndex", "x", x);
    Preconditions.checkArgument(x.length >= 1, "x has incorrect size/length. Expected: x.length >= 1, got %s", x.length);
    return new org.nd4j.linalg.api.ops.impl.shape.MergeMaxIndex(sd,x, DataType.INT).outputVariable();
  }

  /**
   * Return array of max elements indices with along tensor dimensions
   *
   * @param name name May be null. Name for the output variable
   * @param x Input tensor (NUMERIC type)
   * @return output Array max elements indices with along dimensions. (INT type)
   */
  public SDVariable mergeMaxIndex(String name, SDVariable... x) {
    SDValidation.validateNumerical("MergeMaxIndex", "x", x);
    Preconditions.checkArgument(x.length >= 1, "x has incorrect size/length. Expected: x.length >= 1, got %s", x.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.MergeMaxIndex(sd,x, DataType.INT).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise absolute value operation: out = abs(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable abs(SDVariable x) {
    SDValidation.validateNumerical("abs", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.same.Abs(sd,x).outputVariable();
  }

  /**
   * Elementwise absolute value operation: out = abs(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable abs(String name, SDVariable x) {
    SDValidation.validateNumerical("abs", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.same.Abs(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise acos (arccosine, inverse cosine) operation: out = arccos(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable acos(SDVariable x) {
    SDValidation.validateNumerical("acos", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.ACos(sd,x).outputVariable();
  }

  /**
   * Elementwise acos (arccosine, inverse cosine) operation: out = arccos(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable acos(String name, SDVariable x) {
    SDValidation.validateNumerical("acos", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.ACos(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise acosh (inverse hyperbolic cosine) function: out = acosh(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable acosh(SDVariable x) {
    SDValidation.validateNumerical("acosh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.ACosh(sd,x).outputVariable();
  }

  /**
   * Elementwise acosh (inverse hyperbolic cosine) function: out = acosh(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable acosh(String name, SDVariable x) {
    SDValidation.validateNumerical("acosh", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.ACosh(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Pairwise addition operation, out = x + y
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable add(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("add", "x", x);
    SDValidation.validateNumerical("add", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp(sd,x, y).outputVariable();
  }

  /**
   * Pairwise addition operation, out = x + y
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable add(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("add", "x", x);
    SDValidation.validateNumerical("add", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Scalar add operation, out = in + scalar
   *
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable add(SDVariable x, double value) {
    SDValidation.validateNumerical("add", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd(sd,x, value).outputVariable();
  }

  /**
   * Scalar add operation, out = in + scalar
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable add(String name, SDVariable x, double value) {
    SDValidation.validateNumerical("add", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd(sd,x, value).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Boolean AND operation: elementwise (x != 0) &amp;&amp; (y != 0)
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * Returns an array with values 1 where condition is satisfied, or value 0 otherwise.
   *
   * @param x Input 1 (BOOL type)
   * @param y Input 2 (BOOL type)
   * @return output INDArray with values 0 and 1 based on where the condition is satisfied (BOOL type)
   */
  public SDVariable and(SDVariable x, SDVariable y) {
    SDValidation.validateBool("and", "x", x);
    SDValidation.validateBool("and", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalAnd(sd,x, y).outputVariable();
  }

  /**
   * Boolean AND operation: elementwise (x != 0) &amp;&amp; (y != 0)
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * Returns an array with values 1 where condition is satisfied, or value 0 otherwise.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input 1 (BOOL type)
   * @param y Input 2 (BOOL type)
   * @return output INDArray with values 0 and 1 based on where the condition is satisfied (BOOL type)
   */
  public SDVariable and(String name, SDVariable x, SDVariable y) {
    SDValidation.validateBool("and", "x", x);
    SDValidation.validateBool("and", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalAnd(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise asin (arcsin, inverse sine) operation: out = arcsin(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable asin(SDVariable x) {
    SDValidation.validateNumerical("asin", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.ASin(sd,x).outputVariable();
  }

  /**
   * Elementwise asin (arcsin, inverse sine) operation: out = arcsin(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable asin(String name, SDVariable x) {
    SDValidation.validateNumerical("asin", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.ASin(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise asinh (inverse hyperbolic sine) function: out = asinh(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable asinh(SDVariable x) {
    SDValidation.validateNumerical("asinh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.ASinh(sd,x).outputVariable();
  }

  /**
   * Elementwise asinh (inverse hyperbolic sine) function: out = asinh(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable asinh(String name, SDVariable x) {
    SDValidation.validateNumerical("asinh", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.ASinh(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute sum array reduction operation, optionally along specified dimensions: out = sum(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable asum(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("asum", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.ASum(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Absolute sum array reduction operation, optionally along specified dimensions: out = sum(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable asum(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("asum", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.ASum(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute sum array reduction operation, optionally along specified dimensions: out = sum(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable asum(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("asum", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.ASum(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Absolute sum array reduction operation, optionally along specified dimensions: out = sum(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable asum(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("asum", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.ASum(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise atan (arctangent, inverse tangent) operation: out = arctangent(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable atan(SDVariable x) {
    SDValidation.validateNumerical("atan", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.ATan(sd,x).outputVariable();
  }

  /**
   * Elementwise atan (arctangent, inverse tangent) operation: out = arctangent(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable atan(String name, SDVariable x) {
    SDValidation.validateNumerical("atan", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.ATan(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise atan (arctangent, inverse tangent) operation: out = atan2(x,y).
   * Similar to atan(y/x) but sigts of x and y are used to determine the location of the result
   *
   * @param y Input Y variable (NUMERIC type)
   * @param x Input X variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable atan2(SDVariable y, SDVariable x) {
    SDValidation.validateNumerical("atan2", "y", y);
    SDValidation.validateNumerical("atan2", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.ATan2(sd,y, x).outputVariable();
  }

  /**
   * Elementwise atan (arctangent, inverse tangent) operation: out = atan2(x,y).
   * Similar to atan(y/x) but sigts of x and y are used to determine the location of the result
   *
   * @param name name May be null. Name for the output variable
   * @param y Input Y variable (NUMERIC type)
   * @param x Input X variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable atan2(String name, SDVariable y, SDVariable x) {
    SDValidation.validateNumerical("atan2", "y", y);
    SDValidation.validateNumerical("atan2", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.ATan2(sd,y, x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise atanh (inverse hyperbolic tangent) function: out = atanh(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable atanh(SDVariable x) {
    SDValidation.validateNumerical("atanh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.ATanh(sd,x).outputVariable();
  }

  /**
   * Elementwise atanh (inverse hyperbolic tangent) function: out = atanh(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable atanh(String name, SDVariable x) {
    SDValidation.validateNumerical("atanh", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.ATanh(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Bit shift operation
   *
   * @param x input (NUMERIC type)
   * @param shift shift value (NUMERIC type)
   * @return output shifted output (NUMERIC type)
   */
  public SDVariable bitShift(SDVariable x, SDVariable shift) {
    SDValidation.validateNumerical("bitShift", "x", x);
    SDValidation.validateNumerical("bitShift", "shift", shift);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.ShiftBits(sd,x, shift).outputVariable();
  }

  /**
   * Bit shift operation
   *
   * @param name name May be null. Name for the output variable
   * @param x input (NUMERIC type)
   * @param shift shift value (NUMERIC type)
   * @return output shifted output (NUMERIC type)
   */
  public SDVariable bitShift(String name, SDVariable x, SDVariable shift) {
    SDValidation.validateNumerical("bitShift", "x", x);
    SDValidation.validateNumerical("bitShift", "shift", shift);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.ShiftBits(sd,x, shift).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Right bit shift operation
   *
   * @param x Input tensor (NUMERIC type)
   * @param shift shift argument (NUMERIC type)
   * @return output shifted output (NUMERIC type)
   */
  public SDVariable bitShiftRight(SDVariable x, SDVariable shift) {
    SDValidation.validateNumerical("bitShiftRight", "x", x);
    SDValidation.validateNumerical("bitShiftRight", "shift", shift);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.RShiftBits(sd,x, shift).outputVariable();
  }

  /**
   * Right bit shift operation
   *
   * @param name name May be null. Name for the output variable
   * @param x Input tensor (NUMERIC type)
   * @param shift shift argument (NUMERIC type)
   * @return output shifted output (NUMERIC type)
   */
  public SDVariable bitShiftRight(String name, SDVariable x, SDVariable shift) {
    SDValidation.validateNumerical("bitShiftRight", "x", x);
    SDValidation.validateNumerical("bitShiftRight", "shift", shift);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.RShiftBits(sd,x, shift).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Cyclic bit shift operation
   *
   * @param x Input tensor (NUMERIC type)
   * @param shift shift argy=ument (NUMERIC type)
   * @return output shifted output (NUMERIC type)
   */
  public SDVariable bitShiftRotl(SDVariable x, SDVariable shift) {
    SDValidation.validateNumerical("bitShiftRotl", "x", x);
    SDValidation.validateNumerical("bitShiftRotl", "shift", shift);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicShiftBits(sd,x, shift).outputVariable();
  }

  /**
   * Cyclic bit shift operation
   *
   * @param name name May be null. Name for the output variable
   * @param x Input tensor (NUMERIC type)
   * @param shift shift argy=ument (NUMERIC type)
   * @return output shifted output (NUMERIC type)
   */
  public SDVariable bitShiftRotl(String name, SDVariable x, SDVariable shift) {
    SDValidation.validateNumerical("bitShiftRotl", "x", x);
    SDValidation.validateNumerical("bitShiftRotl", "shift", shift);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicShiftBits(sd,x, shift).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Cyclic right shift operation
   *
   * @param x Input tensor (NUMERIC type)
   * @param shift Shift argument (NUMERIC type)
   * @return output Shifted output (NUMERIC type)
   */
  public SDVariable bitShiftRotr(SDVariable x, SDVariable shift) {
    SDValidation.validateNumerical("bitShiftRotr", "x", x);
    SDValidation.validateNumerical("bitShiftRotr", "shift", shift);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicRShiftBits(sd,x, shift).outputVariable();
  }

  /**
   * Cyclic right shift operation
   *
   * @param name name May be null. Name for the output variable
   * @param x Input tensor (NUMERIC type)
   * @param shift Shift argument (NUMERIC type)
   * @return output Shifted output (NUMERIC type)
   */
  public SDVariable bitShiftRotr(String name, SDVariable x, SDVariable shift) {
    SDValidation.validateNumerical("bitShiftRotr", "x", x);
    SDValidation.validateNumerical("bitShiftRotr", "shift", shift);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicRShiftBits(sd,x, shift).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise ceiling function: out = ceil(x).
   * Rounds each value up to the nearest integer value (if not already an integer)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable ceil(SDVariable x) {
    SDValidation.validateNumerical("ceil", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.same.Ceil(sd,x).outputVariable();
  }

  /**
   * Element-wise ceiling function: out = ceil(x).
   * Rounds each value up to the nearest integer value (if not already an integer)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable ceil(String name, SDVariable x) {
    SDValidation.validateNumerical("ceil", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.same.Ceil(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Clipping by L2 norm, optionally along dimension(s)
   * if l2Norm(x,dimension) &lt; clipValue, then input is returned unmodified
   * Otherwise, out[i] = in[i] * clipValue / l2Norm(in, dimensions) where each value is clipped according
   * to the corresponding l2Norm along the specified dimensions
   *
   * @param x Input variable (NUMERIC type)
   * @param clipValue Clipping value (maximum l2 norm)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable clipByNorm(SDVariable x, double clipValue, long... dimensions) {
    SDValidation.validateNumerical("clipByNorm", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNorm(sd,x, clipValue, dimensions).outputVariable();
  }

  /**
   * Clipping by L2 norm, optionally along dimension(s)
   * if l2Norm(x,dimension) &lt; clipValue, then input is returned unmodified
   * Otherwise, out[i] = in[i] * clipValue / l2Norm(in, dimensions) where each value is clipped according
   * to the corresponding l2Norm along the specified dimensions
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param clipValue Clipping value (maximum l2 norm)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable clipByNorm(String name, SDVariable x, double clipValue, long... dimensions) {
    SDValidation.validateNumerical("clipByNorm", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNorm(sd,x, clipValue, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise clipping function:
   * out[i] = in[i] if in[i] &gt;= clipValueMin and in[i] &lt;= clipValueMax
   * out[i] = clipValueMin if in[i] &lt; clipValueMin
   * out[i] = clipValueMax if in[i] &gt; clipValueMax
   *
   * @param x Input variable (NUMERIC type)
   * @param clipValueMin Minimum value for clipping
   * @param clipValueMax Maximum value for clipping
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable clipByValue(SDVariable x, double clipValueMin, double clipValueMax) {
    SDValidation.validateNumerical("clipByValue", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByValue(sd,x, clipValueMin, clipValueMax).outputVariable();
  }

  /**
   * Element-wise clipping function:
   * out[i] = in[i] if in[i] &gt;= clipValueMin and in[i] &lt;= clipValueMax
   * out[i] = clipValueMin if in[i] &lt; clipValueMin
   * out[i] = clipValueMax if in[i] &gt; clipValueMax
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param clipValueMin Minimum value for clipping
   * @param clipValueMax Maximum value for clipping
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable clipByValue(String name, SDVariable x, double clipValueMin,
      double clipValueMax) {
    SDValidation.validateNumerical("clipByValue", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByValue(sd,x, clipValueMin, clipValueMax).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Compute the 2d confusion matrix of size [numClasses, numClasses] from a pair of labels and predictions, both of
   * which are represented as integer values. This version assumes the number of classes is 1 + max(max(labels), max(pred))
   * For example, if labels = [0, 1, 1] and predicted = [0, 2, 1] then output is:
   * [1, 0, 0]
   * [0, 1, 1]
   * [0, 0, 0]
   *
   * @param labels Labels - 1D array of integer values representing label values (NUMERIC type)
   * @param pred Predictions - 1D array of integer values representing predictions. Same length as labels (NUMERIC type)
   * @param dataType Data type
   * @return output variable (2D, shape [numClasses, numClasses}) (NUMERIC type)
   */
  public SDVariable confusionMatrix(SDVariable labels, SDVariable pred, DataType dataType) {
    SDValidation.validateNumerical("confusionMatrix", "labels", labels);
    SDValidation.validateNumerical("confusionMatrix", "pred", pred);
    return new org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix(sd,labels, pred, dataType).outputVariable();
  }

  /**
   * Compute the 2d confusion matrix of size [numClasses, numClasses] from a pair of labels and predictions, both of
   * which are represented as integer values. This version assumes the number of classes is 1 + max(max(labels), max(pred))
   * For example, if labels = [0, 1, 1] and predicted = [0, 2, 1] then output is:
   * [1, 0, 0]
   * [0, 1, 1]
   * [0, 0, 0]
   *
   * @param name name May be null. Name for the output variable
   * @param labels Labels - 1D array of integer values representing label values (NUMERIC type)
   * @param pred Predictions - 1D array of integer values representing predictions. Same length as labels (NUMERIC type)
   * @param dataType Data type
   * @return output variable (2D, shape [numClasses, numClasses}) (NUMERIC type)
   */
  public SDVariable confusionMatrix(String name, SDVariable labels, SDVariable pred,
      DataType dataType) {
    SDValidation.validateNumerical("confusionMatrix", "labels", labels);
    SDValidation.validateNumerical("confusionMatrix", "pred", pred);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix(sd,labels, pred, dataType).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Compute the 2d confusion matrix of size [numClasses, numClasses] from a pair of labels and predictions, both of
   * which are represented as integer values.
   * For example, if labels = [0, 1, 1], predicted = [0, 2, 1], and numClasses=4 then output is:
   * [1, 0, 0, 0]
   * [0, 1, 1, 0]
   * [0, 0, 0, 0]
   * [0, 0, 0, 0]
   *
   * @param labels Labels - 1D array of integer values representing label values (NUMERIC type)
   * @param pred Predictions - 1D array of integer values representing predictions. Same length as labels (NUMERIC type)
   * @param numClasses Number of classes
   * @return output variable (2D, shape [numClasses, numClasses}) (NUMERIC type)
   */
  public SDVariable confusionMatrix(SDVariable labels, SDVariable pred, int numClasses) {
    SDValidation.validateNumerical("confusionMatrix", "labels", labels);
    SDValidation.validateNumerical("confusionMatrix", "pred", pred);
    return new org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix(sd,labels, pred, numClasses).outputVariable();
  }

  /**
   * Compute the 2d confusion matrix of size [numClasses, numClasses] from a pair of labels and predictions, both of
   * which are represented as integer values.
   * For example, if labels = [0, 1, 1], predicted = [0, 2, 1], and numClasses=4 then output is:
   * [1, 0, 0, 0]
   * [0, 1, 1, 0]
   * [0, 0, 0, 0]
   * [0, 0, 0, 0]
   *
   * @param name name May be null. Name for the output variable
   * @param labels Labels - 1D array of integer values representing label values (NUMERIC type)
   * @param pred Predictions - 1D array of integer values representing predictions. Same length as labels (NUMERIC type)
   * @param numClasses Number of classes
   * @return output variable (2D, shape [numClasses, numClasses}) (NUMERIC type)
   */
  public SDVariable confusionMatrix(String name, SDVariable labels, SDVariable pred,
      int numClasses) {
    SDValidation.validateNumerical("confusionMatrix", "labels", labels);
    SDValidation.validateNumerical("confusionMatrix", "pred", pred);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix(sd,labels, pred, numClasses).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Compute the 2d confusion matrix of size [numClasses, numClasses] from a pair of labels and predictions, both of
   * which are represented as integer values. This version assumes the number of classes is 1 + max(max(labels), max(pred))
   * For example, if labels = [0, 1, 1], predicted = [0, 2, 1] and weights = [1, 2, 3]
   * [1, 0, 0]
   * [0, 3, 2]
   * [0, 0, 0]
   *
   * @param labels Labels - 1D array of integer values representing label values (NUMERIC type)
   * @param pred Predictions - 1D array of integer values representing predictions. Same length as labels (NUMERIC type)
   * @param weights Weights - 1D array of values (may be real/decimal) representing the weight/contribution of each prediction. Must be same length as both labels and predictions arrays (NUMERIC type)
   * @return output variable (2D, shape [numClasses, numClasses}) (NUMERIC type)
   */
  public SDVariable confusionMatrix(SDVariable labels, SDVariable pred, SDVariable weights) {
    SDValidation.validateNumerical("confusionMatrix", "labels", labels);
    SDValidation.validateNumerical("confusionMatrix", "pred", pred);
    SDValidation.validateNumerical("confusionMatrix", "weights", weights);
    return new org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix(sd,labels, pred, weights).outputVariable();
  }

  /**
   * Compute the 2d confusion matrix of size [numClasses, numClasses] from a pair of labels and predictions, both of
   * which are represented as integer values. This version assumes the number of classes is 1 + max(max(labels), max(pred))
   * For example, if labels = [0, 1, 1], predicted = [0, 2, 1] and weights = [1, 2, 3]
   * [1, 0, 0]
   * [0, 3, 2]
   * [0, 0, 0]
   *
   * @param name name May be null. Name for the output variable
   * @param labels Labels - 1D array of integer values representing label values (NUMERIC type)
   * @param pred Predictions - 1D array of integer values representing predictions. Same length as labels (NUMERIC type)
   * @param weights Weights - 1D array of values (may be real/decimal) representing the weight/contribution of each prediction. Must be same length as both labels and predictions arrays (NUMERIC type)
   * @return output variable (2D, shape [numClasses, numClasses}) (NUMERIC type)
   */
  public SDVariable confusionMatrix(String name, SDVariable labels, SDVariable pred,
      SDVariable weights) {
    SDValidation.validateNumerical("confusionMatrix", "labels", labels);
    SDValidation.validateNumerical("confusionMatrix", "pred", pred);
    SDValidation.validateNumerical("confusionMatrix", "weights", weights);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix(sd,labels, pred, weights).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Compute the 2d confusion matrix of size [numClasses, numClasses] from a pair of labels and predictions, both of
   * which are represented as integer values.
   * For example, if labels = [0, 1, 1], predicted = [0, 2, 1], numClasses = 4, and weights = [1, 2, 3]
   * [1, 0, 0, 0]
   * [0, 3, 2, 0]
   * [0, 0, 0, 0]
   * [0, 0, 0, 0]
   *
   * @param labels Labels - 1D array of integer values representing label values (NUMERIC type)
   * @param pred Predictions - 1D array of integer values representing predictions. Same length as labels (NUMERIC type)
   * @param weights Weights - 1D array of values (may be real/decimal) representing the weight/contribution of each prediction. Must be same length as both labels and predictions arrays (NUMERIC type)
   * @param numClasses
   * @return output Output variable (2D, shape [numClasses, numClasses}) (NUMERIC type)
   */
  public SDVariable confusionMatrix(SDVariable labels, SDVariable pred, SDVariable weights,
      int numClasses) {
    SDValidation.validateNumerical("confusionMatrix", "labels", labels);
    SDValidation.validateNumerical("confusionMatrix", "pred", pred);
    SDValidation.validateNumerical("confusionMatrix", "weights", weights);
    return new org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix(sd,labels, pred, weights, numClasses).outputVariable();
  }

  /**
   * Compute the 2d confusion matrix of size [numClasses, numClasses] from a pair of labels and predictions, both of
   * which are represented as integer values.
   * For example, if labels = [0, 1, 1], predicted = [0, 2, 1], numClasses = 4, and weights = [1, 2, 3]
   * [1, 0, 0, 0]
   * [0, 3, 2, 0]
   * [0, 0, 0, 0]
   * [0, 0, 0, 0]
   *
   * @param name name May be null. Name for the output variable
   * @param labels Labels - 1D array of integer values representing label values (NUMERIC type)
   * @param pred Predictions - 1D array of integer values representing predictions. Same length as labels (NUMERIC type)
   * @param weights Weights - 1D array of values (may be real/decimal) representing the weight/contribution of each prediction. Must be same length as both labels and predictions arrays (NUMERIC type)
   * @param numClasses
   * @return output Output variable (2D, shape [numClasses, numClasses}) (NUMERIC type)
   */
  public SDVariable confusionMatrix(String name, SDVariable labels, SDVariable pred,
      SDVariable weights, int numClasses) {
    SDValidation.validateNumerical("confusionMatrix", "labels", labels);
    SDValidation.validateNumerical("confusionMatrix", "pred", pred);
    SDValidation.validateNumerical("confusionMatrix", "weights", weights);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix(sd,labels, pred, weights, numClasses).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise cosine operation: out = cos(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cos(SDVariable x) {
    SDValidation.validateNumerical("cos", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Cos(sd,x).outputVariable();
  }

  /**
   * Elementwise cosine operation: out = cos(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cos(String name, SDVariable x) {
    SDValidation.validateNumerical("cos", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Cos(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise cosh (hyperbolic cosine) operation: out = cosh(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cosh(SDVariable x) {
    SDValidation.validateNumerical("cosh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Cosh(sd,x).outputVariable();
  }

  /**
   * Elementwise cosh (hyperbolic cosine) operation: out = cosh(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cosh(String name, SDVariable x) {
    SDValidation.validateNumerical("cosh", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Cosh(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Cosine distance reduction operation. The output contains the cosine distance for each
   * tensor/subset along the specified dimensions:
   * out = 1.0 - cosineSimilarity(x,y)
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cosineDistance(SDVariable x, SDVariable y, boolean keepDims, boolean isComplex,
      long... dimensions) {
    SDValidation.validateNumerical("cosineDistance", "x", x);
    SDValidation.validateNumerical("cosineDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.CosineDistance(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
  }

  /**
   * Cosine distance reduction operation. The output contains the cosine distance for each
   * tensor/subset along the specified dimensions:
   * out = 1.0 - cosineSimilarity(x,y)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cosineDistance(String name, SDVariable x, SDVariable y, boolean keepDims,
      boolean isComplex, long... dimensions) {
    SDValidation.validateNumerical("cosineDistance", "x", x);
    SDValidation.validateNumerical("cosineDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.CosineDistance(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Cosine distance reduction operation. The output contains the cosine distance for each
   * tensor/subset along the specified dimensions:
   * out = 1.0 - cosineSimilarity(x,y)
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cosineDistance(SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("cosineDistance", "x", x);
    SDValidation.validateNumerical("cosineDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.CosineDistance(sd,x, y, false, false, dimensions).outputVariable();
  }

  /**
   * Cosine distance reduction operation. The output contains the cosine distance for each
   * tensor/subset along the specified dimensions:
   * out = 1.0 - cosineSimilarity(x,y)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cosineDistance(String name, SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("cosineDistance", "x", x);
    SDValidation.validateNumerical("cosineDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.CosineDistance(sd,x, y, false, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Cosine similarity pairwise reduction operation. The output contains the cosine similarity for each tensor/subset
   * along the specified dimensions:
   * out = (sum_i x[i] * y[i]) / ( sqrt(sum_i x[i]^2) * sqrt(sum_i y[i]^2)
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cosineSimilarity(SDVariable x, SDVariable y, boolean keepDims,
      boolean isComplex, long... dimensions) {
    SDValidation.validateNumerical("cosineSimilarity", "x", x);
    SDValidation.validateNumerical("cosineSimilarity", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.CosineSimilarity(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
  }

  /**
   * Cosine similarity pairwise reduction operation. The output contains the cosine similarity for each tensor/subset
   * along the specified dimensions:
   * out = (sum_i x[i] * y[i]) / ( sqrt(sum_i x[i]^2) * sqrt(sum_i y[i]^2)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cosineSimilarity(String name, SDVariable x, SDVariable y, boolean keepDims,
      boolean isComplex, long... dimensions) {
    SDValidation.validateNumerical("cosineSimilarity", "x", x);
    SDValidation.validateNumerical("cosineSimilarity", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.CosineSimilarity(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Cosine similarity pairwise reduction operation. The output contains the cosine similarity for each tensor/subset
   * along the specified dimensions:
   * out = (sum_i x[i] * y[i]) / ( sqrt(sum_i x[i]^2) * sqrt(sum_i y[i]^2)
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cosineSimilarity(SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("cosineSimilarity", "x", x);
    SDValidation.validateNumerical("cosineSimilarity", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.CosineSimilarity(sd,x, y, false, false, dimensions).outputVariable();
  }

  /**
   * Cosine similarity pairwise reduction operation. The output contains the cosine similarity for each tensor/subset
   * along the specified dimensions:
   * out = (sum_i x[i] * y[i]) / ( sqrt(sum_i x[i]^2) * sqrt(sum_i y[i]^2)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cosineSimilarity(String name, SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("cosineSimilarity", "x", x);
    SDValidation.validateNumerical("cosineSimilarity", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.CosineSimilarity(sd,x, y, false, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Count non zero array reduction operation, optionally along specified dimensions: out = count(x != 0)
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable countNonZero(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("countNonZero", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Count non zero array reduction operation, optionally along specified dimensions: out = count(x != 0)
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable countNonZero(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("countNonZero", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Count non zero array reduction operation, optionally along specified dimensions: out = count(x != 0)
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable countNonZero(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("countNonZero", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Count non zero array reduction operation, optionally along specified dimensions: out = count(x != 0)
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable countNonZero(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("countNonZero", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Count zero array reduction operation, optionally along specified dimensions: out = count(x == 0)
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable countZero(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("countZero", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.longer.CountZero(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Count zero array reduction operation, optionally along specified dimensions: out = count(x == 0)
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable countZero(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("countZero", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.longer.CountZero(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Count zero array reduction operation, optionally along specified dimensions: out = count(x == 0)
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable countZero(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("countZero", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.longer.CountZero(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Count zero array reduction operation, optionally along specified dimensions: out = count(x == 0)
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable countZero(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("countZero", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.longer.CountZero(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Returns the pair-wise cross product of equal size arrays a and b: a x b = ||a||x||b|| sin(theta).
   * Can take rank 1 or above inputs (of equal shapes), but note that the last dimension must have dimension 3
   *
   * @param a First input (NUMERIC type)
   * @param b Second input (NUMERIC type)
   * @return output Element-wise cross product (NUMERIC type)
   */
  public SDVariable cross(SDVariable a, SDVariable b) {
    SDValidation.validateNumerical("cross", "a", a);
    SDValidation.validateNumerical("cross", "b", b);
    return new org.nd4j.linalg.api.ops.impl.shape.Cross(sd,a, b).outputVariable();
  }

  /**
   * Returns the pair-wise cross product of equal size arrays a and b: a x b = ||a||x||b|| sin(theta).
   * Can take rank 1 or above inputs (of equal shapes), but note that the last dimension must have dimension 3
   *
   * @param name name May be null. Name for the output variable
   * @param a First input (NUMERIC type)
   * @param b Second input (NUMERIC type)
   * @return output Element-wise cross product (NUMERIC type)
   */
  public SDVariable cross(String name, SDVariable a, SDVariable b) {
    SDValidation.validateNumerical("cross", "a", a);
    SDValidation.validateNumerical("cross", "b", b);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.Cross(sd,a, b).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise cube function: out = x^3
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cube(SDVariable x) {
    SDValidation.validateNumerical("cube", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.same.Cube(sd,x).outputVariable();
  }

  /**
   * Element-wise cube function: out = x^3
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable cube(String name, SDVariable x) {
    SDValidation.validateNumerical("cube", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.same.Cube(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Returns an output variable with diagonal values equal to the specified values; off-diagonal values will be set to 0
   * For example, if input = [1,2,3], then output is given by:
   * [ 1, 0, 0]
   * [ 0, 2, 0]
   * [ 0, 0, 3]
   *
   * Higher input ranks are also supported: if input has shape [a,...,R-1] then output[i,...,k,i,...,k] = input[i,...,k].
   * i.e., for input rank R, output has rank 2R
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable diag(SDVariable x) {
    SDValidation.validateNumerical("diag", "x", x);
    return new org.nd4j.linalg.api.ops.impl.shape.Diag(sd,x).outputVariable();
  }

  /**
   * Returns an output variable with diagonal values equal to the specified values; off-diagonal values will be set to 0
   * For example, if input = [1,2,3], then output is given by:
   * [ 1, 0, 0]
   * [ 0, 2, 0]
   * [ 0, 0, 3]
   *
   * Higher input ranks are also supported: if input has shape [a,...,R-1] then output[i,...,k,i,...,k] = input[i,...,k].
   * i.e., for input rank R, output has rank 2R
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable diag(String name, SDVariable x) {
    SDValidation.validateNumerical("diag", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.Diag(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Extract the diagonal part from the input array.
   * If input is
   * [ 1, 0, 0]
   * [ 0, 2, 0]
   * [ 0, 0, 3]
   * then output is [1, 2, 3].
   * Supports higher dimensions: in general, out[i,...,k] = in[i,...,k,i,...,k]
   *
   * @param x Input variable (NUMERIC type)
   * @return output Diagonal part of the input (NUMERIC type)
   */
  public SDVariable diagPart(SDVariable x) {
    SDValidation.validateNumerical("diagPart", "x", x);
    return new org.nd4j.linalg.api.ops.impl.shape.DiagPart(sd,x).outputVariable();
  }

  /**
   * Extract the diagonal part from the input array.
   * If input is
   * [ 1, 0, 0]
   * [ 0, 2, 0]
   * [ 0, 0, 3]
   * then output is [1, 2, 3].
   * Supports higher dimensions: in general, out[i,...,k] = in[i,...,k,i,...,k]
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Diagonal part of the input (NUMERIC type)
   */
  public SDVariable diagPart(String name, SDVariable x) {
    SDValidation.validateNumerical("diagPart", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.DiagPart(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise digamma function: out = digamma(x) = d/dx(log(Gamma(x)))
   *
   * @param x Input tensor (NUMERIC type)
   * @return output Output tensor (FLOATING_POINT type)
   */
  public SDVariable digamma(SDVariable x) {
    SDValidation.validateNumerical("digamma", "x", x);
    return new org.nd4j.linalg.api.ops.custom.Digamma(sd,x).outputVariable();
  }

  /**
   * Elementwise digamma function: out = digamma(x) = d/dx(log(Gamma(x)))
   *
   * @param name name May be null. Name for the output variable
   * @param x Input tensor (NUMERIC type)
   * @return output Output tensor (FLOATING_POINT type)
   */
  public SDVariable digamma(String name, SDVariable x) {
    SDValidation.validateNumerical("digamma", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.custom.Digamma(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Pairwise division operation, out = x / y
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable div(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("div", "x", x);
    SDValidation.validateNumerical("div", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.DivOp(sd,x, y).outputVariable();
  }

  /**
   * Pairwise division operation, out = x / y
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable div(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("div", "x", x);
    SDValidation.validateNumerical("div", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.DivOp(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Scalar division operation, out = in / scalar
   *
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable div(SDVariable x, double value) {
    SDValidation.validateNumerical("div", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.ScalarDivision(sd,x, value).outputVariable();
  }

  /**
   * Scalar division operation, out = in / scalar
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable div(String name, SDVariable x, double value) {
    SDValidation.validateNumerical("div", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.ScalarDivision(sd,x, value).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Entropy reduction: -sum(x * log(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable entropy(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("entropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Entropy(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Entropy reduction: -sum(x * log(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable entropy(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("entropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Entropy(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Entropy reduction: -sum(x * log(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable entropy(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("entropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Entropy(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Entropy reduction: -sum(x * log(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable entropy(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("entropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Entropy(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise Gaussian error function - out = erf(in)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable erf(SDVariable x) {
    SDValidation.validateNumerical("erf", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Erf(sd,x).outputVariable();
  }

  /**
   * Element-wise Gaussian error function - out = erf(in)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable erf(String name, SDVariable x) {
    SDValidation.validateNumerical("erf", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Erf(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise complementary Gaussian error function - out = erfc(in) = 1 - erf(in)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable erfc(SDVariable x) {
    SDValidation.validateNumerical("erfc", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Erfc(sd,x).outputVariable();
  }

  /**
   * Element-wise complementary Gaussian error function - out = erfc(in) = 1 - erf(in)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable erfc(String name, SDVariable x) {
    SDValidation.validateNumerical("erfc", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Erfc(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Euclidean distance (l2 norm, l2 distance) reduction operation. The output contains the Euclidean distance for each
   * tensor/subset along the specified dimensions:
   * out = sqrt( sum_i (x[i] - y[i])^2 )
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable euclideanDistance(SDVariable x, SDVariable y, boolean keepDims,
      boolean isComplex, long... dimensions) {
    SDValidation.validateNumerical("euclideanDistance", "x", x);
    SDValidation.validateNumerical("euclideanDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
  }

  /**
   * Euclidean distance (l2 norm, l2 distance) reduction operation. The output contains the Euclidean distance for each
   * tensor/subset along the specified dimensions:
   * out = sqrt( sum_i (x[i] - y[i])^2 )
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable euclideanDistance(String name, SDVariable x, SDVariable y, boolean keepDims,
      boolean isComplex, long... dimensions) {
    SDValidation.validateNumerical("euclideanDistance", "x", x);
    SDValidation.validateNumerical("euclideanDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Euclidean distance (l2 norm, l2 distance) reduction operation. The output contains the Euclidean distance for each
   * tensor/subset along the specified dimensions:
   * out = sqrt( sum_i (x[i] - y[i])^2 )
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable euclideanDistance(SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("euclideanDistance", "x", x);
    SDValidation.validateNumerical("euclideanDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance(sd,x, y, false, false, dimensions).outputVariable();
  }

  /**
   * Euclidean distance (l2 norm, l2 distance) reduction operation. The output contains the Euclidean distance for each
   * tensor/subset along the specified dimensions:
   * out = sqrt( sum_i (x[i] - y[i])^2 )
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable euclideanDistance(String name, SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("euclideanDistance", "x", x);
    SDValidation.validateNumerical("euclideanDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance(sd,x, y, false, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise exponent function: out = exp(x) = 2.71828...^x
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable exp(SDVariable x) {
    SDValidation.validateNumerical("exp", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Exp(sd,x).outputVariable();
  }

  /**
   * Elementwise exponent function: out = exp(x) = 2.71828...^x
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable exp(String name, SDVariable x) {
    SDValidation.validateNumerical("exp", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Exp(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise 1.0 - exponent function: out = 1.0 - exp(x) = 1.0 - 2.71828...^x
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable expm1(SDVariable x) {
    SDValidation.validateNumerical("expm1", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Expm1(sd,x).outputVariable();
  }

  /**
   * Elementwise 1.0 - exponent function: out = 1.0 - exp(x) = 1.0 - 2.71828...^x
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable expm1(String name, SDVariable x) {
    SDValidation.validateNumerical("expm1", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Expm1(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Generate an identity matrix with the specified number of rows and columns.
   *
   * @param rows Number of rows
   * @return output Identity matrix (NUMERIC type)
   */
  public SDVariable eye(int rows) {
    return new org.nd4j.linalg.api.ops.impl.shape.Eye(sd,rows).outputVariable();
  }

  /**
   * Generate an identity matrix with the specified number of rows and columns.
   *
   * @param name name May be null. Name for the output variable
   * @param rows Number of rows
   * @return output Identity matrix (NUMERIC type)
   */
  public SDVariable eye(String name, int rows) {
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.Eye(sd,rows).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * As per eye(String, int, int, DataType) but with the default datatype, Eye.DEFAULT_DTYPE
   *
   * @param rows Number of rows
   * @param cols Number of columns
   * @return output  (NUMERIC type)
   */
  public SDVariable eye(int rows, int cols) {
    return new org.nd4j.linalg.api.ops.impl.shape.Eye(sd,rows, cols).outputVariable();
  }

  /**
   * As per eye(String, int, int, DataType) but with the default datatype, Eye.DEFAULT_DTYPE
   *
   * @param name name May be null. Name for the output variable
   * @param rows Number of rows
   * @param cols Number of columns
   * @return output  (NUMERIC type)
   */
  public SDVariable eye(String name, int rows, int cols) {
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.Eye(sd,rows, cols).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Generate an identity matrix with the specified number of rows and columns
   * Example:
   * <pre>
   * {@code INDArray eye = eye(3,2)
   * eye:
   * [ 1, 0]
   * [ 0, 1]
   * [ 0, 0]}
   * </pre>
   *
   * @param rows Number of rows
   * @param cols Number of columns
   * @param dataType Data type
   * @param dimensions  (Size: AtLeast(min=0))
   * @return output Identity matrix (NUMERIC type)
   */
  public SDVariable eye(int rows, int cols, DataType dataType, long... dimensions) {
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.shape.Eye(sd,rows, cols, dataType, dimensions).outputVariable();
  }

  /**
   * Generate an identity matrix with the specified number of rows and columns
   * Example:
   * <pre>
   * {@code INDArray eye = eye(3,2)
   * eye:
   * [ 1, 0]
   * [ 0, 1]
   * [ 0, 0]}
   * </pre>
   *
   * @param name name May be null. Name for the output variable
   * @param rows Number of rows
   * @param cols Number of columns
   * @param dataType Data type
   * @param dimensions  (Size: AtLeast(min=0))
   * @return output Identity matrix (NUMERIC type)
   */
  public SDVariable eye(String name, int rows, int cols, DataType dataType, long... dimensions) {
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.Eye(sd,rows, cols, dataType, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * As per eye(int, int) bit with the number of rows/columns specified as scalar INDArrays
   *
   * @param rows Number of rows (INT type)
   * @param cols Number of columns (INT type)
   * @return output Identity matrix (NUMERIC type)
   */
  public SDVariable eye(SDVariable rows, SDVariable cols) {
    SDValidation.validateInteger("eye", "rows", rows);
    SDValidation.validateInteger("eye", "cols", cols);
    return new org.nd4j.linalg.api.ops.impl.shape.Eye(sd,rows, cols).outputVariable();
  }

  /**
   * As per eye(int, int) bit with the number of rows/columns specified as scalar INDArrays
   *
   * @param name name May be null. Name for the output variable
   * @param rows Number of rows (INT type)
   * @param cols Number of columns (INT type)
   * @return output Identity matrix (NUMERIC type)
   */
  public SDVariable eye(String name, SDVariable rows, SDVariable cols) {
    SDValidation.validateInteger("eye", "rows", rows);
    SDValidation.validateInteger("eye", "cols", cols);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.Eye(sd,rows, cols).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * As per eye(String, int) but with the number of rows specified as a scalar INDArray
   *
   * @param rows Number of rows (INT type)
   * @return output SDVaribable identity matrix (NUMERIC type)
   */
  public SDVariable eye(SDVariable rows) {
    SDValidation.validateInteger("eye", "rows", rows);
    return new org.nd4j.linalg.api.ops.impl.shape.Eye(sd,rows).outputVariable();
  }

  /**
   * As per eye(String, int) but with the number of rows specified as a scalar INDArray
   *
   * @param name name May be null. Name for the output variable
   * @param rows Number of rows (INT type)
   * @return output SDVaribable identity matrix (NUMERIC type)
   */
  public SDVariable eye(String name, SDVariable rows) {
    SDValidation.validateInteger("eye", "rows", rows);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.Eye(sd,rows).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * First index reduction operation.
   * Returns a variable that contains the index of the first element that matches the specified condition (for each
   * slice along the specified dimensions)
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param in Input variable (NUMERIC type)
   * @param condition Condition to check on input variable
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable firstIndex(SDVariable in, Condition condition, long... dimensions) {
    SDValidation.validateNumerical("firstIndex", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex(sd,in, false, condition, dimensions).outputVariable();
  }

  /**
   * First index reduction operation.
   * Returns a variable that contains the index of the first element that matches the specified condition (for each
   * slice along the specified dimensions)
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param condition Condition to check on input variable
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable firstIndex(String name, SDVariable in, Condition condition,
      long... dimensions) {
    SDValidation.validateNumerical("firstIndex", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex(sd,in, false, condition, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * First index reduction operation.
   * Returns a variable that contains the index of the first element that matches the specified condition (for each
   * slice along the specified dimensions)
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param in Input variable (NUMERIC type)
   * @param condition Condition to check on input variable
   * @param keepDims If true: keep the dimensions that are reduced on (as length 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable firstIndex(SDVariable in, Condition condition, boolean keepDims,
      long... dimensions) {
    SDValidation.validateNumerical("firstIndex", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex(sd,in, keepDims, condition, dimensions).outputVariable();
  }

  /**
   * First index reduction operation.
   * Returns a variable that contains the index of the first element that matches the specified condition (for each
   * slice along the specified dimensions)
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param condition Condition to check on input variable
   * @param keepDims If true: keep the dimensions that are reduced on (as length 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable firstIndex(String name, SDVariable in, Condition condition, boolean keepDims,
      long... dimensions) {
    SDValidation.validateNumerical("firstIndex", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex(sd,in, keepDims, condition, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise floor function: out = floor(x).
   * Rounds each value down to the nearest integer value (if not already an integer)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable floor(SDVariable x) {
    SDValidation.validateNumerical("floor", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.same.Floor(sd,x).outputVariable();
  }

  /**
   * Element-wise floor function: out = floor(x).
   * Rounds each value down to the nearest integer value (if not already an integer)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable floor(String name, SDVariable x) {
    SDValidation.validateNumerical("floor", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.same.Floor(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Pairwise floor division operation, out = floor(x / y)
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable floorDiv(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("floorDiv", "x", x);
    SDValidation.validateNumerical("floorDiv", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorDivOp(sd,x, y).outputVariable();
  }

  /**
   * Pairwise floor division operation, out = floor(x / y)
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable floorDiv(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("floorDiv", "x", x);
    SDValidation.validateNumerical("floorDiv", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorDivOp(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Pairwise Modulus division operation
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable floorMod(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("floorMod", "x", x);
    SDValidation.validateNumerical("floorMod", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorModOp(sd,x, y).outputVariable();
  }

  /**
   * Pairwise Modulus division operation
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable floorMod(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("floorMod", "x", x);
    SDValidation.validateNumerical("floorMod", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorModOp(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Scalar floor modulus operation
   *
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable floorMod(SDVariable x, double value) {
    SDValidation.validateNumerical("floorMod", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.ScalarFMod(sd,x, value).outputVariable();
  }

  /**
   * Scalar floor modulus operation
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable floorMod(String name, SDVariable x, double value) {
    SDValidation.validateNumerical("floorMod", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.ScalarFMod(sd,x, value).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Hamming distance reduction operation. The output contains the cosine distance for each
   * tensor/subset along the specified dimensions:
   * out = count( x[i] != y[i] )
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable hammingDistance(SDVariable x, SDVariable y, boolean keepDims, boolean isComplex,
      long... dimensions) {
    SDValidation.validateNumerical("hammingDistance", "x", x);
    SDValidation.validateNumerical("hammingDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.HammingDistance(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
  }

  /**
   * Hamming distance reduction operation. The output contains the cosine distance for each
   * tensor/subset along the specified dimensions:
   * out = count( x[i] != y[i] )
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable hammingDistance(String name, SDVariable x, SDVariable y, boolean keepDims,
      boolean isComplex, long... dimensions) {
    SDValidation.validateNumerical("hammingDistance", "x", x);
    SDValidation.validateNumerical("hammingDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.HammingDistance(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Hamming distance reduction operation. The output contains the cosine distance for each
   * tensor/subset along the specified dimensions:
   * out = count( x[i] != y[i] )
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable hammingDistance(SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("hammingDistance", "x", x);
    SDValidation.validateNumerical("hammingDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.HammingDistance(sd,x, y, false, false, dimensions).outputVariable();
  }

  /**
   * Hamming distance reduction operation. The output contains the cosine distance for each
   * tensor/subset along the specified dimensions:
   * out = count( x[i] != y[i] )
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable hammingDistance(String name, SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("hammingDistance", "x", x);
    SDValidation.validateNumerical("hammingDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.HammingDistance(sd,x, y, false, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Index of the max absolute value: argmax(abs(in))
   * see argmax(String, INDArray, boolean, int...)
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable iamax(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("iamax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Index of the max absolute value: argmax(abs(in))
   * see argmax(String, INDArray, boolean, int...)
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable iamax(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("iamax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Index of the max absolute value: argmax(abs(in))
   * see argmax(String, INDArray, boolean, int...)
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as length 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable iamax(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("iamax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Index of the max absolute value: argmax(abs(in))
   * see argmax(String, INDArray, boolean, int...)
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as length 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable iamax(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("iamax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Index of the min absolute value: argmin(abs(in))
   * see argmin(String, INDArray, boolean, int...)
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable iamin(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("iamin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Index of the min absolute value: argmin(abs(in))
   * see argmin(String, INDArray, boolean, int...)
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable iamin(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("iamin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Index of the min absolute value: argmin(abs(in))
   * see argmin(String, INDArray, boolean, int...)
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as length 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable iamin(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("iamin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Index of the min absolute value: argmin(abs(in))
   * see argmin(String, INDArray, boolean, int...)
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as length 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable iamin(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("iamin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Is finite operation: elementwise isFinite(x)
   * Returns an array with the same shape/size as the input, with values 1 where condition is satisfied, or
   * value 0 otherwise
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable isFinite(SDVariable x) {
    SDValidation.validateNumerical("isFinite", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.bool.IsFinite(sd,x).outputVariable();
  }

  /**
   * Is finite operation: elementwise isFinite(x)
   * Returns an array with the same shape/size as the input, with values 1 where condition is satisfied, or
   * value 0 otherwise
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable isFinite(String name, SDVariable x) {
    SDValidation.validateNumerical("isFinite", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.bool.IsFinite(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Is infinite operation: elementwise isInfinite(x)
   * Returns an array with the same shape/size as the input, with values 1 where condition is satisfied, or
   * value 0 otherwise
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable isInfinite(SDVariable x) {
    SDValidation.validateNumerical("isInfinite", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.bool.IsInf(sd,x).outputVariable();
  }

  /**
   * Is infinite operation: elementwise isInfinite(x)
   * Returns an array with the same shape/size as the input, with values 1 where condition is satisfied, or
   * value 0 otherwise
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable isInfinite(String name, SDVariable x) {
    SDValidation.validateNumerical("isInfinite", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.bool.IsInf(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Is maximum operation: elementwise x == max(x)
   * Returns an array with the same shape/size as the input, with values 1 where condition is satisfied, or
   * value 0 otherwise
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable isMax(SDVariable x) {
    SDValidation.validateNumerical("isMax", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.any.IsMax(sd,x).outputVariable();
  }

  /**
   * Is maximum operation: elementwise x == max(x)
   * Returns an array with the same shape/size as the input, with values 1 where condition is satisfied, or
   * value 0 otherwise
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable isMax(String name, SDVariable x) {
    SDValidation.validateNumerical("isMax", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.any.IsMax(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Is Not a Number operation: elementwise isNaN(x)
   * Returns an array with the same shape/size as the input, with values 1 where condition is satisfied, or
   * value 0 otherwise
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable isNaN(SDVariable x) {
    SDValidation.validateNumerical("isNaN", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.bool.IsNaN(sd,x).outputVariable();
  }

  /**
   * Is Not a Number operation: elementwise isNaN(x)
   * Returns an array with the same shape/size as the input, with values 1 where condition is satisfied, or
   * value 0 otherwise
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable isNaN(String name, SDVariable x) {
    SDValidation.validateNumerical("isNaN", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.bool.IsNaN(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Is the array non decreasing?
   * An array is non-decreasing if for every valid i, x[i] &lt;= x[i+1]. For Rank 2+ arrays, values are compared
   * in 'c' (row major) order
   *
   * @param x Input variable (NUMERIC type)
   * @return output Scalar variable with value 1 if non-decreasing, or 0 otherwise (NUMERIC type)
   */
  public SDVariable isNonDecreasing(SDVariable x) {
    SDValidation.validateNumerical("isNonDecreasing", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.IsNonDecreasing(sd,x).outputVariable();
  }

  /**
   * Is the array non decreasing?
   * An array is non-decreasing if for every valid i, x[i] &lt;= x[i+1]. For Rank 2+ arrays, values are compared
   * in 'c' (row major) order
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Scalar variable with value 1 if non-decreasing, or 0 otherwise (NUMERIC type)
   */
  public SDVariable isNonDecreasing(String name, SDVariable x) {
    SDValidation.validateNumerical("isNonDecreasing", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.IsNonDecreasing(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Is the array strictly increasing?
   * An array is strictly increasing if for every valid i, x[i] &lt; x[i+1]. For Rank 2+ arrays, values are compared
   * in 'c' (row major) order
   *
   * @param x Input variable (NUMERIC type)
   * @return output Scalar variable with value 1 if strictly increasing, or 0 otherwise (NUMERIC type)
   */
  public SDVariable isStrictlyIncreasing(SDVariable x) {
    SDValidation.validateNumerical("isStrictlyIncreasing", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.IsStrictlyIncreasing(sd,x).outputVariable();
  }

  /**
   * Is the array strictly increasing?
   * An array is strictly increasing if for every valid i, x[i] &lt; x[i+1]. For Rank 2+ arrays, values are compared
   * in 'c' (row major) order
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Scalar variable with value 1 if strictly increasing, or 0 otherwise (NUMERIC type)
   */
  public SDVariable isStrictlyIncreasing(String name, SDVariable x) {
    SDValidation.validateNumerical("isStrictlyIncreasing", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.IsStrictlyIncreasing(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Jaccard similarity reduction operation. The output contains the Jaccard distance for each
   *                 tensor along the specified dimensions.
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable jaccardDistance(SDVariable x, SDVariable y, boolean keepDims, boolean isComplex,
      long... dimensions) {
    SDValidation.validateNumerical("jaccardDistance", "x", x);
    SDValidation.validateNumerical("jaccardDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.JaccardDistance(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
  }

  /**
   * Jaccard similarity reduction operation. The output contains the Jaccard distance for each
   *                 tensor along the specified dimensions.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable jaccardDistance(String name, SDVariable x, SDVariable y, boolean keepDims,
      boolean isComplex, long... dimensions) {
    SDValidation.validateNumerical("jaccardDistance", "x", x);
    SDValidation.validateNumerical("jaccardDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.JaccardDistance(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Jaccard similarity reduction operation. The output contains the Jaccard distance for each
   *                 tensor along the specified dimensions.
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable jaccardDistance(SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("jaccardDistance", "x", x);
    SDValidation.validateNumerical("jaccardDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.JaccardDistance(sd,x, y, false, false, dimensions).outputVariable();
  }

  /**
   * Jaccard similarity reduction operation. The output contains the Jaccard distance for each
   *                 tensor along the specified dimensions.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable jaccardDistance(String name, SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("jaccardDistance", "x", x);
    SDValidation.validateNumerical("jaccardDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.JaccardDistance(sd,x, y, false, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Last index reduction operation.
   * Returns a variable that contains the index of the last element that matches the specified condition (for each
   * slice along the specified dimensions)
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param in Input variable (NUMERIC type)
   * @param condition Condition to check on input variable
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable lastIndex(SDVariable in, Condition condition, long... dimensions) {
    SDValidation.validateNumerical("lastIndex", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.indexaccum.LastIndex(sd,in, false, condition, dimensions).outputVariable();
  }

  /**
   * Last index reduction operation.
   * Returns a variable that contains the index of the last element that matches the specified condition (for each
   * slice along the specified dimensions)
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param condition Condition to check on input variable
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable lastIndex(String name, SDVariable in, Condition condition, long... dimensions) {
    SDValidation.validateNumerical("lastIndex", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.indexaccum.LastIndex(sd,in, false, condition, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Last index reduction operation.
   * Returns a variable that contains the index of the last element that matches the specified condition (for each
   * slice along the specified dimensions)
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param in Input variable (NUMERIC type)
   * @param condition Condition to check on input variable
   * @param keepDims If true: keep the dimensions that are reduced on (as length 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable lastIndex(SDVariable in, Condition condition, boolean keepDims,
      long... dimensions) {
    SDValidation.validateNumerical("lastIndex", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.indexaccum.LastIndex(sd,in, keepDims, condition, dimensions).outputVariable();
  }

  /**
   * Last index reduction operation.
   * Returns a variable that contains the index of the last element that matches the specified condition (for each
   * slice along the specified dimensions)
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param condition Condition to check on input variable
   * @param keepDims If true: keep the dimensions that are reduced on (as length 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=1))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable lastIndex(String name, SDVariable in, Condition condition, boolean keepDims,
      long... dimensions) {
    SDValidation.validateNumerical("lastIndex", "in", in);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.indexaccum.LastIndex(sd,in, keepDims, condition, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise log-gamma function: out = lgamma(x) = log(|Gamma(x)|)
   *
   * @param x Input tensor (NUMERIC type)
   * @return output Output tensor (FLOATING_POINT type)
   */
  public SDVariable lgamma(SDVariable x) {
    SDValidation.validateNumerical("lgamma", "x", x);
    return new org.nd4j.linalg.api.ops.custom.Lgamma(sd,x).outputVariable();
  }

  /**
   * Elementwise log-gamma function: out = lgamma(x) = log(|Gamma(x)|)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input tensor (NUMERIC type)
   * @return output Output tensor (FLOATING_POINT type)
   */
  public SDVariable lgamma(String name, SDVariable x) {
    SDValidation.validateNumerical("lgamma", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.custom.Lgamma(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Calculates difference between inputs X and Y.
   *
   * @param x Input variable X (NUMERIC type)
   * @param y Input variable Y (NUMERIC type)
   * @return output1 Calculated difference between X and Y (NUMERIC type)
   * @return output2 Calculated difference between X and Y (NUMERIC type)
   */
  public SDVariable[] listDiff(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("listDiff", "x", x);
    SDValidation.validateNumerical("listDiff", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.ListDiff(sd,x, y).outputVariables();
  }

  /**
   * Calculates difference between inputs X and Y.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param x Input variable X (NUMERIC type)
   * @param y Input variable Y (NUMERIC type)
   * @return output1 Calculated difference between X and Y (NUMERIC type)
   * @return output2 Calculated difference between X and Y (NUMERIC type)
   */
  public SDVariable[] listDiff(String[] names, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("listDiff", "x", x);
    SDValidation.validateNumerical("listDiff", "y", y);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.ListDiff(sd,x, y).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Element-wise logarithm function (base e - natural logarithm): out = log(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable log(SDVariable x) {
    SDValidation.validateNumerical("log", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Log(sd,x).outputVariable();
  }

  /**
   * Element-wise logarithm function (base e - natural logarithm): out = log(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable log(String name, SDVariable x) {
    SDValidation.validateNumerical("log", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Log(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise logarithm function (with specified base): out = log_{base}(x)
   *
   * @param x Input variable (NUMERIC type)
   * @param base Logarithm base
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable log(SDVariable x, double base) {
    SDValidation.validateNumerical("log", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.LogX(sd,x, base).outputVariable();
  }

  /**
   * Element-wise logarithm function (with specified base): out = log_{base}(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param base Logarithm base
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable log(String name, SDVariable x, double base) {
    SDValidation.validateNumerical("log", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.LogX(sd,x, base).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise base-10 logarithm: out = log10(x), evaluated in double and rounded once to the input type.
   * log10(0) is -infinity and a negative element is NaN.
   *
   * @param x Input tensor (NUMERIC type)
   * @return output Output tensor (FLOATING_POINT type)
   */
  public SDVariable log10(SDVariable x) {
    SDValidation.validateNumerical("log10", "x", x);
    return new org.nd4j.linalg.api.ops.custom.Log10(sd,x).outputVariable();
  }

  /**
   * Elementwise base-10 logarithm: out = log10(x), evaluated in double and rounded once to the input type.
   * log10(0) is -infinity and a negative element is NaN.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input tensor (NUMERIC type)
   * @return output Output tensor (FLOATING_POINT type)
   */
  public SDVariable log10(String name, SDVariable x) {
    SDValidation.validateNumerical("log10", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.custom.Log10(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise natural logarithm function: out = log_e (1 + x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable log1p(SDVariable x) {
    SDValidation.validateNumerical("log1p", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Log1p(sd,x).outputVariable();
  }

  /**
   * Elementwise natural logarithm function: out = log_e (1 + x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable log1p(String name, SDVariable x) {
    SDValidation.validateNumerical("log1p", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Log1p(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Log entropy reduction: log(-sum(x * log(x)))
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable logEntropy(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("logEntropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.LogEntropy(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Log entropy reduction: log(-sum(x * log(x)))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable logEntropy(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("logEntropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.LogEntropy(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Log entropy reduction: log(-sum(x * log(x)))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable logEntropy(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("logEntropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.LogEntropy(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Log entropy reduction: log(-sum(x * log(x)))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable logEntropy(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("logEntropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.LogEntropy(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Log-sum-exp reduction (optionally along dimension).
   * Computes log(sum(exp(x))
   *
   * @param input Input variable (NUMERIC type)
   * @param dimensions Optional dimensions to reduce along (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable logSumExp(SDVariable input, long... dimensions) {
    SDValidation.validateNumerical("logSumExp", "input", input);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.custom.LogSumExp(sd,input, dimensions).outputVariable();
  }

  /**
   * Log-sum-exp reduction (optionally along dimension).
   * Computes log(sum(exp(x))
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable (NUMERIC type)
   * @param dimensions Optional dimensions to reduce along (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable logSumExp(String name, SDVariable input, long... dimensions) {
    SDValidation.validateNumerical("logSumExp", "input", input);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.custom.LogSumExp(sd,input, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Manhattan distance (l1 norm, l1 distance) reduction operation. The output contains the Manhattan distance for each
   * tensor/subset along the specified dimensions:
   * out = sum_i abs(x[i]-y[i])
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable manhattanDistance(SDVariable x, SDVariable y, boolean keepDims,
      boolean isComplex, long... dimensions) {
    SDValidation.validateNumerical("manhattanDistance", "x", x);
    SDValidation.validateNumerical("manhattanDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.ManhattanDistance(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
  }

  /**
   * Manhattan distance (l1 norm, l1 distance) reduction operation. The output contains the Manhattan distance for each
   * tensor/subset along the specified dimensions:
   * out = sum_i abs(x[i]-y[i])
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param keepDims Whether to preserve original dimensions or not
   * @param isComplex Depending on the implementation, such as distance calculations, this can determine whether all distance calculations for all points should be done.
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable manhattanDistance(String name, SDVariable x, SDVariable y, boolean keepDims,
      boolean isComplex, long... dimensions) {
    SDValidation.validateNumerical("manhattanDistance", "x", x);
    SDValidation.validateNumerical("manhattanDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.ManhattanDistance(sd,x, y, keepDims, isComplex, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Manhattan distance (l1 norm, l1 distance) reduction operation. The output contains the Manhattan distance for each
   * tensor/subset along the specified dimensions:
   * out = sum_i abs(x[i]-y[i])
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable manhattanDistance(SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("manhattanDistance", "x", x);
    SDValidation.validateNumerical("manhattanDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce3.ManhattanDistance(sd,x, y, false, false, dimensions).outputVariable();
  }

  /**
   * Manhattan distance (l1 norm, l1 distance) reduction operation. The output contains the Manhattan distance for each
   * tensor/subset along the specified dimensions:
   * out = sum_i abs(x[i]-y[i])
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable manhattanDistance(String name, SDVariable x, SDVariable y, long... dimensions) {
    SDValidation.validateNumerical("manhattanDistance", "x", x);
    SDValidation.validateNumerical("manhattanDistance", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce3.ManhattanDistance(sd,x, y, false, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Matrix determinant op. For 2D input, this returns the standard matrix determinant.
   * For higher dimensional input with shape [..., m, m] the matrix determinant is returned for each
   * shape [m,m] sub-matrix.
   *
   * @param in Input (NUMERIC type)
   * @return output Matrix determinant variable (NUMERIC type)
   */
  public SDVariable matrixDeterminant(SDVariable in) {
    SDValidation.validateNumerical("matrixDeterminant", "in", in);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDeterminant(sd,in).outputVariable();
  }

  /**
   * Matrix determinant op. For 2D input, this returns the standard matrix determinant.
   * For higher dimensional input with shape [..., m, m] the matrix determinant is returned for each
   * shape [m,m] sub-matrix.
   *
   * @param name name May be null. Name for the output variable
   * @param in Input (NUMERIC type)
   * @return output Matrix determinant variable (NUMERIC type)
   */
  public SDVariable matrixDeterminant(String name, SDVariable in) {
    SDValidation.validateNumerical("matrixDeterminant", "in", in);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDeterminant(sd,in).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Matrix inverse op. For 2D input, this returns the standard matrix inverse.
   * For higher dimensional input with shape [..., m, m] the matrix inverse is returned for each
   * shape [m,m] sub-matrix.
   *
   * @param in Input (NUMERIC type)
   * @return output Matrix inverse variable (NUMERIC type)
   */
  public SDVariable matrixInverse(SDVariable in) {
    SDValidation.validateNumerical("matrixInverse", "in", in);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixInverse(sd,in).outputVariable();
  }

  /**
   * Matrix inverse op. For 2D input, this returns the standard matrix inverse.
   * For higher dimensional input with shape [..., m, m] the matrix inverse is returned for each
   * shape [m,m] sub-matrix.
   *
   * @param name name May be null. Name for the output variable
   * @param in Input (NUMERIC type)
   * @return output Matrix inverse variable (NUMERIC type)
   */
  public SDVariable matrixInverse(String name, SDVariable in) {
    SDValidation.validateNumerical("matrixInverse", "in", in);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixInverse(sd,in).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Pairwise max operation, out = max(x, y)
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x First input variable, x (NUMERIC type)
   * @param y Second input variable, y (NUMERIC type)
   * @return out Output (NUMERIC type)
   */
  public SDVariable max(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("max", "x", x);
    SDValidation.validateNumerical("max", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.Max(sd,x, y).outputVariable();
  }

  /**
   * Pairwise max operation, out = max(x, y)
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x First input variable, x (NUMERIC type)
   * @param y Second input variable, y (NUMERIC type)
   * @return out Output (NUMERIC type)
   */
  public SDVariable max(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("max", "x", x);
    SDValidation.validateNumerical("max", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.Max(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable mean(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("mean", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Mean(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable mean(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("mean", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Mean(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable mean(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("mean", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Mean(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable mean(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("mean", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Mean(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable mean(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("mean", "in", in);
    SDValidation.validateNumerical("mean", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Mean(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable mean(String name, SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("mean", "in", in);
    SDValidation.validateNumerical("mean", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Mean(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable mean(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("mean", "in", in);
    SDValidation.validateNumerical("mean", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Mean(sd,in, dimensions, false).outputVariable();
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable mean(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("mean", "in", in);
    SDValidation.validateNumerical("mean", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Mean(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Merge add function: merges an arbitrary number of equal shaped arrays using element-wise addition:
   * out = sum_i in[i]
   *
   * @param inputs Input variables (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable mergeAdd(SDVariable... inputs) {
    SDValidation.validateNumerical("mergeAdd", "inputs", inputs);
    Preconditions.checkArgument(inputs.length >= 1, "inputs has incorrect size/length. Expected: inputs.length >= 1, got %s", inputs.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MergeAddOp(sd,inputs).outputVariable();
  }

  /**
   * Merge add function: merges an arbitrary number of equal shaped arrays using element-wise addition:
   * out = sum_i in[i]
   *
   * @param name name May be null. Name for the output variable
   * @param inputs Input variables (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable mergeAdd(String name, SDVariable... inputs) {
    SDValidation.validateNumerical("mergeAdd", "inputs", inputs);
    Preconditions.checkArgument(inputs.length >= 1, "inputs has incorrect size/length. Expected: inputs.length >= 1, got %s", inputs.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MergeAddOp(sd,inputs).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Merge average function: merges an arbitrary number of equal shaped arrays using element-wise mean operation:
   * out = mean_i in[i]
   *
   * @param inputs Input variables (FLOATING_POINT type)
   * @return output Output variable (FLOATING_POINT type)
   */
  public SDVariable mergeAvg(SDVariable... inputs) {
    SDValidation.validateFloatingPoint("mergeAvg", "inputs", inputs);
    Preconditions.checkArgument(inputs.length >= 1, "inputs has incorrect size/length. Expected: inputs.length >= 1, got %s", inputs.length);
    return new org.nd4j.linalg.api.ops.impl.shape.MergeAvg(sd,inputs).outputVariable();
  }

  /**
   * Merge average function: merges an arbitrary number of equal shaped arrays using element-wise mean operation:
   * out = mean_i in[i]
   *
   * @param name name May be null. Name for the output variable
   * @param inputs Input variables (FLOATING_POINT type)
   * @return output Output variable (FLOATING_POINT type)
   */
  public SDVariable mergeAvg(String name, SDVariable... inputs) {
    SDValidation.validateFloatingPoint("mergeAvg", "inputs", inputs);
    Preconditions.checkArgument(inputs.length >= 1, "inputs has incorrect size/length. Expected: inputs.length >= 1, got %s", inputs.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.MergeAvg(sd,inputs).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Merge max function: merges an arbitrary number of equal shaped arrays using element-wise maximum operation:
   * out = max_i in[i]
   *
   * @param inputs Input variables (NDARRAY type)
   * @return output Output variable (NDARRAY type)
   */
  public SDVariable mergeMax(SDVariable... inputs) {
    Preconditions.checkArgument(inputs.length >= 1, "inputs has incorrect size/length. Expected: inputs.length >= 1, got %s", inputs.length);
    return new org.nd4j.linalg.api.ops.impl.shape.MergeMax(sd,inputs).outputVariable();
  }

  /**
   * Merge max function: merges an arbitrary number of equal shaped arrays using element-wise maximum operation:
   * out = max_i in[i]
   *
   * @param name name May be null. Name for the output variable
   * @param inputs Input variables (NDARRAY type)
   * @return output Output variable (NDARRAY type)
   */
  public SDVariable mergeMax(String name, SDVariable... inputs) {
    Preconditions.checkArgument(inputs.length >= 1, "inputs has incorrect size/length. Expected: inputs.length >= 1, got %s", inputs.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.shape.MergeMax(sd,inputs).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Broadcasts parameters for evaluation on an N-D grid.
   *
   * @param inputs  (NUMERIC type)
   * @param cartesian
   * @return output1 Output array (NUMERIC type)
   * @return output2 Output array (NUMERIC type)
   */
  public SDVariable[] meshgrid(SDVariable[] inputs, boolean cartesian) {
    SDValidation.validateNumerical("meshgrid", "inputs", inputs);
    Preconditions.checkArgument(inputs.length >= 0, "inputs has incorrect size/length. Expected: inputs.length >= 0, got %s", inputs.length);
    return new org.nd4j.linalg.api.ops.impl.shape.MeshGrid(sd,inputs, cartesian).outputVariables();
  }

  /**
   * Broadcasts parameters for evaluation on an N-D grid.
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param inputs  (NUMERIC type)
   * @param cartesian
   * @return output1 Output array (NUMERIC type)
   * @return output2 Output array (NUMERIC type)
   */
  public SDVariable[] meshgrid(String[] names, SDVariable[] inputs, boolean cartesian) {
    SDValidation.validateNumerical("meshgrid", "inputs", inputs);
    Preconditions.checkArgument(inputs.length >= 0, "inputs has incorrect size/length. Expected: inputs.length >= 0, got %s", inputs.length);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.shape.MeshGrid(sd,inputs, cartesian).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Pairwise max operation, out = min(x, y)
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x First input variable, x (NUMERIC type)
   * @param y Second input variable, y (NUMERIC type)
   * @return out Output (NUMERIC type)
   */
  public SDVariable min(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("min", "x", x);
    SDValidation.validateNumerical("min", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.Min(sd,x, y).outputVariable();
  }

  /**
   * Pairwise max operation, out = min(x, y)
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x First input variable, x (NUMERIC type)
   * @param y Second input variable, y (NUMERIC type)
   * @return out Output (NUMERIC type)
   */
  public SDVariable min(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("min", "x", x);
    SDValidation.validateNumerical("min", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.Min(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Pairwise modulus (remainder) operation, out = x % y
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable mod(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("mod", "x", x);
    SDValidation.validateNumerical("mod", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.ModOp(sd,x, y).outputVariable();
  }

  /**
   * Pairwise modulus (remainder) operation, out = x % y
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable mod(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("mod", "x", x);
    SDValidation.validateNumerical("mod", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.ModOp(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Calculate the mean and (population) variance for the input variable, for the specified axis
   *
   * @param input Input to calculate moments for (NUMERIC type)
   * @param axes Dimensions to perform calculation over (Size: AtLeast(min=0))
   * @param keepDims Whether to keep dimensions during reduction or not.
   * @return output_mean Mean variable (NUMERIC type)
   * @return output_variance Variance variable (NUMERIC type)
   */
  public SDVariable[] moments(SDVariable input, long[] axes, boolean keepDims) {
    SDValidation.validateNumerical("moments", "input", input);
    Preconditions.checkArgument(axes.length >= 0, "axes has incorrect size/length. Expected: axes.length >= 0, got %s", axes.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.Moments(sd,input, axes, keepDims).outputVariables();
  }

  /**
   * Calculate the mean and (population) variance for the input variable, for the specified axis
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param input Input to calculate moments for (NUMERIC type)
   * @param axes Dimensions to perform calculation over (Size: AtLeast(min=0))
   * @param keepDims Whether to keep dimensions during reduction or not.
   * @return output_mean Mean variable (NUMERIC type)
   * @return output_variance Variance variable (NUMERIC type)
   */
  public SDVariable[] moments(String[] names, SDVariable input, long[] axes, boolean keepDims) {
    SDValidation.validateNumerical("moments", "input", input);
    Preconditions.checkArgument(axes.length >= 0, "axes has incorrect size/length. Expected: axes.length >= 0, got %s", axes.length);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.reduce.Moments(sd,input, axes, keepDims).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Calculate the mean and (population) variance for the input variable, for the specified axis
   *
   * @param input Input to calculate moments for (NUMERIC type)
   * @param axes Dimensions to perform calculation over (NUMERIC type)
   * @param keepDims Whether to keep dimensions during reduction or not.
   * @return output_mean Mean variable (NUMERIC type)
   * @return output_variance Variance variable (NUMERIC type)
   */
  public SDVariable[] moments(SDVariable input, SDVariable axes, boolean keepDims) {
    SDValidation.validateNumerical("moments", "input", input);
    SDValidation.validateNumerical("moments", "axes", axes);
    return new org.nd4j.linalg.api.ops.impl.reduce.Moments(sd,input, axes, keepDims).outputVariables();
  }

  /**
   * Calculate the mean and (population) variance for the input variable, for the specified axis
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param input Input to calculate moments for (NUMERIC type)
   * @param axes Dimensions to perform calculation over (NUMERIC type)
   * @param keepDims Whether to keep dimensions during reduction or not.
   * @return output_mean Mean variable (NUMERIC type)
   * @return output_variance Variance variable (NUMERIC type)
   */
  public SDVariable[] moments(String[] names, SDVariable input, SDVariable axes, boolean keepDims) {
    SDValidation.validateNumerical("moments", "input", input);
    SDValidation.validateNumerical("moments", "axes", axes);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.reduce.Moments(sd,input, axes, keepDims).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Pairwise multiplication operation, out = x * y
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable mul(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("mul", "x", x);
    SDValidation.validateNumerical("mul", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp(sd,x, y).outputVariable();
  }

  /**
   * Pairwise multiplication operation, out = x * y
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable mul(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("mul", "x", x);
    SDValidation.validateNumerical("mul", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Scalar multiplication operation, out = in * scalar
   *
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable mul(SDVariable x, double value) {
    SDValidation.validateNumerical("mul", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.ScalarMultiplication(sd,x, value).outputVariable();
  }

  /**
   * Scalar multiplication operation, out = in * scalar
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable mul(String name, SDVariable x, double value) {
    SDValidation.validateNumerical("mul", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.ScalarMultiplication(sd,x, value).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise negative operation: out = -x
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable neg(SDVariable x) {
    SDValidation.validateNumerical("neg", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.same.Negative(sd,x).outputVariable();
  }

  /**
   * Elementwise negative operation: out = -x
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable neg(String name, SDVariable x) {
    SDValidation.validateNumerical("neg", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.same.Negative(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm1(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("norm1", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm1(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("norm1", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm1(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("norm1", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm1(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("norm1", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sum of absolute differences.
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm1(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("norm1", "in", in);
    SDValidation.validateNumerical("norm1", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * Sum of absolute differences.
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm1(String name, SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("norm1", "in", in);
    SDValidation.validateNumerical("norm1", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sum of absolute differences.
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm1(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("norm1", "in", in);
    SDValidation.validateNumerical("norm1", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1(sd,in, dimensions, false).outputVariable();
  }

  /**
   * Sum of absolute differences.
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm1(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("norm1", "in", in);
    SDValidation.validateNumerical("norm1", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Euclidean norm: euclidean distance of a vector from the origin
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm2(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("norm2", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Euclidean norm: euclidean distance of a vector from the origin
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm2(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("norm2", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Euclidean norm: euclidean distance of a vector from the origin
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm2(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("norm2", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Euclidean norm: euclidean distance of a vector from the origin
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm2(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("norm2", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Euclidean norm: euclidean distance of a vector from the origin
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm2(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("norm2", "in", in);
    SDValidation.validateNumerical("norm2", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * Euclidean norm: euclidean distance of a vector from the origin
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm2(String name, SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("norm2", "in", in);
    SDValidation.validateNumerical("norm2", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Euclidean norm: euclidean distance of a vector from the origin
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm2(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("norm2", "in", in);
    SDValidation.validateNumerical("norm2", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2(sd,in, dimensions, false).outputVariable();
  }

  /**
   * Euclidean norm: euclidean distance of a vector from the origin
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable norm2(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("norm2", "in", in);
    SDValidation.validateNumerical("norm2", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Differences between max absolute value
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable normMax(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("normMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Differences between max absolute value
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable normMax(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("normMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Differences between max absolute value
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable normMax(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("normMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Differences between max absolute value
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable normMax(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("normMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Differences between max absolute value
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable normMax(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("normMax", "in", in);
    SDValidation.validateNumerical("normMax", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * Differences between max absolute value
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable normMax(String name, SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("normMax", "in", in);
    SDValidation.validateNumerical("normMax", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Differences between max absolute value
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable normMax(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("normMax", "in", in);
    SDValidation.validateNumerical("normMax", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax(sd,in, dimensions, false).outputVariable();
  }

  /**
   * Differences between max absolute value
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable normMax(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("normMax", "in", in);
    SDValidation.validateNumerical("normMax", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Calculate the mean and variance from the sufficient statistics
   *
   * @param counts Rank 0 (scalar) value with the total number of values used to calculate the sufficient statistics (NUMERIC type)
   * @param means Mean-value sufficient statistics: this is the SUM of all data values (NUMERIC type)
   * @param variances Variaance sufficient statistics: this is the squared sum of all data values (NUMERIC type)
   * @param shift Shift value, possibly 0, used when calculating the sufficient statistics (for numerical stability)
   * @return output_mean Mean variable (NUMERIC type)
   * @return output_population Population variable (NUMERIC type)
   */
  public SDVariable[] normalizeMoments(SDVariable counts, SDVariable means, SDVariable variances,
      double shift) {
    SDValidation.validateNumerical("normalizeMoments", "counts", counts);
    SDValidation.validateNumerical("normalizeMoments", "means", means);
    SDValidation.validateNumerical("normalizeMoments", "variances", variances);
    return new org.nd4j.linalg.api.ops.impl.reduce.NormalizeMoments(sd,counts, means, variances, shift).outputVariables();
  }

  /**
   * Calculate the mean and variance from the sufficient statistics
   *
   * @param names names May be null. Arrays of names for the output variables.
   * @param counts Rank 0 (scalar) value with the total number of values used to calculate the sufficient statistics (NUMERIC type)
   * @param means Mean-value sufficient statistics: this is the SUM of all data values (NUMERIC type)
   * @param variances Variaance sufficient statistics: this is the squared sum of all data values (NUMERIC type)
   * @param shift Shift value, possibly 0, used when calculating the sufficient statistics (for numerical stability)
   * @return output_mean Mean variable (NUMERIC type)
   * @return output_population Population variable (NUMERIC type)
   */
  public SDVariable[] normalizeMoments(String[] names, SDVariable counts, SDVariable means,
      SDVariable variances, double shift) {
    SDValidation.validateNumerical("normalizeMoments", "counts", counts);
    SDValidation.validateNumerical("normalizeMoments", "means", means);
    SDValidation.validateNumerical("normalizeMoments", "variances", variances);
    SDVariable[] out =  new org.nd4j.linalg.api.ops.impl.reduce.NormalizeMoments(sd,counts, means, variances, shift).outputVariables();
    return sd.updateVariableNamesAndReferences(out, names);
  }

  /**
   * Boolean OR operation: elementwise (x != 0) || (y != 0)
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * Returns an array with values 1 where condition is satisfied, or value 0 otherwise.
   *
   * @param x Input 1 (BOOL type)
   * @param y Input 2 (BOOL type)
   * @return output INDArray with values 0 and 1 based on where the condition is satisfied (BOOL type)
   */
  public SDVariable or(SDVariable x, SDVariable y) {
    SDValidation.validateBool("or", "x", x);
    SDValidation.validateBool("or", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalOr(sd,x, y).outputVariable();
  }

  /**
   * Boolean OR operation: elementwise (x != 0) || (y != 0)
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * Returns an array with values 1 where condition is satisfied, or value 0 otherwise.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input 1 (BOOL type)
   * @param y Input 2 (BOOL type)
   * @return output INDArray with values 0 and 1 based on where the condition is satisfied (BOOL type)
   */
  public SDVariable or(String name, SDVariable x, SDVariable y) {
    SDValidation.validateBool("or", "x", x);
    SDValidation.validateBool("or", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalOr(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Polygamma function: the n-th derivative of the digamma function.
   *
   * @param n Order of the polygamma function (NUMERIC type)
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable polygamma(SDVariable n, SDVariable x) {
    SDValidation.validateNumerical("polygamma", "n", n);
    SDValidation.validateNumerical("polygamma", "x", x);
    return new org.nd4j.linalg.api.ops.custom.Polygamma(sd,n, x).outputVariable();
  }

  /**
   * Polygamma function: the n-th derivative of the digamma function.
   *
   * @param name name May be null. Name for the output variable
   * @param n Order of the polygamma function (NUMERIC type)
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable polygamma(String name, SDVariable n, SDVariable x) {
    SDValidation.validateNumerical("polygamma", "n", n);
    SDValidation.validateNumerical("polygamma", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.custom.Polygamma(sd,n, x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise power function: out = x^value
   *
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable pow(SDVariable x, double value) {
    SDValidation.validateNumerical("pow", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.Pow(sd,x, value).outputVariable();
  }

  /**
   * Element-wise power function: out = x^value
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable pow(String name, SDVariable x, double value) {
    SDValidation.validateNumerical("pow", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.Pow(sd,x, value).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise (broadcastable) power function: out = x[i]^y[i]
   *
   * @param x Input variable (NUMERIC type)
   * @param y Power (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable pow(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("pow", "x", x);
    SDValidation.validateNumerical("pow", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.Pow(sd,x, y).outputVariable();
  }

  /**
   * Element-wise (broadcastable) power function: out = x[i]^y[i]
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Power (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable pow(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("pow", "x", x);
    SDValidation.validateNumerical("pow", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.Pow(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The max of an array along each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable prod(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("prod", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Prod(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * The max of an array along each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable prod(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("prod", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Prod(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The max of an array along each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable prod(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("prod", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Prod(sd,in, false, dimensions).outputVariable();
  }

  /**
   * The max of an array along each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable prod(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("prod", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Prod(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The product of an array long each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable prod(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("prod", "in", in);
    SDValidation.validateNumerical("prod", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Prod(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * The product of an array long each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable prod(String name, SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("prod", "in", in);
    SDValidation.validateNumerical("prod", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Prod(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The product of an array long each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable prod(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("prod", "in", in);
    SDValidation.validateNumerical("prod", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Prod(sd,in, dimensions, false).outputVariable();
  }

  /**
   * The product of an array long each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable prod(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("prod", "in", in);
    SDValidation.validateNumerical("prod", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Prod(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Rational Tanh Approximation elementwise function, as described in the paper:
   * Compact Convolutional Neural Network Cascade for Face Detection
   * This is a faster Tanh approximation
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rationalTanh(SDVariable x) {
    SDValidation.validateNumerical("rationalTanh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.RationalTanh(sd,x).outputVariable();
  }

  /**
   * Rational Tanh Approximation elementwise function, as described in the paper:
   * Compact Convolutional Neural Network Cascade for Face Detection
   * This is a faster Tanh approximation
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
   * Pairwise reverse division operation, out = y / x
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rdiv(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("rdiv", "x", x);
    SDValidation.validateNumerical("rdiv", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RDivOp(sd,x, y).outputVariable();
  }

  /**
   * Pairwise reverse division operation, out = y / x
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rdiv(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("rdiv", "x", x);
    SDValidation.validateNumerical("rdiv", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RDivOp(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Scalar reverse division operation, out = scalar / in
   *
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rdiv(SDVariable x, double value) {
    SDValidation.validateNumerical("rdiv", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseDivision(sd,x, value).outputVariable();
  }

  /**
   * Scalar reverse division operation, out = scalar / in
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rdiv(String name, SDVariable x, double value) {
    SDValidation.validateNumerical("rdiv", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseDivision(sd,x, value).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise reciprocal (inverse) function: out[i] = 1 / in[i]
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable reciprocal(SDVariable x) {
    SDValidation.validateNumerical("reciprocal", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.same.Reciprocal(sd,x).outputVariable();
  }

  /**
   * Element-wise reciprocal (inverse) function: out[i] = 1 / in[i]
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable reciprocal(String name, SDVariable x) {
    SDValidation.validateNumerical("reciprocal", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.same.Reciprocal(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Rectified tanh operation: max(0, tanh(in))
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rectifiedTanh(SDVariable x) {
    SDValidation.validateNumerical("rectifiedTanh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.RectifiedTanh(sd,x).outputVariable();
  }

  /**
   * Rectified tanh operation: max(0, tanh(in))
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
   * Absolute max array reduction operation, optionally along specified dimensions: out = max(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAMax(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceAMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Absolute max array reduction operation, optionally along specified dimensions: out = max(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAMax(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceAMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute max array reduction operation, optionally along specified dimensions: out = max(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAMax(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("reduceAMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Absolute max array reduction operation, optionally along specified dimensions: out = max(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAMax(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("reduceAMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute max array reduction operation, optionally along specified dimensions: out = max(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAMax(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("reduceAMax", "in", in);
    SDValidation.validateNumerical("reduceAMax", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * Absolute max array reduction operation, optionally along specified dimensions: out = max(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAMax(String name, SDVariable in, SDVariable dimensions,
      boolean keepDims) {
    SDValidation.validateNumerical("reduceAMax", "in", in);
    SDValidation.validateNumerical("reduceAMax", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute max array reduction operation, optionally along specified dimensions: out = max(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAMax(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("reduceAMax", "in", in);
    SDValidation.validateNumerical("reduceAMax", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(sd,in, dimensions, false).outputVariable();
  }

  /**
   * Absolute max array reduction operation, optionally along specified dimensions: out = max(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAMax(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("reduceAMax", "in", in);
    SDValidation.validateNumerical("reduceAMax", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.AMax(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmean(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceAmean", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.AMean(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Absolute mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmean(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceAmean", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.AMean(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmean(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("reduceAmean", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.AMean(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Absolute mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmean(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("reduceAmean", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.AMean(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmean(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("reduceAmean", "in", in);
    SDValidation.validateNumerical("reduceAmean", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.AMean(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * Absolute mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmean(String name, SDVariable in, SDVariable dimensions,
      boolean keepDims) {
    SDValidation.validateNumerical("reduceAmean", "in", in);
    SDValidation.validateNumerical("reduceAmean", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.AMean(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmean(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("reduceAmean", "in", in);
    SDValidation.validateNumerical("reduceAmean", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.AMean(sd,in, dimensions, false).outputVariable();
  }

  /**
   * Absolute mean array reduction operation, optionally along specified dimensions: out = mean(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmean(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("reduceAmean", "in", in);
    SDValidation.validateNumerical("reduceAmean", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.AMean(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute min array reduction operation, optionally along specified dimensions: out = min(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmin(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceAmin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.AMin(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Absolute min array reduction operation, optionally along specified dimensions: out = min(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmin(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceAmin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.AMin(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute min array reduction operation, optionally along specified dimensions: out = min(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmin(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("reduceAmin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.AMin(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Absolute min array reduction operation, optionally along specified dimensions: out = min(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmin(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("reduceAmin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.AMin(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute min array reduction operation, optionally along specified dimensions: out = min(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmin(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("reduceAmin", "in", in);
    SDValidation.validateNumerical("reduceAmin", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.AMin(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * Absolute min array reduction operation, optionally along specified dimensions: out = min(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmin(String name, SDVariable in, SDVariable dimensions,
      boolean keepDims) {
    SDValidation.validateNumerical("reduceAmin", "in", in);
    SDValidation.validateNumerical("reduceAmin", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.AMin(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Absolute min array reduction operation, optionally along specified dimensions: out = min(abs(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmin(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("reduceAmin", "in", in);
    SDValidation.validateNumerical("reduceAmin", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.AMin(sd,in, dimensions, false).outputVariable();
  }

  /**
   * Absolute min array reduction operation, optionally along specified dimensions: out = min(abs(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceAmin(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("reduceAmin", "in", in);
    SDValidation.validateNumerical("reduceAmin", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.AMin(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The max of an array along each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMax(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Max(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * The max of an array along each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMax(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Max(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The max of an array along each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMax(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("reduceMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Max(sd,in, false, dimensions).outputVariable();
  }

  /**
   * The max of an array along each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMax(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("reduceMax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Max(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The max of an array long each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMax(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("reduceMax", "in", in);
    SDValidation.validateNumerical("reduceMax", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Max(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * The max of an array long each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMax(String name, SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("reduceMax", "in", in);
    SDValidation.validateNumerical("reduceMax", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Max(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The max of an array long each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMax(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("reduceMax", "in", in);
    SDValidation.validateNumerical("reduceMax", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Max(sd,in, dimensions, false).outputVariable();
  }

  /**
   * The max of an array long each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMax(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("reduceMax", "in", in);
    SDValidation.validateNumerical("reduceMax", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Max(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The minimum of an array along each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMin(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceMin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Min(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * The minimum of an array along each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMin(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceMin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Min(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The minimum of an array along each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMin(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("reduceMin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Min(sd,in, false, dimensions).outputVariable();
  }

  /**
   * The minimum of an array along each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMin(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("reduceMin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Min(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The minimum of an array long each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMin(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("reduceMin", "in", in);
    SDValidation.validateNumerical("reduceMin", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Min(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * The minimum of an array long each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMin(String name, SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("reduceMin", "in", in);
    SDValidation.validateNumerical("reduceMin", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Min(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * The minimum of an array long each dimension
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMin(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("reduceMin", "in", in);
    SDValidation.validateNumerical("reduceMin", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Min(sd,in, dimensions, false).outputVariable();
  }

  /**
   * The minimum of an array long each dimension
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable reduceMin(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("reduceMin", "in", in);
    SDValidation.validateNumerical("reduceMin", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Min(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Max-norm (max absolute value) array reduction operation, optionally along specified
   * dimensions. Named distinctly from the existing normMax op (javaOpClass NormMax),
   * whose opName "reduce_normmax" (no underscore before max) has no CUSTOM_OP_IMPL
   * registration in the current native tree; this facade targets the real, currently
   * registered "reduce_norm_max" op.
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims Whether to keep the reduced dimensions as size-1, or remove them
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceNormMax(SDVariable x, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceNormMax", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.ReduceNormMax(sd,x, keepDims, dimensions).outputVariable();
  }

  /**
   * Max-norm (max absolute value) array reduction operation, optionally along specified
   * dimensions. Named distinctly from the existing normMax op (javaOpClass NormMax),
   * whose opName "reduce_normmax" (no underscore before max) has no CUSTOM_OP_IMPL
   * registration in the current native tree; this facade targets the real, currently
   * registered "reduce_norm_max" op.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param keepDims Whether to keep the reduced dimensions as size-1, or remove them
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceNormMax(String name, SDVariable x, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("reduceNormMax", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.ReduceNormMax(sd,x, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Max-norm (max absolute value) array reduction operation, optionally along specified
   * dimensions. Named distinctly from the existing normMax op (javaOpClass NormMax),
   * whose opName "reduce_normmax" (no underscore before max) has no CUSTOM_OP_IMPL
   * registration in the current native tree; this facade targets the real, currently
   * registered "reduce_norm_max" op.
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceNormMax(SDVariable x, long... dimensions) {
    SDValidation.validateNumerical("reduceNormMax", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.ReduceNormMax(sd,x, false, dimensions).outputVariable();
  }

  /**
   * Max-norm (max absolute value) array reduction operation, optionally along specified
   * dimensions. Named distinctly from the existing normMax op (javaOpClass NormMax),
   * whose opName "reduce_normmax" (no underscore before max) has no CUSTOM_OP_IMPL
   * registration in the current native tree; this facade targets the real, currently
   * registered "reduce_norm_max" op.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceNormMax(String name, SDVariable x, long... dimensions) {
    SDValidation.validateNumerical("reduceNormMax", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.ReduceNormMax(sd,x, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Standard deviation array reduction operation, optionally along specified dimensions.
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims Whether to keep the reduced dimensions as size-1, or remove them
   * @param biasCorrected If true, apply Bessel's correction (divide by n-1 instead of n)
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceStDev(SDVariable x, boolean keepDims, boolean biasCorrected,
      long... dimensions) {
    SDValidation.validateNumerical("reduceStDev", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.custom.ReduceStDev(sd,x, keepDims, biasCorrected, dimensions).outputVariable();
  }

  /**
   * Standard deviation array reduction operation, optionally along specified dimensions.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param keepDims Whether to keep the reduced dimensions as size-1, or remove them
   * @param biasCorrected If true, apply Bessel's correction (divide by n-1 instead of n)
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceStDev(String name, SDVariable x, boolean keepDims, boolean biasCorrected,
      long... dimensions) {
    SDValidation.validateNumerical("reduceStDev", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.custom.ReduceStDev(sd,x, keepDims, biasCorrected, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Standard deviation array reduction operation, optionally along specified dimensions.
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceStDev(SDVariable x, long... dimensions) {
    SDValidation.validateNumerical("reduceStDev", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.custom.ReduceStDev(sd,x, false, false, dimensions).outputVariable();
  }

  /**
   * Standard deviation array reduction operation, optionally along specified dimensions.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceStDev(String name, SDVariable x, long... dimensions) {
    SDValidation.validateNumerical("reduceStDev", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.custom.ReduceStDev(sd,x, false, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Variance array reduction operation, optionally along specified dimensions.
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims Whether to keep the reduced dimensions as size-1, or remove them
   * @param biasCorrected If true, apply Bessel's correction (divide by n-1 instead of n)
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceVariance(SDVariable x, boolean keepDims, boolean biasCorrected,
      long... dimensions) {
    SDValidation.validateNumerical("reduceVariance", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.custom.ReduceVariance(sd,x, keepDims, biasCorrected, dimensions).outputVariable();
  }

  /**
   * Variance array reduction operation, optionally along specified dimensions.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param keepDims Whether to keep the reduced dimensions as size-1, or remove them
   * @param biasCorrected If true, apply Bessel's correction (divide by n-1 instead of n)
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceVariance(String name, SDVariable x, boolean keepDims,
      boolean biasCorrected, long... dimensions) {
    SDValidation.validateNumerical("reduceVariance", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.custom.ReduceVariance(sd,x, keepDims, biasCorrected, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Variance array reduction operation, optionally along specified dimensions.
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceVariance(SDVariable x, long... dimensions) {
    SDValidation.validateNumerical("reduceVariance", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.custom.ReduceVariance(sd,x, false, false, dimensions).outputVariable();
  }

  /**
   * Variance array reduction operation, optionally along specified dimensions.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along. Empty means full-array reduction (Size: AtLeast(min=0))
   * @return output Output variable: reduced array of rank (rank(x) - num dimensions) if keepDims = false, or of same rank as input otherwise (NUMERIC type)
   */
  public SDVariable reduceVariance(String name, SDVariable x, long... dimensions) {
    SDValidation.validateNumerical("reduceVariance", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.custom.ReduceVariance(sd,x, false, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Circularly shift each selected axis, wrapping values at the axis boundaries.
   *
   * @param input Tensor to circularly shift (NUMERIC type)
   * @param shifts Integer shifts, one per axis (INT type)
   * @param axes Axes with the same shape as shifts (INT type)
   * @return output Circularly shifted tensor (NUMERIC type)
   */
  public SDVariable roll(SDVariable input, SDVariable shifts, SDVariable axes) {
    SDValidation.validateNumerical("roll", "input", input);
    SDValidation.validateInteger("roll", "shifts", shifts);
    SDValidation.validateInteger("roll", "axes", axes);
    return new org.nd4j.linalg.api.ops.custom.Roll(sd,input, shifts, axes).outputVariable();
  }

  /**
   * Circularly shift each selected axis, wrapping values at the axis boundaries.
   *
   * @param name name May be null. Name for the output variable
   * @param input Tensor to circularly shift (NUMERIC type)
   * @param shifts Integer shifts, one per axis (INT type)
   * @param axes Axes with the same shape as shifts (INT type)
   * @return output Circularly shifted tensor (NUMERIC type)
   */
  public SDVariable roll(String name, SDVariable input, SDVariable shifts, SDVariable axes) {
    SDValidation.validateNumerical("roll", "input", input);
    SDValidation.validateInteger("roll", "shifts", shifts);
    SDValidation.validateInteger("roll", "axes", axes);
    SDVariable out =  new org.nd4j.linalg.api.ops.custom.Roll(sd,input, shifts, axes).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise round function: out = round(x).
   * Rounds (up or down depending on value) to the nearest integer value.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable round(SDVariable x) {
    SDValidation.validateNumerical("round", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.same.Round(sd,x).outputVariable();
  }

  /**
   * Element-wise round function: out = round(x).
   * Rounds (up or down depending on value) to the nearest integer value.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable round(String name, SDVariable x) {
    SDValidation.validateNumerical("round", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.same.Round(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise reciprocal (inverse) of square root: out = 1.0 / sqrt(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rsqrt(SDVariable x) {
    SDValidation.validateNumerical("rsqrt", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.floating.RSqrt(sd,x).outputVariable();
  }

  /**
   * Element-wise reciprocal (inverse) of square root: out = 1.0 / sqrt(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rsqrt(String name, SDVariable x) {
    SDValidation.validateNumerical("rsqrt", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.floating.RSqrt(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Pairwise reverse subtraction operation, out = y - x
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rsub(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("rsub", "x", x);
    SDValidation.validateNumerical("rsub", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RSubOp(sd,x, y).outputVariable();
  }

  /**
   * Pairwise reverse subtraction operation, out = y - x
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rsub(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("rsub", "x", x);
    SDValidation.validateNumerical("rsub", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RSubOp(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Scalar reverse subtraction operation, out = scalar - in
   *
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rsub(SDVariable x, double value) {
    SDValidation.validateNumerical("rsub", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseSubtraction(sd,x, value).outputVariable();
  }

  /**
   * Scalar reverse subtraction operation, out = scalar - in
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable rsub(String name, SDVariable x, double value) {
    SDValidation.validateNumerical("rsub", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseSubtraction(sd,x, value).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Set the diagonal value to the specified values
   * If input is
   * [ a, b, c]
   * [ d, e, f]
   * [ g, h, i]
   * and diag = [ 1, 2, 3] then output is
   * [ 1, b, c]
   * [ d, 2, f]
   * [ g, h, 3]
   *
   * @param in Input variable (NUMERIC type)
   * @param diag Diagonal (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable setDiag(SDVariable in, SDVariable diag) {
    SDValidation.validateNumerical("setDiag", "in", in);
    SDValidation.validateNumerical("setDiag", "diag", diag);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixSetDiag(sd,in, diag).outputVariable();
  }

  /**
   * Set the diagonal value to the specified values
   * If input is
   * [ a, b, c]
   * [ d, e, f]
   * [ g, h, i]
   * and diag = [ 1, 2, 3] then output is
   * [ 1, b, c]
   * [ d, 2, f]
   * [ g, h, 3]
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param diag Diagonal (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable setDiag(String name, SDVariable in, SDVariable diag) {
    SDValidation.validateNumerical("setDiag", "in", in);
    SDValidation.validateNumerical("setDiag", "diag", diag);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixSetDiag(sd,in, diag).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Shannon Entropy reduction: -sum(x * log2(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable shannonEntropy(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("shannonEntropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Shannon Entropy reduction: -sum(x * log2(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable shannonEntropy(String name, SDVariable in, boolean keepDims,
      long... dimensions) {
    SDValidation.validateNumerical("shannonEntropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Shannon Entropy reduction: -sum(x * log2(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable shannonEntropy(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("shannonEntropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Shannon Entropy reduction: -sum(x * log2(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable shannonEntropy(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("shannonEntropy", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Shannon Entropy reduction: -sum(x * log2(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable shannonEntropy(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("shannonEntropy", "in", in);
    SDValidation.validateNumerical("shannonEntropy", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * Shannon Entropy reduction: -sum(x * log2(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable shannonEntropy(String name, SDVariable in, SDVariable dimensions,
      boolean keepDims) {
    SDValidation.validateNumerical("shannonEntropy", "in", in);
    SDValidation.validateNumerical("shannonEntropy", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Shannon Entropy reduction: -sum(x * log2(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable shannonEntropy(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("shannonEntropy", "in", in);
    SDValidation.validateNumerical("shannonEntropy", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy(sd,in, dimensions, false).outputVariable();
  }

  /**
   * Shannon Entropy reduction: -sum(x * log2(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable shannonEntropy(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("shannonEntropy", "in", in);
    SDValidation.validateNumerical("shannonEntropy", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise sign (signum) function:
   * out = -1 if in &lt; 0
   * out = 0 if in = 0
   * out = 1 if in &gt; 0
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sign(SDVariable x) {
    SDValidation.validateNumerical("sign", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.same.Sign(sd,x).outputVariable();
  }

  /**
   * Element-wise sign (signum) function:
   * out = -1 if in &lt; 0
   * out = 0 if in = 0
   * out = 1 if in &gt; 0
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sign(String name, SDVariable x) {
    SDValidation.validateNumerical("sign", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.same.Sign(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise sine operation: out = sin(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sin(SDVariable x) {
    SDValidation.validateNumerical("sin", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Sin(sd,x).outputVariable();
  }

  /**
   * Elementwise sine operation: out = sin(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sin(String name, SDVariable x) {
    SDValidation.validateNumerical("sin", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Sin(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise sinh (hyperbolic sine) operation: out = sinh(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sinh(SDVariable x) {
    SDValidation.validateNumerical("sinh", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Sinh(sd,x).outputVariable();
  }

  /**
   * Elementwise sinh (hyperbolic sine) operation: out = sinh(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sinh(String name, SDVariable x) {
    SDValidation.validateNumerical("sinh", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Sinh(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise square root function: out = sqrt(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sqrt(SDVariable x) {
    SDValidation.validateNumerical("sqrt", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt(sd,x).outputVariable();
  }

  /**
   * Element-wise square root function: out = sqrt(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sqrt(String name, SDVariable x) {
    SDValidation.validateNumerical("sqrt", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Element-wise square function: out = x^2
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable square(SDVariable x) {
    SDValidation.validateNumerical("square", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.same.Square(sd,x).outputVariable();
  }

  /**
   * Element-wise square function: out = x^2
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable square(String name, SDVariable x) {
    SDValidation.validateNumerical("square", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.same.Square(sd,x).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Pairwise squared difference operation.
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable squaredDifference(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("squaredDifference", "x", x);
    SDValidation.validateNumerical("squaredDifference", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SquaredDifferenceOp(sd,x, y).outputVariable();
  }

  /**
   * Pairwise squared difference operation.
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable squaredDifference(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("squaredDifference", "x", x);
    SDValidation.validateNumerical("squaredDifference", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SquaredDifferenceOp(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sum of squared differences.
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable squaredNorm(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("squaredNorm", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Sum of squared differences.
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable squaredNorm(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("squaredNorm", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sum of squared differences.
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable squaredNorm(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("squaredNorm", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Sum of squared differences.
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable squaredNorm(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("squaredNorm", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sum of squared differences.
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable squaredNorm(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("squaredNorm", "in", in);
    SDValidation.validateNumerical("squaredNorm", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * Sum of squared differences.
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable squaredNorm(String name, SDVariable in, SDVariable dimensions,
      boolean keepDims) {
    SDValidation.validateNumerical("squaredNorm", "in", in);
    SDValidation.validateNumerical("squaredNorm", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sum of squared differences.
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable squaredNorm(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("squaredNorm", "in", in);
    SDValidation.validateNumerical("squaredNorm", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm(sd,in, dimensions, false).outputVariable();
  }

  /**
   * Sum of squared differences.
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable squaredNorm(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("squaredNorm", "in", in);
    SDValidation.validateNumerical("squaredNorm", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Standardize input variable along given axis
   * <p>
   * out = (x - mean) / stdev
   * <p>
   * with mean and stdev being calculated along the given dimension.
   * <p>
   * For example: given x as a mini batch of the shape [numExamples, exampleLength]:
   * <ul>
   * <li>use dimension 1 too use the statistics (mean, stdev) for each example</li>
   * <li>use dimension 0 if you want to use the statistics for each column across all examples</li>
   * <li>use dimensions 0,1 if you want to use the statistics across all columns and examples</li>
   * </ul>
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions  (Size: AtLeast(min=1))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable standardize(SDVariable x, long... dimensions) {
    SDValidation.validateNumerical("standardize", "x", x);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.Standardize(sd,x, dimensions).outputVariable();
  }

  /**
   * Standardize input variable along given axis
   * <p>
   * out = (x - mean) / stdev
   * <p>
   * with mean and stdev being calculated along the given dimension.
   * <p>
   * For example: given x as a mini batch of the shape [numExamples, exampleLength]:
   * <ul>
   * <li>use dimension 1 too use the statistics (mean, stdev) for each example</li>
   * <li>use dimension 0 if you want to use the statistics for each column across all examples</li>
   * <li>use dimensions 0,1 if you want to use the statistics across all columns and examples</li>
   * </ul>
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param dimensions  (Size: AtLeast(min=1))
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable standardize(String name, SDVariable x, long... dimensions) {
    SDValidation.validateNumerical("standardize", "x", x);
    Preconditions.checkArgument(dimensions.length >= 1, "dimensions has incorrect size/length. Expected: dimensions.length >= 1, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.Standardize(sd,x, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise step function:
   * out(x) = 1 if x &gt;= cutoff
   * out(x) = 0 otherwise
   *
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable step(SDVariable x, double value) {
    SDValidation.validateNumerical("step", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.Step(sd,x, value).outputVariable();
  }

  /**
   * Elementwise step function:
   * out(x) = 1 if x &gt;= cutoff
   * out(x) = 0 otherwise
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable step(String name, SDVariable x, double value) {
    SDValidation.validateNumerical("step", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.Step(sd,x, value).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Pairwise subtraction operation, out = x - y
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sub(SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("sub", "x", x);
    SDValidation.validateNumerical("sub", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SubOp(sd,x, y).outputVariable();
  }

  /**
   * Pairwise subtraction operation, out = x - y
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param y Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sub(String name, SDVariable x, SDVariable y) {
    SDValidation.validateNumerical("sub", "x", x);
    SDValidation.validateNumerical("sub", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SubOp(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Scalar subtraction operation, out = in - scalar
   *
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sub(SDVariable x, double value) {
    SDValidation.validateNumerical("sub", "x", x);
    return new org.nd4j.linalg.api.ops.impl.scalar.ScalarSubtraction(sd,x, value).outputVariable();
  }

  /**
   * Scalar subtraction operation, out = in - scalar
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param value Scalar value for op
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable sub(String name, SDVariable x, double value) {
    SDValidation.validateNumerical("sub", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.scalar.ScalarSubtraction(sd,x, value).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sum of an array, optionally along specified dimensions: out = sum(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable sum(SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("sum", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Sum(sd,in, keepDims, dimensions).outputVariable();
  }

  /**
   * Sum of an array, optionally along specified dimensions: out = sum(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable sum(String name, SDVariable in, boolean keepDims, long... dimensions) {
    SDValidation.validateNumerical("sum", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Sum(sd,in, keepDims, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sum of an array, optionally along specified dimensions: out = sum(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable sum(SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("sum", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Sum(sd,in, false, dimensions).outputVariable();
  }

  /**
   * Sum of an array, optionally along specified dimensions: out = sum(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable sum(String name, SDVariable in, long... dimensions) {
    SDValidation.validateNumerical("sum", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Sum(sd,in, false, dimensions).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sum of an array, optionally along specified dimensions: out = sum(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable sum(SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("sum", "in", in);
    SDValidation.validateNumerical("sum", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Sum(sd,in, dimensions, keepDims).outputVariable();
  }

  /**
   * Sum of an array, optionally along specified dimensions: out = sum(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @param keepDims Whether to keep the original  dimensions or produce a shrunk array with less dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable sum(String name, SDVariable in, SDVariable dimensions, boolean keepDims) {
    SDValidation.validateNumerical("sum", "in", in);
    SDValidation.validateNumerical("sum", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Sum(sd,in, dimensions, keepDims).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Sum of an array, optionally along specified dimensions: out = sum(x))
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable sum(SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("sum", "in", in);
    SDValidation.validateNumerical("sum", "dimensions", dimensions);
    return new org.nd4j.linalg.api.ops.impl.reduce.same.Sum(sd,in, dimensions, false).outputVariable();
  }

  /**
   * Sum of an array, optionally along specified dimensions: out = sum(x))
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce along (NUMERIC type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public SDVariable sum(String name, SDVariable in, SDVariable dimensions) {
    SDValidation.validateNumerical("sum", "in", in);
    SDValidation.validateNumerical("sum", "dimensions", dimensions);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.same.Sum(sd,in, dimensions, false).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Elementwise tangent operation: out = tan(x)
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable tan(SDVariable x) {
    SDValidation.validateNumerical("tan", "x", x);
    return new org.nd4j.linalg.api.ops.impl.transforms.strict.Tan(sd,x).outputVariable();
  }

  /**
   * Elementwise tangent operation: out = tan(x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable tan(String name, SDVariable x) {
    SDValidation.validateNumerical("tan", "x", x);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.strict.Tan(sd,x).outputVariable();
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
   * Matrix trace operation
   * For rank 2 matrices, the output is a scalar with the trace - i.e., sum of the main diagonal.
   * For higher rank inputs, output[a,b,c] = trace(in[a,b,c,:,:])
   *
   * @param in Input variable (NUMERIC type)
   * @return output Trace (NUMERIC type)
   */
  public SDVariable trace(SDVariable in) {
    SDValidation.validateNumerical("trace", "in", in);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.Trace(sd,in).outputVariable();
  }

  /**
   * Matrix trace operation
   * For rank 2 matrices, the output is a scalar with the trace - i.e., sum of the main diagonal.
   * For higher rank inputs, output[a,b,c] = trace(in[a,b,c,:,:])
   *
   * @param name name May be null. Name for the output variable
   * @param in Input variable (NUMERIC type)
   * @return output Trace (NUMERIC type)
   */
  public SDVariable trace(String name, SDVariable in) {
    SDValidation.validateNumerical("trace", "in", in);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.Trace(sd,in).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Boolean XOR (exclusive OR) operation: elementwise (x != 0) XOR (y != 0)
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * Returns an array with values 1 where condition is satisfied, or value 0 otherwise.
   *
   * @param x Input 1 (BOOL type)
   * @param y Input 2 (BOOL type)
   * @return output INDArray with values 0 and 1 based on where the condition is satisfied (BOOL type)
   */
  public SDVariable xor(SDVariable x, SDVariable y) {
    SDValidation.validateBool("xor", "x", x);
    SDValidation.validateBool("xor", "y", y);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalXor(sd,x, y).outputVariable();
  }

  /**
   * Boolean XOR (exclusive OR) operation: elementwise (x != 0) XOR (y != 0)
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * Returns an array with values 1 where condition is satisfied, or value 0 otherwise.
   *
   * @param name name May be null. Name for the output variable
   * @param x Input 1 (BOOL type)
   * @param y Input 2 (BOOL type)
   * @return output INDArray with values 0 and 1 based on where the condition is satisfied (BOOL type)
   */
  public SDVariable xor(String name, SDVariable x, SDVariable y) {
    SDValidation.validateBool("xor", "x", x);
    SDValidation.validateBool("xor", "y", y);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalXor(sd,x, y).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Full array zero fraction array reduction operation, optionally along specified dimensions: out = (count(x == 0) / length(x))
   *
   * @param input Input variable (NUMERIC type)
   * @return output Reduced array of rank 0 (scalar) (NUMERIC type)
   */
  public SDVariable zeroFraction(SDVariable input) {
    SDValidation.validateNumerical("zeroFraction", "input", input);
    return new org.nd4j.linalg.api.ops.impl.reduce.ZeroFraction(sd,input).outputVariable();
  }

  /**
   * Full array zero fraction array reduction operation, optionally along specified dimensions: out = (count(x == 0) / length(x))
   *
   * @param name name May be null. Name for the output variable
   * @param input Input variable (NUMERIC type)
   * @return output Reduced array of rank 0 (scalar) (NUMERIC type)
   */
  public SDVariable zeroFraction(String name, SDVariable input) {
    SDValidation.validateNumerical("zeroFraction", "input", input);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.reduce.ZeroFraction(sd,input).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }

  /**
   * Hurwitz zeta function: out = zeta(x, q) = sum_{n=0..inf} (q + n)^(-x)
   *
   * @param x Input variable (NUMERIC type)
   * @param q Shift variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable zeta(SDVariable x, SDVariable q) {
    SDValidation.validateNumerical("zeta", "x", x);
    SDValidation.validateNumerical("zeta", "q", q);
    return new org.nd4j.linalg.api.ops.impl.transforms.custom.Zeta(sd,x, q).outputVariable();
  }

  /**
   * Hurwitz zeta function: out = zeta(x, q) = sum_{n=0..inf} (q + n)^(-x)
   *
   * @param name name May be null. Name for the output variable
   * @param x Input variable (NUMERIC type)
   * @param q Shift variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public SDVariable zeta(String name, SDVariable x, SDVariable q) {
    SDValidation.validateNumerical("zeta", "x", x);
    SDValidation.validateNumerical("zeta", "q", q);
    SDVariable out =  new org.nd4j.linalg.api.ops.impl.transforms.custom.Zeta(sd,x, q).outputVariable();
    return sd.updateVariableNameAndReference(out, name);
  }
}
