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

import java.lang.String;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.compat.CompatSparseToDense;
import org.nd4j.linalg.api.ops.custom.Flatten;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastTo;
import org.nd4j.linalg.api.ops.impl.controlflow.Where;
import org.nd4j.linalg.api.ops.impl.controlflow.WhereNumpy;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Merge;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.StopGradient;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Switch;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.reduce.TensorMmul;
import org.nd4j.linalg.api.ops.impl.reduce.bool.All;
import org.nd4j.linalg.api.ops.impl.reduce.bool.Any;
import org.nd4j.linalg.api.ops.impl.reduce.custom.BatchMmul;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Mean;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2;
import org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax;
import org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm;
import org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Min;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.reduce3.Dot;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarFMod;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMax;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMin;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarSet;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarEquals;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarGreaterThan;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarGreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarLessThan;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarLessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarNotEquals;
import org.nd4j.linalg.api.ops.impl.scatter.LegacyScatterUpdate;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterAdd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterDiv;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterMax;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterMin;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterMul;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdAdd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdSub;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdUpdate;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterSub;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.Create;
import org.nd4j.linalg.api.ops.impl.shape.CreateView;
import org.nd4j.linalg.api.ops.impl.shape.ExpandDims;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.GatherNd;
import org.nd4j.linalg.api.ops.impl.shape.Linspace;
import org.nd4j.linalg.api.ops.impl.shape.OneHot;
import org.nd4j.linalg.api.ops.impl.shape.OnesLike;
import org.nd4j.linalg.api.ops.impl.shape.Permute;
import org.nd4j.linalg.api.ops.impl.shape.Rank;
import org.nd4j.linalg.api.ops.impl.shape.Repeat;
import org.nd4j.linalg.api.ops.impl.shape.Reshape;
import org.nd4j.linalg.api.ops.impl.shape.ReshapeAs;
import org.nd4j.linalg.api.ops.impl.shape.SequenceMask;
import org.nd4j.linalg.api.ops.impl.shape.SetShape;
import org.nd4j.linalg.api.ops.impl.shape.Shape;
import org.nd4j.linalg.api.ops.impl.shape.Size;
import org.nd4j.linalg.api.ops.impl.shape.SizeAt;
import org.nd4j.linalg.api.ops.impl.shape.Slice;
import org.nd4j.linalg.api.ops.impl.shape.Split;
import org.nd4j.linalg.api.ops.impl.shape.SplitV;
import org.nd4j.linalg.api.ops.impl.shape.Squeeze;
import org.nd4j.linalg.api.ops.impl.shape.Stack;
import org.nd4j.linalg.api.ops.impl.shape.StridedSlice;
import org.nd4j.linalg.api.ops.impl.shape.Tile;
import org.nd4j.linalg.api.ops.impl.shape.Transpose;
import org.nd4j.linalg.api.ops.impl.shape.Unstack;
import org.nd4j.linalg.api.ops.impl.shape.ZerosLike;
import org.nd4j.linalg.api.ops.impl.summarystats.StandardDeviation;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.impl.transforms.IdentityN;
import org.nd4j.linalg.api.ops.impl.transforms.bool.BooleanNot;
import org.nd4j.linalg.api.ops.impl.transforms.bool.MatchConditionTransform;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNorm;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByValue;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndReplace;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndSet;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Assign;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumSum;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DynamicPartition;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DynamicStitch;
import org.nd4j.linalg.api.ops.impl.transforms.custom.EqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fill;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.InvertPermutation;
import org.nd4j.linalg.api.ops.impl.transforms.custom.IsNumericTensor;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalAnd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalOr;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalXor;
import org.nd4j.linalg.api.ops.impl.transforms.custom.NotEqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Percentile;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Reverse;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseSequence;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMean;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMin;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentProd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentSum;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.MinMaxDataType;
import org.nd4j.linalg.api.ops.impl.transforms.same.Identity;
import org.nd4j.linalg.api.ops.impl.transforms.same.IdentityBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMax;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMean;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMin;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentProd;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentSqrtN;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentSum;
import org.nd4j.linalg.api.ops.random.impl.Range;
import org.nd4j.linalg.factory.NDValidation;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Condition;

public class NDBase {
  public NDBase() {
  }

  /**
   * Boolean and array reduction operation, optionally along specified dimensions
   *
   * @param x Input variable (NDARRAY type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) (BOOL type)
   */
  public INDArray all(INDArray x, long... dimensions) {
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new All(x, dimensions));
  }

  /**
   * Boolean or array reduction operation, optionally along specified dimensions
   *
   * @param x  Input variable (NDARRAY type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) (BOOL type)
   */
  public INDArray any(INDArray x, long... dimensions) {
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Any(x, dimensions));
  }

  /**
   * Argmax array reduction operation, optionally along specified dimensions.
   * Output values are the index of the maximum value of each slice along the specified dimension.
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) if keepDims = false, or
   *  of rank (input rank) if keepdims = true (NUMERIC type)
   */
  public INDArray argmax(INDArray in, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("argmax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    INDArray[] __tmp = Nd4j.exec(new ArgMax(in, keepDims, dimensions));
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
   * Argmax array reduction operation, optionally along specified dimensions.
   * Output values are the index of the maximum value of each slice along the specified dimension.
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) if keepDims = false, or
   *  of rank (input rank) if keepdims = true (NUMERIC type)
   */
  public INDArray argmax(INDArray in, long... dimensions) {
    NDValidation.validateNumerical("argmax", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    INDArray[] __tmp = Nd4j.exec(new ArgMax(in, false, dimensions));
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
   * Argmin array reduction operation, optionally along specified dimensions.
   * Output values are the index of the minimum value of each slice along the specified dimension.
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param in Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) if keepDims = false, or of rank (input rank) if keepdims = true (NUMERIC type)
   */
  public INDArray argmin(INDArray in, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("argmin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    INDArray[] __tmp = Nd4j.exec(new ArgMin(in, keepDims, dimensions));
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
   * Argmin array reduction operation, optionally along specified dimensions.
   * Output values are the index of the minimum value of each slice along the specified dimension.
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param in Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) if keepDims = false, or of rank (input rank) if keepdims = true (NUMERIC type)
   */
  public INDArray argmin(INDArray in, long... dimensions) {
    NDValidation.validateNumerical("argmin", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    INDArray[] __tmp = Nd4j.exec(new ArgMin(in, false, dimensions));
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
   * Assign the contents of y to x.
   * Y must be broadcastable to x or the same shape.
   *
   * @param x The variable to assign to (NDARRAY type)
   * @param y The variable to assign (NDARRAY type)
   * @return output The newly assigned output (NUMERIC type)
   */
  public INDArray assign(INDArray x, INDArray y) {
    INDArray[] __tmp = Nd4j.exec(new Assign(x, y));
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
   * Matrix multiply a batch of matrices. matricesA and matricesB have to be arrays of same
   * length and each pair taken from these sets has to have dimensions (M, N) and (N, K),
   * respectively. If transposeA is true, matrices from matricesA will have shape (N, M) instead.
   * Likewise, if transposeB is true, matrices from matricesB will have shape (K, N).
   *
   * The result of this operation will be a batch of multiplied matrices. The
   * result has the same length as both input batches and each output matrix is of shape (M, K).
   *
   * @param alphas Alphas for the gemm equation. (NUMERIC type)
   * @param betas Betas for the gemm equation. (NUMERIC type)
   * @param inputsA First array of input matrices, all of shape (M, N) or (N, M) (NUMERIC type)
   * @param inputsB  Second array of input matrices, all of shape (N, K) or (K, N) (NUMERIC type)
   * @param transposeA Whether to transpose A arrays or not
   * @param transposeB Whether to transpose B arrays or not
   * @return output1 Array of multiplied SDVariables of shape (M, K) (NUMERIC type)
   */
  public INDArray[] batchMmul(INDArray alphas, INDArray betas, INDArray[] inputsA,
      INDArray[] inputsB, boolean transposeA, boolean transposeB) {
    NDValidation.validateNumerical("batchMmul", "alphas", alphas);
    NDValidation.validateNumerical("batchMmul", "betas", betas);
    NDValidation.validateNumerical("batchMmul", "inputsA", inputsA);
    Preconditions.checkArgument(inputsA.length >= 1, "inputsA has incorrect size/length. Expected: inputsA.length >= 1, got %s", inputsA.length);
    NDValidation.validateNumerical("batchMmul", "inputsB", inputsB);
    Preconditions.checkArgument(inputsB.length >= 1, "inputsB has incorrect size/length. Expected: inputsB.length >= 1, got %s", inputsB.length);
    return Nd4j.exec(new BatchMmul(alphas, betas, inputsA, inputsB, transposeA, transposeB));
  }

  /**
   * Matrix multiply a batch of matrices. matricesA and matricesB have to be arrays of same
   * length and each pair taken from these sets has to have dimensions (M, N) and (N, K),
   * respectively. If transposeA is true, matrices from matricesA will have shape (N, M) instead.
   * Likewise, if transposeB is true, matrices from matricesB will have shape (K, N).
   *
   * The result of this operation will be a batch of multiplied matrices. The
   * result has the same length as both input batches and each output matrix is of shape (M, K).
   *
   * @param alphas Alphas for the gemm equation. (NUMERIC type)
   * @param betas Betas for the gemm equation. (NUMERIC type)
   * @param inputsA First array of input matrices, all of shape (M, N) or (N, M) (NUMERIC type)
   * @param inputsB  Second array of input matrices, all of shape (N, K) or (K, N) (NUMERIC type)
   * @return output1 Array of multiplied SDVariables of shape (M, K) (NUMERIC type)
   */
  public INDArray[] batchMmul(INDArray alphas, INDArray betas, INDArray[] inputsA,
      INDArray... inputsB) {
    NDValidation.validateNumerical("batchMmul", "alphas", alphas);
    NDValidation.validateNumerical("batchMmul", "betas", betas);
    NDValidation.validateNumerical("batchMmul", "inputsA", inputsA);
    Preconditions.checkArgument(inputsA.length >= 1, "inputsA has incorrect size/length. Expected: inputsA.length >= 1, got %s", inputsA.length);
    NDValidation.validateNumerical("batchMmul", "inputsB", inputsB);
    Preconditions.checkArgument(inputsB.length >= 1, "inputsB has incorrect size/length. Expected: inputsB.length >= 1, got %s", inputsB.length);
    return Nd4j.exec(new BatchMmul(alphas, betas, inputsA, inputsB, false, false));
  }

  /**
   * Boolean AND operation: elementwise x &amp;&amp; y. Supports broadcasting.
   *
   * @param x First input boolean array (BOOL type)
   * @param y Second input boolean array (BOOL type)
   * @return output Boolean AND result (BOOL type)
   */
  public INDArray booleanAnd(INDArray x, INDArray y) {
    NDValidation.validateBool("booleanAnd", "x", x);
    NDValidation.validateBool("booleanAnd", "y", y);
    INDArray[] __tmp = Nd4j.exec(new LogicalAnd(x, y));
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
   * Boolean NOT operation: elementwise !x
   *
   * @param x Input boolean array (BOOL type)
   * @return output Boolean NOT result (BOOL type)
   */
  public INDArray booleanNot(INDArray x) {
    NDValidation.validateBool("booleanNot", "x", x);
    return Nd4j.exec(new BooleanNot(x));
  }

  /**
   * Boolean OR operation: elementwise x || y. Supports broadcasting.
   *
   * @param x First input boolean array (BOOL type)
   * @param y Second input boolean array (BOOL type)
   * @return output Boolean OR result (BOOL type)
   */
  public INDArray booleanOr(INDArray x, INDArray y) {
    NDValidation.validateBool("booleanOr", "x", x);
    NDValidation.validateBool("booleanOr", "y", y);
    INDArray[] __tmp = Nd4j.exec(new LogicalOr(x, y));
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
   * Boolean XOR operation: elementwise x ^ y. Supports broadcasting.
   *
   * @param x First input boolean array (BOOL type)
   * @param y Second input boolean array (BOOL type)
   * @return output Boolean XOR result (BOOL type)
   */
  public INDArray booleanXor(INDArray x, INDArray y) {
    NDValidation.validateBool("booleanXor", "x", x);
    NDValidation.validateBool("booleanXor", "y", y);
    INDArray[] __tmp = Nd4j.exec(new LogicalXor(x, y));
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
   * Broadcasts input to the given shape.
   *
   * @param input Input variable (NUMERIC type)
   * @param shape Target broadcast shape (NUMERIC type)
   * @return output Input broadcast to the target shape (NUMERIC type)
   */
  public INDArray broadcastTo(INDArray input, INDArray shape) {
    NDValidation.validateNumerical("broadcastTo", "input", input);
    NDValidation.validateNumerical("broadcastTo", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new BroadcastTo(input, shape));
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
   * Cast the array to a new datatype - for example, Integer -&gt; Float
   *
   * @param arg Input variable to cast (NDARRAY type)
   * @param datatype Datatype to cast to
   * @return output Output array (after casting) (NDARRAY type)
   */
  public INDArray castTo(INDArray arg, DataType datatype) {
    INDArray[] __tmp = Nd4j.exec(new Cast(arg, datatype));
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
   * Returns a clipped ndarray such that the input is normalized so that its L2 norm
   * is &lt;= the specified value.
   *
   * @param x Input variable to clip (NUMERIC type)
   * @param clipValue The value max for clipping
   * @return output The clipped value (NUMERIC type)
   */
  public INDArray clipByNorm(INDArray x, double clipValue) {
    NDValidation.validateNumerical("clipByNorm", "x", x);
    INDArray[] __tmp = Nd4j.exec(new ClipByNorm(x, clipValue));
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
   *   Returns a clipped ndarray such that the input is normalized so that its L2 norm
   * is &lt;= the specified value.
   *
   * @param x Input variable to clip (NUMERIC type)
   * @param clipValue The value max value for clipping (NUMERIC type)
   * @param dimensions The dimensions to clip (NUMERIC type)
   * @return output The clipped value (NUMERIC type)
   */
  public INDArray clipByNorm(INDArray x, INDArray clipValue, INDArray dimensions) {
    NDValidation.validateNumerical("clipByNorm", "x", x);
    NDValidation.validateNumerical("clipByNorm", "clipValue", clipValue);
    NDValidation.validateNumerical("clipByNorm", "dimensions", dimensions);
    INDArray[] __tmp = Nd4j.exec(new ClipByNorm(x, clipValue, dimensions));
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
   * Return the clipped ndarray containing values no smaller or larger than the given min and max.
   *
   * @param x Input variable to cip (NUMERIC type)
   * @param clipValueMin The value min for clipping
   * @param clipValueMax The max value to clip to
   * @return output The clipped value (NUMERIC type)
   */
  public INDArray clipByValue(INDArray x, double clipValueMin, double clipValueMax) {
    NDValidation.validateNumerical("clipByValue", "x", x);
    INDArray[] __tmp = Nd4j.exec(new ClipByValue(x, clipValueMin, clipValueMax));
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
   * Return the clipped ndarray containing values no smaller or larger than the given min and max.
   *
   * @param x Input variable to cip (NUMERIC type)
   * @param clipValueMin The value min for clipping (NUMERIC type)
   * @param clipValueMax The max value to clip to (NUMERIC type)
   * @return output The clipped value (NUMERIC type)
   */
  public INDArray clipByValue(INDArray x, INDArray clipValueMin, INDArray clipValueMax) {
    NDValidation.validateNumerical("clipByValue", "x", x);
    NDValidation.validateNumerical("clipByValue", "clipValueMin", clipValueMin);
    NDValidation.validateNumerical("clipByValue", "clipValueMax", clipValueMax);
    INDArray[] __tmp = Nd4j.exec(new ClipByValue(x, clipValueMin, clipValueMax));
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
   * Concatenate a set of inputs along the specified dimension.
   * Note that inputs must have identical rank and identical dimensions, other than the dimension to stack on.
   * For example, if 2 inputs have shape [a, x, c] and [a, y, c] and dimension = 1, then the output has shape [a, x+y, c]
   *
   * Inputs must satisfy the following constraints: <br>
   * Input arrays must all be the same datatype: {@code isSameType(inputs)}<br>
   *
   * @param inputs Input variables (NDARRAY type)
   * @param dimension Dimension to concatenate on
   * @return output  (NDARRAY type)
   */
  public INDArray concat(int dimension, INDArray... inputs) {
    Preconditions.checkArgument(inputs.length >= 1, "inputs has incorrect size/length. Expected: inputs.length >= 1, got %s", inputs.length);
    Preconditions.checkArgument(isSameType(inputs), "Input arrays must all be the same datatype");
    INDArray[] __tmp = Nd4j.exec(new Concat(inputs, dimension));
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
   * Return a newly created variable,  with the specified shape and data type.
   *
   * @param shape Input INDArray  (NUMERIC type)
   * @param dataType Data type of array
   * @param order Order of array
   * @param initialize Whether to initialize the array or not
   * @return output A new INDArray  with the same (dynamic) shape as the input (NUMERIC type)
   */
  public INDArray create(INDArray shape, DataType dataType, String order, boolean initialize) {
    NDValidation.validateNumerical("create", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new Create(shape, dataType, order, initialize));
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
   * Return a newly created variable,  with the specified shape and data type.
   *
   * @param shape Input INDArray  (NUMERIC type)
   * @param dataType Data type of array
   * @return output A new INDArray  with the same (dynamic) shape as the input (NUMERIC type)
   */
  public INDArray create(INDArray shape, DataType dataType) {
    NDValidation.validateNumerical("create", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new Create(shape, dataType, "c", false));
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
   * Return a newly created variable,  with the specified shape and data type.
   *
   * @param input Input INDArray  (NDARRAY type)
   * @param indices  (NDARRAY type)
   * @return output A new INDArray  with the same (dynamic) shape as the input (NUMERIC type)
   */
  public INDArray createView(INDArray input, INDArray... indices) {
    Preconditions.checkArgument(indices.length >= 0, "indices has incorrect size/length. Expected: indices.length >= 0, got %s", indices.length);
    INDArray[] __tmp = Nd4j.exec(new CreateView(input, indices));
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
   * Cumulative product operation.
   * For input: [ a, b, c], output is:
   * exclusive=false, reverse=false: [a, a*b, a*b*c]
   * exclusive=true, reverse=false, [0, a, a*b]
   * exclusive=false, reverse=true: [a*b*c, b*c, c]
   * exclusive=true, reverse=true: [b*c, c, 0]
   *
   * @param in Input variable (NUMERIC type)
   * @param exclusive If true: exclude the first value
   * @param reverse If true: reverse the direction of the accumulation
   * @param axis Scalar axis argument for dimension to perform cumululative sum operations along (Size: AtLeast(min=1))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray cumprod(INDArray in, boolean exclusive, boolean reverse, long... axis) {
    NDValidation.validateNumerical("cumprod", "in", in);
    Preconditions.checkArgument(axis.length >= 1, "axis has incorrect size/length. Expected: axis.length >= 1, got %s", axis.length);
    INDArray[] __tmp = Nd4j.exec(new CumProd(in, exclusive, reverse, axis));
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
   * Cumulative product operation.
   * For input: [ a, b, c], output is:
   * exclusive=false, reverse=false: [a, a*b, a*b*c]
   * exclusive=true, reverse=false, [0, a, a*b]
   * exclusive=false, reverse=true: [a*b*c, b*c, c]
   * exclusive=true, reverse=true: [b*c, c, 0]
   *
   * @param in Input variable (NUMERIC type)
   * @param axis Scalar axis argument for dimension to perform cumululative sum operations along (Size: AtLeast(min=1))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray cumprod(INDArray in, long... axis) {
    NDValidation.validateNumerical("cumprod", "in", in);
    Preconditions.checkArgument(axis.length >= 1, "axis has incorrect size/length. Expected: axis.length >= 1, got %s", axis.length);
    INDArray[] __tmp = Nd4j.exec(new CumProd(in, false, false, axis));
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
   * Cumulative sum operation.
   * For input: [ a, b, c], output is:
   * exclusive=false, reverse=false: [a, a+b, a+b+c]
   * exclusive=true, reverse=false, [0, a, a+b]
   * exclusive=false, reverse=true: [a+b+c, b+c, c]
   * exclusive=true, reverse=true: [b+c, c, 0]
   *
   * @param in Input variable (NUMERIC type)
   * @param exclusive If true: exclude the first value
   * @param reverse If true: reverse the direction of the accumulation
   * @param axis Scalar axis argument for dimension to perform cumululative sum operations along (Size: AtLeast(min=1))
   * @return output  (NUMERIC type)
   */
  public INDArray cumsum(INDArray in, boolean exclusive, boolean reverse, long... axis) {
    NDValidation.validateNumerical("cumsum", "in", in);
    Preconditions.checkArgument(axis.length >= 1, "axis has incorrect size/length. Expected: axis.length >= 1, got %s", axis.length);
    INDArray[] __tmp = Nd4j.exec(new CumSum(in, exclusive, reverse, axis));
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
   * Cumulative sum operation.
   * For input: [ a, b, c], output is:
   * exclusive=false, reverse=false: [a, a+b, a+b+c]
   * exclusive=true, reverse=false, [0, a, a+b]
   * exclusive=false, reverse=true: [a+b+c, b+c, c]
   * exclusive=true, reverse=true: [b+c, c, 0]
   *
   * @param in Input variable (NUMERIC type)
   * @param axis Scalar axis argument for dimension to perform cumululative sum operations along (Size: AtLeast(min=1))
   * @return output  (NUMERIC type)
   */
  public INDArray cumsum(INDArray in, long... axis) {
    NDValidation.validateNumerical("cumsum", "in", in);
    Preconditions.checkArgument(axis.length >= 1, "axis has incorrect size/length. Expected: axis.length >= 1, got %s", axis.length);
    INDArray[] __tmp = Nd4j.exec(new CumSum(in, false, false, axis));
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
   * Pairwise dot product reduction along dimension
   * output = sum(i=0 ... size(dim)-1) x[i] * y[i]
   *
   * @param x first input (NUMERIC type)
   * @param y second input (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output output variable (NUMERIC type)
   */
  public INDArray dot(INDArray x, INDArray y, long... dimensions) {
    NDValidation.validateNumerical("dot", "x", x);
    NDValidation.validateNumerical("dot", "y", y);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Dot(x, y, dimensions));
  }

  /**
   * Dynamically partition the input variable values into the specified number of paritions, using the indices.
   * Example:
   * <pre>
   * input = [1,2,3,4,5]
   * numPartitions = 2
   * partitions = [1,0,0,1,0]
   * out[0] = [2,3,5]
   * out[1] = [1,4] }
   * </pre>
   *
   * @param x Input variable (NUMERIC type)
   * @param partitions 1D input with values 0 to numPartitions-1 (INT type)
   * @param numPartitions Number of partitions, &gt;= 1
   * @return output Output variables (equal in number to numPartitions) (NUMERIC type)
   */
  public INDArray[] dynamicPartition(INDArray x, INDArray partitions, int numPartitions) {
    NDValidation.validateNumerical("dynamicPartition", "x", x);
    NDValidation.validateInteger("dynamicPartition", "partitions", partitions);
    return Nd4j.exec(new DynamicPartition(x, partitions, numPartitions));
  }

  /**
   * Dynamically merge the specified input arrays into a single array, using the specified indices
   *
   * @param indices Indices to use when merging. Must be &gt;= 1, same length as input variables (INT type)
   * @param x Input variables. (NUMERIC type)
   * @return output Merged output variable (NUMERIC type)
   */
  public INDArray dynamicStitch(INDArray[] indices, INDArray... x) {
    NDValidation.validateInteger("dynamicStitch", "indices", indices);
    Preconditions.checkArgument(indices.length >= 1, "indices has incorrect size/length. Expected: indices.length >= 1, got %s", indices.length);
    NDValidation.validateNumerical("dynamicStitch", "x", x);
    Preconditions.checkArgument(x.length >= 1, "x has incorrect size/length. Expected: x.length >= 1, got %s", x.length);
    INDArray[] __tmp = Nd4j.exec(new DynamicStitch(indices, x));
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
   * Equals operation: elementwise x == y
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input array (NUMERIC type)
   * @param y Double value argument to use in operation
   * @return output Boolean array out, with values true/false based on where the condition is satisfied (NUMERIC type)
   */
  public INDArray eq(INDArray x, double y) {
    NDValidation.validateNumerical("eq", "x", x);
    return Nd4j.exec(new ScalarEquals(x, y));
  }

  /**
   * Equal to operation: elementwise x == y
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input 1 (NDARRAY type)
   * @param y Input 2 (NDARRAY type)
   * @return output Boolean array out, with values true/false based on where the condition is satisfied (NUMERIC type)
   */
  public INDArray eq(INDArray x, INDArray y) {
    INDArray[] __tmp = Nd4j.exec(new EqualTo(x, y));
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
   * Reshape the input by adding a 1 at the specified location.
   * For example, if input has shape [a, b], then output shape is:
   * axis = 0: [1, a, b]
   * axis = 1: [a, 1, b]
   * axis = 2: [a, b, 1]
   *
   * @param x Input variable (NDARRAY type)
   * @param axis Axis to expand
   * @return output Output variable (NUMERIC type)
   */
  public INDArray expandDims(INDArray x, int axis) {
    INDArray[] __tmp = Nd4j.exec(new ExpandDims(x, axis));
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
   * Generate an output variable with the specified (dynamic) shape with all elements set to the specified value
   *
   * @param shape Shape: must be a 1D array/variable (INT type)
   * @param dataType Datatype of the output array
   * @param value Value to set all elements to
   * @return output Output variable (NUMERIC type)
   */
  public INDArray fill(INDArray shape, DataType dataType, double value) {
    NDValidation.validateInteger("fill", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new Fill(shape, dataType, value));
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
   * Return a flattened variable with the specified ordering
   *
   * @param inputs Input variables (NDARRAY type)
   * @param order ordering for the variable
   * @return output Output variable (NUMERIC type)
   */
  public INDArray flatten(INDArray[] inputs, String order) {
    Preconditions.checkArgument(inputs.length >= 1, "inputs has incorrect size/length. Expected: inputs.length >= 1, got %s", inputs.length);
    INDArray[] __tmp = Nd4j.exec(new Flatten(inputs, order));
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
   * Return a flattened variable with the specified ordering
   *
   * @param inputs Input variables (NDARRAY type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray flatten(INDArray... inputs) {
    Preconditions.checkArgument(inputs.length >= 1, "inputs has incorrect size/length. Expected: inputs.length >= 1, got %s", inputs.length);
    INDArray[] __tmp = Nd4j.exec(new Flatten(inputs, "c"));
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
   * Gather slices from the input variable where the indices are specified as fixed int[] values.
   * Output shape is same as input shape, except for axis dimension, which has size equal to indices.length.
   *
   * @param df Input variable (NDARRAY type)
   * @param indices Indices to get (Size: AtLeast(min=1))
   * @param axis Axis that the indices refer to
   * @return output Output variable with slices pulled from the specified axis (NDARRAY type)
   */
  public INDArray gather(INDArray df, int[] indices, int axis) {
    Preconditions.checkArgument(indices.length >= 1, "indices has incorrect size/length. Expected: indices.length >= 1, got %s", indices.length);
    INDArray[] __tmp = Nd4j.exec(new Gather(df, indices, axis));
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
   * Gather slices from the input variable where the indices are specified as dynamic array values.
   * Output shape is same as input shape, except for axis dimension, which has size equal to indices.length.
   *
   * @param df Input variable (NDARRAY type)
   * @param indices Indices to get slices for. Rank 0 or 1 input (INT type)
   * @param axis Axis that the indices refer to
   * @return output Output variable with slices pulled from the specified axis (NDARRAY type)
   */
  public INDArray gather(INDArray df, INDArray indices, int axis) {
    NDValidation.validateInteger("gather", "indices", indices);
    INDArray[] __tmp = Nd4j.exec(new Gather(df, indices, axis));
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
   * Gather slices from df with shape specified by indices.
   *
   * @param df  (NDARRAY type)
   * @param indices  (NUMERIC type)
   * @return output  (NDARRAY type)
   */
  public INDArray gatherNd(INDArray df, INDArray indices) {
    NDValidation.validateNumerical("gatherNd", "indices", indices);
    INDArray[] __tmp = Nd4j.exec(new GatherNd(df, indices));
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
   * Greater than operation: elementwise x &gt; y
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input array (NDARRAY type)
   * @param y Double value argument to use in operation
   * @return output Boolean array out, with values true/false based on where the condition is satisfied (NUMERIC type)
   */
  public INDArray gt(INDArray x, double y) {
    return Nd4j.exec(new ScalarGreaterThan(x, y));
  }

  /**
   * Greater than operation: elementwise x &gt; y
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input 1 (NDARRAY type)
   * @param y Input 2 (NDARRAY type)
   * @return output Output Boolean array out, with values true/false based on where the condition is satisfied (NUMERIC type)
   */
  public INDArray gt(INDArray x, INDArray y) {
    INDArray[] __tmp = Nd4j.exec(new GreaterThan(x, y));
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
   * Greater than or equals operation: elementwise x &gt;= y
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input array (NDARRAY type)
   * @param y Double value argument to use in operation
   * @return output Output Boolean array out, with values true/false based on where the condition is satisfied (NUMERIC type)
   */
  public INDArray gte(INDArray x, double y) {
    return Nd4j.exec(new ScalarGreaterThanOrEqual(x, y));
  }

  /**
   * Greater than or equal to operation: elementwise x &gt;= y
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input 1 (NDARRAY type)
   * @param y Input 2 (NDARRAY type)
   * @return output  (NDARRAY type)
   */
  public INDArray gte(INDArray x, INDArray y) {
    INDArray[] __tmp = Nd4j.exec(new GreaterThanOrEqual(x, y));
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
   * Elementwise identity operation: out = x
   *
   * @param input Input variable (NDARRAY type)
   * @return output Output variable (NDARRAY type)
   */
  public INDArray identity(INDArray input) {
    INDArray[] __tmp = Nd4j.exec(new Identity(input));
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
   * Identity backward pass: copies the incoming gradient through unchanged.
   *
   * @param input Input variable (NUMERIC type)
   * @param gradient Gradient at the output (NUMERIC type)
   * @return output Gradient at the input (a copy of gradient) (NUMERIC type)
   */
  public INDArray identityBp(INDArray input, INDArray gradient) {
    NDValidation.validateNumerical("identityBp", "input", input);
    NDValidation.validateNumerical("identityBp", "gradient", gradient);
    INDArray[] __tmp = Nd4j.exec(new IdentityBp(input, gradient));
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
   * Identity_n: copies every input to a correspondingly-shaped output, one dispatch per
   * heterogeneous destination.
   *
   * @param x Input variables (NUMERIC type)
   * @return output Copies of each input (NUMERIC type)
   */
  public INDArray[] identityN(INDArray... x) {
    NDValidation.validateNumerical("identityN", "x", x);
    Preconditions.checkArgument(x.length >= 1, "x has incorrect size/length. Expected: x.length >= 1, got %s", x.length);
    return Nd4j.exec(new IdentityN(x));
  }

  /**
   * Compute the inverse permutation indices for a permutation operation
   * Example: if input is [2, 0, 1] then output is [1, 2, 0]
   * The idea is that x.permute(input).permute(invertPermutation(input)) == x
   *
   * @param input 1D indices for permutation (INT type)
   * @return output 1D inverted permutation (INT type)
   */
  public INDArray invertPermutation(INDArray input) {
    NDValidation.validateInteger("invertPermutation", "input", input);
    INDArray[] __tmp = Nd4j.exec(new InvertPermutation(input));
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
   * Is the director a numeric tensor? In the current version of ND4J/SameDiff, this always returns true/1
   *
   * @param x Input variable (NUMERIC type)
   * @return output scalar boolean with value true or false (NDARRAY type)
   */
  public INDArray isNumericTensor(INDArray x) {
    NDValidation.validateNumerical("isNumericTensor", "x", x);
    INDArray[] __tmp = Nd4j.exec(new IsNumericTensor(x));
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
   * The legacy scatter_update op (distinct from scatterUpdate/scatter_upd): applies updates to operand in
   * place over the given TAD dimensions, at the given indices, using updateOp. Superseded by scatter_upd;
   * kept for its own TAD-dimension launch path.
   *
   * @param operand The array updated in place (and the sole output) (NUMERIC type)
   * @param updates The update values, one TAD per applied index (NUMERIC type)
   * @param updateOp 0-add, 1-sub, 2-mul, 3-div, 4-rsub, 5-rdiv, 6-assign
   * @param dims The TAD dimensions of operand/updates the update is scattered over (Size: AtLeast(min=0))
   * @param indices The operand TAD index each successive update TAD applies to, in order (Size: AtLeast(min=0))
   * @return output operand, updated in place (NUMERIC type)
   */
  public INDArray legacyScatterUpdate(INDArray operand, INDArray updates, int updateOp, int[] dims,
      long... indices) {
    NDValidation.validateNumerical("legacyScatterUpdate", "operand", operand);
    NDValidation.validateNumerical("legacyScatterUpdate", "updates", updates);
    Preconditions.checkArgument(dims.length >= 0, "dims has incorrect size/length. Expected: dims.length >= 0, got %s", dims.length);
    Preconditions.checkArgument(indices.length >= 0, "indices has incorrect size/length. Expected: indices.length >= 0, got %s", indices.length);
    INDArray[] __tmp = Nd4j.exec(new LegacyScatterUpdate(operand, updates, updateOp, dims, indices));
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
   * Create a new 1d array with values evenly spaced between values 'start' and 'stop'
   * For example, linspace(start=3.0, stop=4.0, number=3) will generate [3.0, 3.5, 4.0]
   *
   * @param dataType Data type of the output array
   * @param start Start value
   * @param stop Stop value
   * @param number Number of values to generate
   * @return output INDArray  with linearly spaced elements (NUMERIC type)
   */
  public INDArray linspace(DataType dataType, double start, double stop, long number) {
    INDArray[] __tmp = Nd4j.exec(new Linspace(dataType, start, stop, number));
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
   * Create a new 1d array with values evenly spaced between values 'start' and 'stop'
   * For example, linspace(start=3.0, stop=4.0, number=3) will generate [3.0, 3.5, 4.0]
   *
   * @param start Start value (NUMERIC type)
   * @param stop Stop value (NUMERIC type)
   * @param number Number of values to generate (LONG type)
   * @param dataType Data type of the output array
   * @return output INDArray  with linearly spaced elements (NUMERIC type)
   */
  public INDArray linspace(INDArray start, INDArray stop, INDArray number, DataType dataType) {
    NDValidation.validateNumerical("linspace", "start", start);
    NDValidation.validateNumerical("linspace", "stop", stop);
    NDValidation.validateInteger("linspace", "number", number);
    INDArray[] __tmp = Nd4j.exec(new Linspace(start, stop, number, dataType));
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
   * Less than operation: elementwise x &lt; y
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input array (NDARRAY type)
   * @param y Double value argument to use in operation
   * @return output Boolean array out, with values true/false based on where the condition is satisfied (NUMERIC type)
   */
  public INDArray lt(INDArray x, double y) {
    return Nd4j.exec(new ScalarLessThan(x, y));
  }

  /**
   * Less than operation: elementwise x &lt; y
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input 1 (NDARRAY type)
   * @param y Input 2 (NDARRAY type)
   * @return output Output Boolean array out, with values true/false based on where the condition is satisfied (NDARRAY type)
   */
  public INDArray lt(INDArray x, INDArray y) {
    INDArray[] __tmp = Nd4j.exec(new LessThan(x, y));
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
   * Less than or equals operation: elementwise x &lt;= y
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input array (NDARRAY type)
   * @param y Double value argument to use in operation
   * @return output Boolean array out, with values true/false based on where the condition is satisfied (NUMERIC type)
   */
  public INDArray lte(INDArray x, double y) {
    return Nd4j.exec(new ScalarLessThanOrEqual(x, y));
  }

  /**
   * Less than or equal to operation: elementwise x &lt;= y
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input 1 (NDARRAY type)
   * @param y Input 2 (NDARRAY type)
   * @return output Output Boolean array out, with values true/false based on where the condition is satisfied (NUMERIC type)
   */
  public INDArray lte(INDArray x, INDArray y) {
    INDArray[] __tmp = Nd4j.exec(new LessThanOrEqual(x, y));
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
   * Returns a boolean mask of equal shape to the input, where the condition is satisfied - value 1 where satisfied, 0 otherwise
   *
   * @param in Input (NUMERIC type)
   * @param condition Condition
   * @return output Boolean mask (NUMERIC type)
   */
  public INDArray matchCondition(INDArray in, Condition condition) {
    NDValidation.validateNumerical("matchCondition", "in", in);
    return Nd4j.exec(new MatchConditionTransform(in, condition));
  }

  /**
   * Returns a count of the number of elements that satisfy the condition
   *
   * @param in Input (NUMERIC type)
   * @param condition Condition
   * @return output Number of elements that the condition is satisfied for (NUMERIC type)
   */
  public INDArray matchConditionCount(INDArray in, Condition condition) {
    NDValidation.validateNumerical("matchConditionCount", "in", in);
    return Nd4j.exec(new MatchCondition(in, condition));
  }

  /**
   * Returns a count of the number of elements that satisfy the condition (for each slice along the specified dimensions)
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param in Input variable (NUMERIC type)
   * @param condition Condition
   * @param keepDim If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Number of elements that the condition is satisfied for (NUMERIC type)
   */
  public INDArray matchConditionCount(INDArray in, Condition condition, boolean keepDim,
      long... dimensions) {
    NDValidation.validateNumerical("matchConditionCount", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new MatchCondition(in, condition, keepDim, dimensions));
  }

  /**
   * Returns a count of the number of elements that satisfy the condition (for each slice along the specified dimensions)
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param in Input variable (NUMERIC type)
   * @param condition Condition
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Number of elements that the condition is satisfied for (NUMERIC type)
   */
  public INDArray matchConditionCount(INDArray in, Condition condition, long... dimensions) {
    NDValidation.validateNumerical("matchConditionCount", "in", in);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new MatchCondition(in, condition, false, dimensions));
  }

  /**
   * Max array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray max(INDArray x, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("max", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Max(x, keepDims, dimensions));
  }

  /**
   * Max array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray max(INDArray x, long... dimensions) {
    NDValidation.validateNumerical("max", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Max(x, false, dimensions));
  }

  /**
   * Element-wise maximum operation: out[i] = max(first[i], second[i])
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param first First input array (NUMERIC type)
   * @param second Second input array (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray max(INDArray first, INDArray second) {
    NDValidation.validateNumerical("max", "first", first);
    NDValidation.validateNumerical("max", "second", second);
    INDArray[] __tmp = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.Max(first, second));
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
   * Mean (average) array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray mean(INDArray x, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("mean", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Mean(x, keepDims, dimensions));
  }

  /**
   * Mean (average) array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray mean(INDArray x, long... dimensions) {
    NDValidation.validateNumerical("mean", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Mean(x, false, dimensions));
  }

  /**
   * Mean (average) array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (INT type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray mean(INDArray x, INDArray dimensions, boolean keepDims) {
    NDValidation.validateNumerical("mean", "x", x);
    NDValidation.validateInteger("mean", "dimensions", dimensions);
    return Nd4j.exec(new Mean(x, dimensions, keepDims));
  }

  /**
   * Mean (average) array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (INT type)
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray mean(INDArray x, INDArray dimensions) {
    NDValidation.validateNumerical("mean", "x", x);
    NDValidation.validateInteger("mean", "dimensions", dimensions);
    return Nd4j.exec(new Mean(x, dimensions, false));
  }

  /**
   * The merge operation is a control operation that forwards the either of the inputs to the output, when
   * the first of them becomes available. If both are available, the output is undefined (either input could
   * be forwarded to the output)
   *
   * @param x Input variable (NDARRAY type)
   * @param y Input variable (NDARRAY type)
   * @return output Output (NDARRAY type)
   */
  public INDArray merge(INDArray x, INDArray y) {
    INDArray[] __tmp = Nd4j.exec(new Merge(x, y));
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
   * Minimum array reduction operation, optionally along specified dimensions. out = min(in)
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray min(INDArray x, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("min", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Min(x, keepDims, dimensions));
  }

  /**
   * Minimum array reduction operation, optionally along specified dimensions. out = min(in)
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output Reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray min(INDArray x, long... dimensions) {
    NDValidation.validateNumerical("min", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Min(x, false, dimensions));
  }

  /**
   * Element-wise minimum operation: out[i] = min(first[i], second[i])
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * @param first First input array (NUMERIC type)
   * @param second Second input array (NUMERIC type)
   * @return output Second input array (NUMERIC type)
   */
  public INDArray min(INDArray first, INDArray second) {
    NDValidation.validateNumerical("min", "first", first);
    NDValidation.validateNumerical("min", "second", second);
    INDArray[] __tmp = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.Min(first, second));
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
   * Return a scalar array reflecting the min or max value for a given data type.
   *
   * @param datatype The input target data type represented as an int
   * @param minOrMax The min or max (0 or 1) value to return
   * @return output Output array (after casting) (NDARRAY type)
   */
  public INDArray minMax(int datatype, int minOrMax) {
    INDArray[] __tmp = Nd4j.exec(new MinMaxDataType(datatype, minOrMax));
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
   * Matrix multiplication: out = mmul(x,y)
   * Supports specifying transpose argument to perform operation such as mmul(a^T, b), etc.
   *
   * @param x First input variable (NUMERIC type)
   * @param y Second input variable (NUMERIC type)
   * @param transposeX Transpose x (first argument)
   * @param transposeY Transpose y (second argument)
   * @param transposeZ Transpose result array
   * @return output  (NUMERIC type)
   */
  public INDArray mmul(INDArray x, INDArray y, boolean transposeX, boolean transposeY,
      boolean transposeZ) {
    NDValidation.validateNumerical("mmul", "x", x);
    NDValidation.validateNumerical("mmul", "y", y);
    INDArray[] __tmp = Nd4j.exec(new Mmul(x, y, transposeX, transposeY, transposeZ));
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
   * Matrix multiplication: out = mmul(x,y)
   * Supports specifying transpose argument to perform operation such as mmul(a^T, b), etc.
   *
   * @param x First input variable (NUMERIC type)
   * @param y Second input variable (NUMERIC type)
   * @return output  (NUMERIC type)
   */
  public INDArray mmul(INDArray x, INDArray y) {
    NDValidation.validateNumerical("mmul", "x", x);
    NDValidation.validateNumerical("mmul", "y", y);
    INDArray[] __tmp = Nd4j.exec(new Mmul(x, y, false, false, false));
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
   * Not equals operation: elementwise x != y
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input array (NDARRAY type)
   * @param y Double value argument to use in operation
   * @return output Boolean array out, with values true/false based on where the condition is satisfied (NUMERIC type)
   */
  public INDArray neq(INDArray x, double y) {
    return Nd4j.exec(new ScalarNotEquals(x, y));
  }

  /**
   * Not equal to operation: elementwise x != y
   * If x and y arrays have equal shape, the output shape is the same as these inputs.
   *
   * Note: supports broadcasting if x and y have different shapes and are broadcastable.
   * For example, if X has shape [1,10] and Y has shape [5,10] then op(X,Y) has output shape [5,10]
   * Broadcast rules are the same as NumPy: https://docs.scipy.org/doc/numpy/user/basics.broadcasting.html
   *
   * Return boolean array with values true where satisfied, or false otherwise.
   *
   * @param x Input 1 (NDARRAY type)
   * @param y Input 2 (NDARRAY type)
   * @return output Boolean array out, with values true/false based on where the condition is satisfied (NDARRAY type)
   */
  public INDArray neq(INDArray x, INDArray y) {
    INDArray[] __tmp = Nd4j.exec(new NotEqualTo(x, y));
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
   * Norm1 (L1 norm) reduction operation: The output contains the L1 norm for each tensor/subset along the specified dimensions:
   * out = sum_i abs(x[i])
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions dimensions to reduce over (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray norm1(INDArray x, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("norm1", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Norm1(x, keepDims, dimensions));
  }

  /**
   * Norm1 (L1 norm) reduction operation: The output contains the L1 norm for each tensor/subset along the specified dimensions:
   * out = sum_i abs(x[i])
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions dimensions to reduce over (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray norm1(INDArray x, long... dimensions) {
    NDValidation.validateNumerical("norm1", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Norm1(x, false, dimensions));
  }

  /**
   * Norm2 (L2 norm) reduction operation: The output contains the L2 norm for each tensor/subset along the specified dimensions:
   * out = sqrt(sum_i x[i]^2)
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions dimensions dimensions to reduce over (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray norm2(INDArray x, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("norm2", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Norm2(x, keepDims, dimensions));
  }

  /**
   * Norm2 (L2 norm) reduction operation: The output contains the L2 norm for each tensor/subset along the specified dimensions:
   * out = sqrt(sum_i x[i]^2)
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions dimensions dimensions to reduce over (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray norm2(INDArray x, long... dimensions) {
    NDValidation.validateNumerical("norm2", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Norm2(x, false, dimensions));
  }

  /**
   * Max norm (infinity norm) reduction operation: The output contains the max norm for each tensor/subset along the
   * specified dimensions:
   * out = max(abs(x[i]))
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions dimensions to reduce over (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray normmax(INDArray x, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("normmax", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new NormMax(x, keepDims, dimensions));
  }

  /**
   * Max norm (infinity norm) reduction operation: The output contains the max norm for each tensor/subset along the
   * specified dimensions:
   * out = max(abs(x[i]))
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions dimensions to reduce over (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray normmax(INDArray x, long... dimensions) {
    NDValidation.validateNumerical("normmax", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new NormMax(x, false, dimensions));
  }

  /**
   * Convert the array to a one-hot array with values and  for each entry
   * If input has shape [ a, ..., n] then output has shape [ a, ..., n, depth],
   * with {out[i, ..., j, in[i,...,j]]  with other values being set to
   *
   * @param indices Indices - value 0 to depth-1 (NUMERIC type)
   * @param depth Number of classes
   * @param axis
   * @param on
   * @param off
   * @param dataType Output data type
   * @return output Output variable (NUMERIC type)
   */
  public INDArray oneHot(INDArray indices, int depth, int axis, double on, double off,
      DataType dataType) {
    NDValidation.validateNumerical("oneHot", "indices", indices);
    INDArray[] __tmp = Nd4j.exec(new OneHot(indices, depth, axis, on, off, dataType));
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
   * Convert the array to a one-hot array with values and  for each entry
   * If input has shape [ a, ..., n] then output has shape [ a, ..., n, depth],
   * with {out[i, ..., j, in[i,...,j]]  with other values being set to
   *
   * @param indices Indices - value 0 to depth-1 (NUMERIC type)
   * @param depth Number of classes
   * @param axis
   * @param on
   * @param off
   * @return output Output variable (NUMERIC type)
   */
  public INDArray oneHot(INDArray indices, int depth, int axis, double on, double off) {
    NDValidation.validateNumerical("oneHot", "indices", indices);
    INDArray[] __tmp = Nd4j.exec(new OneHot(indices, depth, axis, on, off, DataType.FLOAT));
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
   * Convert the array to a one-hot array with values 0 and 1 for each entry
   * If input has shape [ a, ..., n] then output has shape [ a, ..., n, depth],
   * with out[i, ..., j, in[i,...,j]] = 1 with other values being set to 0
   * see oneHot(SDVariable, int, int, double, double)
   *
   * @param indices Indices - value 0 to depth-1 (NUMERIC type)
   * @param depth Number of classes
   * @return output Output variable (NUMERIC type)
   */
  public INDArray oneHot(INDArray indices, int depth) {
    NDValidation.validateNumerical("oneHot", "indices", indices);
    INDArray[] __tmp = Nd4j.exec(new OneHot(indices, depth));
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
   * Return a variable of all 1s, with the same shape as the input variable. Note that this is dynamic:
   * if the input shape changes in later execution, the returned variable's shape will also be updated
   *
   * @param input Input INDArray  (NDARRAY type)
   * @return output A new INDArray  with the same (dynamic) shape as the input (NUMERIC type)
   */
  public INDArray onesLike(INDArray input) {
    INDArray[] __tmp = Nd4j.exec(new OnesLike(input));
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
   * As per onesLike(String, SDVariable) but the output datatype may be specified
   *
   * @param input  (NDARRAY type)
   * @param dataType
   * @return output  (NUMERIC type)
   */
  public INDArray onesLike(INDArray input, DataType dataType) {
    INDArray[] __tmp = Nd4j.exec(new OnesLike(input, dataType));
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
   * Percentile q along the given axes (every axis when none are given): the sorted TAD's element at the
   * position the native op's interpolation mode picks.
   *
   * @param x Input variable (NUMERIC type)
   * @param q The percentile, in [0, 100]
   * @param interpolation 0 ("lower"), 1 ("higher") or 2 ("nearest")
   * @param axes The axes to reduce over; none reduces every axis (Size: AtLeast(min=0))
   * @return output Reduced array of percentiles (NUMERIC type)
   */
  public INDArray percentile(INDArray x, double q, double interpolation, int... axes) {
    NDValidation.validateNumerical("percentile", "x", x);
    Preconditions.checkArgument(axes.length >= 0, "axes has incorrect size/length. Expected: axes.length >= 0, got %s", axes.length);
    INDArray[] __tmp = Nd4j.exec(new Percentile(x, q, interpolation, axes));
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
   * Percentile q along the given axes (every axis when none are given): the sorted TAD's element at the
   * position the native op's interpolation mode picks.
   *
   * @param x Input variable (NUMERIC type)
   * @param q The percentile, in [0, 100]
   * @param axes The axes to reduce over; none reduces every axis (Size: AtLeast(min=0))
   * @return output Reduced array of percentiles (NUMERIC type)
   */
  public INDArray percentile(INDArray x, double q, int... axes) {
    NDValidation.validateNumerical("percentile", "x", x);
    Preconditions.checkArgument(axes.length >= 0, "axes has incorrect size/length. Expected: axes.length >= 0, got %s", axes.length);
    INDArray[] __tmp = Nd4j.exec(new Percentile(x, q, 2.0, axes));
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
   * Array permutation operation: permute the dimensions according to the specified permutation indices.
   * Example: if input has shape [a,b,c] and dimensions = [2,0,1] the output has shape [c,a,b]
   *
   * @param x Input variable (NDARRAY type)
   * @param dimensions Permute dimensions (INT type)
   * @return output Output variable (permuted input) (NUMERIC type)
   */
  public INDArray permute(INDArray x, INDArray dimensions) {
    NDValidation.validateInteger("permute", "dimensions", dimensions);
    INDArray[] __tmp = Nd4j.exec(new Permute(x, dimensions));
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
   * Array permutation operation: permute the dimensions according to the specified permutation indices.
   * Example: if input has shape [a,b,c] and dimensions = [2,0,1] the output has shape [c,a,b]
   *
   * @param x Input variable (NDARRAY type)
   * @param dimensions  (Size: AtLeast(min=0))
   * @return output Output variable (permuted input) (NUMERIC type)
   */
  public INDArray permute(INDArray x, long... dimensions) {
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    INDArray[] __tmp = Nd4j.exec(new Permute(x, dimensions));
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
   * Product array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output  (NUMERIC type)
   */
  public INDArray prod(INDArray x, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("prod", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Prod(x, keepDims, dimensions));
  }

  /**
   * Product array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output  (NUMERIC type)
   */
  public INDArray prod(INDArray x, long... dimensions) {
    NDValidation.validateNumerical("prod", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Prod(x, false, dimensions));
  }

  /**
   * Product array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (INT type)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @return output  (NUMERIC type)
   */
  public INDArray prod(INDArray x, INDArray dimensions, boolean keepDims) {
    NDValidation.validateNumerical("prod", "x", x);
    NDValidation.validateInteger("prod", "dimensions", dimensions);
    return Nd4j.exec(new Prod(x, dimensions, keepDims));
  }

  /**
   * Product array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (INT type)
   * @return output  (NUMERIC type)
   */
  public INDArray prod(INDArray x, INDArray dimensions) {
    NDValidation.validateNumerical("prod", "x", x);
    NDValidation.validateInteger("prod", "dimensions", dimensions);
    return Nd4j.exec(new Prod(x, dimensions, false));
  }

  /**
   * Create a new variable with a 1d array, where the values start at from and increment by step
   * up to (but not including) limit.
   * For example, range(1.0, 3.0, 0.5) will return [1.0, 1.5, 2.0, 2.5]
   *
   * @param from Initial/smallest value
   * @param to Largest value (exclusive)
   * @param step Step size
   * @param dataType
   * @return output INDArray  with the specified values (NUMERIC type)
   */
  public INDArray range(double from, double to, double step, DataType dataType) {
    INDArray[] __tmp = Nd4j.exec(new Range(from, to, step, dataType));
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
   * Create a new variable with a 1d array, where the values start at from and increment by step
   * up to (but not including) limit.
   * For example, range(1.0, 3.0, 0.5) will return [1.0, 1.5, 2.0, 2.5]
   *
   * @param from Initial/smallest value (NUMERIC type)
   * @param to Largest value (exclusive) (NUMERIC type)
   * @param step Step size (NUMERIC type)
   * @param dataType
   * @return output INDArray  with the specified values (NUMERIC type)
   */
  public INDArray range(INDArray from, INDArray to, INDArray step, DataType dataType) {
    NDValidation.validateNumerical("range", "from", from);
    NDValidation.validateNumerical("range", "to", to);
    NDValidation.validateNumerical("range", "step", step);
    INDArray[] __tmp = Nd4j.exec(new Range(from, to, step, dataType));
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
   * Returns the rank (number of dimensions, i.e., length(shape)) of the specified INDArray  as a 0D scalar variable
   *
   * @param in Input variable (NDARRAY type)
   * @return output (scalar) output variable with value equal to the rank of the input variable (NUMERIC type)
   */
  public INDArray rank(INDArray in) {
    INDArray[] __tmp = Nd4j.exec(new Rank(in));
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
   * A tensor with the shape of input minus the specified axis with elements repeated along the specified axis.
   *
   * @param input Input value to repeat (NUMERIC type)
   * @param repeats A 1d input representing the number of inputs of repeats for each element. (NUMERIC type)
   * @param axis Data type of the output array
   * @return output A tensor with the shape of input minus the specified axis (NUMERIC type)
   */
  public INDArray repeat(INDArray input, INDArray repeats, int axis) {
    NDValidation.validateNumerical("repeat", "input", input);
    NDValidation.validateNumerical("repeat", "repeats", repeats);
    INDArray[] __tmp = Nd4j.exec(new Repeat(input, repeats, axis));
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
   * Element-wise replace where condition:
   * out[i] = from[i] if condition(update[i]) is satisfied, or
   * out[i] = update[i] if condition(update[i]) is NOT satisfied
   *
   * @param update Source array (NUMERIC type)
   * @param from Replacement values array (used conditionally). Must be same shape as 'update' array (NUMERIC type)
   * @param condition Condition to check on update array elements
   * @return output New array with values replaced where condition is satisfied (NUMERIC type)
   */
  public INDArray replaceWhere(INDArray update, INDArray from, Condition condition) {
    NDValidation.validateNumerical("replaceWhere", "update", update);
    NDValidation.validateNumerical("replaceWhere", "from", from);
    return Nd4j.exec(new CompareAndReplace(update, from, condition));
  }

  /**
   * Element-wise replace where condition:
   * out[i] = value if condition(update[i]) is satisfied, or
   * out[i] = update[i] if condition(update[i]) is NOT satisfied
   *
   * @param update Source array (NUMERIC type)
   * @param value Value to set at the output, if the condition is satisfied
   * @param condition Condition to check on update array elements
   * @return output New array with values replaced where condition is satisfied (NUMERIC type)
   */
  public INDArray replaceWhere(INDArray update, double value, Condition condition) {
    NDValidation.validateNumerical("replaceWhere", "update", update);
    return Nd4j.exec(new CompareAndSet(update, value, condition));
  }

  /**
   * Reshape the input variable to the specified (fixed) shape. The output variable will have the same values as the
   * input, but with the specified shape.
   * Note that prod(shape) must match length(input) == prod(input.shape)
   *
   * @param x Input variable (NDARRAY type)
   * @param shape New shape for variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray reshape(INDArray x, INDArray shape) {
    NDValidation.validateNumerical("reshape", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new Reshape(x, shape));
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
   * Reshape the input variable to the specified (fixed) shape. The output variable will have the same values as the
   * input, but with the specified shape.
   * Note that prod(shape) must match length(input) == prod(input.shape)
   *
   * @param x Input variable (NDARRAY type)
   * @param shape New shape for variable (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray reshape(INDArray x, long... shape) {
    Preconditions.checkArgument(shape.length >= 0, "shape has incorrect size/length. Expected: shape.length >= 0, got %s", shape.length);
    INDArray[] __tmp = Nd4j.exec(new Reshape(x, shape));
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
   * Reshape the input variable to the shape and order of shapeTemplate. Only the template's shape and order are
   * read, never its values. The output is a view of the input when its layout allows one, otherwise a copy.
   * Note that length(shapeTemplate) must match length(input)
   *
   * @param x Input variable (NDARRAY type)
   * @param shapeTemplate Array whose shape and order (not values) give the new shape (NDARRAY type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray reshapeAs(INDArray x, INDArray shapeTemplate) {
    INDArray[] __tmp = Nd4j.exec(new ReshapeAs(x, shapeTemplate));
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
   * Reverse the values of an array for the specified dimensions
   * If input is:
   * [ 1, 2, 3]
   * [ 4, 5, 6]
   * then
   * reverse(in, 0):
   * [3, 2, 1]
   * [6, 5, 4]
   * reverse(in, 1):
   * [4, 5, 6]
   * [1, 2 3]
   *
   * @param x Input variable (NDARRAY type)
   * @param dimensions Input variable (Size: AtLeast(min=0))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray reverse(INDArray x, long... dimensions) {
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    INDArray[] __tmp = Nd4j.exec(new Reverse(x, dimensions));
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
   * Reverse sequence op: for each slice along dimension seqDimension, the first seqLength values are reversed
   *
   * @param x Input variable (NDARRAY type)
   * @param seq_lengths Length of the sequences (INT type)
   * @param seqDim Sequence dimension
   * @param batchDim Batch dimension
   * @return output Reversed sequences (NUMERIC type)
   */
  public INDArray reverseSequence(INDArray x, INDArray seq_lengths, int seqDim, int batchDim) {
    NDValidation.validateInteger("reverseSequence", "seq_lengths", seq_lengths);
    INDArray[] __tmp = Nd4j.exec(new ReverseSequence(x, seq_lengths, seqDim, batchDim));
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
   * Reverse sequence op: for each slice along dimension seqDimension, the first seqLength values are reversed
   *
   * @param x Input variable (NDARRAY type)
   * @param seq_lengths Length of the sequences (INT type)
   * @return output Reversed sequences (NUMERIC type)
   */
  public INDArray reverseSequence(INDArray x, INDArray seq_lengths) {
    NDValidation.validateInteger("reverseSequence", "seq_lengths", seq_lengths);
    INDArray[] __tmp = Nd4j.exec(new ReverseSequence(x, seq_lengths, -1, 0));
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
   * Element-wise scalar floor modulus operation: out = floorMod(in, value).
   * i.e., returns the remainder after division by 'value'
   *
   * @param in Input variable (NUMERIC type)
   * @param value Scalar value to compare
   * @return output Output variable (NUMERIC type)
   */
  public INDArray scalarFloorMod(INDArray in, double value) {
    NDValidation.validateNumerical("scalarFloorMod", "in", in);
    return Nd4j.exec(new ScalarFMod(in, value));
  }

  /**
   * Element-wise scalar maximum operation: out = max(in, value)
   *
   * @param in Input variable (NUMERIC type)
   * @param value Scalar value to compare
   * @return output Scalar value to compare (NUMERIC type)
   */
  public INDArray scalarMax(INDArray in, double value) {
    NDValidation.validateNumerical("scalarMax", "in", in);
    return Nd4j.exec(new ScalarMax(in, value));
  }

  /**
   * Element-wise scalar minimum operation: out = min(in, value)
   *
   * @param in Input variable (NUMERIC type)
   * @param value Scalar value to compare
   * @return output Output variable (NUMERIC type)
   */
  public INDArray scalarMin(INDArray in, double value) {
    NDValidation.validateNumerical("scalarMin", "in", in);
    return Nd4j.exec(new ScalarMin(in, value));
  }

  /**
   * Return a variable with equal shape to the input, but all elements set to value 'set'
   *
   * @param in Input variable (NUMERIC type)
   * @param set Value to set
   * @return output Output variable (NUMERIC type)
   */
  public INDArray scalarSet(INDArray in, double set) {
    NDValidation.validateNumerical("scalarSet", "in", in);
    return Nd4j.exec(new ScalarSet(in, set));
  }

  /**
   * Scatter addition operation.
   *
   * If indices is rank 0 (a scalar), then out[index, ...] = out[index, ...] + op(updates[...])
   * If indices is rank 1 (a vector), then for each position i, out[indices[i], ...] = out[indices[i], ...] + op(updates[i, ...])
   * If indices is rank 2+, then for each position (i,...,k), out[indices[i], ..., indices[k], ...] = out[indices[i], ..., indices[k], ...]  + op(updates[i, ..., k, ...])
   * Note that if multiple indices refer to the same location, the contributions from each is handled correctly.
   *
   * @param ref Initial/source variable (NUMERIC type)
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates to add to the initial/source array (NUMERIC type)
   * @return output The updated variable (NUMERIC type)
   */
  public INDArray scatterAdd(INDArray ref, INDArray indices, INDArray updates) {
    NDValidation.validateNumerical("scatterAdd", "ref", ref);
    NDValidation.validateNumerical("scatterAdd", "indices", indices);
    NDValidation.validateNumerical("scatterAdd", "updates", updates);
    INDArray[] __tmp = Nd4j.exec(new ScatterAdd(ref, indices, updates));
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
   * Scatter division operation.
   *
   * If indices is rank 0 (a scalar), then out[index, ...] = out[index, ...] + op(updates[...])
   * If indices is rank 1 (a vector), then for each position i, out[indices[i], ...] = out[indices[i], ...] + op(updates[i, ...])
   * If indices is rank 2+, then for each position (i,...,k), out[indices[i], ..., indices[k], ...] = out[indices[i], ..., indices[k], ...]  + op(updates[i, ..., k, ...])
   * Note that if multiple indices refer to the same location, the contributions from each is handled correctly.
   *
   * @param ref Initial/source variable (NUMERIC type)
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates to add to the initial/source array (NUMERIC type)
   * @return output The updated variable (NUMERIC type)
   */
  public INDArray scatterDiv(INDArray ref, INDArray indices, INDArray updates) {
    NDValidation.validateNumerical("scatterDiv", "ref", ref);
    NDValidation.validateNumerical("scatterDiv", "indices", indices);
    NDValidation.validateNumerical("scatterDiv", "updates", updates);
    INDArray[] __tmp = Nd4j.exec(new ScatterDiv(ref, indices, updates));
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
   * Scatter max operation.
   * Maximizes values from the input tensor
   * along the indices specified.
   *
   * If indices is rank 0 (a scalar), then out[index, ...] = out[index, ...] + op(updates[...])
   * If indices is rank 1 (a vector), then for each position i, out[indices[i], ...] = out[indices[i], ...] + op(updates[i, ...])
   * If indices is rank 2+, then for each position (i,...,k), out[indices[i], ..., indices[k], ...] = out[indices[i], ..., indices[k], ...]  + op(updates[i, ..., k, ...])
   * Note that if multiple indices refer to the same location, the contributions from each is handled correctly.
   *
   * @param ref Initial/source variable (NUMERIC type)
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates to add to the initial/source array (NUMERIC type)
   * @return output The updated variable (NUMERIC type)
   */
  public INDArray scatterMax(INDArray ref, INDArray indices, INDArray updates) {
    NDValidation.validateNumerical("scatterMax", "ref", ref);
    NDValidation.validateNumerical("scatterMax", "indices", indices);
    NDValidation.validateNumerical("scatterMax", "updates", updates);
    INDArray[] __tmp = Nd4j.exec(new ScatterMax(ref, indices, updates));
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
   * Scatter min operation.
   *  Minimizes values from the input tensor
   * along the indices specified.
   *
   * If indices is rank 0 (a scalar), then out[index, ...] = out[index, ...] + op(updates[...])
   * If indices is rank 1 (a vector), then for each position i, out[indices[i], ...] = out[indices[i], ...] + op(updates[i, ...])
   * If indices is rank 2+, then for each position (i,...,k), out[indices[i], ..., indices[k], ...] = out[indices[i], ..., indices[k], ...]  + op(updates[i, ..., k, ...])
   * Note that if multiple indices refer to the same location, the contributions from each is handled correctly.
   *
   * @param ref Initial/source variable (NUMERIC type)
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates to add to the initial/source array (NUMERIC type)
   * @return output The updated variable (NUMERIC type)
   */
  public INDArray scatterMin(INDArray ref, INDArray indices, INDArray updates) {
    NDValidation.validateNumerical("scatterMin", "ref", ref);
    NDValidation.validateNumerical("scatterMin", "indices", indices);
    NDValidation.validateNumerical("scatterMin", "updates", updates);
    INDArray[] __tmp = Nd4j.exec(new ScatterMin(ref, indices, updates));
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
   * Scatter multiplication operation.
   *  Multiplies values from the input tensor
   * along the indices specified.
   *
   * If indices is rank 0 (a scalar), then out[index, ...] = out[index, ...] + op(updates[...])
   * If indices is rank 1 (a vector), then for each position i, out[indices[i], ...] = out[indices[i], ...] + op(updates[i, ...])
   * If indices is rank 2+, then for each position (i,...,k), out[indices[i], ..., indices[k], ...] = out[indices[i], ..., indices[k], ...]  + op(updates[i, ..., k, ...])
   * Note that if multiple indices refer to the same location, the contributions from each is handled correctly.
   *
   * @param ref Initial/source variable (NUMERIC type)
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates to add to the initial/source array (NUMERIC type)
   * @return output The updated variable (NUMERIC type)
   */
  public INDArray scatterMul(INDArray ref, INDArray indices, INDArray updates) {
    NDValidation.validateNumerical("scatterMul", "ref", ref);
    NDValidation.validateNumerical("scatterMul", "indices", indices);
    NDValidation.validateNumerical("scatterMul", "updates", updates);
    INDArray[] __tmp = Nd4j.exec(new ScatterMul(ref, indices, updates));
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
   * Scatter updates into a new array of the given shape at the given indices (ND form).
   *
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates array (NUMERIC type)
   * @param shape Shape of the output array (NUMERIC type)
   * @return output Array with updates applied, of the given shape (NUMERIC type)
   */
  public INDArray scatterNd(INDArray indices, INDArray updates, INDArray shape) {
    NDValidation.validateNumerical("scatterNd", "indices", indices);
    NDValidation.validateNumerical("scatterNd", "updates", updates);
    NDValidation.validateNumerical("scatterNd", "shape", shape);
    INDArray[] __tmp = Nd4j.exec(new ScatterNd(indices, updates, shape));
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
   * Scatter ND Add.
   * Multiple dimension version of scatter add
   * that allows addition along multi dimensional
   * indexes.
   *
   * If indices is rank 0 (a scalar), then out[index, ...] = out[index, ...] + op(updates[...])
   * If indices is rank 1 (a vector), then for each position i, out[indices[i], ...] = out[indices[i], ...] + op(updates[i, ...])
   * If indices is rank 2+, then for each position (i,...,k), out[indices[i], ..., indices[k], ...] = out[indices[i], ..., indices[k], ...]  + op(updates[i, ..., k, ...])
   * Note that if multiple indices refer to the same location, the contributions from each is handled correctly.
   *
   * @param ref Initial/source variable (NUMERIC type)
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates to add to the initial/source array (NUMERIC type)
   * @return output The updated variable (NUMERIC type)
   */
  public INDArray scatterNdAdd(INDArray ref, INDArray indices, INDArray updates) {
    NDValidation.validateNumerical("scatterNdAdd", "ref", ref);
    NDValidation.validateNumerical("scatterNdAdd", "indices", indices);
    NDValidation.validateNumerical("scatterNdAdd", "updates", updates);
    INDArray[] __tmp = Nd4j.exec(new ScatterNdAdd(ref, indices, updates));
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
   * Scatter ND Subtraction operation.
   *  Subtract dimension version of scatter add
   * that allows addition along multi dimensional
   * indexes.
   *
   * If indices is rank 0 (a scalar), then out[index, ...] = out[index, ...] + op(updates[...])
   * If indices is rank 1 (a vector), then for each position i, out[indices[i], ...] = out[indices[i], ...] + op(updates[i, ...])
   * If indices is rank 2+, then for each position (i,...,k), out[indices[i], ..., indices[k], ...] = out[indices[i], ..., indices[k], ...]  + op(updates[i, ..., k, ...])
   * Note that if multiple indices refer to the same location, the contributions from each is handled correctly.
   *
   * @param ref Initial/source variable (NUMERIC type)
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates to add to the initial/source array (NUMERIC type)
   * @return output The updated variable (NUMERIC type)
   */
  public INDArray scatterNdSub(INDArray ref, INDArray indices, INDArray updates) {
    NDValidation.validateNumerical("scatterNdSub", "ref", ref);
    NDValidation.validateNumerical("scatterNdSub", "indices", indices);
    NDValidation.validateNumerical("scatterNdSub", "updates", updates);
    INDArray[] __tmp = Nd4j.exec(new ScatterNdSub(ref, indices, updates));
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
   * Scatter ND update operation.
   *  Assign dimension version of scatter add
   * that allows addition along multi dimensional
   * indexes.
   *
   * If indices is rank 0 (a scalar), then out[index, ...] = out[index, ...] + op(updates[...])
   * If indices is rank 1 (a vector), then for each position i, out[indices[i], ...] = out[indices[i], ...] + op(updates[i, ...])
   * If indices is rank 2+, then for each position (i,...,k), out[indices[i], ..., indices[k], ...] = out[indices[i], ..., indices[k], ...]  + op(updates[i, ..., k, ...])
   * Note that if multiple indices refer to the same location, the contributions from each is handled correctly.
   *
   * @param ref Initial/source variable (NUMERIC type)
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates to add to the initial/source array (NUMERIC type)
   * @return output The updated variable (NUMERIC type)
   */
  public INDArray scatterNdUpdate(INDArray ref, INDArray indices, INDArray updates) {
    NDValidation.validateNumerical("scatterNdUpdate", "ref", ref);
    NDValidation.validateNumerical("scatterNdUpdate", "indices", indices);
    NDValidation.validateNumerical("scatterNdUpdate", "updates", updates);
    INDArray[] __tmp = Nd4j.exec(new ScatterNdUpdate(ref, indices, updates));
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
   * Scatter subtraction operation.
   *  Subtracts values from the input tensor
   * along the indices specified.
   *
   * If indices is rank 0 (a scalar), then out[index, ...] = out[index, ...] + op(updates[...])
   * If indices is rank 1 (a vector), then for each position i, out[indices[i], ...] = out[indices[i], ...] + op(updates[i, ...])
   * If indices is rank 2+, then for each position (i,...,k), out[indices[i], ..., indices[k], ...] = out[indices[i], ..., indices[k], ...]  + op(updates[i, ..., k, ...])
   * Note that if multiple indices refer to the same location, the contributions from each is handled correctly.
   *
   * @param ref Initial/source variable (NUMERIC type)
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates to add to the initial/source array (NUMERIC type)
   * @return output The updated variable (NUMERIC type)
   */
  public INDArray scatterSub(INDArray ref, INDArray indices, INDArray updates) {
    NDValidation.validateNumerical("scatterSub", "ref", ref);
    NDValidation.validateNumerical("scatterSub", "indices", indices);
    NDValidation.validateNumerical("scatterSub", "updates", updates);
    INDArray[] __tmp = Nd4j.exec(new ScatterSub(ref, indices, updates));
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
   * Scatter update operation.
   *  Assigns values from the input tensor
   * along the indices specified.
   *
   * If indices is rank 0 (a scalar), then out[index, ...] = out[index, ...] + op(updates[...])
   * If indices is rank 1 (a vector), then for each position i, out[indices[i], ...] = out[indices[i], ...] + op(updates[i, ...])
   * If indices is rank 2+, then for each position (i,...,k), out[indices[i], ..., indices[k], ...] = out[indices[i], ..., indices[k], ...]  + op(updates[i, ..., k, ...])
   * Note that if multiple indices refer to the same location, the contributions from each is handled correctly.
   *
   * @param ref Initial/source variable (NUMERIC type)
   * @param indices Indices array (NUMERIC type)
   * @param updates Updates to add to the initial/source array (NUMERIC type)
   * @return output The updated variable (NUMERIC type)
   */
  public INDArray scatterUpdate(INDArray ref, INDArray indices, INDArray updates) {
    NDValidation.validateNumerical("scatterUpdate", "ref", ref);
    NDValidation.validateNumerical("scatterUpdate", "indices", indices);
    NDValidation.validateNumerical("scatterUpdate", "updates", updates);
    INDArray[] __tmp = Nd4j.exec(new ScatterUpdate(ref, indices, updates));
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
   * Segment max operation.
   *
   * If data =     [3, 6, 1, 4, 9, 2, 8]
   * segmentIds =  [0, 0, 1, 1, 1, 2, 2]
   * then output = [6, 9, 8] = [op(3,6), op(1,4,9), op(2,8)]
   * Note that the segment IDs must be sorted from smallest to largest segment.
   * See {unsortedSegment (String, SDVariable, SDVariable, int) ops
   * for the same op without this sorted requirement
   *
   * @param data Data to perform segment max on (NDARRAY type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @return output Segment output (NUMERIC type)
   */
  public INDArray segmentMax(INDArray data, INDArray segmentIds) {
    NDValidation.validateNumerical("segmentMax", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new SegmentMax(data, segmentIds));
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
   * Segment mean operation.
   *
   * If data =     [3, 6, 1, 4, 9, 2, 8]
   * segmentIds =  [0, 0, 1, 1, 1, 2, 2]
   * then output = [6, 9, 8] = [op(3,6), op(1,4,9), op(2,8)]
   * Note that the segment IDs must be sorted from smallest to largest segment.
   * See {unsortedSegment (String, SDVariable, SDVariable, int) ops
   * for the same op without this sorted requirement
   *
   * @param data Data to perform segment max on (NDARRAY type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @return output Segment output (NUMERIC type)
   */
  public INDArray segmentMean(INDArray data, INDArray segmentIds) {
    NDValidation.validateNumerical("segmentMean", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new SegmentMean(data, segmentIds));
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
   * Segment min operation.
   *
   * If data =     [3, 6, 1, 4, 9, 2, 8]
   * segmentIds =  [0, 0, 1, 1, 1, 2, 2]
   * then output = [6, 9, 8] = [op(3,6), op(1,4,9), op(2,8)]
   * Note that the segment IDs must be sorted from smallest to largest segment.
   * See {unsortedSegment (String, SDVariable, SDVariable, int) ops
   * for the same op without this sorted requirement
   *
   * @param data Data to perform segment max on (NDARRAY type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @return output Segment output (NUMERIC type)
   */
  public INDArray segmentMin(INDArray data, INDArray segmentIds) {
    NDValidation.validateNumerical("segmentMin", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new SegmentMin(data, segmentIds));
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
   * Segment product operation.
   *
   * If data =     [3, 6, 1, 4, 9, 2, 8]
   * segmentIds =  [0, 0, 1, 1, 1, 2, 2]
   * then output = [6, 9, 8] = [op(3,6), op(1,4,9), op(2,8)]
   * Note that the segment IDs must be sorted from smallest to largest segment.
   * See {unsortedSegment (String, SDVariable, SDVariable, int) ops
   * for the same op without this sorted requirement
   *
   * @param data Data to perform segment max on (NDARRAY type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @return output Segment output (NUMERIC type)
   */
  public INDArray segmentProd(INDArray data, INDArray segmentIds) {
    NDValidation.validateNumerical("segmentProd", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new SegmentProd(data, segmentIds));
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
   * Segment sum operation.
   *
   * If data =     [3, 6, 1, 4, 9, 2, 8]
   * segmentIds =  [0, 0, 1, 1, 1, 2, 2]
   * then output = [6, 9, 8] = [op(3,6), op(1,4,9), op(2,8)]
   * Note that the segment IDs must be sorted from smallest to largest segment.
   * See {unsortedSegment (String, SDVariable, SDVariable, int) ops
   * for the same op without this sorted requirement
   *
   * @param data Data to perform segment max on (NDARRAY type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @return output Segment output (NUMERIC type)
   */
  public INDArray segmentSum(INDArray data, INDArray segmentIds) {
    NDValidation.validateNumerical("segmentSum", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new SegmentSum(data, segmentIds));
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
   * Generate a sequence mask (with values 0 or 1) based on the specified lengths
   * Specifically, out[i, ..., k, j] = (j &lt; lengths[i, ..., k] ? 1.0 : 0.0)
   *
   * @param lengths Lengths of the sequences (NUMERIC type)
   * @param maxLen Maximum sequence length
   * @param dataType
   * @return output Output variable (NUMERIC type)
   */
  public INDArray sequenceMask(INDArray lengths, int maxLen, DataType dataType) {
    NDValidation.validateNumerical("sequenceMask", "lengths", lengths);
    INDArray[] __tmp = Nd4j.exec(new SequenceMask(lengths, maxLen, dataType));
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
   * Generate a sequence mask (with values 0 or 1) based on the specified lengths
   * Specifically, out[i, ..., k, j] = (j &lt; lengths[i, ..., k] ? 1.0 : 0.0)
   *
   * @param lengths Lengths of the sequences (NUMERIC type)
   * @param maxLen Maximum sequence length (INT type)
   * @param dataType
   * @return output Output variable (NUMERIC type)
   */
  public INDArray sequenceMask(INDArray lengths, INDArray maxLen, DataType dataType) {
    NDValidation.validateNumerical("sequenceMask", "lengths", lengths);
    NDValidation.validateInteger("sequenceMask", "maxLen", maxLen);
    INDArray[] __tmp = Nd4j.exec(new SequenceMask(lengths, maxLen, dataType));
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
   * see sequenceMask(String, SDVariable, SDVariable, DataType)
   *
   * @param lengths  (NUMERIC type)
   * @param dataType
   * @return output  (NUMERIC type)
   */
  public INDArray sequenceMask(INDArray lengths, DataType dataType) {
    NDValidation.validateNumerical("sequenceMask", "lengths", lengths);
    INDArray[] __tmp = Nd4j.exec(new SequenceMask(lengths, dataType));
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
   * Sets an inplace shape on the passed in input.
   *
   * @param input The input to set the shape of (NDARRAY type)
   * @param shape The shape to set the input to (NUMERIC type)
   */
  public INDArray[] setShape(INDArray input, INDArray shape) {
    NDValidation.validateNumerical("setShape", "shape", shape);
    return Nd4j.exec(new SetShape(input, shape));
  }

  /**
   * Returns the shape of the specified INDArray  as a 1D INDArray
   *
   * @param input Input variable (NDARRAY type)
   * @return output 1D output variable with contents equal to the shape of the input (NUMERIC type)
   */
  public INDArray shape(INDArray input) {
    INDArray[] __tmp = Nd4j.exec(new Shape(input));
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
   * Returns the size (number of elements, i.e., prod(shape)) of the specified INDArray  as a 0D scalar variable
   *
   * @param in Input variable (NDARRAY type)
   * @return output 0D (scalar) output variable with value equal to the number of elements in the specified array (NUMERIC type)
   */
  public INDArray size(INDArray in) {
    INDArray[] __tmp = Nd4j.exec(new Size(in));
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
   * Returns a rank 0 (scalar) variable for the size of the specified dimension.
   * For example, if X has shape [10,20,30] then sizeAt(X,1)=20. Similarly, sizeAt(X,-1)=30
   *
   * @param in Input variable (NDARRAY type)
   * @param dimension Dimension to get size of
   * @return output Scalar INDArray  for size at specified variable (NUMERIC type)
   */
  public INDArray sizeAt(INDArray in, int dimension) {
    INDArray[] __tmp = Nd4j.exec(new SizeAt(in, dimension));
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
   * Get a subset of the specified input, by specifying the first element and the size of the array.
   * For example, if input is:
   * [a, b, c]
   * [d, e, f]
   * then slice(input, begin=[0,1], size=[2,1] will return:
   * [b]
   * [e]
   * Note that for each dimension i, begin[i] + size[i] &lt;= input.size(i)
   *
   * @param input input Variable to get subset of (NDARRAY type)
   * @param begin Beginning index. Must be same length as rank of input array (Size: AtLeast(min=1))
   * @param size Size of the output array. Must be same length as rank of input array (Size: AtLeast(min=1))
   * @return output Subset of the input (NUMERIC type)
   */
  public INDArray slice(INDArray input, int[] begin, int... size) {
    Preconditions.checkArgument(begin.length >= 1, "begin has incorrect size/length. Expected: begin.length >= 1, got %s", begin.length);
    Preconditions.checkArgument(size.length >= 1, "size has incorrect size/length. Expected: size.length >= 1, got %s", size.length);
    INDArray[] __tmp = Nd4j.exec(new Slice(input, begin, size));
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
   * Get a subset of the specified input, by specifying the first element and the size of the array.
   * For example, if input is:
   * [a, b, c]
   * [d, e, f]
   * then slice(input, begin=[0,1], size=[2,1] will return:
   * [b]
   * [e]
   * Note that for each dimension i, begin[i] + size[i] &lt;= input.size(i)
   *
   * @param input input Variable to get subset of (NDARRAY type)
   * @param begin Beginning index. Must be same length as rank of input array (INT type)
   * @param size Size of the output array. Must be same length as rank of input array (INT type)
   * @return output Subset of the input (NUMERIC type)
   */
  public INDArray slice(INDArray input, INDArray begin, INDArray size) {
    NDValidation.validateInteger("slice", "begin", begin);
    NDValidation.validateInteger("slice", "size", size);
    INDArray[] __tmp = Nd4j.exec(new Slice(input, begin, size));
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
   * Create a dense matrix equivalent of a sparse matrix based on the given input.
   *
   * @param indices The indices of the sparse matrix (NUMERIC type)
   * @param shape The output shape (NUMERIC type)
   * @param values The values for the array (NUMERIC type)
   * @return output Populated dense INDArray with given values and indices (NUMERIC type)
   */
  public INDArray sparseToDense(INDArray indices, INDArray shape, INDArray values) {
    NDValidation.validateNumerical("sparseToDense", "indices", indices);
    NDValidation.validateNumerical("sparseToDense", "shape", shape);
    NDValidation.validateNumerical("sparseToDense", "values", values);
    INDArray[] __tmp = Nd4j.exec(new CompatSparseToDense(indices, shape, values));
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
   * Create a dense matrix equivalent of a sparse matrix based on the given input.
   *
   * @param indices The indices of the sparse matrix (NUMERIC type)
   * @param shape The output shape (NUMERIC type)
   * @param values The values for the array (NUMERIC type)
   * @param defaultValue Default value (NUMERIC type)
   * @return output Populated dense INDArray with given values and indices (NUMERIC type)
   */
  public INDArray sparseToDense(INDArray indices, INDArray shape, INDArray values,
      INDArray defaultValue) {
    NDValidation.validateNumerical("sparseToDense", "indices", indices);
    NDValidation.validateNumerical("sparseToDense", "shape", shape);
    NDValidation.validateNumerical("sparseToDense", "values", values);
    NDValidation.validateNumerical("sparseToDense", "defaultValue", defaultValue);
    INDArray[] __tmp = Nd4j.exec(new CompatSparseToDense(indices, shape, values, defaultValue));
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
   * Split a value in to a list of ndarrays.
   *
   * @param input Input to split (NDARRAY type)
   * @param numSplit Number of splits
   * @param splitDim The dimension to split on
   */
  public INDArray[] split(INDArray input, int numSplit, int splitDim) {
    return Nd4j.exec(new Split(input, numSplit, splitDim));
  }

  /**
   * Split a value in to a list of ndarrays.
   *
   * @param input Input to split (NUMERIC type)
   * @param numSplit Number of splits (NUMERIC type)
   * @param splitDim The dimension to split on
   */
  public INDArray[] split(INDArray input, INDArray numSplit, int splitDim) {
    NDValidation.validateNumerical("split", "input", input);
    NDValidation.validateNumerical("split", "numSplit", numSplit);
    return Nd4j.exec(new Split(input, numSplit, splitDim));
  }

  /**
   * Split a value in to a list of ndarrays with varying sizes
   * according to the sizes parameter.
   *
   * @param input Input to split (NDARRAY type)
   * @param sizes The sizes to split by (NDARRAY type)
   * @param numSplit Number of splits
   * @param splitDim The dimension to split on
   */
  public INDArray[] splitV(INDArray input, INDArray sizes, int numSplit, int splitDim) {
    return Nd4j.exec(new SplitV(input, sizes, numSplit, splitDim));
  }

  /**
   * Squared L2 norm: see norm2(String, SDVariable, boolean, int...)
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x  (NUMERIC type)
   * @param keepDims
   * @param dimensions  (Size: AtLeast(min=0))
   * @return output  (NUMERIC type)
   */
  public INDArray squaredNorm(INDArray x, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("squaredNorm", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new SquaredNorm(x, keepDims, dimensions));
  }

  /**
   * Squared L2 norm: see norm2(String, SDVariable, boolean, int...)
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x  (NUMERIC type)
   * @param dimensions  (Size: AtLeast(min=0))
   * @return output  (NUMERIC type)
   */
  public INDArray squaredNorm(INDArray x, long... dimensions) {
    NDValidation.validateNumerical("squaredNorm", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new SquaredNorm(x, false, dimensions));
  }

  /**
   * Remove a single dimension of size 1.
   * For example, if input has shape [a,b,1,c] then squeeze(input, 2) returns an array of shape [a,b,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param axis Size 1 dimension to remove
   * @return output Output variable (NUMERIC type)
   */
  public INDArray squeeze(INDArray x, int axis) {
    NDValidation.validateNumerical("squeeze", "x", x);
    INDArray[] __tmp = Nd4j.exec(new Squeeze(x, axis));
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
   * Remove all dimensions of size 1 from the input tensor.
   * For example, if input has shape [a,1,b,1,c] then squeezeAll(input) returns an array of shape [a,b,c]
   * This is the NumPy-style squeeze with no axis specified.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Output variable (NUMERIC type)
   */
  public INDArray squeezeAll(INDArray x) {
    NDValidation.validateNumerical("squeezeAll", "x", x);
    INDArray[] __tmp = Nd4j.exec(new Squeeze(x));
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
   * Stack a set of N INDArray of rank X into one rank X+1 variable.
   * If inputs have shape [a,b,c] then output has shape:
   * axis = 0: [N,a,b,c]
   * axis = 1: [a,N,b,c]
   * axis = 2: [a,b,N,c]
   * axis = 3: [a,b,c,N]
   * see unstack(String[], SDVariable, int, int)
   *
   * @param values Input variables to stack. Must have the same shape for all inputs (NDARRAY type)
   * @param axis Axis to stack on
   * @return output Output variable (NDARRAY type)
   */
  public INDArray stack(int axis, INDArray... values) {
    Preconditions.checkArgument(values.length >= 1, "values has incorrect size/length. Expected: values.length >= 1, got %s", values.length);
    INDArray[] __tmp = Nd4j.exec(new Stack(values, axis));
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
   * Standard deviation array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param biasCorrected If true: divide by (N-1) (i.e., sample stdev). If false: divide by N (population stdev)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray standardDeviation(INDArray x, boolean biasCorrected, boolean keepDims,
      long... dimensions) {
    NDValidation.validateNumerical("standardDeviation", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new StandardDeviation(x, biasCorrected, keepDims, dimensions));
  }

  /**
   * Standard deviation array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param biasCorrected If true: divide by (N-1) (i.e., sample stdev). If false: divide by N (population stdev)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray standardDeviation(INDArray x, boolean biasCorrected, long... dimensions) {
    NDValidation.validateNumerical("standardDeviation", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new StandardDeviation(x, biasCorrected, false, dimensions));
  }

  /**
   * Stop-gradient: copies its input, but blocks gradient flow back through it during
   * backpropagation.
   *
   * @param x Input variable (NUMERIC type)
   * @return output Copy of x; gradients do not flow back through this op (NUMERIC type)
   */
  public INDArray stopGradient(INDArray x) {
    NDValidation.validateNumerical("stopGradient", "x", x);
    INDArray[] __tmp = Nd4j.exec(new StopGradient(x));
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
   * Get a subset of the specified input, by specifying the first element, last element, and the strides.
   * For example, if input is:
   * [a, b, c]
   * [d, e, f]
   * [g, h, i]
   * then stridedSlice(input, begin=[0,1], end=[2,2], strides=[2,1], all masks = 0) will return:
   * [b, c]
   * [h, i]
   *
   * @param in Variable to get subset of (NDARRAY type)
   * @param begin Beginning index (Size: AtLeast(min=1))
   * @param end End index (Size: AtLeast(min=1))
   * @param strides Stride ("step size") for each dimension. For example, stride of 2 means take every second element. (Size: AtLeast(min=1))
   * @param beginMask Bit mask: If the ith bit is set to 1, then the value in the begin long[] is ignored, and a value of 0 is used instead for the beginning index for that dimension
   * @param endMask Bit mask: If the ith bit is set to 1, then the value in the end long[] is ignored, and a value of size(i)-1 is used instead for the end index for that dimension
   * @param ellipsisMask Bit mask: only one non-zero value is allowed here. If a non-zero value is set, then other dimensions are inserted as required at the specified position
   * @param newAxisMask Bit mask: if the ith bit is set to 1, then the begin/end/stride values are ignored, and a size 1 dimension is inserted at this point
   * @param shrinkAxisMask Bit mask: if the ith bit is set to 1, then the begin/end/stride values are ignored, and a size 1 dimension is removed at this point. Note that begin/end/stride values must result in a size 1 output for these dimensions
   * @return output A subset of the input array (NUMERIC type)
   */
  public INDArray stridedSlice(INDArray in, long[] begin, long[] end, long[] strides, int beginMask,
      int endMask, int ellipsisMask, int newAxisMask, int shrinkAxisMask) {
    Preconditions.checkArgument(begin.length >= 1, "begin has incorrect size/length. Expected: begin.length >= 1, got %s", begin.length);
    Preconditions.checkArgument(end.length >= 1, "end has incorrect size/length. Expected: end.length >= 1, got %s", end.length);
    Preconditions.checkArgument(strides.length >= 1, "strides has incorrect size/length. Expected: strides.length >= 1, got %s", strides.length);
    INDArray[] __tmp = Nd4j.exec(new StridedSlice(in, begin, end, strides, beginMask, endMask, ellipsisMask, newAxisMask, shrinkAxisMask));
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
   * Get a subset of the specified input, by specifying the first element, last element, and the strides.
   * For example, if input is:
   * [a, b, c]
   * [d, e, f]
   * [g, h, i]
   * then stridedSlice(input, begin=[0,1], end=[2,2], strides=[2,1], all masks = 0) will return:
   * [b, c]
   * [h, i]
   *
   * @param in Variable to get subset of (NDARRAY type)
   * @param begin Beginning index (Size: AtLeast(min=1))
   * @param end End index (Size: AtLeast(min=1))
   * @param strides Stride ("step size") for each dimension. For example, stride of 2 means take every second element. (Size: AtLeast(min=1))
   * @return output A subset of the input array (NUMERIC type)
   */
  public INDArray stridedSlice(INDArray in, long[] begin, long[] end, long... strides) {
    Preconditions.checkArgument(begin.length >= 1, "begin has incorrect size/length. Expected: begin.length >= 1, got %s", begin.length);
    Preconditions.checkArgument(end.length >= 1, "end has incorrect size/length. Expected: end.length >= 1, got %s", end.length);
    Preconditions.checkArgument(strides.length >= 1, "strides has incorrect size/length. Expected: strides.length >= 1, got %s", strides.length);
    INDArray[] __tmp = Nd4j.exec(new StridedSlice(in, begin, end, strides, 0, 0, 0, 0, 0));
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
   * Get a subset of the specified input, by specifying the first element, last element, and the strides.
   * For example, if input is:
   * [a, b, c]
   * [d, e, f]
   * [g, h, i]
   * then stridedSlice(input, begin=[0,1], end=[2,2], strides=[2,1], all masks = 0) will return:
   * [b, c]
   * [h, i]
   *
   * @param in Variable to get subset of (NDARRAY type)
   * @param begin The beginning indices for the slice (NUMERIC type)
   * @param end The ending indicesof the slice (NUMERIC type)
   * @param strides The strides for each dimension (NUMERIC type)
   * @param beginMask Bit mask: If the ith bit is set to 1, then the value in the begin long[] is ignored, and a value of 0 is used instead for the beginning index for that dimension
   * @param endMask Bit mask: If the ith bit is set to 1, then the value in the end long[] is ignored, and a value of size(i)-1 is used instead for the end index for that dimension
   * @param ellipsisMask Bit mask: only one non-zero value is allowed here. If a non-zero value is set, then other dimensions are inserted as required at the specified position
   * @param newAxisMask Bit mask: if the ith bit is set to 1, then the begin/end/stride values are ignored, and a size 1 dimension is inserted at this point
   * @param shrinkAxisMask Bit mask: if the ith bit is set to 1, then the begin/end/stride values are ignored, and a size 1 dimension is removed at this point. Note that begin/end/stride values must result in a size 1 output for these dimensions
   * @return output A subset of the input array (NUMERIC type)
   */
  public INDArray stridedSlice(INDArray in, INDArray begin, INDArray end, INDArray strides,
      int beginMask, int endMask, int ellipsisMask, int newAxisMask, int shrinkAxisMask) {
    NDValidation.validateNumerical("stridedSlice", "begin", begin);
    NDValidation.validateNumerical("stridedSlice", "end", end);
    NDValidation.validateNumerical("stridedSlice", "strides", strides);
    INDArray[] __tmp = Nd4j.exec(new StridedSlice(in, begin, end, strides, beginMask, endMask, ellipsisMask, newAxisMask, shrinkAxisMask));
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
   * Get a subset of the specified input, by specifying the first element, last element, and the strides.
   * For example, if input is:
   * [a, b, c]
   * [d, e, f]
   * [g, h, i]
   * then stridedSlice(input, begin=[0,1], end=[2,2], strides=[2,1], all masks = 0) will return:
   * [b, c]
   * [h, i]
   *
   * @param in Variable to get subset of (NDARRAY type)
   * @param begin The beginning indices for the slice (NUMERIC type)
   * @param end The ending indicesof the slice (NUMERIC type)
   * @param strides The strides for each dimension (NUMERIC type)
   * @return output A subset of the input array (NUMERIC type)
   */
  public INDArray stridedSlice(INDArray in, INDArray begin, INDArray end, INDArray strides) {
    NDValidation.validateNumerical("stridedSlice", "begin", begin);
    NDValidation.validateNumerical("stridedSlice", "end", end);
    NDValidation.validateNumerical("stridedSlice", "strides", strides);
    INDArray[] __tmp = Nd4j.exec(new StridedSlice(in, begin, end, strides, 0, 0, 0, 0, 0));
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
   * Sum array reduction operation, optionally along specified dimensions.
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param keepDims If true: keep the dimensions that are reduced on (as length 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) if keepDims = false, or of rank (input rank) if keepdims = true (NUMERIC type)
   */
  public INDArray sum(INDArray x, boolean keepDims, long... dimensions) {
    NDValidation.validateNumerical("sum", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Sum(x, keepDims, dimensions));
  }

  /**
   * Sum array reduction operation, optionally along specified dimensions.
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) if keepDims = false, or of rank (input rank) if keepdims = true (NUMERIC type)
   */
  public INDArray sum(INDArray x, long... dimensions) {
    NDValidation.validateNumerical("sum", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Sum(x, false, dimensions));
  }

  /**
   * Switch operation
   * Predicate - if false, values are output to left (first) branch/output; if true, to right (second) branch/output
   *
   * @param x Input variable (NDARRAY type)
   * @param predicate Predictate - if false, values are output to left (first) branch/output; if true, to right (second) branch/output (BOOL type)
   * @return outputLeft Output when predicate is false (NUMERIC type)
   * @return outputRight Output when predicate is false (NUMERIC type)
   */
  public INDArray[] switchOp(INDArray x, INDArray predicate) {
    NDValidation.validateBool("switchOp", "predicate", predicate);
    return Nd4j.exec(new Switch(x, predicate));
  }

  /**
   * //TODO: Ops must be documented.
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensionsX dimensions for first input array (x) (Size: AtLeast(min=1))
   * @param dimensionsY dimensions for second input array (y) (Size: AtLeast(min=1))
   * @param transposeX Transpose x (first argument)
   * @param transposeY Transpose y (second argument)
   * @param transposeZ Transpose result array
   * @return output Output variable (NUMERIC type)
   */
  public INDArray tensorMmul(INDArray x, INDArray y, int[] dimensionsX, int[] dimensionsY,
      boolean transposeX, boolean transposeY, boolean transposeZ) {
    NDValidation.validateNumerical("tensorMmul", "x", x);
    NDValidation.validateNumerical("tensorMmul", "y", y);
    Preconditions.checkArgument(dimensionsX.length >= 1, "dimensionsX has incorrect size/length. Expected: dimensionsX.length >= 1, got %s", dimensionsX.length);
    Preconditions.checkArgument(dimensionsY.length >= 1, "dimensionsY has incorrect size/length. Expected: dimensionsY.length >= 1, got %s", dimensionsY.length);
    INDArray[] __tmp = Nd4j.exec(new TensorMmul(x, y, dimensionsX, dimensionsY, transposeX, transposeY, transposeZ));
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
   * //TODO: Ops must be documented.
   *
   * @param x Input variable x (NUMERIC type)
   * @param y Input variable y (NUMERIC type)
   * @param dimensionsX dimensions for first input array (x) (Size: AtLeast(min=1))
   * @param dimensionsY dimensions for second input array (y) (Size: AtLeast(min=1))
   * @return output Output variable (NUMERIC type)
   */
  public INDArray tensorMmul(INDArray x, INDArray y, int[] dimensionsX, int... dimensionsY) {
    NDValidation.validateNumerical("tensorMmul", "x", x);
    NDValidation.validateNumerical("tensorMmul", "y", y);
    Preconditions.checkArgument(dimensionsX.length >= 1, "dimensionsX has incorrect size/length. Expected: dimensionsX.length >= 1, got %s", dimensionsX.length);
    Preconditions.checkArgument(dimensionsY.length >= 1, "dimensionsY has incorrect size/length. Expected: dimensionsY.length >= 1, got %s", dimensionsY.length);
    INDArray[] __tmp = Nd4j.exec(new TensorMmul(x, y, dimensionsX, dimensionsY, false, false, false));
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
   * Repeat (tile) the input tensor the specified number of times.
   * For example, if input is
   * [1, 2]
   * [3, 4]
   * and repeat is [2, 3]
   * then output is
   * [1, 2, 1, 2, 1, 2]
   * [3, 4, 3, 4, 3, 4]
   * [1, 2, 1, 2, 1, 2]
   * [3, 4, 3, 4, 3, 4]
   *
   * @param x Input variable (NDARRAY type)
   * @param repeat Number of times to repeat in each axis. Must have length equal to the rank of the input array (INT type)
   * @return output Output variable (NDARRAY type)
   */
  public INDArray tile(INDArray x, INDArray repeat) {
    NDValidation.validateInteger("tile", "repeat", repeat);
    INDArray[] __tmp = Nd4j.exec(new Tile(x, repeat));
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
   * see tile(String, SDVariable, int...)
   *
   * @param x  (NDARRAY type)
   * @param repeat  (Size: AtLeast(min=1))
   * @return output  (NDARRAY type)
   */
  public INDArray tile(INDArray x, int... repeat) {
    Preconditions.checkArgument(repeat.length >= 1, "repeat has incorrect size/length. Expected: repeat.length >= 1, got %s", repeat.length);
    INDArray[] __tmp = Nd4j.exec(new Tile(x, repeat));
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
   * Matrix transpose operation: If input has shape [a,b] output has shape [b,a]
   *
   * @param x Input variable (NDARRAY type)
   * @return output transposed input (NDARRAY type)
   */
  public INDArray transpose(INDArray x) {
    INDArray[] __tmp = Nd4j.exec(new Transpose(x));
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
   * Unsorted segment max operation. As per segmentMax(String, SDVariable, SDVariable) but without
   * the requirement for the indices to be sorted.
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [6, 9, 8] = [max(3,6), max(1,4,9), max(2,8)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentMax(INDArray data, INDArray segmentIds, int numSegments) {
    NDValidation.validateNumerical("unsortedSegmentMax", "data", data);
    NDValidation.validateNumerical("unsortedSegmentMax", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentMax(data, segmentIds, numSegments));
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
   * Unsorted segment max operation. As per segmentMax(String, SDVariable, SDVariable) but without
   * the requirement for the indices to be sorted.
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [6, 9, 8] = [max(3,6), max(1,4,9), max(2,8)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments (INT type)
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentMax(INDArray data, INDArray segmentIds, INDArray numSegments) {
    NDValidation.validateNumerical("unsortedSegmentMax", "data", data);
    NDValidation.validateNumerical("unsortedSegmentMax", "segmentIds", segmentIds);
    NDValidation.validateInteger("unsortedSegmentMax", "numSegments", numSegments);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentMax(data, segmentIds, numSegments));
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
   * Unsorted segment mean operation. As per segmentMean(String, SDVariable, SDVariable) but without
   * the requirement for the indices to be sorted.
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [4.5, 4.666, 5] = [mean(3,6), mean(1,4,9), mean(2,8)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentMean(INDArray data, INDArray segmentIds, int numSegments) {
    NDValidation.validateNumerical("unsortedSegmentMean", "data", data);
    NDValidation.validateNumerical("unsortedSegmentMean", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentMean(data, segmentIds, numSegments));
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
   * Unsorted segment mean operation. As per segmentMean(String, SDVariable, SDVariable) but without
   * the requirement for the indices to be sorted.
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [4.5, 4.666, 5] = [mean(3,6), mean(1,4,9), mean(2,8)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments (INT type)
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentMean(INDArray data, INDArray segmentIds, INDArray numSegments) {
    NDValidation.validateNumerical("unsortedSegmentMean", "data", data);
    NDValidation.validateNumerical("unsortedSegmentMean", "segmentIds", segmentIds);
    NDValidation.validateInteger("unsortedSegmentMean", "numSegments", numSegments);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentMean(data, segmentIds, numSegments));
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
   * Unsorted segment min operation. As per segmentMin(String, SDVariable, SDVariable) but without
   * the requirement for the indices to be sorted.
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [3, 1, 2] = [min(3,6), min(1,4,9), min(2,8)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentMin(INDArray data, INDArray segmentIds, int numSegments) {
    NDValidation.validateNumerical("unsortedSegmentMin", "data", data);
    NDValidation.validateNumerical("unsortedSegmentMin", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentMin(data, segmentIds, numSegments));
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
   * Unsorted segment min operation. As per segmentMin(String, SDVariable, SDVariable) but without
   * the requirement for the indices to be sorted.
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [3, 1, 2] = [min(3,6), min(1,4,9), min(2,8)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments (INT type)
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentMin(INDArray data, INDArray segmentIds, INDArray numSegments) {
    NDValidation.validateNumerical("unsortedSegmentMin", "data", data);
    NDValidation.validateNumerical("unsortedSegmentMin", "segmentIds", segmentIds);
    NDValidation.validateInteger("unsortedSegmentMin", "numSegments", numSegments);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentMin(data, segmentIds, numSegments));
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
   * Unsorted segment product operation. As per segmentProd(String, SDVariable, SDVariable) but without
   * the requirement for the indices to be sorted.
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [4.5, 4.666, 5] = [mean(3,6), mean(1,4,9), mean(2,8)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentProd(INDArray data, INDArray segmentIds, int numSegments) {
    NDValidation.validateNumerical("unsortedSegmentProd", "data", data);
    NDValidation.validateNumerical("unsortedSegmentProd", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentProd(data, segmentIds, numSegments));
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
   * Unsorted segment product operation. As per segmentProd(String, SDVariable, SDVariable) but without
   * the requirement for the indices to be sorted.
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [4.5, 4.666, 5] = [mean(3,6), mean(1,4,9), mean(2,8)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments (INT type)
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentProd(INDArray data, INDArray segmentIds, INDArray numSegments) {
    NDValidation.validateNumerical("unsortedSegmentProd", "data", data);
    NDValidation.validateNumerical("unsortedSegmentProd", "segmentIds", segmentIds);
    NDValidation.validateInteger("unsortedSegmentProd", "numSegments", numSegments);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentProd(data, segmentIds, numSegments));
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
   * Unsorted segment sqrtN operation. Simply returns the sqrt of the count of the number of values in each segment
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [1.414, 1.732, 1.414] = [sqrt(2), sqrtN(3), sqrtN(2)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentSqrtN(INDArray data, INDArray segmentIds, int numSegments) {
    NDValidation.validateNumerical("unsortedSegmentSqrtN", "data", data);
    NDValidation.validateNumerical("unsortedSegmentSqrtN", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentSqrtN(data, segmentIds, numSegments));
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
   * Unsorted segment sqrtN operation. Simply returns the sqrt of the count of the number of values in each segment
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [1.414, 1.732, 1.414] = [sqrt(2), sqrtN(3), sqrtN(2)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments (INT type)
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentSqrtN(INDArray data, INDArray segmentIds, INDArray numSegments) {
    NDValidation.validateNumerical("unsortedSegmentSqrtN", "data", data);
    NDValidation.validateNumerical("unsortedSegmentSqrtN", "segmentIds", segmentIds);
    NDValidation.validateInteger("unsortedSegmentSqrtN", "numSegments", numSegments);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentSqrtN(data, segmentIds, numSegments));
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
   * Unsorted segment sum operation. As per segmentSum(String, SDVariable, SDVariable) but without
   * the requirement for the indices to be sorted.
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [9, 14, 10] = [sum(3,6), sum(1,4,9), sum(2,8)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentSum(INDArray data, INDArray segmentIds, int numSegments) {
    NDValidation.validateNumerical("unsortedSegmentSum", "data", data);
    NDValidation.validateNumerical("unsortedSegmentSum", "segmentIds", segmentIds);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentSum(data, segmentIds, numSegments));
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
   * Unsorted segment sum operation. As per segmentSum(String, SDVariable, SDVariable) but without
   * the requirement for the indices to be sorted.
   * If data =     [1, 3, 2, 6, 4, 9, 8]
   * segmentIds =  [1, 0, 2, 0, 1, 1, 2]
   * then output = [9, 14, 10] = [sum(3,6), sum(1,4,9), sum(2,8)]
   *
   * @param data Data (variable) to perform unsorted segment max on (NUMERIC type)
   * @param segmentIds Variable for the segment IDs (NUMERIC type)
   * @param numSegments Number of segments (INT type)
   * @return output Unsorted segment output (NUMERIC type)
   */
  public INDArray unsortedSegmentSum(INDArray data, INDArray segmentIds, INDArray numSegments) {
    NDValidation.validateNumerical("unsortedSegmentSum", "data", data);
    NDValidation.validateNumerical("unsortedSegmentSum", "segmentIds", segmentIds);
    NDValidation.validateInteger("unsortedSegmentSum", "numSegments", numSegments);
    INDArray[] __tmp = Nd4j.exec(new UnsortedSegmentSum(data, segmentIds, numSegments));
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
   * Unstack a variable of rank X into N rank X-1 variables by taking slices along the specified axis.
   * If input has shape [a,b,c] then output has shape:
   * axis = 0: [b,c]
   * axis = 1: [a,c]
   * axis = 2: [a,b]
   *
   * @param value Input variable to unstack (NDARRAY type)
   * @param axis Axis to unstack on
   * @param num Number of output variables
   */
  public INDArray[] unstack(INDArray value, int axis, int num) {
    return Nd4j.exec(new Unstack(value, axis, num));
  }

  /**
   * Variance array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param biasCorrected If true: divide by (N-1) (i.e., sample variable). If false: divide by N (population variance)
   * @param keepDims If true: keep the dimensions that are reduced on (as size 1). False: remove the reduction dimensions
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray variance(INDArray x, boolean biasCorrected, boolean keepDims,
      long... dimensions) {
    NDValidation.validateNumerical("variance", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Variance(x, biasCorrected, keepDims, dimensions));
  }

  /**
   * Variance array reduction operation, optionally along specified dimensions
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x Input variable (NUMERIC type)
   * @param biasCorrected If true: divide by (N-1) (i.e., sample variable). If false: divide by N (population variance)
   * @param dimensions Dimensions to reduce over. If dimensions are not specified, full array reduction is performed (Size: AtLeast(min=0))
   * @return output reduced array of rank (input rank - num dimensions) (NUMERIC type)
   */
  public INDArray variance(INDArray x, boolean biasCorrected, long... dimensions) {
    NDValidation.validateNumerical("variance", "x", x);
    Preconditions.checkArgument(dimensions.length >= 0, "dimensions has incorrect size/length. Expected: dimensions.length >= 0, got %s", dimensions.length);
    return Nd4j.exec(new Variance(x, biasCorrected, false, dimensions));
  }

  /**
   * Similar to numpy where, takes elements from x or y depending on whether the condition at a given element is true or false
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x The first array (NDARRAY type)
   * @param y The second array (NDARRAY type)
   * @param condition Condition array determining which elements at which indices should  be picked from. If true, picks from x, other wise y (NDARRAY type)
   * @return output Number of elements that the condition is satisfied for (NUMERIC type)
   */
  public INDArray where(INDArray x, INDArray y, INDArray condition) {
    INDArray[] __tmp = Nd4j.exec(new Where(x, y, condition));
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
   * Similar to numpy where, takes elements from x or y depending on whether the condition at a given element is true or false
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param x The first array (NUMERIC type)
   * @param condition Condition array determining which elements at which indices should  be picked from. If true, picks from x, other wise y (NDARRAY type)
   * @return output Number of elements that the condition is satisfied for (NUMERIC type)
   */
  public INDArray where(INDArray x, INDArray condition) {
    NDValidation.validateNumerical("where", "x", x);
    INDArray[] __tmp = Nd4j.exec(new Where(x, condition));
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
   * Returns elements that are true from the given condition array
   *
   * Note that if keepDims = true, the output variable has the same rank as the input variable,
   * with the reduced dimensions having size 1. This can be useful for later broadcast operations (such as subtracting
   * the mean along a dimension).
   * Example: if input has shape [a,b,c] and dimensions=[1] then output has shape:
   * keepDims = true: [a,1,c]
   * keepDims = false: [a,c]
   *
   * @param condition Condition array determining which elements at which indices should  be picked from. If true, picks from x, other wise y (NDARRAY type)
   * @return output Number of elements that the condition is satisfied for (NUMERIC type)
   */
  public INDArray where(INDArray condition) {
    INDArray[] __tmp = Nd4j.exec(new Where(condition));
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
   * where_np: with a condition of x's shape, elements where the condition is true are replaced by
   * consecutive elements of y (or by scalar y) and the rest keep x. With a condition whose length
   * equals x's first dimension, rows where the condition is true keep x and the rest take y's row.
   *
   * @param x The array whose shape and data type the output takes (NDARRAY type)
   * @param y The replacement array (NDARRAY type)
   * @param condition Condition with x's shape (true takes the next element of y, or scalar y; false keeps x), or a row mask over x's first dimension (true keeps the x row, false takes the y row) (BOOL type)
   * @return output Array with x's shape and data type (NDARRAY type)
   */
  public INDArray whereNumpy(INDArray x, INDArray y, INDArray condition) {
    NDValidation.validateBool("whereNumpy", "condition", condition);
    INDArray[] __tmp = Nd4j.exec(new WhereNumpy(x, y, condition));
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
   * where_np with only a condition, like numpy.where(condition): returns one INT64 vector per
   * condition axis holding the coordinates of the true elements in C order along that axis.
   * Every vector's length is the number of true elements, known only once the condition's
   * values are read.
   *
   * @param condition Condition array of rank 1 or more (BOOL type)
   * @return output One INT64 coordinate vector per condition axis, each with one entry per true element (LONG type)
   */
  public INDArray[] whereNumpy(INDArray condition) {
    NDValidation.validateBool("whereNumpy", "condition", condition);
    return Nd4j.exec(new WhereNumpy(condition));
  }

  /**
   * Return a variable of all 0s, with the same shape as the input variable. Note that this is dynamic:
   * if the input shape changes in later execution, the returned variable's shape will also be updated
   *
   * @param input Input  (NDARRAY type)
   * @return output A new Variable with the same (dynamic) shape as the input (NUMERIC type)
   */
  public INDArray zerosLike(INDArray input) {
    INDArray[] __tmp = Nd4j.exec(new ZerosLike(input));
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
