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

package org.nd4j.imports.converters;

import org.eclipse.deeplearning4j.nd4j.linalg.api.ops.impl.transforms.clip.ClipByAvgNormBp;
import org.eclipse.deeplearning4j.nd4j.linalg.api.ops.random.impl.GammaDistribution;
import org.eclipse.deeplearning4j.nd4j.linalg.api.ops.random.impl.PoissonDistribution;
import dorkbox.annotation.AnnotationDefaults;
import dorkbox.annotation.AnnotationDetector;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.common.config.ND4JClassLoading;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.NoOp;
import org.nd4j.linalg.api.ops.UserDefinedOp;
import org.nd4j.linalg.api.ops.impl.updaters.SgdUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.RmsPropUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.NesterovsUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.NadamUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AmsGradUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdamUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdaMaxUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdaGradUpdater;
import org.nd4j.linalg.api.ops.impl.updaters.AdaDeltaUpdater;
import org.nd4j.linalg.api.ops.custom.BarnesEdgeForces;
import org.nd4j.linalg.api.ops.custom.BarnesHutGains;
import org.nd4j.linalg.api.ops.custom.BarnesHutSymmetrize;
import org.nd4j.linalg.api.ops.custom.KnnMinDistance;
import org.nd4j.linalg.api.ops.custom.SpTreeCell;
import org.nd4j.linalg.api.ops.custom.Flatten;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAdd;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAMax;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAMin;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAddOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastCopyOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastDivOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastGradientArgs;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastLogicalAnd;
import org.nd4j.linalg.api.ops.impl.broadcast.NativeBroadcastOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastLogicalOr;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastLogicalXor;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMax;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMin;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMulOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRDivOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRSubOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastSubOp;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastTo;
import org.nd4j.linalg.api.ops.impl.shape.Create;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastAnd;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastEpsilonEquals;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastEqualTo;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastGreaterThan;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastGreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastLessThan;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastLessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastMatchCondition;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastNot;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastNotEqual;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastOr;
import org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastXor;
import org.nd4j.linalg.api.ops.impl.controlflow.Select;
import org.nd4j.linalg.api.ops.impl.controlflow.Where;
import org.nd4j.linalg.api.ops.impl.controlflow.WhereNumpy;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Enter;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.While;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Exit;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.LoopCond;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Merge;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.NextIteration;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.StopGradient;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.Switch;
import org.nd4j.linalg.api.ops.impl.grid.FreeGridOp;
import org.nd4j.linalg.api.ops.impl.image.CropAndResize;
import org.nd4j.linalg.api.ops.impl.image.ExtractImagePatches;
import org.nd4j.linalg.api.ops.impl.image.ImageResize;
import org.nd4j.linalg.api.ops.impl.image.NonMaxSuppression;
import org.nd4j.linalg.api.ops.impl.image.NonMaxSuppressionV3;
import org.nd4j.linalg.api.ops.impl.image.NonMaxSuppressionWithOverlaps;
import org.nd4j.linalg.api.ops.impl.image.ResizeBilinear;
import org.nd4j.linalg.api.ops.impl.image.ResizeBicubic;
import org.nd4j.linalg.api.ops.impl.image.ResizeNearestNeighbor;
import org.nd4j.linalg.api.ops.impl.shape.SetShape;
import org.nd4j.linalg.api.ops.impl.image.ResizeArea;
import org.nd4j.linalg.api.ops.impl.image.ResizeImages;
import org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex;
import org.nd4j.linalg.api.ops.impl.indexaccum.IndexAbsoluteMax;
import org.nd4j.linalg.api.ops.impl.indexaccum.IndexAbsoluteMin;
import org.nd4j.linalg.api.ops.impl.indexaccum.IndexMax;
import org.nd4j.linalg.api.ops.impl.indexaccum.IndexMin;
import org.nd4j.linalg.api.ops.impl.indexaccum.LastIndex;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmin;
import org.nd4j.linalg.api.ops.impl.layers.ExternalErrorsFunction;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNormDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Col2Im;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Col2ImBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Conv3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2DTF;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3DTF;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DepthToSpace;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2DBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Im2col;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Im2colBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.LocalResponseNormalization;
import org.nd4j.linalg.api.ops.impl.layers.convolution.LocalResponseNormalizationDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling3D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPoolWithArgmax;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2D;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2DDerivative;
import org.nd4j.linalg.api.ops.impl.layers.convolution.SpaceToDepth;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling2d;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling3d;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling3dBp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling2dDerivative;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUCell;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlockCell;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMCell;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayerBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlock;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUCell;
import org.nd4j.linalg.api.ops.impl.loss.AbsoluteDifferenceLoss;
import org.nd4j.linalg.api.ops.impl.loss.CosineDistanceLoss;
import org.nd4j.linalg.api.ops.impl.loss.HingeLoss;
import org.nd4j.linalg.api.ops.impl.loss.HuberLoss;
import org.nd4j.linalg.api.ops.impl.loss.L2Loss;
import org.nd4j.linalg.api.ops.impl.loss.LogLoss;
import org.nd4j.linalg.api.ops.impl.loss.LogPoissonLoss;
import org.nd4j.linalg.api.ops.impl.loss.MeanPairwiseSquaredErrorLoss;
import org.nd4j.linalg.api.ops.impl.loss.MeanSquaredErrorLoss;
import org.nd4j.linalg.api.ops.impl.loss.SigmoidCrossEntropyLoss;
import org.nd4j.linalg.api.ops.impl.loss.SoftmaxCrossEntropyLoss;
import org.nd4j.linalg.api.ops.impl.loss.SoftmaxCrossEntropyWithLogitsLoss;
import org.nd4j.linalg.api.ops.impl.loss.SparseSoftmaxCrossEntropyLossWithLogits;
import org.nd4j.linalg.api.ops.impl.loss.WeightedCrossEntropyLoss;
import org.nd4j.linalg.api.ops.impl.loss.bp.AbsoluteDifferenceLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.CosineDistanceLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.HingeLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.HuberLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.LogLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.LogPoissonLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.MeanPairwiseSquaredErrorLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.MeanSquaredErrorLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.SigmoidCrossEntropyLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.SoftmaxCrossEntropyLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.SoftmaxCrossEntropyWithLogitsLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.SparseSoftmaxCrossEntropyLossWithLogitsBp;
import org.nd4j.linalg.api.ops.impl.meta.InvertedPredicateMetaOp;
import org.nd4j.linalg.api.ops.impl.meta.PostulateMetaOp;
import org.nd4j.linalg.api.ops.impl.meta.PredicateMetaOp;
import org.nd4j.linalg.api.ops.impl.meta.ReduceMetaOp;
import org.nd4j.linalg.api.ops.impl.nlp.CbowRound;
import org.nd4j.linalg.api.ops.impl.nlp.SkipGramRound;
import org.nd4j.linalg.api.ops.impl.reduce.HashCode;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBpBp;
import org.nd4j.linalg.api.ops.impl.reduce.Moments;
import org.nd4j.linalg.api.ops.impl.reduce.NormalizeMoments;
import org.nd4j.linalg.api.ops.impl.reduce.SufficientStatistics;
import org.nd4j.linalg.api.ops.impl.reduce.TensorMmul;
import org.nd4j.linalg.api.ops.impl.reduce.ZeroFraction;
import org.nd4j.linalg.api.ops.impl.reduce.bool.All;
import org.nd4j.linalg.api.ops.impl.reduce.bool.Any;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsInf;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsNaN;
import org.nd4j.linalg.api.ops.impl.reduce.bool.ReduceIsFinite;
import org.nd4j.linalg.api.ops.impl.reduce.bool.ReduceIsInfOrNan;
import org.nd4j.linalg.api.ops.impl.reduce.bool.ReduceIsNegative;
import org.nd4j.linalg.api.ops.impl.reduce.bool.ReduceIsPositive;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBpScan;
import org.nd4j.linalg.api.ops.impl.reduce.bp.CumSumBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.DotBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MaxBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MeanBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.MinBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.Norm1Bp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.Norm2Bp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.NormMaxBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.ProdBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.SquaredNormBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.StandardDeviationBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.SumBp;
import org.nd4j.linalg.api.ops.impl.reduce.bp.VarianceBp;
import org.nd4j.linalg.api.ops.impl.reduce.custom.BatchMmul;
import org.nd4j.linalg.api.ops.impl.reduce.custom.LogSumExp;
import org.nd4j.linalg.api.ops.impl.reduce.floating.AMean;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Entropy;
import org.nd4j.linalg.api.ops.impl.reduce.floating.LogEntropy;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Mean;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2;
import org.nd4j.linalg.api.ops.impl.reduce.floating.NormFrobenius;
import org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax;
import org.nd4j.linalg.api.ops.impl.reduce.floating.NormP;
import org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy;
import org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountZero;
import org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition;
import org.nd4j.linalg.api.ops.impl.reduce.same.AMax;
import org.nd4j.linalg.api.ops.impl.reduce.same.AMin;
import org.nd4j.linalg.api.ops.impl.reduce.same.ASum;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Min;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.reduce3.CosineDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.CosineSimilarity;
import org.nd4j.linalg.api.ops.impl.reduce3.Dot;
import org.nd4j.linalg.api.ops.impl.reduce3.EqualsWithEps;
import org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.HammingDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.JaccardDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.ManhattanDistance;
import org.nd4j.linalg.api.ops.impl.scalar.LeakyReLU;
import org.nd4j.linalg.api.ops.impl.scalar.LogX;
import org.nd4j.linalg.api.ops.impl.scalar.Pow;
import org.nd4j.linalg.api.ops.impl.scalar.PowDerivative;
import org.nd4j.linalg.api.ops.impl.reduce.bp.PowBp;
import org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinear;
import org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinearDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ThresholdRelu;
import org.nd4j.linalg.api.ops.impl.scalar.Relu6;
import org.nd4j.linalg.api.ops.impl.scalar.PRelu;
import org.nd4j.linalg.api.ops.impl.scalar.ReplaceNans;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAMax;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarAMin;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarCompareAndSet;
import org.nd4j.linalg.api.ops.impl.scalar.NativeScalarOp;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarDivision;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarFMod;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarLogicalAnd;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarLogicalOr;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarLogicalXor;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMax;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMin;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarMultiplication;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarRemainder;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseDivision;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseSubtraction;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarSet;
import org.nd4j.linalg.api.ops.impl.scalar.ScalarSubtraction;
import org.nd4j.linalg.api.ops.impl.scalar.Step;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarAnd;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarEps;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarEquals;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarGreaterThan;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarGreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarLessThan;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarLessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarMatchCondition;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarNot;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarNotEquals;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarOr;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarSetValue;
import org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarXor;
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
import org.nd4j.linalg.api.ops.impl.shape.ApplyGradientDescent;
import org.nd4j.linalg.api.ops.impl.shape.BroadcastDynamicShape;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix;
import org.nd4j.linalg.api.ops.impl.shape.Cross;
import org.nd4j.linalg.api.ops.impl.shape.Diag;
import org.nd4j.linalg.api.ops.impl.shape.DiagPart;
import org.nd4j.linalg.api.ops.impl.shape.ExpandDims;
import org.nd4j.linalg.api.ops.impl.shape.Eye;
import org.nd4j.linalg.api.ops.impl.shape.Flatten2D;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.GatherBp;
import org.nd4j.linalg.api.ops.impl.shape.GatherNd;
import org.nd4j.linalg.api.ops.impl.shape.Linspace;
import org.nd4j.linalg.api.ops.impl.shape.MergeAvg;
import org.nd4j.linalg.api.ops.impl.shape.MergeMax;
import org.nd4j.linalg.api.ops.impl.shape.MergeMaxIndex;
import org.nd4j.linalg.api.ops.impl.shape.MergeSum;
import org.nd4j.linalg.api.ops.impl.shape.MeshGrid;
import org.nd4j.linalg.api.ops.impl.shape.OneHot;
import org.nd4j.linalg.api.ops.impl.shape.OnesLike;
import org.nd4j.linalg.api.ops.impl.shape.ParallelStack;
import org.nd4j.linalg.api.ops.impl.shape.Permute;
import org.nd4j.linalg.api.ops.impl.shape.Rank;
import org.nd4j.linalg.api.ops.impl.shape.ReductionShape;
import org.nd4j.linalg.api.ops.impl.shape.Repeat;
import org.nd4j.linalg.api.ops.impl.shape.Reshape;
import org.nd4j.linalg.api.ops.impl.shape.ReshapeAs;
import org.nd4j.linalg.api.ops.impl.shape.SequenceMask;
import org.nd4j.linalg.api.ops.impl.shape.Shape;
import org.nd4j.linalg.api.ops.impl.shape.ShapeN;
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
import org.nd4j.linalg.api.ops.impl.shape.bp.ConcatBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.MergeMaxBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.MergeAvgBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.SliceBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.StridedSliceBp;
import org.nd4j.linalg.api.ops.impl.shape.bp.TileBp;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.EmbeddingLookup;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayConcat;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayGather;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayRead;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayRemove;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayScatter;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArraySize;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArraySplit;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayWrite;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.CloneList;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.PickList;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.UnstackList;
import org.nd4j.linalg.api.ops.impl.summarystats.StandardDeviation;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.impl.transforms.Angle;
import org.nd4j.linalg.api.ops.impl.transforms.Assert;
import org.nd4j.linalg.api.ops.impl.transforms.BinCount;
import org.nd4j.linalg.api.ops.impl.transforms.CheckNumerics;
import org.nd4j.linalg.api.ops.impl.transforms.Cholesky;
import org.nd4j.linalg.api.ops.impl.transforms.Histogram;
import org.nd4j.linalg.api.ops.impl.transforms.HistogramFixedWidth;
import org.nd4j.linalg.api.ops.impl.transforms.IdentityN;
import org.nd4j.linalg.api.ops.impl.transforms.MaxOut;
import org.nd4j.linalg.api.ops.impl.transforms.NthElement;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;
import org.nd4j.linalg.api.ops.impl.transforms.ReluLayer;
import org.nd4j.linalg.api.ops.impl.transforms.any.Assign;
import org.nd4j.linalg.api.ops.impl.transforms.any.IsMax;
import org.nd4j.linalg.api.ops.impl.transforms.bool.BooleanNot;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsFinite;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsInfOrNan;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsNegative;
import org.nd4j.linalg.api.ops.impl.transforms.bool.IsPositive;
import org.nd4j.linalg.api.ops.impl.transforms.bool.MatchConditionTransform;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByAvgNorm;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNorm;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByValue;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndReplace;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndSet;
import org.nd4j.linalg.api.ops.impl.transforms.comparison.Eps;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ATan2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BatchToSpace;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BatchToSpaceND;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Choose;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CReLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CReluBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CumSum;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BitsHammingDistance;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BitwiseAnd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BitwiseXor;
import org.nd4j.linalg.api.ops.impl.transforms.custom.BitwiseOr;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicRShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Dilation2D;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2Bp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DynamicPartition;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DynamicStitch;
import org.nd4j.linalg.api.ops.impl.transforms.custom.EqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FakeQuantWithMinMaxArgs;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FakeQuantWithMinMaxVars;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fill;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GetRowsBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.InTopK;
import org.nd4j.linalg.api.ops.impl.transforms.custom.InvertPermutation;
import org.nd4j.linalg.api.ops.impl.transforms.custom.IsNonDecreasing;
import org.nd4j.linalg.api.ops.impl.transforms.custom.IsNumericTensor;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LRelu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.IsStrictlyIncreasing;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNorm;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNormBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ListDiff;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogMatrixDeterminant;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalAnd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalNot;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalOr;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalXor;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDeterminant;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiag;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiagPart;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixInverse;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixSetDiag;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MaximumBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MirrorPad;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.NotEqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ParallelConcat;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Reverse;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseSequence;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ShiftBits;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SpaceToBatch;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SpaceToBatchND;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Standardize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.StandardizeBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Svd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TopK;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Trace;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Unique;
import org.nd4j.linalg.api.ops.impl.transforms.custom.UniqueWithCounts;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Zeta;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMean;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMin;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentProd;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentSum;
import org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast;
import org.nd4j.linalg.api.ops.impl.transforms.floating.RSqrt;
import org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.CubeDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.DynamicPartitionBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.GradientBackwardsMarker;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LogSoftMaxDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RationalTanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.Relu6Derivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.PReluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SELUDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.CubeBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RationalTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SeluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftPlusBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.ThresholdReluBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftmaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryMinimalRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.RelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.Set;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.CopyOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.DivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MergeAddOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.ModOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.PowPairwise;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RSubOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RealDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RemainderOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SquaredDifferenceOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SubOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.TruncateDivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.DivBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.FloorDivBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.FloorModBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.ModBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.MergeAddBp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.MulBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.RDivBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.RSubBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.SquaredDifferenceBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.SubBpOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.And;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Not;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Or;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseEqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseGreaterThan;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseGreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseLessThan;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseLessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseMatchCondition;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseNot;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.PairwiseNotEqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Xor;
import org.nd4j.linalg.api.ops.impl.transforms.same.Abs;
import org.nd4j.linalg.api.ops.impl.transforms.same.Ceil;
import org.nd4j.linalg.api.ops.impl.transforms.same.Cube;
import org.nd4j.linalg.api.ops.impl.transforms.same.Floor;
import org.nd4j.linalg.api.ops.impl.transforms.same.Identity;
import org.nd4j.linalg.api.ops.impl.transforms.same.LogicalAndPairwise;
import org.nd4j.linalg.api.ops.impl.transforms.same.NativePairwiseOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.NativeTransformSameOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.LogicalOrPairwise;
import org.nd4j.linalg.api.ops.impl.transforms.same.LogicalXorPairwise;
import org.nd4j.linalg.api.ops.impl.transforms.same.IdentityBp;
import org.nd4j.linalg.api.ops.impl.transforms.same.Negative;
import org.nd4j.linalg.api.ops.impl.transforms.same.OneMinus;
import org.nd4j.linalg.api.ops.impl.transforms.same.Reciprocal;
import org.nd4j.linalg.api.ops.impl.transforms.same.Round;
import org.nd4j.linalg.api.ops.impl.transforms.same.Sign;
import org.nd4j.linalg.api.ops.impl.transforms.same.Square;
import org.nd4j.linalg.api.ops.impl.transforms.same.TimesOneMinus;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMax;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMean;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMin;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentProd;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentSqrtN;
import org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentSum;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentMaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentMeanBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentMinBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentProdBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentSumBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentMaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentMeanBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentMinBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentProdBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentSqrtNBp;
import org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentSumBp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ACos;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ACosh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ASin;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ASinh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ATan;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ATanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Cos;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Cosh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Erf;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Erfc;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Expm1;
import org.nd4j.linalg.api.ops.impl.transforms.strict.GELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.GELUDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.HardSigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.HardTanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Log;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Log1p;
import org.nd4j.linalg.api.ops.impl.transforms.strict.LogSigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Mish;
import org.nd4j.linalg.api.ops.impl.transforms.strict.MishDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELUDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.RationalTanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.RectifiedTanh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Rint;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SetRange;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sin;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sinh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SoftPlus;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SoftSign;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Stabilize;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Swish;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SwishDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Tan;
import org.nd4j.linalg.api.ops.impl.transforms.strict.TanDerivative;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Tanh;
import org.nd4j.linalg.api.ops.persistence.RestoreV2;
import org.nd4j.linalg.api.ops.persistence.SaveV2;
import org.nd4j.linalg.api.ops.random.impl.RandomMultinomial;
import org.nd4j.linalg.api.ops.random.compat.RandomStandardNormal;
import org.nd4j.linalg.api.ops.random.custom.DistributionUniform;
import org.nd4j.linalg.api.ops.random.custom.RandomBernoulli;
import org.nd4j.linalg.api.ops.random.custom.RandomExponential;
import org.nd4j.linalg.api.ops.random.custom.RandomNormal;
import org.nd4j.linalg.api.ops.random.custom.RandomGamma;
import org.nd4j.linalg.api.ops.random.custom.RandomPoisson;
import org.nd4j.linalg.api.ops.random.custom.RandomShuffle;
import org.nd4j.linalg.api.ops.random.impl.AlphaDropOut;
import org.nd4j.linalg.api.ops.random.impl.CustomAlphaDropOut;
import org.nd4j.linalg.api.ops.random.impl.AlphaDropOutBp;
import org.nd4j.linalg.api.ops.random.impl.CustomDropOut;
import org.nd4j.linalg.api.ops.random.impl.DropOutBp;
import org.nd4j.linalg.api.ops.random.impl.BernoulliDistribution;
import org.nd4j.linalg.api.ops.random.impl.BinomialDistribution;
import org.nd4j.linalg.api.ops.random.impl.BinomialDistributionEx;
import org.nd4j.linalg.api.ops.random.impl.Choice;
import org.nd4j.linalg.api.ops.random.impl.DropOutInverted;
import org.nd4j.linalg.api.ops.random.impl.ExponentialDistribution;
import org.nd4j.linalg.api.ops.random.impl.ExponentialDistributionInv;
import org.nd4j.linalg.api.ops.random.impl.GaussianDistribution;
import org.nd4j.linalg.api.ops.random.impl.LogNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.ProbablisticMerge;
import org.nd4j.linalg.api.ops.random.impl.Range;
import org.nd4j.linalg.api.ops.random.impl.TruncatedNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.api.ops.util.PrintAffinity;
import org.nd4j.linalg.api.ops.util.PrintVariable;
import org.nd4j.linalg.api.ops.compat.CompatSparseToDense;
import org.nd4j.linalg.api.ops.impl.sparse.CsrToDense;
import org.nd4j.linalg.api.ops.impl.sparse.DenseToCsr;
import org.nd4j.linalg.api.ops.impl.sparse.DenseToCoo;
import org.nd4j.linalg.api.ops.impl.sparse.CooToCsr;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmv;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmm;
import org.nd4j.linalg.api.ops.impl.sparse.Sddmm;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpgemm;
import org.nd4j.linalg.api.ops.impl.sparse.CsrAdd;
import org.nd4j.linalg.api.ops.impl.sparse.CsrToCsc;
import org.nd4j.linalg.api.ops.impl.sparse.CscToDense;
import org.nd4j.linalg.api.ops.impl.sparse.DenseToCsc;
import org.nd4j.linalg.api.ops.impl.sparse.CsrToBsr;
import org.nd4j.linalg.api.ops.impl.sparse.BsrToDense;
import org.nd4j.linalg.api.ops.impl.sparse.BsrSpmm;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSddmmSparse;
import org.nd4j.linalg.api.ops.impl.sparse.Spdiags;
import org.nd4j.linalg.api.ops.impl.sparse.CsrDiagMm;
import org.nd4j.linalg.api.ops.impl.sparse.CsrToDenseBp;
import org.nd4j.linalg.api.ops.impl.sparse.DenseToCsrBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrToCscBp;
import org.nd4j.linalg.api.ops.impl.sparse.DenseToCooBp;
import org.nd4j.linalg.api.ops.impl.sparse.CooToCsrBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmvBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmmBp;
import org.nd4j.linalg.api.ops.impl.sparse.SddmmBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpgemmBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrDiagMmBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrRowSoftmax;
import org.nd4j.linalg.api.ops.impl.sparse.CsrRowSoftmaxBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSegmentMax;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSegmentMaxBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSubgraphExtract;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSubgraphExtractBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeGather;
import org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeGatherBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeAggregate;
import org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeAggregateBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmvSemiring;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSpmmSemiring;
import org.nd4j.linalg.api.ops.impl.sparse.CsrAddBp;
import org.nd4j.linalg.api.ops.impl.sparse.BsrSpmmBp;
import org.nd4j.linalg.api.ops.impl.sparse.BsrToDenseBp;
import org.nd4j.linalg.api.ops.impl.sparse.CscToDenseBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrToBsrBp;
import org.nd4j.linalg.api.ops.impl.sparse.DenseToCscBp;
import org.nd4j.linalg.api.ops.impl.sparse.CsrSddmmSparseBp;
import org.nd4j.linalg.api.ops.compat.CompatStringSplit;
import org.nd4j.linalg.api.ops.custom.AdjustContrast;
import org.nd4j.linalg.api.ops.custom.HsvToRgb;
import org.nd4j.linalg.api.ops.custom.RgbToHsv;
import org.nd4j.linalg.api.ops.custom.RgbToYiq;
import org.nd4j.linalg.api.ops.custom.RgbToGrayscale;
import org.nd4j.linalg.api.ops.custom.YiqToRgb;
import org.nd4j.linalg.api.ops.custom.RgbToYuv;
import org.nd4j.linalg.api.ops.custom.YuvToRgb;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.custom.CompareAndBitpack;
import org.nd4j.linalg.api.ops.custom.DivideNoNan;
import org.nd4j.linalg.api.ops.custom.DrawBoundingBoxes;
import org.nd4j.linalg.api.ops.custom.FakeQuantWithMinMaxVarsPerChannel;
import org.nd4j.linalg.api.ops.custom.AdjustSaturation;
import org.nd4j.linalg.api.ops.custom.AdjustHue;
import org.nd4j.linalg.api.ops.custom.FusedBatchNorm;
import org.nd4j.linalg.api.ops.custom.BetaInc;
import org.nd4j.linalg.api.ops.custom.MatrixBandPart;
import org.nd4j.linalg.api.ops.custom.Polygamma;
import org.nd4j.linalg.api.ops.custom.Lgamma;
import org.nd4j.linalg.api.ops.custom.Log10;
import org.nd4j.linalg.api.ops.custom.RandomCrop;
import org.nd4j.linalg.api.ops.custom.Roll;
import org.nd4j.linalg.api.ops.custom.ToggleBits;
import org.nd4j.linalg.api.ops.custom.Tri;
import org.nd4j.linalg.api.ops.custom.Triu;
import org.nd4j.linalg.api.ops.custom.TriuBp;
import org.nd4j.linalg.api.ops.custom.Igamma;
import org.nd4j.linalg.api.ops.custom.Igammac;
import org.nd4j.linalg.api.ops.custom.Digamma;
import org.nd4j.linalg.api.ops.custom.Lu;
import org.nd4j.linalg.api.ops.custom.TriangularSolve;
import org.nd4j.linalg.api.ops.custom.LinearSolve;
import org.nd4j.linalg.api.ops.custom.Lstsq;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Qr;
import org.nd4j.linalg.api.ops.custom.Logdet;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulLora;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulLoraBp;

import java.io.File;
import java.io.IOException;
import java.lang.annotation.ElementType;
import java.util.*;

@Slf4j
public class ImportClassMapping {

    private static final Map<String, DifferentialFunction> OP_NAME_MAP = new HashMap<>();
    private static final Map<String, DifferentialFunction> TF_OP_NAME_MAP = new HashMap<>();
    private static final Map<String, DifferentialFunction> ONNX_OP_NAME_MAP = new HashMap<>();

    private static final List<Class<?>> fnClasses = new ArrayList<>(Arrays.<Class<?>>asList(
            DynamicCustomOp.class,
            NoOp.class,
            SgdUpdater.class,
            RmsPropUpdater.class,
            NesterovsUpdater.class,
            NadamUpdater.class,
            AmsGradUpdater.class,
            AdamUpdater.class,
            AdaMaxUpdater.class,
            AdaGradUpdater.class,
            AdaDeltaUpdater.class,
            BarnesEdgeForces.class,
            BarnesHutGains.class,
            BarnesHutSymmetrize.class,
            KnnMinDistance.class,
            SpTreeCell.class,
            Flatten.class,
            BiasAdd.class,
            BiasAddGrad.class,
            BroadcastAMax.class,
            BroadcastAMin.class,
            BroadcastAddOp.class,
            BroadcastCopyOp.class,
            BroadcastDivOp.class,
            BroadcastGradientArgs.class,
            BroadcastLogicalAnd.class,
            NativeBroadcastOp.class,
            BroadcastLogicalOr.class,
            BroadcastLogicalXor.class,
            BroadcastMax.class,
            BroadcastMin.class,
            BroadcastMulOp.class,
            BroadcastRDivOp.class,
            BroadcastRSubOp.class,
            BroadcastSubOp.class,
            BroadcastTo.class,
            Create.class,
            BroadcastEqualTo.class,
            BroadcastGreaterThan.class,
            BroadcastGreaterThanOrEqual.class,
            BroadcastLessThan.class,
            BroadcastLessThanOrEqual.class,
            BroadcastNotEqual.class,
            BroadcastEpsilonEquals.class,
            BroadcastMatchCondition.class,
            BroadcastAnd.class,
            BroadcastOr.class,
            BroadcastXor.class,
            BroadcastNot.class,
            Select.class,
            Where.class,
            WhereNumpy.class,
            Enter.class,
            While.class,
            Exit.class,
            LoopCond.class,
            Merge.class,
            NextIteration.class,
            StopGradient.class,
            Switch.class,
            FreeGridOp.class,
            CropAndResize.class,
            ExtractImagePatches.class,
            ImageResize.class,
            NonMaxSuppression.class,
            NonMaxSuppressionV3.class,
            NonMaxSuppressionWithOverlaps.class,
            ResizeBilinear.class,
            ResizeBicubic.class,
            ResizeNearestNeighbor.class,
            SetShape.class,
            ResizeArea.class,
            ResizeImages.class,
            FirstIndex.class,
            LastIndex.class,
            IndexMax.class,
            IndexMin.class,
            IndexAbsoluteMax.class,
            IndexAbsoluteMin.class,
            ArgMax.class,
            ArgMin.class,
            ArgAmax.class,
            ArgAmin.class,
            ExternalErrorsFunction.class,
            AvgPooling2D.class,
            AvgPooling3D.class,
            BatchNorm.class,
            BatchNormDerivative.class,
            Col2Im.class,
            Col2ImBp.class,
            Conv1D.class,
            Conv1DDerivative.class,
            Conv2D.class,
            Conv2DDerivative.class,
            Conv3D.class,
            Conv3DDerivative.class,
            DeConv2D.class,
            DeConv2DDerivative.class,
            DeConv2DTF.class,
            DeConv3D.class,
            DeConv3DTF.class,
            DeConv3DDerivative.class,
            DepthToSpace.class,
            DepthwiseConv2D.class,
            DepthwiseConv2DBp.class,
            Im2col.class,
            Im2colBp.class,
            LocalResponseNormalization.class,
            LocalResponseNormalizationDerivative.class,
            MaxPooling2D.class,
            MaxPooling3D.class,
            MaxPoolWithArgmax.class,
            Pooling2D.class,
            Pooling2DDerivative.class,
            Pooling3DDerivative.class,
            SConv2D.class,
            SConv2DDerivative.class,
            SpaceToDepth.class,
            Upsampling2d.class,
            Upsampling3d.class,
            Upsampling3dBp.class,
            Upsampling2dDerivative.class,
            GRU.class,
            GRUBp.class,
            GRUCell.class,
            LSTMBlockCell.class,
            LSTMCell.class,
            LSTMLayer.class,
            LSTMLayerBp.class,
            LSTMBlock.class,
            SRU.class,
            SRUBp.class,
            SRUCell.class,
            AbsoluteDifferenceLoss.class,
            CosineDistanceLoss.class,
            HingeLoss.class,
            HuberLoss.class,
            L2Loss.class,
            LogLoss.class,
            LogPoissonLoss.class,
            MeanPairwiseSquaredErrorLoss.class,
            MeanSquaredErrorLoss.class,
            SigmoidCrossEntropyLoss.class,
            SoftmaxCrossEntropyLoss.class,
            SoftmaxCrossEntropyWithLogitsLoss.class,
            SparseSoftmaxCrossEntropyLossWithLogits.class,
            WeightedCrossEntropyLoss.class,
            AbsoluteDifferenceLossBp.class,
            CosineDistanceLossBp.class,
            HingeLossBp.class,
            HuberLossBp.class,
            LogLossBp.class,
            LogPoissonLossBp.class,
            MeanPairwiseSquaredErrorLossBp.class,
            MeanSquaredErrorLossBp.class,
            SigmoidCrossEntropyLossBp.class,
            SoftmaxCrossEntropyLossBp.class,
            SoftmaxCrossEntropyWithLogitsLossBp.class,
            SparseSoftmaxCrossEntropyLossWithLogitsBp.class,
            InvertedPredicateMetaOp.class,
            PostulateMetaOp.class,
            PredicateMetaOp.class,
            ReduceMetaOp.class,
            CbowRound.class,
            SkipGramRound.class,
            HashCode.class,
            Mmul.class,
            MmulBp.class,
            MmulBpBp.class,
            Moments.class,
            NormalizeMoments.class,
            SufficientStatistics.class,
            TensorMmul.class,
            ZeroFraction.class,
            All.class,
            Any.class,
            IsInf.class,
            IsNaN.class,
            ReduceIsFinite.class,
            ReduceIsInfOrNan.class,
            ReduceIsPositive.class,
            ReduceIsNegative.class,
            CumProdBp.class,
            CumProdBpScan.class,
            CumSumBp.class,
            DotBp.class,
            MaxBp.class,
            MeanBp.class,
            MinBp.class,
            Norm1Bp.class,
            Norm2Bp.class,
            NormMaxBp.class,
            ProdBp.class,
            SquaredNormBp.class,
            StandardDeviationBp.class,
            SumBp.class,
            VarianceBp.class,
            BatchMmul.class,
            LogSumExp.class,
            AMean.class,
            Entropy.class,
            LogEntropy.class,
            Mean.class,
            Norm1.class,
            Norm2.class,
            NormMax.class,
            NormFrobenius.class,
            NormP.class,
            ShannonEntropy.class,
            SquaredNorm.class,
            CountNonZero.class,
            CountZero.class,
            MatchCondition.class,
            AMax.class,
            AMin.class,
            ASum.class,
            Max.class,
            Min.class,
            Prod.class,
            Sum.class,
            CosineDistance.class,
            CosineSimilarity.class,
            Dot.class,
            EqualsWithEps.class,
            EuclideanDistance.class,
            HammingDistance.class,
            JaccardDistance.class,
            ManhattanDistance.class,
            LeakyReLU.class,
            LogX.class,
            Pow.class,
            PowDerivative.class,
            PowBp.class,
            RectifiedLinear.class,
            RectifiedLinearDerivative.class,
            ThresholdRelu.class,
            Relu6.class,
            PRelu.class,
            ReplaceNans.class,
            ScalarAdd.class,
            ScalarAMax.class,
            ScalarAMin.class,
            NativeScalarOp.class,
            ScalarCompareAndSet.class,
            ScalarDivision.class,
            ScalarFMod.class,
            ScalarLogicalAnd.class,
            ScalarLogicalOr.class,
            ScalarLogicalXor.class,
            ScalarMax.class,
            ScalarMin.class,
            ScalarMultiplication.class,
            ScalarRemainder.class,
            ScalarReverseDivision.class,
            ScalarReverseSubtraction.class,
            ScalarSet.class,
            ScalarSubtraction.class,
            Step.class,
            ScalarAnd.class,
            ScalarEps.class,
            ScalarMatchCondition.class,
            ScalarEquals.class,
            ScalarGreaterThan.class,
            ScalarGreaterThanOrEqual.class,
            ScalarLessThan.class,
            ScalarLessThanOrEqual.class,
            ScalarNot.class,
            ScalarNotEquals.class,
            ScalarOr.class,
            ScalarSetValue.class,
            ScalarXor.class,
            ScatterAdd.class,
            ScatterDiv.class,
            ScatterMax.class,
            ScatterMin.class,
            ScatterMul.class,
            ScatterNd.class,
            ScatterNdAdd.class,
            ScatterNdSub.class,
            ScatterNdUpdate.class,
            ScatterSub.class,
            ScatterUpdate.class,
            ApplyGradientDescent.class,
            BroadcastDynamicShape.class,
            Concat.class,
            ConfusionMatrix.class,
            Cross.class,
            Diag.class,
            DiagPart.class,
            ExpandDims.class,
            Eye.class,
            Flatten2D.class,
            Gather.class,
            GatherBp.class,
            GatherNd.class,
            Linspace.class,
            MergeAvg.class,
            MergeMax.class,
            MergeMaxIndex.class,
            MergeSum.class,
            MeshGrid.class,
            OneHot.class,
            OnesLike.class,
            ParallelStack.class,
            Permute.class,
            Rank.class,
            ReductionShape.class,
            Repeat.class,
            Reshape.class,
            ReshapeAs.class,
            SequenceMask.class,
            Shape.class,
            ShapeN.class,
            Size.class,
            SizeAt.class,
            Slice.class,
            Split.class,
            SplitV.class,
            Squeeze.class,
            Stack.class,
            StridedSlice.class,
            Tile.class,
            Transpose.class,
            Unstack.class,
            ZerosLike.class,
            ConcatBp.class,
            MergeMaxBp.class,
            MergeAvgBp.class,
            SliceBp.class,
            StridedSliceBp.class,
            TileBp.class,
            EmbeddingLookup.class,
            TensorArray.class,
            TensorArrayConcat.class,
            TensorArrayGather.class,
            TensorArrayRead.class,
            TensorArrayRemove.class,
            TensorArrayScatter.class,
            TensorArraySize.class,
            TensorArraySplit.class,
            TensorArrayWrite.class,
            CloneList.class,
            PickList.class,
            UnstackList.class,
            StandardDeviation.class,
            Variance.class,
            Angle.class,
            Assert.class,
            BinCount.class,
            CheckNumerics.class,
            Cholesky.class,
            Histogram.class,
            HistogramFixedWidth.class,
            IdentityN.class,
            MaxOut.class,
            NthElement.class,
            Pad.class,
            ReluLayer.class,
            Assign.class,
            IsMax.class,
            BooleanNot.class,
            IsFinite.class,
            org.nd4j.linalg.api.ops.impl.transforms.bool.IsInf.class,
            org.nd4j.linalg.api.ops.impl.transforms.bool.IsNaN.class,
            IsInfOrNan.class,
            IsPositive.class,
            IsNegative.class,
            MatchConditionTransform.class,
            ClipByAvgNorm.class,
            ClipByAvgNormBp.class,
            ClipByNorm.class,
            ClipByNormBp.class,
            ClipByValue.class,
            CompareAndReplace.class,
            CompareAndSet.class,
            Eps.class,
            ATan2.class,
            org.nd4j.linalg.api.ops.impl.transforms.custom.Assign.class,
            BatchToSpace.class,
            BatchToSpaceND.class,
            Choose.class,
            CReLU.class,
            CReluBp.class,
            CumProd.class,
            CumSum.class,
            BitsHammingDistance.class,
            BitwiseAnd.class,
            BitwiseXor.class,
            BitwiseOr.class,
            CyclicShiftBits.class,
            CyclicRShiftBits.class,
            Dilation2D.class,
            DotProductAttention.class,
            DotProductAttentionBp.class,
            DotProductAttentionV2.class,
            DotProductAttentionV2Bp.class,
            DynamicPartition.class,
            DynamicStitch.class,
            EqualTo.class,
            FakeQuantWithMinMaxArgs.class,
            FakeQuantWithMinMaxVars.class,
            Fill.class,
            GreaterThan.class,
            GetRowsBp.class,
            GreaterThanOrEqual.class,
            InTopK.class,
            InvertPermutation.class,
            IsNonDecreasing.class,
            IsNumericTensor.class,
            IsStrictlyIncreasing.class,
            LRelu.class,
            LayerNorm.class,
            LayerNormBp.class,
            LessThan.class,
            LessThanOrEqual.class,
            ListDiff.class,
            LogMatrixDeterminant.class,
            LogSoftMax.class,
            LogicalAnd.class,
            LogicalNot.class,
            LogicalOr.class,
            LogicalXor.class,
            MatrixDeterminant.class,
            MatrixDiag.class,
            MatrixDiagPart.class,
            MatrixInverse.class,
            MatrixSetDiag.class,
            org.nd4j.linalg.api.ops.impl.transforms.custom.Max.class,
            MaximumBp.class,
            org.nd4j.linalg.api.ops.impl.transforms.custom.Min.class,
            MirrorPad.class,
            MultiHeadDotProductAttention.class,
            MultiHeadDotProductAttentionBp.class,
            OnnxMultiHeadAttention.class,
            NotEqualTo.class,
            ParallelConcat.class,
            org.nd4j.linalg.api.ops.impl.transforms.custom.Pow.class,
            Reverse.class,
            ReverseBp.class,
            ReverseSequence.class,
            ReverseV2.class,
            RShiftBits.class,
            ShiftBits.class,
            SoftMax.class,
            SpaceToBatch.class,
            SpaceToBatchND.class,
            Standardize.class,
            StandardizeBp.class,
            Svd.class,
            TopK.class,
            Trace.class,
            Unique.class,
            UniqueWithCounts.class,
            XwPlusB.class,
            Zeta.class,
            SegmentMax.class,
            SegmentMean.class,
            SegmentMin.class,
            SegmentProd.class,
            SegmentSum.class,
            Cast.class,
            RSqrt.class,
            Sqrt.class,
            CubeDerivative.class,
            DynamicPartitionBp.class,
            GradientBackwardsMarker.class,
            HardSigmoidDerivative.class,
            HardTanhDerivative.class,
            LeakyReLUDerivative.class,
            LogSoftMaxDerivative.class,
            RationalTanhDerivative.class,
            RectifiedTanhDerivative.class,
            Relu6Derivative.class,
            PReluBp.class,
            SELUDerivative.class,
            SigmoidDerivative.class,
            SoftSignDerivative.class,
            CubeBp.class,
            EluBp.class,
            HardSigmoidBp.class,
            HardTanhBp.class,
            LeakyReLUBp.class,
            RationalTanhBp.class,
            RectifiedTanhBp.class,
            SeluBp.class,
            SoftPlusBp.class,
            SoftSignBp.class,
            ThresholdReluBp.class,
            SoftmaxBp.class,
            TanhDerivative.class,
            BinaryMinimalRelativeError.class,
            BinaryRelativeError.class,
            RelativeError.class,
            Set.class,
            AddOp.class,
            Axpy.class,
            CopyOp.class,
            DivOp.class,
            FModOp.class,
            FloorDivOp.class,
            FloorModOp.class,
            MergeAddOp.class,
            MulOp.class,
            ModOp.class,
            PowPairwise.class,
            RDivOp.class,
            RSubOp.class,
            RealDivOp.class,
            RemainderOp.class,
            SquaredDifferenceOp.class,
            SubOp.class,
            TruncateDivOp.class,
            AddBpOp.class,
            DivBpOp.class,
            FloorDivBpOp.class,
            FloorModBpOp.class,
            ModBpOp.class,
            MergeAddBp.class,
            MulBpOp.class,
            RDivBpOp.class,
            RSubBpOp.class,
            SquaredDifferenceBpOp.class,
            SubBpOp.class,
            SubBpOp.class,
            And.class,
            Not.class,
            Or.class,
            Xor.class,
            PairwiseEqualTo.class,
            PairwiseGreaterThan.class,
            PairwiseLessThan.class,
            PairwiseGreaterThanOrEqual.class,
            PairwiseMatchCondition.class,
            PairwiseNotEqualTo.class,
            PairwiseNot.class,
            PairwiseLessThanOrEqual.class,
            org.nd4j.linalg.api.ops.impl.transforms.same.AMax.class,
            org.nd4j.linalg.api.ops.impl.transforms.same.AMin.class,
            Abs.class,
            Ceil.class,
            Cube.class,
            Floor.class,
            Identity.class,
            IdentityBp.class,
            LogicalAndPairwise.class,
            NativePairwiseOp.class,
            NativeTransformSameOp.class,
            LogicalOrPairwise.class,
            LogicalXorPairwise.class,
            org.nd4j.linalg.api.ops.impl.transforms.same.Max.class,
            org.nd4j.linalg.api.ops.impl.transforms.same.Min.class,
            Negative.class,
            OneMinus.class,
            Reciprocal.class,
            Round.class,
            Sign.class,
            Square.class,
            TimesOneMinus.class,
            UnsortedSegmentMax.class,
            UnsortedSegmentMean.class,
            UnsortedSegmentMin.class,
            UnsortedSegmentProd.class,
            UnsortedSegmentSqrtN.class,
            UnsortedSegmentSum.class,
            SegmentMaxBp.class,
            SegmentMeanBp.class,
            SegmentMinBp.class,
            SegmentProdBp.class,
            SegmentSumBp.class,
            UnsortedSegmentMaxBp.class,
            UnsortedSegmentMeanBp.class,
            UnsortedSegmentMinBp.class,
            UnsortedSegmentProdBp.class,
            UnsortedSegmentSqrtNBp.class,
            UnsortedSegmentSumBp.class,
            ACos.class,
            ACosh.class,
            ASin.class,
            ASinh.class,
            ATan.class,
            ATanh.class,
            Cos.class,
            Cosh.class,
            ELU.class,
            Erf.class,
            Erfc.class,
            Exp.class,
            Expm1.class,
            GELU.class,
            GELUDerivative.class,
            HardSigmoid.class,
            HardTanh.class,
            Log.class,
            Log1p.class,
            LogSigmoid.class,
            Mish.class,
            MishDerivative.class,
            PreciseGELU.class,
            PreciseGELUDerivative.class,
            RationalTanh.class,
            RectifiedTanh.class,
            Rint.class,
            SELU.class,
            SetRange.class,
            Sigmoid.class,
            org.nd4j.linalg.api.ops.impl.transforms.strict.SigmoidDerivative.class,
            Sin.class,
            Sinh.class,
            SoftPlus.class,
            SoftSign.class,
            Stabilize.class,
            Swish.class,
            SwishDerivative.class,
            Tan.class,
            TanDerivative.class,
            Tanh.class,
            org.nd4j.linalg.api.ops.impl.transforms.strict.TanhDerivative.class,
            RestoreV2.class,
            SaveV2.class,
            RandomMultinomial.class,
            RandomStandardNormal.class,
            DistributionUniform.class,
            RandomBernoulli.class,
            RandomExponential.class,
            RandomNormal.class,
            RandomGamma.class,
            RandomPoisson.class,
            RandomShuffle.class,
            AlphaDropOut.class,
            // Legacy AlphaDropOut must precede CustomAlphaDropOut: both report "alpha_dropout"
            // and the last registration wins the op-name lookup (same rule as DropOut/CustomDropOut).
            CustomAlphaDropOut.class,
            AlphaDropOutBp.class,
            CustomDropOut.class,
            DropOutBp.class,
            BernoulliDistribution.class,
            BinomialDistribution.class,
            BinomialDistributionEx.class,
            Choice.class,
            DropOutInverted.class,
            // Legacy random ops 15/16 ("distribution_poisson"/"distribution_gamma"); distinct from the
            // declarable RandomPoisson/RandomGamma ("random_poisson"/"random_gamma") above.
            org.nd4j.linalg.api.ops.random.impl.GammaDistribution.class,
            GaussianDistribution.class,
            org.nd4j.linalg.api.ops.random.impl.Linspace.class,
            LogNormalDistribution.class,
            org.nd4j.linalg.api.ops.random.impl.PoissonDistribution.class,
            ProbablisticMerge.class,
            // Legacy random ops 13/14 ("distribution_exponential"/"distribution_exponential_inv");
            // distinct from the declarable RandomExponential ("random_exponential") above.
            ExponentialDistribution.class,
            ExponentialDistributionInv.class,
            Range.class,
            TruncatedNormalDistribution.class,
            UniformDistribution.class,
            PoissonDistribution.class,
            GammaDistribution.class,
            PrintAffinity.class,
            PrintVariable.class,
            CompatSparseToDense.class,
            CsrToDense.class,
            DenseToCsr.class,
            DenseToCoo.class,
            CooToCsr.class,
            CsrSpmv.class,
            CsrSpmm.class,
            Sddmm.class,
            CsrSpgemm.class,
            CsrAdd.class,
            CsrToCsc.class,
            CscToDense.class,
            DenseToCsc.class,
            CsrToBsr.class,
            BsrToDense.class,
            BsrSpmm.class,
            CsrSddmmSparse.class,
            Spdiags.class,
            CsrDiagMm.class,
            CsrToDenseBp.class,
            DenseToCsrBp.class,
            CsrToCscBp.class,
            DenseToCooBp.class,
            CooToCsrBp.class,
            CsrSpmvBp.class,
            CsrSpmmBp.class,
            SddmmBp.class,
            CsrSpgemmBp.class,
            CsrDiagMmBp.class,
            CsrRowSoftmax.class,
            CsrRowSoftmaxBp.class,
            CsrSegmentMax.class,
            CsrSegmentMaxBp.class,
            CsrSubgraphExtract.class,
            CsrSubgraphExtractBp.class,
            CsrEdgeGather.class,
            CsrEdgeGatherBp.class,
            CsrEdgeAggregate.class,
            CsrEdgeAggregateBp.class,
            CsrSpmvSemiring.class,
            CsrSpmmSemiring.class,
            CsrAddBp.class,
            BsrSpmmBp.class,
            BsrToDenseBp.class,
            CscToDenseBp.class,
            CsrToBsrBp.class,
            DenseToCscBp.class,
            CsrSddmmSparseBp.class,
            CompatStringSplit.class,
            AdjustContrast.class,
            HsvToRgb.class,
            RgbToHsv.class,
            RgbToYiq.class,
            RgbToGrayscale.class,
            YiqToRgb.class,
            RgbToYuv.class,
            YuvToRgb.class,
            BitCast.class,
            CompareAndBitpack.class,
            DivideNoNan.class,
            DrawBoundingBoxes.class,
            FakeQuantWithMinMaxVarsPerChannel.class,
            AdjustSaturation.class,
            AdjustHue.class,
            FusedBatchNorm.class,
            BetaInc.class,
            MatrixBandPart.class,
            Polygamma.class,
            Lgamma.class,
            Log10.class,
            RandomCrop.class,
            Roll.class,
            ToggleBits.class,
            Tri.class,
            Triu.class,
            TriuBp.class,
            Igamma.class,
            Igammac.class,
            Digamma.class,
            Lu.class,
            TriangularSolve.class,
            LinearSolve.class,
            Lstsq.class,
            Qr.class,
            Logdet.class,
            // LoRA / adapter ops (also registered in DifferentialFunctionClassHolder)
            LoraMatMul.class,
            LoraMatMulBp.class,
            MultiLoraMatmul.class,
            MultiLoraMatmulBp.class,
            // QLoRA / quantized-base adapter ops
            GgmlQMatMul.class,
            GgmlQMatMulBp.class,
            GgmlQMatMulLora.class,
            GgmlQMatMulLoraBp.class
    ));

    static {

        try {
            // Get a list of all classes annotated with @UserDefinedOp,
            if(System.getProperties().containsKey(ND4JSystemProperties.UDF_NAME_SPACES)) {
                String[] packageNames = System.getProperty(ND4JSystemProperties.UDF_NAME_SPACES).split(",");
                List<Class<?>> classModules = AnnotationDetector.scanClassPath(ND4JClassLoading.getNd4jClassloader(),packageNames)
                        .forAnnotations(UserDefinedOp.class)  // one or more annotations
                        .on(ElementType.TYPE) // optional, default ElementType.TYPE. One ore more element types
                        .collect(AnnotationDefaults.getType);
                classModules.forEach(udf -> fnClasses.add(udf));
            }

        } catch (IOException e) {
            throw new IllegalArgumentException("Unable to start the client", e);
        }


        for(Class<?> c : fnClasses) {
            try{
                DifferentialFunction df = (DifferentialFunction) c.newInstance();

                String opName = df.opName();
                OP_NAME_MAP.put(opName, df);

                //TF import mapping
                try{
                    String[] tfNames = df.tensorflowNames();
                    for(String s : tfNames){
                        if(TF_OP_NAME_MAP.containsKey(s)) {
                            log.warn("Duplicate TF op mapping found for op {}: {} vs {}", s, TF_OP_NAME_MAP.get(s).getClass().getName(), df.getClass().getName());
                        }
                        TF_OP_NAME_MAP.put(s, df);
                    }
                } catch (NoOpNameFoundException e){
                    //Ignore
                }

                //ONNX import mapping
                try{
                    String[] tfNames = df.onnxNames();
                    for(String s : tfNames){
                        if(ONNX_OP_NAME_MAP.containsKey(s)) {
                            log.warn("Duplicate ONNX op mapping found for op {}: {} vs {}", s, ONNX_OP_NAME_MAP.get(s).getClass().getName(), df.getClass().getName());
                        }
                        ONNX_OP_NAME_MAP.put(s, df);
                    }
                } catch (NoOpNameFoundException e) {
                    //Ignore
                }

            } catch (Throwable t){
                throw new RuntimeException(t);
            }
        }
    }


    public static List<Class<?>> getOpClasses(){
        return fnClasses;
    }

    public static Map<String,DifferentialFunction> getTFOpMappingFunctions(){
        return TF_OP_NAME_MAP;
    }

    public static Map<String,DifferentialFunction> getOnnxOpMappingFunctions(){
        return ONNX_OP_NAME_MAP;
    }

    public static Map<String,DifferentialFunction> getOpNameMapping(){
        return OP_NAME_MAP;
    }

}
