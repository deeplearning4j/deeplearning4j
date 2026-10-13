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

import dorkbox.annotation.AnnotationDefaults;
import dorkbox.annotation.AnnotationDetector;
import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.common.config.ND4JClassLoading;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.imports.descriptors.onnx.OnnxDescriptorParser;
import org.nd4j.imports.descriptors.onnx.OpDescriptor;
import org.nd4j.imports.descriptors.tensorflow.TensorflowDescriptorParser;
import org.nd4j.linalg.api.ops.*;
import org.nd4j.linalg.api.ops.custom.Invoke;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.*;
import org.nd4j.linalg.api.ops.impl.layers.ExternalErrorsFunction;
import org.nd4j.linalg.api.ops.impl.shape.CreateView;
import org.nd4j.linalg.api.ops.impl.shape.SetShape;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptNvfp4Linear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ModelOptFp8Linear;
import org.nd4j.linalg.api.ops.random.impl.CustomDropOut;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.factory.InitializationController;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jInitialization;
import org.tensorflow.framework.OpDef;

import java.io.IOException;
import java.lang.annotation.ElementType;
import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

@Slf4j
public class DifferentialFunctionClassHolder {
    private static Map<Long,Class<?>> customOpHashToClass = new HashMap<>();
    private static Map<Long,Map<String,Class<?>>> customOpHashToClasses = new ConcurrentHashMap<>(); //Only contains ops with 1 hash to multiple classes
    private  static Map<String,Class<?>> udfs = new HashMap<>();
    private static List<String> missingOps = new ArrayList<>();

    private static  Map<String, DifferentialFunction> OP_NAME_MAP;

    private static  List<Class<?>> fnClasses;


    private static Map<String,Map<String,Field>> fieldsForFunction;

    private static  Set<String>  fieldNamesOpsIgnore;


    private static DifferentialFunctionClassHolder INSTANCE;

    //When determining fields/properties, where should we terminate the search?
    //We don't want to include every single field from every single superclass
    private static  Set<Class> classesToIgnore;

    private static  Map<Class<?>,Set<String>> classFieldsToIgnore;

    private static final InitializationController REGISTRY_INITIALIZATION =
            new InitializationController("ND4J operation registry");

    public static void initInstance() throws IOException {
        if (!REGISTRY_INITIALIZATION.begin()) {
            return;
        }

        try {
            initializeRegistry();
            REGISTRY_INITIALIZATION.complete();
        } catch (IOException e) {
            REGISTRY_INITIALIZATION.fail(e);
            throw e;
        } catch (RuntimeException | Error e) {
            REGISTRY_INITIALIZATION.fail(e);
            throw e;
        }
    }

    private static void initializeRegistry() throws IOException {
        log.trace("Initializing DifferentialClassHolder");
        classesToIgnore = new HashSet<>(Arrays.<Class>asList(
                Object.class
        ));
        classFieldsToIgnore = new ConcurrentHashMap<>();
        classFieldsToIgnore.put(BaseOp.class, new HashSet<>(Arrays.asList("x", "y", "z", "n", "numProcessed", "xVertexId", "yVertexId", "zVertexId", "extraArgz")));
        // Legacy scalar ops already serialize their scalar through FlatNode.scalar.
        // Reflecting scalarValue as a generic property duplicates the payload and
        // creates conflicting restore paths during FlatBuffer round-trips.
        classFieldsToIgnore.put(BaseScalarOp.class, new HashSet<>(Collections.singletonList("scalarValue")));
        classFieldsToIgnore.put(BaseScalarBoolOp.class, new HashSet<>(Collections.singletonList("scalarValue")));
        log.trace("Initialized class fields");
        log.trace("Initializing import class mapping");
        OP_NAME_MAP = new ConcurrentHashMap<>();
        log.trace("Creating fn classes");
        fnClasses = new ArrayList<>(Arrays.<Class<?>>asList(
                org.nd4j.linalg.api.ops.DynamicCustomOp.class,
                org.nd4j.linalg.api.ops.NoOp.class,
                Invoke.class,
                org.nd4j.linalg.api.ops.impl.updaters.SgdUpdater.class,
                org.nd4j.linalg.api.ops.impl.updaters.RmsPropUpdater.class,
                org.nd4j.linalg.api.ops.impl.updaters.NesterovsUpdater.class,
                org.nd4j.linalg.api.ops.impl.updaters.NadamUpdater.class,
                org.nd4j.linalg.api.ops.impl.updaters.AmsGradUpdater.class,
                org.nd4j.linalg.api.ops.impl.updaters.AdamUpdater.class,
                org.nd4j.linalg.api.ops.impl.updaters.AdaMaxUpdater.class,
                org.nd4j.linalg.api.ops.impl.updaters.AdaGradUpdater.class,
                org.nd4j.linalg.api.ops.impl.updaters.AdaDeltaUpdater.class,
                org.nd4j.linalg.api.ops.custom.BarnesEdgeForces.class,
                org.nd4j.linalg.api.ops.custom.BarnesHutGains.class,
                org.nd4j.linalg.api.ops.custom.BarnesHutSymmetrize.class,
                org.nd4j.linalg.api.ops.custom.KnnMinDistance.class,
                org.nd4j.linalg.api.ops.custom.SpTreeCell.class,
                org.nd4j.linalg.api.ops.custom.Flatten.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BiasAdd.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAMax.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAMin.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastAddOp.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastCopyOp.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastDivOp.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastGradientArgs.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMax.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMin.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMulOp.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRDivOp.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastRSubOp.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastSubOp.class,
                org.nd4j.linalg.api.ops.impl.broadcast.BroadcastTo.class,
                org.nd4j.linalg.api.ops.impl.shape.Create.class,
                org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastEqualTo.class,
                org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastGreaterThan.class,
                org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastGreaterThanOrEqual.class,
                org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastLessThan.class,
                org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastLessThanOrEqual.class,
                org.nd4j.linalg.api.ops.impl.broadcast.bool.BroadcastNotEqual.class,
                org.nd4j.linalg.api.ops.impl.controlflow.Select.class,
                org.nd4j.linalg.api.ops.impl.controlflow.Where.class,
                org.nd4j.linalg.api.ops.impl.controlflow.WhereNumpy.class,
                org.nd4j.linalg.api.ops.impl.controlflow.compat.Enter.class,
                org.nd4j.linalg.api.ops.impl.controlflow.compat.While.class,
                org.nd4j.linalg.api.ops.impl.controlflow.compat.Exit.class,
                org.nd4j.linalg.api.ops.impl.controlflow.compat.LoopCond.class,
                org.nd4j.linalg.api.ops.impl.controlflow.compat.Merge.class,
                org.nd4j.linalg.api.ops.impl.controlflow.compat.NextIteration.class,
                org.nd4j.linalg.api.ops.impl.controlflow.compat.StopGradient.class,
                org.nd4j.linalg.api.ops.impl.controlflow.compat.Switch.class,
                org.nd4j.linalg.api.ops.impl.grid.FreeGridOp.class,
                org.nd4j.linalg.api.ops.impl.image.CropAndResize.class,
                org.nd4j.linalg.api.ops.impl.image.ExtractImagePatches.class,
                org.nd4j.linalg.api.ops.impl.image.ImageResize.class,
                org.nd4j.linalg.api.ops.impl.image.NonMaxSuppression.class,
                org.nd4j.linalg.api.ops.impl.image.NonMaxSuppressionV3.class,
                org.nd4j.linalg.api.ops.impl.image.NonMaxSuppressionWithOverlaps.class,
                org.nd4j.linalg.api.ops.impl.image.ResizeBilinear.class,
                org.nd4j.linalg.api.ops.impl.image.ResizeBicubic.class,
                org.nd4j.linalg.api.ops.impl.image.ResizeNearestNeighbor.class,
                SetShape.class,
                org.nd4j.linalg.api.ops.impl.image.ResizeArea.class,
                org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex.class,
                org.nd4j.linalg.api.ops.impl.indexaccum.LastIndex.class,
                org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax.class,
                org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin.class,
                org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmax.class,
                org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgAmin.class,
                org.nd4j.linalg.api.ops.impl.layers.ExternalErrorsFunction.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling2D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.AvgPooling3D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNormDerivative.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Col2Im.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Conv1DDerivative.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Conv2DDerivative.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Conv3D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Conv3DDerivative.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2DDerivative.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv2DTF.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3DTF.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.DeConv3DDerivative.class,
                // PixelShuffle must be registered BEFORE DepthToSpace because both use opName "depth_to_space".
                // The last registration wins in OP_NAME_MAP, so DepthToSpace (the canonical class) must come last.
                org.nd4j.linalg.api.ops.impl.transforms.custom.PixelShuffle.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.DepthToSpace.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.DepthwiseConv2DBp.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Im2col.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Im2colBp.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.LocalResponseNormalization.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.LocalResponseNormalizationDerivative.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling2D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPooling3D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.MaxPoolWithArgmax.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2DDerivative.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling3DDerivative.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.SConv2DDerivative.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.SpaceToDepth.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling2d.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling3d.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling3dBp.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.Upsampling2dDerivative.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.GRU.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUBp.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.GRUCell.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlockCell.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMCell.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayer.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMLayerBp.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.LSTMBlock.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUBp.class,
                org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUCell.class,
                org.nd4j.linalg.api.ops.impl.loss.AbsoluteDifferenceLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.ContrastiveLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.CosineDistanceLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.HingeLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.HuberLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.L2Loss.class,
                org.nd4j.linalg.api.ops.impl.loss.LogLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.LogPoissonLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.MeanPairwiseSquaredErrorLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.MeanSquaredErrorLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.SigmoidCrossEntropyLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.SoftmaxCrossEntropyLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.SoftmaxCrossEntropyWithLogitsLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.SparseSoftmaxCrossEntropyLossWithLogits.class,
                org.nd4j.linalg.api.ops.impl.loss.WeightedCrossEntropyLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.AbsoluteDifferenceLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.ContrastiveLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.CosineDistanceLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.HingeLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.HuberLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.LogLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.LogPoissonLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.MeanPairwiseSquaredErrorLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.MeanSquaredErrorLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.SigmoidCrossEntropyLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.SoftmaxCrossEntropyLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.SoftmaxCrossEntropyWithLogitsLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.SparseSoftmaxCrossEntropyLossWithLogitsBp.class,
                org.nd4j.linalg.api.ops.impl.meta.InvertedPredicateMetaOp.class,
                org.nd4j.linalg.api.ops.impl.meta.PostulateMetaOp.class,
                org.nd4j.linalg.api.ops.impl.meta.PredicateMetaOp.class,
                org.nd4j.linalg.api.ops.impl.meta.ReduceMetaOp.class,
                org.nd4j.linalg.api.ops.impl.nlp.CbowRound.class,
                org.nd4j.linalg.api.ops.impl.nlp.SkipGramRound.class,
                org.nd4j.linalg.api.ops.impl.reduce.HashCode.class,
                org.nd4j.linalg.api.ops.impl.reduce.Mmul.class,
                org.nd4j.linalg.api.ops.impl.reduce.MmulBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.Moments.class,
                org.nd4j.linalg.api.ops.impl.reduce.NormalizeMoments.class,
                org.nd4j.linalg.api.ops.impl.reduce.SufficientStatistics.class,
                org.nd4j.linalg.api.ops.impl.reduce.TensorMmul.class,
                org.nd4j.linalg.api.ops.impl.reduce.ZeroFraction.class,
                org.nd4j.linalg.api.ops.impl.reduce.bool.All.class,
                org.nd4j.linalg.api.ops.impl.reduce.bool.Any.class,
                org.nd4j.linalg.api.ops.impl.reduce.bool.IsInf.class,
                org.nd4j.linalg.api.ops.impl.reduce.bool.IsNaN.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.CumProdBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.CumSumBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.DotBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.MaxBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.MeanBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.MinBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.Norm1Bp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.Norm2Bp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.NormMaxBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.ProdBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.SquaredNormBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.StandardDeviationBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.SumBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.VarianceBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.custom.BatchMmul.class,
                org.nd4j.linalg.api.ops.impl.reduce.custom.LogSumExp.class,
                org.nd4j.linalg.api.ops.impl.reduce.floating.AMean.class,
                org.nd4j.linalg.api.ops.impl.reduce.floating.Entropy.class,
                org.nd4j.linalg.api.ops.impl.reduce.floating.LogEntropy.class,
                org.nd4j.linalg.api.ops.impl.reduce.floating.Mean.class,
                org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1.class,
                org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2.class,
                org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax.class,
                org.nd4j.linalg.api.ops.impl.reduce.floating.ShannonEntropy.class,
                org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm.class,
                org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero.class,
                org.nd4j.linalg.api.ops.impl.reduce.longer.CountZero.class,
                org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition.class,
                org.nd4j.linalg.api.ops.impl.reduce.same.AMax.class,
                org.nd4j.linalg.api.ops.impl.reduce.same.AMin.class,
                org.nd4j.linalg.api.ops.impl.reduce.same.ASum.class,
                org.nd4j.linalg.api.ops.impl.reduce.same.Max.class,
                org.nd4j.linalg.api.ops.impl.reduce.same.Min.class,
                org.nd4j.linalg.api.ops.impl.reduce.same.Prod.class,
                org.nd4j.linalg.api.ops.impl.reduce.same.Sum.class,
                org.nd4j.linalg.api.ops.impl.reduce3.CosineDistance.class,
                org.nd4j.linalg.api.ops.impl.reduce3.CosineSimilarity.class,
                org.nd4j.linalg.api.ops.impl.reduce3.Dot.class,
                org.nd4j.linalg.api.ops.impl.reduce3.EqualsWithEps.class,
                org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance.class,
                org.nd4j.linalg.api.ops.impl.reduce3.HammingDistance.class,
                org.nd4j.linalg.api.ops.impl.reduce3.JaccardDistance.class,
                org.nd4j.linalg.api.ops.impl.reduce3.ManhattanDistance.class,
                org.nd4j.linalg.api.ops.impl.scalar.LeakyReLU.class,
                org.nd4j.linalg.api.ops.impl.scalar.LogX.class,
                org.nd4j.linalg.api.ops.impl.scalar.Pow.class,
                org.nd4j.linalg.api.ops.impl.scalar.PowDerivative.class,
                org.nd4j.linalg.api.ops.impl.reduce.bp.PowBp.class,
                org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinear.class,
                org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinearDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.ThresholdRelu.class,
                org.nd4j.linalg.api.ops.impl.scalar.Relu6.class,
                org.nd4j.linalg.api.ops.impl.scalar.PRelu.class,
                org.nd4j.linalg.api.ops.impl.scalar.ReplaceNans.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarAdd.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarDivision.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarFMod.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarMax.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarMin.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarMultiplication.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarRemainder.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseDivision.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarReverseSubtraction.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarSet.class,
                org.nd4j.linalg.api.ops.impl.scalar.ScalarSubtraction.class,
                org.nd4j.linalg.api.ops.impl.scalar.Step.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarAnd.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarEps.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarEquals.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarGreaterThan.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarGreaterThanOrEqual.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarLessThan.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarLessThanOrEqual.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarNot.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarNotEquals.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarOr.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarSetValue.class,
                org.nd4j.linalg.api.ops.impl.scalar.comparison.ScalarXor.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterAdd.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterDiv.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterMax.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterMin.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterMul.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterNd.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterNdAdd.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterNdSub.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterNdUpdate.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterSub.class,
                org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate.class,
                org.nd4j.linalg.api.ops.impl.shape.ApplyGradientDescent.class,
                org.nd4j.linalg.api.ops.impl.shape.BroadcastDynamicShape.class,
                org.nd4j.linalg.api.ops.impl.shape.Concat.class,
                org.nd4j.linalg.api.ops.impl.shape.ConfusionMatrix.class,
                org.nd4j.linalg.api.ops.impl.shape.Cross.class,
                org.nd4j.linalg.api.ops.impl.shape.Diag.class,
                org.nd4j.linalg.api.ops.impl.shape.DiagPart.class,
                org.nd4j.linalg.api.ops.impl.shape.ExpandDims.class,
                org.nd4j.linalg.api.ops.impl.shape.Eye.class,
                org.nd4j.linalg.api.ops.impl.shape.Flatten2D.class,
                org.nd4j.linalg.api.ops.impl.shape.Gather.class,
                org.nd4j.linalg.api.ops.impl.shape.GatherBp.class,
                org.nd4j.linalg.api.ops.impl.shape.GatherNd.class,
                org.nd4j.linalg.api.ops.impl.shape.Linspace.class,
                org.nd4j.linalg.api.ops.impl.shape.MergeAvg.class,
                org.nd4j.linalg.api.ops.impl.shape.MergeMax.class,
                org.nd4j.linalg.api.ops.impl.shape.MergeMaxIndex.class,
                org.nd4j.linalg.api.ops.impl.shape.MergeSum.class,
                org.nd4j.linalg.api.ops.impl.shape.MeshGrid.class,
                org.nd4j.linalg.api.ops.impl.shape.OneHot.class,
                // OnesAs must be registered BEFORE OnesLike because both use opName "ones_as".
                // The last registration wins in OP_NAME_MAP, so OnesLike (the canonical class) must come last.
                org.nd4j.linalg.api.ops.impl.shape.OnesAs.class,
                org.nd4j.linalg.api.ops.impl.shape.OnesLike.class,
                org.nd4j.linalg.api.ops.impl.shape.ParallelStack.class,
                org.nd4j.linalg.api.ops.impl.shape.Permute.class,
                org.nd4j.linalg.api.ops.impl.shape.Rank.class,
                org.nd4j.linalg.api.ops.impl.shape.ReductionShape.class,
                org.nd4j.linalg.api.ops.impl.shape.Repeat.class,
                org.nd4j.linalg.api.ops.impl.shape.Reshape.class,
                org.nd4j.linalg.api.ops.impl.shape.ReshapeNoCopy.class,
                org.nd4j.linalg.api.ops.impl.shape.SequenceMask.class,
                org.nd4j.linalg.api.ops.impl.shape.Shape.class,
                org.nd4j.linalg.api.ops.impl.shape.ShapeN.class,
                org.nd4j.linalg.api.ops.impl.shape.Size.class,
                org.nd4j.linalg.api.ops.impl.shape.SizeAt.class,
                org.nd4j.linalg.api.ops.impl.shape.Slice.class,
                org.nd4j.linalg.api.ops.impl.shape.Split.class,
                org.nd4j.linalg.api.ops.impl.shape.SplitV.class,
                org.nd4j.linalg.api.ops.impl.shape.Squeeze.class,
                org.nd4j.linalg.api.ops.impl.shape.Stack.class,
                org.nd4j.linalg.api.ops.impl.shape.StridedSlice.class,
                org.nd4j.linalg.api.ops.impl.shape.Tile.class,
                org.nd4j.linalg.api.ops.impl.shape.Transpose.class,
                org.nd4j.linalg.api.ops.impl.shape.Unstack.class,
                org.nd4j.linalg.api.ops.impl.shape.ZerosLike.class,
                org.nd4j.linalg.api.ops.impl.shape.bp.ConcatBp.class,
                org.nd4j.linalg.api.ops.impl.shape.bp.MergeMaxBp.class,
                org.nd4j.linalg.api.ops.impl.shape.bp.MergeAvgBp.class,
                org.nd4j.linalg.api.ops.impl.shape.bp.SliceBp.class,
                org.nd4j.linalg.api.ops.impl.shape.bp.StridedSliceBp.class,
                org.nd4j.linalg.api.ops.impl.shape.bp.TileBp.class,
                org.nd4j.linalg.api.ops.impl.shape.tensorops.EmbeddingLookup.class,
                org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray.class,
                org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayConcat.class,
                org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayGather.class,
                org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayRead.class,
                org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayScatter.class,
                org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArraySize.class,
                org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArraySplit.class,
                org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayWrite.class,
                org.nd4j.linalg.api.ops.impl.summarystats.StandardDeviation.class,
                org.nd4j.linalg.api.ops.impl.summarystats.Variance.class,
                org.nd4j.linalg.api.ops.impl.transforms.Angle.class,
                org.nd4j.linalg.api.ops.impl.transforms.Assert.class,
                org.nd4j.linalg.api.ops.impl.transforms.BinCount.class,
                org.nd4j.linalg.api.ops.impl.transforms.CheckNumerics.class,
                org.nd4j.linalg.api.ops.impl.transforms.Cholesky.class,
                org.nd4j.linalg.api.ops.impl.transforms.Histogram.class,
                org.nd4j.linalg.api.ops.impl.transforms.HistogramFixedWidth.class,
                org.nd4j.linalg.api.ops.impl.transforms.IdentityN.class,
                org.nd4j.linalg.api.ops.impl.transforms.MaxOut.class,
                org.nd4j.linalg.api.ops.impl.transforms.NthElement.class,
                org.nd4j.linalg.api.ops.impl.transforms.Pad.class,
                org.nd4j.linalg.api.ops.impl.transforms.ReluLayer.class,
                org.nd4j.linalg.api.ops.impl.transforms.any.Assign.class,
                org.nd4j.linalg.api.ops.impl.transforms.any.IsMax.class,
                org.nd4j.linalg.api.ops.impl.transforms.bool.BooleanNot.class,
                org.nd4j.linalg.api.ops.impl.transforms.bool.IsFinite.class,
                org.nd4j.linalg.api.ops.impl.transforms.bool.IsInf.class,
                org.nd4j.linalg.api.ops.impl.transforms.bool.IsNaN.class,
                org.nd4j.linalg.api.ops.impl.transforms.bool.MatchConditionTransform.class,
                org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByAvgNorm.class,
                org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNorm.class,
                org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByNormBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.clip.ClipByValue.class,
                org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndReplace.class,
                org.nd4j.linalg.api.ops.impl.transforms.comparison.CompareAndSet.class,
                org.nd4j.linalg.api.ops.impl.transforms.comparison.Eps.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.ATan2.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Assign.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.BatchToSpace.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.BatchToSpaceND.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.CenterAndSharpen.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.CenterAndSharpenBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Choose.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.CReLU.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.CReluBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.CumProd.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.CumSum.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.BitsHammingDistance.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.BitwiseAnd.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.BitwiseXor.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.BitwiseOr.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicShiftBits.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.CyclicRShiftBits.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Dilation2D.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2Bp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.DynamicPartition.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.DynamicStitch.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.EmaUpdate.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.EmaUpdateBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.EqualTo.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FakeQuantWithMinMaxArgs.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FakeQuantWithMinMaxVars.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Fill.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThan.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThanOrEqual.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.InTopK.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.InvertPermutation.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.IsNonDecreasing.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.IsNumericTensor.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.IsStrictlyIncreasing.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNorm.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LayerNormBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LessThan.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LessThanOrEqual.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.ListDiff.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LogMatrixDeterminant.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalAnd.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalNot.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalOr.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LogicalXor.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDeterminant.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiag.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiagPart.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixInverse.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixSetDiag.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Max.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MaximumBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Min.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MirrorPad.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttentionBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.NotEqualTo.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.ParallelConcat.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Pow.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Reverse.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseSequence.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.ReverseV2.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNorm.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinearBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SkipRmsNorm.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwigluBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.RShiftBits.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.ShiftBits.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SpaceToBatch.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SpaceToBatchND.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Standardize.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.StandardizeBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Svd.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.KvScatter.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.TopK.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Trace.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.TwoWayCrossAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.TwoWayCrossAttentionBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Unique.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.UniqueWithCounts.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Zeta.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMax.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMean.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentMin.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentProd.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentSum.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentSoftmax.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentSoftmaxBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.dtype.Cast.class,
                org.nd4j.linalg.api.ops.impl.transforms.dtype.MinMaxDataType.class,
                org.nd4j.linalg.api.ops.impl.transforms.floating.RSqrt.class,
                org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.CubeDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.DynamicPartitionBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.GradientBackwardsMarker.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.LogSoftMaxDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.RationalTanhDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.Relu6Derivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.PReluBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.SELUDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.SigmoidDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.CubeBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.EluBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.HardSigmoidBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.HardTanhBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.LeakyReLUBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.RationalTanhBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.RectifiedTanhBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.SeluBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftPlusBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftSignBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.ThresholdReluBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftmaxBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.gradient.TanhDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryMinimalRelativeError.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryRelativeError.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.RelativeError.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.Set.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.CopyOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.DivOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FModOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorDivOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.FloorModOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MergeAddOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.ModOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.PowPairwise.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RDivOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RSubOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RealDivOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.RemainderOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SquaredDifferenceOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SubOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.TruncateDivOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.AddBpOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.DivBpOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.FloorDivBpOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.FloorModBpOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.ModBpOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.MergeAddBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.MulBpOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.RDivBpOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.RSubBpOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.SquaredDifferenceBpOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.SubBpOp.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.And.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Not.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Or.class,
                org.nd4j.linalg.api.ops.impl.transforms.pairwise.bool.Xor.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.AMax.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.AMin.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Abs.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Ceil.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Cube.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Floor.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Identity.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Max.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Min.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Negative.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.OneMinus.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Reciprocal.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Round.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Sign.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.Square.class,
                org.nd4j.linalg.api.ops.impl.transforms.same.TimesOneMinus.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMax.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMean.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentMin.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentProd.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentSqrtN.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.UnsortedSegmentSum.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentMaxBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentMeanBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentMinBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentProdBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.SegmentSumBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentMaxBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentMeanBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentMinBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentProdBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentSqrtNBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.segment.bp.UnsortedSegmentSumBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.ACos.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.ACosh.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.ASin.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.ASinh.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.ATan.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.ATanh.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Cos.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Cosh.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.ELU.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Erf.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Erfc.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Exp.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Expm1.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.GELU.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.GELUDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.HardSigmoid.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.HardTanh.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Log.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Log1p.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.LogSigmoid.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Mish.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.MishDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELU.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELUDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.RationalTanh.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.RectifiedTanh.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Rint.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.SELU.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.SetRange.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Sigmoid.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.SigmoidDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Sin.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Sinh.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.SoftPlus.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.SoftSign.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Stabilize.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Swish.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.SwishDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Tan.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.TanDerivative.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.Tanh.class,
                org.nd4j.linalg.api.ops.impl.transforms.strict.TanhDerivative.class,
                org.nd4j.linalg.api.ops.persistence.RestoreV2.class,
                org.nd4j.linalg.api.ops.persistence.SaveV2.class,
                org.nd4j.linalg.api.ops.random.impl.RandomMultinomial.class,
                org.nd4j.linalg.api.ops.random.compat.RandomStandardNormal.class,
                org.nd4j.linalg.api.ops.random.custom.DistributionUniform.class,
                org.nd4j.linalg.api.ops.random.custom.RandomBernoulli.class,
                org.nd4j.linalg.api.ops.random.custom.RandomExponential.class,
                org.nd4j.linalg.api.ops.random.custom.RandomNormal.class,
                org.nd4j.linalg.api.ops.random.custom.RandomGamma.class,
                org.nd4j.linalg.api.ops.random.custom.RandomPoisson.class,
                org.nd4j.linalg.api.ops.random.custom.RandomShuffle.class,
                org.nd4j.linalg.api.ops.random.impl.AlphaDropOut.class,
                // AlphaDropOut (BaseRandomOp) must precede CustomAlphaDropOut (DynamicCustomOp):
                // both return "alpha_dropout" from opName() and the last one registered wins.
                org.nd4j.linalg.api.ops.random.impl.CustomAlphaDropOut.class,
                org.nd4j.linalg.api.ops.random.impl.AlphaDropOutBp.class,
                // DropOut (BaseRandomOp) must be registered BEFORE CustomDropOut (DynamicCustomOp)
                // so that CustomDropOut wins in OP_NAME_MAP for the "dropout" opName.
                // Both return "dropout" from opName(); the last one registered wins.
                // If DropOut were registered last, FlatBuffers deserialization would reconstruct
                // CustomDropOut ops as DropOut (losing tArgs/iArgs), breaking DSP compilation.
                org.nd4j.linalg.api.ops.random.impl.DropOut.class,
                CustomDropOut.class,
                org.nd4j.linalg.api.ops.random.impl.BernoulliDistribution.class,
                org.nd4j.linalg.api.ops.random.impl.BinomialDistribution.class,
                org.nd4j.linalg.api.ops.random.impl.BinomialDistributionEx.class,
                org.nd4j.linalg.api.ops.random.impl.Choice.class,
                org.nd4j.linalg.api.ops.random.impl.DropOutInverted.class,
                org.nd4j.linalg.api.ops.random.impl.GammaDistribution.class,
                org.nd4j.linalg.api.ops.random.impl.GaussianDistribution.class,
                org.nd4j.linalg.api.ops.random.impl.Linspace.class,
                org.nd4j.linalg.api.ops.random.impl.LogNormalDistribution.class,
                org.nd4j.linalg.api.ops.random.impl.PoissonDistribution.class,
                org.nd4j.linalg.api.ops.random.impl.ProbablisticMerge.class,
                org.nd4j.linalg.api.ops.random.impl.Range.class,
                org.nd4j.linalg.api.ops.random.impl.TruncatedNormalDistribution.class,
                org.nd4j.linalg.api.ops.random.impl.UniformDistribution.class,
                org.nd4j.linalg.api.ops.util.PrintAffinity.class,
                org.nd4j.linalg.api.ops.util.PrintVariable.class,
                org.nd4j.linalg.api.ops.compat.CompatSparseToDense.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrToDense.class,
                org.nd4j.linalg.api.ops.impl.sparse.DenseToCsr.class,
                org.nd4j.linalg.api.ops.impl.sparse.DenseToCoo.class,
                org.nd4j.linalg.api.ops.impl.sparse.CooToCsr.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSpmv.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSpmm.class,
                org.nd4j.linalg.api.ops.impl.sparse.Sddmm.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSpgemm.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrAdd.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrToCsc.class,
                org.nd4j.linalg.api.ops.impl.sparse.CscToDense.class,
                org.nd4j.linalg.api.ops.impl.sparse.DenseToCsc.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrToBsr.class,
                org.nd4j.linalg.api.ops.impl.sparse.BsrToDense.class,
                org.nd4j.linalg.api.ops.impl.sparse.BsrSpmm.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSddmmSparse.class,
                org.nd4j.linalg.api.ops.impl.sparse.Spdiags.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrDiagMm.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrToDenseBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.DenseToCsrBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrToCscBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.DenseToCooBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CooToCsrBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSpmvBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSpmmBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.SddmmBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSpgemmBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrDiagMmBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrRowSoftmax.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrRowSoftmaxBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSegmentMax.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSegmentMaxBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSubgraphExtract.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSubgraphExtractBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeGather.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeGatherBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeAggregate.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrEdgeAggregateBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSpmvSemiring.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSpmmSemiring.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrAddBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.BsrSpmmBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.BsrToDenseBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CscToDenseBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrToBsrBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.DenseToCscBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.CsrSddmmSparseBp.class,
                org.nd4j.linalg.api.ops.impl.sparse.GraphDisjointUnion.class,
                org.nd4j.linalg.api.ops.impl.sparse.GraphDisjointUnionBp.class,
                org.nd4j.linalg.api.ops.compat.CompatStringSplit.class,
                org.nd4j.linalg.api.ops.custom.AdjustContrast.class,
                org.nd4j.linalg.api.ops.custom.HsvToRgb.class,
                org.nd4j.linalg.api.ops.custom.RgbToHsv.class,
                org.nd4j.linalg.api.ops.custom.RgbToYiq.class,
                org.nd4j.linalg.api.ops.custom.RgbToGrayscale.class,
                org.nd4j.linalg.api.ops.custom.YiqToRgb.class,
                org.nd4j.linalg.api.ops.custom.RgbToYuv.class,
                org.nd4j.linalg.api.ops.custom.YuvToRgb.class,
                org.nd4j.linalg.api.ops.custom.BitCast.class,
                org.nd4j.linalg.api.ops.custom.CompareAndBitpack.class,
                org.nd4j.linalg.api.ops.custom.DivideNoNan.class,
                org.nd4j.linalg.api.ops.custom.DrawBoundingBoxes.class,
                org.nd4j.linalg.api.ops.custom.FakeQuantWithMinMaxVarsPerChannel.class,
                org.nd4j.linalg.api.ops.custom.AdjustSaturation.class,
                org.nd4j.linalg.api.ops.custom.AdjustHue.class,
                org.nd4j.linalg.api.ops.custom.FusedBatchNorm.class,
                org.nd4j.linalg.api.ops.custom.BetaInc.class,
                org.nd4j.linalg.api.ops.custom.MatrixBandPart.class,
                org.nd4j.linalg.api.ops.custom.Polygamma.class,
                org.nd4j.linalg.api.ops.custom.Lgamma.class,
                org.nd4j.linalg.api.ops.custom.RandomCrop.class,
                org.nd4j.linalg.api.ops.custom.Roll.class,
                org.nd4j.linalg.api.ops.custom.ToggleBits.class,
                org.nd4j.linalg.api.ops.custom.Tri.class,
                org.nd4j.linalg.api.ops.custom.Triu.class,
                org.nd4j.linalg.api.ops.custom.TriuBp.class,
                org.nd4j.linalg.api.ops.custom.Igamma.class,
                org.nd4j.linalg.api.ops.custom.Igammac.class,
                org.nd4j.linalg.api.ops.custom.Digamma.class,
                org.nd4j.linalg.api.ops.custom.Lu.class,
                org.nd4j.linalg.api.ops.custom.TriangularSolve.class,
                org.nd4j.linalg.api.ops.custom.LinearSolve.class,
                org.nd4j.linalg.api.ops.custom.Lstsq.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Einsum.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Qr.class,
                org.nd4j.linalg.api.ops.custom.Logdet.class,
                // LLM / attention ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.FlashAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FlashAttentionBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GroupedQueryAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GroupedQueryAttentionBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.DecoderMaskedMha.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MLAAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SlidingWindowAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.WindowedAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.RelativePositionBias.class,
                // Norm ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNorm.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNormBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLU.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRmsNormSwiGLUBp.class,
                // RoPE ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.RoPE.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.RoPEBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPEBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedMRoPE.class,
                // Vision-language model ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.VisionEmbeddingMerge.class,
                // Note: PixelShuffle is registered earlier (before DepthToSpace) so DepthToSpace wins
                // in OP_NAME_MAP for "depth_to_space". Do not re-register PixelShuffle here.
                // Activation ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELU.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGELUBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SwishMulBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SiLU.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SiLUBp.class,
                // KV cache ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheUpdate.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheQuantize.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.KVCacheDequantize.class,
                // LoRA / adapter ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMulBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMulBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMulBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMulBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmulBp.class,
                // QLoRA / quantized-base adapter ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulLora.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulLoraBp.class,
                // Quantization ops
                ModelOptNvfp4Linear.class,
                ModelOptFp8Linear.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.AwqMatmul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Matmul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SmoothQuant.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedNormQuantize.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.QuantizedMatmul.class,
                // Parallel / distributed ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.ColumnParallelLinear.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.RowParallelLinear.class,
                // MoE ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.MixtureOfExperts.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeGate.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeWeightedSum.class,
                // Fused ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedBiasDropoutResidual.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedElementwiseChain.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu.class,
                // Loss ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.MeanSquare.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MeanSquareBp.class,
                // SSM ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.SelectiveScan.class,
                // Sampling ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopKSample.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopPSample.class,
                // Shape ops
                org.nd4j.linalg.api.ops.impl.shape.CreateView.class,
                // Note: OnesAs is registered earlier (before OnesLike) so OnesLike wins
                // in OP_NAME_MAP for "ones_as". Do not re-register OnesAs here.
                // Misc ops
                org.nd4j.linalg.api.ops.custom.LinearCopy.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.ApplyAlibi.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.CTCGreedyDecoder.class,
                org.nd4j.linalg.api.ops.custom.Eig.class,
                org.nd4j.linalg.api.ops.impl.transforms.floating.SqrtM.class,
                // BooleanAnd/BooleanOr/BooleanXor are not registered: they report the same op names as
                // LogicalAnd/LogicalOr/LogicalXor, and the last registration would win the name lookup.
                org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArrayRemove.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusBBp.class,
                // Transformer input padding ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.PadInput.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.PadInputBp.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.UnpadInput.class,
                // Audio ops
                org.nd4j.linalg.api.ops.impl.audio.AWeighting.class,
                org.nd4j.linalg.api.ops.impl.audio.AudioNormalize.class,
                org.nd4j.linalg.api.ops.impl.audio.AudioResample.class,
                org.nd4j.linalg.api.ops.impl.audio.ChromaFeatures.class,
                org.nd4j.linalg.api.ops.impl.audio.GriffinLim.class,
                org.nd4j.linalg.api.ops.impl.audio.MFCC.class,
                org.nd4j.linalg.api.ops.impl.audio.MelFilterbank.class,
                org.nd4j.linalg.api.ops.impl.audio.MelSpectrogram.class,
                org.nd4j.linalg.api.ops.impl.audio.PitchDetection.class,
                org.nd4j.linalg.api.ops.impl.audio.PreEmphasis.class,
                org.nd4j.linalg.api.ops.impl.audio.SpectralCentroid.class,
                org.nd4j.linalg.api.ops.impl.audio.SpectralRolloff.class,
                org.nd4j.linalg.api.ops.impl.audio.WhisperMelSpectrogramOp.class,
                org.nd4j.linalg.api.ops.impl.audio.ZeroCrossingRate.class,
                // Image ops
                org.nd4j.linalg.api.ops.impl.image.AffineGrid.class,
                org.nd4j.linalg.api.ops.impl.image.GridSample.class,
                // Adaptive pooling / deformable conv
                org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveAvgPooling2D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveAvgPooling2DBp.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveAvgPooling3D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveMaxPooling2D.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.AdaptiveMaxPooling2DBp.class,
                org.nd4j.linalg.api.ops.impl.layers.convolution.DeformableConv2D.class,
                // Additional loss ops
                org.nd4j.linalg.api.ops.impl.loss.AttentionDistillationLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.CtcLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.DistillationKLLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.FeatureDistillationLoss.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.AttentionDistillationLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.CtcLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.DistillationKLLossBp.class,
                org.nd4j.linalg.api.ops.impl.loss.bp.FeatureDistillationLossBp.class,
                // NLP inference ops
                org.nd4j.linalg.api.ops.impl.nlp.CbowInference.class,
                org.nd4j.linalg.api.ops.impl.nlp.SkipGramInference.class,
                // Reduce bp ops
                org.nd4j.linalg.api.ops.impl.reduce.TensorMmulBp.class,
                org.nd4j.linalg.api.ops.impl.reduce.custom.BatchMmulBp.class,
                // Signal / FFT ops
                org.nd4j.linalg.api.ops.impl.signal.BlackmanWindow.class,
                org.nd4j.linalg.api.ops.impl.signal.DFT.class,
                org.nd4j.linalg.api.ops.impl.signal.HammingWindow.class,
                org.nd4j.linalg.api.ops.impl.signal.HannWindow.class,
                org.nd4j.linalg.api.ops.impl.signal.STFT.class,
                // Transform custom ops
                org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1d.class,
                // Accepted-prefix capture companions (3-output variants). Without an
                // entry here the SDNB round-trip cannot resolve the op name back to a
                // class and GraphOptimizer's SameDiff.dup fails loudly.
                org.nd4j.linalg.api.ops.impl.transforms.custom.CausalConv1dWithPrefix.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaNetBlock.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRule.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GatedDeltaRuleWithPrefix.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Mamba2SSM.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.MoeSharedExperts.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.PagedAttentionForward.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.PagedKvAppend.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.PerLayerEmbedding.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SamplingPenalties.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SiluAndMul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.GeluAndMul.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Quantize.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Dequantize.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.TopKRenorm.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.TopPRenorm.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.LightningAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.CascadeAttention.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SegmentGemm.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.SquaredReLU.class,
                org.nd4j.linalg.api.ops.impl.transforms.custom.TurboQuantAttention.class,
                // Updater
                org.nd4j.linalg.api.ops.impl.updaters.AdaBeliefUpdater.class,
                // Random / dropout backprop (DropOut is already registered above before CustomDropOut)
                org.nd4j.linalg.api.ops.random.impl.DropOutBp.class
        ));

        log.debug("Created fn classes");
        // Get a list of all classes annotated with @UserDefinedOp,
        if(System.getProperties().containsKey(ND4JSystemProperties.UDF_NAME_SPACES)) {
            log.trace("In udf namespaces with scanning");
            String[] packageNames = System.getProperty(ND4JSystemProperties.UDF_NAME_SPACES).split(",");
            log.trace("Package names " + Arrays.toString(packageNames));
            ClassLoader nd4jClassloader = ND4JClassLoading.getNd4jClassloader();
            log.trace("Nd4j class loader " + nd4jClassloader);
            List<Class<?>> classModules = AnnotationDetector.scanClassPath(nd4jClassloader,packageNames)
                    .forAnnotations(UserDefinedOp.class)  // one or more annotations
                    .on(ElementType.TYPE) // optional, default ElementType.TYPE. One ore more element types
                    .collect(AnnotationDefaults.getType);
            log.trace("Class modules " + classModules);
            classModules.forEach(udf -> fnClasses.add(udf));
            log.trace("Done with scanning");
        }



        log.debug("Populating op map");
        OP_NAME_MAP = new ConcurrentHashMap<>();
        for(Class<?> c : fnClasses) {
            try {
                log.debug("Initializing {}", c.getName());
                DifferentialFunction df = (DifferentialFunction) c.newInstance();
                if(df == null)
                    continue;
                String opName = df.opName();
                if(opName != null)
                    OP_NAME_MAP.put(opName, df);

            } catch (Throwable t) {
                throw new RuntimeException(t);
            }
        }

        log.debug("Populated op map");

        // Note: Operation prototypes in OP_NAME_MAP are singleton instances
        // that persist for JVM lifetime. They are cleaned up automatically
        // when the JVM exits. Explicit cleanup is not needed.

        fieldNamesOpsIgnore = new LinkedHashSet<>() {{
            add("extraArgs");
            add("arrayInitialized");
            add("log");
            add("inputArguments");
            add("outputArguments");
            add("outputShapes");
            add("outputVariables");
            add("tArguments");
            add("iArguments");
            add("bArguments");
            add("dArguments");
            add("hash");
            add("opName");
            add("sameDiff");
            add("ownName");
            // dimensions/dimensionz are handled explicitly during FlatBuffers
            // serialization/deserialization for REDUCE and INDEXREDUCE op types.
            // Including them as generic properties causes double-restoration where
            // setPropertiesForFunction overwrites values already set by the explicit
            // INDEXREDUCE/REDUCE handler, potentially with corrupted values.
            add("dimensions");
            add("dimensionz");
        }};
        log.debug("Initialized field names ops ignore");


        fieldsForFunction = new LinkedHashMap<>();
        for(DifferentialFunction df : OP_NAME_MAP.values()) {
            if(df == null || df.opName() == null) {
                continue;
            }
            try {
                //accumulate the field names for a given function
                //this is mainly used in import
                Map<String, Field> fieldNames = new LinkedHashMap<>();
                Class<? extends DifferentialFunction> current = df.getClass();
                log.debug("Setting up fields for function processing: {}", current.getName());
                val fields = new ArrayList<Field>();
                boolean isFirst = true;

                while (current.getSuperclass() != null && !classesToIgnore.contains(current.getSuperclass())) {

                    if (df.isConfigProperties() && isFirst) {

                        String fieldName = df.configFieldName();

                        if(fieldName == null)
                            fieldName = "config";

                        Field configField = findDeclaredField(current, fieldName);
                        if (configField == null) {
                            Class<?> currentConfig = current.getSuperclass();

                            // find a config field in superclasses
                            while (currentConfig.getSuperclass() != null) {
                                configField = findDeclaredField(currentConfig, fieldName);
                                if (configField != null) {
                                    break;
                                }
                                currentConfig = currentConfig.getSuperclass();
                            }
                        }

                        if(configField == null) {
                            // No config field visible anywhere in the hierarchy (under
                            // GraalVM native image reflection metadata may omit it).
                            // The bare `continue` here used to re-enter the loop WITHOUT
                            // advancing `current` or clearing `isFirst` — an infinite
                            // loop. Advance a level and fall back to the plain
                            // declared-field scan instead.
                            current = (Class<? extends DifferentialFunction>) current.getSuperclass();
                            isFirst = false;
                            continue;
                        }

                        val configFieldClass = configField.getType();

                        for (val field : declaredFieldsCached(configFieldClass)) {
                            if (!Modifier.isStatic(field.getModifiers()) && !Modifier.isTransient(field.getModifiers()) && !fieldNamesOpsIgnore.contains(field.getName()) &&
                                    (!classFieldsToIgnore.containsKey(current) || !classFieldsToIgnore.get(current).contains(field.getName()))) {
                                fields.add(field);
                                field.setAccessible(true);
                                if (fieldNames.containsKey(field.getName())) {
                                    throw new IllegalStateException("Field with name " + field.getName() + " exists for multiple classes: "
                                            + fieldNames.get(field.getName()).getDeclaringClass().getName() + " and " + field.getDeclaringClass().getName());
                                }
                                fieldNames.put(field.getName(), field);
                            }
                        }
                    } else {
                        for (Field field : declaredFieldsCached(current)) {
                            if (!Modifier.isStatic(field.getModifiers()) && !Modifier.isTransient(field.getModifiers()) && !fieldNamesOpsIgnore.contains(field.getName()) &&
                                    (!classFieldsToIgnore.containsKey(current) || !classFieldsToIgnore.get(current).contains(field.getName()))) {
                                fields.add(field);
                                field.setAccessible(true);
                                if (fieldNames.containsKey(field.getName())) {
                                    throw new IllegalStateException("Field with name " + field.getName() + " exists for multiple classes: "
                                            + fieldNames.get(field.getName()).getDeclaringClass().getName() + " and " + field.getDeclaringClass().getName());
                                }
                                fieldNames.put(field.getName(), field);
                            }
                        }
                    }

                    // do something with current's fields
                    current = (Class<? extends DifferentialFunction>) current.getSuperclass();
                    isFirst = false;

                }

                fieldsForFunction.put(df.getClass().getName(), fieldNames);
            } catch (NoOpNameFoundException e) {
               log.debug("Skipping function  {}", df.getClass());
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        }


        val map = new HashMap<>(Nd4j.getExecutioner().getCustomOperations());
        val set = map.keySet();
        set.removeAll(OP_NAME_MAP.keySet());
        missingOps.addAll(set);
        Collections.sort(missingOps);


        //Get custom ops - map from hash to class
        Map<String,CustomOpDescriptor> descriptorMap = Nd4j.getExecutioner().getCustomOperations();
        Set<Long> multiClassHashes = new HashSet<>();
        for (Map.Entry<String, CustomOpDescriptor> e : descriptorMap.entrySet()) {
            String name = e.getKey();
            DifferentialFunction df = OP_NAME_MAP.get(name);

            if (df == null) {
                //Can be no class for 2 reasons:
                //(a) op name aliases
                //(b) libnd4j ops with no corresponding ND4J op class
                continue;
            }

            if (!CustomOp.class.isAssignableFrom(df.getClass())) {
                //Not a custom op class
                continue;
            }

            long h = e.getValue().getHash();
            if (customOpHashToClass.containsKey(h)) {
                //One op hash mapped to multiple classes
                multiClassHashes.add(h);
            }
            customOpHashToClass.put(e.getValue().getHash(), df.getClass());
        }

        for (Map.Entry<String, CustomOpDescriptor> e : descriptorMap.entrySet()) {
            long h = e.getValue().getHash();
            if (multiClassHashes.contains(h)) {
                if (!customOpHashToClasses.containsKey(h)) {
                    customOpHashToClasses.put(h, new HashMap<>());
                }
                Map<String, Class<?>> m = customOpHashToClasses.get(h);
                String name = e.getKey();
                DifferentialFunction df = OP_NAME_MAP.get(name);
                if(df == null)
                    continue;
                m.put(e.getKey(), df.getClass());
            }
        }



        try {
            if(System.getProperties().containsKey(ND4JSystemProperties.UDF_CLASSES)) {
                String[] classNames = System.getProperty(ND4JSystemProperties.UDF_CLASSES).split(",");
                for(String className : classNames) {
                    Class<?> clazz = null;
                    try {
                        clazz = Class.forName(className);
                        UserDefinedCustomOp o = (UserDefinedCustomOp) clazz.newInstance();
                        udfs.put(o.opName(),clazz);
                    } catch (Exception e) {
                        throw new RuntimeException(e);
                    }

                }
            }

            // Get a list of all classes annotated with @UserDefinedOp,
            else  if(System.getProperties().containsKey(ND4JSystemProperties.UDF_NAME_SPACES)) {
                String[] packageNames = System.getProperty(ND4JSystemProperties.UDF_NAME_SPACES).split(",");
                List<Class<?>> classModules = AnnotationDetector.scanClassPath(ND4JClassLoading.getNd4jClassloader(),packageNames)
                        .forAnnotations(UserDefinedOp.class)  // one or more annotations
                        .on(ElementType.TYPE) // optional, default ElementType.TYPE. One ore more element types
                        .collect(AnnotationDefaults.getType);
                classModules.forEach(udf ->  {
                    try {
                        UserDefinedCustomOp o = (UserDefinedCustomOp) udf.newInstance();
                        udfs.put(o.opName(),udf);
                    } catch (InstantiationException e) {
                        throw new RuntimeException(e);
                    } catch (IllegalAccessException e) {
                        throw new RuntimeException(e);
                    }
                });
            }

        } catch (IOException e) {
            throw new IllegalArgumentException("Unable to start the client", e);
        }



        INSTANCE = new DifferentialFunctionClassHolder();
        log.debug("Initialized instance");
    }

    /**
     * Get the fields for a given {@link DifferentialFunction}
     * @param function the function to get the fields for
     * @return the fields for a given function
     */
    /**
     * Declared-field access for {@link #initInstance()} that is cheap under
     * GraalVM native image: caches {@link Class#getDeclaredFields()} per class
     * (the shared op base-class hierarchy is otherwise re-decoded once per op)
     * and replaces {@code getDeclaredField(name)} + {@code NoSuchFieldException}
     * probing with a scan over the cached array — under SVM every swallowed
     * exception pays a full fillInStackTrace of the deep {@code <clinit>} stack,
     * which turned op-map initialization from seconds into minutes.
     */
    private static final Map<Class<?>, Field[]> DECLARED_FIELDS_CACHE = new ConcurrentHashMap<>();

    private static Field[] declaredFieldsCached(Class<?> clazz) {
        return DECLARED_FIELDS_CACHE.computeIfAbsent(clazz, Class::getDeclaredFields);
    }

    private static Field findDeclaredField(Class<?> clazz, String fieldName) {
        for (Field field : declaredFieldsCached(clazz)) {
            if (field.getName().equals(fieldName)) {
                return field;
            }
        }
        return null;
    }

    public Map<String,Field> getFieldsForFunction(DifferentialFunction function) {
        if(!fieldsForFunction.containsKey(function.getClass().getName())) {
            return Collections.emptyMap();
        }
        return fieldsForFunction.get(function.getClass().getName());
    }




    private DifferentialFunctionClassHolder() {

    }




    /**
     *
     * @param name
     * @return
     */
    public boolean hasName(String name) {
        return OP_NAME_MAP.containsKey(name);
    }


    public Set<String> opNames() {
        return OP_NAME_MAP.keySet();
    }

    /**
     *
     * @param name
     * @return
     */
    public static DifferentialFunction getInstance(String name) {
        getInstance();
        return OP_NAME_MAP.get(name);
    }

    public Class<?> customOpClassForHashAndName(long customOpHash, String name) {
        log.trace("Finding custom op class name");
        switch (name) {
            case CreateView.OP_NAME:
                return CreateView.class;
            case Enter.OP_NAME:
                return Enter.class;
            case Exit.OP_NAME:
                return Exit.class;
            case NextIteration.OP_NAME:
                return NextIteration.class;
            case Merge.OP_NAME:
                return Merge.class;
            case Switch.OP_NAME:
                return Switch.class;
            case LoopCond.OP_NAME:
                return LoopCond.class;
            case ExternalErrorsFunction.OP_NAME:
                return ExternalErrorsFunction.class;
            case "einsum":
                return org.nd4j.linalg.api.ops.impl.transforms.custom.Einsum.class;
            default:
                if(udfs.containsKey(name)) {
                    return udfs.get(name);
                }
                if(customOpHashToClasses.containsKey(customOpHash)) {
                    return customOpHashToClasses.get(customOpHash).get(name);
                } else if(customOpHashToClass.containsKey(customOpHash)) {
                    return customOpHashToClass.get(customOpHash);
                } else if(OP_NAME_MAP.containsKey(name)) {
                    return OP_NAME_MAP.get(name).getClass();
                } else {
                    throw new IllegalStateException("No op known for hash: " + customOpHash + " and name " + name);
                }
        }

    }

    public static synchronized DifferentialFunctionClassHolder getInstance() {
        log.trace("Returning class holder instance");
        if (INSTANCE != null) {
            return INSTANCE;
        }

        Nd4jInitialization.throwIfFailed();
        REGISTRY_INITIALIZATION.throwIfFailed();

        if (REGISTRY_INITIALIZATION.isInitializingByCurrentThread()
                || Nd4jInitialization.isInitializingByCurrentThread()) {
            throw new IllegalStateException(
                    "The ND4J operation registry was requested reentrantly during bootstrap");
        }

        // Deserialization may be the first ND4J entry point. Bootstrap only through
        // Nd4j's canonical transaction; never build a second registry after a backend
        // failure, because that masks the original cause and exposes partial maps.
        Nd4j.getExecutioner();
        Nd4jInitialization.throwIfFailed();
        REGISTRY_INITIALIZATION.throwIfFailed();

        if (INSTANCE == null) {
            throw new IllegalStateException(
                    "ND4J initialization completed without an operation registry");
        }
        return INSTANCE;
    }

    /**
     * Cleanup method to close all operation prototype instances and free their resources.
     * This should be called before leak checking to ensure scalar INDArrays created during
     * initialization are properly closed.
     *
     * This closes the scalar INDArrays held by BaseScalarOp instances.
     * These scalars are created during initInstance() and persist for the application lifetime.
     * Calling this method frees them before leak detection.
     */
    public static synchronized void cleanup() {
        if (OP_NAME_MAP == null || OP_NAME_MAP.isEmpty()) {
            log.debug("No operations to clean up");
            return;
        }

        log.info("Cleaning up {} operation prototype instances...", OP_NAME_MAP.size());
        int closedCount = 0;
        int errorCount = 0;


        log.info("Closed {} operation prototypes ({} errors)", closedCount, errorCount);
    }


}
