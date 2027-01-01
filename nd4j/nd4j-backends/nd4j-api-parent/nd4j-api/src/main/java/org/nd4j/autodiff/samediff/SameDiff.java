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

import com.google.flatbuffers.FlatBufferBuilder;
import lombok.*;
import lombok.extern.slf4j.Slf4j;
import org.apache.commons.collections4.trie.PatriciaTrie;
import org.apache.commons.io.IOUtils;
import org.apache.commons.lang3.ArrayUtils;
import org.bytedeco.javacpp.*;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.NativePlanCacheOwner;
import org.nd4j.autodiff.execution.conf.ExecutorConfiguration;
import org.nd4j.autodiff.execution.conf.OutputMode;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.listeners.*;
import org.nd4j.autodiff.listeners.impl.HistoryListener;
import org.nd4j.autodiff.listeners.records.History;
import org.nd4j.autodiff.listeners.records.LossCurve;
import org.nd4j.autodiff.samediff.api.OutAndGrad;
import org.nd4j.autodiff.samediff.array.SingleThreadArrayHolder;
import org.nd4j.autodiff.samediff.array.ThreadSafeArrayHolder;
import org.nd4j.autodiff.samediff.config.*;
import org.nd4j.autodiff.samediff.execution.DevicePlacementPlanner;
import org.nd4j.autodiff.samediff.execution.DspCompilationMode;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.UpdaterOpsAppender;
import org.nd4j.autodiff.samediff.internal.*;
import org.nd4j.autodiff.samediff.internal.memory.ArrayCacheMemoryMgr;
import org.nd4j.autodiff.samediff.internal.memory.MultiGpuWorkspaceSessionMemMgr;
import org.nd4j.autodiff.samediff.internal.memory.WorkspaceSessionMemMgr;
import org.nd4j.autodiff.samediff.ops.*;
import org.nd4j.autodiff.samediff.optimize.OptimizerSet;
import org.nd4j.autodiff.samediff.serde.FlatBuffersMapper;
import org.nd4j.autodiff.samediff.serde.OnnxExportProviders;
import org.nd4j.autodiff.samediff.serde.SDZSerializer;
import org.nd4j.autodiff.samediff.serde.SameDiffSerializer;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.primitives.AtomicBoolean;
import org.nd4j.common.primitives.Pair;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.common.util.ND4JFileUtils;
import org.nd4j.evaluation.IEvaluation;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.evaluation.classification.ROC;
import org.nd4j.graph.*;
import org.nd4j.graph.ExecutionMode;
import org.nd4j.imports.converters.DifferentialFunctionClassHolder;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceMemoryManager;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.deallocation.DeallocatorService;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.*;
import org.nd4j.linalg.api.ops.contract.KernelSpecGraphRewriter;
import org.nd4j.linalg.api.ops.custom.Invoke;
import org.nd4j.linalg.api.ops.executioner.DeviceAwareOpExecutioner;
import org.nd4j.linalg.api.ops.executioner.KernelManager;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.nativeblas.OpaqueDataBuffer;
import org.nd4j.linalg.api.ops.impl.controlflow.compat.*;
import org.nd4j.linalg.api.ops.impl.layers.ExternalErrorsFunction;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.api.ops.impl.transforms.Assert;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.GradientBackwardsMarker;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.dataset.AsyncMultiDataSetIterator;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.adapter.MultiDataSetIteratorAdapter;
import org.nd4j.linalg.dataset.adapter.SingletonMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.MultiDataSet;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.exception.DeviceOutOfMemoryException;
import org.nd4j.linalg.exception.ND4JIllegalArgumentException;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.exception.ND4UnresolvedOutputVariables;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.framework.device.DevicePinPolicy;
import org.nd4j.linalg.framework.device.DevicePinning;
import org.nd4j.linalg.framework.device.DevicePinningManager;
import org.nd4j.linalg.learning.GradientUpdater;
import org.nd4j.linalg.learning.regularization.Regularization;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.nativeblas.OpExecTraceVector;
import org.nd4j.samediff.frameworkimport.onnx.export.OnnxExportConfig;
import org.nd4j.shade.guava.primitives.Booleans;
import org.nd4j.shade.guava.primitives.Doubles;
import org.nd4j.shade.guava.primitives.Ints;
import org.nd4j.weightinit.WeightInitScheme;
import org.nd4j.weightinit.impl.NDArraySupplierInitScheme;
import org.nd4j.weightinit.impl.ZeroInitScheme;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import static org.nd4j.autodiff.util.SameDiffUtils.stackOutputs;
import static org.nd4j.imports.VariableUtils.stripVarSuffix;

import org.nd4j.context.Nd4jContext;
import org.nd4j.common.tools.PropertyParser;
import org.nd4j.common.config.ND4JClassLoading;

@Slf4j
public class SameDiff extends SDBaseOps implements AutoCloseable {
    protected static final String GRAD_FN_KEY = "grad";

    //Fields for graph structure and execution
    //Use trie to guarantee Reiteration order based on order they were added. Used in inputs() and flatbuffers serde, a trie also
    // handles prefix lookups for ops when creating new ones and we need to determine prefixes
    @Getter
    private final PatriciaTrie<Variable> variables = new PatriciaTrie<>();
    @Getter
    private final Map<String, SameDiffOp> ops = new LinkedHashMap<>();
    @Getter
    private final Map<Long, InferenceSession> sessions = new ConcurrentHashMap<>();      //Key: thread ID

    /**
     * SameDiff-level cache for compiled DynamicShapePlans. Survives InferenceSession
     * resets (resetSession()) so that repeated calls don't recompile the plan.
     * Keyed by output set hash to support different output configurations.
     */
    private final Map<Set<String>, DynamicShapePlan> dynamicShapePlanCache = new ConcurrentHashMap<>();

    /**
     * Owner of the native plan cache (C++ LRU cache keyed by placeholder-shape signature).
     * One native cache per SameDiff instance — it owns the lifetimes of all compiled plan
     * handles dispatched from it. Lazily created on first use; freed on {@link #close()}, or
     * once this graph is collected if it is never closed, and cleared on
     * {@link #clearDynamicShapePlanCache()}.
     *
     * <p>Dispatch happens via {@code NativeOps.dispatchNativePlan(cache, planBytes, ...,
     * phShapeInfoPtrs, numPh)}: given the serialized plan and current placeholder shape-infos,
     * the C++ cache returns the handle for a plan compiled against that exact shape signature
     * (compiling a new one on cache miss).</p>
     */
    private static final String MAX_CACHE_BYTES_PROPERTY = "nd4j.samediff.maxCacheBytes";
    private static final long DEFAULT_MAX_CACHE_BYTES = 512L * 1024L * 1024L;
    private static final long MIN_AUTO_CACHE_BYTES = 16L * 1024L * 1024L;
    private static final double SOFT_WATERMARK_RATIO = 0.80d;
    private static final double HIGH_WATERMARK_RATIO = 0.85d;
    private static final double AGGRESSIVE_WATERMARK_RATIO = 0.88d;
    private static final long PRESSURE_WARN_INTERVAL_NS = 5_000_000_000L;

    private final AtomicLong lastPressureWarnNanos = new AtomicLong(0L);

    /**
     * Breakdown of native memory currently attributed to this {@link SameDiff} instance and the
     * surrounding JavaCPP physical memory allocator.
     */
    @Getter
    public static final class NativeMemoryStats {
        private final long modelWeightsBytes;
        private final long sessionScratchBytes;
        private final long planAndShapeCacheBytes;
        private final long javacppPhysicalBytes;
        private final long maxPhysicalBytes;

        public NativeMemoryStats(long modelWeightsBytes,
                                 long sessionScratchBytes,
                                 long planAndShapeCacheBytes,
                                 long javacppPhysicalBytes,
                                 long maxPhysicalBytes) {
            this.modelWeightsBytes = modelWeightsBytes;
            this.sessionScratchBytes = sessionScratchBytes;
            this.planAndShapeCacheBytes = planAndShapeCacheBytes;
            this.javacppPhysicalBytes = javacppPhysicalBytes;
            this.maxPhysicalBytes = maxPhysicalBytes;
        }

        @Override
        public String toString() {
            return String.format(
                    "NativeMemoryStats{modelWeights=%.1fMB, sessionScratch=%.1fMB, planAndShapeCache=%.1fMB, "
                            + "javacppPhysical=%.1fMB, maxPhysical=%.1fMB}",
                    modelWeightsBytes / (1024.0 * 1024.0),
                    sessionScratchBytes / (1024.0 * 1024.0),
                    planAndShapeCacheBytes / (1024.0 * 1024.0),
                    javacppPhysicalBytes / (1024.0 * 1024.0),
                    maxPhysicalBytes / (1024.0 * 1024.0));
        }
    }

    /**
     * Resolve the effective native cache byte budget from {@code -Dnd4j.samediff.maxCacheBytes},
     * defaulting to {@code min(512 MiB, 25% of Pointer.maxPhysicalBytes())}.
     */
    public static long resolveEffectiveNativeCacheMaxBytes() {
        long parsed = parseByteSizeProperty(System.getProperty(MAX_CACHE_BYTES_PROPERTY));
        if (parsed > 0L) {
            return parsed;
        }
        long maxPhys = Pointer.maxPhysicalBytes();
        if (maxPhys > 0L) {
            long quarter = maxPhys / 4L;
            return Math.min(DEFAULT_MAX_CACHE_BYTES, Math.max(MIN_AUTO_CACHE_BYTES, quarter));
        }
        return DEFAULT_MAX_CACHE_BYTES;
    }

    private static long parseByteSizeProperty(String raw) {
        if (raw == null || raw.isBlank()) {
            return 0L;
        }
        String trimmed = raw.trim();
        long multiplier = 1L;
        char last = trimmed.charAt(trimmed.length() - 1);
        if (last == 'k' || last == 'K') {
            multiplier = 1024L;
            trimmed = trimmed.substring(0, trimmed.length() - 1).trim();
        } else if (last == 'm' || last == 'M') {
            multiplier = 1024L * 1024L;
            trimmed = trimmed.substring(0, trimmed.length() - 1).trim();
        } else if (last == 'g' || last == 'G') {
            multiplier = 1024L * 1024L * 1024L;
            trimmed = trimmed.substring(0, trimmed.length() - 1).trim();
        }
        try {
            long value = Long.parseLong(trimmed);
            return value > 0L ? value * multiplier : 0L;
        } catch (NumberFormatException e) {
            return 0L;
        }
    }

    private NativePlanCacheOwner nativePlanCacheOwner;

    /**
     * Owners of earlier native plan caches whose free a borrower's plan lease refused. Each
     * frees its cache once this graph, which every borrower references, has been collected;
     * until then the graph keeps them reachable.
     */
    private final List<NativePlanCacheOwner> leasedNativePlanCacheOwners = new ArrayList<>();

    /**
     * External inputs whose contents are mutated in-place between DSP executions.
     * Native plans must treat these VARIABLE inputs like mutable feeds so frozen
     * constant detection does not skip slots that depend on their values.
     */
    private final Set<String> mutableDynamicShapePlanInputs = Collections.newSetFromMap(new ConcurrentHashMap<>());

    /** Constants temporarily promoted by prepareForTraining() so gradient creation can decide which ones stay trainable. */
    private Set<String> constantsTemporarilyConvertedForTraining = Collections.emptySet();


    @Getter
    private Map<String, SameDiff> sameDiffFunctionInstances;

    @Getter
    @Setter
    private Map<String,INDArray[]> sequences = new ConcurrentHashMap<>(); //sequence items

    @Getter
    @Setter
    private ArrayHolder constantArrays = new ThreadSafeArrayHolder(true);
    @Getter
    @Setter
    private ArrayHolder variablesArrays = new ThreadSafeArrayHolder(true);
    @Getter
    @Setter
    private ArrayHolder eagerArrays = new ThreadSafeArrayHolder(true);

    private final Map<Long, Map<String, SDValue>> otherPlaceHoldersPerThread = new ConcurrentHashMap<>(); //Placeholders for each thread - if the user sets them

    private final Map<Long, Map<String, INDArray>> placeholdersPerThread = new ConcurrentHashMap<>(); //Placeholders for each thread - if the user sets them

    private final List<String> lossVariables = new ArrayList<>();

    //The loss variables the gradient function differentiates. Null when the gradient function came with the graph
    //(deserialized or copied): the loss variables are restored before it, so it differentiates the current ones
    private List<String> gradFunctionLossVariables;

    private final List<Listener> listeners = new ArrayList<>();

    private final List<NameScope> nameScopes = new ArrayList<>();  //Used as a stack


    private List<String> outputs;       //Names of the output variables, set by the user.

    //used mainly in model import
    @Getter
    @Setter
    private boolean eagerMode = false;

    @Getter
    @Setter
    private boolean enableCache = true;

    ///////////////////////////////////////
    //Graph execution mode for DSP (Dynamic Shape Plan) executor; the setter propagates to function instances
    @Getter
    private GraphExecutionMode graphExecutionMode = GraphExecutionMode.AUTO;

    // If true, DSP plan compilation is allowed during execution when missing.
    // Defaults to true: DSP is the production execution path and auto-compile is the
    // expected behavior. Set to false only when pre-compiling plans explicitly.
    @Getter @Setter
    private boolean dspAutoCompileEnabled = true;

    // If true, native DSP plan compilation is allowed during execution when missing.
    // Defaults to true: native DSP compilation is the production execution path.
    // Set to false only when pre-compiling plans explicitly.
    @Getter @Setter
    private boolean dspNativeAutoCompileEnabled = true;

    // When forcing TRITON mode, optionally degrade to AUTO if Triton is unavailable.
    @Getter @Setter
    private boolean dspFallbackToAutoIfTritonUnavailable = true;

    // Placeholder override support: allows intermediate ARRAY variables to be treated as
    // PLACEHOLDERs for DSP compilation, pruning their producing subgraphs.
    @Getter
    private final Set<String> placeholderOverrides = new LinkedHashSet<>();
    private final Map<String, VariableType> originalOverrideTypes = new LinkedHashMap<>();

    // Explicit device placement strategy for multi-device DSP execution.
    // null (default) leaves placement to DynamicShapePlan#assignDevices(), which is automatic and
    // memory-driven. A non-null strategy places the plan explicitly, and automatic placement
    // (including reassignDynamicShapePlanDevices()) then keeps those devices.
    @Getter @Setter
    private DevicePlacementPlanner.PlacementStrategy placementStrategy;

    // Custom variable-to-device mapping for CUSTOM placement strategy.
    @Getter @Setter
    private Map<String, Integer> customDevicePlacement;

    // Forces DynamicShapePlan's automatic (no-arg) device assignment to always
    // proportionally shard across every available device, bypassing the "whole plan
    // fits on one device" shortcut. Automatic placement is fit-aware by default (a
    // plan that comfortably fits one device's real free memory stays there, see
    // DynamicShapePlan#assignDevices()); some callers — chiefly multi-GPU regression
    // tests that must exercise the cross-device split/migrate/replay path on small,
    // deliberately fitting graphs — need a public, per-model way to opt back into the
    // old always-split behavior without faking a memory shortage. Default false.
    @Getter @Setter
    private boolean forceMultiGpuSharding;

    ///////////////////////////////////////
    //Fields related to training
    @Getter
    private TrainingConfig trainingConfig;                          //Configuration for training. Must be set for training/evaluation, but not for other operations
    @Getter
    private boolean initializedTraining;                            //True if training setup has been done
    @Getter
    private Map<String, GradientUpdater> updaterMap;                 //GradientUpdater instance for each trainable parameter

    ////////////////////////////////////////


    ////////////////////////////////////////

    /**
     * Op creator object for math operations
     */
    public final SDMath math = new SDMath(this);
    /**
     * Op creator object for random number generation operations
     */
    public final SDRandom random = new SDRandom(this);
    /**
     * Op creator object for general neural network operations
     */
    public final SDNN nn = new SDNN(this);
    /**
     * Op creator object for convolutional neural network operations
     */
    public final SDCNN cnn = new SDCNN(this);
    /**
     * Op creator object for recurrent neural network operations
     */
    public final SDRNN rnn = new SDRNN(this);
    /**
     * Op creator object for loss function operations
     */
    public final SDLoss loss = new SDLoss(this);
    /**
     * Op creator object for image operations
     */
    public final SDImage image = new SDImage(this);

    /**
     * Op creator object for bitwise operations
     */
    public final SDBitwise bitwise = new SDBitwise(this);

    /**
     * Op creator object for linalg operations
     */
    public final SDLinalg linalg = new SDLinalg(this);

    /**
     * Op creator object for graph neural network operations
     */
    public final SDGNN gnn = new SDGNN(this);

    /**
     * Op creator object for sparse matrix / graph operations
     */
    public final SDSparse sparse = new SDSparse(this);

    /**
     * Op creator object for graph-analysis operations (KGE scorers + graph construction / learning)
     */
    public final SDGraph graph = new SDGraph(this);

    /**
     * Op creator object for signal processing operations
     */
    public final SDSignal signal = new SDSignal(this);

    /**
     * Op creator object for audio processing operations
     */
    public final SDAudio audio = new SDAudio(this);

    /**
     * Op creator object for training/updater operations
     */
    public final SDTraining training = new SDTraining(this);

    public final static String INFERENCE_FACTORY_CLASS = "inferencefactory.class";
    /**
     * Per-instance inference factory. Defaults to the class-level default determined at class
     * initialization time (a WorkspaceInferenceFactory on CUDA backends, DefaultInferenceFactory
     * otherwise, or whatever was configured via the nd4j context properties). Making this
     * per-instance prevents enableWorkspaceMode()/disableWorkspaceMode() calls on one SameDiff
     * instance from leaking into other instances.
     */
    private InferenceFactory inferenceFactory;

    /**
     * Class-level default factory resolved once at static-init time.  Individual instances start
     * with this value and may override it via enableWorkspaceMode() / bindInferenceFactory().
     */
    private static final InferenceFactory DEFAULT_INFERENCE_FACTORY;




    /**
     * Collect a trace of executed ops.
     * This will create a samediff graph that emulates
     * the ops executed during the time that
     * {@link Nd4j#toggleTrace(boolean)}
     *  was toggled to true.
     */
    public static SameDiff collectTrace() {
        NativeOps deviceNativeOps =Nd4j.getNativeOps();
        PointerPointer opExecTraceVector = deviceNativeOps.listOpTraces();
        OpExecTraceVector opExecTraceVector1 = new OpExecTraceVector(opExecTraceVector);
        SameDiff sameDiff = create();


        boolean inCycle = false;
        for(int i = 0; i < opExecTraceVector1.capacity(); i++) {
            List<SDVariable> variables = new ArrayList<>();
            Pointer opExecTrace = opExecTraceVector1.get(i);
            String opName = deviceNativeOps.opName(opExecTrace).getString();

            PointerPointer<LongPointer> inputShapeBuffers = deviceNativeOps.inputShapeBuffers(opExecTrace);
            int numInputs = deviceNativeOps.numInputs(opExecTrace);
            inputShapeBuffers.capacity(numInputs);

            for(int j = 0; j < numInputs; j++) {
                LongPointer longPointer = inputShapeBuffers.get(LongPointer.class,j);
                long[] pointerData = new long[Shape.shapeInfoLength(longPointer.get(0))];
                longPointer.get(pointerData);
                longPointer.capacity(Shape.shapeInfoLength(pointerData[0]));
                DataBuffer dataBuffer = Nd4j.createBuffer(longPointer, longPointer.capacity(),DataType.LONG);


                SDVariable create = sameDiff.create(sameDiff.constant(
                                Nd4j.createFromArray(pointerData)),
                        Shape.dataType(pointerData));
                variables.add(create);
            }

            if(inCycle) {
                break;
            }


            LongPointer iArgsPointer = deviceNativeOps.iArgs(opExecTrace);
            List<Long> iArgs = new ArrayList<>();
            if(iArgsPointer != null)
                for(int j = 0; j < iArgsPointer.capacity(); j++) {
                    iArgs.add(iArgsPointer.get(j));
                }

            DoublePointer tArgsPointer = deviceNativeOps.tArgs(opExecTrace);
            List<Double> tArgs = new ArrayList<>();
            if(tArgsPointer != null)
                for(int j = 0; j < tArgsPointer.capacity(); j++) {
                    tArgs.add(tArgsPointer.get(j));
                }

            List<String> sArgs = new ArrayList<>();

            PointerPointer<BytePointer> stringVector = deviceNativeOps.sArgs(opExecTrace);
            if(stringVector != null)
                for(int j = 0; j < stringVector.capacity(); j++) {
                    BytePointer bytePointer = stringVector.get(BytePointer.class,j);
                    sArgs.add(bytePointer.getString());
                }

            BooleanPointer bArgsPointer = deviceNativeOps.bArgs(opExecTrace);
            List<Boolean> bArgs = new ArrayList<>();
            if(bArgsPointer != null)
                for(int j = 0; j < bArgsPointer.capacity(); j++) {
                    bArgs.add(bArgsPointer.get(j));
                }
            sameDiff.dynamic(opName,variables,iArgs,tArgs,Collections.emptyList(),bArgs,sArgs);
        }

        return sameDiff;
    }

    /**
     * Op creator object for math operations
     */
    public SDMath math() {
        return math;
    }

    /**
     * Op creator object for random number generation operations
     */
    public SDRandom random() {
        return random;
    }

    /**
     * Op creator object for general neural network operations
     */
    public SDNN nn() {
        return nn;
    }

    /**
     * Op creator object for convolutional neural network operations
     */
    public SDCNN cnn() {
        return cnn;
    }

    /**
     * Op creator object for recurrent neural network operations
     */
    public SDRNN rnn() {
        return rnn;
    }

    /**
     * Op creator object for loss function operations
     */
    public SDLoss loss() {
        return loss;
    }

    /**
     * Op creator object for image operations
     */
    public SDImage image() {
        return image;
    }

    /**
     * Op creator object for bitwise operations
     */
    public SDBitwise bitwise(){
        return bitwise;
    }

    /**
     * Op creator object for linalg operations
     */
    public SDLinalg linalg(){
        return linalg;
    }

    /**
     * Op creator object for graph neural network operations
     */
    public SDGNN gnn(){
        return gnn;
    }

    /**
     * Op creator object for sparse matrix / graph operations
     */
    public SDSparse sparse(){
        return sparse;
    }

    /**
     * Op creator object for graph-analysis operations (KGE scorers + graph construction / learning)
     */
    public SDGraph graph(){
        return graph;
    }

    /**
     * Op creator object for signal processing operations
     */
    public SDSignal signal(){
        return signal;
    }

    public SDAudio audio(){
        return audio;
    }



    // flag, shows if graph was already registered with libnd4j
    private transient AtomicBoolean wasRegistered = new AtomicBoolean(false);


    //debug mode variables
    @Getter
    private boolean debugMode;

    @Getter
    private Stack<ArgumentInterceptor> argumentInterceptors = new Stack<>();
    @Getter
    private Set<ArgumentInterceptor> pausedArgumentInterceptors = new HashSet<>();

    private Set<String> blockNames = new HashSet<>();

    @Getter
    @Setter
    boolean logExecution = true;

    @Getter
    private SameDiff parent;

    @Getter
    private SameDiff child;

    private static final ThreadLocal<Boolean> GRAPH_BUILDING_MODE = ThreadLocal.withInitial(() -> false);



    /**
     * Set graph building mode (called at start of import)
     */
    public static void setGraphBuildingMode(boolean building) {
        GRAPH_BUILDING_MODE.set(building);
    }

    /**
     * Check if currently in graph building mode
     */
    public static boolean isInGraphBuildingMode() {
        return GRAPH_BUILDING_MODE.get();
    }



    /**
     * Get the inference factory for this SameDiff instance.
     * Each instance has its own factory so that workspace mode changes are not global.
     *
     * @return the inference Factory for this instance
     */
    public InferenceFactory getInferenceFactory() {
        if (inferenceFactory == null) {
            synchronized (this) {
                if (inferenceFactory == null) {
                    // If the class-level config provided a factory, use it.
                    if (DEFAULT_INFERENCE_FACTORY != null) {
                        inferenceFactory = DEFAULT_INFERENCE_FACTORY;
                    } else {
                        // Auto-enable workspace mode for CUDA backends unless disabled via system property
                        boolean autoWorkspace = Boolean.parseBoolean(
                                System.getProperty(ND4JSystemProperties.SAMEDIFF_WORKSPACE_AUTO, "true"));
                        if (autoWorkspace && isCudaBackend()) {
                            long wsSize = Long.parseLong(
                                    System.getProperty(ND4JSystemProperties.SAMEDIFF_WORKSPACE_SIZE, "268435456"));
                            inferenceFactory = new WorkspaceInferenceFactory(wsSize);
                            log.info("SameDiff: Auto-enabled workspace mode for CUDA backend (size={}MB). " +
                                    "Disable with -D{}=false", wsSize / (1024 * 1024),
                                    ND4JSystemProperties.SAMEDIFF_WORKSPACE_AUTO);
                        } else {
                            inferenceFactory = new DefaultInferenceFactory();
                        }
                    }
                }
            }
        }
        return inferenceFactory;
    }

    /**
     * Check if the current backend is CUDA-based.
     */
    private static boolean isCudaBackend() {
        try {
            return Nd4j.getBackend().getClass().getSimpleName().contains("Cuda");
        } catch (Exception e) {
            return false;
        }
    }

    /**
     * Bind the inferenceFactory for this SameDiff instance.
     * This is an instance method — it only affects this instance, not others.
     * Sessions created by a different factory are closed first, so every thread, including
     * one that has already run inference, gets its next session from this factory.
     *
     * @param inferenceFactory the factory to use for this instance
     * @return true if the provided inferenceFactory is bound successfully
     */
    public boolean bindInferenceFactory(InferenceFactory inferenceFactory) {
        if (inferenceFactory == null) {
            return false;
        }
        if (this.inferenceFactory != inferenceFactory) {
            // A thread keeps its session for the life of this instance, so a session made by
            // the previous factory would keep serving that thread and this factory would never
            // be used there.
            closeAllSessions();
        }
        synchronized (this) {
            this.inferenceFactory = inferenceFactory;
        }
        return true;
    }

    public Set<String> variableNames() {
        return variables.keySet();
    }



    public static class DefaultInferenceFactory implements InferenceFactory {
        public InferenceSession create(SameDiff sameDiff) {
            return new InferenceSession(sameDiff);
        }
    };

    /**
     * An InferenceFactory that creates InferenceSessions backed by a workspace
     * for bump-allocated intermediate arrays. Output arrays are heap-allocated
     * and survive workspace cycling.
     */
    public static class WorkspaceInferenceFactory implements InferenceFactory {
        private final long workspaceSize;

        public WorkspaceInferenceFactory(long workspaceSize) {
            this.workspaceSize = workspaceSize;
        }

        @Override
        public InferenceSession create(SameDiff sameDiff) {
            return new InferenceSession(sameDiff,
                new WorkspaceSessionMemMgr(workspaceSize));
        }
    }

    /**
     * Enable workspace-backed memory for inference. Intermediate arrays are bump-allocated
     * from a reusable workspace, avoiding per-op malloc/free overhead. Output arrays returned
     * to the caller are heap-allocated and survive workspace cycling.
     *
     * Beneficial for autoregressive inference with repeated same-sized forward passes.
     *
     * @param workspaceBytes Initial workspace size in bytes
     */
    public void enableWorkspaceMode(long workspaceBytes) {
        bindInferenceFactory(new WorkspaceInferenceFactory(workspaceBytes));
    }

    /**
     * Disable workspace-backed memory and revert to default heap allocation for inference.
     */
    public void disableWorkspaceMode() {
        bindInferenceFactory(new DefaultInferenceFactory());
    }

    /**
     * Enable multi-GPU workspace mode. Threads are assigned to GPUs in round-robin fashion,
     * each with its own workspace for bump allocation.
     *
     * @param workspaceBytesPerGpu workspace size per GPU in bytes
     */
    public void enableMultiGpuWorkspaceMode(long workspaceBytesPerGpu) {
        int numGpus;
        try {
            numGpus = Nd4j.getAffinityManager().getNumberOfDevices();
        } catch (Exception e) {
            numGpus = 1;
        }
        final int gpuCount = numGpus;
        bindInferenceFactory(new InferenceFactory() {
            @Override
            public InferenceSession create(SameDiff sameDiff) {
                return new InferenceSession(sameDiff,
                    new MultiGpuWorkspaceSessionMemMgr(
                        workspaceBytesPerGpu, gpuCount));
            }
        });
    }

    static {
        // Resolve the class-level default factory once at class-init time.
        // Individual instances start with this value and may override it independently.
        InferenceFactory resolved = null;
        Properties props = Nd4jContext.getInstance().getConf();
        PropertyParser pp = new PropertyParser(props);
        String clazzNameInferenceFactory = pp.toString(INFERENCE_FACTORY_CLASS, "");
        if (!clazzNameInferenceFactory.isEmpty()) {
            try {
                Class<? extends InferenceFactory> inferenceClazz = ND4JClassLoading
                        .loadClassByName(clazzNameInferenceFactory);
                resolved = inferenceClazz.newInstance();
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        }
        DEFAULT_INFERENCE_FACTORY = resolved;
    }



    /**
     * Enables eager mode.
     * Eager mode means variables will be computed as soon as they are created
     * and stored in {@link #eagerArrays}
     * Note this is experimental and mainly meant
     * for internal use at the moment.
     *  Eager mode is mainly useful in the context of model import
     *  for dynamically obtaining shapes and other information for use in a model import context.
     * @return
     */
    public SameDiff enableEagerMode() {
        eagerMode = true;
        return this;
    }

    /**
     * Disables eager mode.
     * Eager mode means variables will be computed as soon as they are created
     * and stored in {@link #eagerArrays}
     * Note this is experimental and mainly meant
     * for internal use at the moment.
     *  Eager mode is mainly useful in the context of model import
     *  for dynamically obtaining shapes and other information for use in a model import context.
     * @return
     */
    public SameDiff disableEagerMode() {
        eagerMode = false;
        return this;
    }

    /**
     * Clears debugging state and disables debug mode.
     */
    public SameDiff disableDebugging() {
        debugMode = false;
        return this;
    }

    /**
     * Enables tracing of graphs automatically.
     */
    public SameDiff enableDebugMode() {
        debugMode = true;
        return this;
    }

    /**
     * Set the current SameDiff-wide {@link Listener} instances.
     *
     * Note that this will overwrite the current listener list.
     * If you want to use additional listeners for a single operation,
     * use the listener arguments in those methods (e.g. {@link #fit()} and {@link FitConfig#listeners(Listener...)}).
     *
     * @param listeners Listeners
     */
    public void setListeners(Listener... listeners) {
        this.listeners.clear();
        addListeners(listeners);
    }

    /**
     * See {@link #setListeners(Listener...)}.
     */
    public void setListeners(Collection<? extends Listener> listeners) {
        this.listeners.clear();
        addListeners(listeners);
    }


    /**
     * Add SameDiff-wide {@link Listener} instances.
     *
     * If you want to use additional listeners for a single operation,
     * use the listener arguments in those methods (e.g. {@link #fit()} and {@link FitConfig#listeners(Listener...)}).
     *
     * @param listeners Listeners
     */
    public void addListeners(Listener... listeners) {
        addListeners(Arrays.asList(listeners));
    }

    /**
     * See {@link #addListeners(Listener...)}.
     */
    public void addListeners(Collection<? extends Listener> listeners) {
        this.listeners.addAll(listeners);
    }

    /**
     * Gets the current SameDiff-wide listeners.
     */
    public List<Listener> getListeners() {
        return listeners;
    }

    /**
     * Set the array holders for variable and constant arrays<br>
     * <b>NOTE:</b> this is usually reserved for developers and internal use, and should not be needed by almost all users<br>
     * See {@link ArrayHolder} for more details
     *
     * @param variableArrayHolder Array holder for variable arrays
     * @param constantArrayHolder Array holder for constant arrays
     * @param initialize          If true: transfer any arrays from the current array holders to the new/specified ones
     */
    public void setArrayHolders(@NonNull ArrayHolder variableArrayHolder, @NonNull ArrayHolder constantArrayHolder, boolean initialize){
        if(initialize){
            variableArrayHolder.initFrom(this.variablesArrays);
            constantArrayHolder.initFrom(this.constantArrays);
        }
        this.variablesArrays = variableArrayHolder;
        this.constantArrays = constantArrayHolder;
    }

    /**
     * @return The current name scope, if any (null otherwise). See {@link #withNameScope(String)} for more details.
     */
    public String currentNameScope() {
        if (nameScopes.isEmpty())
            return null;

        return nameScopes.stream()
                .map(NameScope::getName)
                .collect(Collectors.joining("/"));
    }

    /**
     * @return The name with the current name scope (if any) appended. See {@link #withNameScope(String)}
     */
    protected String nameWithScope(String name) {
        String scope = currentNameScope();
        if (scope == null) {
            return name;
        }
        if (!name.startsWith(scope + "/"))
            return scope + "/" + name;
        else
            return name;
    }

    //Intentionally package private
    void addNameScope(NameScope nameScope) {
        nameScopes.add(nameScope);
    }

    //Intentionally package private
    void closeNameScope(NameScope nameScope) {
        //Check that the name scope is closed correctly/in order
        Preconditions.checkState(!nameScopes.isEmpty(), "Cannot close name scope: no name scopes are currently defined");
        Preconditions.checkState(nameScopes.get(nameScopes.size() - 1).equals(nameScope),
                "Cannot close name scope %s: Name scopes must be closed in order. Current name scopes: \"%s\"", nameScope, currentNameScope());

        nameScopes.remove(nameScopes.size() - 1);
    }

    /**
     * Create a name scope. Name scopes append a prefix to the names of any variables and ops created while they are open.
     * <pre>
     *  {@code
     *  SameDiff sd = SameDiff.create();
     *  SDVariable x = sd.var("x", DataType.FLOAT, 5);
     *  SDVariable y;
     *  try(NameScope ns = sd.withNameScope("myScope"){
     *      y = sd.var("y", DataType.FLOAT, 5);
     *  }
     *  SDVariable z = sd.var("z", DataType.FLOAT, 5);
     *
     *  String xName = x.name();      //RESULT: "x"
     *  String yName = y.name();      //RESULT: "myScope/y"
     *  String zName = z.name();      //RESULT: "z"
     *  }
     * </pre>
     * <p>
     * Note that name scopes can also be nested:
     * <pre>
     *  {@code
     *  SameDiff sd = SameDiff.create();
     *  SDVariable x;
     *  try(NameScope ns = sd.withNameScope("first"){
     *      try(NameScope ns2 = sd.withNameScope("second"){
     *          x = sd.var("x", DataType.FLOAT, 5);
     *      }
     *  }
     *  String xName = x.name();      //RESULT: "first/second/x"
     *  }
     * </pre>
     *
     * @param nameScope Name of the name scope to open/create
     * @return The NameScope object
     */
    public NameScope withNameScope(String nameScope) {
        NameScope ns = new NameScope(this, nameScope);
        addNameScope(ns);
        return ns;
    }


    /**
     * Gets all operations in a given name scope.
     */
    public List<SameDiffOp> getOpsInScope(NameScope scope) {
        ArrayList<SameDiffOp> ops = new ArrayList<>();
        for (SameDiffOp v : this.ops.values()) {
            if (v.getName().startsWith(scope.getName()))
                ops.add(v);
        }
        return ops;
    }

    /**
     * See {@link #getOpsInScope(NameScope)}.
     */
    public List<SameDiffOp> getOpsInScope(String scope){
        return getOpsInScope(new NameScope(this, scope));
    }

    /**
     * Gets all variables in a given name scope.
     */
    public List<SDVariable> getVariablesInScope(NameScope scope) {
        ArrayList<SDVariable> vars = new ArrayList<>();
        for (SDVariable v : variables()) {
            if (v.name().startsWith(scope.getName()))
                vars.add(v);
        }
        return vars;
    }

    /**
     * See {@link #getVariablesInScope(NameScope)}.
     */
    public List<SDVariable> getVariablesInScope(String scope){
        return getVariablesInScope(new NameScope(this, scope));
    }

    /**
     * @param sameDiff
     * @return
     */
    @SneakyThrows
    public SDVariable invokeGraphOn(SameDiff sameDiff) {
        //map the new vertices on to the old ones
        Map<Integer, Integer> thisVertexIdToNew = new HashMap<>();
        int idx = 1;
        Map<String,SDVariable> allVars = new LinkedHashMap<>();
        for (SDVariable var : variables()) {
            // A PLACEHOLDER whose name already exists in the target graph IS that
            // outer variable: subgraph inputs (ONNX If/Loop branch captures) unify
            // with the enclosing scope by name. placeHolder() would throw
            // "Another variable ... already exists" — reuse instead of recreating.
            if (var.getVariableType() == VariableType.PLACEHOLDER && sameDiff.hasVariable(var.name())) {
                SDVariable existing = sameDiff.getVariable(var.name());
                allVars.put(existing.name(), existing);
                thisVertexIdToNew.put(idx, idx);
                idx++;
                continue;
            }
            //NOTE: the var call may not always be the same name, ensure that the samediff instance is aware of both
            SDVariable clone = var.clone(this);
            SDVariable newVar = sameDiff.var(clone);
            allVars.put(newVar.name(),newVar);

            // Guard the TARGET type as well: var(clone) returns the EXISTING target
            // variable on a name collision, and subgraph bodies can share node/output
            // names with the enclosing graph (ONNX If branches duplicate top-level
            // glue names) — associating onto an ARRAY-typed activation throws.
            if (var.getVariableType() != VariableType.ARRAY
                    && newVar.getVariableType() != VariableType.ARRAY
                    && var.getArr() != null && !var.getArr().isEmpty()) {      //ARRAY type = "activations" - are overwritten anyway
                sameDiff.associateArrayWithVariable(var.getArr(), newVar);
                if(!newVar.name().equals(clone.name())) {
                    // This overload resolves clone.name() BY NAME in the target graph —
                    // on a subgraph/outer-graph name collision that resolves to the
                    // target's own variable, which may be an ARRAY-typed activation.
                    SDVariable targetByName = sameDiff.hasVariable(clone.name())
                            ? sameDiff.getVariable(clone.name()) : null;
                    if (targetByName != null && targetByName.getVariableType() != VariableType.ARRAY) {
                        sameDiff.associateArrayWithVariable(var.getArr(), clone);
                    }
                }
            }

            if(!newVar.name().equals(clone.name())) {
                allVars.put(clone.name(),clone);
            }
            thisVertexIdToNew.put(idx, idx);
            clone.setSameDiff(sameDiff);
            idx++;

        }

        Map<String,Integer> reverseMap = new HashMap<>();
        int count = 0;
        for( Variable v : variables.values()){
            reverseMap.put(v.getName(), count++);
        }

        val newFunctions = new LinkedHashMap<String, DifferentialFunction>();
        for (SameDiffOp op : ops.values()) {
            DifferentialFunction function = op.getOp();

            //Clone the op
            DifferentialFunction clone = FlatBuffersMapper.cloneViaSerialize(this, function, reverseMap);

            clone.setOwnName(function.getOwnName());
            clone.setSameDiff(sameDiff);
            // clone.outputVariables() below runs after addOutgoingFor registered this op's
            // outputs, so every op (Invoke included, see Invoke#outputVariables) returns the
            // registered variables instead of creating new ones.
            if (sameDiff.opExists(function.getOwnName()))
                sameDiff.putOpForId(function.getOwnName(), function);
            newFunctions.put(function.getOwnName(), clone);

            val argsForFunction = function.args();
            for(SDVariable arg : argsForFunction) {
                if(!sameDiff.variables.containsKey(arg.name())) {
                    SDVariable clone2 = arg.clone(this);
                    clone2.setSameDiff(sameDiff);
                    sameDiff.addVariable(clone2);
                    if (clone2.getVariableType() != VariableType.ARRAY && clone2.getArr() != null ) {      //ARRAY type = "activations" - are overwritten anyway
                        sameDiff.associateArrayWithVariable(clone2.getArr(), clone2);
                    }

                }
            }

            val outputsForFunction = function.outputVariables();
            for(SDVariable arg : outputsForFunction) {
                if(!sameDiff.variables.containsKey(arg.name())) {
                    SDVariable clone2 = arg.clone(this);
                    clone2.setSameDiff(sameDiff);
                    sameDiff.addVariable(clone2);
                    if (clone2.getVariableType() != VariableType.ARRAY && clone2.getArr() != null) {      //ARRAY type = "activations" - are overwritten anyway
                        sameDiff.associateArrayWithVariable(clone2.getArr(), clone2);
                    }

                }
            }
            //note that these have the same variable names
            sameDiff.addArgsFor(argsForFunction, clone);
            sameDiff.addOutgoingFor(outputsForFunction, function);

            String[] inputVariablesForOp = sameDiff.getInputsForOp(clone);
            for(String newVarToClone : inputVariablesForOp) {
                //this can happen with control flow/loops
                if(!sameDiff.getVariables().containsKey(newVarToClone)) {
                    SDVariable varToClone = allVars.get(newVarToClone);
                    if(varToClone == null) {
                        throw new IllegalArgumentException("Variable " + newVarToClone + " not found. Unable to clone. Please double check the relevant variables and op input/output names.");
                    }
                    SDVariable clone2 = varToClone.clone(this);
                    SDVariable newVar = sameDiff.var(clone2);
                    if (varToClone.getVariableType() != VariableType.ARRAY
                            && newVar.getVariableType() != VariableType.ARRAY
                            && varToClone.getArr() != null && !varToClone.getArr().isEmpty()) {      //ARRAY type = "activations" - are overwritten anyway
                        sameDiff.associateArrayWithVariable(varToClone.getArr(), newVar);
                    }

                }
            }

            Arrays.stream(clone.args()).forEach(arg -> arg.setSameDiff(sameDiff));
            Arrays.stream(clone.outputVariables()).forEach(output -> output.setSameDiff(sameDiff));

            clone.configureWithSameDiff(sameDiff);


        }

        //returns the last op for executions' output.
        DifferentialFunction[] ops = sameDiff.ops();
        return sameDiff.getOutputVariablesForOp(ops[ops.length - 1])[0];
    }


    /**
     * Returns true if the given function id exists
     *
     * @param id the function id to test for
     * @return true if the function id exists, false otherwise
     */
    public boolean opExists(String id) {
        return ops.containsKey(id);
    }

    /**
     * Get the differential function (if any) that this variable is the output for
     *
     * @param variableName Name of the variable
     * @return The differential function that this variable is an output of, or null if it is not the output of a function
     */
    public DifferentialFunction getVariableOutputOp(String variableName) {
        if(!variables.containsKey(variableName))
            return null;
        if (variables.get(variableName).getOutputOfOp() == null || ops.get(stripVarSuffix(variables.get(variableName).getOutputOfOp())) == null)
            return null;
        return ops.get(stripVarSuffix(variables.get(variableName).getOutputOfOp())).getOp();
    }

    /**
     * Get the function by its {@link DifferentialFunction#ownName}, as returned by
     * {@code DifferentialFunction.getOwnName()}.
     *
     * @param id the id of the function
     * @return the function for the given id if it exists
     */
    public DifferentialFunction getOpById(@NonNull String id) {
        if (!ops.containsKey(id)) {
            throw new ND4JIllegalStateException("No function with id " + id + " found!");
        }
        return ops.get(id).getOp();
    }


    /**
     * Put the function for the given id
     *
     * @param id       the id of the function
     * @param function the function
     */
    public void putOpForId(String id, DifferentialFunction function) {
        if (ops.containsKey(id) && ops.get(id).getOp() == null) {
            throw new ND4JIllegalStateException("Function by id already exists!");
        }

        if (!ops.containsKey(id)) {
            ops.put(id, SameDiffOp.builder().name(id).op(function).build());
        }
    }




    /**
     * Returns the name(s) of the inputs for the given function
     *
     * @param function the function to get the inputs for
     * @return the input ids for a given function
     */
    public String[] getInputsForOp(@NonNull DifferentialFunction function) {
        if (!ops.containsKey(function.getOwnName()))
            throw new ND4JIllegalStateException("Unknown function instance id found: \"" + function.getOwnName() + "\"");
        List<String> inputs = ops.get(function.getOwnName()).getInputsToOp();
        return inputs == null ? null : inputs.toArray(new String[inputs.size()]);
    }

    /**
     * Returns the name(s) of the outputs for the given function
     *
     * @param function the function to get the outputs for
     * @return the outputs ids for a given function
     */
    public String[] getOutputsForOp(DifferentialFunction function) {
        if (!ops.containsKey(function.getOwnName()))
            throw new ND4JIllegalStateException("Illegal function instance id found " + function.getOwnName());
        List<String> outputs = ops.get(function.getOwnName()).getOutputsOfOp();
        return outputs == null ? null : outputs.toArray(new String[outputs.size()]);
    }


    /**
     * Get the output variable(s) for the specified differential function
     *
     * @param function the function reference to get the output variable(s) for
     * @return the output variables for the given function
     */
    public SDVariable[] getOutputVariablesForOp(DifferentialFunction function) {
        val inputs = getOutputsForOp(function);
        if (inputs == null) {
            throw new ND4JIllegalStateException("No inputs found for function " + function);
        }

        val vars = new SDVariable[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            vars[i] = getVariable(inputs[i]);
        }

        return vars;
    }


    /**
     * Get the input variable(s) for the specified differential function
     *
     * @param function the function reference to get the input variable(s) for
     * @return the input variables for the given function
     */
    public SDVariable[] getInputVariablesForOp(DifferentialFunction function) {
        val inputs = getInputsForOp(function);
        if (inputs == null) {
            log.warn("No inputs found for function " + function);
            return new SDVariable[0];
        }

        val vars = new SDVariable[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            vars[i] = getVariable(inputs[i]);
            if (vars[i] == null) {
                throw new ND4JIllegalStateException("Function " + function.getOwnName() +  " of type " + function.opName() +   " had  null variable at index " + i);
            }
        }

        return vars;
    }


    /**
     * Set the stored {@link INDArray} for a variable.  Only works if the variable is of type
     * {@link VariableType#CONSTANT}, {@link VariableType#PLACEHOLDER}, or {@link VariableType#VARIABLE}.
     */
    public void setArrayForVariable(@NonNull String varName, @NonNull INDArray arr) {
        Preconditions.checkState(variables.containsKey(varName), "No variable with name \"%s\" exists", varName);

        SDVariable v = getVariable(varName);
        if (v.isConstant()) {
            arr = Nd4j.getDeallocatorService().registerPendingConstant(arr);
            try {
                if (arr.data() != null) {
                    arr.data().setConstant(true);
                }
                if (arr.shapeInfoDataBuffer() != null) {
                    arr.shapeInfoDataBuffer().setConstant(true);
                }
                arr.setCloseable(false);
                constantArrays.setArray(varName, arr);
            } finally {
                Nd4j.getDeallocatorService().releasePendingConstant(arr);
            }
        } else if (v.getVariableType() == VariableType.VARIABLE) {
            variablesArrays.setArray(varName, arr);
        } else if (v.isPlaceHolder()) {
            long tid = Thread.currentThread().getId();
            if (!placeholdersPerThread.containsKey(tid)) {
                placeholdersPerThread.put(tid, new HashMap<String, INDArray>());
            }
            placeholdersPerThread.get(tid).put(varName, arr);
        } else {
            throw new UnsupportedOperationException("Cannot set variable of type " + v.getVariableType() + " using this method");
        }
    }


    /**
     * Returns true if the given vertex id and {@link INDArray} already exist.
     *
     * @param varName the vertex id
     * @return true if a vertex with the given INDArray exists, and it has an INDArray associated with it
     */
    public boolean arrayAlreadyExistsForVarName(String varName) {
        SDVariable var = getVariable(varName);
        if(var == null) {
            return false;
        }
        switch (var.getVariableType()) {
            case SEQUENCE:
                return sequences.containsKey(varName);
            case VARIABLE:
                return variablesArrays.hasArray(varName);
            case ARRAY:
                long tid = Thread.currentThread().getId();
                return sessions.containsKey(tid) && sessions.get(tid).contains(varName, InferenceSession.OUTER_FRAME, 0, null);
            case CONSTANT:
                return constantArrays.hasArray(varName);
            case PLACEHOLDER:
                return placeholdersPerThread.containsKey(Thread.currentThread().getId()) &&
                        placeholdersPerThread.get(Thread.currentThread().getId()).containsKey(varName);
            default:
                throw new RuntimeException("Unknown variable type: " + var.getVariableType());
        }
    }


    /**
     * Sets an array for the given variable name in the
     * eager session.
     * @param varName the variable name to set for
     */
    public void setEagerArrForVarName(@NonNull String varName,INDArray arr) {
        Preconditions.checkNotNull(arr,"Unable to set null array for varname " + varName);
        if(!isEagerMode()) {
            throw new IllegalStateException("Unable to set eager arrays when not in eager mode. Please use enableEagerMode() to use eager arrays");
        }


        eagerArrays.setArray(varName,arr);
    }

    /**
     * Note this is a special getter for the eager holder.
     * Eager mode is meant to mainly be used in only very special cases right now.
     * Normal array retrieval should be done by {@link #getArrForVarName}
     * @param varName
     * @return
     */
    public INDArray getEagerArrForVarName(@NonNull String varName) {
        if(!isEagerMode()) {
            throw new IllegalStateException("Unable to obtain eager arrays when not in eager mode. Please use enableEagerMode() to use eager arrays");
        }
        Preconditions.checkState(variables.containsKey(varName), "No variable found with name \"%s\"", varName);
        return eagerArrays.getArray(varName);
    }

    /**
     * Get an {@link INDArray} for a given vertex id, or null if none exists
     *
     * @param varName Variable name to get the array for
     * @return Array, or null if none exists
     */
    /**
     * Return all currently resident copies of {@code varName} without triggering
     * {@code DeviceLocalNDArray} lazy cross-device replication.
     */
    public List<INDArray> peekAllArrsForVarName(@NonNull String varName) {
        if (!variables.containsKey(varName)) {
            return Collections.emptyList();
        }
        SDVariable v = variables.get(varName).getVariable();
        switch (v.getVariableType()) {
            case VARIABLE:
                return variablesArrays.peekAllCopies(varName);
            case CONSTANT:
                if (!constantArrays.hasArray(varName)) {
                    return Collections.emptyList();
                }
                return constantArrays.peekAllCopies(varName);
            default:
                INDArray arr = getArrForVarName(varName);
                return arr == null ? Collections.emptyList() : Collections.singletonList(arr);
        }
    }

    /**
     * Return a resident array for {@code varName} without triggering {@code DeviceLocalNDArray}
     * lazy cross-device replication. Prefers an already-resident copy on the calling thread's
     * device if one exists; otherwise returns an existing copy on its owning device.
     */
    public INDArray peekArrForVarName(@NonNull String varName) {
        List<INDArray> copies = peekAllArrsForVarName(varName);
        if (copies.isEmpty()) {
            return null;
        }
        if (copies.size() == 1) {
            return copies.get(0);
        }
        int currentDev = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        for (INDArray copy : copies) {
            if (copy != null && !copy.wasClosed()) {
                Integer copyDev = Nd4j.getAffinityManager().getDeviceForArray(copy);
                if (copyDev != null && copyDev == currentDev) {
                    return copy;
                }
            }
        }
        return copies.get(0);
    }

    public INDArray getArrForVarName(@NonNull String varName) {
        //note sometimes when we clone a variable to create it we may call this method.
        //there fore just returning null is easier here
        if(!variables.containsKey(varName))
            return null;
        SDVariable v = variables.get(varName).getVariable();
        switch (v.getVariableType()) {
            case VARIABLE:
                return variablesArrays.getArray(varName);
            case CONSTANT:
                if (!constantArrays.hasArray(varName))
                    return null;
                return constantArrays.getArray(varName);
            case ARRAY:
                //Only stored in inference session...
                InferenceSession s = sessions.get(Thread.currentThread().getId());
                if (s == null)
                    return null;
                SDValue value = s.get(varName, InferenceSession.OUTER_FRAME, 0, null, false);
                if(value != null)
                    return value.getTensorValue();
                return null;
            case PLACEHOLDER:
                long tid = Thread.currentThread().getId();
                if (placeholdersPerThread.get(tid) == null || !placeholdersPerThread.get(tid).containsKey(varName))
                    return null;
                return placeholdersPerThread.get(tid).get(varName);
            case SEQUENCE:
                return null;
            default:
                throw new RuntimeException("Unknown variable type: " + v.getVariableType());
        }
    }

    /**
     * Associate the array with the given variable.
     *
     * @param arr      the array to get the variable for
     * @param variable the name of the variable to associate the array with
     */
    public void associateArrayWithVariable(INDArray arr, @NonNull String variable) {
        Preconditions.checkState(variables.containsKey(variable), "Cannot associate array with variable \"%s\": " +
                "variable \"%s\" does not exist in this SameDiff instance", variable, variable);
        associateArrayWithVariable(arr, this.getVariable(variable));
    }

    /**
     * Associate the array with the given variable.
     *
     * @param arr      the array to get the variable for
     * @param variable the variable to associate the array with
     */
    public void associateArrayWithVariable(INDArray arr, SDVariable variable) {
        if (variable == null) {
            throw new ND4JIllegalArgumentException("Variable must not be null!");
        }
        if (arr == null) {
            throw new ND4JIllegalArgumentException("Array must not be null");
        }

        if (variable.dataType() != arr.dataType())
            arr = arr.castTo(variable.dataType());

        Preconditions.checkState(variable.dataType() == arr.dataType(), "Variable \"%s\" has datatype %s: cannot associate array with type %s with this variable",
                variable.name(), variable.dataType(), arr.dataType());

        // No inference session is created here: none of the cases below uses one, and a session
        // made now would pin this thread to the current factory before bindInferenceFactory()
        // runs. Inference creates the session when it first runs on a thread.
        if (arr.isAttached()) {
            arr = arr.detach();
        }

        switch (variable.getVariableType()) {
            case VARIABLE:
                // associateArrayWithVariable is a rebind API. DeviceLocalNDArray.update()
                // preserves the old same-shape buffer for assign-style updates; remove first
                // so callers can safely release the previously associated INDArray.
                variablesArrays.removeArray(variable.name());
                // If the exact same INDArray instance is already stored for a different variable,
                // dup it to prevent shared-buffer aliasing. Shared buffers corrupt numerical
                // gradient checks: perturbing one variable inadvertently perturbs the other.
                outerAliasCheck:
                for (String s : variablesArrays.arrayNames()) {
                    for (INDArray existing : variablesArrays.peekAllCopies(s)) {
                        if (existing == arr) {
                            arr = arr.dup();
                            break outerAliasCheck;
                        }
                    }
                }
                variablesArrays.setArray(variable.name(), arr);
                break;
            case CONSTANT:
                arr = Nd4j.getDeallocatorService().registerPendingConstant(arr);
                try {
                    if (arr.data() != null) {
                        arr.data().setConstant(true);
                    }
                    if (arr.shapeInfoDataBuffer() != null) {
                        arr.shapeInfoDataBuffer().setConstant(true);
                    }
                    arr.setCloseable(false);
                } finally {
                    Nd4j.getDeallocatorService().releasePendingConstant(arr);
                }
                constantArrays.setArray(variable.name(), arr);
                break;
            case ARRAY:
                throw new UnsupportedOperationException("Cannot associate array with SDVariable of type ARRAY - arrays for" +
                        " this type of variable is calculated ");
            case PLACEHOLDER:
                //Validate placeholder shapes:
                long[] phShape = variable.placeholderShape();
                Preconditions.checkState(phShape == null || Shape.shapeMatchesPlaceholder(phShape, arr.shape()),
                        "Invalid array shape: cannot associate an array with shape %ndShape with a placeholder of shape %s:" +
                                "shape is wrong rank or does not match on one or more dimensions", arr, phShape);


                long tid = Thread.currentThread().getId();
                if (!placeholdersPerThread.containsKey(tid)) {
                    placeholdersPerThread.put(tid, new HashMap<>());
                }
                placeholdersPerThread.get(tid).put(variable.name(), arr);
                break;
            default:
                throw new IllegalStateException("Unknown variable type: " + variable.getVariableType());
        }

        //putOrUpdateShapeForVarName(variable.name(), arr.shape(), true);

        //Also update nested SameDiff instances (such as gradient function)
        if (sameDiffFunctionInstances != null && sameDiffFunctionInstances.size() > 0) {
            for (Map.Entry<String, SameDiff> e : sameDiffFunctionInstances.entrySet()) {
                SameDiff sd = e.getValue();
                SDVariable v = sd.getVariable(variable.name());
                // Same-name variables in sub-functions may be ARRAY-typed activations
                // (e.g. If-branch sub-graphs sharing names with the outer scope) —
                // those are calculated, never associated.
                if (v != null && v.getVariableType() != VariableType.ARRAY) {
                    sd.associateArrayWithVariable(arr, v);
                }
            }
        }
    }

    /**
     * Update the constant or variable type SDVariable with the values from the specified
     * array. Note that unlike {@link #associateArrayWithVariable(INDArray, String)} this method will take the
     * values from the argument array and assign it to the current array.
     * The actual array (INDArray object) will not be stored or otherwise used within the SameDiff instance.
     * @param arr      Array values to set
     * @param variable Variable to update the array of. Must be CONSTANT or VARIBLE type SDVariable
     */
    public void assignArray(@NonNull INDArray arr, @NonNull SDVariable variable){
        Preconditions.checkState(variable.getVariableType() == VariableType.VARIABLE || variable.getVariableType() == VariableType.CONSTANT,
                "assignArray method can only be used with VARIBLE or CONSTANT type SDVariables, variable \"%s\" has type %s", variable.name(), variable.getVariableType());

        //DeviceLocal doesn't work with views
        if(arr.isView())
            arr = arr.dup();

        if(variable.getVariableType() == VariableType.VARIABLE ){
            variablesArrays.setArray(variable.name(), arr);
        } else {
            arr = Nd4j.getDeallocatorService().registerPendingConstant(arr);
            try {
                if (arr.data() != null) {
                    arr.data().setConstant(true);
                }
                if (arr.shapeInfoDataBuffer() != null) {
                    arr.shapeInfoDataBuffer().setConstant(true);
                }
                arr.setCloseable(false);
            } finally {
                Nd4j.getDeallocatorService().releasePendingConstant(arr);
            }
            constantArrays.setArray(variable.name(), arr);
        }
    }


    /**
     * Associate a {@link SameDiff} namespace as a sub function.
     *
     * @param name      the opName of the function
     * @param nameSpace the namespace
     */
    public void putSubFunction(String name, SameDiff nameSpace) {
        if (sameDiffFunctionInstances.containsKey(name) && sameDiffFunctionInstances.get(name) != nameSpace) {
            throw new ND4JIllegalStateException("Unable to replace samediff namespace. Please choose another opName");
        }

        sameDiffFunctionInstances.put(name, nameSpace);
    }


    /**
     * Return a copy of the internal variable map
     *
     * @return Map of variables by name
     */
    public Map<String, SDVariable> variableMap() {
        Map<String, SDVariable> ret = new LinkedHashMap<>();
        for (Variable v : variables.values()) {
            ret.put(v.getName(), v.getVariable());
        }
        return ret;
    }

    /**
     * The set of defined SameDiff function names. SameDiff function instances should not be confused
     * with DifferentialFunction ops; an example of a SameDiff function instance is the gradient "grad" function
     *
     * @return Set of defined SameDiff function instance names
     */
    public Collection<String> definedFunctionNames() {
        return this.sameDiffFunctionInstances.keySet();
    }

    private SameDiff() {
        super(null);
        super.sd = this;
        sameDiffFunctionInstances = new LinkedHashMap<>();
    }


    /**
     * Attempts to insert the {@link DifferentialFunction} reference in to this {@link SameDiff} instance.
     * If the given array field with the given index already exists, it will do a reference check to ensure that the 2
     * array fields are the same. If not, an exception is thrown.<br>
     * If the instances are the same (by semantics, not reference) then it will just return the original instance.
     * This is to ensure that instances that are created are unique and reference checked.
     *
     * @param function the array field to attempt to create
     * @return Original instance
     */
    public <X extends SDVariable> X setupFunction(X function) {
        Preconditions.checkNotNull(function, "Passed in function must not be null!");
        if (function instanceof SDVariable) {
            if (function.getSameDiff() != this) {
                function.setSameDiff(this);
            }
            return function;
        }
        return function;
    }


    /**
     * Adds outgoing arguments to the graph for the specified DifferentialFunction
     * Also checks for input arguments and updates the graph adding an appropriate edge when the full graph is declared.
     *
     * @param variables Variables - arguments for the specified differential function
     * @param function  Differential function
     */
    public void addOutgoingFor(SDVariable[] variables, DifferentialFunction function) {
        String[] varNames = new String[variables.length];
        for (int i = 0; i < varNames.length; i++) {
            varNames[i] = variables[i].name();
        }

        addOutgoingFor(varNames, function);
    }


    /**
     * Adds outgoing arguments to the graph for the specified DifferentialFunction
     * Also checks for input arguments and updates the graph adding an appropriate edge when the full graph is declared.
     *
     * @param varNames Name of the variables that are outputs of the specified differential function
     * @param function Differential function
     */
    public void addOutgoingFor(String[] varNames, DifferentialFunction function) {

        if (function.getOwnName() == null)
            throw new ND4JIllegalStateException("Instance id can not be null. Function not initialized properly");


        if (ops.get(function.getOwnName()).getOutputsOfOp() != null && !ops.get(function.getOwnName()).getOutputsOfOp().isEmpty()) {
            // Op-side outputs already listed (e.g. cloned SameDiffOp during graph
            // composition) — but the VARIABLE-side reverse links may not exist in
            // THIS graph yet. Returning without setting them leaves producer-less
            // variables that execution can never fill (served stale from init).
            // Setting them is idempotent.
            for (String varName : ops.get(function.getOwnName()).getOutputsOfOp()) {
                Variable v = variables.get(varName);
                if (v != null && v.getOutputOfOp() == null) {
                    v.setOutputOfOp(function.getOwnName());
                }
            }
            log.warn("Outgoing arguments already declared for " + function);
            return;
        }

        if (varNames == null)
            throw new ND4JIllegalStateException("Var names can not be null!");


        for (int i = 0; i < varNames.length; i++) {
            if (varNames[i] == null)
                throw new ND4JIllegalStateException("Variable name elements can not be null!");
        }

        ops.get(function.getOwnName()).setOutputsOfOp(Arrays.asList(varNames));

        Arrays.stream(varNames).forEach(resultName -> variables.get(resultName).setOutputOfOp(function.getOwnName()));
    }

    /**
     * Add a new argument interceptor to the interceptor stack
     * <p>
     * For internal use only.
     * <p>
     * When a op is added with arguments, most recent argument interceptor is called on it.
     * If ops are added in that interceptor, the next most recent will be called on their args, and so on.
     *
     * @param interceptor the argument interceptor to add
     */
    public void addArgumentInterceptor(@NonNull ArgumentInterceptor interceptor) {
        argumentInterceptors.push(interceptor);
    }

    private boolean isArgumentInterceptorPaused(@NonNull ArgumentInterceptor interceptor) {
        return pausedArgumentInterceptors.contains(interceptor);
    }

    private ArgumentInterceptor getArgumentInterceptorToUse() {

        if (argumentInterceptors.isEmpty())
            return null;

        ArgumentInterceptor use = argumentInterceptors.peek();
        int i = 1;
        while (isArgumentInterceptorPaused(use)) {
            if (argumentInterceptors.size() - i < 0)
                return null;

            use = argumentInterceptors.elementAt(argumentInterceptors.size() - i);
            i++;
        }

        return use;
    }

    /**
     * Remote the top (most recently added) argument interceptor
     * <p>
     * For internal use only.
     */
    public void removeArgumentInterceptor() {
        if (!argumentInterceptors.isEmpty())
            argumentInterceptors.pop();
    }

    /**
     * Pause the top (most recently added) argument interceptor
     * <p>
     * For internal use only.
     */
    public void pauseArgumentInterceptor() {
        pausedArgumentInterceptors.add(argumentInterceptors.peek());
    }

    /**
     * Pause the given argument interceptor
     * <p>
     * For internal use only.
     *
     * @param interceptor the argument interceptor to pause
     */
    public void pauseArgumentInterceptor(@NonNull ArgumentInterceptor interceptor) {
        pausedArgumentInterceptors.add(interceptor);
    }

    /**
     * Unpause the top (most recently added) argument interceptor
     * <p>
     * For internal use only.
     */
    public void unpauseArgumentInterceptor() {
        pausedArgumentInterceptors.remove(argumentInterceptors.peek());
    }

    /**
     * Unpause the top given argument interceptor
     * <p>
     * For internal use only.
     *
     * @param interceptor the argument interceptor to unpause
     */
    public void unpauseArgumentInterceptor(@NonNull ArgumentInterceptor interceptor) {
        pausedArgumentInterceptors.remove(interceptor);
    }

    /**
     * Adds incoming arguments for the specified differential function to the graph
     *
     * @param variables Name of the variables that are arguments (inputs) to the specified function
     * @param function  Function
     */
    public void addArgsFor(String[] variables, DifferentialFunction function) {

        ArgumentInterceptor interceptor = getArgumentInterceptorToUse();

        if (interceptor != null) {
            pauseArgumentInterceptor(interceptor);
            for (int i = 0; i < variables.length; i++) {
                if(this.variables.containsKey(variables[i]))
                    variables[i] = interceptor.intercept(getVariable(variables[i])).name();
            }
            unpauseArgumentInterceptor(interceptor);
        }

        if (function.getOwnName() == null)
            throw new ND4JIllegalStateException("Instance id can not be null. Function not initialized properly");

        //Add function if it doesn't exist
        //TODO could "not existing" be a bug sometimes?
        if (!ops.containsKey(function.getOwnName())) {
            ops.put(function.getOwnName(), SameDiffOp.builder().name(function.getOwnName()).op(function).build());
        }

        //Update variable 'inputs to op' accounting for repeated inputs (like y = x+x)
        ops.get(function.getOwnName()).setInputsToOp(Arrays.asList(variables));     //Duplicate variables OK/required here

        for (String variableName : variables) {
            if(this.variables.containsKey(variableName)) {
                List<String> funcs = this.variables.get(variableName).getInputsForOp();
                if (funcs == null) {
                    funcs = new ArrayList<>();
                    this.variables.get(variableName).setInputsForOp(funcs);
                }
                if (!funcs.contains(function.getOwnName()))  //Avoid duplicates for function names.
                    funcs.add(function.getOwnName());
            }

        }
    }

    /**
     * Adds incoming arguments for the specified differential function to the graph
     *
     * @param variables variables that are arguments (inputs) to the specified function
     * @param function  Function
     */
    public void addArgsFor(SDVariable[] variables, DifferentialFunction function) {

        String[] varNames = new String[variables.length];
        for (int i = 0; i < varNames.length; i++) {
            if (variables[i] == null)
                throw new ND4JIllegalStateException("Found null variable at index " + i);
            varNames[i] = variables[i].name();
        }
        addArgsFor(varNames, function);
    }

    /**
     * Adds incoming arguments for the specified differential function to the graph
     *
     * @param variables variables that are arguments (inputs) to the specified function
     * @param function  Function
     */
    public void addArgsFor(List<SDVariable> variables, DifferentialFunction function) {

        String[] varNames = new String[variables.size()];
        for (int i = 0; i < varNames.length; i++) {
            if (variables.get(i) == null)
                throw new ND4JIllegalStateException("Found null variable at index " + i);
            varNames[i] = variables.get(i).name();
        }
        addArgsFor(varNames, function);
    }


    /**
     * Atomically replace every data input for an existing function while keeping the forward and reverse
     * graph metadata consistent. Repeated inputs are preserved in the function input list, while each
     * variable records the function consumer only once.
     *
     * <p>This is the graph-rewrite counterpart to {@link #replaceArgFor(int, SDVariable, DifferentialFunction)}.
     * Callers that need to change an op's arity must use this method instead of mutating
     * the {@link SameDiffOp#inputsToOp} list returned by {@code getInputsToOp()} directly.</p>
     *
     * @param function existing function whose complete input list will be replaced
     * @param newArgs new ordered input variables
     */
    public void replaceArgsFor(@NonNull DifferentialFunction function, @NonNull SDVariable... newArgs) {
        String opName = function.getOwnName();
        Preconditions.checkState(opName != null, "Cannot replace inputs for an unnamed function");

        SameDiffOp op = ops.get(opName);
        Preconditions.checkState(op != null && op.getOp() == function,
                "Function %s is not registered in this SameDiff instance", opName);

        List<String> newNames = new ArrayList<>(newArgs.length);
        for (int i = 0; i < newArgs.length; i++) {
            SDVariable variable = newArgs[i];
            Preconditions.checkNotNull(variable, "Found null replacement input at index %s for function %s", i, opName);
            Variable metadata = variables.get(variable.name());
            Preconditions.checkState(metadata != null && metadata.getVariable() == variable,
                    "Replacement input %s at index %s does not belong to this SameDiff instance",
                    variable.name(), i);
            newNames.add(variable.name());
        }

        List<String> oldNames = op.getInputsToOp() == null
                ? Collections.emptyList() : new ArrayList<>(op.getInputsToOp());
        Set<String> retainedNames = new HashSet<>(newNames);

        // Commit only after the complete replacement has been validated.
        op.setInputsToOp(newNames);

        for (String oldName : new HashSet<>(oldNames)) {
            if (retainedNames.contains(oldName)) {
                continue;
            }
            Variable metadata = variables.get(oldName);
            if (metadata != null && metadata.getInputsForOp() != null) {
                metadata.getInputsForOp().remove(opName);
            }
        }

        for (String newName : retainedNames) {
            Variable metadata = variables.get(newName);
            List<String> consumers = metadata.getInputsForOp();
            if (consumers == null) {
                consumers = new ArrayList<>();
                metadata.setInputsForOp(consumers);
            }
            if (!consumers.contains(opName)) {
                consumers.add(opName);
            }
        }
        invalidateAllPlanCaches();
    }


    /**
     * Replaces the argument at i with newArg for function
     * Does not use (or remove) ArgumentInterceptor stuff
     */
    public void replaceArgFor(int i, @NonNull SDVariable newArg, @NonNull DifferentialFunction function) {

        Preconditions.checkArgument(i < function.args().length, "Index out of range: function " +
                function.getOwnName() + " only has " + function.args().length + " args but you are trying" +
                "to replace the argument at " + i);

        String oldName = function.arg(i).name();
        String newName = newArg.name();

        List<String> oldArgs = ops.get(function.getOwnName()).getInputsToOp();
        oldArgs = new ArrayList<>(oldArgs);
        oldArgs.set(i, newName);
        ops.get(function.getOwnName()).setInputsToOp(oldArgs);

        List<String> funcs = this.variables.get(newName).getInputsForOp();

        if (funcs == null) {
            funcs = new ArrayList<>();
            this.variables.get(newName).setInputsForOp(funcs);
        }
        if (!funcs.contains(function.getOwnName()))  //Avoid duplicates for function names.
            funcs.add(function.getOwnName());

        List<String> oldFuncs = this.variables.get(oldName).getInputsForOp();
        if (oldFuncs != null) {
            if (!ArrayUtils.contains(function.argNames(), oldName))
                oldFuncs.remove(function.getOwnName());
        }

    }


    /**
     * Returns true if this function already has defined arguments
     *
     * @param function the function to check
     * @return true if the function has args, false otherwise
     */
    public boolean hasArgs(DifferentialFunction function) {
        List<String> vertexIdArgs = ops.get(function.getOwnName()).getInputsToOp();
        return vertexIdArgs != null && vertexIdArgs.size() > 0;
    }

    /**
     * Clear the placeholder arrays from the SameDiff instance
     *
     * @param allThreads If true: clear the placeholders for all threads. False: clear only for current thread
     */
    public void clearPlaceholders(boolean allThreads) {
        if (allThreads) {
            this.placeholdersPerThread.clear();
        } else {
            long tid = Thread.currentThread().getId();
            this.placeholdersPerThread.remove(tid);
        }
        for (SameDiff sd : this.sameDiffFunctionInstances.values()) {
            sd.clearPlaceholders(allThreads);
        }
    }

    /**
     * Clear the input arrays to each op.
     * This is usually not required, under normal SameDiff use
     */
    public void clearOpInputs() {
        for (SameDiffOp op : ops.values()) {
            if (op.getOp() instanceof Op) {
                Op o = ((Op) op.getOp());
                o.setX(null);
                if (o.y() != null) {
                    o.setY(null);
                }
            } else if (op.getOp() instanceof DynamicCustomOp) {
                DynamicCustomOp o = (DynamicCustomOp) op.getOp();
                o.setInputArguments((INDArray[]) null);
            }
        }
        for (SameDiff sd : this.sameDiffFunctionInstances.values()) {
            sd.clearOpInputs();
        }
    }

    /**
     * Remove a single VARIABLE-type array by name.
     *
     * <p>Use this to clear stale KV cache variable arrays between generations
     * without disturbing model weight variables.</p>
     *
     * @param varName the variable name to remove
     */
    public void removeVariableArray(String varName) {
        if (varName != null && variablesArrays.hasArray(varName)) {
            variablesArrays.removeArray(varName);
        }
    }

    /**
     * Remove all VARIABLE-type arrays whose data buffer has been released or deallocated.
     *
     * <p>After a session reset, intermediate arrays referenced by variable-type SDVariables
     * may have their native data buffers freed while the Java INDArray wrapper survives.
     * This method removes exactly those stale references, preventing use-after-free when
     * subgraph ops (e.g., attn_mask_reformat/Shape) read from these variables.</p>
     *
     * <p>Live model weight arrays (layernorm, attention, etc.) are preserved because their
     * data buffers remain valid (non-null pointer, not closed).</p>
     */
    public void removeReleasedVariableArrays() {
        for (String name : new ArrayList<>(variablesArrays.arrayNames())) {
            INDArray arr = variablesArrays.getArray(name);
            if (arr == null) continue;
            boolean stale = arr.wasClosed();
            if (!stale && arr.data() != null) {
                stale = arr.data().wasClosed() || arr.data().pointer() == null || arr.data().pointer().isNull();
            }
            if (stale) {
                variablesArrays.removeArray(name);
            }
        }
        for (SameDiff sd : this.sameDiffFunctionInstances.values()) {
            sd.removeReleasedVariableArrays();
        }
    }

    /**
     * Get an array of differential functions that have been defined for this SameDiff instance
     *
     * @return Array of differential functions
     */
    public DifferentialFunction[] ops() {
        List<DifferentialFunction> out = new ArrayList<>(ops.size());
        for (SameDiffOp op : ops.values()) {
            out.add(op.getOp());
        }
        return out.toArray(new DifferentialFunction[out.size()]);
    }


    @Override
    public int hashCode() {
        int result = super.hashCode();
        result = 31 * result + (variables != null ? variables.hashCode() : 0);
        return result;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass())
            return false;

        SameDiff sameDiff = (SameDiff) o;

        boolean eqVars = variables.equals(sameDiff.variables);
        boolean eqOps = ops.equals(sameDiff.ops);
        return eqVars && eqOps;
    }

    /**
     * Create a new (empty) SameDiff instance without any functions or variables
     *
     * @return New SameDiff instance
     */
    public static SameDiff create() {
        return new SameDiff();
    }

    /**
     * Clone/duplicate the SameDiff instance, including arrays etc. The returned SameDiff instance should have no
     * shared state with the original instance
     *
     * @return The cloned SameDiff instance
     */
    public SameDiff dup() {
        // Fast zero-disk-I/O in-memory clone for standard graphs (no sub-functions, sequences, or updater state):
        // uses SameDiffSerializer's metadata FlatBuffer round-trip in RAM (preserving all properties, outputs,
        // control deps, multi-output op wiring, and gradient links without /tmp disk I/O or 2GB FB payload limits),
        // then duplicates weight/variable arrays directly in memory.
        if ((sameDiffFunctionInstances == null || sameDiffFunctionInstances.isEmpty())
                && sequences.isEmpty()
                && (updaterMap == null || updaterMap.isEmpty())) {
            try {
                SameDiff copy = SameDiffSerializer.dupInMemory(this);
                if (!this.placeholderOverrides.isEmpty()) {
                    for (String po : this.placeholderOverrides) {
                        if (copy.hasVariable(po)) {
                            copy.placeholderOverrides.add(po);
                        }
                    }
                }
                if (this.eagerMode) {
                    copy.eagerMode = true;
                    try (MemoryWorkspace ws = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
                        for (String eagerName : this.eagerArrays.arrayNames()) {
                            INDArray ea = this.eagerArrays.getArray(eagerName);
                            if (ea != null) {
                                copy.eagerArrays.setArray(eagerName, ea.dup(ea.ordering()));
                            }
                        }
                    }
                }
                copyDspExecutionPolicyTo(copy);
                // Propagate the inference factory so clones respect workspace mode set on the original.
                copy.bindInferenceFactory(this.getInferenceFactory());
                return copy;
            } catch (IOException e) {
                throw new RuntimeException("Failed to clone SameDiff in memory", e);
            }
        }

        // Fallback for graphs with sub-functions, sequences, or updater state:
        // Use SDNB serializer which shards large arrays to avoid the FlatBuffers 2GB limit.
        // Raw asFlatBuffers() embeds all weight arrays inline into a single ByteBuffer,
        // which exceeds Integer.MAX_VALUE for models with >2GB of parameters (e.g. LLMs in FP32).
        File tempFile = null;
        try {
            tempFile = File.createTempFile("samediff_dup_", ".sdnb");
            SameDiffSerializer.save(this, tempFile, true, Collections.emptyMap());
            SameDiff copy = SameDiffSerializer.load(tempFile, true);
            copyDspExecutionPolicyTo(copy);
            // Propagate the inference factory so clones respect workspace mode set on the original.
            copy.bindInferenceFactory(this.getInferenceFactory());
            return copy;
        } catch (IOException e) {
            throw new RuntimeException("Failed to clone SameDiff via SDNB round-trip", e);
        } finally {
            if (tempFile != null) {
                // Clean up the base file and any shard files
                File parentDir = tempFile.getParentFile();
                String baseName = tempFile.getName();
                int dotIdx = baseName.lastIndexOf('.');
                if (dotIdx > 0) baseName = baseName.substring(0, dotIdx);
                String prefix = baseName + ".shard";
                File[] shardFiles = parentDir.listFiles((dir, name) -> name.startsWith(prefix) && name.endsWith(".sdnb"));
                if (shardFiles != null) {
                    for (File shard : shardFiles) {
                        shard.delete();
                    }
                }
                tempFile.delete();
            }
        }
    }


    /**
     * Count the number of elements in all arrays, according to {@link SDVariable#getShape()}
     *
     * @return Number of array elements for all variables
     */
    public long numElements() {
        long ret = 0;
        for (SDVariable variable : variables()) {
            long[] shape = variable.getShape();
            if (shape != null) {
                ret += ArrayUtil.prod(shape);
            }
        }
        return ret;
    }

    /**
     * Returns the inputs (placeholders) for the SameDiff graph
     *
     * @return the inputs for this graph
     */
    public List<String> inputs() {
        List<String> out = new ArrayList<>();
        for (String s : variables.keySet()) {
            if (isPlaceHolder(s))
                out.add(s);
        }
        return out;
    }

    /**
     * Returns ALL external inputs — variables that the graph reads but does not produce.
     * This includes PLACEHOLDERs, CONSTANTs, VARIABLEs, and ARRAY-type variables that
     * have no producing op (graph inputs that aren't typed as PLACEHOLDER).
     *
     * This matches what the DSP compiler discovers as external inputs. Use this instead
     * of {@link #inputs()} when building input maps for DSP execution.
     */
    public List<String> externalInputs() {
        List<String> out = new ArrayList<>();
        for (Map.Entry<String, Variable> entry : variables.entrySet()) {
            String name = entry.getKey();
            SDVariable var = entry.getValue().getVariable();
            if (var == null) continue;
            VariableType vt = var.getVariableType();
            if (vt == VariableType.PLACEHOLDER || vt == VariableType.CONSTANT || vt == VariableType.VARIABLE) {
                out.add(name);
            } else if (vt == VariableType.ARRAY) {
                // ARRAY variables with no producing op are implicit external inputs
                Variable v = entry.getValue();
                if (v.getOutputOfOp() == null || v.getOutputOfOp().isEmpty()) {
                    out.add(name);
                }
            }
        }
        return out;
    }

    /**
     * Outputs are the names of the predictions of the network.
     * Note that the outputs must be set using {@link #setOutputs(List)} first
     *
     * @return The outputs of the SameDiff instance, or null if no outputs have been set
     */
    public List<String> outputs() {
        if(outputs == null) {
            outputs = new ArrayList<>();
        }
        return this.outputs;
    }

    /**
     * See {@link #setOutputs(List)}
     */
    public void setOutputs(String... outputs){
        setOutputs(outputs == null ? null : Arrays.asList(outputs));
    }


    /**
     * Set the outputs of the SameDiff instance.
     * Outputs are the names of the variables that are the predictions of the neural network.
     * Note that this is merely a convenience, and does not impact execution at all. Outputs can be retrieved (after
     * setting here) using {@link #outputs()}
     * @param outputs Outputs to set. Must be valid variable names in this SameDiff instance
     */
    public void setOutputs(List<String> outputs) {
        if(outputs != null){
            for(String s : outputs){
                Preconditions.checkArgument(variables.containsKey(s), "Cannot set variable \"%s\" as an output: SameDiff instance does not contain a variable with this name", s);
            }
        }
        this.outputs = outputs;
    }

    /**
     * The list of all variables in the graph
     *
     * @return All variables in the graph
     */
    public List<SDVariable> variables() {
        return new ArrayList<>(variableMap().values());
    }


    /**
     * Get the names of variables (if any) that have been marked as loss variables to be minimized.<br>
     * Variables can be marked as loss variables in a few different ways:<br>
     * (a) Losses are automatically added when creating loss functions via {@link #sd }<br>
     * (b) Via {@link #setLossVariables(String...)}, @link #addLossVariable(String)} or {@link SDVariable#markAsLoss()}<br>
     */
    public List<String> getLossVariables() {
        return Collections.unmodifiableList(this.lossVariables);
    }



    /**
     * Registers a user defined op in the graph.
     * For more information, see {@link UserDefinedCustomOp}
     * @param userDefinedCustomOp the op to register
     * @return  the op's output variables
     */
    public SDVariable[] doUdf(UserDefinedCustomOp userDefinedCustomOp) {
        userDefinedCustomOp.configureWithSameDiff(this);
        userDefinedCustomOp.setSameDiff(this);
        return userDefinedCustomOp.outputVariables();
    }


    /**
     * Clear/remove any existing loss variables, and set the loss variables to the specified variable names.<br>
     * See {@link #addLossVariable(String)} for more details
     *
     * @param lossVariableNames Names of variables to be loss function variables
     */
    public void setLossVariables(@NonNull Collection<String> lossVariableNames) {
        this.setLossVariables(lossVariableNames.toArray(new String[lossVariableNames.size()]));
    }


    /**
     * Clear/remove any existing loss variables, and set the loss variables to the specified variable names.<br>
     * See {@link #addLossVariable(String)} for more details
     *
     * @param lossVariableNames Names of variables to be loss function variables
     */
    public void setLossVariables(@NonNull String... lossVariableNames) {
        List<String> before = new ArrayList<>(lossVariables);
        try {
            this.lossVariables.clear();
            for (String s : lossVariableNames) {
                checkAndAddLossVariable(s);
            }
        } finally {
            lossVariablesChanged(before);
        }
    }



    /**
     * See {@link #setLossVariables(String...)}
     */
    public void setLossVariables(@NonNull SDVariable... lossVariables) {
        String[] varNames = new String[lossVariables.length];
        for (int i = 0; i < lossVariables.length; i++)
            varNames[i] = lossVariables[i].name();

        setLossVariables(varNames);
    }

    /**
     * Mark the specified variable as a loss function variable. This means that this variable will be minimized via backprop during training.<br>
     * This will add the variable as a loss to any others - i.e., if multiple variables are marked as losses, their values will be summed
     * to give the total network loss.<br>
     * Note that only floating point (Float16/32/64) variables may be marked as a loss.<br>
     * Note also that only ARRAY type SDVariables can be marked as losses to be minimized. That is, we cannot mark the value
     * of a constant, variable or placeholder to be minimized as doing so would not make sense.<br>
     * A gradient function created before for other loss variables is rebuilt on its next use.
     */
    public void addLossVariable(@NonNull String variableName) {
        List<String> before = new ArrayList<>(lossVariables);
        checkAndAddLossVariable(variableName);
        lossVariablesChanged(before);
    }

    /**
     * The gradient function differentiates the loss variables it was built for: once the set of loss variables differs,
     * drop it, so training and gradient calculation build it again for the current ones.
     */
    private void lossVariablesChanged(List<String> before) {
        if (!hasGradientFunction())
            return;
        List<String> builtFor = gradFunctionLossVariables != null ? gradFunctionLossVariables : before;
        if (!new HashSet<>(builtFor).equals(new HashSet<>(lossVariables)))
            invalidateGradFunction();
    }

    private void checkAndAddLossVariable(String variableName) {
        Preconditions.checkState(hasVariable(variableName), "No variable with name \"%s\" exists", variableName);
        SDVariable v = getVariable(variableName);
        Preconditions.checkState(v.dataType().isFPType(), "Only floating point type variables can be marked as losses to be minimized." +
                " SDVariable \"%s\" has datatype %s", variableName, v.dataType());
        Preconditions.checkState(v.getVariableType() == VariableType.ARRAY, "Only ARRAY type SDVariables can be marked as losses to be minimized." +
                " SDVariable \"%s\" has variable type %s", variableName, v.getVariableType());
        if (!lossVariables.contains(variableName)) {
            lossVariables.add(variableName);
        }
    }

    /**
     * See {@link #addLossVariable(String)}
     */
    public void addLossVariable(@NonNull SDVariable variable) {
        addLossVariable(variable.name());
    }

    /**
     * Set the training configuration ({@link TrainingConfig}) for the SameDiff instance.
     * A TrainingConfig must be set before the SameDiff instance can be trained via the fit methods
     *
     * @param trainingConfig Training configuration
     */
    public void setTrainingConfig(TrainingConfig trainingConfig) {
        this.trainingConfig = trainingConfig;
    }

    /**
     * Get a kernel configuration object for this SameDiff instance.
     * <p>
     * The kernel configuration allows fine-grained control over which backend implementations
     * (CPU, CUDA, oneDNN, cuDNN, MPS, etc.) are used for each operation.
     * </p>
     *
     * <p><b>Example Usage:</b></p>
     * <pre>{@code
     * SameDiff sd = SameDiff.create();
     *
     * // Configure kernels for this model
     * sd.kernelConfiguration()
     *     .preferCuda()                              // Use CUDA when available
     *     .forConvolutions().useCudnn()              // Use cuDNN for convolutions
     *     .forLinearAlgebra().useOneDnn()            // Use oneDNN for matmul
     *     .apply();
     *
     * // Or use presets
     * sd.kernelConfiguration()
     *     .usePreset(KernelConfiguration.Preset.GPU_OPTIMIZED)
     *     .apply();
     *
     * // Query available kernels
     * String summary = sd.kernelConfiguration().getSummary();
     * }</pre>
     *
     * @return a KernelConfiguration object for configuring backend kernels
     */
    public KernelConfiguration kernelConfiguration() {
        return new KernelConfiguration(this);
    }

    /**
     * Get the global kernel manager instance.
     * <p>
     * The kernel manager provides lower-level control over kernel selection
     * and allows querying available kernels for all operations.
     * </p>
     *
     * @return the global KernelManager instance
     */
    public static KernelManager getKernelManager() {
        return KernelManager.getInstance();
    }

    /**
     * Fit the SameDiff instance based on a single DataSet (i.e., a single minibatch for one iteration).<br>
     * This method can only be used for singe input, single output SameDiff instances as DataSet only supports a
     * single input and a single output.<br>
     * Note that a {@link TrainingConfig} must be set via {@link #setTrainingConfig(TrainingConfig)} before training can
     * be performed.
     *
     * @param dataSet   The DataSet (single minibatch) to peform training on
     * @param listeners Additional listeners to use during this operation
     * @return a {@link History} object containing the history information for this training operation
     * (evaluations specified in the {@link TrainingConfig}, loss values, and timing information).
     */
    public History fit(@NonNull DataSet dataSet, @NonNull Listener... listeners) {
        //input arrays maybe used elsewhere, ensure they aren't closed
        dataSet.setCloseable(false);
        return fit(new SingletonMultiDataSetIterator(dataSet.toMultiDataSet()), 1, false,
                null, 1, listeners);
    }

    /**
     * Fit the SameDiff instance based on a single MultiDataSet (i.e., a single minibatch for one iteration).<br>
     * Note that a {@link TrainingConfig} must be set via {@link #setTrainingConfig(TrainingConfig)} before training can
     * be performed.
     *
     * @param dataSet   The MultiDataSet (single minibatch) to peform training on
     * @param listeners Additional listeners to use during this operation
     * @return a {@link History} object containing the history information for this training operation
     * (evaluations specified in the {@link TrainingConfig}, loss values, and timing information).
     */
    public History fit(@NonNull MultiDataSet dataSet, @NonNull Listener... listeners) {
        //input arrays maybe used elsewhere, ensure they aren't closed
        dataSet.setCloseable(false);
        return fit(new SingletonMultiDataSetIterator(dataSet), 1, false,
                null, 1, listeners);
    }

    /**
     * Fit the SameDiff instance on a single in-memory minibatch supplied as a placeholder
     * {@code name -> array} map. This is the training counterpart of
     * {@link #output(Map, String...)}: the map must contain an array for every feature and
     * label placeholder named in the {@link TrainingConfig}'s {@code dataSetFeatureMapping}
     * and {@code dataSetLabelMapping}. The map is converted to a {@link MultiDataSet} (feature
     * and label arrays ordered per those mappings) and a single training iteration is run.
     * <br>
     * A {@link TrainingConfig} must be set via {@link #setTrainingConfig(TrainingConfig)} before
     * training can be performed.
     *
     * @param placeholders name -&gt; array map holding every feature and label placeholder for one minibatch
     * @param listeners    additional listeners to use during this operation
     * @return a {@link History} object containing the history information for this training iteration
     */
    public History fit(@NonNull Map<String, INDArray> placeholders, @NonNull Listener... listeners) {
        Preconditions.checkState(trainingConfig != null,
                "A TrainingConfig must be set via setTrainingConfig(...) before calling fit(Map<String,INDArray>)");
        List<String> featureMapping = trainingConfig.getDataSetFeatureMapping();
        Preconditions.checkState(featureMapping != null && !featureMapping.isEmpty(),
                "TrainingConfig.dataSetFeatureMapping must be set to map placeholder names to MultiDataSet feature arrays");
        INDArray[] features = new INDArray[featureMapping.size()];
        for (int i = 0; i < featureMapping.size(); i++) {
            String name = featureMapping.get(i);
            features[i] = placeholders.get(name);
            Preconditions.checkState(features[i] != null,
                    "Feature placeholder \"%s\" (from dataSetFeatureMapping) is missing from the supplied map", name);
        }
        List<String> labelMapping = trainingConfig.getDataSetLabelMapping();
        INDArray[] labels;
        if (labelMapping != null && !labelMapping.isEmpty()) {
            labels = new INDArray[labelMapping.size()];
            for (int i = 0; i < labelMapping.size(); i++) {
                String name = labelMapping.get(i);
                labels[i] = placeholders.get(name);
                Preconditions.checkState(labels[i] != null,
                        "Label placeholder \"%s\" (from dataSetLabelMapping) is missing from the supplied map", name);
            }
        } else {
            labels = new INDArray[0];
        }
        // Construct the impl MultiDataSet directly: the simple name "MultiDataSet" resolves to the
        // org.nd4j.linalg.dataset.api.MultiDataSet interface imported by this class.
        return fit(new org.nd4j.linalg.dataset.MultiDataSet(features, labels), listeners);
    }

    /**
     * Fit the SameDiff instance based on DataSetIterator for the specified number of epochs.<br>
     * This method can only be used for singe input, single output SameDiff instances as DataSet only supports a
     * single input and a single output.<br>
     * Note that a {@link TrainingConfig} must be set via {@link #setTrainingConfig(TrainingConfig)} before training can
     * be performed.
     * <p>
     * A special case of {@link #fit()}.
     *
     * @param iter                The iterator to train the SameDiff instance with
     * @param numEpochs           The number of epochs for training. Must be &gt; 0
     * @param validationIter      The DataSetIterator to use for validation (null to skip validation)
     * @param validationFrequency The frequency with which to run validation.  1 is every epoch, 2 is every other, etc.
     * @param listeners           Additional listeners to use during this operation
     * @return a {@link History} object containing the history information for this training operation
     * (evaluations specified in the {@link TrainingConfig}, loss values, and timing information).
     */
    public History fit(@NonNull DataSetIterator iter, int numEpochs, DataSetIterator validationIter, int validationFrequency, @NonNull Listener... listeners) {
        return fit().train(iter, numEpochs).validate(validationIter, validationFrequency).listeners(listeners).exec();
    }

    /**
     * See {@link #fit(DataSetIterator, int, DataSetIterator, int, Listener...)}, does not preform validation.
     * <p>
     * A special case of {@link #fit()}.
     *
     * @param iter      The iterator to train the SameDiff instance with
     * @param numEpochs The number of epochs for training. Must be &gt; 0
     * @param listeners Additional listeners to use during this operation
     * @return a {@link History} object containing the history information for this training operation
     * (evaluations specified in the {@link TrainingConfig}, loss values, and timing information).
     */
    public History fit(@NonNull DataSetIterator iter, int numEpochs, @NonNull Listener... listeners) {
        return fit().train(iter, numEpochs).listeners(listeners).exec();
    }

    /**
     * Fit the SameDiff instance based on MultiDataSetIterator for the specified number of epochs.<br>
     * This method can both singe input, single output and multi-input, multi-output SameDiff instances<br>
     * Note that a {@link TrainingConfig} must be set via {@link #setTrainingConfig(TrainingConfig)} before training can
     * be performed.
     * <p>
     * A special case of {@link #fit()}.
     *
     * @param iter                The iterator to train the SameDiff instance with
     * @param numEpochs           The number of epochs for training. Must be &gt; 0
     * @param validationIter      The MultiDataSetIterator to use for validation (null to skip validation)
     * @param validationFrequency The frequency with which to run validation.  1 is every epoch, 2 is every other, etc.
     * @param listeners           Additional listeners to use during this operation
     * @return a {@link History} object containing the history information for this training operation
     * (evaluations specified in the {@link TrainingConfig}, loss values, and timing information).
     */
    public History fit(@NonNull MultiDataSetIterator iter, int numEpochs, MultiDataSetIterator validationIter, int validationFrequency, @NonNull Listener... listeners) {
        return fit(iter, numEpochs, true, validationIter, validationFrequency, listeners);
    }

    /**
     * See {@link #fit(MultiDataSetIterator, int, MultiDataSetIterator, int, Listener...)}, does not preform validation.
     * <p>
     * A special case of {@link #fit()}.
     *
     * @param iter      The iterator to train the SameDiff instance with
     * @param numEpochs The number of epochs for training. Must be &gt; 0
     * @param listeners Additional listeners to use during this operation
     * @return a {@link History} object containing the history information for this training operation
     * (evaluations specified in the {@link TrainingConfig}, loss values, and timing information).
     */
    public History fit(@NonNull MultiDataSetIterator iter, int numEpochs, @NonNull Listener... listeners) {
        return fit().train(iter, numEpochs).listeners(listeners).exec();
    }

    /**
     * Set up for a fit operation using {@link FitConfig}.
     * <p>
     * Supports the setting of training data ({@link MultiDataSetIterator} or {@link DataSetIterator}), number of epochs,
     * validation data ({@link MultiDataSetIterator} or {@link DataSetIterator}), validation frequency, and additional listeners.
     * <br><br>
     * Example: train on data for 5 epochs, validating on valData every 2nd epoch
     * <pre>
     *     {@code
     *     SameDiff sd = ...;
     *     MultiDataSet data = ...;
     *     MultiDataSet valData = ...;
     *
     *     History hist = sd.fit()
     *         .train(data, 5)
     *         .validate(valData, 2)
     *         .exec();
     *     }
     * </pre>
     */
    public FitConfig fit() {
        return new FitConfig(this);
    }

    //Synchronized for thread safety
    protected synchronized History fit(@NonNull MultiDataSetIterator iter, int numEpochs, boolean incrementEpochCount,
                                       MultiDataSetIterator validationData, int validationFrequency, @NonNull Listener... listeners) {
        boolean async = iter.asyncSupported();

        boolean validationAsync = false;
        if (validationData != null)
            validationAsync = validationData.asyncSupported();

        if (async) {
            iter = new AsyncMultiDataSetIterator(iter, 3, true);
        }

        if (validationAsync) {
            validationData = new AsyncMultiDataSetIterator(validationData, 3, true);
        }

        try {
            return fitHelper(iter, numEpochs, incrementEpochCount, validationData, validationFrequency, Arrays.asList(listeners));
        } finally {
            if (async) {
                ((AsyncMultiDataSetIterator) iter).shutdown();
            }
            if (validationAsync) {
                ((AsyncMultiDataSetIterator) validationData).shutdown();
            }
        }
    }

    //fitHelper should only be called from fit method above
    protected synchronized History fitHelper(@NonNull MultiDataSetIterator iter, int numEpochs, boolean incrementEpochCount,
                                             MultiDataSetIterator validationData, int validationFrequency, @NonNull List<Listener> listeners) {
        Preconditions.checkNotNull(iter, "Iterator must not be null");
        Preconditions.checkState(numEpochs > 0, "Number of training epochs must be a positive number. Got: %s", numEpochs);
        Preconditions.checkState(trainingConfig != null, "No training configuration has been set. A training configuration must " +
                "be set before training. Use setTrainingConfig(TrainingConfig)");
        Preconditions.checkState(numEpochs == 1 || iter.resetSupported(), "Cannot train for multiple epochs on an iterator that" +
                " does not support resetting");

        HistoryListener history = new HistoryListener(trainingConfig);

        List<Listener> activeListeners = new ArrayList<>();

        activeListeners.add(history);

        for (Listener l : this.listeners)
            if (l.isActive(Operation.TRAINING))
                activeListeners.add(l);

        for (Listener l : listeners)
            if (l.isActive(Operation.TRAINING))
                activeListeners.add(l);

        validateListenerActivations(activeListeners, Operation.TRAINING);
        validateListenerActivations(activeListeners, Operation.TRAINING_VALIDATION);

        if (!iter.hasNext() && iter.resetSupported())
            iter.reset();

        boolean performedValidation = false;

        int trainThreadNum = 0;
        long jThreadId = Thread.currentThread().getId();
        boolean hasListeners = !activeListeners.isEmpty();
        At at = At.builder()
                .epoch(trainingConfig.getEpochCount())
                .iteration(trainingConfig.getIterationCount())
                .trainingThreadNum(trainThreadNum)
                .javaThreadNum(jThreadId)
                .operation(Operation.TRAINING)
                .build();

        LossCurve lossCurve = null;


        Set<String> requiredVars = new HashSet<>();
        for (Listener l : activeListeners) {
            ListenerVariables lv = l.requiredVariables(this);
            if(lv != null) {
                Set<String> s = lv.trainingVariables();
                if(s != null) {
                    requiredVars.addAll(s);
                }
            }
        }

        List<Listener> listenersWitHistory = new ArrayList<>(listeners);
        for(Listener l : this.listeners){
            if(!listenersWitHistory.contains(l))
                listenersWitHistory.add(l);
        }

        listenersWitHistory.add(history);


        SameDiff gradInstance = getFunction(GRAD_FN_KEY);
        if(gradInstance == null) {
            createGradFunction();
            gradInstance = getFunction(GRAD_FN_KEY);
        }


        // TrainingSession is intentionally detached from the normal per-thread sessions map
        // so its DSP state remains available for post-fit diagnostics and can be reused across
        // consecutive fit() calls (e.g. outer validation / LR-schedule loops calling fit(iter, 1))
        // without destroying and recompiling the native DSP plan on every call. Close and replace
        // only when the gradient function instance has changed (e.g. after invalidateGradFunction).
        TrainingSession ts;
        if (this.lastTrainingSession != null && this.lastTrainingSession.getSessionSameDiff() == gradInstance) {
            ts = this.lastTrainingSession;
        } else {
            closeLastTrainingSession();
            ts = new TrainingSession(gradInstance);
            this.lastTrainingSession = ts;
        }
        gradInstance.setTrainingConfig(this.trainingConfig);     //In case any listeners want to use it

        for(Listener l : activeListeners) {
            l.operationStart(gradInstance, Operation.TRAINING);
        }

        Set<String> paramsToTrain = new LinkedHashSet<>();
        for(Variable v : variables.values()) {
            if(v.getVariable().getVariableType() == VariableType.VARIABLE) {
                paramsToTrain.add(v.getName());
            }
        }
        // Mark trained parameters mutable on this graph (and recursively on gradInstance) so
        // post-fit output() calls never reuse constant-folded weight subgraphs from pre-fit DSP plans.
        markDynamicShapePlanInputsMutable(paramsToTrain);

        Loss lastLoss = null;
        for (int i = 0; i < numEpochs; i++) {
            if (incrementEpochCount && hasListeners) {
                at.setEpoch(trainingConfig.getEpochCount());
                for (Listener l : activeListeners) {
                    l.epochStart(this, at);
                }
            }
            long epochStartTime = System.currentTimeMillis();

            double[] lossSums = null;
            List<String> lossNames = null;
            int lossCount = 0;

            while (iter.hasNext()) {
                long dataStart = hasListeners ? System.currentTimeMillis() : 0;
                MultiDataSet ds = iter.next();

                long dataEnd = hasListeners ? System.currentTimeMillis() : 0;
                if (!performedValidation) {
                    Preconditions.checkState(trainingConfig.getDataSetFeatureMapping().size() == ds.numFeatureArrays(),
                            "The number of dataset feature mapping variables set in the training configuration (%s) must match" +
                                    " the number of dataset feature arrays (%s)", trainingConfig.getDataSetFeatureMapping().size(), ds.numFeatureArrays());
                    List<String> labelMapping = trainingConfig.getDataSetLabelMapping();
                    int lblSize = labelMapping == null ? 0 : labelMapping.size();
                    Preconditions.checkState(lblSize == ds.numLabelsArrays(),
                            "The number of dataset label mapping variables set in the training configuration (%s) must match" +
                                    " the number of dataset label arrays (%s)", lblSize, ds.numLabelsArrays());

                    performedValidation = true;
                }

                if (hasListeners) {
                    at.setIteration(trainingConfig.getIterationCount());
                    for (Listener l : activeListeners) {
                        l.iterationStart(this, at, ds, (dataEnd - dataStart));
                    }
                }

                //Create placeholder variable map
                Map<String, INDArray> placeholders = toPlaceholderMap(ds);

                Preconditions.checkState(placeholders.size() > 0, "No placeholder variables were set for training");

                //Call TrainingSession to perform training. initializeTraining() is
                //self-guarding: full setup on first call, and on later calls it tops up
                //updater state for trainable variables added since initialization
                //(e.g. PEFT adapters injected into an already-trained model).
                initializeTraining();

                lastLoss = ts.trainingIteration(
                        trainingConfig,
                        placeholders,
                        paramsToTrain,
                        updaterMap,
                        ds,
                        getLossVariables(),
                        listenersWitHistory,
                        at);


                if (lossSums == null) {
                    lossSums = lastLoss.getLosses().clone();
                } else {
                    for (int j = 0; j < lossSums.length; j++) {
                        lossSums[j] += lastLoss.getLosses()[j];
                    }
                }

                lossCount++;

                trainingConfig.incrementIterationCount();
            }

            long epochTime = System.currentTimeMillis() - epochStartTime;

            if (incrementEpochCount) {
                lossNames = lastLoss.getLossNames();

                for (int j = 0; j < lossSums.length; j++)
                    lossSums[j] /= lossCount;

                if (lossCurve != null)
                    lossCurve = lossCurve.addLossAndCopy(lossSums, lossNames);
                else
                    lossCurve = new LossCurve(lossSums, lossNames);
            }


            if (incrementEpochCount) {
                if (hasListeners) {
                    boolean doStop = false;
                    Listener stopped = null;

                    for (Listener l : activeListeners) {
                        ListenerResponse res = l.epochEnd(this, at, lossCurve, epochTime);

                        if (res == ListenerResponse.STOP && (i < numEpochs - 1)) {
                            doStop = true;
                            stopped = l;
                        }
                    }

                    if (doStop) {
                        log.info("Stopping training early.  Listener " + stopped + " gave a STOP signal at epoch " + at.epoch() + " and iteration " + at.iteration());

                        for (Listener l1 : activeListeners)
                            l1.operationEnd(this, Operation.TRAINING);

                        if (i < numEpochs - 1) {
                            iter.reset();
                        }

                        if (incrementEpochCount)
                            trainingConfig.incrementEpochCount();
                        return history.getReport();
                    }


                    //validation evaluation
                    if (validationData != null && (validationFrequency <= 0 || i % validationFrequency == 0)) {

                        long validationStart = System.currentTimeMillis();
                        outputHelper(validationData, new At(at.epoch(), 0, 0, 0, null, Operation.TRAINING_VALIDATION),
                                listenersWitHistory);

                        long validationTime = System.currentTimeMillis() - validationStart;

                        boolean doStopV = false;
                        Listener stoppedV = null;
                        for (Listener l : activeListeners) {

                            ListenerResponse res = l.validationDone(this, at, validationTime);

                            if (res == ListenerResponse.STOP && (i < numEpochs - 1)) {
                                doStopV = true;
                                stoppedV = l;
                            }
                        }

                        if (doStopV) {
                            log.info("Stopping training early from validation.  Listener " + stoppedV + " gave a STOP signal at epoch " + at.epoch() + " and iteration " + at.iteration());

                            for (Listener l1 : activeListeners)
                                l1.operationEnd(this, Operation.TRAINING);

                            if (i < numEpochs - 1) {
                                iter.reset();
                            }

                            if (incrementEpochCount)
                                trainingConfig.incrementEpochCount();

                            return history.getReport();
                        }

                    }

                }

                trainingConfig.incrementEpochCount();
            }
            if (i < numEpochs - 1) {
                iter.reset();
            }
        }

        for (Listener l1 : activeListeners)
            l1.operationEnd(this, Operation.TRAINING);


        return history.getReport();
    }

    /**
     * Ensure the specified listeners do not request any activations that aren't present for the given operation
     */
    private void validateListenerActivations(List<Listener> listeners, Operation op) {
        for (Listener l : listeners) {
            ListenerVariables lv = l.requiredVariables(this);
            if(lv != null) {
                for (String s : lv.requiredVariables(op)) {
                    if (!variables.containsKey(s)) {
                        Preconditions.checkState(false, "Listener %s requested variable %s that is not defined in this SameDiff graph", l, s);
                    }
                }
            }
        }
    }

    /**
     * Calculate the regularization (L1, L2 and/or WeightDecay) component of the loss function for the current parameters..
     * Note that the training configuration must be set (via {@link #setTrainingConfig(TrainingConfig)}) before this
     * method can be called
     *
     * @return The regularization component of the score/loss function
     */
    public double calcRegularizationScore() {
        Preconditions.checkState(trainingConfig != null, "No training configuration has been set. A training configuration must " +
                "be set before calculating the L2 loss. Use setTrainingConfig(TrainingConfig)");

        if (trainingConfig.getRegularization() == null || trainingConfig.getRegularization().isEmpty()) {
            return 0.0;
        }

        List<Regularization> l = trainingConfig.getRegularization();
        double loss = 0.0;
        for (Variable v : variables.values()) {
            SDVariable sdv = v.getVariable();
            if (sdv.getVariableType() != VariableType.VARIABLE || !sdv.dataType().isFPType()) {
                //Only trainable parameters (FP and variable type vars) contribute to regularization score
                continue;
            }
            for (Regularization r : l) {
                INDArray arr = sdv.getArr();
                loss += r.score(arr, trainingConfig.getIterationCount(), trainingConfig.getEpochCount());
            }
        }
        return loss;
    }

    /**
     * Perform setup for training. Does the following:
     * 1. Infer the set of trainable parameters - unless specified manually by the user
     * 2. Set up the updaters
     * 3. Append updater ops directly into the "grad" SameDiff graph so the full training
     *    step (forward + backward + optimizer + weight-update) executes inside a single
     *    DynamicShapePlan without a Java-C++ round-trip.
     */
    /**
     * Resolve the floating-point data type used for optimizer state and master-weight updates.
     *
     * <p>Low-precision parameters ({@code HALF} / {@code BFLOAT16}) must run optimizer state and
     * update arithmetic in at least {@code FLOAT} (or {@code TrainingConfig#getMasterWeightDataType()}
     * when configured to {@code FLOAT}/{@code DOUBLE}) so Adam/RMSProp epsilon ({@code 1e-8}) and
     * squared gradients do not underflow to zero in FP16 and produce {@code NaN}.</p>
     */
    public static DataType resolveUpdaterDataType(DataType paramDataType, TrainingConfig config) {
        if (paramDataType == DataType.HALF || paramDataType == DataType.BFLOAT16) {
            DataType master = config != null ? config.getMasterWeightDataType() : null;
            if (master == DataType.FLOAT || master == DataType.DOUBLE) {
                return master;
            }
            return DataType.FLOAT;
        }
        return paramDataType != null && paramDataType.isFPType() ? paramDataType : DataType.FLOAT;
    }

    protected void initializeTraining() {
        if (!initializedTraining) {
            if (trainingConfig == null) {
                throw new ND4JIllegalStateException("Please specify a training config with setTrainingConfig");
            }
            updaterMap = new HashMap<>();
            for (Variable v : variables.values()) {
                if (v.getVariable().getVariableType() != VariableType.VARIABLE || !v.getVariable().dataType().isFPType()) {
                    //Skip non-trainable parameters
                    continue;
                }

                INDArray arr = v.getVariable().getArr();
                DataType updaterDtype = resolveUpdaterDataType(arr.dataType(), trainingConfig);
                long stateSize = trainingConfig.getUpdater().stateSize(arr.length());
                INDArray view = stateSize == 0 ? null : Nd4j.createUninitialized(updaterDtype, 1, stateSize);
                GradientUpdater gu = trainingConfig.getUpdater().instantiate(view, false);
                gu.setStateViewArray(view, arr.shape(), arr.ordering(), true);
                updaterMap.put(v.getName(), gu);
            }

            // Fused updater ops inside gradSd are opt-in while TrainingSession applies updaters
            // outside the plan (see TrainingSession.tryDspTrainingIteration). Skipping dead
            // appendUpdaterOps by default avoids bloating gradSd with unused ops and state vars.
            if (Boolean.getBoolean("org.nd4j.samediff.dsp.fusedUpdaters")) {
                SameDiff gradSd = getFunction(GRAD_FN_KEY);
                if (gradSd != null && !UpdaterOpsAppender.hasUpdaterOps(gradSd)) {
                    boolean minimize = trainingConfig.isMinimize();
                    UpdaterOpsAppender.AppendResult appendResult =
                            UpdaterOpsAppender.appendUpdaterOps(gradSd, trainingConfig, updaterMap, 0, minimize);
                    this.updaterFusionResult = appendResult;
                    gradSd.updaterFusionResult = appendResult;
                    log.info("DSP updater fusion: appended ops for {}/{} variables ({} skipped)",
                            appendResult.varToWeightUpdatedOutput.size(), updaterMap.size(),
                            appendResult.skippedVars.size());
                } else if (gradSd == null) {
                    log.warn("Updater fusion: grad function not yet created; " +
                             "call createGradFunction() before initializeTraining()");
                }
            }

            initializedTraining = true;
        } else {
            // Training was already initialized, but the trainable set may have grown
            // since — e.g. PEFT adapter variables injected into an already-trained model
            // (dup() carries initializedTraining/updaterMap). Create updater state for
            // any trainable variable that has none, mirroring the handling in
            // convertToVariables().
            if (updaterMap == null) {
                updaterMap = new HashMap<>();
            }
            for (Variable v : variables.values()) {
                if (v.getVariable().getVariableType() != VariableType.VARIABLE
                        || !v.getVariable().dataType().isFPType()
                        || updaterMap.containsKey(v.getName())) {
                    continue;
                }
                INDArray arr = v.getVariable().getArr();
                if (arr == null) {
                    continue;
                }
                DataType updaterDtype = resolveUpdaterDataType(arr.dataType(), trainingConfig);
                long stateSize = trainingConfig.getUpdater().stateSize(arr.length());
                INDArray view = stateSize == 0 ? null : Nd4j.createUninitialized(updaterDtype, 1, stateSize);
                GradientUpdater gu = trainingConfig.getUpdater().instantiate(view, false);
                gu.setStateViewArray(view, arr.shape(), arr.ordering(), true);
                updaterMap.put(v.getName(), gu);
                log.debug("initializeTraining: created updater for late-added trainable variable '{}'", v.getName());
            }
        }
    }

    /**
     * Result of updater-op fusion into the grad graph. Non-null when updater ops
     * were successfully appended during {@link #initializeTraining()}.
     */
    @Getter
    private UpdaterOpsAppender.AppendResult updaterFusionResult;

    /**
     * Convert the MultiDataSet to a {@code Map<String,INDArray>} based on the TrainingConfig settings.
     * The key is the placeholder/variable that the value INDArray should be associated with.
     *
     * @param ds MultiDataSet - source of the features/labels
     * @return MultiDataSet converted to a Map, based on TrainingConfig
     */
    private Map<String, INDArray> toPlaceholderMap(MultiDataSet ds) {
        Map<String, INDArray> placeholders = new HashMap<>();
        int count = 0;
        for (String s : trainingConfig.getDataSetFeatureMapping()) {
            placeholders.put(s, ds.getFeatures(count++));
        }
        count = 0;
        if (trainingConfig.getDataSetLabelMapping() != null) {
            //Labels may be null in some models (unsupervised etc)
            for (String s : trainingConfig.getDataSetLabelMapping()) {
                placeholders.put(s, ds.getLabels(count++));
            }
        }

        if (trainingConfig.getDataSetFeatureMaskMapping() != null && trainingConfig.getDataSetFeatureMaskMapping().size() > 0) {
            count = 0;
            for (String s : trainingConfig.getDataSetFeatureMaskMapping()) {
                if (s == null) {
                    count++;
                    continue;
                }
                placeholders.put(s, ds.getFeaturesMaskArray(count++));
            }
        }

        if (trainingConfig.getDataSetLabelMaskMapping() != null && trainingConfig.getDataSetLabelMaskMapping().size() > 0) {
            count = 0;
            for (String s : trainingConfig.getDataSetLabelMaskMapping()) {
                if (s == null) {
                    count++;
                    continue;
                }
                placeholders.put(s, ds.getLabelsMaskArray(count++));
            }
        }

        // Validate placeholder shapes match the declared shapes
        for (Map.Entry<String, INDArray> e : placeholders.entrySet()) {
            SDVariable v = getVariable(e.getKey());
            if (v != null && v.getVariableType() == VariableType.PLACEHOLDER && e.getValue() != null) {
                long[] phShape = v.placeholderShape();
                if (phShape != null && !Shape.shapeMatchesPlaceholder(phShape, e.getValue().shape())) {
                    throw new IllegalStateException("Invalid array shape: cannot associate an array with shape " +
                            Arrays.toString(e.getValue().shape()) + " with placeholder \"" + e.getKey() +
                            "\" of shape " + Arrays.toString(phShape) +
                            ": shape is wrong rank or does not match on one or more dimensions");
                }
            }
        }

        return placeholders;
    }

    /**
     * Evaluate the performance of a single variable's prediction.<br>
     * For example, if the variable to evaluatate was called "softmax" you would use:
     * <pre>
     * {@code Evaluation e = new Evaluation();
     * sameDiff.evaluate(iterator, "softmax", e);}
     * </pre>
     * <p>
     * A special case of {@link #evaluate()}.
     *
     * @param iterator       Iterator as source of data to evaluate
     * @param outputVariable The variable to evaluate
     * @param listeners      Additional listeners to use during this operation.
     * @param evaluations    The evaluations to perform
     */
    public void evaluate(@NonNull DataSetIterator iterator, @NonNull String outputVariable, @NonNull List<Listener> listeners, @NonNull IEvaluation... evaluations) {
        Preconditions.checkArgument(evaluations != null && evaluations.length > 0, "No evaluations were passed to the evaluate method");

        evaluate().data(iterator).evaluate(outputVariable, evaluations).listeners(listeners.toArray(new Listener[0])).exec();
    }

    /**
     * See {@link #evaluate(DataSetIterator, String, List, IEvaluation[])}.
     * <p>
     * A special case of {@link #evaluate()}.
     */
    public void evaluate(@NonNull DataSetIterator iterator, @NonNull String outputVariable, @NonNull IEvaluation... evaluations) {
        evaluate().data(iterator).evaluate(outputVariable, evaluations).exec();
    }

    /**
     * Evaluation for multiple-output networks.<br>
     * See {@link #evaluate(MultiDataSetIterator, Map, Map, Listener[])}.
     * <p>
     * A special case of {@link #evaluate()}.
     */
    public void evaluate(@NonNull DataSetIterator iterator, @NonNull Map<String, IEvaluation> variableEvals, @NonNull Listener... listeners) {
        Map<String, Integer> map = new HashMap<>();
        Map<String, List<IEvaluation>> variableEvalsList = new HashMap<>();
        for (String s : variableEvals.keySet()) {
            map.put(s, 0);  //Only 1 possible output here with DataSetIterator
            variableEvalsList.put(s, Collections.singletonList(variableEvals.get(s)));
        }
        evaluate(new MultiDataSetIteratorAdapter(iterator), variableEvalsList, map, listeners);
    }

    /**
     * Evaluation for multiple output networks - one or more.
     * See {@link #evaluate(MultiDataSetIterator, Map, Map, Listener[])}.
     * <p>
     * A special case of {@link #evaluate()}.
     */
    public void evaluateMultiple(DataSetIterator iterator, Map<String, List<IEvaluation>> variableEvals, @NonNull Listener... listeners) {
        Map<String, Integer> map = new HashMap<>();
        for (String s : variableEvals.keySet()) {
            map.put(s, 0);  //Only 1 possible output here with DataSetIterator
        }

        evaluate(new MultiDataSetIteratorAdapter(iterator), variableEvals, map, listeners);
    }

    /**
     * Evaluate the performance of a single variable's prediction.<br>
     * For example, if the variable to evaluatate was called "softmax" you would use:
     * <pre>
     * {@code Evaluation e = new Evaluation();
     * sameDiff.evaluate(iterator, "softmax", e);}
     * </pre>
     * <p>
     * A special case of {@link #evaluate()}.
     *
     * @param iterator       Iterator as source of data to evaluate
     * @param outputVariable The variable to evaluate
     * @param labelIndex     The index of the target variable's labels in the iterator
     * @param listeners      Additional listeners to use during this operation.
     * @param evaluations    The evaluations to perform
     */
    public void evaluate(@NonNull MultiDataSetIterator iterator, @NonNull String outputVariable, int labelIndex,
                         @NonNull List<Listener> listeners, @NonNull IEvaluation... evaluations) {
        Preconditions.checkArgument(evaluations != null && evaluations.length > 0, "No evaluations were passed to the evaluate method");

        evaluate().data(iterator).evaluate(outputVariable, labelIndex, evaluations).listeners(listeners.toArray(new Listener[0])).exec();
    }

    /**
     * See {@link #evaluate(MultiDataSetIterator, String, int, List, IEvaluation[])}.
     * <p>
     * A special case of {@link #evaluate()}.
     */
    public void evaluate(@NonNull MultiDataSetIterator iterator, @NonNull String outputVariable, int labelIndex, @NonNull IEvaluation... evaluations) {
        evaluate().data(iterator).evaluate(outputVariable, labelIndex, evaluations).exec();
    }

    /**
     * Perform evaluation using classes such as {@link Evaluation} for classifier outputs
     * and {@link org.nd4j.evaluation.regression.RegressionEvaluation} for regression outputs.<br>
     * <br>
     * <b>Example: classifier evaluation</b><br>
     * Predictions variable name: "softmaxOutput"<br>
     * Evaluations to perform: {@link Evaluation}<br>
     * Data: single input, single output MultiDataSets<br>
     * Code:<br>
     * <pre>
     * {@code
     * MultiDataSetIterator data = ...
     * Map<String,List<IEvaluation>> evals = Collections.singletonMap("softmaxOutput",Collections.singletonList(new Evaluation()));
     * Map<String,Integer> labelMapping = Collections.singletonMap("softmaxOutput",0);  //Compare: "softmaxOutput" vs. MultiDataSet.getLabels(0)
     * }
     * </pre>
     * <p>
     * A special case of {@link #evaluate()}.
     *
     * @param iterator               The iterator - the source of the data for evaluation
     * @param variableEvals          The evaluations to perform. Key: the name of the variable. Value: the evaluations to perform
     * @param predictionLabelMapping The output/label mapping. Key: the name of the variable.
     * @param listeners              Additional listeners to use during this operation.
     */
    public void evaluate(MultiDataSetIterator iterator, Map<String, List<IEvaluation>> variableEvals, Map<String, Integer> predictionLabelMapping, Listener... listeners) {
        evaluateHelper(iterator, variableEvals, predictionLabelMapping, At.defaultAt(Operation.EVALUATION), listeners);
    }


    /**
     * Set up for a evaluation operation using EvaluationConfig.
     * <p>
     * Supports the setting of the data ({@link MultiDataSetIterator} or {@link DataSetIterator}),
     * adding evaluations for variables (with optional label index setting), setting label indices,
     * and setting additional listeners.
     * Does not require setting label indices when using a {@link DataSetIterator}.
     * <p>
     * Also supports using {@link SDVariable} instances instead of variable names.
     *
     * <br><br>
     * Example: evaluate "pred" with {@link Evaluation} and {@link ROC}, using label 0.
     * <pre>
     *      {@code
     *     SameDiff sd = ...;
     *     MultiDataSetIterator data = ...;
     *
     *     EvaluationRecord results = sd.evaluate()
     *         .data(data)
     *         .evaluate("pred", 0, new Evaluation(), new ROC()),
     *         .exec();
     *      }
     *  </pre>
     * Example: evaluate "pred" with {@link Evaluation}, using the only label from a DataSetIterator.
     * <pre>
     *      {@code
     *     SameDiff sd = ...;
     *     DataSetIterator singleData = ...;
     *
     *     EvaluationRecord results = sd.evaluate()
     *         .data(singleData)
     *         .evaluate("pred", new Evaluation()),
     *         .exec();
     *      }
     *  </pre>
     */
    public EvaluationConfig evaluate() {
        return new EvaluationConfig(this);
    }

    /**
     * Helper method for evaluations.  Should only be called from the above evaluate method
     */
    private void evaluateHelper(MultiDataSetIterator iterator,
                                Map<String, List<IEvaluation>> variableEvals,
                                Map<String, Integer> predictionLabelMapping, At at, @NonNull Listener... listeners) {
        Preconditions.checkState(trainingConfig != null, "Training config has not been set");

        Preconditions.checkState(variableEvals.keySet().equals(predictionLabelMapping.keySet()), "Keysets for variable evaluations" +
                " and for the prediction label mapping must be equal. Keys for variables to evaluate: %s vs. keys for label mapping: %s", variableEvals.keySet(), predictionLabelMapping.keySet());

        List<Listener> activeListeners = new ArrayList<>();

        for (Listener l : listeners)
            if (l.isActive(at.operation()))
                activeListeners.add(l);

        for (Listener l : this.listeners)
            if (l.isActive(at.operation()))
                activeListeners.add(l);

        validateListenerActivations(activeListeners, at.operation());

        for (Listener l : activeListeners)
            l.operationStart(this, at.operation());

        boolean hasListeners = !activeListeners.isEmpty();

        if (!iterator.hasNext() && iterator.resetSupported())
            iterator.reset();
        Set<String> requiredVars = new HashSet<>(variableEvals.keySet());

        if (hasListeners) {
            for (Listener l : activeListeners) {
                ListenerVariables v = l.requiredVariables(this);
                if(v != null) {
                    requiredVars.addAll(v.evaluationVariables());
                }
            }
        }

        String[] requiredVarsArr = requiredVars.toArray(new String[0]);

        while (iterator.hasNext()) {
            MultiDataSet ds = iterator.next();
            if(ds.getFeatures() != null)
                for(INDArray arr : ds.getFeatures()) {
                    arr.setCloseable(false);
                }

            if(ds.getLabels() != null)
                for(INDArray arr : ds.getLabels()) {
                    arr.setCloseable(false);
                }

            if(ds.getFeaturesMaskArrays() != null)
                for(INDArray arr : ds.getFeaturesMaskArrays()) {
                    arr.setCloseable(false);
                }

            Map<String, INDArray> placeholderMap = toPlaceholderMap(ds);

            ExecutionResult m = directExecHelper(placeholderMap, at, ds, Collections.<String>emptyList(), activeListeners, requiredVarsArr);

            for (Map.Entry<String, List<IEvaluation>> e : variableEvals.entrySet()) {
                if(m.hasSingle()) {
                    INDArray prediction = m.getOutputs().get(e.getKey()).get();
                    for (IEvaluation eval : e.getValue()) {
                        INDArray label = ds.getLabels(predictionLabelMapping.get(e.getKey()));
                        INDArray mask = ds.getLabelsMaskArray(predictionLabelMapping.get(e.getKey()));
                        eval.eval(label, prediction, mask);
                    }
                } else if(m.hasValues()) {
                    INDArray prediction = m.getValueOutputs().get(e.getKey()).getTensorValue();
                    for (IEvaluation eval : e.getValue()) {
                        INDArray label = ds.getLabels(predictionLabelMapping.get(e.getKey())).castTo(DataType.INT64);
                        INDArray maskAttempt = ds.getLabelsMaskArray(predictionLabelMapping.get(e.getKey()));
                        if(maskAttempt != null) {
                            maskAttempt = maskAttempt.castTo(DataType.INT64);
                        }
                        eval.eval(label, prediction, maskAttempt);
                    }
                }

            }

            at.setIteration(at.iteration() + 1);
        }


        for (Listener l : activeListeners)
            l.operationEnd(this, at.operation());
    }

    /**
     * Do a single batch inference on a network with a single input.<br>
     * For example, if the variable to infer was called "softmax" you would use:
     * <pre>
     * {@code
     * sameDiff.output(iterator, "softmax");}
     * </pre>
     *
     * @param dataSet The data to evaluate
     * @param outputs The variables to evaluate
     */
    public Map<String, INDArray> output(@NonNull DataSet dataSet, @NonNull String... outputs) {
        return outputBatches(new SingletonMultiDataSetIterator(dataSet.toMultiDataSet()), outputs).get(0);
    }

    /**
     * Do a single batch inference on a network.<br>
     * For example, if the variable to infer was called "softmax" you would use:
     * <pre>
     * {@code
     * sameDiff.output(iterator, "softmax");}
     * </pre>
     *
     * @param dataSet The data to evaluate
     * @param outputs The variables to evaluate
     */
    public Map<String, INDArray> output(@NonNull MultiDataSet dataSet, @NonNull String... outputs) {
        return outputBatches(new SingletonMultiDataSetIterator(dataSet), outputs).get(0);
    }

    /**
     * Do inference on a network with a single input.<br>
     * For example, if the variable to infer was called "softmax" you would use:
     * <pre>
     * {@code
     * sameDiff.output(iterator, "softmax");}
     * </pre>
     * <p>
     * Uses concatenation on the outputs of {@link #outputBatches(DataSetIterator, String...)} which may cause issues with some inputs.
     * RNNs with variable time series length and CNNs with variable image sizes will most likely have issues.
     * <p>
     * Special case of {@link #output()}.
     *
     * @param iterator  Iterator as source of data to evaluate
     * @param listeners Additional listeners to use during this operation.
     * @param outputs   The variables to evaluate
     */
    public Map<String, INDArray> output(@NonNull DataSetIterator iterator, @NonNull List<Listener> listeners, @NonNull String... outputs) {
        return output().data(iterator).output(outputs).listeners(listeners.toArray(new Listener[0])).exec();
    }

    /**
     * See {@link #output(DataSetIterator, List, String...)}.  No additional listeners.
     * <p>
     * Special case of {@link #output()}.
     */
    public Map<String, INDArray> output(@NonNull DataSetIterator dataSet, @NonNull String... outputs) {
        return output().data(dataSet).output(outputs).exec();
    }


    /**
     * See {@link #output(DataSetIterator, List, String...)}, but without the concatenation of batches.
     * <p>
     * Special case of {@link #output()}.
     */
    public List<Map<String, INDArray>> outputBatches(DataSetIterator iterator, List<Listener> listeners, String... outputs) {
        return output().data(iterator).output(outputs).listeners(listeners.toArray(new Listener[0])).execBatches();
    }


    /**
     * See {@link #output(DataSetIterator, String...)}, but without the concatenation of batches.
     * <p>
     * Special case of {@link #output()}.
     */
    public List<Map<String, INDArray>> outputBatches(DataSetIterator iterator, String... outputs) {
        return output().data(iterator).output(outputs).execBatches();
    }

    /**
     * Perform inference.<br>
     * <br>
     * <b>Example: classifier inference</b><br>
     * Predictions variable name: "softmaxOutput"<br>
     * Evaluations to perform: {@link Evaluation}<br>
     * Data: single output MultiDataSets<br>
     * Code:<br>
     * <pre>
     * {@code
     * MultiDataSetIterator data = ...
     * sameDiff.output(iterator, "softmaxOutput);
     * }
     * </pre>
     * <p>
     * Special case of {@link #output()}.
     *
     * @param iterator  The iterator - the source of the data for inference
     * @param listeners Additional listeners to use during this operation.
     * @param outputs   The set of outputs to report.  If null, defaults to all outputs of this SameDiff.
     */
    public Map<String, INDArray> output(@NonNull MultiDataSetIterator iterator, @NonNull List<Listener> listeners, @NonNull String... outputs) {
        return stackOutputs(outputHelper(iterator, At.defaultAt(Operation.INFERENCE), listeners, outputs));
    }

    /**
     * See {@link #output(MultiDataSetIterator, List, String...)}.  No additional listeners.
     * <p>
     * Special case of {@link #output()}.
     */
    public Map<String, INDArray> output(@NonNull MultiDataSetIterator dataSet, @NonNull String... outputs) {
        return output().data(dataSet).output(outputs).exec();
    }

    /**
     * Perform inference.<br>
     * <br>
     * <b>Example: classifier inference</b><br>
     * Predictions variable name: "softmaxOutput"<br>
     * Evaluations to perform: {@link Evaluation}<br>
     * Data: single output MultiDataSets<br>
     * Code:<br>
     * <pre>
     * {@code
     * MultiDataSetIterator data = ...
     * sameDiff.output(iterator, "softmaxOutput);
     * }
     * </pre>
     * <p>
     * Uses concatenation on the outputs of {@link #outputBatches(MultiDataSetIterator, List, String...)} which may cause issues with some inputs.
     * RNNs with variable time series length and CNNs with variable image sizes will most likely have issues.
     * <p>
     * Special case of {@link #output()}.
     *
     * @param iterator  The iterator - the source of the data for inference
     * @param listeners Additional listeners to use during this operation.
     * @param outputs   The set of outputs to report.  If null, defaults to all outputs of this SameDiff.
     */
    public List<Map<String, INDArray>> outputBatches(MultiDataSetIterator iterator, List<Listener> listeners, String... outputs) {
        List<ExecutionResult> executionResults = outputHelper(
                iterator,
                At.defaultAt(Operation.INFERENCE),
                listeners,
                outputs);
        List<Map<String,INDArray>> ret = new ArrayList<>();
        for(ExecutionResult executionResult : executionResults) {
            if(executionResult.getOutputs() != null)
                ret.add(ExecutionResult.unpack(executionResult.getOutputs()));
            else if(executionResult.getValueOutputs() != null) {
                Map<String,INDArray> add = new HashMap<>();
                for(Map.Entry<String,SDValue> entry : executionResult.getValueOutputs().entrySet()) {
                    if(entry.getValue().getSdValueType() != SDValueType.TENSOR) {
                        throw new IllegalArgumentException("Unable to process output value " + entry.getKey() + " with invalid type " + entry.getValue().getSdValueType() + " must be type tensor");
                    }
                    add.put(entry.getKey(),entry.getValue().getTensorValue());
                }

                ret.add(add);
            }
        }

        return ret;
    }

    /**
     * See {@link #outputBatches(MultiDataSetIterator, List, String...)}.  No additional listeners.
     * <p>
     * Special case of {@link #output()}.
     */
    public List<Map<String, INDArray>> outputBatches(MultiDataSetIterator iterator, String... outputs) {
        return output().data(iterator).output(outputs).execBatches();
    }

    /**
     * Set up for an inference operation using OutputConfig.
     * Supports the setting of variables to output, the input data ({@link MultiDataSetIterator} or {@link DataSetIterator}),
     * and additional listeners.
     * Has exec methods to get results in batches or concatenated, or to get results when there is only
     * a single output (again in batches or concatenated).
     * <p>
     * Also supports using {@link SDVariable} instances instead of variable names.
     *
     * <br><br>
     * Example: get the output of pred, with batches concatenated together
     * <pre>
     *     {@code
     *     SameDiff sd = ...;
     *     MultiDataSet data = ...;
     *
     *     INDArray out = sd.output()
     *         .data(data)
     *         .output("pred")
     *         .outputSingle();
     *     }
     * </pre>
     */
    public OutputConfig output() {
        return new OutputConfig(this);
    }

    /**
     * Helper method to run inference.  Also used for validation
     */
    private List<ExecutionResult> outputHelper(MultiDataSetIterator iterator, At at, @NonNull List<Listener> listeners, @NonNull String... outputs) {
        Preconditions.checkState(trainingConfig != null, "Training config has not been set");

        List<Listener> activeListeners = new ArrayList<>();

        for (Listener l : listeners)
            if (l.isActive(at.operation()))
                activeListeners.add(l);

        for (Listener l : this.listeners)
            if (l.isActive(at.operation()))
                activeListeners.add(l);

        validateListenerActivations(activeListeners, at.operation());

        for (Listener l : activeListeners)
            l.operationStart(this, at.operation());

        boolean hasListeners = !activeListeners.isEmpty();

        List<String> neededOutputs;

        if (outputs != null && outputs.length != 0) {
            neededOutputs = Arrays.asList(outputs);
        } else {
            neededOutputs = getLossVariables();
        }

        String[] neededOutputsArr = neededOutputs.toArray(new String[0]);

        List<ExecutionResult> predictions = new ArrayList<>();

        if (!iterator.hasNext() && iterator.resetSupported())
            iterator.reset();

        Set<String> requiredVars = new HashSet<>();

        for (Listener l : activeListeners) {
            if (at.operation() == Operation.TRAINING_VALIDATION)
                requiredVars.addAll(l.requiredVariables(this).validationVariables());
            else
                requiredVars.addAll(l.requiredVariables(this).inferenceVariables());
        }

        while (iterator.hasNext()) {
            long dataStart = hasListeners ? System.currentTimeMillis() : 0;
            MultiDataSet ds = iterator.next();
            //ensure that input arrays are not cached.
            //caching inputs and outputs has side effects on results
            ds.setCloseable(false);
            long dataEnd = hasListeners ? System.currentTimeMillis() : 0;
            Map<String, INDArray> placeholderMap = toPlaceholderMap(ds);

            if (hasListeners) {

                for (Listener l : activeListeners) {
                    l.iterationStart(this, at, ds, (dataEnd - dataStart));
                }

                ExecutionResult outs = directExecHelper(placeholderMap, at, ds, requiredVars, activeListeners, neededOutputsArr);
                //ensure outputs are not cached as this has side effects on results
                outs.setCloseable(false);
                for (Listener l : activeListeners) {
                    l.iterationDone(this, at, ds, null);
                }

                predictions.add(outs);
            } else {
                predictions.add(directExecHelper(placeholderMap, at, ds, requiredVars, activeListeners, neededOutputsArr));
            }
            at.setIteration(at.iteration() + 1);
        }


        for (Listener l : activeListeners)
            l.operationEnd(this, at.operation());

        return predictions;
    }

    /**
     * Set up for a single batch inference operation using OutputConfig.
     * Supports the setting of placeholder inputs, outputs, and additional listeners.
     * Has exec methods to get the single output if only one is requested, or all requested outputs.
     * <p>
     * Also supports using {@link SDVariable} instances instead of variable names.
     * <p>
     * Example: get the value of "out" with placeholders x and y
     * <pre>
     *     {@code
     *     SameDiff sd = ...;
     *     INDArray xValue = ...;
     *     INDArray yValue = ...;
     *     SDVariable y = ...;
     *
     *     INDArray outValue = sd.batchOutput()
     *         .output("out")
     *         .input("x", xValue)
     *         .input(y, yValue)
     *         .outputSingle();
     *     }
     * </pre>
     */
    public BatchOutputConfig batchOutput() {
        return new BatchOutputConfig(this);
    }

    /**
     * Do inference for all variables for a single batch.
     * <p>
     * See {@link #output(Map, List, String...)}.
     * <p>
     * Special case of {@link #batchOutput()}.
     */
    public Map<String, INDArray> outputAll(Map<String, INDArray> placeholders) {
        return batchOutput().outputAll().inputs(placeholders).output();
    }
    /**
     * Do inference for a single variable for a single batch.
     * <p>
     * See {@link #output(Map, List, String...)}.
     * <p>
     * Special case of {@link #batchOutput()}.
     */
    public INDArray outputSingle(Map<String, INDArray> placeholders, String output) {
        if(placeholders != null)
            placeholders.values().stream().forEach(arr -> arr.setCloseable(false));
        return batchOutput().output(output).inputs(placeholders).outputSingle();
    }

    /**
     * Do inference for the given variables for a single batch.
     * <p>
     * See {@link #output(Map, List, String...)}.
     * <p>
     * Special case of {@link #batchOutput()}.
     */
    public Map<String, INDArray> output(Map<String, INDArray> placeholders, @NonNull List<String> outputs) {
        return batchOutput().output(outputs.toArray(new String[0]))
                .inputs(placeholders).output();
    }

    /**
     * Do inference for the given variables for a single batch.
     * <p>
     * See {@link #output(Map, List, String...)}.
     * <p>
     * Special case of {@link #batchOutput()}.
     */
    public Map<String, INDArray> output(Map<String, INDArray> placeholders, String... outputs) {
        return batchOutput().output(outputs)
                .inputs(placeholders).output();
    }

    /**
     * Fast-path inference that bypasses setCloseable management, listener iteration,
     * and TAD cache clearing. Use when placeholder arrays are managed externally
     * (e.g., static KV cache decode loop with frozen shapes).
     *
     * Saves ~5ms per call by avoiding 5000+ JNI calls for closeable flag toggling.
     */
    public Map<String, INDArray> outputDirect(Map<String, INDArray> placeholders, String... outputs) {
        long threadId = Thread.currentThread().getId();
        InferenceSession is = sessions.get(threadId);
        if (is == null) {
            is = getInferenceFactory().create(this);
            sessions.put(threadId, is);
        }

        // Signal to DynamicShapePlanExecutor that this is a direct-mode call.
        // In direct mode, zeroCopyOutputCache is used: cached output arrays are returned
        // by reference, so KV close in the caller correctly invalidates them.
        // Non-direct calls (SameDiff.output()) return arrays the caller owns and may hold
        // across calls, so they never come from the cache. See
        // DynamicShapePlanExecutor.directOutputMode.
        // We set the flag on the InferenceSession which propagates it to the executor in
        // executeDynamicShapePlanBased(), covering the case where the executor is created
        // lazily during this call.
        is.setDirectOutputMode(true);

        ExecutionResult result;
        try {
            result = is.output(
                    outputs == null ? Collections.emptyList() : Arrays.asList(outputs),
                    placeholders,
                    Collections.emptyMap(),
                    null,
                    Collections.emptyList(),
                    Collections.emptyList(),
                    At.defaultAt(Operation.INFERENCE));
        } finally {
            // Always reset — the next call from output() must see directOutputMode=false.
            is.setDirectOutputMode(false);
        }

        if (result.getOutputs() != null) {
            Map<String, INDArray> ret = new LinkedHashMap<>();
            for (Map.Entry<String, Optional<INDArray>> entry : result.getOutputs().entrySet()) {
                ret.put(entry.getKey(), entry.getValue().get());
            }
            return ret;
        } else {
            Map<String, INDArray> ret = new LinkedHashMap<>();
            result.getValueOutputs().forEach((k, v) -> ret.put(k, v.getTensorValue()));
            return ret;
        }
    }

    /**
     * Do inference for the given variables for a single batch.
     * <p>
     * See {@link #output(Map, List, String...)}.
     * <p>
     * Special case of {@link #batchOutput()}.
     */
    public Map<String, SDValue> outputValues(Map<String, SDValue> placeholders, @NonNull List<String> outputs) {
        return batchOutput().output(outputs.toArray(new String[0])).valueInputs(placeholders).outputValue();
    }


    /**
     * Do inference for the given variables for a single batch.
     * <p>
     * See {@link #output(Map, List, String...)}.
     * <p>
     * Special case of {@link #batchOutput()}.
     */
    public Map<String, SDValue> outputValues(Map<String, SDValue> placeholders, List<Listener> listeners,@NonNull List<String> outputs) {
        return  batchOutputHelper(Collections.emptyMap(),
                placeholders, listeners,
                Operation.INFERENCE,
                outputs.toArray(new String[outputs.size()])).getValueOutputs();

    }




    /**
     * Do inference for the given variables for a single batch.
     * <p>
     * Special case of {@link #batchOutput()}.
     * <p>
     * The returned arrays are copies that belong to the caller. A later output() call,
     * {@link #resetSession()} or {@link #close()} does not close them, so close them once they
     * are no longer needed. {@link #outputDirect(Map, String...)} is different: with frozen
     * shapes it can return arrays owned by the compiled plan.
     *
     * @param placeholders The values to use for placeholders.
     * @param listeners    Additional listeners to use during this operation.
     * @param outputs      The variables to output and return.
     */
    public Map<String, INDArray> output(Map<String, INDArray> placeholders, List<Listener> listeners, String... outputs) {
        if(placeholders != null)
            placeholders.values().stream().forEach(arr -> arr.setCloseable(false));
        ExecutionResult output = output(placeholders, Collections.emptyMap(), listeners, outputs);
        //execution results can set either field, ensure we catch both cases
        if(output.getOutputs() == null) {
            Map<String,INDArray>  ret = new LinkedHashMap<>();
            output.getValueOutputs().entrySet().forEach(entry -> ret.put(entry.getKey(),entry.getValue().getTensorValue()));
            return ret;
        } else {
            Map<String,INDArray> ret = new LinkedHashMap<>();
            for(Map.Entry<String,Optional<INDArray>> entry : output.getOutputs().entrySet()) {
                ret.put(entry.getKey(),entry.getValue().get());
            }
            return ret;
        }
    }


    /**
     * Do inference for the given variables for a single batch.
     * <p>
     * Special case of {@link #batchOutput()}.
     *
     * @param placeholders The values to use for placeholders.
     * @param sequencePlaceHolders the placeholders involving an array of arrays
     * @param listeners    Additional listeners to use during this operation.
     * @param outputs      The variables to output and return.
     */
    public ExecutionResult output(Map<String, INDArray> placeholders,Map<String,SDValue> sequencePlaceHolders, List<Listener> listeners, String... outputs) {
        return batchOutputHelper(placeholders,sequencePlaceHolders, listeners, Operation.INFERENCE, outputs);
    }



    protected ExecutionResult batchOutputHelper(Map<String, INDArray> placeholders, List<Listener> listeners, Operation operation, String... outputs) {
        return batchOutputHelper(placeholders,Collections.emptyMap(),listeners,operation,outputs);
    }

    protected ExecutionResult batchOutputHelper(Map<String, INDArray> placeholders,
                                                Map<String, SDValue> otherPlaceholders,
                                                List<Listener> listeners,
                                                Operation operation,
                                                String... outputs) {

        if(placeholders != null)
            placeholders.values().stream().forEach(arr -> arr.setCloseable(false));
        if(otherPlaceholders != null)
            otherPlaceholders.values().stream().forEach(value -> {
                switch(value.getSdValueType()) {
                    case TENSOR:
                        value.getTensorValue().setCloseable(false);
                        break;
                    case LIST:
                        value.getListValue().stream().forEach(arr -> arr.setCloseable(false));
                        break;
                    case DICT:
                        value.getDictValue().values().stream().forEach(arr -> arr.setCloseable(false));
                        break;
                }
            });


        List<Listener> activeListeners = new ArrayList<>();

        if(operation == null)
            operation = Operation.INFERENCE;

        for (Listener l : this.listeners)
            if (l.isActive(operation))
                activeListeners.add(l);

        if(listeners != null) {
            for (Listener l : listeners)
                if (l.isActive(operation))
                    activeListeners.add(l);
        }

        for (Listener l : activeListeners) {
            l.operationStart(this, operation);
        }

        validateListenerActivations(activeListeners, operation);

        Set<String> listenerRequiredActivations = new LinkedHashSet<>();
        for (Listener listener : activeListeners) {
            ListenerVariables required = listener.requiredVariables(this);
            if (required != null) {
                listenerRequiredActivations.addAll(
                        required.requiredVariables(operation));
            }
        }
        At executionAt = At.defaultAt(operation);
        for (Listener listener : activeListeners) {
            ListenerVariables required = listener.requiredVariables(this);
            if (required == null) {
                continue;
            }
            for (String variableName : required.requiredVariables(operation)) {
                SDVariable variable = getVariable(variableName);
                if (variable == null
                        || variable.getVariableType() != VariableType.PLACEHOLDER) {
                    continue;
                }
                INDArray placeholder = placeholders == null
                        ? null : placeholders.get(variableName);
                if (placeholder != null) {
                    listener.activationAvailable(
                            this, executionAt, null, null, variableName, placeholder);
                }
            }
        }

        if (operation == Operation.INFERENCE && KernelSpecGraphRewriter.hasActiveRewrites()) {
            Set<String> protectedOut = new LinkedHashSet<>(listenerRequiredActivations);
            if (outputs != null) {
                for (String o : outputs) {
                    if (o != null) {
                        protectedOut.add(o);
                    }
                }
            }
            KernelSpecGraphRewriter.apply(this, protectedOut);
        }

        ExecutionResult ret;
        try {
            ret = directExecHelper(placeholders,
                    otherPlaceholders,
                    executionAt,
                    null, listenerRequiredActivations,
                    activeListeners,
                    outputs);
        } finally {
            // Undo the setCloseable(false) poisoning applied to placeholders before execution.
            // This MUST be in a finally block: if execution throws (e.g., DSP compilation failure,
            // CUDA OOM), placeholders stay permanently non-closeable causing GPU memory leaks.
            // The DSP path never closes placeholder arrays during execution, so this is safe.
            if(placeholders != null)
                placeholders.values().stream().forEach(arr -> {
                    try { arr.setCloseable(true); } catch (Exception ignored) {}
                });
            if(otherPlaceholders != null)
                otherPlaceholders.values().stream().forEach(value -> {
                    try {
                        switch(value.getSdValueType()) {
                            case TENSOR:
                                value.getTensorValue().setCloseable(true);
                                break;
                            case LIST:
                                value.getListValue().stream().forEach(arr -> arr.setCloseable(true));
                                break;
                            case DICT:
                                value.getDictValue().values().stream().forEach(arr -> arr.setCloseable(true));
                                break;
                        }
                    } catch (Exception ignored) {}
                });
        }

        // TAD cache clearing removed: ConstantTadHelper device pointers get baked into
        // CUDA graph kernel arguments during native-only capture. Clearing the cache
        // between g.output() calls destroys those device allocations (cudaFreeAsync),
        // making the baked pointers stale on replay → error 700.
        // InferenceSession.output() already skips clearing for DSP (line 1291).

        for (Listener l : activeListeners) {
            l.operationEnd(this, operation);
        }
        return ret;
    }



    /**
     * Do inference for the given variables for a single batch, with training information
     */
    protected ExecutionResult directExecHelper(Map<String, INDArray> placeholders, At at, MultiDataSet batch,
                                               Collection<String> requiredActivations, List<Listener> activeListeners, String... outputs) {
        return directExecHelper(placeholders,Collections.emptyMap(),at,batch,requiredActivations,activeListeners,outputs);
    }


    /**
     * Do inference for the given variables for a single batch, with training information
     */
    protected ExecutionResult directExecHelper(Map<String, INDArray> placeholders,
                                               Map<String, SDValue> otherPlaceHolders,
                                               At at, MultiDataSet batch,
                                               Collection<String> requiredActivations,
                                               List<Listener> activeListeners,
                                               String... outputs) {
        if (at == null)
            at = At.defaultAt();

        // Note: placeholder poisoning (setCloseable(false)) is handled by batchOutputHelper
        // which calls this method. Don't double-poison here — the un-poisoning in
        // batchOutputHelper's finally block covers both placeholder and batch arrays.
        // For callers that bypass batchOutputHelper (training paths), batch arrays
        // are protected by the InferenceSession's standard path preserveNames set.
        if(batch != null) {
            batch.setCloseable(false);
        }


        Preconditions.checkState(outputs != null && outputs.length > 0, "No outputs were specified");
        for (String output : outputs) {
            if (!variables.containsKey(output)) {
                // Collect graph outputs and all variable names for a helpful error message
                List<String> graphOutputs = outputs();
                List<String> candidates = new ArrayList<>();
                for (String varName : variables.keySet()) {
                    if (varName.toLowerCase().contains("logit") || varName.toLowerCase().contains("output")
                            || varName.toLowerCase().contains("loss") || varName.toLowerCase().contains("pred")) {
                        candidates.add(varName);
                    }
                }
                StringBuilder msg = new StringBuilder();
                msg.append("Requested output variable '").append(output)
                        .append("' does not exist in the SameDiff graph.");
                if (graphOutputs != null && !graphOutputs.isEmpty()) {
                    msg.append(" Graph outputs: ").append(graphOutputs).append(".");
                }
                if (!candidates.isEmpty()) {
                    msg.append(" Possible matches: ").append(candidates).append(".");
                }
                msg.append(" Total variables in graph: ").append(variables.size()).append(".");
                throw new IllegalArgumentException(msg.toString());
            }
        }
        long threadId = Thread.currentThread().getId();
        if (!sessions.containsKey(threadId)) {
            log.info("Creating new InferenceSession for thread {}", threadId);
            InferenceSession session = getInferenceFactory().create(this);
            sessions.put(threadId, session);
        }

        List<String> phNames = inputs();
        if (placeholders == null && phNames != null) {
            //Maybe user set placeholders before calling exec method?
            placeholders = placeholdersPerThread.get(Thread.currentThread().getId());
        }

        if (otherPlaceHolders == null && phNames != null) {
            //Maybe user set placeholders before calling exec method?
            otherPlaceHolders = otherPlaceHoldersPerThread.get(Thread.currentThread().getId());
        }


        relieveNativeMemoryPressureIfNeeded();

        List<String> requestedOutputList = outputs == null ? Collections.emptyList() : Arrays.asList(outputs);
        for (int attempt = 0; attempt < 2; attempt++) {
            InferenceSession is = sessions.get(threadId);
            if (is == null) {
                is = getInferenceFactory().create(this);
                sessions.put(threadId, is);
            }
            try {
                ExecutionResult result = is.output(requestedOutputList,
                        placeholders,
                        otherPlaceHolders,
                        batch,
                        requiredActivations,
                        activeListeners,
                        at);
                enforcePostExecuteNativeCacheBudget();
                return result;
            } catch (OutOfMemoryError oom) {
                recoverFromOutOfMemory(threadId, oom, attempt == 0);
                if (attempt == 1) {
                    throw oom;
                }
            } catch (RuntimeException e) {
                if (!isNativeOrHeapOom(e)) {
                    throw e;
                }
                recoverFromOutOfMemory(threadId, e, attempt == 0);
                if (attempt == 1) {
                    throw e;
                }
            }
        }
        throw new IllegalStateException("Unreachable SameDiff directExecHelper retry fallthrough");
    }

    private static boolean isNativeOrHeapOom(Throwable t) {
        Throwable cur = t;
        int depth = 0;
        while (cur != null && depth++ < 16) {
            if (cur instanceof OutOfMemoryError || cur instanceof DeviceOutOfMemoryException) {
                return true;
            }
            String msg = cur.getMessage();
            if (msg != null) {
                String lower = msg.toLowerCase(Locale.ROOT);
                if (lower.contains("physical memory usage is too high")
                        || lower.contains("cannot allocate new")
                        || lower.contains("out of memory")
                        || lower.contains("oom")) {
                    return true;
                }
            }
            cur = cur.getCause();
        }
        return false;
    }

    private int releaseInactivePinnedPlanLeases() {
        int released = 0;
        for (InferenceSession session : sessions.values()) {
            if (session == null) continue;
            DynamicShapePlanExecutor executor = session.getDynamicShapePlanExecutor();
            if (executor != null) {
                released += executor.releaseInactivePinnedLeases();
            }
        }
        return released;
    }

    private void enforcePostExecuteNativeCacheBudget() {
        if (!Nd4j.getEnvironment().isCPU()) {
            return;
        }
        Pointer cache = getNativePlanCache();
        if (cache == null || cache.isNull()) {
            return;
        }
        try {
            NativeOps nativeOps = Nd4j.getNativeOps();
            long maxCacheBytes = resolveEffectiveNativeCacheMaxBytes();
            long maxPhys = Pointer.maxPhysicalBytes();
            // Keep steady-state cache well inside the soft watermark headroom on bounded CPU hosts.
            long effectiveBudget = maxCacheBytes;
            if (maxPhys > 0L) {
                long capByTenth = Math.max(MIN_AUTO_CACHE_BYTES, maxPhys / 10L);
                if (parseByteSizeProperty(System.getProperty(MAX_CACHE_BYTES_PROPERTY)) <= 0L) {
                    effectiveBudget = Math.min(effectiveBudget, capByTenth);
                }
            }
            long currentCacheBytes = nativeOps.getNativePlanCacheEstimatedBytes(cache);
            if (currentCacheBytes > effectiveBudget) {
                releaseInactivePinnedPlanLeases();
                nativeOps.trimNativePlanCacheHandle(cache, effectiveBudget);
            }
        } catch (Exception e) {
            log.debug("Post-execute native cache budget check error: {}", e.getMessage());
        }
    }

    private void relieveNativeMemoryPressureIfNeeded() {
        long maxPhys = Pointer.maxPhysicalBytes();
        if (maxPhys <= 0L) {
            return;
        }
        long curPhys = Pointer.physicalBytes();
        if (curPhys <= 0L) {
            return;
        }
        long softWatermark = (long) (maxPhys * SOFT_WATERMARK_RATIO);
        if (curPhys >= softWatermark) {
            long budget = resolveEffectiveNativeCacheMaxBytes();
            long targetCacheBytes = curPhys >= (long) (maxPhys * AGGRESSIVE_WATERMARK_RATIO)
                    ? 0L
                    : Math.max(0L, budget / 2L);
            try {
                releaseInactivePinnedPlanLeases();
                NativeOps nativeOps = Nd4j.getNativeOps();
                nativeOps.setNativePlanCacheMaxBytes(budget);
                Pointer cache = getNativePlanCache();
                if (cache != null && !cache.isNull()) {
                    nativeOps.trimNativePlanCacheHandle(cache, targetCacheBytes);
                }
                if (Nd4j.getEnvironment().isCPU()) {
                    Nd4j.clearTADCache();
                }
                trimSessionMemory();
                Nd4j.getMemoryManager().invokeGc();
                trimSessionMemory();
            } catch (Exception e) {
                log.debug("Soft-watermark memory trim encountered error: {}", e.getMessage());
            }
        }
        long afterPhys = Pointer.physicalBytes();
        long highWatermark = (long) (maxPhys * HIGH_WATERMARK_RATIO);
        if (afterPhys >= highWatermark) {
            long now = System.nanoTime();
            long prev = lastPressureWarnNanos.get();
            if (prev == 0L || (now - prev) >= PRESSURE_WARN_INTERVAL_NS) {
                if (lastPressureWarnNanos.compareAndSet(prev, now)) {
                    log.warn("SameDiff native memory above 85% of maxPhysicalBytes: {}", getNativeMemoryStats());
                }
            }
        }
    }

    private void recoverFromOutOfMemory(long threadId, Throwable oom, boolean willRetry) {
        log.warn("SameDiff caught native/heap OOM (willRetry={}): {} | {}",
                willRetry, oom.getMessage(), getNativeMemoryStats());
        try {
            InferenceSession failed = sessions.get(threadId);
            if (failed != null) {
                try {
                    destroySession(failed);
                } finally {
                    sessions.remove(threadId, failed);
                }
            }
        } catch (Exception cleanupErr) {
            log.debug("OOM session teardown error: {}", cleanupErr.getMessage());
        }
        try {
            NativeOps nativeOps = Nd4j.getNativeOps();
            nativeOps.setNativePlanCacheMaxBytes(resolveEffectiveNativeCacheMaxBytes());
            Pointer cache = getNativePlanCache();
            if (cache != null && !cache.isNull()) {
                nativeOps.trimNativePlanCacheHandle(cache, 0L);
            }
            if (Nd4j.getEnvironment().isCPU()) {
                Nd4j.clearTADCache();
            }
            if (NativePlanCacheOwner.frozenCacheCount() == 0) {
                nativeOps.clearShapeCache();
            }
            trimSessionMemory();
            Nd4j.getMemoryManager().invokeGc();
            System.gc();
            System.runFinalization();
            trimSessionMemory();
        } catch (Exception trimErr) {
            log.debug("OOM native cache trim error: {}", trimErr.getMessage());
        }
    }



    /**
     * See {@link #one(String, DataType, int...)}.
     * Creates a constant - i.e., CONSTANT type SDVariable.
     * Uses the DataType of the Nd4j default floating point type ({@link Nd4j#defaultFloatingPointType()}).
     */
    public SDVariable one(String name, int... shape) {
        return one(name, Nd4j.defaultFloatingPointType(), shape);
    }




    /**
     * See {@link #one(String, DataType, long...)}.
     * Creates a constant - i.e., CONSTANT type SDVariable.
     * Uses the DataType of the Nd4j default floating point type ({@link Nd4j#defaultFloatingPointType()}).
     */
    public SDVariable one(String name, long... shape) {
        return one(name, Nd4j.defaultFloatingPointType(), shape);
    }


    /**
     * Create a new variable with the specified shape, with all values initialized to 1.0.
     * Creates a constant - i.e., CONSTANT type SDVariable.
     *
     * @param name  the name of the variable to create
     * @param shape the shape of the array to be created
     * @return the created variable
     */
    public SDVariable one(String name, DataType dataType, int... shape) {
        return one(name, dataType, ArrayUtil.toLongArray(shape));
    }

    /**
     * Create a new variable with the specified shape, with all values initialized to 1.0.
     * Creates a constant - i.e., CONSTANT type SDVariable.
     *
     * @param name  the name of the variable to create
     * @param shape the shape of the array to be created
     * @return the created variable
     */
    public SDVariable one(String name, DataType dataType, long... shape) {
        return constant(name, Nd4j.ones(dataType, shape));
    }

    /**
     * See {@link #zero(String, DataType, long...)}.
     * Creates a constant - i.e., CONSTANT type SDVariable.
     * Uses the DataType of the Nd4j default floating point type ({@link Nd4j#defaultFloatingPointType()}).
     */
    public SDVariable zero(String name, long... shape) {
        return zero(name, Nd4j.defaultFloatingPointType(), shape);
    }

    /**
     * See {@link #zero(String, DataType, int...)}.
     * Creates a constant - i.e., CONSTANT type SDVariable.
     * Uses the DataType of the Nd4j default floating point type ({@link Nd4j#defaultFloatingPointType()}).
     */
    public SDVariable zero(String name, int... shape) {
        return zero(name, Nd4j.defaultFloatingPointType(), shape);
    }

    /**
     * Create a new variable with the specified shape, with all values initialized to 0.
     * Creates a constant - i.e., CONSTANT type SDVariable.
     *
     * @param name  the name of the variable to create
     * @param shape the shape of the array to be created
     * @return the created variable
     */
    public SDVariable zero(String name, DataType dataType, long... shape) {
        return constant(name, Nd4j.zeros(dataType, shape));
    }

    /**
     * Create a new variable with the specified shape, with all values initialized to 0.
     * Creates a constant - i.e., CONSTANT type SDVariable.
     *
     * @param name  the name of the variable to create
     * @param shape the shape of the array to be created
     * @return the created variable
     */
    public SDVariable zero(String name, DataType dataType, int... shape) {
        return zero(name, dataType, ArrayUtil.toLongArray(shape));
    }

    /**
     * Create an SDVariable with a fixed/constant value, with a generated name<br>
     * Constants are not modified by training/backprop. See {@link VariableType} for more details.
     *
     * @param constant Value for the constant SDVariable
     * @return The created variable
     */
    public SDVariable constant(@NonNull INDArray constant) {
        return constant(getNewVarName(), constant);
    }

    /**
     * Create an SDVariable with a fixed/constant value<br>
     * Constants are not modified by training/backprop. See {@link VariableType} for more details.
     *
     * @param name     Name of the constant SDVariable
     * @param constant Value for the constant SDVariable
     * @return The created variable
     */
    public SDVariable constant(String name, @NonNull INDArray constant) {
        if(variables.containsKey(name)) {
            Variable existing = variables.get(name);
            if(existing.getVariable() != null && existing.getVariable().getVariableType() == VariableType.CONSTANT) {
                return existing.getVariable();
            }
            throw new IllegalArgumentException("Another variable with the name " + name + " already exists.");
        }

        if (name == null || name.length() < 1)
            name = getNewVarName();
        // close() closes every constant it holds, so an array handed to a graph that was
        // since closed is already freed here.
        Preconditions.checkArgument(!constant.wasClosed(), "Constant \"%s\": the array was already closed. "
                + "A closed SameDiff closes the arrays it was given, so give each graph its own array", name);
        if(constant.isView() || constant.isAttached()) {
            try(MemoryWorkspace ws = Nd4j.getMemoryManager().scopeOutOfWorkspaces()){
                constant = constant.dup();
            }
        }

        Nd4j.getDeallocatorService().registerPendingConstant(constant);
        try {
            if (constant.data() != null) {
                constant.data().setConstant(true);
            }
            // Also mark the shape info buffer as constant
            if (constant.shapeInfoDataBuffer() != null) {
                constant.shapeInfoDataBuffer().setConstant(true);
            }
            // Prevent explicit close() on the array
            constant.setCloseable(false);

            SDVariable v = new SDVariable(name, VariableType.CONSTANT, this, constant.shape(), constant.dataType());
            name = v.name();
            variables.put(name, Variable.builder().name(name).variable(v).build());
            constantArrays.setArray(name, constant);
            return v;
        } finally {
            // Release from pending constants - the array is now protected by being marked constant
            Nd4j.getDeallocatorService().releasePendingConstant(constant);
        }
    }

    /**
     * Create a a placeholder variable. Placeholders are variables that expect an array to be provided during training
     * and inference.<br>
     * For example, the SDVariables for your input/features and labels should be placeholders.<br>
     * See also: {@link VariableType}
     *
     * @param name     the name of the variable
     * @param dataType Data type of the new placeholder
     * @param shape    the shape of the variable if any
     * @return SDVariable placeholder
     */
    public SDVariable placeHolder(@NonNull String name, DataType dataType, long... shape) {
        if (variables.containsKey(name)) {
            throw new IllegalArgumentException("Another variable with the name " + name + " already exists.");
        }
        SDVariable ret = new SDVariable(name, VariableType.PLACEHOLDER, this, shape, dataType);
        variables.put(name, Variable.builder().name(name).variable(ret).build());
        return ret;
    }

    /**
     * Variable initialization with a specified {@link WeightInitScheme}
     * This method creates VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param name             the name of the variable
     * @param shape            the shape of the array to be created
     * @param weightInitScheme the weight initialization scheme
     * @return the created variable
     */
    public SDVariable var(@NonNull String name, @NonNull WeightInitScheme weightInitScheme, @NonNull DataType dataType, @NonNull long... shape) {
        return var(name, VariableType.VARIABLE, weightInitScheme, dataType, shape);
    }

    /**
     * Variable initialization with a specified {@link WeightInitScheme}
     * This method creates VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param name             the name of the variable
     * @param variableType     the SameDiff variable type of the variable (e.g. CONSTANT, PLACEHOLDER, etc.)
     * @param weightInitScheme the weight initialization scheme
     * @param dataType         the data type of the variable (float, int, etc)
     * @param shape            the shape of the array to be created
     * @return the created variable
     */
    public SDVariable var(@NonNull String name, @NonNull VariableType variableType, WeightInitScheme weightInitScheme,
                          DataType dataType, long... shape) {
        if(shape != null) {
            for (long l : shape) {
                Preconditions.checkArgument(l != 0, "Cannot create variable with a shape that contains zeros (empty array shape) - got shape %s", shape);
            }
        }

        if (name == null || name.length() < 1)
            name = getNewVarName();
        else
            name = generateNewVarName(name, 0);

        if (variables.containsKey(name)) {
            if (nameScopes.isEmpty()) {
                throw new IllegalArgumentException("Another variable with the name " + name + " already exists (current name scope: \""
                        + currentNameScope() + "\"");
            } else {
                throw new IllegalArgumentException("Another variable with the name " + name + " already exists.");
            }
        }

        Preconditions.checkState(variableType != VariableType.VARIABLE || weightInitScheme != null, "A weight initalization scheme must be provided" +
                " when creating a VARIABLE type SDVariables - variable name: \"%s\"", name);

        SDVariable ret = new SDVariable(name, variableType, this, shape, dataType);
        addVariable(ret);

        if(variableType == VariableType.VARIABLE){
            try(MemoryWorkspace ws = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
                INDArray vArr = weightInitScheme.create(dataType, shape);
                //variables can be used anywhere and should not be closeable in the context of the instance
                vArr.setCloseable(false);
                variablesArrays.setArray(name, vArr);
            }
        }

        return ret;
    }

    /**
     * Creates a {@link SDVariable} with the given shape and name<br>
     * The underlying array will be initialized using the specified weight initilization scheme<br>
     * This is a VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param name             the name of the variable
     * @param shape            the shape of the variable
     * @param weightInitScheme Weight initialization scheme to use to initialize the underlying array
     * @return the created variable
     */
    public SDVariable var(@NonNull String name, @NonNull LongShapeDescriptor shape, WeightInitScheme weightInitScheme) {
        return var(name, weightInitScheme, shape.dataType(), shape.getShape());
    }


    /**
     * Creates a {@link SDVariable} with the given shape and name<br>
     * Any array will be generated with all zeros for the values<br>
     * This is a VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param name  the name of the variable
     * @param shape the shape of the variable
     * @return the created variable
     */
    public SDVariable var(String name, DataType dataType, long... shape) {
        Preconditions.checkNotNull(shape != null, "Invalid shape: shape may not be null");
        if (Shape.isPlaceholderShape(shape)) {
            return placeHolder(name, dataType, shape);
        }
        return var(name, new ZeroInitScheme(), dataType, shape);
    }

    /**
     * Creates a {@link SDVariable} with the given shape and name<br>
     * Any array will be generated with all zeros for the values<br>
     * This is a VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param name      the name of the variable
     * @param shapeDesc the shape of the variable
     * @return the created variable
     */
    public SDVariable var(String name, LongShapeDescriptor shapeDesc) {
        Preconditions.checkNotNull(shapeDesc != null, "Invalid shape: shape may not be null");
        return var(name, shapeDesc, new ZeroInitScheme());
    }

    /**
     * Creates a {@link SDVariable} with the given shape and name<br>
     * Any array will be generated with all zeros for the values. Data type will be given by {@link Nd4j#defaultFloatingPointType()}<br>
     * This is a VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param name  the name of the variable
     * @param shape the shape of the variable
     * @return the created variable
     */
    public SDVariable var(String name, int... shape) {
        return var(name, Nd4j.defaultFloatingPointType(), shape);
    }

    /**
     * Creates a {@link SDVariable} with the given shape and name<br>
     * Any array will be generated with all zeros for the values. Data type will be given by {@link Nd4j#defaultFloatingPointType()}<br>
     * This is a VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param name  the name of the variable
     * @param shape the shape of the variable
     * @return the created variable
     */
    public SDVariable var(String name, long... shape) {
        return var(name, Nd4j.defaultFloatingPointType(), shape);
    }

    /**
     * Variable initialization with a specified {@link WeightInitScheme}. Data type will be given by {@link Nd4j#defaultFloatingPointType()}<br>
     * This method creates VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param name             the name of the variable
     * @param shape            the shape of the array to be created
     * @param weightInitScheme the weight initialization scheme
     * @return the created variable
     */
    public SDVariable var(@NonNull String name, @NonNull WeightInitScheme weightInitScheme, @NonNull long... shape) {
        return var(name, weightInitScheme, Nd4j.defaultFloatingPointType(), shape);
    }

    /**
     * Creates a {@link SDVariable} with the given shape and name<br>
     * Any array will be generated with all zeros for the values<br>
     *
     * @param name  the name of the variable
     * @param shape the shape of the variable
     * @return the created variable
     */
    public SDVariable var(String name, DataType dataType, int... shape) {
        Preconditions.checkNotNull(shape, "Invalid shape: shape may not be null");
        if (Shape.isPlaceholderShape(shape)) {
            return placeHolder(name, dataType, ArrayUtil.toLongArray(shape));
        }
        return var(name, new ZeroInitScheme(), dataType, ArrayUtil.toLongArray(shape));
    }


    /**
     * Initialize a {@link SDVariable} reference tying this variable to this samediff instance.
     * <p>
     * {@link NDArraySupplierInitScheme} is used to ensure that if the array is allocated anywhere
     * and {@link SameDiff} instance to exist as a copy of the variable.
     *
     * @param v Variable
     * @return
     */
    public SDVariable var(@NonNull final SDVariable v) {
        if (variables.containsKey(v.name()) && variables.get(v.name()).getVariable().getArr() != null)
            return variables.get(v.name()).getVariable();

        if (v.name() == null)
            throw new IllegalArgumentException("Name for variable must be defined");

        VariableType vt = v.getVariableType();
        NDArraySupplierInitScheme s = null;
        switch (vt) {
            case VARIABLE:
                SDVariable r = new SDVariable(v.name(), v.getVariableType(), this, v.getShape(), v.dataType());
                addVariable(r);
                if(v.getArr() != null)
                    try(MemoryWorkspace ws = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
                        variablesArrays.setArray(v.name(), v.getArr().dup());
                    }
                return r;
            case ARRAY:
                SDVariable ret = new SDVariable(v.name(), v.getVariableType(), this, v.getShape(), v.dataType());
                return addVariable(ret);
            case CONSTANT:
                return constant(v.name(), v.getArr());
            case PLACEHOLDER:
                return placeHolder(v.name(), v.dataType(), v.placeholderShape());
            case SEQUENCE:
                return createSequence(v.name(),v.getSameDiff().getSequences().getOrDefault(v.name(),null));
            default:
                throw new RuntimeException("Unknown/not supported variable type: " + vt);
        }
    }

    /**
     * Create a new sequence variable using
     * {@link #createSequence(String, INDArray[])}
     * @param arrays the input arrays to group as 1 variable
     * @return the created variable
     */
    public SDVariable createSequence(INDArray[] arrays) {
        return createSequence(generateNewVarName("sequence",0),arrays);
    }

    /**
     * Creates a sequence variable based on the input arrays.
     * Note that all input arrays must be the same data type.
     * @param name the name of the variable
     * @param arrays the arrays
     * @return the new sequence variable
     */
    public SDVariable createSequence(String name, INDArray[] arrays) {
        Preconditions.checkNotNull(arrays,"Sequence must not have null input.");
        Preconditions.checkState(arrays != null && arrays.length > 0,"No empty sequences allowed!");
        DataType first = arrays[0].dataType();
        for(int i = 0; i < arrays.length; i++) {
            if(arrays[i].dataType() != first)
                throw new IllegalArgumentException("Unable to create sequence of different data  types!");
        }

        SDVariable sdVariable = new SDVariable();
        sdVariable.setSameDiff(this);
        sdVariable.setVariableType(VariableType.SEQUENCE);
        sdVariable.setVarName(name);
        sdVariable.setDataType(arrays[0].dataType());
        sequences.put(name,arrays);
        return addVariable(sdVariable);
    }

    /**
     * Removes the item from the sequence for name at the specified index.
     * @param varName the variable name of the sequence
     * @param indexOfItem the index to insert the item at. Index should be -n to n- 1 where is the length of the sequence
     *                    if the index is negative, it will be treated as counting backwards from the end.
     */
    public void removeItemFromSequence(String varName,int indexOfItem) {
        Preconditions.checkState(sequences.containsKey(varName),"No sequence found with name " + varName);
        INDArray[] items = sequences.get(varName);
        Preconditions.checkState(indexOfItem < items.length,"Invalid index " + indexOfItem + " length of index is " + items.length);
        if(indexOfItem < 0) {
            indexOfItem += items.length;
        }

        INDArray[] newItems = new INDArray[items.length - 1];
        if(items.length - 1 > 0) {
            int newIdx = 0;
            for (int i = 0; i < items.length; i++) {
                if (i != indexOfItem) {
                    newItems[newIdx++] = items[i];
                }
            }

            sequences.put(varName, newItems);
        } else {
            variables.remove(varName);
            sequences.remove(varName);
        }
    }


    /**
     * Add an item to the sequence
     * @param varName the variable name to
     * @param item the item to add
     * @param atIndex the index to insert the item at. Index should be -n to n- 1 where is the length of the sequence
     *                if the index is negative, it will be treated as counting backwards from the end.
     */
    public void addItemToSequence(String varName,INDArray item,int atIndex) {
        Preconditions.checkNotNull(item,"Items must n ot be null!");
        Preconditions.checkState(sequences.containsKey(varName),"No sequence found with name " + varName);
        INDArray[] items = sequences.get(varName);
        if(atIndex < 0) {
            //note we need to add 1 to the end to reflect the new length of the array due to adding an item
            atIndex += items.length + 1;
        }

        INDArray[] newSeq = new INDArray[items.length + 1];
        int addFromIndex = 0;
        for(int i = 0; i < newSeq.length; i++) {
            if(i != atIndex) {
                newSeq[i] = items[addFromIndex++];
            } else {
                newSeq[i] = item;
            }
        }

        sequences.put(varName,newSeq);

    }


    /**
     * Returns the length of the sequence for the given variable name
     * @param varName the name of the sequence to get the length
     * @return the length of the sequence for the given variable name
     */
    public long sequenceLength(String varName) {
        Preconditions.checkState(sequences.containsKey(varName),"No sequence found with name " + varName);
        return sequences.get(varName).length;
    }

    /**
     * Sets the item at the particular index in the sequence to the
     * passed in item.
     * @param varName the name of the sequence
     * @param item the item to set
     * @param index the index to insert the item at. Index should be -n to n- 1 where is the length of the sequence
     *             if the index is negative, it will be treated as counting backwards from the end.
     */
    public void setItemForSequenceAtIndex(String varName,INDArray item,int index) {
        Preconditions.checkNotNull(item,"Items must n ot be null!");
        Preconditions.checkState(sequences.containsKey(varName),"No sequence found with name " + varName);
        INDArray[] items = sequences.get(varName);
        if(index < 0)
            index += items.length;
        items[index] = item;
    }



    /**
     * Get the {@link INDArray} at a particular sequence.
     * @param varName the name of the variable to get the sequence for
     * @param atIndex the index to get the item for
     * @return the array at the sequence
     */
    public INDArray itemForSequence(String varName,int atIndex) {
        Preconditions.checkState(sequences.containsKey(varName),"No sequence found with name " + varName);
        INDArray[] items = sequences.get(varName);
        if(atIndex < 0) {
            atIndex += items.length;
        }
        Preconditions.checkState(atIndex < items.length,"Invalid index " + atIndex + " length of index is " + items.length);
        return items[atIndex];
    }





    private String getNewVarName() {
        return generateNewVarName("sd_var", 0, false);
    }

    /**
     * Creates a {@link SDVariable} with the specified shape and a generated name<br>
     * Any array will be generated with all zeros for the values<br>
     * This method creates a VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param shape the shape of the variable
     * @return the created variable
     */
    public SDVariable var(DataType dataType, int... shape) {
        return var(getNewVarName(), dataType, shape);
    }

    /**
     * Creates a {@link SDVariable} with the specified shape and a generated name<br>
     * Any array will be generated with all zeros for the values<br>
     * This method creates a VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param shape the shape of the variable
     * @return the created variable
     */
    public SDVariable var(DataType dataType, long... shape) {
        return var(getNewVarName(), dataType, shape);
    }

    /**
     * Creates a {@link SDVariable} with the specified shape and a generated name. The associated array will
     * then be generated using the specified weight initialization scheme
     *
     * @param weightInitScheme The weight initialization scheme to use when generating an INDArray
     * @param shape            the shape of the variable
     * @return the created variable
     */
    public SDVariable var(WeightInitScheme weightInitScheme, DataType dataType, long... shape) {
        return var(getNewVarName(), weightInitScheme, dataType, shape);
    }

    /**
     * Create an {@link SDVariable} with a generated name, and assocate the specified array with it.<br>
     * This is a VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param arr Array to associate with the new variable
     * @return New SDVariable
     * @see #var(String, INDArray)
     */
    public SDVariable var(INDArray arr) {
        return var(getNewVarName(), arr);
    }

    /**
     * Create an {@link SDVariable} with the specified name, and associate the specified array with it<br>
     * This is a VARIABLE type SDVariable - i.e., must be floating point, and is a trainable parameter. See {@link VariableType} for more details.
     *
     * @param arr Array to associate with the new variable
     * @return New SDVariable with the specified name and array
     */
    public SDVariable var(String name, @NonNull INDArray arr) {
        if (variables.containsKey(name) && variables.get(name).getVariable().getArr() != null)
            throw new IllegalArgumentException("Another variable with the name " + name + " already exists.");

        Preconditions.checkArgument(!arr.wasClosed(), "Variable \"%s\": the array was already closed. "
                + "A closed SameDiff closes the arrays it was given, so give each graph its own array", name);
        Preconditions.checkArgument(!arr.isEmpty(), "Empty arrays cannot be used when creating variables. Array shape: %ndShape", arr);

        if (name == null || name.length() < 1)
            name = getNewVarName();

        boolean duped = false;
        if (arr.isAttached()) {
            arr = arr.detach();
            duped = true;
        }

        // Views (sub-arrays, tensor-along-dimension, etc.) need to be duplicated to avoid
        // StackOverflowError during gradient computation. This is due to a native memory
        // handling issue where view arrays can cause infinite recursion when creating
        // shape info buffers.
        // Note: dup() alone is not sufficient because it copies the entire backing buffer.
        // We need to create a compact copy with a properly-sized buffer.
        if (!duped && arr.isView()) {
            // Create a new array with exactly the right buffer size and copy values.
            // Views must be compacted because they share the larger backing buffer,
            // which causes StackOverflowError during gradient computation (recursive
            // shape info buffer creation on views).
            // Preserve CPU spillover locality when compacting a CPU-resident weight view.
            boolean preserveCpuLocality = arr.data() != null && arr.data().isHybrid()
                    && arr.data().asHybrid().getOwnerDevice() != null
                    && arr.data().asHybrid().getOwnerDevice().getDeviceType() == DeviceType.CPU
                    && DeviceAwareOpExecutioner.isCpuExecutionAvailable();
            OpaqueDataBuffer.CpuSpilloverScope cpuScope = preserveCpuLocality
                    ? OpaqueDataBuffer.enterCpuSpilloverAllocationScope()
                    : null;
            try {
                INDArray compactCopy = Nd4j.createUninitialized(arr.dataType(), arr.shape(), arr.ordering());
                compactCopy.assign(arr);
                if (preserveCpuLocality && compactCopy.data() != null && compactCopy.data().isHybrid()) {
                    compactCopy.data().asHybrid().markValidOn(DeviceDescriptor.cpu());
                    if (compactCopy.data().asHybrid().getPinnedDevice() == null) {
                        compactCopy.data().asHybrid().setOwnerDevice(DeviceDescriptor.cpu());
                    }
                }
                arr = compactCopy;
            } finally {
                if (cpuScope != null) {
                    cpuScope.close();
                }
            }
            duped = true;
        }

        if (!duped) {
            outerVarAliasCheck:
            for (String s : variablesArrays.arrayNames()) {
                for (INDArray existing : variablesArrays.peekAllCopies(s)) {
                    if (existing == arr) {    //Check for exact same object, to avoid array reuse (can result in unexpected behaviour)
                        arr = arr.dup();
                        break outerVarAliasCheck;
                    }
                }
            }
        }

        // On CUDA, arrays created by dup() or assign() may have data only on the device
        // with the host buffer containing zeros. Ensure the host buffer is synced so
        // downstream code (DeviceLocalNDArray, FlatBuffer serialization) reads correct data.
        // This MUST happen BEFORE setCloseable(false) because setCloseable(false) marks
        // the buffer as constant, and syncToPrimary skips constant buffers.
        DeviceMemoryManager.getInstance().ensureHostAccess(arr);
        //avoid closing variables so they don't get returned from cache
        arr.setCloseable(false);
        SDVariable ret = new SDVariable(name, VariableType.VARIABLE, this, arr.shape(), arr.dataType());
        associateArrayWithVariable(arr, ret);

        addVariable(ret);
        return ret;
    }

    /**
     * Convert the specified variable to a constant. This is equivalent to "freezing" a variable so that it's value
     * won't be changed by further training.<br>
     * This can only be done for variables and placeholders, not ARRAY type variables (which are usually network activations).
     * As a constant, this variable will no longer be modified by any subsequent training.<br>
     * See also: {@link VariableType}
     *
     * @param variable Variable to convert to a constant
     * @return The (now constant) SDVariable
     */
    public SDVariable convertToConstant(@NonNull SDVariable variable) {
        convertToConstants(Collections.singletonList(variable));
        return variable;
    }


    public void prepareForTraining() {
        prepareForTraining(lossVariables);
    }


    private boolean autoConvertConstantsForTraining() {
        return Boolean.getBoolean("org.nd4j.samediff.prepareForTraining.convertConstants");
    }

    public void prepareForTraining(List<String> lossVariables) {
        Queue<Variable> variableQueue = new LinkedList<>();
        Set<String> alreadyProcessedOps = new HashSet<>();
        Set<String> alreadyProcessedVariables = new HashSet<>();
        for(String lossVariable : lossVariables) {
            Variable variable = variables.get(lossVariable);
            variableQueue.add(variable);
        }

        Set<SDVariable> variablesToConvert = new HashSet<>();
        while(!variableQueue.isEmpty()) {
            Variable remove = variableQueue.remove();
            if(remove.getVariable().isConstant() && remove.getOutputOfOp() == null && autoConvertConstantsForTraining()) {
                variablesToConvert.add(remove.getVariable());
            }

            if(remove.getOutputOfOp() != null) {
                DifferentialFunction differentialFunction = getOpById(remove.getOutputOfOp());
                if(!alreadyProcessedOps.contains(differentialFunction.getOwnName())) {
                    if(differentialFunction.argNames() != null && differentialFunction.argNames().length > 0) {
                        for(String arg : differentialFunction.argNames()) {
                            if(!alreadyProcessedVariables.contains(arg))
                                variableQueue.add(variables.get(arg));
                        }
                    }

                    //prevent redundant processing of ops and variables
                    alreadyProcessedVariables.add(remove.getName());
                    alreadyProcessedOps.add(differentialFunction.getOwnName());
                }
            } else { //hit an input
                alreadyProcessedVariables.add(remove.getName());
            }


        }


        convertToVariables(new ArrayList<>(variablesToConvert));
        Set<String> temporarilyConverted = variablesToConvert.stream()
                .map(SDVariable::name)
                .collect(Collectors.toCollection(LinkedHashSet::new));

        if(lossVariables != null) {
            constantsTemporarilyConvertedForTraining = temporarilyConverted;
            try {
                createGradFunction();
            } finally {
                constantsTemporarilyConvertedForTraining = Collections.emptySet();
            }
        }


        List<SDVariable> convertToConstant = new ArrayList<>();
        for(SDVariable variable : variablesToConvert) {
            if(!variableHasGradient(variable.name())) {
                //some variables we convert might be
                //optional parameters like
                //a constant permute/transpose value array
                //that can be an attribute or an input
                //thus we convert it back to constant
                //this will prevent errors from being
                //thrown when an updater is not found for a configuration input
                convertToConstant.add(variable);
            }
        }

        convertToConstants(convertToConstant);

    }

    /**
     * Get a cached DynamicShapePlan for the given output set, or null if none exists.
     * Plans survive InferenceSession resets since they contain only compiled graph structure.
     */
    public DynamicShapePlan getCachedDynamicShapePlan(Set<String> outputSet) {
        return dynamicShapePlanCache.get(outputSet);
    }

    /**
     * Cache a compiled DynamicShapePlan for the given output set.
     */
    public void cacheDynamicShapePlan(Set<String> outputSet, DynamicShapePlan plan) {
        dynamicShapePlanCache.put(outputSet, plan);
    }


    /**
     * Re-run device assignment on all cached DynamicShapePlans with fresh memory budgets.
     * Call after memory-intensive phases (e.g., vision encoder) complete to redistribute
     * ops to secondary devices that now have more free memory.
     */
    public void reassignDynamicShapePlanDevices() {
        for (DynamicShapePlan plan : dynamicShapePlanCache.values()) {
            plan.reassignDevices(forceMultiGpuSharding);
        }
    }

    /**
     * Clear all cached DynamicShapePlans. Call when the graph structure changes.
     *
     * <p>Live inference sessions borrow raw handles from the native plan cache. Sessions
     * must therefore be destroyed before cache entries are deleted; reversing that order
     * leaves each executor with a dangling handle that it dereferences during cleanup.</p>
     */
    public void clearDynamicShapePlanCache() {
        closeAllSessions();
        for (DynamicShapePlan plan : dynamicShapePlanCache.values()) {
            if (plan != null) {
                plan.close();
            }
        }
        Pointer nativePlanCache = getNativePlanCache();
        if (nativePlanCache != null && !nativePlanCache.isNull()) {
            // A clear failure means some cache-owned resource may still be live. Retain the
            // exact cache handle and propagate; replacing/nulling it loses the only retry path.
            Nd4j.getNativeOps().clearNativePlanCacheHandle(nativePlanCache);
        }
        dynamicShapePlanCache.clear();
    }

    /**
     * Lazily create (if needed) and return the native plan cache handle for this
     * SameDiff instance. The cache is created on first use and freed on {@link #close()}.
     *
     * @return non-null Pointer to the C++ native plan cache
     */
    public synchronized Pointer getOrCreateNativePlanCache() {
        if (nativePlanCacheOwner == null) {
            NativeOps nativeOps = Nd4j.getNativeOps();
            nativeOps.setNativePlanCacheMaxBytes(resolveEffectiveNativeCacheMaxBytes());
            // NativePlanCacheOwner.create() already runs LowMemoryReclaim.reclaimIfLow() before
            // allocating, reclaiming caches of graphs dropped without close() under device pressure.
            nativePlanCacheOwner = NativePlanCacheOwner.create(nativeOps);
            // Device-lifecycle events (DeviceLifecycle.suspend) clear every registered cache.
            NativePlanCacheRegistry.register(this);
            log.debug("Created native plan cache: {}", nativePlanCacheOwner.cache());
        }
        return nativePlanCacheOwner.cache();
    }

    /**
     * @return the current native plan cache handle, or null if not yet created.
     */
    public Pointer getNativePlanCache() {
        NativePlanCacheOwner owner = nativePlanCacheOwner;
        return owner == null ? null : owner.cache();
    }

    /**
     * Records that the native plan cache {@code cache}, the current one or an earlier one a lease kept,
     * holds a plan that reached the frozen phase: {@code Nd4j.clearTADCache()} stays suppressed until
     * that cache is destroyed ({@link NativePlanCacheOwner#frozenCacheCount()}).
     *
     * @throws IllegalStateException when {@code cache} is not a live cache of this graph
     */
    public synchronized void markNativePlanCacheFrozen(Pointer cache) {
        NativePlanCacheOwner owner = null;
        if (nativePlanCacheOwner != null && sameCache(nativePlanCacheOwner.cache(), cache)) {
            owner = nativePlanCacheOwner;
        } else {
            for (NativePlanCacheOwner leased : leasedNativePlanCacheOwners) {
                if (sameCache(leased.cache(), cache)) {
                    owner = leased;
                    break;
                }
            }
        }
        if (owner == null) {
            throw new IllegalStateException("Native plan cache 0x" + Long.toHexString(cache.address())
                    + " holds a frozen plan but is not a live cache of this graph");
        }
        owner.markHoldsFrozenPlan();
    }

    private static boolean sameCache(Pointer owned, Pointer cache) {
        return owned != null && !owned.isNull() && owned.address() == cache.address();
    }

    /** Free the current native plan cache, retaining ownership if native teardown fails. */
    private synchronized void freeNativePlanCacheHandle() {
        NativePlanCacheOwner owner = nativePlanCacheOwner;
        if (owner == null) return;
        if (!owner.free()) {
            // A borrower still leases one of its plans. The leased plans go when the borrower
            // releases them, the cache itself once this graph has been collected.
            leasedNativePlanCacheOwners.add(owner);
        }
        nativePlanCacheOwner = null;
        NativePlanCacheRegistry.unregister(this);
    }

    /**
     * Freeze DSP shapes for the current thread's executor, enabling CUDA graph capture
     * and buffer reuse. The executor must already exist (i.e., at least one output() call
     * must have been made).
     * <p>
     * Plan phases are strictly linear: SLOT_BY_SLOT → SHAPES_FROZEN → REPLAYING.
     * Calling this method with {@code frozen=false} is illegal — backward transitions are
     * architectural errors. If shapes change, destroy the current plan via
     * {@link DynamicShapePlanExecutor#resetForNextPage()} and let the plan cache create a
     * fresh entry for the new shape.
     *
     * @param frozen true to freeze shapes; false is illegal and throws IllegalArgumentException
     * @throws IllegalArgumentException if frozen is false (backward phase transitions are banned)
     */
    public void setDspShapesFrozen(boolean frozen) {
        if (!frozen) {
            throw new IllegalArgumentException(
                "LIFECYCLE VIOLATION: setDspShapesFrozen(false) is illegal. " +
                "Plan phases are strictly linear (SLOT_BY_SLOT → SHAPES_FROZEN → REPLAYING). " +
                "Backward transitions are banned. To handle a shape change, call " +
                "executor.resetForNextPage() to destroy the current plan and let the cache compile a fresh one.");
        }
        long threadId = Thread.currentThread().getId();
        InferenceSession session = sessions.get(threadId);
        if (session == null) {
            log.warn("setDspShapesFrozen: no session for thread {} — run output() first", threadId);
            return;
        }
        DynamicShapePlanExecutor dsp = session.getDynamicShapePlanExecutor();
        if (dsp == null) {
            log.warn("setDspShapesFrozen: no DSP executor for thread {} — run output() with DSP enabled first", threadId);
            return;
        }
        dsp.setShapesFrozen(true);
        log.info("DSP shapes frozen");
    }

    /**
     * Check if DSP shapes are frozen for the current thread's executor.
     * @return true if frozen, false if not frozen or no executor exists
     */
    public boolean isDspShapesFrozen() {
        long threadId = Thread.currentThread().getId();
        InferenceSession session = sessions.get(threadId);
        if (session == null) return false;
        DynamicShapePlanExecutor dsp = session.getDynamicShapePlanExecutor();
        return dsp != null && dsp.isShapesFrozen();
    }

    /**
     * Mark an intermediate ARRAY variable as a placeholder override. This converts the variable's
     * type to PLACEHOLDER, causing DSP compilation to treat it as an external input. The subgraph
     * that originally produced this variable is automatically pruned from the plan (the backward
     * walk stops at PLACEHOLDERs). At execution time, the override value must be provided in the
     * placeholderArrays map.
     *
     * @param varName The name of the variable to override
     * @throws IllegalArgumentException if the variable does not exist
     */
    public void addPlaceholderOverride(String varName) {
        Preconditions.checkArgument(variables.containsKey(varName),
                "Variable '%s' does not exist in this SameDiff instance", varName);
        SDVariable sdVar = variables.get(varName).getVariable();
        if (!placeholderOverrides.contains(varName)) {
            originalOverrideTypes.put(varName, sdVar.getVariableType());
            placeholderOverrides.add(varName);
            sdVar.setVariableType(VariableType.PLACEHOLDER);
            invalidateAllPlanCaches();
        }
    }

    /**
     * Remove a placeholder override, restoring the variable to its original type.
     * Invalidates the cached DSP plan.
     *
     * @param varName The name of the variable to restore
     */
    public void removePlaceholderOverride(String varName) {
        if (placeholderOverrides.remove(varName)) {
            VariableType originalType = originalOverrideTypes.remove(varName);
            if (originalType != null) {
                SDVariable sdVar = variables.get(varName).getVariable();
                if (sdVar != null) {
                    sdVar.setVariableType(originalType);
                }
            }
            invalidateAllPlanCaches();
        }
    }

    /**
     * Remove all placeholder overrides, restoring all variables to their original types.
     * Invalidates the cached DSP plan.
     */
    public void clearPlaceholderOverrides() {
        if (!placeholderOverrides.isEmpty()) {
            for (String varName : new ArrayList<>(placeholderOverrides)) {
                VariableType originalType = originalOverrideTypes.remove(varName);
                if (originalType != null) {
                    SDVariable sdVar = variables.get(varName).getVariable();
                    if (sdVar != null) {
                        sdVar.setVariableType(originalType);
                    }
                }
            }
            placeholderOverrides.clear();
            invalidateAllPlanCaches();
        }
    }

    /**
     * Find variables produced by a given op type that are consumed by another op type.
     * Pure graph-structural query — no name matching.
     *
     * @param producerOpType the opName of the producing op (e.g., "Tile")
     * @param consumerOpType the opName of a consuming op (e.g., "onnx_multi_head_attention")
     * @return list of variable names matching the pattern (empty if none found)
     */
    public List<String> findVariablesByOpPattern(String producerOpType, String consumerOpType) {
        List<String> results = new ArrayList<>();
        for (SameDiffOp sdOp : ops.values()) {
            if (sdOp.getOp() == null || !producerOpType.equals(sdOp.getOp().opName())) {
                continue;
            }
            List<String> outputs = sdOp.getOutputsOfOp();
            if (outputs == null) continue;
            for (String outputVar : outputs) {
                Variable varInfo = variables.get(outputVar);
                if (varInfo == null) continue;
                List<String> consumers = varInfo.getInputsForOp();
                if (consumers == null) continue;
                for (String consumerOpName : consumers) {
                    SameDiffOp consumerOp = ops.get(consumerOpName);
                    if (consumerOp != null && consumerOp.getOp() != null
                            && consumerOpType.equals(consumerOp.getOp().opName())) {
                        results.add(outputVar);
                        break; // found at least one consumer match, no need to check more
                    }
                }
            }
        }
        return results;
    }

    /**
     * Mark variable inputs whose array contents are mutated in-place between DSP
     * executions. Native plans use this to avoid freezing value-dependent slots
     * as constants while preserving immutable weight behavior for normal inference.
     * The marks reach every function instance this one owns now (recursively) and every
     * function instance defined later (copyDspExecutionPolicyTo), so the "grad" plan never
     * freezes an input the caller declared mutable, whichever is created first.
     */
    public void markDynamicShapePlanInputsMutable(Collection<String> variableNames) {
        if (variableNames == null || variableNames.isEmpty()) {
            return;
        }
        Set<SameDiff> visited = Collections.newSetFromMap(new IdentityHashMap<>());
        markDynamicShapePlanInputsMutable(variableNames, visited);
    }

    // putSubFunction accepts any instance, so function instances can form a cycle: visit each once.
    private void markDynamicShapePlanInputsMutable(Collection<String> variableNames, Set<SameDiff> visited) {
        if (!visited.add(this)) {
            return;
        }
        for (String variableName : variableNames) {
            if (variableName != null) {
                mutableDynamicShapePlanInputs.add(variableName);
            }
        }

        if (sameDiffFunctionInstances != null) {
            for (SameDiff subFn : sameDiffFunctionInstances.values()) {
                if (subFn != null) {
                    subFn.markDynamicShapePlanInputsMutable(variableNames, visited);
                }
            }
        }
    }

    public Set<String> getDynamicShapePlanMutableInputs() {
        return new LinkedHashSet<>(mutableDynamicShapePlanInputs);
    }

    /**
     * Invalidate all plan caches: SameDiff-level DSP plan cache AND per-session
     * DAG/plan/constant caches. Call when graph structure changes (e.g., variable
     * type changes from placeholder override).
     *
     * <p>Not needed for in-place value mutation of a variable: declare it with
     * {@link #markDynamicShapePlanInputsMutable(Collection)} instead (before the first
     * execution when possible). A marked input is never folded into frozen constants and
     * its host writes are synced by every execute of the cached plan, so the plan can be
     * reused — invalidating instead forces a full plan reload/recompile per call.</p>
     */
    public void invalidateAllPlanCaches() {
        try {
            // Drain queued executioner work before destroying sessions or native
            // plan/cache state that the queued work may still reference.
            Nd4j.getExecutioner().commit();
        } catch (Exception e) {
            log.debug("Executioner commit before DSP cache invalidation failed: {}", e.getMessage());
        }

        // Live InferenceSessions own DynamicShapePlanExecutors whose nativePlanHandle
        // pointers are entries in nativePlanCache. The executor must release GPU
        // intermediates and unpin its handle before the owning native cache is cleared;
        // clearing the cache first leaves dangling executor handles and can corrupt the
        // next DSP execution. Close any detached TrainingSession first as well.
        closeLastTrainingSession();
        closeAllSessions();
        clearDynamicShapePlanCache();
        // Also invalidate all sub-function instances (e.g., the grad function built by
        // createGradFunction). The grad function is a separate SameDiff instance that holds
        // its own native plan cache and InferenceSession state compiled from the same graph,
        // so a structural change here (placeholder override) makes its plans stale too.
        // (Frozen refs a sealed plan holds on shared weight buffers only block reallocation
        // or migration of those buffers, never their same-buffer host-to-device sync.)
        if (sameDiffFunctionInstances != null) {
            for (SameDiff subFn : sameDiffFunctionInstances.values()) {
                if (subFn != null && subFn != this) {
                    subFn.invalidateAllPlanCaches();
                }
            }
        }
    }

    /**
     * Set the DSP graph execution mode of this instance and of every function instance it owns.
     * Function instances (the gradient function built by createGradFunction, defineFunction
     * sub-graphs) run through their own InferenceSession, which resolves the mode from its own
     * SameDiff: a mode set only on the owner never reached the backward pass, so training under
     * SLOT_BY_SLOT executed the gradient graph in AUTO (DspOptimizedSlotBySlotTest, 2026-10-04).
     */
    public void setGraphExecutionMode(GraphExecutionMode graphExecutionMode) {
        this.graphExecutionMode = graphExecutionMode;
        propagateDspExecutionPolicyToFunctions();
    }

    /**
     * Copy this instance's DSP execution policy onto {@code target} and its function instances.
     * {@link #dup()} copies it onto the clone and defineFunction onto each new function instance.
     */
    private void copyDspExecutionPolicyTo(SameDiff target) {
        Set<SameDiff> visited = Collections.newSetFromMap(new IdentityHashMap<>());
        visited.add(this);
        copyDspExecutionPolicyTo(target, visited);
    }

    private void propagateDspExecutionPolicyToFunctions() {
        Set<SameDiff> visited = Collections.newSetFromMap(new IdentityHashMap<>());
        visited.add(this);
        copyDspExecutionPolicyToFunctionsOf(this, visited);
    }

    // putSubFunction accepts any instance, so function instances can form a cycle: visit each once.
    private void copyDspExecutionPolicyTo(SameDiff target, Set<SameDiff> visited) {
        if (target == null || !visited.add(target)) {
            return;
        }
        target.graphExecutionMode = graphExecutionMode;
        target.dspAutoCompileEnabled = dspAutoCompileEnabled;
        target.dspNativeAutoCompileEnabled = dspNativeAutoCompileEnabled;
        target.dspFallbackToAutoIfTritonUnavailable = dspFallbackToAutoIfTritonUnavailable;
        target.placementStrategy = placementStrategy;
        target.customDevicePlacement = customDevicePlacement == null ? null : new LinkedHashMap<>(customDevicePlacement);
        target.forceMultiGpuSharding = forceMultiGpuSharding;
        // Mutable-input marks are part of the execution contract, not a per-instance hint:
        // a function instance created AFTER the caller marked inputs (createGradFunction
        // inside calculateGradients) would otherwise compile its plan treating those inputs
        // as immutable weights and freeze slots derived from them. Union, never replace —
        // marks are monotonic and the target may carry its own.
        if (!mutableDynamicShapePlanInputs.isEmpty()) {
            target.mutableDynamicShapePlanInputs.addAll(mutableDynamicShapePlanInputs);
        }
        copyDspExecutionPolicyToFunctionsOf(target, visited);
    }

    private void copyDspExecutionPolicyToFunctionsOf(SameDiff owner, Set<SameDiff> visited) {
        if (owner.sameDiffFunctionInstances != null) {
            for (SameDiff subFn : owner.sameDiffFunctionInstances.values()) {
                copyDspExecutionPolicyTo(subFn, visited);
            }
        }
    }

    /**
     * Apply a preset DSP/Triton compilation profile similar to PyTorch compile modes.
     * This configures graph backend selection ({@link #setDspCompilationPolicy}) and the
     * process-wide Triton compiler/runtime knobs ({@link #applyDspCompilationPreset}).
     */
    public void setDspCompilationMode(@NonNull DspCompilationMode mode) {
        setDspCompilationPolicy(mode);
        applyDspCompilationPreset(mode);
    }

    /**
     * Select the graph execution mode and Triton availability policy of a compilation mode
     * without touching the process-wide Triton knobs. For callers that set those knobs
     * themselves (a benchmark config), whose tuning the preset would otherwise overwrite.
     */
    public void setDspCompilationPolicy(@NonNull DspCompilationMode mode) {
        switch (mode) {
            case REDUCE_OVERHEAD:
                // Favor quick compile path and low startup cost.
                graphExecutionMode = GraphExecutionMode.PTX_JIT;
                dspFallbackToAutoIfTritonUnavailable = true;
                break;
            case SPLIT_STITCH:
                // Opt-in and strict: Triton must be available or compilation fails loudly.
                graphExecutionMode = GraphExecutionMode.TRITON;
                dspFallbackToAutoIfTritonUnavailable = false;
                break;
            case MAX_AUTOTUNE:
                // Strict by default: MAX_AUTOTUNE should fail loudly if Triton is unavailable.
                graphExecutionMode = GraphExecutionMode.TRITON;
                dspFallbackToAutoIfTritonUnavailable = false;
                break;
            default:
                throw new IllegalArgumentException("Unsupported DSP compilation mode: " + mode);
        }
        propagateDspExecutionPolicyToFunctions();
    }

    /**
     * Set the process-wide Triton compiler/runtime knobs of a compilation mode.
     */
    public static void applyDspCompilationPreset(@NonNull DspCompilationMode mode) {
        Environment env = Nd4j.getEnvironment();
        switch (mode) {
            case REDUCE_OVERHEAD:
                env.setTritonCacheEnabled(true);
                env.setTritonAlwaysCompile(false);
                env.setTritonBuildThreads(1);
                env.setTritonMaxSubsegmentOps(24);
                env.setTritonMaxSubsegmentSections(4);
                break;
            case SPLIT_STITCH:
                // Split large segments into smaller Triton sections and stitch execution at runtime.
                env.setTritonCacheEnabled(true);
                env.setTritonAlwaysCompile(false);
                env.setTritonBuildThreads(
                        Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors() / 2)));
                env.setTritonMaxSubsegmentOps(192);
                env.setTritonMaxSubsegmentSections(8);
                env.setTritonNumWarps(4);
                env.setTritonNumStages(2);
                env.setTritonNumCTAs(1);
                env.setTritonMaxNreg(0);                 // unset
                env.setTritonCoopTargetBlocks(512);
                env.setTritonEnableFpFusion(true);
                env.setTritonDisableLineInfo(false);
                break;
            case MAX_AUTOTUNE:
                // Favor highest steady-state throughput via Triton. Warps and stages stay at
                // 0 so every kernel keeps the values its IR builder chose for it.
                env.setTritonCacheEnabled(true);
                env.setTritonAlwaysCompile(false);
                env.setTritonBuildThreads(Math.max(1, Math.min(8, Runtime.getRuntime().availableProcessors() / 2)));
                env.setTritonMaxSubsegmentOps(0);        // auto
                env.setTritonMaxSubsegmentSections(0);   // auto
                env.setTritonNumWarps(0);                // auto
                env.setTritonNumStages(0);               // auto
                env.setTritonMaxNreg(0);                 // unset
                env.setTritonEnableFpFusion(true);
                env.setTritonDisableLineInfo(false);
                break;
            default:
                throw new IllegalArgumentException("Unsupported DSP compilation mode: " + mode);
        }
    }

    /**
     * Explicitly compile a DynamicShapePlan for the specified outputs.
     * DSP execution will reuse this plan instead of compiling on first execution.
     */
    public DynamicShapePlan compileDynamicShapePlan(String... requestedOutputs) {
        List<String> out = requestedOutputs == null ? null : Arrays.asList(requestedOutputs);
        return compileDynamicShapePlan(out);
    }

    /**
     * Explicitly compile a DynamicShapePlan for the specified outputs.
     * DSP execution will reuse this plan instead of compiling on first execution.
     */
    public DynamicShapePlan compileDynamicShapePlan(Collection<String> requestedOutputs) {
        List<String> out = normalizeCompileOutputs(requestedOutputs);
        return getOrCreateSession().compileDynamicShapePlan(out);
    }

    /**
     * Explicitly compile the native DSP plan handle for the specified outputs.
     * Uses this SameDiff's configured graph execution mode and Triton fallback policy.
     *
     * @return the effective graph execution mode configured on the native plan
     */
    public GraphExecutionMode compileNativeDynamicShapePlan(String... requestedOutputs) {
        List<String> out = requestedOutputs == null ? null : Arrays.asList(requestedOutputs);
        return compileNativeDynamicShapePlan(out, graphExecutionMode, dspFallbackToAutoIfTritonUnavailable);
    }

    /**
     * Apply a DSP compilation profile, then compile the native DSP plan handle.
     */
    public GraphExecutionMode compileNativeDynamicShapePlan(DspCompilationMode mode, String... requestedOutputs) {
        List<String> out = requestedOutputs == null ? null : Arrays.asList(requestedOutputs);
        return compileNativeDynamicShapePlan(out, mode);
    }

    /**
     * Apply a DSP compilation profile, then compile the native DSP plan handle.
     */
    public GraphExecutionMode compileNativeDynamicShapePlan(Collection<String> requestedOutputs,
                                                            DspCompilationMode mode) {
        setDspCompilationMode(mode);
        return compileNativeDynamicShapePlan(
                requestedOutputs, graphExecutionMode, dspFallbackToAutoIfTritonUnavailable);
    }

    /**
     * Explicitly compile the native DSP plan handle for the specified outputs.
     *
     * @param requestedOutputs outputs to compile for; if empty, SameDiff configured outputs are used
     * @param requestedMode desired graph execution mode (AUTO/TRITON/NVRTC/etc)
     * @param fallbackToAutoIfTritonUnavailable if true, TRITON degrades to AUTO when Triton is unavailable
     * @return the effective graph execution mode configured on the native plan
     */
    public GraphExecutionMode compileNativeDynamicShapePlan(Collection<String> requestedOutputs,
                                                            GraphExecutionMode requestedMode,
                                                            boolean fallbackToAutoIfTritonUnavailable) {
        // Persist the requested mode so subsequent recompilations (e.g., KV shape
        // recompile inside the GenerationPipeline decode loop) use the same mode.
        this.graphExecutionMode = requestedMode;
        this.dspFallbackToAutoIfTritonUnavailable = fallbackToAutoIfTritonUnavailable;
        List<String> out = normalizeCompileOutputs(requestedOutputs);
        return getOrCreateSession().compileNativeDynamicShapePlan(
                out, requestedMode, fallbackToAutoIfTritonUnavailable);
    }

    private List<String> normalizeCompileOutputs(Collection<String> requestedOutputs) {
        if (requestedOutputs != null && !requestedOutputs.isEmpty()) {
            return new ArrayList<>(requestedOutputs);
        }

        List<String> configuredOutputs = outputs();
        Preconditions.checkState(configuredOutputs != null && !configuredOutputs.isEmpty(),
                "No outputs were provided and SameDiff has no configured outputs");
        return new ArrayList<>(configuredOutputs);
    }

    /**
     * Get a {@link DspHandle} for direct DSP plan replay and buffer inspection.
     * The plan must already be compiled (call {@link #output} or
     * {@link #compileNativeDynamicShapePlan} first).
     */
    public DspHandle dsp() {
        return new DspHandle(this);
    }

    /**
     * Returns a {@link DspHandle} targeting this model's training DSP session
     * ({@link #getLastTrainingSession()}), even when an inference session also exists.
     */
    public DspHandle trainingDsp() {
        return DspHandle.forTraining(this);
    }

    /**
     * The most recent TrainingSession created by fit(). Training executes on the
     * gradient-function instance in its own session, unreachable after fit() returns;
     * retaining it lets diagnostics (e.g. {@link #dsp()}) inspect the training run's
     * DSP plan state.
     */
    private transient TrainingSession lastTrainingSession;

    /**
     * The most recent training session created by fit(), or null if this instance
     * has never been trained. The session owns one executor and remains inspectable
     * after fit completes.
     */
    public InferenceSession getLastTrainingSession() {
        return lastTrainingSession;
    }

    /**
     * Close the detached training session and the gradient graph's execution runtime
     * without closing arrays shared with this parent graph. Ownership is cleared only
     * after every native lease and cache resource was released successfully.
     */
    private void closeLastTrainingSession() {
        TrainingSession session = lastTrainingSession;
        if (session == null) return;

        SameDiff owner = session.getSessionSameDiff();
        owner.destroySession(session);
        owner.clearDynamicShapePlanCache();
        owner.freeNativePlanCacheHandle();
        lastTrainingSession = null;
    }

    /**
     * Get the InferenceSession for the current thread, creating one if needed.
     */
    public InferenceSession getOrCreateSession() {
        long threadId = Thread.currentThread().getId();
        if (!sessions.containsKey(threadId)) {
            InferenceSession session = getInferenceFactory().create(this);
            sessions.put(threadId, session);
        }
        return sessions.get(threadId);
    }

    /**
     * Reset the InferenceSession for the current thread, releasing its workspace and cached state.
     * This frees native GPU memory held by the workspace (which can be several GB after learning).
     * The session will be automatically recreated on the next output() call.
     *
     * <p>Use this in multi-model pipelines after you're done with one model's inference
     * and before starting another model, to free GPU memory for the second model.</p>
     *
     * <p>Arrays already returned by {@link #output(Map, List, String...)} belong to their
     * callers and stay valid; only session-owned state is released.</p>
     */
    public void resetSession() {
        long threadId = Thread.currentThread().getId();
        InferenceSession session = sessions.get(threadId);
        if (session != null) {
            // DSP execution may finish asynchronously on its dedicated stream and publish
            // completion to the default stream through an event. Drain that dependency
            // before releaseGpuIntermediates() frees plan-owned buffers; otherwise kernels
            // still in flight can dereference recycled allocations and poison the CUDA stream.
            Nd4j.getExecutioner().commit();
            int closedCount = destroySession(session);
            sessions.remove(threadId, session);
            log.info("SameDiff: Reset session for thread {} - closed {} unique data buffers, workspace memory released",
                    threadId, closedCount);
        }

        // Passivate unpinned plans and trim native plan cache down to the configured byte
        // budget so repeated resetSession() calls on variable-shape inputs cannot accumulate
        // unbounded cached intermediates or plan structs, while preserving hot compiled plans
        // that fit within the budget.
        try {
            NativeOps nativeOps = Nd4j.getNativeOps();
            long cacheBudget = resolveEffectiveNativeCacheMaxBytes();
            nativeOps.setNativePlanCacheMaxBytes(cacheBudget);
            Pointer cache = getNativePlanCache();
            if (cache != null && !cache.isNull()) {
                nativeOps.trimNativePlanCacheHandle(cache, cacheBudget);
            }
        } catch (Exception e) {
            log.debug("Native plan cache trim after session reset: {}", e.getMessage());
        }

        trimSessionMemory();
    }

    /**
     * Proactively release evictable native caches (session scratch, unpinned DSP plans,
     * TAD cache on CPU, reuse/buffer pools, and host allocator free pages) without unloading
     * model weights. Safe to call between utterances or under memory pressure.
     *
     * @return estimated native bytes reclaimed
     */
    public long trimMemory() {
        long beforePhys = Pointer.physicalBytes();
        long planReclaimed = 0L;
        closeAllSessions();
        try {
            NativeOps nativeOps = Nd4j.getNativeOps();
            nativeOps.setNativePlanCacheMaxBytes(resolveEffectiveNativeCacheMaxBytes());
            Pointer cache = getNativePlanCache();
            if (cache != null && !cache.isNull()) {
                planReclaimed = nativeOps.trimNativePlanCacheHandle(cache, 0L);
            }
            if (Nd4j.getEnvironment().isCPU()) {
                Nd4j.clearTADCache();
            }
            if (NativePlanCacheOwner.frozenCacheCount() == 0) {
                nativeOps.clearShapeCache();
            }
            trimSessionMemory();
            Nd4j.getMemoryManager().invokeGc();
            trimSessionMemory();
        } catch (Exception e) {
            log.debug("SameDiff.trimMemory() encountered error: {}", e.getMessage());
        }
        long afterPhys = Pointer.physicalBytes();
        long physDelta = (beforePhys > 0L && afterPhys > 0L && beforePhys > afterPhys)
                ? (beforePhys - afterPhys) : 0L;
        return Math.max(planReclaimed, physDelta);
    }

    /**
     * Return a point-in-time breakdown of native memory held by this graph's weights, active
     * sessions, native DSP plan/shape/TAD caches, and the process-wide JavaCPP physical usage.
     */
    public NativeMemoryStats getNativeMemoryStats() {
        IdentityHashMap<DataBuffer, Boolean> weightBufs = new IdentityHashMap<>();
        long modelWeightsBytes = 0L;
        for (SDVariable v : variables()) {
            if (v.getVariableType() == VariableType.CONSTANT || v.getVariableType() == VariableType.VARIABLE) {
                INDArray arr = v.getArr();
                if (arr != null && !arr.wasClosed() && arr.data() != null) {
                    DataBuffer db = arr.data();
                    if (!db.wasClosed() && weightBufs.put(db, Boolean.TRUE) == null) {
                        modelWeightsBytes += db.length() * (long) db.getElementSize();
                    }
                }
            }
        }

        IdentityHashMap<DataBuffer, Boolean> sessionBufs = new IdentityHashMap<>();
        long sessionScratchBytes = 0L;
        for (InferenceSession session : sessions.values()) {
            if (session == null) continue;
            Map<VarId, SDValue> nodeOutputs = session.getNodeValueOutputs();
            if (nodeOutputs == null) continue;
            for (SDValue value : nodeOutputs.values()) {
                if (value == null) continue;
                if (value.getSdValueType() == SDValueType.TENSOR) {
                    sessionScratchBytes += addUnseenBufferBytes(value.getTensorValue(), weightBufs, sessionBufs);
                } else if (value.getSdValueType() == SDValueType.LIST && value.getListValue() != null) {
                    for (INDArray arr : value.getListValue()) {
                        sessionScratchBytes += addUnseenBufferBytes(arr, weightBufs, sessionBufs);
                    }
                } else if (value.getSdValueType() == SDValueType.DICT && value.getDictValue() != null) {
                    for (INDArray arr : value.getDictValue().values()) {
                        sessionScratchBytes += addUnseenBufferBytes(arr, weightBufs, sessionBufs);
                    }
                }
            }
        }

        long planAndShapeCacheBytes = 0L;
        try {
            NativeOps nativeOps = Nd4j.getNativeOps();
            Pointer cache = getNativePlanCache();
            if (cache != null && !cache.isNull()) {
                planAndShapeCacheBytes += Math.max(0L, nativeOps.getNativePlanCacheEstimatedBytes(cache));
            }
            planAndShapeCacheBytes += Math.max(0L, nativeOps.getShapeCachedBytes());
            planAndShapeCacheBytes += Math.max(0L, nativeOps.getTADCachedBytes());
        } catch (Exception e) {
            log.debug("Failed to query native cache stats: {}", e.getMessage());
        }

        return new NativeMemoryStats(
                modelWeightsBytes,
                sessionScratchBytes,
                planAndShapeCacheBytes,
                Math.max(0L, Pointer.physicalBytes()),
                Math.max(0L, Pointer.maxPhysicalBytes()));
    }

    private static long addUnseenBufferBytes(INDArray arr,
                                             IdentityHashMap<DataBuffer, Boolean> weightBufs,
                                             IdentityHashMap<DataBuffer, Boolean> seen) {
        if (arr == null || arr.wasClosed() || arr.data() == null) {
            return 0L;
        }
        DataBuffer db = arr.data();
        if (db.wasClosed() || weightBufs.containsKey(db) || seen.put(db, Boolean.TRUE) != null) {
            return 0L;
        }
        return db.length() * (long) db.getElementSize();
    }

    private int destroySession(InferenceSession session) {
        IdentityHashMap<DataBuffer, Boolean> protectedBuffers =
                new IdentityHashMap<>(session.getExternalPlaceholderBuffers());

        // Also protect model constant and variable array buffers — these are owned
        // by the SameDiff graph, not by the session.  Some session intermediates may
        // share a DataBuffer with a model constant (e.g., view of a constant), so we
        // must never close those.
        for (SDVariable v : variables()) {
            if (v.getVariableType() == VariableType.CONSTANT || v.getVariableType() == VariableType.VARIABLE) {
                INDArray arr = v.getArr();
                if (arr != null && !arr.wasClosed() && arr.data() != null) {
                    protectedBuffers.put(arr.data(), Boolean.TRUE);
                }
            }
        }

        // Include DataBuffers captured by the executor at compile time.
        // Constants may have been swapped in the variable map during execution
        // (associateArrayWithVariable), making them unreachable via variables().
        // The executor holds the original DataBuffers that C++ still references.
        DynamicShapePlanExecutor executor = session.getDynamicShapePlanExecutor();
        if (executor != null) {
            IdentityHashMap<DataBuffer, Boolean> execProtected =
                    executor.getProtectedConstantBuffers();
            if (execProtected != null) {
                protectedBuffers.putAll(execProtected);
            }
            // Close on the executor's owning device under its replay lock. This releases
            // GPU intermediates and every native-cache lease before Java buffers below.
            // Failure propagates so the session remains registered and teardown is retryable.
            session.closeDynamicShapePlanExecutor();
        }

        IdentityHashMap<DataBuffer, Boolean> uniqueBuffers = new IdentityHashMap<>();
        Map<VarId, SDValue> nodeOutputs = session.getNodeValueOutputs();
        if (nodeOutputs != null) {
            for (SDValue value : nodeOutputs.values()) {
                if (value == null) {
                    continue;
                }
                switch (value.getSdValueType()) {
                    case TENSOR:
                        INDArray tensor = value.getTensorValue();
                        if (tensor != null && !tensor.wasClosed() && tensor.data() != null) {
                            uniqueBuffers.put(tensor.data(), Boolean.TRUE);
                        }
                        break;
                    case LIST:
                        if (value.getListValue() != null) {
                            for (INDArray arr : value.getListValue()) {
                                if (arr != null && !arr.wasClosed() && arr.data() != null) {
                                    uniqueBuffers.put(arr.data(), Boolean.TRUE);
                                }
                            }
                        }
                        break;
                    case DICT:
                        if (value.getDictValue() != null) {
                            for (INDArray arr : value.getDictValue().values()) {
                                if (arr != null && !arr.wasClosed() && arr.data() != null) {
                                    uniqueBuffers.put(arr.data(), Boolean.TRUE);
                                }
                            }
                        }
                        break;
                    default:
                        break;
                }
            }
            nodeOutputs.clear();
        }

        // Build native-address protection set alongside the IdentityHashMap.
        // IdentityHashMap uses Java == on DataBuffer objects, but the same native
        // OpaqueDataBuffer can be wrapped by different Java DataBuffer instances
        // (e.g., after detach() in SingleThreadArrayHolder). Using native pointer
        // addresses catches these identity mismatches and prevents force-closing
        // real model constants that happen to have a different Java wrapper.
        HashSet<Long> protectedAddresses = new HashSet<>();
        for (DataBuffer pb : protectedBuffers.keySet()) {
            if (pb != null && !pb.wasClosed() && pb.opaqueBuffer() != null && !pb.opaqueBuffer().isNull()) {
                protectedAddresses.add(pb.opaqueBuffer().address());
            }
        }

        log.debug("destroySession: uniqueBuffers={}, protectedBuffers={}, protectedAddresses={}",
                uniqueBuffers.size(), protectedBuffers.size(), protectedAddresses.size());
        int closedCount = 0;
        int skippedReleased = 0;
        int skippedAttached = 0;
        int forceClosedConstant = 0;
        int skippedProtected = 0;
        for (DataBuffer buf : uniqueBuffers.keySet()) {
            if (protectedBuffers.containsKey(buf)) {
                skippedProtected++;
                continue;
            }
            // Fall back to native address check for identity-mismatched wrappers
            if (!protectedAddresses.isEmpty() && !buf.wasClosed()
                    && buf.opaqueBuffer() != null && !buf.opaqueBuffer().isNull()
                    && protectedAddresses.contains(buf.opaqueBuffer().address())) {
                skippedProtected++;
                continue;
            }
            // Undo setCloseable(false) poisoning.  directExecHelper() marks session
            // intermediates as non-closeable via setCloseable(false) → setConstant(true).
            // Without undoing this, destroySession() cannot free ANY session buffers,
            // leaking all GPU memory from the previous inference run.
            if (buf.isConstant() && !buf.isAttached() && !buf.wasClosed()) {
                try {
                    buf.setConstant(false);
                    forceClosedConstant++;
                } catch (Exception ignored) {
                    // Best-effort cleanup only.
                }
            }
            if (buf.closeable()) {
                try {
                    buf.close();
                    closedCount++;
                } catch (Exception ignored) {
                    // Buffer may already be deallocated; ignore.
                }
            } else {
                if (buf.wasClosed()) skippedReleased++;
                else if (buf.isAttached()) skippedAttached++;
            }
        }
        log.debug("SameDiff session cleanup: closed={}, skipped(released={}, attached={}, protected={}), force-unpoisoned={}",
                closedCount, skippedReleased, skippedAttached, skippedProtected, forceClosedConstant);

        // Closes the session-owned DynamicShapePlanExecutor and releases every
        // native plan-cache lease before clearDynamicShapePlanCache() runs.
        session.closePooledResources();
        SessionMemMgr memMgr = session.getMmgr();
        if (memMgr != null) {
            if (memMgr instanceof ArrayCacheMemoryMgr) {
                ((ArrayCacheMemoryMgr) memMgr).close(protectedBuffers);
            } else {
                memMgr.close();
            }
        }
        return closedCount;
    }

    private void trimSessionMemory() {
        try {
            // TAD cache clearing REMOVED intentionally: ConstantTadHelper device pointers
            // are baked into CUDA graph kernel-argument tables during native-only capture.
            // Clearing the global TAD cache here (on any SameDiff.close() call) destroys
            // those device allocations via CudaPointerDeallocator, making every captured
            // plan's xOffsets/zOffsets kernel args point to freed/recycled GPU memory.
            // The next cudaGraphLaunch then reads garbage → CUDA error 700 (illegal access).
            // The TAD cache is process-global and must survive for the lifetime of any
            // captured CUDA graph that baked a TAD device pointer as a kernel argument.
            // Only trim the memory pool and commit pending work here.
            // Use Nd4j.getNativeOps() (not NativeOpsHolder.getInstance() directly) so that
            // Nd4j's <clinit> - which populates Nd4jContext - is guaranteed to run before
            // NativeOpsHolder's own constructor reads it. See resetSession() above for the
            // full explanation of why a direct NativeOpsHolder reference can be the first
            // nd4j-touching call in a fork (e.g. a SameDiff graph closed without ever
            // running an op) and poison NativeOpsHolder for the rest of the JVM fork.
            NativeOps nativeOps = Nd4j.getNativeOps();
            Nd4j.getExecutioner().commit();
            if (Nd4j.getEnvironment().isCPU()) {
                // CPU has no CUDA graphs baking raw TAD device pointers, and DirectTadTrie::clear()
                // retains any TadPack still held by an active shared_ptr caller.
                Nd4j.clearTADCache();
            }
            int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
            for (int d = 0; d < numDevices; d++) {
                nativeOps.trimMemoryPool(d);
            }
        } catch (Exception e) {
            log.debug("Pool trim after session cleanup: {}", e.getMessage());
        }
    }

    /**
     * Close all OpContexts in all cached InferenceSessions and clear the sessions map.
     * This prevents native memory leaks from OpContext objects when sessions are cleared.
     */
    private void closeAllSessions() {
        List<Map.Entry<Long, InferenceSession>> sessionEntries =
                new ArrayList<>(sessions.entrySet());
        RuntimeException cleanupFailure = null;

        for (Map.Entry<Long, InferenceSession> entry : sessionEntries) {
            InferenceSession session = entry.getValue();
            if (session == null) continue;
            try {
                destroySession(session);
                sessions.remove(entry.getKey(), session);
            } catch (Exception e) {
                IllegalStateException one = new IllegalStateException(
                        "Error cleaning up SameDiff session for thread " + entry.getKey(), e);
                if (cleanupFailure == null) cleanupFailure = one;
                else cleanupFailure.addSuppressed(one);
            }
        }
        if (cleanupFailure != null) throw cleanupFailure;
    }

    /**
     * Release the native plan-cache and session state (sessions, DynamicShapePlanExecutor,
     * native plan cache handle) of every function instance this graph owns (the grad function
     * built by createGradFunction(), and any defineFunction sub-graph), without touching their
     * data buffers. Function instances share this graph's variable/constant buffers (see
     * invalidateAllPlanCaches()), so {@link #close()} must never call a function instance's own
     * {@code close()} — only the three native-plan calls it already runs on itself. Mirrors the
     * cycle guard in {@link #markDynamicShapePlanInputsMutable(Collection, Set)}: putSubFunction
     * accepts any instance, so function instances can form a cycle.
     */
    private void closeFunctionInstanceNativePlanResources(Set<SameDiff> visited) {
        if (sameDiffFunctionInstances == null) {
            return;
        }
        for (SameDiff subFn : sameDiffFunctionInstances.values()) {
            if (subFn == null || subFn == this || !visited.add(subFn)) {
                continue;
            }
            subFn.closeAllSessions();
            subFn.clearDynamicShapePlanCache();
            subFn.freeNativePlanCacheHandle();
            subFn.closeFunctionInstanceNativePlanResources(visited);
        }
    }

    /**
     * Closes this SameDiff instance, releasing all native resources.
     * This includes:
     * <ul>
     *   <li>All OpContexts cached in InferenceSessions</li>
     *   <li>All InferenceSessions</li>
     * </ul>
     *
     * <p>This method should be called when the SameDiff model is no longer needed
     * to prevent native memory leaks. It is safe to call multiple times.</p>
     *
     * <p><b>Usage:</b></p>
     * <pre>{@code
     * try (SameDiff sd = SameDiff.load(modelFile, true)) {
     *     Map<String, INDArray> output = sd.output(placeholders, outputName);
     *     // use output...
     * }
     * // Resources automatically released
     * }</pre>
     */
    /**
     * Compare DSP execution against standard execution for correctness verification.
     * Runs the graph through both the standard {@code executeOperations()} path and the
     * native DSP plan path, then compares every requested output element-wise.
     *
     * <p>Returns a report of all divergent outputs with max absolute difference.
     * Throws {@link AssertionError} on the first output that exceeds {@code tolerance}.</p>
     *
     * @param placeholders placeholder input arrays
     * @param outputs      requested output names
     * @param tolerance    maximum allowed absolute difference per element
     * @param mode         DSP execution mode to test
     * @return map of output name → max absolute difference (empty if all match)
     */
    public Map<String, Double> compareExecutionPaths(
            Map<String, INDArray> placeholders,
            List<String> outputs,
            double tolerance,
            GraphExecutionMode mode) {

        String[] outputArr = outputs.toArray(new String[0]);

        // ── Step 1: DSP path FIRST (clean model state) ──────────────────
        // Run DSP first to avoid standard path contaminating model state
        compileNativeDynamicShapePlan(outputs, mode, true);
        Map<String, INDArray> dspResults = output(placeholders, outputArr);

        // Dup DSP outputs
        Map<String, INDArray> dspDups = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : dspResults.entrySet()) {
            if (e.getValue() != null && !e.getValue().isEmpty()) {
                e.getValue().syncToHost();
                dspDups.put(e.getKey(), e.getValue().dup());
            }
        }

        // ── Step 2: Standard path (no DSP) ──────────────────────────────
        boolean dspWas = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        // resetSession() MUST come before clearDynamicShapePlanCache(): the session's
        // executor holds a nativePlanHandle and calls releaseGpuIntermediates() during
        // destroySession(). If we clear the C++ plan cache first, the C++ plan is
        // destroyed via ~NativeDynamicShapePlan, and the subsequent releaseGpuIntermediates()
        // call dereferences a dangling pointer → SIGSEGV / heap corruption.
        resetSession();
        clearDynamicShapePlanCache();

        // Rebuild placeholders (DSP path may have consumed them)
        Map<String, INDArray> stdPlaceholders = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : placeholders.entrySet()) {
            INDArray arr = e.getValue();
            if (arr != null && !arr.wasClosed()) {
                stdPlaceholders.put(e.getKey(), arr.dup());
            }
        }

        Map<String, INDArray> standardResults = output(stdPlaceholders, outputArr);
        Map<String, INDArray> standardDups = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : standardResults.entrySet()) {
            if (e.getValue() != null && !e.getValue().isEmpty()) {
                e.getValue().syncToHost();
                standardDups.put(e.getKey(), e.getValue().dup());
            }
        }
        InferenceSession.setDynamicShapePlanEnabled(dspWas);

        // ── Step 3: Compare ─────────────────────────────────────────────
        Map<String, Double> divergences = new LinkedHashMap<>();
        String firstDivergent = null;
        double firstMaxDiff = 0;
        int compared = 0, matched = 0;

        for (String name : outputs) {
            INDArray std = standardDups.get(name);
            INDArray dsp = dspDups.get(name);

            if (std == null || dsp == null || std.isEmpty() || dsp.isEmpty()) continue;
            // Skip non-float types that can't be meaningfully subtracted
            if (!std.dataType().isFPType()) continue;

            compared++;
            dsp.syncToHost();

            if (!Arrays.equals(std.shape(), dsp.shape())) {
                log.error("SHAPE MISMATCH [{}]: standard={} dsp={}",
                        name, Arrays.toString(std.shape()),
                        Arrays.toString(dsp.shape()));
                divergences.put(name, Double.MAX_VALUE);
                if (firstDivergent == null) firstDivergent = name;
                continue;
            }

            INDArray absDiff = Nd4j.math().abs(std.sub(dsp));
            double maxDiff = absDiff.maxNumber().doubleValue();
            absDiff.close();
            if (maxDiff > tolerance) {
                divergences.put(name, maxDiff);
                long flatLen = std.length();
                int preview = (int) Math.min(10, flatLen);
                INDArray stdFlat = std.reshape(new long[]{flatLen});
                INDArray dspFlat = dsp.reshape(new long[]{flatLen});
                // Find position of max difference
                INDArray diffArr = Nd4j.math().abs(std.sub(dsp));
                int maxIdx = Nd4j.argMax(diffArr.reshape(new long[]{diffArr.length()})).getInt(0);
                diffArr.close();
                // Convert flat index to coordinates
                long[] coords = new long[std.rank()];
                long remaining = maxIdx;
                for (int d = std.rank() - 1; d >= 0; d--) {
                    coords[d] = remaining % std.size(d);
                    remaining /= std.size(d);
                }
                log.error("DIVERGENT [{}]: maxDiff={} shape={} maxDiffAt={} stdVal={} dspVal={}",
                        name, maxDiff, Arrays.toString(std.shape()),
                        Arrays.toString(coords),
                        std.getDouble(coords), dsp.getDouble(coords));
                StringBuilder stdVals = new StringBuilder("[");
                StringBuilder dspVals = new StringBuilder("[");
                for (int vi = 0; vi < preview; vi++) {
                    if (vi > 0) { stdVals.append(", "); dspVals.append(", "); }
                    stdVals.append(String.format("%.6f", stdFlat.getDouble(vi)));
                    dspVals.append(String.format("%.6f", dspFlat.getDouble(vi)));
                }
                stdVals.append("]"); dspVals.append("]");
                log.error("  standard[0:{}]: {}", preview, stdVals);
                log.error("  dsp     [0:{}]: {}", preview, dspVals);
                if (firstDivergent == null) {
                    firstDivergent = name;
                    firstMaxDiff = maxDiff;
                }
            } else {
                matched++;
            }
        }

        log.info("compareExecutionPaths: {}/{} matched (tolerance={}), divergent: {}",
                matched, compared, tolerance, divergences.keySet());

        // Cleanup dups
        for (INDArray arr : standardDups.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
        }
        for (INDArray arr : dspDups.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
        }
        for (Map.Entry<String, INDArray> e : stdPlaceholders.entrySet()) {
            INDArray arr = e.getValue();
            if (arr != null && arr.closeable() && !arr.wasClosed() && arr != placeholders.get(e.getKey())) {
                arr.close();
            }
        }

        if (firstDivergent != null) {
            log.warn("compareExecutionPaths: DSP diverges from standard at output '{}' "
                    + "(maxDiff={}, tolerance={}). Total divergent: {}/{}",
                    firstDivergent, firstMaxDiff, tolerance, divergences.size(), compared);
        }

        return divergences;
    }

    /**
     * Compare two DSP execution modes against each other on the same inputs.
     *
     * <p>Compiles and runs the graph with {@code modeA} (reference), then resets and
     * compiles with {@code modeB} (test), then compares every requested output element-wise.
     * Unlike {@link #compareExecutionPaths} which compares DSP vs non-DSP, this method
     * compares two different DSP modes directly.</p>
     *
     * @param placeholders placeholder input arrays (will be dup'd for each run)
     * @param outputs      requested output names
     * @param tolerance    maximum allowed absolute difference per element
     * @param modeA        reference execution mode
     * @param modeB        test execution mode
     * @return map of output name to max absolute difference for divergent outputs
     */
    public Map<String, Double> compareDspModes(
            Map<String, INDArray> placeholders,
            List<String> outputs,
            double tolerance,
            GraphExecutionMode modeA,
            GraphExecutionMode modeB) {

        String[] outputArr = outputs.toArray(new String[0]);

        // ── Step 1: Run modeA (reference) ───────────────────────────────
        // resetSession BEFORE clearDynamicShapePlanCache: the session executor's
        // releaseGpuIntermediates() must run while the C++ plan is still alive.
        resetSession();
        clearDynamicShapePlanCache();
        compileNativeDynamicShapePlan(outputs, modeA, true);

        Map<String, INDArray> phA = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : placeholders.entrySet()) {
            phA.put(e.getKey(), e.getValue().dup());
        }

        Map<String, INDArray> resultA = output(phA, outputArr);
        Map<String, INDArray> dupsA = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : resultA.entrySet()) {
            if (e.getValue() != null && !e.getValue().isEmpty()) {
                e.getValue().syncToHost();
                dupsA.put(e.getKey(), e.getValue().dup());
            }
        }

        // ── Step 2: Run modeB (test) ────────────────────────────────────
        // resetSession BEFORE clearDynamicShapePlanCache: same ordering rationale.
        resetSession();
        clearDynamicShapePlanCache();
        compileNativeDynamicShapePlan(outputs, modeB, true);

        Map<String, INDArray> phB = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : placeholders.entrySet()) {
            phB.put(e.getKey(), e.getValue().dup());
        }

        Map<String, INDArray> resultB = output(phB, outputArr);
        Map<String, INDArray> dupsB = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : resultB.entrySet()) {
            if (e.getValue() != null && !e.getValue().isEmpty()) {
                e.getValue().syncToHost();
                dupsB.put(e.getKey(), e.getValue().dup());
            }
        }

        // ── Step 3: Compare ─────────────────────────────────────────────
        Map<String, Double> divergences = new LinkedHashMap<>();
        String firstDivergent = null;
        double firstMaxDiff = 0;
        int compared = 0, matched = 0;

        for (String name : outputs) {
            INDArray a = dupsA.get(name);
            INDArray b = dupsB.get(name);
            if (a == null || b == null || a.isEmpty() || b.isEmpty()) continue;
            if (!a.dataType().isFPType()) continue;

            compared++;

            if (!Arrays.equals(a.shape(), b.shape())) {
                log.error("SHAPE MISMATCH [{}]: modeA({})={} modeB({})={}",
                        name, modeA, Arrays.toString(a.shape()),
                        modeB, Arrays.toString(b.shape()));
                divergences.put(name, Double.MAX_VALUE);
                if (firstDivergent == null) firstDivergent = name;
                continue;
            }

            INDArray absDiff = Nd4j.math().abs(a.sub(b));
            double maxDiff = absDiff.maxNumber().doubleValue();
            absDiff.close();

            if (maxDiff > tolerance) {
                divergences.put(name, maxDiff);
                INDArray diffArr = Nd4j.math().abs(a.sub(b));
                int maxIdx = Nd4j.argMax(diffArr.reshape(new long[]{diffArr.length()})).getInt(0);
                diffArr.close();
                long[] coords = new long[a.rank()];
                long remaining = maxIdx;
                for (int d = a.rank() - 1; d >= 0; d--) {
                    coords[d] = remaining % a.size(d);
                    remaining /= a.size(d);
                }
                log.error("DIVERGENT [{}]: maxDiff={} shape={} at={} {}Val={} {}Val={}",
                        name, maxDiff, Arrays.toString(a.shape()),
                        Arrays.toString(coords),
                        modeA, a.getDouble(coords), modeB, b.getDouble(coords));
                int preview = (int) Math.min(10, a.length());
                INDArray af = a.reshape(new long[]{a.length()});
                INDArray bf = b.reshape(new long[]{b.length()});
                StringBuilder sa = new StringBuilder("["), sb = new StringBuilder("[");
                for (int vi = 0; vi < preview; vi++) {
                    if (vi > 0) { sa.append(", "); sb.append(", "); }
                    sa.append(String.format("%.6f", af.getDouble(vi)));
                    sb.append(String.format("%.6f", bf.getDouble(vi)));
                }
                sa.append("]"); sb.append("]");
                log.error("  {}[0:{}]: {}", modeA, preview, sa);
                log.error("  {}[0:{}]: {}", modeB, preview, sb);
                if (firstDivergent == null) {
                    firstDivergent = name;
                    firstMaxDiff = maxDiff;
                }
            } else {
                matched++;
            }
        }

        log.info("compareDspModes({} vs {}): {}/{} matched (tolerance={}), divergent: {}",
                modeA, modeB, matched, compared, tolerance, divergences.keySet());

        // Cleanup
        for (INDArray arr : dupsA.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
        }
        for (INDArray arr : dupsB.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
        }
        for (INDArray arr : phA.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
        }
        for (INDArray arr : phB.values()) {
            if (arr != null && arr.closeable() && !arr.wasClosed()) arr.close();
        }

        return divergences;
    }

    @Override
    public void close() {
        log.debug("Closing SameDiff instance");
        // Attributes close()-time native-plan release: how many DeallocatorService-tracked
        // native registrations (plan caches, buffers, every other Deallocatable) and
        // function-instance entries (grad function + any defineFunction sub-graphs) existed
        // right before this close() releases them, so one run can tell whether a given
        // close() actually drove those counts down or left them to GC/LowMemoryReclaim.
        final boolean memDiag = DspDiagnostics.isEnabled(DspDiagnostics.MEMORY);
        final int subFunctionsBefore = memDiag && sameDiffFunctionInstances != null
                ? sameDiffFunctionInstances.size() : -1;
        final int refMapBefore = memDiag ? Nd4j.getDeallocatorService().getReferenceMap().size() : -1;
        closeLastTrainingSession();
        closeAllSessions();
        clearDynamicShapePlanCache();
        freeNativePlanCacheHandle();
        // The grad function built by createGradFunction() (and any other defineFunction
        // sub-graph) is a SEPARATE SameDiff instance with its own InferenceSession,
        // DynamicShapePlanExecutor and native plan cache compiled from this graph (see
        // invalidateAllPlanCaches() above). It shares this instance's data buffers, so only
        // its native plan/session state is released here — never its data buffers, which
        // would double-close buffers this instance is about to close below. Without this,
        // every calculateGradients() call leaves its grad function's native plan cache
        // pinned forever: close() here only ever reached `this`, so the grad function's
        // plan was destroyed only when the grad function itself was GC'd (DspHostMemoryBoundTest).
        closeFunctionInstanceNativePlanResources(Collections.newSetFromMap(new IdentityHashMap<>()));
        trimSessionMemory();
        if (memDiag) {
            DspDiagnostics.record(DspDiagnostics.MEMORY,
                    "SameDiff.close(): subFunctionInstances " + subFunctionsBefore + " -> "
                            + (sameDiffFunctionInstances != null ? sameDiffFunctionInstances.size() : 0)
                            + ", deallocatorRefMap " + refMapBefore + " -> "
                            + Nd4j.getDeallocatorService().getReferenceMap().size());
        }

        // Explicitly close CONSTANT and VARIABLE data buffers. These are marked
        // constant=true during model loading, which causes DeallocatorService to
        // skip them (DeallocatableReference.deallocate checks isConstant). Without
        // explicit cleanup, model weight GPU memory is permanently leaked after close().
        //
        // Iterate the underlying ArrayHolders directly (not SDVariable.getArr()) to
        // guarantee we reach every stored array. Uses removeAllCopies() to detach every device
        // copy from the holder, IdentityHashMap to deduplicate shared DataBuffers across views, and
        // falls back to direct DataBuffer.close() when INDArray.close() is blocked
        // (e.g. sub-view length < buffer length).
        Set<DataBuffer> closedBufferSet = Collections.newSetFromMap(new IdentityHashMap<>());
        int closedCount = 0;
        int errors = 0;

        String[] holderNames = {"constantArrays", "variablesArrays", "eagerArrays"};
        int holderIdx = 0;
        for (ArrayHolder holder : new ArrayHolder[]{ constantArrays, variablesArrays, eagerArrays }) {
            String holderName = holderNames[holderIdx++];
            if (holder == null) continue;
            List<String> names = new ArrayList<>(holder.arrayNames());
            log.debug("SameDiff.close(): holder={} has {} arrays: {}", holderName, names.size(), names);
            for (String name : names) {
                // Every copy the entry holds, not only removeArray()'s: a device-local holder keeps
                // one copy per device, and closing only the calling thread's device copy orphaned
                // the others (ArrayHolder#removeAllCopies).
                List<INDArray> copies;
                try {
                    copies = holder.removeAllCopies(name);
                } catch (Exception e) {
                    log.warn("SameDiff.close(): [{}] removeAllCopies threw, array not freed: {}", name, e.getMessage());
                    errors++;
                    continue;
                }
                if (copies.isEmpty()) {
                    log.debug("SameDiff.close(): [{}] no array after removeAllCopies", name);
                    continue;
                }
                for (INDArray arr : copies) {
                    int outcome = closeHeldArray(name, arr, closedBufferSet);
                    if (outcome == HELD_ARRAY_CLOSED) closedCount++;
                    else if (outcome == HELD_ARRAY_NOT_FREED) errors++;
                }
            }
        }
        if (errors > 0) {
            log.warn("SameDiff.close(): freed {} arrays ({} unique buffers), {} could not be freed",
                    closedCount, closedBufferSet.size(), errors);
        } else {
            log.debug("SameDiff.close(): freed {} arrays ({} unique buffers)", closedCount, closedBufferSet.size());
        }

        // Always trim pool after close — even when closedBuffers == 0.
        // cudaFreeAsync only returns memory to the pool's reserved bucket, not the driver.
        // Without this trim, ~3 GB of model weights per config accumulate as
        // pool-reserved-but-idle memory, causing OOM when running multiple configs sequentially.
        trimSessionMemory();
    }

    /** {@link #closeHeldArray} outcomes. */
    private static final int HELD_ARRAY_CLOSED = 1;
    private static final int HELD_ARRAY_SKIPPED = 0;
    private static final int HELD_ARRAY_NOT_FREED = -1;

    /**
     * Close one array a holder entry owned at {@link #close()}: the INDArray when it can be closed,
     * else its data buffer directly (views whose INDArray.close() is blocked by sub-view length
     * checks). Already-closed arrays, buffers another copy already closed, and the shared
     * Nd4j.empty() singleton are skipped.
     */
    private static int closeHeldArray(String name, INDArray arr, Set<DataBuffer> closedBufferSet) {
        if (arr == null) return HELD_ARRAY_SKIPPED;
        if (arr.wasClosed()) {
            log.debug("SameDiff.close(): [{}] arr.wasClosed()=true, skipping", name);
            return HELD_ARRAY_SKIPPED;
        }
        // Nd4j.empty(dtype) is a process-wide cached singleton (ops such as
        // DotProductAttentionV2 register it as the constant for an absent optional
        // input). This graph does not own it: closing its buffer would break every
        // other graph and every later Nd4j.empty() caller.
        if (arr.isEmpty() && arr == Nd4j.empty(arr.dataType())) {
            log.debug("SameDiff.close(): [{}] is the shared Nd4j.empty({}) singleton, skipping",
                    name, arr.dataType());
            return HELD_ARRAY_SKIPPED;
        }

        DataBuffer data = null;
        try { data = arr.data(); } catch (Exception ignored) {}

        if (data != null && data.wasClosed()) {
            log.debug("SameDiff.close(): [{}] data.wasClosed()=true, skipping", name);
            return HELD_ARRAY_SKIPPED;
        }

        log.debug("SameDiff.close(): [{}] arr.closeable={} data.isConstant={} data.wasClosed={}",
                name,
                arr.closeable(),
                data != null ? data.isConstant() : "null",
                data != null ? data.wasClosed() : "null");

        // Try the full INDArray close path first
        try {
            if (data != null) data.setConstant(false);
            arr.setCloseable(true);
            boolean closeableAfter = arr.closeable();
            log.debug("SameDiff.close(): [{}] after setConstant(false)+setCloseable(true): arr.closeable()={} data.isConstant={}",
                    name, closeableAfter, data != null ? data.isConstant() : "null");
            if (closeableAfter) {
                arr.close();
                boolean wasClosed = arr.wasClosed();
                log.debug("SameDiff.close(): [{}] after arr.close(): arr.wasClosed()={}", name, wasClosed);
                if (wasClosed) {
                    if (data != null) closedBufferSet.add(data);
                    return HELD_ARRAY_CLOSED;
                }
            }
        } catch (Exception e) {
            log.debug("SameDiff.close(): [{}] exception in primary path: {}", name, e.getMessage());
            // Fall through to direct buffer close
        }

        // Fallback: close the data buffer directly (handles views whose
        // INDArray.close() is blocked by sub-view length checks)
        if (data != null && !data.wasClosed() && closedBufferSet.add(data)) {
            try {
                data.setConstant(false);
                data.close();
                boolean wasClosedData = data.wasClosed();
                log.debug("SameDiff.close(): [{}] fallback data.close(): data.wasClosed()={}", name, wasClosedData);
                return wasClosedData ? HELD_ARRAY_CLOSED : HELD_ARRAY_SKIPPED;
            } catch (Exception e) {
                log.warn("SameDiff.close(): [{}] fallback close failed, buffer not freed: {}", name, e.getMessage());
                return HELD_ARRAY_NOT_FREED;
            }
        }
        log.debug("SameDiff.close(): [{}] fallback skipped: data={} data.wasClosed={} inSet={}",
                name, data != null ? "non-null" : "null",
                data != null ? data.wasClosed() : "null",
                data != null ? closedBufferSet.contains(data) : "null");
        return HELD_ARRAY_SKIPPED;
    }

    /**
     * Convert all the specified variables to constants. This is equivalent to "freezing" the variables so that their values
     * won't be changed by further training.<br>
     * This can only be done for variables and placeholders, not ARRAY type variables (which are usually network activations).
     * As constants, these variables will no longer be modified by any subsequent training.<br>
     * See also: {@link VariableType}
     *
     * @param variables Variables to convert to constants
     */
    public void convertToConstants(List<SDVariable> variables) {
        convertToConstants(variables,true);
    }

    /**
     * Convert all the specified variables to constants. This is equivalent to "freezing" the variables so that their values
     * won't be changed by further training.<br>
     * This can only be done for variables and placeholders, not ARRAY type variables (which are usually network activations).
     * As constants, these variables will no longer be modified by any subsequent training.<br>
     * See also: {@link VariableType}
     *
     * @param variables Variables to convert to constants
     * @param recreateGradFunction whether to recreate the grad function or not
     */
    public void convertToConstants(List<SDVariable> variables,boolean recreateGradFunction) {
        if (variables.size() == 0)
            return;
        boolean allConst = true;
        for (SDVariable variable : variables) {
            if (variable.getVariableType() != VariableType.CONSTANT) {
                allConst = false;
                Preconditions.checkState(variable.getVariableType() != VariableType.ARRAY, "Cannot convert variable of type ARRAY to a constant: %s", variable);
            }
        }
        if (allConst) {
            return; //No op
        }

        //Remove all sessions in case they have any cached arrays/state
        closeAllSessions();

        //If gradient function has been defined, remove it (so it will be recreated later)
        if(recreateGradFunction)
            invalidateGradFunction();

        for (SDVariable variable : variables) {
            String n = variable.name();
            INDArray arr = variable.getArr();
            Preconditions.checkNotNull(arr, "Could not get array for variable %s: if this is a placeholder, use SDVariable.setArray before converting", variable);
            arr = Nd4j.getDeallocatorService().registerPendingConstant(arr);
            try {
                if (arr.data() != null) {
                    arr.data().setConstant(true);
                }
                if (arr.shapeInfoDataBuffer() != null) {
                    arr.shapeInfoDataBuffer().setConstant(true);
                }
                arr.setCloseable(false);
            } finally {
                Nd4j.getDeallocatorService().releasePendingConstant(arr);
            }
            constantArrays.setArray(n, arr);   //DeviceLocal with delayed initialization, in case we don't actually need multiple threads
            variablesArrays.removeArray(n);
            if (!placeholdersPerThread.isEmpty()) {
                for (Map<String, INDArray> m : placeholdersPerThread.values()) {
                    m.remove(n);
                }
            }

            variable.setVariableType(VariableType.CONSTANT);
        }


        if (trainingConfig != null && initializedTraining) {
            //Remove updater state for now constant variables
            for (SDVariable v : variables) {
                GradientUpdater gu = updaterMap.remove(v.name());
                Map<String, INDArray> m = gu == null ? null : gu.getState();
                if (m != null) {
                    for (INDArray arr : m.values()) {
                        if (arr.closeable())
                            arr.close();
                    }
                }

                //Also check dataset feature/label mapping -  remove any placeholders here...
                if (trainingConfig.getDataSetFeatureMapping() != null && trainingConfig.getDataSetFeatureMapping().contains(v.name())) {
                    List<String> newFM = new ArrayList<>(trainingConfig.getDataSetFeatureMapping());    //New list in case of immutable list
                    newFM.remove(v.name());
                    trainingConfig.setDataSetFeatureMapping(newFM);
                }

                if (trainingConfig.getDataSetLabelMapping() != null && trainingConfig.getDataSetLabelMapping().contains(v.name())) {
                    List<String> newLM = new ArrayList<>(trainingConfig.getDataSetLabelMapping());
                    newLM.remove(v.name());
                    trainingConfig.setDataSetLabelMapping(newLM);
                }

                if (trainingConfig.getDataSetFeatureMaskMapping() != null && trainingConfig.getDataSetFeatureMaskMapping().contains(v.name())) {
                    List<String> newFMM = new ArrayList<>(trainingConfig.getDataSetFeatureMaskMapping());
                    newFMM.remove(v.name());
                    trainingConfig.setDataSetFeatureMaskMapping(newFMM);
                }

                if (trainingConfig.getDataSetLabelMaskMapping() != null && trainingConfig.getDataSetLabelMaskMapping().contains(v.name())) {
                    List<String> newLMM = new ArrayList<>(trainingConfig.getDataSetLabelMaskMapping());
                    newLMM.remove(v.name());
                    trainingConfig.setDataSetLabelMaskMapping(newLMM);
                }
            }
        }
    }

    /**
     * Convert the specified variable to a VARIABLE type SDVariable.<br>
     * This can only be done for constants and placeholders, not ARRAY type variables (which are usually network activations).
     * As a variable, this variable will modified during any subsequent training.<br>
     * See also: {@link VariableType}
     *
     * @return This variable (now a variable type SDVariable)
     */
    public SDVariable convertToVariable(@NonNull SDVariable constant) {
        Preconditions.checkState(constant.dataType().isFPType(), "Only floating point SDVariables can be converted to variables," +
                " datatype of %s is %s", constant.name(), constant.dataType());
        convertToVariables(Collections.singletonList(constant));
        return constant;
    }

    /**
     * Convert the specified variables to VARIABLE type SDVariables.<br>
     * This can only be done for constants and placeholders, not ARRAY type variables (which are usually network activations).
     * As variables, this variable will modify during any subsequent training.<br>
     * See also: {@link VariableType}
     */
    public void convertToVariables(@NonNull List<SDVariable> constants) {
        if (constants.size() == 0)
            return;
        boolean allConst = true;
        for (SDVariable variable : constants) {
            if (variable.getVariableType() != VariableType.VARIABLE) {
                allConst = false;
            }
            Preconditions.checkState(variable.getVariableType() != VariableType.ARRAY, "Cannot convert variable of type ARRAY to a variable: %s", variable);
        }
        if (allConst) {
            return; //No op
        }

        //Remove all sessions in case they have any cached arrays/state
        closeAllSessions();

        //If gradient function has been defined, remove it (so it will be recreated later)
        invalidateGradFunction();

        for (SDVariable variable : constants) {
            String n = variable.name();
            INDArray arr = variable.getArr();
            Preconditions.checkNotNull(arr, "Could not get array for variable %s: if this is a placeholder, use SDVariable.setArray before converting", variable);

            variablesArrays.setArray(n, arr);  //DeviceLocal with delayed initialization, in case we don't actually need multiple threads
            constantArrays.removeArray(n);
            if (!placeholdersPerThread.isEmpty()) {
                for (Map<String, INDArray> m : placeholdersPerThread.values()) {
                    m.remove(n);
                }
            }

            variable.setVariableType(VariableType.VARIABLE);
        }


        //For training: need to add new updater state
        if (trainingConfig != null && initializedTraining) {
            //Add updater state for this variable: updaterState, updaterViews, updaterMap
            for (SDVariable v : constants) {
                if (!updaterMap.containsKey(v.name())) {
                    //Create new updater state
                    INDArray arr = v.getArr();
                    long thisSize = trainingConfig.getUpdater().stateSize(arr.length());
                    if (thisSize > 0) {
                        INDArray stateArr = Nd4j.create(arr.dataType(), 1, thisSize);
                        GradientUpdater u = trainingConfig.getUpdater().instantiate(stateArr, false);
                        u.setStateViewArray(stateArr, arr.shape(), arr.ordering(), true);                       //TODO eventually this should be 1 call...
                        updaterMap.put(v.name(), u);
                    } else {
                        GradientUpdater u = trainingConfig.getUpdater().instantiate((INDArray) null, true);
                        updaterMap.put(v.name(), u);
                    }
                }
            }
        }
    }

    /**
     * Convert the datatypes of the specified constants, placeholders and variables.<br>
     * After conversion, the downstream datatypes are changed.
     * For example, {@code z(float) = x(float)+y(float)}, changing both x and y to double results in {@code z(double) = x(double)+y(double)}
     * without doing anything to change z's datatype directly (z datatype is inferred from x + y + add op).<br>
     * ARRAY type SDVariables cannot be converted directly, as their datatypes are determined by the function +
     * input datatypes.<br>
     * Note that this method should be used with caution: incorrect datatype modifications may leave your network
     * in an incorrect state. For example, {@code op(x(float),y(float)) -> op(x(double),y(float))} may not be
     * supported by all ops.
     *
     * @param dataTypeMap Map of SDVariables to change the datatype for. Key = SDVariable name, Value = new datatype
     */
    public void convertDataTypes(@NonNull Map<String, DataType> dataTypeMap) {
        if (dataTypeMap.isEmpty())
            return;

        //First: check these are all either constants, variables or placeholders.
        for (Map.Entry<String, DataType> e : dataTypeMap.entrySet()) {
            String s = e.getKey();
            Preconditions.checkState(variables.containsKey(s), "Cannot change datatype of variable \"%s\": No variable with this name exists", s);
            SDVariable v = variables.get(s).getVariable();
            Preconditions.checkState(v.getVariableType() != VariableType.ARRAY, "Cannot change datatype of ARRAY type variable \"%s\": " +
                    "datatype of ARRAY type variables is determined by the datatypes of their inputs plus corresponding ");
            if (v.getVariableType() != VariableType.PLACEHOLDER) {
                //Can't convert constant or variable between numerical and non-numerical type (not possible to cast)
                Preconditions.checkState(v.dataType().isNumerical() == e.getValue().isNumerical(), "Cannot convert variables between numerical " +
                        "and non-numerical types: attempting to convert variable \"%s\" from %s to %s", e.getKey(), v.dataType(), e.getValue());
            }
        }

        boolean anyChanged = false;
        for (Map.Entry<String, DataType> e : dataTypeMap.entrySet()) {
            String s = e.getKey();
            DataType d = e.getValue();
            SDVariable v = variables.get(s).getVariable();
            if (v.dataType() == d)
                continue;   //No-op

            v.setDataType(d);

            switch (v.getVariableType()) {
                case VARIABLE:
                    INDArray arr = variablesArrays.removeArray(e.getKey());
                    INDArray newArr = arr.castTo(d);
                    variablesArrays.setArray(e.getKey(), newArr);  //DeviceLocal with delayed initialization, in case we don't actually need multiple threads
                    break;
                case CONSTANT:
                    INDArray arr2 = constantArrays.removeArray(e.getKey());
                    INDArray newArr2 = arr2.castTo(d);
                    newArr2 = Nd4j.getDeallocatorService().registerPendingConstant(newArr2);
                    try {
                        if (newArr2.data() != null) {
                            newArr2.data().setConstant(true);
                        }
                        if (newArr2.shapeInfoDataBuffer() != null) {
                            newArr2.shapeInfoDataBuffer().setConstant(true);
                        }
                        newArr2.setCloseable(false);
                    } finally {
                        Nd4j.getDeallocatorService().releasePendingConstant(newArr2);
                    }
                    constantArrays.setArray(e.getKey(), newArr2);  //DeviceLocal with delayed initialization, in case we don't actually need multiple threads
                    break;
                case PLACEHOLDER:
                    Map<String, INDArray> m = placeholdersPerThread.get(Thread.currentThread().getId());
                    if (m != null && m.containsKey(e.getKey())) {
                        m.put(e.getKey(), m.get(e.getKey()).castTo(d));
                    }
                    break;
                case ARRAY:
                default:
                    throw new IllegalStateException("Cannot convert array type variable");  //Should never happen
            }


            anyChanged = true;
        }

        if (anyChanged) {
            closeAllSessions();

            //Recalculate datatypes of outputs, and dynamically update them
            Set<String> allSeenOps = new HashSet<>();
            Queue<String> queueOps = new LinkedList<>();

            for(String s : dataTypeMap.keySet()) {
                Variable v = variables.get(s);
                v.getVariable().setDataType(dataTypeMap.get(s));
                List<String> inToOp = v.getInputsForOp();
                if(inToOp != null){
                    for(String op : inToOp) {
                        if (!allSeenOps.contains(op)) {
                            allSeenOps.add(op);
                            queueOps.add(op);
                        }
                    }
                }
            }

            while(!queueOps.isEmpty()) {
                String op = queueOps.remove();
                SameDiffOp o = ops.get(op);
                List<String> inVars = o.getInputsToOp();
                List<DataType> inDTypes = new ArrayList<>();
                boolean hasUnknownInput = false;
                if(inVars != null) {
                    for (String s : inVars) {
                        SDVariable v = variables.get(s).getVariable();
                        DataType dt = v.dataType();
                        if (dt == null || dt == DataType.UNKNOWN) {
                            // Dtype-less variable (e.g. a graph-rewrite/dup artifact whose array
                            // was never bound). Propagating UNKNOWN into calculateOutputDataTypes
                            // makes dtype-sensitive ops (mmul, etc.) throw; execution resolves
                            // real dtypes when arrays are bound, so leave this op's declared
                            // outputs untouched and keep the walk going.
                            hasUnknownInput = true;
                            break;
                        }
                        inDTypes.add(dt);
                    }
                }
                if (hasUnknownInput) {
                    continue;
                }
                List<DataType> outDtypes = o.getOp().calculateOutputDataTypes(inDTypes);
                List<String> outVars = o.getOutputsOfOp();
                for( int i = 0; i < outVars.size(); i++) {
                    String varName = outVars.get(i);
                    Variable var = variables.get(varName);
                    SDVariable v = var.getVariable();
                    v.setDataType(outDtypes.get(i));

                    //Also update queue
                    if(var.getInputsForOp() != null){
                        for(String opName : var.getInputsForOp()){
                            if(!allSeenOps.contains(opName)){
                                allSeenOps.add(opName);
                                queueOps.add(opName);
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * Rename the specified variable to the new name.
     * Note here we also specify the op.
     * Sometimes, ops have multiple outputs and after the first rename of the variable
     * we lose the reference to the correct op to modify.
     * @param opToReName  the op to rename
     * @param from The variable to rename - this variable must exist
     * @param to   The new name for the variable - no variable with this name must already exist
     */
    public void renameVariable(SameDiffOp opToReName,String from, String to) {
        if(from.equals(to)) {
            return;
        }
        if(!variables.containsKey(from)) {
            log.debug("Failed to rename variable {} to {}, no variable found", from, to);
            return;
        }
        Preconditions.checkState(variables.containsKey(from), "Cannot rename variable \"%s\": no variable with this name exists", from);
        Preconditions.checkState(!variables.containsKey(to), "Cannot rename variable \"%s\" to name \"%s\": a variable with name \"%s\" already exists", from, to, to);

        // Compiled plans address variables by name: a renamed graph needs new ones. A session
        // reuses its own plan and DAGs while the requested outputs match, so they go too; the
        // sessions themselves stay, as do the outputs they returned.
        dynamicShapePlanCache.clear();
        for (InferenceSession session : sessions.values()) {
            session.invalidateCompiledGraph();
        }

        Variable v = variables.get(from);
        v.setName(to);
        v.getVariable().setVarName(to);
        if (v.getInputsForOp() != null) {
            for (String opName : v.getInputsForOp()) {
                SameDiffOp op = ops.get(opName);
                if(op != null) {
                    List<String> newInputs = new ArrayList<>(op.getInputsToOp());
                    while (newInputs.contains(from)) {
                        newInputs.set(newInputs.indexOf(from), to);
                    }

                    op.setInputsToOp(newInputs);
                }

            }
        }

        if (v.getControlDepsForOp() != null) {
            for (String opName : v.getControlDepsForOp()) {
                SameDiffOp op = ops.get(opName);
                if(op != null) {
                    List<String> newCDs = new ArrayList<>(op.getControlDeps());
                    while (newCDs.contains(from)) {
                        newCDs.set(newCDs.indexOf(from), to);
                    }
                    op.setControlDeps(newCDs);
                }

            }
        }

        if (v.getControlDepsForVar() != null) {
            for (String varName : v.getControlDepsForVar()) {
                Variable var = variables.get(varName);
                List<String> newCDs = new ArrayList<>(var.getControlDeps());
                while (newCDs.contains(from)) {
                    newCDs.set(newCDs.indexOf(from), to);
                }
                var.setControlDeps(newCDs);
            }
        }

        if (v.getControlDeps() != null) {
            for (String varName : v.getControlDeps()) {
                Variable var = variables.get(varName);
                List<String> newCDsFor = new ArrayList<>(var.getControlDepsForVar());
                while (newCDsFor.contains(from)) {
                    newCDsFor.set(newCDsFor.indexOf(from), to);
                }
                var.setControlDepsForVar(newCDsFor);
            }
        }

        if (v.getOutputOfOp() != null) {
            SameDiffOp op = ops.get(v.getOutputOfOp());
            List<String> newOuts = new ArrayList<>(op.getOutputsOfOp());
            while (newOuts.contains(from)) {
                newOuts.set(newOuts.indexOf(from), to);
            }
            op.setOutputsOfOp(newOuts);
        }

        variables.remove(from);
        variables.put(to, v);

        if(v.getVariable().getVariableType() == VariableType.CONSTANT && constantArrays.hasArray(from)) {
            constantArrays.rename(from, to);
        }

        if(v.getVariable().getVariableType() == VariableType.VARIABLE && variablesArrays.hasArray(from)) {
            variablesArrays.rename(from, to);
        }

        if(v.getVariable().getVariableType() == VariableType.PLACEHOLDER) {
            for(Map<String,INDArray> e : placeholdersPerThread.values()){
                //Not really thread safe - but renaming variables during execution in other threads can never be thread safe :)
                if(e != null && e.containsKey(from)){
                    INDArray arr = e.remove(from);
                    e.put(to, arr);
                }
            }
        }

        if (trainingConfig != null) {
            if (trainingConfig.getDataSetFeatureMapping() != null && trainingConfig.getDataSetFeatureMapping().contains(from)) {
                List<String> l = new ArrayList<>(trainingConfig.getDataSetFeatureMapping());
                while (l.contains(from)) {
                    l.set(l.indexOf(from), to);
                }
                trainingConfig.setDataSetFeatureMapping(l);
            }

            if (trainingConfig.getDataSetLabelMapping() != null && trainingConfig.getDataSetLabelMapping().contains(from)) {
                List<String> l = new ArrayList<>(trainingConfig.getDataSetLabelMapping());
                while (l.contains(from)) {
                    l.set(l.indexOf(from), to);
                }
                trainingConfig.setDataSetLabelMapping(l);
            }

            if (trainingConfig.getDataSetFeatureMaskMapping() != null && trainingConfig.getDataSetFeatureMaskMapping().contains(from)) {
                List<String> l = new ArrayList<>(trainingConfig.getDataSetFeatureMaskMapping());
                while (l.contains(from)) {
                    l.set(l.indexOf(from), to);
                }
                trainingConfig.setDataSetFeatureMaskMapping(l);
            }

            if (trainingConfig.getDataSetLabelMaskMapping() != null && trainingConfig.getDataSetLabelMaskMapping().contains(from)) {
                List<String> l = new ArrayList<>(trainingConfig.getDataSetLabelMaskMapping());
                while (l.contains(from)) {
                    l.set(l.indexOf(from), to);
                }

                trainingConfig.setDataSetLabelMaskMapping(l);
            }

        }

        for (SameDiff sd : sameDiffFunctionInstances.values()) {
            if (sd.hasVariable(from)) {
                sd.renameVariable(from, to);
            }
        }

        //Check losses:
        if(lossVariables.contains(from)) {
            int idx = lossVariables.indexOf(from);
            lossVariables.set(idx, to);
        }

        if(eagerMode && eagerArrays.hasArray(from)) {
            eagerArrays.rename(from,to);
        }


    }


    /**
     * Rename the specified variable to the new name.
     *
     * @param from The variable to rename - this variable must exist
     * @param to   The new name for the variable - no variable with this name must already exist
     */
    public void renameVariable(String from, String to) {
        SameDiffOp op = ops.containsKey(stripVarSuffix(from)) ? ops.get(stripVarSuffix(from))
                : null;
        renameVariable(op,from,to);
    }


    /**
     * Remove an argument for a function. Note that if this function does not contain the argument, it will just be a no op.
     *
     * @param varName  the variable name to remove
     * @param function the function to remove the argument from
     */
    public void removeArgFromOp(String varName, DifferentialFunction function) {
        val args = function.args();

        for (int i = 0; i < args.length; i++) {
            if (args[i].name().equals(varName)) {
                /**
                 * Since we are removing the variable reference
                 * from the arguments we need to  update both
                 * the reverse and forward arguments.
                 */
                List<String> reverseArgs = ops.get(function.getOwnName()).getInputsToOp();
                val newArgs = new ArrayList<String>(args.length - 1);
                for (int arg = 0; arg < args.length; arg++) {
                    if (!reverseArgs.get(arg).equals(varName)) {
                        newArgs.add(reverseArgs.get(arg));
                    }
                }

                ops.get(function.getOwnName()).setInputsToOp(newArgs);
                break;
            }
        }

        variables.get(varName).getInputsForOp().remove(function.getOwnName());
    }

    /**
     * Get the variable based on the opName
     *
     * @param name the opName of the variable
     * @return the variable instance if there is one
     */
    public SDVariable getVariable(String name) {
        if(name.endsWith(":0") && !variables.containsKey(name) && variables.containsKey(name.replaceAll(":0",""))) {
            return variables.get(name.replace(":0","")).getVariable();
        } else if(!name.endsWith(":0") && variables.containsKey(name + ":0")) {
            return variables.get(name + ":0").getVariable();
        }

        Variable v = variables.get(name);
        return v == null ? null : v.getVariable();
    }

    public boolean hasVariable(String name) {
        return variables.containsKey(name);
    }

    // =========================================================================
    // Device Pinning API (scoped per SameDiff instance so models never collide)
    // =========================================================================

    private volatile transient DevicePinningManager variablePinnings = new DevicePinningManager();

    private DevicePinningManager variablePinnings() {
        DevicePinningManager mgr = variablePinnings;
        if (mgr == null) {
            synchronized (this) {
                mgr = variablePinnings;
                if (mgr == null) {
                    mgr = new DevicePinningManager();
                    variablePinnings = mgr;
                }
            }
        }
        return mgr;
    }

    /**
     * Pin a variable to a specific device ID.
     * This prevents the variable from being migrated to other devices during execution.
     * Useful for keeping model weights on a specific GPU in multi-GPU setups.
     *
     * @param variableName Name of the variable to pin
     * @param deviceId Target device ID
     * @return this SameDiff instance for chaining
     */
    public SameDiff pinVariable(String variableName, int deviceId) {
        if (variableName != null && !variableName.isEmpty()) {
            variablePinnings().pin(variableName, deviceId);
        }
        return this;
    }

    /**
     * Pin a variable with a specific policy.
     *
     * @param variableName Name of the variable to pin
     * @param policy Pin policy (STICKY, FOLLOW_THREAD, or EXPLICIT)
     * @return this SameDiff instance for chaining
     */
    public SameDiff pinVariable(String variableName, DevicePinPolicy policy) {
        if (variableName != null && !variableName.isEmpty()) {
            variablePinnings().pin(variableName, policy);
        }
        return this;
    }

    /**
     * Pin a variable to stay on its current device (STICKY policy).
     *
     * @param variableName Name of the variable to pin
     * @return this SameDiff instance for chaining
     */
    public SameDiff pinVariableSticky(String variableName) {
        return pinVariable(variableName, DevicePinPolicy.STICKY);
    }

    /**
     * Pin a variable to follow the current thread's device (FOLLOW_THREAD policy).
     *
     * @param variableName Name of the variable to pin
     * @return this SameDiff instance for chaining
     */
    public SameDiff pinVariableFollowThread(String variableName) {
        return pinVariable(variableName, DevicePinPolicy.FOLLOW_THREAD);
    }

    /**
     * Remove pinning for a variable.
     *
     * @param variableName Name of the variable to unpin
     * @return this SameDiff instance for chaining
     */
    public SameDiff unpinVariable(String variableName) {
        if (variableName != null && !variableName.isEmpty()) {
            variablePinnings().unpin(variableName);
        }
        return this;
    }

    /**
     * Get the pinning status for a variable.
     *
     * @param variableName Name of the variable
     * @return DevicePinning record if pinned, null otherwise
     */
    public DevicePinning getVariablePinning(String variableName) {
        if (variableName == null || variableName.isEmpty()) {
            return null;
        }
        return variablePinnings().getPinning(variableName);
    }

    /**
     * Pin all variables in the graph to their current devices (STICKY policy).
     * This is useful before DSP compilation to ensure stable device placement.
     *
     * @return this SameDiff instance for chaining
     */
    public SameDiff pinAllVariablesSticky() {
        for (String varName : variables.keySet()) {
            pinVariableSticky(varName);
        }
        return this;
    }

    /**
     * Clear all variable pinnings for this SameDiff instance.
     *
     * @return this SameDiff instance for chaining
     */
    public SameDiff clearAllVariablePinnings() {
        variablePinnings().clear();
        return this;
    }


    /**
     * Get the gradient for the variable with the specified name.<br>
     * The gradient variable is the variable that represents the derivative of the loss function with respect
     * to the output of this variable. I.e., if this variable is X and loss function is L, then gradient() returns the
     * variable representing dL/dX<br>
     * Note that only floating point variables can have gradients.<br>
     * Note also that a gradient may not yet be defined, and/or if no loss function variables have been set.<br>
     * You can set the loss function variables using {@link SameDiff#setLossVariables(String...)} and then create the
     * gradient functions using {@link SameDiff#createGradFunction()}. Alternatively, the gradient function will be
     * created automatically when training is performed.
     *
     * @param varName the vertex id
     * @return the gradient for this variable or null
     */
    public SDVariable getGradForVariable(String varName) {
        Preconditions.checkState(variables.containsKey(varName), "No variable with name \"%s\" exists", varName);
        // Gradients are placed in the inner "grad" function SameDiff instance when one exists.
        // Check the inner "grad" function first so differentiating a gradient graph (higher-order
        // differentiation) returns the newly computed higher-order gradient rather than this
        // instance's own lower-order gradient.
        if (sameDiffFunctionInstances.containsKey(GRAD_FN_KEY)) {
            SameDiff gradFn = sameDiffFunctionInstances.get(GRAD_FN_KEY);
            if (gradFn.variables.containsKey(varName)) {
                return gradFn.variables.get(varName).getGradient();
            }
            return null;
        }
        if (variables.containsKey(varName) && variables.get(varName).getGradient() != null) {
            return variables.get(varName).getGradient();
        }
        return null;
    }

    /**
     * Determine if the specified variable has a gradient with respect to the current loss. Note that:
     * (a) Non-floating-point variables (integer, string, etc) will never have gradients<br>
     * (b) This method will return false if no gradient function has been created yet. See {@link SameDiff#createGradFunction()}
     * and {@link SameDiff#setLossVariables(String...)}<br>
     * (c) Floating point variables may not have any gradient if the specified loss variables does not depend on the
     * specified variable at all. In this case, "no gradient" for floating point is equivalent to "always 0"<br>
     *
     * @param varName Name of the variable to check the existence of a gradient variable for
     * @return True if a gradient variable exists for the specified variable, for the current loss
     */
    public boolean variableHasGradient(String varName) {
        Preconditions.checkState(variables.containsKey(varName), "No variable with name \"%s\" exists", varName);
        SDVariable v = getVariable(varName);
        if (!v.dataType().isFPType() || v.isConstant())
            return false;

        return getGradForVariable(varName) != null;
    }


    /**
     * Assign a SDVariable to represent the gradient of the SDVariable with the specified name
     *
     * @param variableName the variable name to assign the gradient variable for
     * @param variable     the gradient variable
     */
    public void setGradientForVariableName(String variableName, SDVariable variable) {
        Preconditions.checkState(variables.containsKey(variableName), "No variable exists with name \"%s\"", variableName);
        if (variable == null) {
            throw new ND4JIllegalStateException("Unable to set null gradient for variable name " + variableName);
        }
        variables.get(variableName).setGradient(variable);
    }

    /**
     * Get the gradient for the variable with the specified variable name.
     * All gradient functions are obtained from the results of the execBackwards call.
     *
     * @param varName the variable name to get the gradient variable for.
     * @return The gradient variable for the specified variable
     */
    public SDVariable grad(String varName) {
        if (!sameDiffFunctionInstances.containsKey(GRAD_FN_KEY)) {
            createGradFunction();
        }

        SameDiff grad = getFunction(GRAD_FN_KEY);
        SDVariable var = grad.getVariable(varName);
        return getFunction(GRAD_FN_KEY).getGradForVariable(var.name());
    }


    public SDVariable[] dynamic(String name,
                                List<SDVariable> inputs,
                                List<Long> iArgs,
                                List<Double> tArgs,
                                List<DataType> dArgs,
                                List<Boolean> bArgs,
                                List<String> sArgs) {
        try {
            DifferentialFunction out = DifferentialFunctionClassHolder.getInstance().getInstance(name).getClass().newInstance();
            out.setSameDiff(this);
            out.setInstanceId();

            addArgsFor(inputs,out);
            if(out instanceof CustomOp) {
                CustomOp customOp = (CustomOp) out;
                if(bArgs != null && !bArgs.isEmpty()) {
                    customOp.addBArgument(Booleans.toArray(bArgs));
                }

                if(tArgs != null && !tArgs.isEmpty()) {
                    customOp.addTArgument(Doubles.toArray(tArgs));
                }

                if(iArgs != null && !iArgs.isEmpty()) {
                    customOp.addIArgument(Ints.toArray(iArgs));
                }

                if(sArgs != null && !sArgs.isEmpty()) {
                    customOp.addSArgument(sArgs.toArray(new String[sArgs.size()]));
                }

                if(dArgs != null && !dArgs.isEmpty()) {
                    customOp.addDArgument(dArgs.toArray(new DataType[dArgs.size()]));
                }



            }

            return out.outputVariables();


        } catch (InstantiationException e) {
            throw new RuntimeException(e);
        } catch (IllegalAccessException e) {
            throw new RuntimeException(e);
        }



    }


    /**
     * Create a new double scalar (rank 0) SDVariable with the specified value
     *
     * @param name  Name of the SDVariable
     * @param value Value to initialize the variable with
     * @return SDVariable
     */
    public SDVariable scalar(String name, double value) {
        return var(name, Nd4j.scalar(value));

    }

    /**
     * Create a new float scalar (rank 0) SDVariable with the specified value
     *
     * @param name  Name of the SDVariable
     * @param value Value to initialize the variable with
     * @return SDVariable
     */
    public SDVariable scalar(String name, float value) {
        return var(name, Nd4j.scalar(value));

    }

    /**
     * Create a new integer scalar (rank 0) SDVariable with the specified value
     *
     * @param name  Name of the SDVariable
     * @param value Value to initialize the variable with
     * @return SDVariable
     */
    public SDVariable scalar(String name, int value) {
        return var(name, Nd4j.scalar(value));

    }

    /**
     * Create a new long scalar (rank 0) SDVariable with the specified value
     *
     * @param name  Name of the SDVariable
     * @param value Value to initialize the variable with
     * @return SDVariable
     */
    public SDVariable scalar(String name, long value) {
        return var(name, Nd4j.scalar(value));

    }

    /**
     * Create a new scalar (rank 0) SDVariable with the specified value and datatype
     *
     * @param name     Name of the SDVariable
     * @param dataType Data type of the scalar
     * @param value    Value to initialize the variable with
     * @return SDVariable
     */
    public SDVariable scalar(String name, DataType dataType, Number value) {
        return var(name, Nd4j.scalar(dataType, value));

    }

    /**
     * Create a new double scalar constant (rank 0) with the specified value.<br>
     * Constants are not modified by training/backprop. See {@link VariableType} for more details.
     *
     * @param value Value to initialize the constant with
     * @return SDVariable
     */
    public SDVariable constant(double value) {
        return constant(null, value);
    }

    /**
     * Create a new double scalar constant (rank 0) with the specified value
     *
     * @param name  Name of the SDVariable
     * @param value Value to initialize the constant with
     * @return SDVariable
     */
    public SDVariable constant(String name, double value) {
        return constant(name, Nd4j.constantScalar(value));

    }

    /**
     * Create a new float scalar constant (rank 0) with the specified value<br>
     * Constants are not modified by training/backprop. See {@link VariableType} for more details.
     *
     * @param value Value to initialize the constant with
     * @return SDVariable
     */
    public SDVariable constant(float value) {
        return constant(null, value);
    }

    /**
     * Create a new float scalar constant (rank 0) with the specified value
     *
     * @param name  Name of the SDVariable
     * @param value Value to initialize the constant with
     * @return SDVariable
     */
    public SDVariable constant(String name, float value) {
        return constant(name, Nd4j.constantScalar(value));

    }

    /**
     * Create a new integer scalar constant (rank 0) with the specified value
     *
     * @param value Value to initialize the constant with
     */
    public SDVariable constant(int value) {
        return constant(null, value);
    }

    /**
     * Create a new integer scalar constant (rank 0) with the specified value
     *
     * @param name  Name of the SDVariable
     * @param value Value to initialize the constant with
     * @return SDVariable
     */
    public SDVariable constant(String name, int value) {
        return constant(name, Nd4j.constantScalar(value));

    }



    /**
     * Create a new long scalar constant (rank 0) with the specified value
     *
     * @param value Value to initialize the constant with
     */
    public SDVariable constant(boolean value) {
        return constant(null, value);
    }

    /**
     * Create a new long scalar constant (rank 0) with the specified value
     *
     * @param name  Name of the SDVariable
     * @param value Value to initialize the constant with
     */
    public SDVariable constant(String name, boolean value) {
        return constant(name, Nd4j.constantScalar(value));

    }

    /**
     * Create a new long scalar constant (rank 0) with the specified value
     *
     * @param value Value to initialize the constant with
     */
    public SDVariable constant(long value) {
        return constant(null, value);
    }

    /**
     * Create a new long scalar constant (rank 0) with the specified value
     *
     * @param name  Name of the SDVariable
     * @param value Value to initialize the constant with
     */
    public SDVariable constant(String name, long value) {
        return constant(name, Nd4j.constantScalar(value));

    }

    /**
     * Create a new scalar constant (rank 0) with the specified value and datatype
     *
     * @param name     Name of the SDVariable
     * @param dataType Data type of the scalar constant
     * @param value    Value to initialize the constant with
     */
    public SDVariable constant(String name, DataType dataType, Number value) {
        return constant(name, Nd4j.constantScalar(dataType, value));

    }

    /**
     * Add the specified variable to this SameDiff instance
     *
     * @param variable Variable to add
     */
    public SDVariable addVariable(SDVariable variable) {
        Preconditions.checkState(variable.getSameDiff() == this, "Samediff instance must be the same.");

        if (variables.containsKey(variable.name()) && !variables.get(variable.name()).getVariable().equals(variable)) {
            throw new IllegalArgumentException("Variable with name \"" + variable.name() + "\" already exists");
        }

        Preconditions.checkState(variable.getSameDiff() == this, "Same diff instance for variable must be the same!");
        variables.put(variable.name(), Variable.builder().name(variable.name()).variable(variable).build());
        return variable;
    }


    /**
     * Generate the variables based on the given input op and return the output variable names.
     *
     * @param function the function to generate the output
     *                 variable names for
     * @return the set of names generated for each output of the function.
     */
    public SDVariable[] generateOutputVariableForOp(DifferentialFunction function, String baseName, boolean isImport) {

        if(function.needsConfigure()) {
            function.configureWithSameDiff(this);
        }
        if (baseName == null)
            baseName = function.getOwnName();

        if (baseName == null)
            baseName = function.opName();

        //First: calculate output data types. We can always calculate output data types, even if the input arrays
        //are not available - *except for sometimes during import, until all ops/variables have been added*
        List<DataType> outputDataTypes = null;

        if (!isImport) {
            List<DataType> inputDataTypes = new ArrayList<>();
            List<String> fnInputs = ops.get(function.getOwnName()).getInputsToOp();
            if (fnInputs != null) {
                for (String var : fnInputs) {
                    if(variables != null && !variables.containsKey(var)) {
                        throw new IllegalArgumentException("Op name " + function.getOwnName() + " did not have output variable " + var);
                    }
                    inputDataTypes.add(variables.get(var).getVariable().dataType());
                }
            }

            outputDataTypes = function.calculateOutputDataTypes(inputDataTypes);
        }

        //Determine number of output variables
        if (function instanceof CustomOp) {
            CustomOp customOp = (CustomOp) function;
            int numOutputs = function.getNumOutputs(); //Use this in preference - if set. Descriptor might specify 2, but it can sometimes be 2+
            if (numOutputs <= 0) {
                val descriptor = customOp.getDescriptor();
                if (descriptor != null) {
                    numOutputs = descriptor.getNumOutputs();
                }
                if (numOutputs <= 0) {
                    throw new ND4UnresolvedOutputVariables("Could not determine number of output variables for op "
                            + function.getOwnName() + " - " + function.getClass().getSimpleName() + ". Ops can override" +
                            " getNumOutputs() to specify number of outputs if required");
                }
            }

            SDVariable[] ret = new SDVariable[numOutputs];

            //Infer the output types: we can always determine datatype but not always shapes
            if(isImport || (outputDataTypes != null && outputDataTypes.size() != numOutputs))
                log.trace(
                        "Incorrect number of output datatypes: got %s but expected datatypes for %s outputs - %s (op: %s), could be due to variable input types.",
                        (outputDataTypes == null ? null : outputDataTypes.size()), numOutputs, outputDataTypes, function.getClass().getSimpleName());

            //dynamic shapes
            //When importing from TF: convention is "unstack", "unstack:1", "unstack:2", ...
            for (int i = 0; i < ret.length; i++) {
                SDVariable var = (i == 0 ? getVariable(baseName) : getVariable(baseName + ":" + i));
                if (var == null) {
                    //Generate new variable name if one with the specified name doesn't exist
                    //Note: output of an op is ARRAY type - activations, not a trainable parameter. Thus has no weight init scheme

                    DataType dataType = isImport ? null : outputDataTypes.get(i);
                    var = var(generateNewVarName(baseName, i), VariableType.ARRAY, null, dataType, (long[]) null);
                }

                var.setCreator(function);

                ret[i] = var;
            }

            //Update the internal state: outgoing variables for function
            if (getOutputsForOp(function) == null)
                addOutgoingFor(ret, function);

            return ret;
        }

        //this is for unresolved shapes, we know xyz is always 1 output
        else if (function instanceof BaseOp) {
            SDVariable[] ret = new SDVariable[1];
            SDVariable checkGet = getVariable(baseName);
            SDVariable[] args = function.args();
            if (checkGet == null) {
                //Note: output of an op is ARRAY type - activations, not a trainable parameter. Thus has no weight init scheme
                DataType dataType = outputDataTypes.get(0);
                checkGet = var(baseName, VariableType.ARRAY, null, dataType, (long[]) null);
            }

            if (checkGet == null) {
                //Note: output of an op is ARRAY type - activations, not a trainable parameter. Thus has no weight init scheme
                DataType dataType = outputDataTypes.get(0);
                checkGet = var(baseName, VariableType.ARRAY, null, dataType, (long[]) null);
            }

            checkGet.setCreator(function);
            ret[0] = checkGet;


            //Update the internal state: outgoing variables for function
            if (getOutputsForOp(function) == null)
                addOutgoingFor(ret, function);

            return ret;
        } else {
            throw new RuntimeException("Unknown op type: " + function.getClass());
        }
    }

    /**
     * Generate the variables based on the given input op
     * and return the output variable names.
     *
     * @param function the function to generate the output
     *                 variable names for
     * @return the set of names generated for each output of the function.
     */
    public SDVariable[] generateOutputVariableForOp(DifferentialFunction function) {
        return generateOutputVariableForOp(function,
                function.getOwnName() != null ? function.getOwnName() : function.opName(), false);
    }

    /**
     * Get a SameDiff function instance given the name of the function
     *
     * @param functionName the name of the function
     * @return the same diff function instance defined for the given name
     */
    public SameDiff getFunction(String functionName) {
        return sameDiffFunctionInstances.get(functionName);
    }



    /**
     * Create a new TensorArray.
     */
    public TensorArray tensorArray(SDVariable tensorArrayToAccess) {
        Variable variable = variables.get(tensorArrayToAccess.name());
        DifferentialFunction function = getVariableOutputOp(variable.getName());
        if(function instanceof TensorArray) {
            return (TensorArray)  function;
        } else if(function == null) { //placeholders
            TensorArray tensorArray = new TensorArray();
            tensorArray.setFlow(tensorArrayToAccess);
            tensorArray.setTensorArrayDataType(tensorArrayToAccess.dataType());
            tensorArray.setSameDiff(this);
            return tensorArray;
        }
        return (TensorArray) getVariableOutputOp(variable.getName());
    }

    /**
     * Create a new TensorArray.
     */
    public TensorArray tensorArray(DataType dataType) {
        TensorArray ta = new TensorArray(this, dataType);
        SDVariable[] outVars = ta.outputVariables();
        return ta;
    }

    /**
     * @param functionName
     * @param with
     */
    public SDVariable invokeFunctionOn(String functionName, SameDiff with) {
        SameDiff instance = sameDiffFunctionInstances.get(functionName);
        SDVariable ret = instance.invokeGraphOn(with);

        return ret;
    }


    /**
     * @param function
     */
    public SameDiff defineFunction(String function, SameDiffFunctionDefinition functionDefinition, SDVariable[] variables) {
        if (!sameDiffFunctionInstances.containsKey(function)) {
            SameDiff sub = SameDiff.create();
            copyDspExecutionPolicyTo(sub);
            this.child = sub;
            sub.parent = this;
            //setup subgraph
            //re execute to populate subgraph
            SDVariable[] ret = new SDVariable[variables.length];
            for (int i = 0; i < ret.length; i++) {
                ret[i] = sub.var(variables[i]);
            }

            functionDefinition.define(sub, null, ret);
            sameDiffFunctionInstances.put(function, sub);
        }
        this.child = null;
        return sameDiffFunctionInstances.get(function);
    }


    /**
     * @param function
     */
    public void defineFunction(String function, SameDiffFunctionDefinition functionDefinition) {
        defineFunction(function, functionDefinition, new LinkedHashMap<>());
    }

    /**
     * @param function
     * @param functionDefinition
     * @param inputs
     */
    public void defineFunction(String function,
                               SameDiffFunctionDefinition functionDefinition,
                               Map<String, INDArray> inputs) {
        if (!sameDiffFunctionInstances.containsKey(function)) {
            SameDiff sub = SameDiff.create();
            // The gradient function is created here: it must execute under this instance's DSP policy.
            copyDspExecutionPolicyTo(sub);
            //setup subgraph
            //re execute to populate subgraph
            functionDefinition.define(sub, inputs, null);

            sameDiffFunctionInstances.put(function, sub);
        }
    }

    /**
     * See {@link #calculateGradients(Map, Collection)}
     */
    public Map<String, INDArray> calculateGradients(Map<String, INDArray> placeholderVals, @NonNull String... variables) {
        Preconditions.checkArgument(variables.length > 0, "No variables were specified");
        return calculateGradients(placeholderVals, Arrays.asList(variables));
    }

    /**
     * Calculate and return the gradients for the specified variables
     *
     * @param placeholderVals Placeholders. May be null
     * @param variables       Names of the variables that you want the gradient arrays for
     * @return Gradients as a map, keyed by the variable name
     */
    public Map<String, INDArray> calculateGradients(Map<String, INDArray> placeholderVals, @NonNull Collection<String> variables) {
        Preconditions.checkArgument(!variables.isEmpty(), "No variables were specified");
        OutAndGrad oag = calculateGradientsAndOutputs(placeholderVals, null, variables);
        return oag.getGradients();
    }

    /**
     * Calculate the activations and the gradients for the specified variables, in one execution call.
     * This is equivalent to calling {@link #output(Map, List)} and {@link #calculateGradients(Map, Collection)}, but
     * is more efficient than calling both separately.
     *
     * @param placeholderVals Placeholders. May be null
     * @param outputVars      Names of the variables that you want the activations/outputs for. May be null
     * @param gradientVars    Names of the variables that you want the gradient arrays for. May be null
     * @return Activations and gradients, keyed by variable name
     */
    public OutAndGrad calculateGradientsAndOutputs(Map<String,INDArray> placeholderVals, Collection<String> outputVars, Collection<String> gradientVars){
        Preconditions.checkArgument((outputVars != null && !outputVars.isEmpty()) || (gradientVars != null && !gradientVars.isEmpty()),
                "No variables were specified for either output or gradients");
        if (getFunction(GRAD_FN_KEY) == null) {
            // Auto-created grad functions cover floating-point variables and intermediate activations,
            // excluding constants and placeholders (matching createGradFunction's contract: placeholders
            // only get gradients when explicitly requested via createGradFunction(requiredActivations)).
            String[] requestedGradVars = null;
            if (gradientVars != null) {
                List<String> filtered = new ArrayList<>();
                List<String> requestedPlaceholders = new ArrayList<>();
                for (String gv : gradientVars) {
                    Variable v = variables.get(gv);
                    if (v != null && v.getVariable() != null && v.getVariable().dataType().isFPType()
                            && v.getVariable().getVariableType() != VariableType.CONSTANT) {
                        if (v.getVariable().getVariableType() == VariableType.PLACEHOLDER) {
                            requestedPlaceholders.add(gv);
                        } else {
                            filtered.add(gv);
                        }
                    }
                }
                if (filtered.isEmpty() && !requestedPlaceholders.isEmpty()) {
                    boolean hasTrainableFpVar = false;
                    for (Variable v : variables.values()) {
                        if (v != null && v.getVariable() != null
                                && v.getVariable().getVariableType() == VariableType.VARIABLE
                                && v.getVariable().dataType().isFPType()) {
                            hasTrainableFpVar = true;
                            break;
                        }
                    }
                    if (!hasTrainableFpVar) {
                        filtered.addAll(requestedPlaceholders);
                    }
                }
                requestedGradVars = filtered.isEmpty() ? null : filtered.toArray(new String[0]);
            }
            createGradFunction(requestedGradVars);
        }

        List<String> varNames = new ArrayList<>();
        if(outputVars != null) {
            varNames.addAll(outputVars);
        }
        if(gradientVars != null) {
            for (String s : gradientVars) {
                Preconditions.checkState(this.variables.containsKey(s), "No variable with name \"%s\" exists in the SameDiff instance", s);
                SDVariable v = getVariable(s).getGradient();
                if (v != null) {
                    //In a few cases (like loss not depending on trainable parameters) we won't have gradient array for parameter variable
                    varNames.add(v.name());
                }
            }
        }

        // Mark any trainable VARIABLE inputs requested for differentiation as mutable on this
        // graph and gradFn so DSP plans reused across custom training loops (RLAlignmentTrainer,
        // DistillationTrainer, etc.) never constant-fold weight-derived subgraphs.
        if (gradientVars != null && !gradientVars.isEmpty()) {
            List<String> mutableGradParams = new ArrayList<>();
            for (String s : gradientVars) {
                Variable v = this.variables.get(s);
                if (v != null && v.getVariable() != null
                        && v.getVariable().getVariableType() == VariableType.VARIABLE) {
                    mutableGradParams.add(s);
                }
            }
            if (!mutableGradParams.isEmpty()) {
                markDynamicShapePlanInputsMutable(mutableGradParams);
            }
        }

        //Key is gradient variable name
        SameDiff gradFn = getFunction(GRAD_FN_KEY);
        gradFn.setListeners(listeners);
        ExecutionResult gradExecResult = gradFn.batchOutputHelper(placeholderVals, null, Operation.TRAINING, varNames.toArray(new String[0]));
        Map<String,INDArray> grads = null;
        if(gradExecResult.hasValues()) {
            grads = new HashMap<>();
            for(Map.Entry<String,SDValue> values : gradExecResult.getValueOutputs().entrySet()) {
                grads.put(values.getKey(),values.getValue().getTensorValue());
            }
        } else if(gradExecResult.hasSingle()) {
            grads = ExecutionResult.unpack(gradExecResult.getOutputs());
        }
        Map<String, INDArray> outOutputs = outputVars == null ? null : new HashMap<>();
        Map<String, INDArray> outGrads = gradientVars == null ? null : new HashMap<>();
        if(outputVars != null){
            for(String s : outputVars){
                outOutputs.put(s, grads.get(s));
            }
        }
        if(gradientVars != null) {
            for (String s : gradientVars) {
                if (getVariable(s).getGradient() != null) {
                    String gradVar = getVariable(s).getGradient().name();
                    outGrads.put(s, grads.get(gradVar));
                }
            }
        }

        return new OutAndGrad(outOutputs, outGrads);
    }

    /**
     * Returns true if the gradient function has been created - i.e., {@link #createGradFunction()} or {@link #createGradFunction(String...)}
     * has been called at all
     *
     * @return True if gradient (backprop) function exists
     */
    public boolean hasGradientFunction() {
        return sameDiffFunctionInstances.containsKey(GRAD_FN_KEY);
    }

    /**
     * Invalidate (remove) the gradient function, if one has been created.<br>
     * Call this after structurally modifying the graph — adding variables or ops that must
     * participate in training, such as PEFT adapter injection — so the next {@link #fit}
     * or gradient calculation rebuilds the backprop graph against the modified forward
     * graph instead of reusing a stale one that predates the modification.
     * {@link #convertToConstants(List)} and {@link #convertToVariables(List)} apply the
     * same invalidation internally.
     */
    public void invalidateGradFunction() {
        SameDiff oldGradFn = sameDiffFunctionInstances.remove(GRAD_FN_KEY);
        gradFunctionLossVariables = null;
        if (oldGradFn != null && oldGradFn != this) {
            if (lastTrainingSession != null && lastTrainingSession.getSessionSameDiff() == oldGradFn) {
                closeLastTrainingSession();
            }
            // The discarded grad function is a separate SameDiff with its own
            // InferenceSession/DynamicShapePlanExecutor/native plan cache (see close()
            // and invalidateAllPlanCaches() above). Dropping the map entry alone leaves
            // that cache pinned until oldGradFn itself is GC'd: every setLossVariables()
            // call that changes the loss (e.g. a second-order gradient re-differentiating
            // a new loss on the same SameDiff) invalidates and replaces the grad function,
            // so this path runs far more often than close() and leaks once per rebuild
            // without the same release this instance's own close() performs on itself.
            oldGradFn.closeAllSessions();
            oldGradFn.clearDynamicShapePlanCache();
            oldGradFn.freeNativePlanCacheHandle();
        }
    }

    /**
     * Create the gradient function (for calculating gradients via {@link #calculateGradients(Map, Collection)}) if it is not already defined.
     * Users do not usually need to call this function manually, as it is called as required in the aforementioned method.
     * <br><br>
     * If the gradient function already exists, this method is a no-op.<br>
     * After this method returns, the SameDiff function instance for the gradient can be accessed using {@link #getFunction(String)}
     * with name "grad" as the argument.<br>
     * Note that the gradient array (after execBackwards has been called) can be accessed via {@code SDVariable.gradient().getArr()}
     */
    public void createGradFunction() {
        createGradFunction((String[]) null);
    }

    /**
     * As per {@link #createGradFunction()}, but this method allows a set of variables requiring gradients to be specified.
     * By default, only parameter gradients will be calculated; placeholder gradients may not be defined (unless they happen
     * to be calculated in the same op as calculating a parameter gradient.
     * This method allows you to override this behaviour by passing the name of the placeholder you want the gradients for.
     * The specified gradient variables still need to be floating point variables.
     *
     * @param variablesRequiringGradients May be null. If non-null: the gradients for the variables with these names will
     *                                    be calculated and available after backprop has been done
     */
    public void createGradFunction(final String... variablesRequiringGradients) {
        invalidateGradFunction();
        List<String> lossInferred = bestGuessLossVariables();
        //Check for external errors function
        for(SameDiffOp o : ops.values()) {
            if(o.getOp() instanceof ExternalErrorsFunction) {
                List<String> l = o.getOutputsOfOp();
                lossVariables.add(l.get(0));
            }
        }


        if (lossVariables.isEmpty() && lossInferred.size() == 1) {
            String outName = lossInferred.get(0);
            String opName = variables.get(outName).getOutputOfOp();
            if (opName == null || !(ops.get(opName).getOp() instanceof ExternalErrorsFunction)) {
                log.info("Inferring output \"{}\" as loss variable as none were previously set." +
                        "Use SameDiff.setLossVariables() or SDVariable.markAsLoss() to override", lossInferred.get(0));
            }
            lossVariables.add(lossInferred.get(0));
        } else if(lossInferred.isEmpty()) {
            //Check for external errors function
            for(SameDiffOp o : ops.values()) {
                if(o.getOp() instanceof ExternalErrorsFunction) {
                    List<String> l = o.getOutputsOfOp();
                    lossVariables.add(l.get(0));
                }
            }
        }


        Preconditions.checkState(!lossVariables.isEmpty(), "Cannot create gradient function: " +
                "No loss variables (variables to minimize) have been specified. Loss variables are the variables that" +
                " represent the loss/cost/score to be minimized during training, and that all gradients are calculated with respect to.\n" +
                " Losses can be specified either in TrainingConfiguration (Builder.minimize(...)) or via SameDiff.setLossVariables()/addLossVariable()");

        if (log.isTraceEnabled()) {
            log.trace("Defining function \"grad\"");
        }

        if (variablesRequiringGradients != null && variablesRequiringGradients.length > 0) {
            //Check that they are FP variables...
            for (String s : variablesRequiringGradients) {
                Preconditions.checkArgument(variables.containsKey(s), "Cannot ensure gradient exists for variable: no variable with name \"%s\" exists", s);
                DataType dt = variables.get(s).getVariable().dataType();
                Preconditions.checkState(dt.isFPType(), "Cannot ensure gradient exists for variable \"%s\": variable is not a floating point SDVariable." +
                        " Only floating point SDVariables have gradients defined - variable has type %s", s, dt);
            }
        }


        /*
        Defining gradient function:

        Starting point:
        (a) Set of loss function variables - i.e., one or more variables representing loss to be minimized
        (b) Set of floating point variables we want to train (Variable type SDVariables only - not constants, arrays, placeholders)

        Observation: A trainable parameter only has a gradient defined if there is a floating point path between the variable and the loss.
        for example: X(fp) -> cast(int) -> cast(fp) -> loss - X has no gradient defined

        Algorithm for backprop:

        Step 1: Determine if variable requires a gradient (is trainable)
        How? Walk backward on op graph starting at loss variable(s), along FP variables only.
        Collect FP variables in set as we go.
        This gives us a subgraph "connected to loss by FP path" - gradient for FP variable is defined only if it's in that set/subgraph.


        Step 2: Determine minimal set of variables (including array type SDVariables - i.e., activations) we need gradients for
        Consider following graph: X(fp) -> cast(int) -> cast(fp) -> lots of FP ops -> loss
        unless we need them for other variables, there's zero point calculating the activation gradients for the "cast(fp) -> lots of FP ops" part of the graph, as the gradient from that branch won't go anywhere.
        How to determine minimal subset? Start with FP graph from step 1... then keep pruning leaves until the only remaining leaves are those FP variables that we need gradients for.
        Note that the user can also specify variables that they need gradients for (like placeholders) that normally wouldn't get gradients.

        Step 3: Differentiate ops in minimal subgraph
        The only major issue here is with multiple output ops, where only one of the outputs lead to the loss.
        For example, X -> slice -> (A,B); B -> loss, with A being unused (in that it doesn't contribute to the loss function)
        But to do split op backprop, we need gradient variables/arrays for both outputs (A and B).
        We know the shape and type of dL/dA must be exactly the same as A; we also know that the loss function doesn't depend on A. Hence, dL/dA == zerosLike(A)

         */


        final SameDiff outer = this;
        defineFunction(GRAD_FN_KEY, (sameDiff, inputs, variableInputs) -> {
            sameDiff.setArrayHolders(new SingleThreadArrayHolder(), new SingleThreadArrayHolder(), false);      //Training isn't thread safe, no need to use DeviceLocal, even with lazy init

            //Propagate graph to this samediff instance which will also contain the backward
            if (SameDiff.this.debugMode) {
                sameDiff.enableDebugMode();
            }

            // Populate the registry BEFORE invokeGraphOn, not after: invokeGraphOn's own
            // cloning pass (FlatBuffersMapper.cloneViaSerialize, called per-op) triggers output
            // variable/dtype resolution on the CLONED op while its .sameDiff field already
            // points at `sameDiff` -- for a cloned Invoke op that means Invoke.outputVariables()
            // calling sameDiff.getFunction(functionName) immediately, synchronously, during the
            // clone itself. Running putAll after invokeGraphOn returned was too late: that
            // lookup already ran (and threw "No function of '<name>' found in SameDiff
            // instance!") before this line was ever reached. invalidateGradFunction() already
            // removed any stale GRAD_FN_KEY entry from outer above, so copying the registry
            // now cannot copy a self-reference, and `sameDiff.sameDiffFunctionInstances` is
            // guaranteed empty at this point (freshly created by defineFunction), so this is a
            // plain union, not an overwrite.
            sameDiff.sameDiffFunctionInstances.putAll(outer.sameDiffFunctionInstances);
            outer.invokeGraphOn(sameDiff);
            outer.putSubFunction(GRAD_FN_KEY,sameDiff);
            if (debugMode) {
                //Expect incoming args and outgoing args to be the same
                Preconditions.checkState(sameDiff.ops.keySet().equals(ops.keySet()), "ops keysets not equal");
            }

            List<SameDiffOp> allFunctions = new ArrayList<>(sameDiff.ops.values());
            if (allFunctions.isEmpty()) {
                throw new ND4JIllegalStateException("No ops found!");
            }

            for (SameDiffOp op : allFunctions) {
                DifferentialFunction func = op.getOp();
                val args = func.args();
                for (val arg : args)
                    arg.setSameDiff(sameDiff);
                val outputs = func.outputVariables();
                for (val output : outputs)
                    output.setSameDiff(sameDiff);
                func.setSameDiff(sameDiff);
            }

            List<SDVariable> finalOutputs = new ArrayList<>(lossVariables.size());
            SDVariable scalarInitialGrad = null;
            for (String s : lossVariables) {
                Preconditions.checkNotNull(s, "Encountered null value in loss variables. Null loss variables are not allowed." +
                        " Use SameDiff.setLossVariables with non-null array names to fix");
                Preconditions.checkState(variables.containsKey(s), "Specified loss function variable \"%s\" does not exist", s);
                SDVariable v = variables.get(s).getVariable();
                Preconditions.checkState(v.dataType().isFPType(), "Specified loss function variable \"%s\" is not a floating" +
                        "point variable (datatype: %s). Only floating point variables may be used as loss function variable", s, v.dataType());

                String lossProducerName = variables.get(s).getOutputOfOp();
                SameDiffOp lossProducer = lossProducerName == null ? null : ops.get(lossProducerName);
                boolean syntheticLossOp = lossProducer != null
                        && (lossProducer.getOp() instanceof ExternalErrorsFunction
                                || lossProducer.getOp() instanceof GradientBackwardsMarker);
                if (syntheticLossOp) {
                    if (scalarInitialGrad == null) {
                        String initialGradName = sameDiff.generateDistinctCustomVariableName("one-var");
                        scalarInitialGrad = sameDiff.var(initialGradName, Nd4j.scalar(1.0f));
                    }
                    SDVariable gradForLoss = v.dataType() == scalarInitialGrad.dataType()
                            ? scalarInitialGrad
                            : scalarInitialGrad.castTo(v.dataType());
                    sameDiff.setGradientForVariableName(v.name(), gradForLoss);
                } else {
                    // Use onesLike(loss) so both scalar and non-scalar loss variables (e.g. partial reductions
                    // whose backprop ops require gradO to match the forward reduction output shape) receive an
                    // initial gradient matching the loss's exact runtime shape and dtype.
                    SDVariable lossInGrad = sameDiff.getVariable(s);
                    String onesGradName = sameDiff.generateDistinctCustomVariableName(s + "-ones-grad");
                    SDVariable gradForLoss = sameDiff.onesLike(onesGradName, lossInGrad);
                    sameDiff.setGradientForVariableName(v.name(), gradForLoss);
                }



                if (finalOutputs.contains(v)) {
                    log.warn("Loss function variable \"{}\" appears multiple times in list of loss variables - using only first instance", s);
                } else {
                    finalOutputs.add(v);
                }
            }

            if (log.isTraceEnabled()) {
                String[] initialOutputsStr = allFunctions.get(allFunctions.size() - 1).getOp().outputVariablesNames();
                String s = initialOutputsStr == null ? "null" : Arrays.toString(initialOutputsStr);
                log.trace("Defining backward function: initial outputs {}", s);
            }


            //----- Step 1: Determine FP variables connected to loss -----
            // Find all FP variables that are connected to loss by a floating point (FP16/32/64) path
            // Find all FP variables that are connected to loss by a floating point (FP16/32/64) path
            Set<String> allFpVarsConnectedToLoss = new LinkedHashSet<>();
            Queue<String> toProcess = new LinkedList<>();
            for (String s : lossVariables) {
                if (!toProcess.contains(s)) {
                    toProcess.add(s);
                }
            }

            while (!toProcess.isEmpty()) {
                String next = toProcess.remove();
                if (!allFpVarsConnectedToLoss.contains(next)) {
                    Variable v = variables.get(next);
                    if (v.getVariable().dataType().isFPType()) {
                        allFpVarsConnectedToLoss.add(v.getName());
                        //Work out what op (if any) this is an output of... and add the inputs to that op to be processed
                        if (v.getOutputOfOp() != null) {
                            String opName = v.getOutputOfOp();
                            SameDiffOp op = ops.get(opName);
                            List<String> opInputs = op.getInputsToOp();
                            if (opInputs != null) {
                                for (String s : opInputs) {
                                    Variable inputVar = variables.get(s);
                                    if (inputVar.getVariable().dataType().isFPType()) {
                                        //Add this connected floating point type to the list to be processed
                                        toProcess.add(s);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            //While loops are differentiated a whole frame at a time (ControlFlowGradients): the backward pass of a
            //loop is itself a loop, which no local rule on its Enter/Merge/Switch/NextIteration/Exit ops can give.
            //Each op of a frame maps to its outermost frame; a nested loop is part of its enclosing loop's body.
            final Map<String, ControlFlowGradients.LoopFrame> loopFrameOfOp = new HashMap<>();
            final Set<String> loopRegionVars = new HashSet<>();
            for (ControlFlowGradients.LoopFrame frame : ControlFlowGradients.discoverLoopFrames(sameDiff).values()) {
                for (String opName : frame.regionOps) {
                    ControlFlowGradients.LoopFrame existing = loopFrameOfOp.get(opName);
                    if (existing == null || existing.regionOps.size() < frame.regionOps.size()) {
                        loopFrameOfOp.put(opName, frame);
                    }
                }
                loopRegionVars.addAll(frame.regionVars);
            }
            final Set<String> differentiatedLoopFrames = new HashSet<>();

            //----- Step 2: Determine minimal set of FP variables actually required -----
            // Keep removing leaf nodes until only Variable type SDVariables remain
            //Control flow values are connected to the loss exactly as far as Step 1 reached them: Switch and Merge
            //have real gradients (the selected branch's) and loops are differentiated as frames, so nothing is
            //forced in to be differentiated with an invented zero gradient
            Set<String> minimalSubgraphVars = new LinkedHashSet<>(allFpVarsConnectedToLoss);


            Queue<String> leafFPVars = new LinkedList<>();
            for (String s : allFpVarsConnectedToLoss) {
                //First: determine if is a FP leaf (Array type SDVariable)
                Variable v = variables.get(s);
                if (v.getVariable().getVariableType() == VariableType.ARRAY) {
                    String opName = v.getOutputOfOp();  //Always defined for array type
                    SameDiffOp op = ops.get(opName);
                    List<String> inputsToOp = op.getInputsToOp();
                    boolean anyInputsInSubgraph = false;
                    if (inputsToOp != null) {
                        for (String s2 : inputsToOp) {
                            if (allFpVarsConnectedToLoss.contains(s2)) {
                                //Connection s2 -> s exists... therefore s is not a leaf (yet)
                                anyInputsInSubgraph = true;
                                break;
                            }
                        }
                    }
                    if (!anyInputsInSubgraph) {
                        //Mark s as a leaf to be removed
                        leafFPVars.add(s);
                    }
                }
                VariableType vt = v.getVariable().getVariableType();
                boolean isUserRequested = variablesRequiringGradients != null && ArrayUtils.contains(variablesRequiringGradients, s);
                if ((vt == VariableType.CONSTANT || vt == VariableType.PLACEHOLDER) && !isUserRequested) {
                    leafFPVars.add(s);
                }
            }

            while (!leafFPVars.isEmpty()) {
                String nextLeaf = leafFPVars.remove();
                Variable v = variables.get(nextLeaf);
                minimalSubgraphVars.remove(nextLeaf);

                //Now, after removing: check what this variable is input to...
                //If nextLeaf is input to some op X, then if none of inputs y->X are present in subgraph, then
                // output variables X->z must now be leafs
                //Note that any time we remove a variable, the only possible new leafs are those that this one
                // is connected to.
                List<String> inputsTo = v.getInputsForOp();
                if (inputsTo != null && !inputsTo.isEmpty()) {
                    for (String opName : inputsTo) {
                        SameDiffOp op = sameDiff.ops.get(opName);
                        if(op == null) {
                            continue;
                        }
                        List<String> inputsToOp = op.getInputsToOp();

                        boolean anyPresent = false;
                        for (String s : inputsToOp) {
                            if (minimalSubgraphVars.contains(s) || (variablesRequiringGradients != null && ArrayUtils.contains(variablesRequiringGradients, s))) {
                                //Note second condition: means user explicitly specified that they want gradients for that input variable... hence we need to diff this op
                                anyPresent = true;
                                break;
                            }

                        }
                        if (!anyPresent) {
                            //All inputs to op X are not in subgraph. Therefore outputs of op must be new leaves
                            List<String> outVars = op.getOutputsOfOp();
                            if (outVars != null) {
                                for (String s : outVars) {
                                    if (!leafFPVars.contains(s)) {
                                        //Mark this variable to be processed next
                                        leafFPVars.add(s);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            Preconditions.checkState(!minimalSubgraphVars.isEmpty(), "Cannot differentiate graph relative to the specified loss function variables %s:" +
                    " graph does not contain any trainable SDVariables (floating point VARIABLE type SDVariables) that the loss function depend on.", lossVariables);

            //At this point: we know the set of variables that are connected to the loss - these all (and only) need gradients
            Queue<String> availableForDiff = new LinkedList<>();
            Set<String> differentiatedOps = new LinkedHashSet<>();

            // Collect all the ops that have to be traversed before we can conclude that the gradient for
            // a variable is fully available
            //For example, if we have  X -> op -> Y, and Y -> (A,B) we need gradient contribution from BOTH
            // Y->A and Y->B connections before we can do differentiation of op "op"
            final Map<String, List<String>> prerequisites = new HashMap<>();    //Key: variable name. Value: list of op names
            for (String var : minimalSubgraphVars) {
                Variable variable = variables.get(var);
                // Copy the collection, as the original one will be modified during backprop
                final List<String> inputsForOp = variable.getInputsForOp();
                if (inputsForOp != null) {
                    List<String> req = new ArrayList<>();
                    for (String opName : inputsForOp) {
                        //Need to filter ops here
                        //For example, if we have: var -> Op1, and var -> Op2
                        //we might not need to differentiate Op2 if output of Op2 doesn't impact loss function
                        SameDiffOp o = sameDiff.ops.get(opName);
                        if(o == null) {
                            continue;
                        }
                        List<String> opOutputs = o.getOutputsOfOp();

                        boolean anyOpOutputsRequired = false;
                        if (opOutputs != null) {
                            for (String s : opOutputs) {
                                if (minimalSubgraphVars.contains(s)) {
                                    anyOpOutputsRequired = true;
                                    break;
                                }
                            }
                        }
                        if (anyOpOutputsRequired) {
                            req.add(opName);
                        }
                    }
                    prerequisites.put(variable.getName(), req);
                }
            }

            //Seed the traversal with the ops that output the loss variables. An op that outputs several loss variables
            //is differentiated once, with all of their gradients. An op whose output also feeds an op on the way to the
            //loss waits for that op's gradient contribution: the traversal adds it once that op is differentiated
            for (SDVariable lossVar : finalOutputs) {
                String opName = sameDiff.variables.get(lossVar.name()).getOutputOfOp();
                if (opName == null || availableForDiff.contains(opName))
                    continue;
                boolean contributionsPending = false;
                for (String output : sameDiff.ops.get(opName).getOutputsOfOp()) {
                    List<String> consumers = prerequisites.get(output);
                    if (consumers != null && !consumers.isEmpty()) {
                        contributionsPending = true;
                        break;
                    }
                }
                if (!contributionsPending)
                    availableForDiff.add(opName);
            }

            Set<String> preReqCheckLater = new LinkedHashSet<>();
            while (!availableForDiff.isEmpty()) {
                String dfName = availableForDiff.remove();
                DifferentialFunction df = sameDiff.ops.get(dfName).getOp();

                //Get the inputs and outputs of the op
                List<String> inputsToOp;
                List<String> outputsOfOp;
                ControlFlowGradients.LoopFrame loopFrame = loopFrameOfOp.get(dfName);
                if (loopFrame != null) {
                    //The backward pass reaches a loop only through its Exits. The frame is differentiated once, when
                    //the gradient of every Exit the loss depends on is complete; until then each Exit just waits
                    //(the last one to complete is queued by the traversal like any other op)
                    Preconditions.checkState(loopFrame.isExit(dfName), "Op %s of loop frame %s was reached by the" +
                            " backward pass other than through the frame's Exit ops", dfName, loopFrame.frameName);
                    if (differentiatedLoopFrames.contains(loopFrame.frameName)) {
                        differentiatedOps.add(dfName);
                        continue;
                    }
                    Map<String, SDVariable> exitGradients = new HashMap<>();
                    boolean allExitGradientsComplete = true;
                    for (ControlFlowGradients.LoopVar lv : loopFrame.loopVars) {
                        if (lv.exitVar == null)
                            continue;
                        SDVariable exitVar = sameDiff.getVariable(lv.exitVar);
                        SDVariable g = exitVar.hasGradient() ? exitVar.gradient() : null;
                        if (g != null)
                            exitGradients.put(lv.exitVar, g);
                        if (!exitVar.dataType().isFPType() || !minimalSubgraphVars.contains(lv.exitVar))
                            continue;
                        List<String> prereqs = prerequisites.get(lv.exitVar);
                        if (g == null || (prereqs != null && !differentiatedOps.containsAll(prereqs))) {
                            allExitGradientsComplete = false;
                            break;
                        }
                    }
                    if (!allExitGradientsComplete)
                        continue;
                    differentiatedLoopFrames.add(loopFrame.frameName);
                    inputsToOp = ControlFlowGradients.differentiate(sameDiff, loopFrame, exitGradients);
                    differentiatedOps.addAll(loopFrame.regionOps);
                } else {
                if (df instanceof GradientBackwardsMarker) {
                    SameDiffOp op = sameDiff.ops.get(df.getOwnName());
                    inputsToOp = op.getInputsToOp();
                    outputsOfOp = Collections.emptyList();
                } else {
                    inputsToOp = sameDiff.ops.get(df.getOwnName()).getInputsToOp();
                    outputsOfOp = sameDiff.ops.get(df.getOwnName()).getOutputsOfOp();
                }


                //Get gradients for all output variables:
                List<SDVariable> grads = new ArrayList<>();
                for (String s : outputsOfOp) {
                    SDVariable v = sameDiff.getVariable(s);
                    SDVariable g = v.hasGradient() ? v.gradient() : null;

                    if (g == null) {
                        //If no gradient exists at this point, 3 possibilities:
                        // (a) we have a bug
                        // (b) output of this op isn't used in calculating the loss
                        // (c) output isn't a FP type
                        //In the FP case, we should create a zero variable to backprop, because we can't perform backprop
                        // for this op otherwise...
                        if (!v.dataType().isFPType()) {
                            grads.add(null);
                        } else {
                            //See "Step 3: Differentiate ops in minimal subgraph" above for explanation on why this should be zerosLike here...
                            // g == null means `s` has no gradient yet in this differentiation pass; any pre-existing "<s >-grad"
                            // belongs to the forward graph (e.g. lower-order gradient during higher-order differentiation),
                            // never this pass's zero gradient.
                            String zeroGradName = sameDiff.generateDistinctCustomVariableName(s + "-grad");
                            SDVariable gTemp = sameDiff.zerosLike(zeroGradName, v);
                            grads.add(gTemp);
                            sameDiff.setGradientForVariableName(s, gTemp);
                        }
                    } else {
                        grads.add(g);
                    }
                }


                //Differentiate:
                df.diff(grads);
                differentiatedOps.add(df.getOwnName());
                }
                //Check the inputs to this op, see if we can differentiate those ops now (and if so: add to queue)
                for (String s : inputsToOp) {
                    Variable v = sameDiff.variables.get(s);
                    String opName = v.getOutputOfOp();
                    if (opName == null || differentiatedOps.contains(opName)) {
                        //Skip placeholder/constant etc; also skip if we've previously differentiated this op
                        continue;
                    }

                    //Next: we've just differentiated OpX
                    //For s -> OpX: we now have gradient for s after df.diff(grads) call earlier
                    //Now, do we also need to differentiate OpY, where OpY -> s?
                    //If any input variables x (x -> OpY) exist, if they are in the minimal subgraph, then we
                    // need to differentiate OpY too
                    //Note that just because we *need to* doesn't mean we *can* yet

                    boolean isRequiredOp = false;
                    SameDiffOp op = ops.get(opName);
                    if (op.getInputsToOp() != null) {
                        List<String> opInputs = op.getInputsToOp();
                        boolean anyInputsRequired = false;
                        for (String s2 : opInputs) {
                            if (minimalSubgraphVars.contains(s2)) {
                                anyInputsRequired = true;
                                break;
                            }
                        }
                        if (anyInputsRequired) {
                            if (!differentiatedOps.contains(op.getName())) {
                                isRequiredOp = true;
                            }
                        }
                    }

                    if (!isRequiredOp) {
                        continue;
                    }

                    //Now that we know we need this op - check if we can actually differentiate it...
                    //We can differentiate it if, for all variables that are outputs of this op:
                    //(a) we have gradient already, OR
                    //(b) it's not a FP variable, OR
                    //(c) it's a FP variable but not one that the loss depends on
                    //Note that for "output array is used multiple times" case (i.e., X->opY->Y, X->opZ->Z) we need all gradient
                    // contributions - i.e., we need to have differentiated both opY and opZ

                    boolean allAvailable = true;
                    SameDiffOp o = ops.get(opName);
                    for (String opOutput : o.getOutputsOfOp()) {
                        // Use sameDiff.variables (the gradient function instance) for gradient lookups
                        // because gradients are stored there, not in outer.variables.
                        Variable outVar = sameDiff.variables.containsKey(opOutput)
                                ? sameDiff.variables.get(opOutput)
                                : variables.get(opOutput);
                        if (outVar.getVariable().dataType().isFPType()) {
                            if (minimalSubgraphVars.contains(outVar.getName())) {
                                //Need gradient for this variable to be available before we can differentiate
                                if (outVar.getVariable().gradient() == null) {
                                    allAvailable = false;
                                    break;
                                }

                                //However, when a variable is used multiple times, we need ALL gradient contributions available:
                                //prereqs is null when the variable feeds a single op — no multi-contribution wait needed.
                                List<String> prereqs = prerequisites.get(outVar.getName());
                                //constants may not have operations in the graph (sometimes happens with model import)
                                //automatically differentiate those to allow proper processing of the graph
                                if (prereqs != null) {
                                    for (String prereq : prereqs) {
                                        String[] prereqOutput = sameDiff.getOutputsForOp(sameDiff.getOpById(prereq));
                                        for (String prereq2 : prereqOutput) {
                                            // Constants and placeholders do not need gradient variables created
                                            // UNLESS the user explicitly requested gradients for them via
                                            // createGradFunction(varName). Without the explicit request, creating
                                            // gradient vars for constants/placeholders is spurious.
                                            boolean isExplicitlyRequested = variablesRequiringGradients != null
                                                    && ArrayUtils.contains(variablesRequiringGradients, prereq2);
                                            if (sameDiff.hasVariable(prereq2)
                                                    && (sameDiff.isPlaceHolder(prereq2) || sameDiff.isConstant(prereq2))
                                                    && !differentiatedOps.contains(prereq2)
                                                    && !isExplicitlyRequested) {
                                                differentiatedOps.add(prereq);
                                            }
                                        }

                                    }
                                }
                                if (prereqs != null) {
                                    allAvailable &= differentiatedOps.containsAll(prereqs);
                                    if (!allAvailable) {
                                        preReqCheckLater.add(outVar.getName());
                                        break;
                                    }
                                }
                            }
                            //If it's not in the minimal subgraph, loss doesn't depend on it, so we don't care about it
                        }
                    }


                    if (allAvailable && !availableForDiff.contains(o.getOp().getOwnName())) {
                        availableForDiff.add(o.getOp().getOwnName());
                    }
                }
            }

            //Let's validate we actually differentiated everything correctly:
            //Use sameDiff.variables (the gradient function instance) rather than outer.variables
            //because gradients are stored in the gradient function's SameDiff instance.
            for (String s : minimalSubgraphVars) {
                if (lossVariables.contains(s))
                    continue;
                //Values computed inside a loop frame have no gradient of their own: the frame's gradient is one
                //loop over its iterations, which hands its result to the values entered into the frame
                if (loopRegionVars.contains(s))
                    continue;
                // Look up in the gradient function's variables (where setGradientForVariableName stores them)
                Variable varEntry = sameDiff.variables.get(s);
                if (varEntry == null) {
                    // Fall back to outer if not found in sameDiff (shouldn't happen but be safe)
                    varEntry = variables.get(s);
                }
                SDVariable v = varEntry.getVariable();
                VariableType vt = v.getVariableType();
                Variable outerVarEntry = variables.get(s);
                VariableType outerVt = outerVarEntry == null ? vt : outerVarEntry.getVariable().getVariableType();
                boolean isExplicitlyRequested = variablesRequiringGradients != null && ArrayUtils.contains(variablesRequiringGradients, s);
                boolean constantOrPlaceholder = vt == VariableType.CONSTANT || vt == VariableType.PLACEHOLDER
                        || outerVt == VariableType.CONSTANT || outerVt == VariableType.PLACEHOLDER;
                boolean temporarilyConvertedConstant = constantsTemporarilyConvertedForTraining.contains(s);
                if (constantOrPlaceholder && !isExplicitlyRequested) {
                    continue;
                }
                SDVariable g = v.gradient();
                if (g == null && temporarilyConvertedConstant && !isExplicitlyRequested) {
                    continue;
                }
                if (g == null) {
                    throw new IllegalStateException("Error encountered during differentiation: no gradient for required variable \"" + s
                            + "\" was calculated (type=" + vt + ", outerType=" + outerVt
                            + ", explicit=" + isExplicitlyRequested + ")");
                }
            }

            DataType dataType = trainingConfig == null ? DataType.FLOAT : (trainingConfig.getInitialLossDataType() != null ? trainingConfig.getInitialLossDataType() : DataType.FLOAT);
            String gradMarkerName = GRAD_FN_KEY;
            int gradMarkerSuffix = 1;
            while (sameDiff.hasVariable(gradMarkerName)) {
                gradMarkerName = GRAD_FN_KEY + "_" + (gradMarkerSuffix++);
            }
            return new SDVariable[]{sameDiff.var(gradMarkerName, dataType, 1)};
        });

        associateSameDiffWithOpsAndVariables();
        gradFunctionLossVariables = new ArrayList<>(lossVariables);
    }


    private SameDiffOp opWithOutput(String opNameOutput,Collection<SameDiffOp> ops) {
        for(SameDiffOp op : ops) {
            if(op.getOutputsOfOp() != null) {
                if(op.getOutputsOfOp().contains(opNameOutput)) {
                    return op;
                }
            }
        }

        return null;
    }


    private boolean shouldAddAutoDiffCandidate(Set<String> minimalSubgraphVars, Variable outVar, Map<String, List<String>> prerequisites,Set<String> differentiatedOps) {
        if(outVar == null) {
            return false;
        }

        if (minimalSubgraphVars.contains(outVar.getName())) {
            //Need gradient for this variable to be available before we can differentiate
            if (outVar.getVariable().gradient() == null) {
                return false;
            }
            //However, when a variable is used multiple times, we need ALL gradient contributions available:
            List<String> prereqs = prerequisites.get(outVar.getName());
            if (prereqs != null) {
                return differentiatedOps.containsAll(prereqs);
            }
        }

        return true;
    }

    /**
     * Try to infer the loss variable/s (usually loss variables). Note that this is not reliable in general.
     */
    protected List<String> bestGuessLossVariables() {
        List<String> out = new ArrayList<>();
        for (Variable v : variables.values()) {
            if (v.getVariable().isConstant() || v.getVariable().isPlaceHolder() ||                   //Exclude constants and placeholders
                    (v.getInputsForOp() != null && !v.getInputsForOp().isEmpty()) ||                //Exclude variables that are inputs to ops
                    (v.getControlDepsForOp() != null && !v.getControlDepsForOp().isEmpty()) ||      //Exclude variables that are control dependency inputs to ops
                    (v.getControlDepsForVar() != null && !v.getControlDepsForVar().isEmpty())) {    //Exclude variables that are control dependency inputs to other variables (mainly for import of cond etc ops)
                continue;
            }

            //Also exclude assert etc ops - doesn't make sense to return these "outputs" to user
            if (v.getOutputOfOp() != null && v.getVariable().dataType().isFPType()) {
                String opName = v.getOutputOfOp();
                SameDiffOp o = ops.get(opName);
                if (o.getOp() instanceof Assert) {
                    continue;
                }

                //A bit of a hack for TF import: some TF graphs have Switch ops, where the output of one branch isn't consumed
                // by any ops. Consequently, during execution this "output" might never be available. So we'll exclude the output of execution here
                // This applies to SameDiff while loops as well
                if (o.getOp() instanceof Switch) {
                    continue;
                }
            }


            out.add(v.getName());
        }
        return out;
    }

    /**
     * Returns true if this vertex id is a placeholder variable or not<br>
     * A place holder variable is one where the array shape(s) are currently known and can't yet be calculated
     *
     * @param varName the vertex id to test
     * @return True if the variable is a placeholder, false otherwise
     */
    public boolean isPlaceHolder(String varName) {
        if(!variables.containsKey(varName)) {
            log.trace("No variable present in SameDiff instance with name {}", varName);
            return false;
        }
        Preconditions.checkState(variables.containsKey(varName), "No variable present in SameDiff instance with name \"%s\"", varName);
        return variables.get(varName).getVariable().isPlaceHolder();
    }



    /**
     * Returns true if this vertex id is a constant variable or not<br>
     * A constant variable is one where the array's variable is predefined and can not be changed.
     *
     * @param varName the vertex id to test
     * @return True if the variable is a placeholder, false otherwise
     */
    public boolean isConstant(String varName) {
        if(!variables.containsKey(varName)) {
            log.trace("No variable present in SameDiff instance with name {}", varName);
            return false;
        }
        return variables.get(varName).getVariable().isConstant();
    }

    /**
     * Updates the variable name property on the passed in variable, the reference in samediff, and returns the variable.
     * <p>
     * Note that if null for the new variable is passed in, it will just return the original input variable.
     * @param varToUpdate the variable to update
     * @param newVarName  the new variable name
     * @param exactName  whether the variable name should be modified or remain exact. If the variable already exists
     *                   and exact is required, an {@link IllegalArgumentException} will be thrown.
     * @return the passed in variable
     */
    public SDVariable updateVariableNameAndReference(SDVariable varToUpdate, String newVarName,boolean exactName) {
        SameDiffOp op = ops.get(varToUpdate.name());
        return updateVariableNameAndReference(op,varToUpdate,newVarName,exactName);
    }


    /**
     * Updates the variable name property on the passed in variable, the reference in samediff, and returns the variable.
     * This method handles potential name clashes if exactName is false and updates all internal references.
     *
     * @param opContext   The operation context, often the op producing varToUpdate. Can be null, but renaming might be incomplete.
     * @param varToUpdate the variable to update/rename.
     * @param newVarName  the desired new variable name.
     * @param exactName   whether the variable name must be exactly newVarName. If false and newVarName exists, a unique name like newVarName_N will be generated.
     * @return the passed in variable, potentially with an updated name.
     */
    public SDVariable updateVariableNameAndReference(SameDiffOp opContext, @NonNull SDVariable varToUpdate, String newVarName, boolean exactName) {

        // --- Initial Checks ---
        String fromName = varToUpdate.name();

        // If no new name provided, or name is unchanged, or variable doesn't exist, do nothing.
        if (newVarName == null || newVarName.isEmpty() || newVarName.equals(fromName)) {
            return varToUpdate;
        }
        if (!this.variables.containsKey(fromName)) {
            log.warn("Attempted to rename variable '{}' which does not exist in this SameDiff instance. No action taken.", fromName);
            return varToUpdate; // Variable doesn't exist here
        }
        if (this.variables.get(fromName).getVariable() != varToUpdate) {
            log.warn("Attempted to rename variable '{}', but the SDVariable instance provided does not match the one stored in the graph under that name. No action taken.", fromName);
            return varToUpdate; // Mismatched instance
        }

        Variable varMeta = this.variables.get(fromName);

        // --- Apply name scope prefix if applicable ---
        if (!exactName) {
            String nameScope = currentNameScope();
            if (nameScope != null && !newVarName.startsWith(nameScope + "/")) {
                newVarName = nameScope + "/" + newVarName;
            }
        }

        // --- Determine Final Name (Handle potential clashes based on exactName) ---
        String finalName = newVarName; // Start with the requested name

        if (this.variables.containsKey(finalName) && this.variables.get(finalName).getVariable() != varToUpdate) {
            // Name clash detected
            if (exactName) {
                throw new IllegalArgumentException("Cannot rename variable '" + fromName + "' to '" + finalName + "': A different variable with the target name already exists and exactName was requested.");
            } else {
                // Generate a unique name (e.g., "newVarName_N")
                int count = 0;
                String generatedName = finalName + "_" + count;
                while (this.variables.containsKey(generatedName)) {
                    count++;
                    generatedName = finalName + "_" + count;
                    if(count > 10000) { // Safety break for potential infinite loop
                        throw new IllegalStateException("Failed to generate unique name after 10000 attempts for base: " + finalName);
                    }
                }
                log.debug("Requested name '{}' clashed. Renaming variable '{}' to generated name '{}' instead.", finalName, fromName, generatedName);
                finalName = generatedName; // Use the generated unique name
            }
        }
        // --- End Final Name Determination ---

        // --- Core Renaming Logic (Adapted from old renameVariable) ---
        log.trace("Updating variable name and references: From='{}', To='{}'", fromName, finalName);

        // 1. Update name in SDVariable object and Variable metadata
        varToUpdate.setVarName(finalName);
        varMeta.setName(finalName);

        // 2. Update Ops that CONSUME this variable as input
        if (varMeta.getInputsForOp() != null) {
            List<String> consumingOpNames = new ArrayList<>(varMeta.getInputsForOp()); // Iterate copy
            for (String opName : consumingOpNames) {
                SameDiffOp op = this.ops.get(opName);
                if (op != null && op.getInputsToOp() != null) {
                    boolean needsUpdate = false;
                    for(String inputName : op.getInputsToOp()) { if(fromName.equals(inputName)) { needsUpdate = true; break; } }
                    if(needsUpdate) {
                        List<String> newInputs = new ArrayList<>(op.getInputsToOp().size());
                        for(String inputName : op.getInputsToOp()) newInputs.add(fromName.equals(inputName) ? finalName : inputName);
                        op.setInputsToOp(newInputs);
                    }
                } else if (op == null) { log.warn("Consuming op '{}' for variable '{}' not found.", opName, fromName); }
            }
        }

        // 3. Update Ops that have this variable as CONTROL DEPENDENCY input
        if (varMeta.getControlDepsForOp() != null) {
            List<String> consumingOpNames = new ArrayList<>(varMeta.getControlDepsForOp());
            for (String opName : consumingOpNames) {
                SameDiffOp op = this.ops.get(opName);
                if (op == null) continue;
                // Update Op's controlDeps list
                if (op.getControlDeps() != null) {
                    List<String> currentDeps = op.getControlDeps();
                    boolean needsUpdate = false;
                    for(String depName : currentDeps) { if(fromName.equals(depName)) { needsUpdate = true; break; } }
                    if (needsUpdate) {
                        List<String> newCDs = new ArrayList<>(currentDeps.size());
                        for(String depName : currentDeps) newCDs.add(fromName.equals(depName) ? finalName : depName);
                        op.setControlDeps(newCDs);
                    }
                }
                // Update Op's varControlDeps list
                if (op.getVarControlDeps() != null) {
                    List<String> currentDeps = op.getVarControlDeps();
                    boolean needsUpdate = false;
                    for(String depName : currentDeps) { if(fromName.equals(depName)) { needsUpdate = true; break; } }
                    if (needsUpdate) {
                        List<String> newCDs = new ArrayList<>(currentDeps.size());
                        for(String depName : currentDeps) newCDs.add(fromName.equals(depName) ? finalName : depName);
                        op.setVarControlDeps(newCDs);
                    }
                }
            }
        }

        // 4. Update Variables that have this variable as CONTROL DEPENDENCY input
        if (varMeta.getControlDepsForVar() != null) {
            List<String> consumingVarNames = new ArrayList<>(varMeta.getControlDepsForVar());
            for (String varName : consumingVarNames) {
                Variable consumingVarMeta = this.variables.get(varName);
                if (consumingVarMeta == null) continue;
                if (consumingVarMeta.getControlDeps() != null) {
                    List<String> currentDeps = consumingVarMeta.getControlDeps();
                    boolean needsUpdate = false;
                    for(String depName : currentDeps) { if(fromName.equals(depName)) { needsUpdate = true; break; } }
                    if (needsUpdate) {
                        List<String> newCDs = new ArrayList<>(currentDeps.size());
                        for(String depName : currentDeps) newCDs.add(fromName.equals(depName) ? finalName : depName);
                        consumingVarMeta.setControlDeps(newCDs);
                    }
                }
            }
        }

        // 5. Update Variables that THIS variable is a control dependency FOR
        if (varMeta.getControlDeps() != null) {
            List<String> producerVarNames = new ArrayList<>(varMeta.getControlDeps());
            for (String producerVarName : producerVarNames) {
                Variable producerVarMeta = this.variables.get(producerVarName);
                if (producerVarMeta == null) continue;
                // Update producerVarMeta.controlDepsForVar
                if (producerVarMeta.getControlDepsForVar() != null) {
                    List<String> currentDepsFor = producerVarMeta.getControlDepsForVar();
                    boolean needsUpdate = false;
                    for(String depName : currentDepsFor) { if(fromName.equals(depName)) { needsUpdate = true; break; } }
                    if(needsUpdate) {
                        List<String> newCDsFor = new ArrayList<>(currentDepsFor.size());
                        for(String depName : currentDepsFor) newCDsFor.add(fromName.equals(depName) ? finalName : depName);
                        producerVarMeta.setControlDepsForVar(newCDsFor);
                    }
                }
                // Update producerVarMeta.controlDepsForOp
                if (producerVarMeta.getControlDepsForOp() != null) {
                    List<String> currentDepsFor = producerVarMeta.getControlDepsForOp();
                    boolean needsUpdate = false;
                    for(String depName : currentDepsFor) { if(fromName.equals(depName)) { needsUpdate = true; break; } }
                    if(needsUpdate) {
                        List<String> newCDsFor = new ArrayList<>(currentDepsFor.size());
                        for(String depName : currentDepsFor) newCDsFor.add(fromName.equals(depName) ? finalName : depName);
                        producerVarMeta.setControlDepsForOp(newCDsFor);
                    }
                }
            }
        }

        // 6. Update the PRODUCING op's output list
        // Use opContext if provided, otherwise try finding producer from varMeta
        SameDiffOp producingOp = opContext;
        if (producingOp == null && varMeta.getOutputOfOp() != null) {
            producingOp = this.ops.get(varMeta.getOutputOfOp());
        }
        if (producingOp != null) {
            if (producingOp.getOutputsOfOp() != null) {
                List<String> currentOutputs = producingOp.getOutputsOfOp();
                boolean needsUpdate = false;
                for(String outName : currentOutputs) { if(fromName.equals(outName)) { needsUpdate = true; break; } }
                if(needsUpdate) {
                    List<String> newOuts = new ArrayList<>(currentOutputs.size());
                    for(String outName : currentOutputs) newOuts.add(fromName.equals(outName) ? finalName : outName);
                    producingOp.setOutputsOfOp(newOuts);
                }
            }
        } else {
            // Variable might be a placeholder/constant, or op was missing (already warned)
            if (varMeta.getOutputOfOp() != null) {
                log.warn("Producing op '{}' for variable '{}' not found during rename output list update.", varMeta.getOutputOfOp(), fromName);
            }
        }

        // 7. Update the main variable map
        this.variables.remove(fromName);
        this.variables.put(finalName, varMeta);

        // 8. Update array holders
        if (varToUpdate.getVariableType() == VariableType.CONSTANT && this.constantArrays.hasArray(fromName)) {
            this.constantArrays.rename(fromName, finalName);
        }
        if (varToUpdate.getVariableType() == VariableType.VARIABLE && this.variablesArrays.hasArray(fromName)) {
            this.variablesArrays.rename(fromName, finalName);
        }
        if (varToUpdate.getVariableType() == VariableType.PLACEHOLDER) {
            // Use a helper method within SameDiff for thread safety and encapsulation
            renamePlaceholder(fromName, finalName);
        }
        if (this.eagerMode && this.eagerArrays.hasArray(fromName)) {
            this.eagerArrays.rename(fromName, finalName);
        }

        // 9. Update TrainingConfig mappings
        if (this.trainingConfig != null) {
            renameTrainingConfigReferences(fromName, finalName); // Encapsulate this logic
        }

        // 10. Update Sub-functions (Recursive)
        if (this.sameDiffFunctionInstances != null) {
            for (SameDiff subSD : this.sameDiffFunctionInstances.values()) {
                if (subSD.hasVariable(fromName)) {
                    // TODO: Determine correct opContext for sub-function rename? Passing null might be safest.
                    // Recursive call needs careful context handling.
                    subSD.updateVariableNameAndReference(null, subSD.getVariable(fromName), finalName, exactName);
                    log.trace("Recursively renamed {} to {} in sub-function", fromName, finalName);
                }
            }
        }

        // 11. Update Loss Variables
        if (this.lossVariables.contains(fromName)) {
            // Create new list to avoid modifying potentially unmodifiable list directly
            List<String> updatedLossVars = new ArrayList<>(this.lossVariables.size());
            boolean changed = false;
            for(String lossVar : this.lossVariables) {
                if(fromName.equals(lossVar)) {
                    updatedLossVars.add(finalName);
                    changed = true;
                } else {
                    updatedLossVars.add(lossVar);
                }
            }
            // Only update if necessary
            if (changed) {
                // Clear and add all, or replace internal list if possible
                this.lossVariables.clear();
                this.lossVariables.addAll(updatedLossVars);
            }
        }
        // --- End Core Renaming Logic ---

        return varToUpdate; // Return the variable, now with its name updated
    }

    /**
     * Renames placeholder references across threads.
     * @param fromName Old placeholder name
     * @param toName New placeholder name
     */
    private void renamePlaceholder(String fromName, String toName) {
        if (fromName.equals(toName)) return;
        // Iterate over all threads' placeholder maps (requires synchronization or careful handling if accessed concurrently)
        synchronized (placeholdersPerThread) { // Synchronize access
            for (Map<String, INDArray> threadMap : placeholdersPerThread.values()) {
                if (threadMap != null && threadMap.containsKey(fromName)) {
                    INDArray arr = threadMap.remove(fromName);
                    threadMap.put(toName, arr);
                }
            }
        }
        // Also handle otherPlaceHoldersPerThread if necessary
        synchronized (otherPlaceHoldersPerThread) {
            for(Map<String, SDValue> threadMap : otherPlaceHoldersPerThread.values()){
                if (threadMap != null && threadMap.containsKey(fromName)) {
                    SDValue val = threadMap.remove(fromName);
                    threadMap.put(toName, val);
                }
            }
        }
    }

    /**
     * Renames variable references within the TrainingConfig.
     * @param fromName Old variable name
     * @param toName New variable name
     */
    private void renameTrainingConfigReferences(String fromName, String toName) {
        if (trainingConfig == null || fromName.equals(toName)) return;

        // Use helper method on TrainingConfig if available, otherwise modify lists directly (if mutable)
        // Example direct modification (assumes lists are mutable - potentially unsafe):
        try {
            if (trainingConfig.getDataSetFeatureMapping() != null && trainingConfig.getDataSetFeatureMapping().contains(fromName)) {
                List<String> l = trainingConfig.getDataSetFeatureMapping(); // Assumes modifiable
                Collections.replaceAll(l, fromName, toName);
            }
            if (trainingConfig.getDataSetLabelMapping() != null && trainingConfig.getDataSetLabelMapping().contains(fromName)) {
                List<String> l = trainingConfig.getDataSetLabelMapping();
                Collections.replaceAll(l, fromName, toName);
            }
            if (trainingConfig.getDataSetFeatureMaskMapping() != null && trainingConfig.getDataSetFeatureMaskMapping().contains(fromName)) {
                List<String> l = trainingConfig.getDataSetFeatureMaskMapping();
                Collections.replaceAll(l, fromName, toName);
            }
            if (trainingConfig.getDataSetLabelMaskMapping() != null && trainingConfig.getDataSetLabelMaskMapping().contains(fromName)) {
                List<String> l = trainingConfig.getDataSetLabelMaskMapping();
                Collections.replaceAll(l, fromName, toName);
            }
        } catch (UnsupportedOperationException e) {
            log.warn("Could not update TrainingConfig references directly for rename {} -> {}. Lists may be immutable.", fromName, toName);
            // Consider logging instructions for manual update or providing setters that take new lists.
        }
    }


    /**
     * Updates the variable name property on the passed in variable, the reference in samediff, and returns the variable.
     * <p>
     * Note that if null for the new variable is passed in, it will just return the original input variable.
     * @param opToRename  note we pass in the op here for times when an op may have multiple outputs
     *                    when this is the case, we need to pass in the op to rename otherwise context gets lost
     *                    and subsequent rename attempts will not operate on the op.
     * @param varToUpdate the variable to update
     * @param newVarName  the new variable name
     * @return the passed in variable
     */
    public SDVariable updateVariableNameAndReference(SameDiffOp opToRename,SDVariable varToUpdate, String newVarName) {
        return updateVariableNameAndReference(opToRename, varToUpdate, newVarName,false);
    }

    /**
     * Updates the variable name property on the passed in variable, the reference in samediff, and returns the variable.
     * <p>
     * Note that if null for the new variable is passed in, it will just return the original input variable.
     *
     * @param varToUpdate the variable to update
     * @param newVarName  the new variable name
     * @return the passed in variable
     */
    public SDVariable updateVariableNameAndReference(SDVariable varToUpdate, String newVarName) {
        SameDiffOp op = ops.get(varToUpdate.name());
        return updateVariableNameAndReference(op,varToUpdate,newVarName);
    }


    /**
     * Updates the variable name property on the passed in variables, its reference in samediff, and returns the variable.
     *
     * @param variablesToUpdate the variable to update
     * @param newVariableNames  the new variable name
     * @return the updated, passed in variables
     */
    public SDVariable[] updateVariableNamesAndReferences(SDVariable[] variablesToUpdate, String[] newVariableNames) {

        int numVariables = variablesToUpdate.length;
        SDVariable[] updatedVariables = new SDVariable[numVariables];

        for (int i = 0; i < numVariables; i++) {
            SDVariable varToUpdate = variablesToUpdate[i];
            String name = newVariableNames == null ? null : newVariableNames[i];
            updatedVariables[i] = updateVariableNameAndReference(varToUpdate, name);
        }

        return updatedVariables;
    }

    /**
     * Associate the current SameDiff instance with all ops and variables.
     * This is necessary to ensure that when dealing with shared state (usually with a SameDiff function such
     * as "grad" - the backward function) we have the correct SameDiff instance set for all ops/SDVariables.<br>
     * If this is not done, arrays and shapes could be fetched from the incorrect SameDiff instance for some methods
     */
    protected void associateSameDiffWithOpsAndVariables() {
        for (SDVariable var : variableMap().values()) {
            var.setSameDiff(this);
        }
//        for(DifferentialFunction df : functionInstancesById.values()){
        for (SameDiffOp op : ops.values()) {
            DifferentialFunction df = op.getOp();
            df.setSameDiff(this);

            //TODO: This is ugly but seemingly necessary
            //Finally, also set the SDVariable for each op
            //Otherwise: could have an op pointing to this SameDiff instance, but op's SDVariable's sameDiff field pointing
            // to another SameDiff instance. At which point, they could fetch shapes and arrays from some other instance
            // (i.e., not from this one that is currently executing)
            SDVariable[] args = df.args();
            if (args != null) {
                for (SDVariable arg : args) {
                    arg.setSameDiff(this);
                }
            }

            SDVariable[] outputs = df.outputVariables();
            if (outputs != null) {
                for (SDVariable out : outputs) {
                    out.setSameDiff(this);
                }
            }
        }
    }


    protected int asFlatNode(String name, @NonNull SameDiff scope, @NonNull FlatBufferBuilder bufferBuilder) {
        int scopeName = bufferBuilder.createString(name);

        int flatNode = FlatNode.createFlatNode(bufferBuilder,
                scopeName,
                scopeName,
                OpType.LOGIC,
                10, // hardcoded value
                0,
                0,
                0,
                (byte) 0,
                0,
                0,
                0,
                0,
                -1,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0,0);

        return flatNode;
    }

    /**
     * Note: INTENDED FOR DEVELOPER USE<br>
     * This method extract base variable name and output index (if exists) from raw variable name.
     * I.e:
     * - if variable name is "Unstack_2", result will be Pair("Unstack_2", 0)
     * - if variable name is "Unstack_2:12", result will be Pair("Unstack_2", 12)
     *
     * @param varName
     * @return
     */
    public static Pair<String, Integer> parseVariable(@NonNull String varName) {
        if (!varName.contains(":")) {
            return Pair.pairOf(varName, 0);
        } else {
            val split = varName.split(":");
            val index = Integer.valueOf(split[split.length - 1]);
            if (split.length == 2)
                return Pair.pairOf(split[0], index);
            else {
                val builder = new StringBuilder();
                for (int e = 0; e < split.length - 1; e++) {
                    builder.append(split[e]);

                    if (e < split.length - 2)
                        builder.append(":");
                }

                return Pair.pairOf(builder.toString(), index);
            }
        }
    }

    /**
     * This method exports the current SameDiff instance into FlatBuffers format, returning the array ops and
     * all arrays as a ByteBuffer containing the FlatBuffers format data
     *
     * @param configuration       - ExecutorConfiguration to be embedded into serialized graph
     * @param includeUpdaterState If true: include the updater state (state for updaters such as Adam, Nesterov, AdaGrad etc)
     * @return a ByteBuffer holding the exported FlatBuffers representation of the graph
     */
    public ByteBuffer asFlatBuffers(@NonNull ExecutorConfiguration configuration, boolean includeUpdaterState) {
        return asFlatBuffers(0, configuration, includeUpdaterState);
    }

    @SneakyThrows
    public ByteBuffer asFlatBuffers(long graphId, @NonNull ExecutorConfiguration configuration, boolean includeUpdaterState) {
        // No stream drain: every array is serialized through the host read, which waits for that array's writer.
        val bufferBuilder = new FlatBufferBuilder(1024 * 1024);
        val idCounter = new AtomicInteger(0);

        val flatVariables = new ArrayList<Integer>();
        val flatOffsets = new ArrayList<Integer>();
        val flatNodes = new ArrayList<Integer>();

        val variableList = new ArrayList<>(variables());
        val reverseMap = new LinkedHashMap<String, Integer>();
        val forwardMap = new LinkedHashMap<String, Integer>();
        val framesMap = new LinkedHashMap<String, Integer>();

        int sequenceItemsOffset = -1;
        if (!sequences.isEmpty()) {
            int[] sequenceItems = new int[sequences.size()];
            int sequenceIdx = 0;
            for(Map.Entry<String,INDArray[]> sequence : sequences.entrySet()) {
                int sequenceName = bufferBuilder.createString(sequence.getKey());
                int[] arrays = new int[sequence.getValue().length];
                for(int i = 0; i < arrays.length; i++) {
                    arrays[i] = sequence.getValue()[i].toFlatArray(bufferBuilder);
                }
                int associatedVariables = SequenceItem.createAssociatedVariableVector(bufferBuilder, arrays);
                sequenceItems[sequenceIdx++] = SequenceItem.createSequenceItem(bufferBuilder,sequenceName,associatedVariables);
            }
            log.warn("Sequence serialization is present but FlatGraph schema doesn't directly support it. Sequences will not be included in the FlatBuffer.");
        }

        int idx = 0;
        val idxForOps = new IdentityHashMap<DifferentialFunction, Integer>();
        List<SDVariable> allVars = variables();
        for (SDVariable variable : allVars) {
            INDArray arr;
            if (variable.getVariableType() == VariableType.SEQUENCE) {
                INDArray[] seqArrays = sequences.get(variable.name());
                arr = (seqArrays != null && seqArrays.length > 0) ? seqArrays[0] : null;
            } else {
                arr = variable.getVariableType() == VariableType.ARRAY ? null : variable.getArr();
            }
            log.trace("Exporting variable: [{}]", variable.name());

            String varName = variable.name();
            int varIdx;
            int outputNum;
            Variable vMeta = variables.get(varName);
            if (vMeta == null) {
                log.warn("Internal Variable metadata not found for SDVariable: {}. Skipping.", varName);
                continue;
            }

            if (vMeta.getOutputOfOp() != null) {
                if(!ops.containsKey(vMeta.getOutputOfOp())) {
                    log.warn("Variable {} references output of op {} which is not found. Skipping variable.", varName, vMeta.getOutputOfOp());
                    continue;
                }
                DifferentialFunction df = ops.get(vMeta.getOutputOfOp()).getOp();
                if (!idxForOps.containsKey(df)) {
                    varIdx = idCounter.incrementAndGet();
                    idxForOps.put(df, varIdx);
                } else {
                    varIdx = idxForOps.get(df);
                }
                String[] outNames = df.outputVariablesNames();
                outputNum = ArrayUtils.indexOf(outNames, varName);
                if(outputNum < 0 && outNames != null && outNames.length > 0) {
                    log.warn("Variable name \"{}\" not found in list of outputs {} for function named {} of type {}.", varName, Arrays.toString(outNames), df.getOwnName(), df.opName());
                    outputNum = 0;
                    log.warn("Proceeding with outputNum = 0 for variable {} as fallback.", varName);
                } else if (outNames == null || outNames.length == 0) {
                    outputNum = 0;
                }
            } else {
                varIdx = idCounter.incrementAndGet();
                outputNum = 0;
            }

            reverseMap.put(variable.name(), varIdx);

            log.trace("Adding [{}] as [{}]", variable.name(), varIdx);
            int shapeOffset = 0;
            int nameOffset = bufferBuilder.createString(variable.name());
            int arrayOffset = 0;
            int idOffset = IntPair.createIntPair(bufferBuilder, varIdx, outputNum);
            byte varTypeByte = (byte) variable.getVariableType().ordinal();

            if (arr != null && (variable.isConstant() || variable.isPlaceHolder() || variable.getVariableType() == VariableType.VARIABLE || variable.getVariableType() == VariableType.SEQUENCE)) {
                arrayOffset = arr.toFlatArray(bufferBuilder);
            }

            if (variable.getVariableType() == VariableType.PLACEHOLDER) {
                val shp = variable.getShape();
                if(shp != null) {
                    shapeOffset = FlatVariable.createShapeVector(bufferBuilder, shp);
                }
            }

            int controlDepsOffset = 0;
            int controlDepsForOpOffset = 0;
            int controlDepsForVarOffset = 0;

            int[] cds = FlatBuffersMapper.mapOrNull(vMeta.getControlDeps(), bufferBuilder);
            if(cds != null)
                controlDepsOffset = FlatVariable.createControlDepsVector(bufferBuilder, cds);

            int[] cdsForOp = FlatBuffersMapper.mapOrNull(vMeta.getControlDepsForOp(), bufferBuilder);
            if(cdsForOp != null)
                controlDepsForOpOffset = FlatVariable.createControlDepForOpVector(bufferBuilder, cdsForOp);

            int[] cdsForVar = FlatBuffersMapper.mapOrNull(vMeta.getControlDepsForVar(), bufferBuilder);
            if(cdsForVar != null)
                controlDepsForVarOffset = FlatVariable.createControlDepsForVarVector(bufferBuilder, cdsForVar);

            int flatVariableOffset = FlatVariable.createFlatVariable(bufferBuilder,
                    idOffset,
                    nameOffset,
                    FlatBuffersMapper.getDataTypeAsByte(variable.dataType()),
                    shapeOffset,
                    arrayOffset,
                    -1,
                    varTypeByte,
                    controlDepsOffset,
                    controlDepsForOpOffset,
                    controlDepsForVarOffset);
            flatVariables.add(flatVariableOffset);
        }

        for (SameDiffOp op : ops.values()) {
            DifferentialFunction func = op.getOp();
            Integer fnId = idxForOps.get(func);
            if (fnId == null) {
                log.warn("Op {} ({}) was not found in idxForOps map, potentially unused or no outputs. Assigning new ID.", func.getOwnName(), func.opName());
                fnId = idCounter.incrementAndGet();
                idxForOps.put(func, fnId);
            }
            flatNodes.add(FlatBuffersMapper.asFlatNode(this, func, bufferBuilder, variableList, reverseMap, forwardMap, framesMap, idCounter, fnId));
        }

        int variablesVectorOffset = FlatGraph.createVariablesVector(bufferBuilder, Ints.toArray(flatVariables));
        int nodesVectorOffset = FlatGraph.createNodesVector(bufferBuilder, Ints.toArray(flatNodes));
        int outputsVectorOffset = FlatGraph.createOutputsVector(bufferBuilder, new int[]{});

        int numPlaceholders = 0;
        for (SDVariable v : variables()) {
            if (v.getVariableType() == VariableType.SEQUENCE) continue;
            if (v.isPlaceHolder()) {
                numPlaceholders++;
            }
        }
        int placeholdersVectorOffset = 0;
        if (numPlaceholders > 0) {
            int[] placeholderOffsetsArray = new int[numPlaceholders];
            int i = 0;
            for (SDVariable v : variables()) {
                if (v.getVariableType() == VariableType.SEQUENCE) continue;
                if (!v.isPlaceHolder())
                    continue;
                placeholderOffsetsArray[i++] = bufferBuilder.createString(v.name());
            }
            placeholdersVectorOffset = FlatGraph.createPlaceholdersVector(bufferBuilder, placeholderOffsetsArray);
        }

        List<String> lossVars = getLossVariables();
        int lossVariablesVectorOffset = 0;
        if (lossVars != null && !lossVars.isEmpty()) {
            int[] lossVarOffsetsArray = new int[lossVars.size()];
            for (int i = 0; i < lossVarOffsetsArray.length; i++) {
                lossVarOffsetsArray[i] = bufferBuilder.createString(lossVars.get(i));
            }
            lossVariablesVectorOffset = FlatGraph.createLossVariablesVector(bufferBuilder, lossVarOffsetsArray);
        }

        int trainingConfigStringOffset = 0;
        if (trainingConfig != null) {
            String json = trainingConfig.toJson();
            if (json != null && !json.isEmpty()) {
                trainingConfigStringOffset = bufferBuilder.createString(json);
            }
        }

        int updaterStateVectorOffset = 0;
        if (includeUpdaterState && updaterMap != null && !updaterMap.isEmpty()) {
            int[] updaterOffsetsArray = new int[updaterMap.size()];
            int updaterNum = 0;
            for (Map.Entry<String, GradientUpdater> g : updaterMap.entrySet()) {
                int paramNameOffset = bufferBuilder.createString(g.getKey());
                int stateKeyVectorOffset = 0;
                int stateValuesVectorOffset = 0;
                Map<String, INDArray> state = g.getValue().getState();
                if (state != null && !state.isEmpty()) {
                    int[] keysOffsets = new int[state.size()];
                    int[] valuesOffsets = new int[state.size()];
                    int i = 0;
                    for (Map.Entry<String, INDArray> e : state.entrySet()) {
                        keysOffsets[i] = bufferBuilder.createString(e.getKey());
                        valuesOffsets[i] = e.getValue().toFlatArray(bufferBuilder);
                        i++;
                    }
                    stateKeyVectorOffset = UpdaterState.createUpdaterStateKeysVector(bufferBuilder, keysOffsets);
                    stateValuesVectorOffset = UpdaterState.createUpdaterStateValuesVector(bufferBuilder, valuesOffsets);
                }
                updaterOffsetsArray[updaterNum++] = UpdaterState.createUpdaterState(bufferBuilder, paramNameOffset, stateKeyVectorOffset, stateValuesVectorOffset);
            }
            updaterStateVectorOffset = FlatGraph.createUpdaterStateVector(bufferBuilder, updaterOffsetsArray);
        }

        int configurationTableOffset = configuration.getFlatConfiguration(bufferBuilder);

        int metadataKeysVectorOffset = 0;
        int metadataValuesVectorOffset = 0;

        int subInstancesVectorOffset = 0;
        if (sameDiffFunctionInstances != null && !sameDiffFunctionInstances.isEmpty()) {
            List<Integer> subInstanceOffsetsList = new ArrayList<>();
            List<Map.Entry<String, SameDiff>> sortedSubInstances = new ArrayList<>(sameDiffFunctionInstances.entrySet());
            sortedSubInstances.sort(Map.Entry.comparingByKey());

            for (Map.Entry<String, SameDiff> entry : sortedSubInstances) {
                String subInstanceName = entry.getKey();
                SameDiff subInstance = entry.getValue();

                if (subInstanceName == null || subInstance == null) continue;

                int nameOffset = bufferBuilder.createString(subInstanceName);
                ByteBuffer subInstanceBuffer = subInstance.asFlatBuffers(0, configuration, false);

                byte[] subInstanceBytes = new byte[subInstanceBuffer.remaining()];
                subInstanceBuffer.get(subInstanceBytes);

                int serializedDataOffset = SameDiffSubInstance.createSerializedDataVector(bufferBuilder, subInstanceBytes);
                int subInstanceTableOffset = SameDiffSubInstance.createSameDiffSubInstance(bufferBuilder, nameOffset, serializedDataOffset);

                subInstanceOffsetsList.add(subInstanceTableOffset);
            }

            if (!subInstanceOffsetsList.isEmpty()) {
                int[] finalSubInstanceOffsets = new int[subInstanceOffsetsList.size()];
                for (int i = 0; i < subInstanceOffsetsList.size(); i++) {
                    finalSubInstanceOffsets[i] = subInstanceOffsetsList.get(i);
                }
                subInstancesVectorOffset = FlatGraph.createSubInstancesVector(bufferBuilder, finalSubInstanceOffsets);
            }
        }

        int fg = FlatGraph.createFlatGraph(bufferBuilder,
                graphId,
                variablesVectorOffset,
                nodesVectorOffset,
                outputsVectorOffset,
                configurationTableOffset,
                placeholdersVectorOffset,
                lossVariablesVectorOffset,
                trainingConfigStringOffset,
                updaterStateVectorOffset,
                metadataKeysVectorOffset,
                metadataValuesVectorOffset,
                subInstancesVectorOffset);

        bufferBuilder.finish(fg);

        synchronized (this) {
            for (Map.Entry<String, Integer> e : reverseMap.entrySet()) {
                if(this.variables.containsKey(e.getKey())) {
                    this.variables.get(e.getKey()).setVariableIndex(e.getValue());
                } else {
                    log.warn("Variable {} not found during final index update, likely skipped earlier.", e.getKey());
                }
            }
        }
        return bufferBuilder.dataBuffer();
    }
    /**
     * See {@link #asFlatGraph(long, ExecutorConfiguration, boolean)}.
     *
     * Uses the default {@link ExecutorConfiguration} with output mode as
     * {@link OutputMode#VARIABLE_SPACE}, execution mode as {@link ExecutionMode#SEQUENTIAL},
     * with profiling disabled and gather timings enabled.
     */
    public FlatGraph asFlatGraph(boolean includeUpdaterState) {
        return FlatGraph.getRootAsFlatGraph(this.asFlatBuffers(includeUpdaterState));
    }

    /**
     * This method returns FlatGraph structure
     *
     * @param configuration
     * @param includeUpdaterState If true: include the updater state (state for updaters such as Adam, Nesterov, AdaGrad etc)
     * @return
     */
    public FlatGraph asFlatGraph(long graphId, ExecutorConfiguration configuration, boolean includeUpdaterState) {
        return FlatGraph.getRootAsFlatGraph(asFlatBuffers(graphId, configuration, includeUpdaterState));
    }

    /**
     * This method exports the current SameDiff instance into FlatBuffers format, returning the array ops and
     * all arrays as a ByteBuffer containing the FlatBuffers format data
     *
     * Uses the default {@link ExecutorConfiguration} with output mode as
     * {@link OutputMode#VARIABLE_SPACE}, execution mode as {@link ExecutionMode#SEQUENTIAL},
     * with profiling disabled and gather timings enabled.
     *
     * @param includeUpdaterState If true: include the updater state (state for updaters such as Adam, Nesterov, AdaGrad etc)
     * @return a ByteBuffer holding the exported FlatBuffers representation of the graph
     */
    public ByteBuffer asFlatBuffers(boolean includeUpdaterState) {
        val configuration = ExecutorConfiguration.builder()
                .outputMode(OutputMode.VARIABLE_SPACE)
                .executionMode(org.nd4j.autodiff.execution.conf.ExecutionMode.SEQUENTIAL)
                .profilingMode(OpExecutioner.ProfilingMode.DISABLED)
                .gatherTimings(true)
                .build();

        return asFlatBuffers(configuration, includeUpdaterState);
    }


    /**
     * Loads a sharded model using {@link SDZSerializer}
     * @param outputZipFile
     * @return
     */
    public static SameDiff loadSharded(File outputZipFile) throws IOException {
        return loadSdz(outputZipFile, true);
    }

    /**
     * Explicitly load an SDZ model from file.
     *
     * @param file             SDZ/ZIP model file
     * @param loadUpdaterState If true, load updater state if present
     * @return Loaded SameDiff model
     */
    public static SameDiff loadSdz(@NonNull File file, boolean loadUpdaterState) {
        try {
            return SDZSerializer.load(file, loadUpdaterState);
        } catch (IOException e) {
            throw new RuntimeException("Error loading SameDiff SDZ model from file", e);
        }
    }

    /**
     * Explicitly load an SDZ model from file, loading updater state.
     *
     * @param file SDZ/ZIP model file
     * @return Loaded SameDiff model
     */
    public static SameDiff loadSdz(@NonNull File file) {
        return loadSdz(file, true);
    }

    /**
     * Explicitly load an SDZ model from an input stream.
     *
     * @param is               Input stream containing SDZ/ZIP bytes
     * @param loadUpdaterState If true, load updater state if present
     * @return Loaded SameDiff model
     */
    public static SameDiff loadSdz(@NonNull InputStream is, boolean loadUpdaterState) {
        File tempFile = ND4JFileUtils.createTempFile("SameDiffSdzFile", ".sdz");
        try {
            try (OutputStream os = new BufferedOutputStream(new FileOutputStream(tempFile))) {
                IOUtils.copy(is, os);
            }
            return SDZSerializer.load(tempFile, loadUpdaterState);
        } catch (IOException e) {
            throw new RuntimeException("Error loading SameDiff SDZ model from stream", e);
        } finally {
            tempFile.delete();
        }
    }

    /**
     * Explicitly load an SDZ model from an input stream, loading updater state.
     *
     * @param is Input stream containing SDZ/ZIP bytes
     * @return Loaded SameDiff model
     */
    public static SameDiff loadSdz(@NonNull InputStream is) {
        return loadSdz(is, true);
    }

    /**
     * Save a samediff instance (used for bigger models)
     * as a zip file.
     * @param file the file to save to
     * @param saveUpdaterState whether to save updater state
     * @param metaData  the metaData to save
     */
    public void saveSharded(File file,boolean saveUpdaterState,Map<String,String> metaData) throws IOException {
        SDZSerializer.save(this,file,saveUpdaterState,metaData);
    }

    /**
     * Save a samediff instance (used for bigger models)
     * as a zip file.
     * @param file the file to save to
     * @param saveUpdaterState whether to save updater state
     */
    public void saveSharded(File file,boolean saveUpdaterState) throws IOException {
        saveSharded(file,saveUpdaterState,Collections.emptyMap());
    }

    /**
     * Save an optimized SameDiff instance to a ZIP file (.sdz format).
     * Graph optimizations are applied before saving to produce a more efficient model for inference.
     * This includes operator fusion (e.g., matmul+add -&gt; xw_plus_b), constant folding, and dead code elimination.
     *
     * @param file             The file to save to (should end with .sdz)
     * @param saveUpdaterState Whether to save updater state (typically false for inference)
     * @param requiredOutputs  The output variable names that must be preserved during optimization.
     *                         These are the outputs you will use for inference.
     * @throws IOException If saving fails
     */
    public void saveShardedOptimized(File file, boolean saveUpdaterState, List<String> requiredOutputs) throws IOException {
        SDZSerializer.saveOptimized(this, file, saveUpdaterState, null, requiredOutputs);
    }

    /**
     * Save an optimized SameDiff instance to a ZIP file with a single output.
     * Graph optimizations are applied before saving.
     *
     * @param file             The file to save to (should end with .sdz)
     * @param saveUpdaterState Whether to save updater state
     * @param requiredOutput   The single output variable name to preserve
     * @throws IOException If saving fails
     */
    public void saveShardedOptimized(File file, boolean saveUpdaterState, String requiredOutput) throws IOException {
        SDZSerializer.saveOptimized(this, file, saveUpdaterState, requiredOutput);
    }

    /**
     * Save an optimized SameDiff instance with custom optimization passes.
     *
     * @param file             The file to save to
     * @param saveUpdaterState Whether to save updater state
     * @param metaData         Optional metadata to include
     * @param requiredOutputs  The output variable names to preserve
     * @param optimizations    Custom list of optimization passes to apply
     * @throws IOException If saving fails
     */
    public void saveShardedOptimized(File file, boolean saveUpdaterState, Map<String, String> metaData,
                                     List<String> requiredOutputs,
                                     List<OptimizerSet> optimizations) throws IOException {
        SDZSerializer.saveOptimized(this, file, saveUpdaterState, metaData, requiredOutputs, optimizations);
    }

    /**
     * Save the SameDiff instance to a file. Files can be loaded using {@link #load(File, boolean)}
     *
     * @param file             File to save to
     * @param saveUpdaterState If true: save the updater state (arrays etc for Adam, Nesterov, RmsProp etc). If false: don't save
     *                         the updater state. If you want to continue training after loading your model, this should be true,
     *                         however may increase the file size significantly.
     *                         If the network is to be used for inference only, set this to false to save space
     */
    public void save(@NonNull File file, boolean saveUpdaterState) {
        try {
            asFlatFile(file, saveUpdaterState);
        } catch (IOException e) {
            throw new RuntimeException("Error saving SameDiff instance to file", e);
        }
    }

    /**
     * As per {@link #save(File, boolean)} but the serialized SameDiff instance is written to the output stream instead.
     * Note that this temporarily saves to disk (using {@link ND4JFileUtils#createTempFile(String, String)} then copies all
     * file bytes to the stream
     *
     * @param outputStream Stream to write the serialized SameDiff instance to
     * @param saveUpdater  If true: save the updater state (arrays etc for Adam, Nesterov, RmsProp etc). If false: don't save
     *                     the updater state. If you want to continue training after loading your model, this should be true,
     *                     however may increase the file size significantly.
     *                     If the network is to be used for inference only, set this to false to save space.
     */
    public void save(@NonNull OutputStream outputStream, boolean saveUpdater) {
        File tempFile = ND4JFileUtils.createTempFile("SameDiffFile", "temp");
        try {
            save(tempFile, saveUpdater);
            if (!(outputStream instanceof BufferedOutputStream)) {
                outputStream = new BufferedOutputStream(outputStream);
            }
            try (OutputStream os = outputStream; InputStream is = new BufferedInputStream(new FileInputStream(tempFile))) {
                IOUtils.copy(is, os);
            } catch (IOException e) {
                throw new RuntimeException("Error writing to output stream (or reading from temp file)", e);
            }
        } finally {
            tempFile.delete();
        }
    }

    /**
     * Load the SameDiff instance previously saved with {@link #save(File, boolean)} (SDNB/FlatBuffer)
     * or {@link #saveSharded(File, boolean)} (SDZ/ZIP).
     *
     * @param file             The file to load the network from
     * @param loadUpdaterState If true - load the updater state (history etc for updaters such as Adam, Nesterov momentum, RMSProp etc).
     *                         For inference only, this should be false, as the updater state will take more memory, but
     *                         is not required for training.
     *                         If the network is to be trained further, this should be true.
     *                         The updater state can only be loaded if it was saved with the network.
     * @return The loaded SameDiff network
     */
    public static SameDiff load(@NonNull File file, boolean loadUpdaterState) {
        try {
            // Keep parity with native SDZ/SDNB loading behavior:
            // if this is a ZIP container (SDZ), use SDZ serializer; otherwise use flat-file SDNB path.
            if (isZipArchive(file)) {
                return SDZSerializer.load(file, loadUpdaterState);
            }
            return fromFlatFile(file, loadUpdaterState);
        } catch (IOException e) {
            throw new RuntimeException("Error loading SameDiff instance from file", e);
        }
    }

    /**
     * As per {@link #load(File, boolean)} but loading from an input stream.
     *
     * @param is               Input stream to load the saved network from
     * @param loadUpdaterState If true - load the updater state (history etc for updaters such as Adam, Nesterov momentum, RMSProp etc).
     *                         For inference only, this should be false, as the updater state will take more memory, but
     *                         is not required for training.
     *                         If the network is to be trained further, this should be true.
     *                         The updater state can only be loaded if it was saved with the network.
     * @return The loaded SameDiff network
     */
    public static SameDiff load(@NonNull InputStream is, boolean loadUpdaterState) {
        File tempFile = ND4JFileUtils.createTempFile("SameDiffFile", "temp");
        try {
            try (OutputStream os = new BufferedOutputStream(new FileOutputStream(tempFile))) {
                IOUtils.copy(is, os);
            }
            if (isZipArchive(tempFile)) {
                return SDZSerializer.load(tempFile, loadUpdaterState);
            }
            return fromFlatFile(tempFile, loadUpdaterState);
        } catch (IOException e) {
            throw new RuntimeException("Error loading SameDiff instance from file", e);
        } finally {
            tempFile.delete();
        }
    }

    private static boolean isZipArchive(@NonNull File file) throws IOException {
        if (!file.exists() || !file.isFile() || file.length() < 4) {
            return false;
        }

        byte[] magic = new byte[4];
        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            dis.readFully(magic);
        }

        if (magic[0] != 0x50 || magic[1] != 0x4B) {
            return false;
        }

        // Standard ZIP signatures:
        // local file header (03 04), empty archive (05 06), spanning/split archive (07 08)
        return (magic[2] == 0x03 && magic[3] == 0x04) ||
                (magic[2] == 0x05 && magic[3] == 0x06) ||
                (magic[2] == 0x07 && magic[3] == 0x08);
    }

    // ============================================================================================
    // ONNX Export Methods
    // ============================================================================================

    /**
     * Export this SameDiff instance to ONNX format.
     * <p>
     * This method exports the computation graph to the Open Neural Network Exchange (ONNX) format,
     * enabling interoperability with other ML frameworks like PyTorch, TensorFlow, and ONNX Runtime.
     * <p>
     * Example usage:
     * <pre>
     * SameDiff sd = SameDiff.create();
     * // ... build your graph ...
     * sd.exportToOnnx(new File("model.onnx"));
     * </pre>
     *
     * @param file The output file (typically with .onnx extension)
     * @throws IOException If export fails
     * @throws IllegalStateException if org.eclipse.deeplearning4j:samediff-import-onnx is not on the classpath, or
     *                               the graph contains operations that cannot be expressed in ONNX
     */
    public void exportToOnnx(@NonNull File file) throws IOException {
        OnnxExportProviders.get()
                .export(this, file, OnnxExportConfig.DEFAULT);
    }

    /**
     * Export this SameDiff instance to ONNX format with custom configuration.
     * <p>
     * The configuration allows control over:
     * <ul>
     *   <li>ONNX opset version (default: 13)</li>
     *   <li>IR version (default: 7)</li>
     *   <li>Producer name and version</li>
     *   <li>Whether to include training state</li>
     * </ul>
     *
     * @param file   The output file
     * @param config Export configuration
     * @throws IOException If export fails
     */
    public void exportToOnnx(@NonNull File file,
                             @NonNull OnnxExportConfig config) throws IOException {
        OnnxExportProviders.get().export(this, file, config);
    }

    /**
     * Export this SameDiff instance to ONNX format, writing to an output stream.
     *
     * @param outputStream The output stream to write to
     * @throws IOException If export fails
     */
    public void exportToOnnx(@NonNull OutputStream outputStream) throws IOException {
        OnnxExportProviders.get()
                .export(this, outputStream, OnnxExportConfig.DEFAULT);
    }

    /**
     * Export this SameDiff instance to ONNX format with training state.
     * <p>
     * This creates two files:
     * <ul>
     *   <li>The main ONNX model file</li>
     *   <li>A companion .training file with optimizer state</li>
     * </ul>
     * <p>
     * The training state can be reimported to continue training.
     *
     * @param file The output file
     * @throws IOException If export fails
     */
    public void exportToOnnxWithTraining(@NonNull File file) throws IOException {
        OnnxExportProviders.get()
                .export(this, file, OnnxExportConfig.WITH_TRAINING);
    }

    /**
     * Convert this SameDiff instance to ONNX bytes.
     * <p>
     * Useful for serving models or sending over network.
     *
     * @return The ONNX model as a byte array
     */
    public byte[] toOnnxBytes() {
        return OnnxExportProviders.get()
                .toBytes(this, OnnxExportConfig.DEFAULT);
    }

    /**
     * Check if this SameDiff instance can be fully exported to ONNX.
     * <p>
     * Returns true only if all operations in the graph have ONNX equivalents.
     *
     * @return true if the graph can be exported, false otherwise
     */
    public boolean canExportToOnnx() {
        return getUnsupportedOnnxOps().isEmpty();
    }

    /**
     * Get a list of operations that cannot be exported to ONNX.
     * <p>
     * Useful for debugging when {@link #canExportToOnnx()} returns false.
     *
     * @return List of unsupported operation names
     */
    public List<String> getUnsupportedOnnxOps() {
        return OnnxExportProviders.get()
                .unsupportedOperations(this, OnnxExportConfig.DEFAULT);
    }

    // ============================================================================================
    // End ONNX Export Methods
    // ============================================================================================

    /**
     * This method converts SameDiff instance to FlatBuffers and saves it to file which can be restored later<br>
     * This includes the updater state, if applicable.
     *
     * Uses the default {@link ExecutorConfiguration} with output mode as
     * {@link OutputMode#VARIABLE_SPACE}, execution mode as {@link ExecutionMode#SEQUENTIAL},
     * with profiling disabled and gather timings enabled.
     *
     * @param file File to save the FlatBuffers serialized graph (including arrays) to
     */
    public void asFlatFile(@NonNull File file) throws IOException {
        asFlatFile(file, true);
    }

    /**
     * See {@link #asFlatFile(File)} (File, ExecutorConfiguration, boolean)}.
     *
     * Uses the default {@link ExecutorConfiguration} with output mode as
     * {@link OutputMode#VARIABLE_SPACE}, execution mode as {@link ExecutionMode#SEQUENTIAL},
     * with profiling disabled and gather timings enabled.
     */
    public void asFlatFile(@NonNull File file, boolean withUpdaterState) throws IOException {
        SameDiffSerializer.save(this,file,withUpdaterState,Collections.emptyMap());
    }



    /**
     * Create a {@link SameDiff} instance from a file, including the updater state
     * The method to save the file is {@link #save(File, boolean)}
     *
     * @param file the file to load from
     * @return the loaded same diff instance
     * @throws IOException
     */
    public static SameDiff fromFlatFile(@NonNull File file) throws IOException {
        return fromFlatFile(file, true);
    }

    /**
     * Create a {@link SameDiff} instance from a file, optionally also loading the updater state
     * The method to save the file is {@link #save(File, boolean)}
     *
     * @param file             the file to load from
     * @param loadUpdaterState If true, load the updater state (Adam etc state). For training, use true. For inference, use false
     * @return the loaded same diff instance
     * @throws IOException
     */
    public static SameDiff fromFlatFile(@NonNull File file, boolean loadUpdaterState) throws IOException {
        try {
            return SameDiffSerializer.load(file, loadUpdaterState);
        } catch (IOException sdnbFailure) {
            // Only a file the SDNB loader rejected for its format can be a legacy (pre-SDNB) raw
            // FlatBuffers graph. Re-parsing an SDNB file after its load failed (a corrupt header,
            // an allocation failure) replaced the real error with an unrelated FlatBuffers one.
            if (!file.isFile() || SameDiffSerializer.isValidSdnbFile(file)) {
                throw sdnbFailure;
            }
            try {
                return fromFlatBuffers(ByteBuffer.wrap(Files.readAllBytes(file.toPath())), loadUpdaterState);
            } catch (IOException | RuntimeException legacyFailure) {
                IOException failure = new IOException("Could not load " + file.getAbsolutePath()
                        + " as a legacy FlatBuffers graph (it is not an SDNB file)", legacyFailure);
                failure.addSuppressed(sdnbFailure);
                throw failure;
            }
        }
    }

    /**
     * Create a {@link SameDiff}
     * instance from a byte buffers
     * instance.
     *
     * See {@link #fromFlatBuffers(ByteBuffer, boolean)}.  Loads updater state (loadUpdaterState is true).
     *
     * @param bbIn the input byte buffer
     * @return the created samediff instance
     * @throws IOException
     */
    public static SameDiff fromFlatBuffers(ByteBuffer bbIn) throws IOException {
        return fromFlatBuffers(bbIn, true);
    }

    /**
     * Create a {@link SameDiff}
     * instance from a byte buffers
     * instance.
     *
     * @param bbIn the input byte buffer
     * @param loadUpdaterState If true, load the updater state (Adam etc state). For training, use true. For inference, use false
     * @return the created samediff instance
     * @throws IOException
     */
    public static SameDiff fromFlatBuffers(ByteBuffer bbIn, boolean loadUpdaterState) throws IOException {

        FlatGraph fg = FlatGraph.getRootAsFlatGraph(bbIn);

        int numOps = fg.nodesLength();
        int numVars = fg.variablesLength();
        List<FlatNode> ops = new ArrayList<>(numOps);
        for (int i = 0; i < numOps; i++) {
            ops.add(fg.nodes(i));
        }
        List<FlatVariable> vars = new ArrayList<>(numVars);
        for (int i = 0; i < numVars; i++) {
            vars.add(fg.variables(i));
        }


        /* Reconstruct the graph
        We'll do the reconstruction manually here, rather than using sd.var(...), so that we have more control
        over the final result.
         */

        SameDiff sd = SameDiff.create();

        //Reconstruct placeholders
        int numPlaceholders = fg.placeholdersLength();
        Set<String> ph = new LinkedHashSet<>();
        for (int i = 0; i < numPlaceholders; i++) {
            ph.add(fg.placeholders(i));
        }

        //Reconstruct variables:
        Map<Pair<Integer, Integer>, SDVariable> variablesByNodeAndOutNum = new HashMap<>();
        Map<String, List<SDVariable>> variablesByName = new HashMap<>();
        for (FlatVariable v : vars) {
            int shapeLength = v.shapeLength();
            long[] shape = new long[shapeLength];
            for (int i = 0; i < shapeLength; i++) {
                shape[i] = v.shape(i);
            }

            String n = v.name();

            byte dtypeByte = v.dtype();
            DataType dtype = FlatBuffersMapper.getDataTypeFromByte(dtypeByte);

            //TODO Infer this properly! Could be constant, etc.
            VariableType vt = VariableType.values()[v.variabletype()];
            SDVariable var = new SDVariable(n, vt, sd, shape, dtype);
            sd.variables.put(n, Variable.builder().name(n).variable(var).build());
            Variable v2 = sd.variables.get(n);

            //Reconstruct control dependencies
            if(v.controlDepsLength() > 0) {
                int num = v.controlDepsLength();
                List<String> l = new ArrayList<>(num);
                for(int i = 0; i < num; i++) {
                    l.add(v.controlDeps(i));
                }
                v2.setControlDeps(l);
            }
            if(v.controlDepForOpLength() > 0) {
                int num = v.controlDepForOpLength();
                List<String> l = new ArrayList<>(num);
                for( int i = 0; i < num; i++) {
                    l.add(v.controlDepForOp(i));
                }
                v2.setControlDepsForOp(l);
            }

            if(v.controlDepsForVarLength() > 0) {
                int num = v.controlDepsForVarLength();
                List<String> l = new ArrayList<>(num);
                for(int i = 0; i < num; i++) {
                    l.add(v.controlDepsForVar(i));
                }
                v2.setControlDepsForVar(l);
            }



            FlatArray fa = v.ndarray();
            if (fa != null && vt != VariableType.ARRAY) {
                INDArray arr;
                try (MemoryWorkspace ws = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
                    arr = Nd4j.createFromFlatArray(fa);
                }
                if (vt == VariableType.CONSTANT) {
                    arr = Nd4j.getDeallocatorService().registerPendingConstant(arr);
                    try {
                        sd.setArrayForVariable(n, arr);
                    } finally {
                        Nd4j.getDeallocatorService().releasePendingConstant(arr);
                    }
                } else if (vt == VariableType.SEQUENCE) {
                    sd.sequences.put(n, new INDArray[]{arr});
                } else {
                    sd.setArrayForVariable(n, arr);
                }
            }

            IntPair id = v.id();    //First value: node (op) id. Second: output number
            variablesByNodeAndOutNum.put(new Pair<>(id.first(), id.second()), var);

            if (!variablesByName.containsKey(n)) {
                variablesByName.put(n, new ArrayList<SDVariable>());
            }

            List<SDVariable> list = variablesByName.get(n);
            list.add(var);
        }

        //Reconstruct ops:
        for (FlatNode fn : ops) {
            DifferentialFunction df = FlatBuffersMapper.fromFlatNode(fn);
            String name = fn.name();
            df.setSameDiff(sd);
            df.setOwnName(name);
            if (sd.ops.containsKey(name)) {
                sd.ops.get(name).setOp(df);
            } else {
                sd.ops.put(name, SameDiffOp.builder().name(name).op(df).build());
            }

            int outLength = fn.outputLength();
            int[] outs = new int[outLength];
            for (int i = 0; i < outLength; i++) {
                outs[i] = fn.output(i);
            }

            int opId = fn.id();

            //Work out inputs and outputs:
            int[] output = new int[fn.outputLength()];
            for (int i = 0; i < output.length; i++) {
                output[i] = fn.output(i);
            }
            int[] input = new int[fn.inputLength()];
            for (int i = 0; i < input.length; i++) {
                input[i] = fn.input(i);
            }
            IntPair[] inputPaired = new IntPair[fn.inputPairedLength()];
            List<Pair<Integer, Integer>> intPairList = new ArrayList<>();
            for (int i = 0; i < inputPaired.length; i++) {
                inputPaired[i] = fn.inputPaired(i);
                intPairList.add(new Pair<>(inputPaired[i].first(), inputPaired[i].second()));
            }

            String[] inputNames = new String[inputPaired.length];
            for (int i = 0; i < inputPaired.length; i++) {
                int nodeId = inputPaired[i].first();
                int nodeOutNum = inputPaired[i].second();
                SDVariable varIn = variablesByNodeAndOutNum.get(new Pair<>(nodeId, nodeOutNum));
                if (varIn == null) {
                    //The variable corresponding to this op was not
                }
                inputNames[i] = varIn.name();
            }
            SameDiffOp op = sd.ops.get(df.getOwnName());
            op.setInputsToOp(Arrays.asList(inputNames));

            //Reconstruct control dependencies
            if (fn.controlDepsLength() > 0) {
                int l = fn.controlDepsLength();
                List<String> list = new ArrayList<>(l);
                for( int i = 0; i < l; i++ ){
                    list.add(fn.controlDeps(i));
                }
                op.setControlDeps(list);
            }

            if (fn.varControlDepsLength() > 0) {
                int l = fn.varControlDepsLength();
                List<String> list = new ArrayList<>(l);
                for( int i = 0; i<l; i++ ){
                    list.add(fn.varControlDeps(i));
                }
                op.setVarControlDeps(list);
            }

            if (fn.controlDepForLength() > 0) {
                int l = fn.controlDepForLength();
                List<String> list = new ArrayList<>(l);
                for( int i = 0; i < l; i++ ){
                    list.add(fn.controlDepFor(i));
                }
                op.setControlDepFor(list);
            }


            //Record that input variables are input to this op
            for (String inName : inputNames) {
                Variable v = sd.getVariables().get(inName);
                if (v.getInputsForOp() == null) {
                    v.setInputsForOp(new ArrayList<String>());
                }
                if (!v.getInputsForOp().contains(df.getOwnName())) {
                    v.getInputsForOp().add(df.getOwnName());
                }
            }

            List<SDVariable> varsForOp = variablesByName.get(name);

            //Can't assume that variables for the op have all been defined. For example, if we export before execution in SameDiff
            //In theory, we can reconstruct the output variables (minus names) if we know the number of op outputs
            //And we can calculate the op outputs - in most cases - after the op has been created and parameters set
            int numOutputs = df.getNumOutputs();
            if (numOutputs <= 0) {
                numOutputs = fn.outputLength();
            }

            String[] varNames = null;
            if (varsForOp != null && varsForOp.size() == numOutputs) {
                varNames = new String[varsForOp.size()];
                for (int i = 0; i < varNames.length; i++) {
                    varNames[i] = varsForOp.get(i).name();
                    sd.getVariables().get(varNames[i]).setOutputOfOp(df.getOwnName());
                }
                sd.ops.get(df.getOwnName()).setOutputsOfOp(Arrays.asList(varNames));
            } else {
                //We're missing some variables...
                int outputNamesLength = fn.outputNamesLength();
                varNames = new String[outputNamesLength];
                for (int i = 0; i < outputNamesLength; i++) {
                    String n = fn.outputNames(i);
                    varNames[i] = n;
                    if (!sd.variables.containsKey(n)) {
                        //Need to create the variable - perhaps it wasn't exported. Note output of node -> can only be VARIABLE type
                        SDVariable var = new SDVariable(n, VariableType.VARIABLE, sd, null, null);
                        sd.variables.put(n, Variable.builder().name(n).variable(var).build());
                        variablesByNodeAndOutNum.put(new Pair<>(opId, i), var);
                    }
                    sd.getVariables().get(varNames[i]).setOutputOfOp(df.getOwnName());
                }
                sd.ops.get(df.getOwnName()).setOutputsOfOp(Arrays.asList(varNames));
            }

            //Check the op mapping int he variablesByNodeAndOutputNum
            //For multi-output ops, variables will have their own index, not related to the op index
            for (int i = 0; i < varNames.length; i++) {
                Pair<Integer, Integer> p = new Pair<>(opId, i);
                if (!variablesByNodeAndOutNum.containsKey(p)) {
                    variablesByNodeAndOutNum.put(p, sd.getVariable(varNames[i]));
                }
            }


            //note we configure the samediff instance for the function after we are sure the graph
            //knows about this op. The goal would be to configure left over variables that aren't properties
            //like LSTM weights, but maybe suitable in other circumstances as well.
            df.configureWithSameDiff(sd);
        }





        //Reconstruct loss variables
        if (fg.lossVariablesLength() > 0) {
            for (int i = 0; i < fg.lossVariablesLength(); i++) {
                sd.addLossVariable(fg.lossVariables(i));
            }
        }

        //Reconstruct training config
        String tc = fg.trainingConfig();
        if (tc != null) {
            sd.trainingConfig = TrainingConfig.fromJson(tc);
        }

        if (loadUpdaterState) {
            //Reconstruct updater state
            if (fg.updaterStateLength() > 0) {
                sd.updaterMap = new HashMap<>();
                int n = fg.updaterStateLength();
                for (int i = 0; i < n; i++) {
                    UpdaterState us = fg.updaterState(i);
                    String name = us.paramName();
                    int nKeys = us.updaterStateKeysLength();
                    Map<String, INDArray> m = new HashMap<>();
                    for (int j = 0; j < nKeys; j++) {
                        String key = us.updaterStateKeys(j);
                        FlatArray fa = us.updaterStateValues(j);
                        INDArray stateArr = Nd4j.createFromFlatArray(fa);
                        m.put(key, stateArr);
                    }

                    //Initialize the updater
                    GradientUpdater gu = sd.trainingConfig.getUpdater().instantiate(m, false);
                    sd.updaterMap.put(name, gu);
                }

                sd.initializedTraining = true;
            }
        }

        return sd;
    }

    /**
     * This method returns a text representation of the "flattened" graph.
     *
     * @return String representation of the graph
     * @see #summary()
     */
    public String asFlatPrint() {
        val sb = new StringBuilder();
        val fb = asFlatBuffers(false);

        val graph = FlatGraph.getRootAsFlatGraph(fb);

        sb.append("\nExternal variables:\n\n");
        for (int e = 0; e < graph.variablesLength(); e++) {
            FlatVariable var = graph.variables(e);
            INDArray ndarray = null;
            try (MemoryWorkspace ws = Nd4j.getWorkspaceManager().scopeOutOfWorkspaces()) {
                FlatArray fa = var.ndarray();
                if (fa != null) {
                    ndarray = Nd4j.createFromFlatArray(fa);
                }
            }

            sb.append(var.id().first())
                    .append(":<").append(var.name()).append("> ");
            if (ndarray == null) {
                sb.append("<no array>").append("; Values: ").append("<no array>").append(";\n");
            } else {
                sb.append(Arrays.toString(ndarray.shapeInfoDataBuffer().asInt())).append("; Values: ");
                if (ndarray.data() == null) {
                    //Empty array
                    sb.append("<empty array>");
                } else if (ndarray.dataType() == DataType.UTF8) {
                    sb.append("<string array>");
                } else {
                    if (ndarray.length() < 50) {
                        sb.append(Arrays.toString(ndarray.data().asFloat()).replaceAll(" ", ""));
                    } else {
                        //Array is too long - only tak. last few values...
                        sb.append("[");
                        for (int i = 0; i < 50; i++) {
                            if (i > 0)
                                sb.append(",");
                            sb.append(ndarray.data().getFloat(i));
                        }
                        sb.append("]");
                    }
                }
                sb.append(";\n");
            }

        }

        val map = Nd4j.getExecutioner().getCustomOperations();


        sb.append("\nOps sequence:\n\n");
        for (int e = 0; e < graph.nodesLength(); e++) {
            FlatNode node = graph.nodes(e);

            log.info("{}:<{}>", node.id(), node.name());
            sb.append(node.id())
                    .append(":<").append(node.name()).append("> ").append(FlatBuffersMapper.getTypeFromByte(node.opType()));

            if (FlatBuffersMapper.getTypeFromByte(node.opType()) != Op.Type.CUSTOM)
                sb.append(": ").append(node.opNum());
            else {
                val keys = map.keySet();
                String opName = null;
                for (val k : keys) {
                    val d = map.get(k);
                    if (d.getHash() == node.opNum())
                        opName = k;
                }

                if (opName == null)
                    opName = "unknown";

                sb.append(": ").append(opName);
            }

            sb.append("; Inputs: {");

            for (int i = 0; i < node.inputPairedLength(); i++) {
                IntPair pair = node.inputPaired(i);

                sb.append("[").append(pair.first()).append(":").append(pair.second()).append("]");

                if (i < node.inputPairedLength() - 1)
                    sb.append(", ");
            }

            sb.append("};");
            sb.append(" OpNum: {").append(node.opNum()).append("};");

            sb.append("\n");
        }


        return sb.toString();
    }





    /**
     * Freezes the model. Optionally, can be done in place.
     * Returns either a copy or this instance of the model with frozen variables.
     * A frozen model is not trainable with variables converted to constants.
     * @return
     */
    public SameDiff freeze(boolean inPlace) {
        SameDiff clone = inPlace ? this : dup();
        List<SDVariable> toConvert = new ArrayList<>();
        for(Map.Entry<String,Variable> varEntry : clone.variables.entrySet()) {
            SDVariable currVar = varEntry.getValue().getVariable();
            if (currVar.getVariableType() == VariableType.VARIABLE) {
                toConvert.add(currVar);
            }
        }
        // convertToConstants migrates each array from the VARIABLE holder to the
        // CONSTANT holder — a raw setVariableType would leave the frozen constants
        // unreadable (getArr: "Could not get array for variable ...").
        clone.convertToConstants(toConvert);
        return clone;
    }

    /**
     * Selectively freeze specific variables by converting them from VARIABLE to CONSTANT type.
     * Unlike {@link #freeze(boolean)} which freezes all variables, this method allows selective freezing.
     * Frozen variables will not be updated during training.
     *
     * @param variableNames Names of variables to freeze
     */
    public void freezeVariables(Collection<String> variableNames) {
        List<SDVariable> toConvert = new ArrayList<>();
        for (String name : variableNames) {
            Variable varMeta = variables.get(name);
            if (varMeta == null) {
                log.warn("Variable '{}' not found, skipping freeze", name);
                continue;
            }
            SDVariable var = varMeta.getVariable();
            if (var.getVariableType() == VariableType.VARIABLE) {
                toConvert.add(var);
                log.debug("Freezing variable: {}", name);
            }
        }
        // Delegate to convertToConstants: a raw setVariableType would leave the array
        // stranded in the VARIABLE holder, making the frozen constant unreadable.
        convertToConstants(toConvert);
    }

    /**
     * Selectively freeze specific variables by name.
     *
     * @param variableNames Names of variables to freeze
     */
    public void freezeVariables(String... variableNames) {
        freezeVariables(Arrays.asList(variableNames));
    }

    /**
     * Freeze variables matching the given regex patterns.
     *
     * @param patterns Regex patterns to match variable names
     */
    public void freezeMatching(String... patterns) {
        List<Pattern> compiled = new ArrayList<>();
        for (String pattern : patterns) {
            compiled.add(Pattern.compile(pattern));
        }

        List<String> toFreeze = new ArrayList<>();
        for (SDVariable var : variables()) {
            if (var.getVariableType() == VariableType.VARIABLE) {
                for (Pattern p : compiled) {
                    if (p.matcher(var.name()).matches()) {
                        toFreeze.add(var.name());
                        break;
                    }
                }
            }
        }
        freezeVariables(toFreeze);
    }

    /**
     * Freeze all variables whose names start with the given prefix.
     *
     * @param prefix Prefix to match
     */
    public void freezePrefix(String prefix) {
        freezeMatching("^" + Pattern.quote(prefix) + ".*");
    }

    /**
     * Unfreeze variables (convert from CONSTANT back to VARIABLE).
     * This allows previously frozen variables to be trained again.
     *
     * @param variableNames Names of variables to unfreeze
     */
    public void unfreezeVariables(Collection<String> variableNames) {
        List<SDVariable> toConvert = new ArrayList<>();
        for (String name : variableNames) {
            Variable varMeta = variables.get(name);
            if (varMeta == null) {
                log.warn("Variable '{}' not found, skipping unfreeze", name);
                continue;
            }
            SDVariable var = varMeta.getVariable();
            if (var.getVariableType() == VariableType.CONSTANT) {
                toConvert.add(var);
                log.debug("Unfreezing variable: {}", name);
            }
        }
        // Delegate to convertToVariables: a raw setVariableType would leave the array
        // stranded in the CONSTANT holder, making the trainable variable unreadable.
        convertToVariables(toConvert);
    }

    /**
     * Unfreeze variables by name.
     *
     * @param variableNames Names of variables to unfreeze
     */
    public void unfreezeVariables(String... variableNames) {
        unfreezeVariables(Arrays.asList(variableNames));
    }

    /**
     * Unfreeze variables matching the given regex patterns.
     *
     * @param patterns Regex patterns to match variable names
     */
    public void unfreezeMatching(String... patterns) {
        List<Pattern> compiled = new ArrayList<>();
        for (String pattern : patterns) {
            compiled.add(Pattern.compile(pattern));
        }

        List<String> toUnfreeze = new ArrayList<>();
        for (SDVariable var : variables()) {
            if (var.getVariableType() == VariableType.CONSTANT) {
                for (Pattern p : compiled) {
                    if (p.matcher(var.name()).matches()) {
                        toUnfreeze.add(var.name());
                        break;
                    }
                }
            }
        }
        unfreezeVariables(toUnfreeze);
    }

    /**
     * All constants are converted to variables, also called unfreezing a graph.
     * Frozen graphs are graphs where all differentiable variables are converted to
     *  constants.
     * This is used when unfreezing a graph for training.
     * A graph is usually frozen when importing a model.
     *
     */
    public void convertConstantsToVariables() {
        convertToVariables(variables().stream().filter(input -> input.getVariableType() == VariableType.CONSTANT)
                .collect(Collectors.toList()));
    }

    /**
     * Returns the constants in this graph
     * @return a set of constants in this graph
     */
    public Set<SDVariable> constants() {
        return variableMap().entrySet().stream().filter(input -> input.getValue().isConstant())
                .map(input -> input.getValue())
                .collect(Collectors.toSet());
    }


    /**
     * Returns the placeholders in this graph
     * @return the set of placeholders in this graph
     */
    public Set<SDVariable> placeHolders() {
        return variableMap().entrySet().stream().filter(input -> input.getValue().isPlaceHolder())
                .map(input -> input.getValue())
                .collect(Collectors.toSet());
    }

    /**
     * Generate and return a String representation of the current SameDiff instance<br>
     * Reports variables, ops, SameDiff function instances, and (where possible) array shapes.<br>
     * For ops, the input and output variables are reported.<br>
     * For variables, the ops that they are inputs to - or outputs of - are also reported
     * Note there is also {@link #summary(boolean) } which allows
     * printing full sub graphs if more output is needed.
     * This summary() call defaults to false for printing the sub graphs.
     *
     * @return A String representation of the SameDiff instance
     */
    public String summary() {
        return summary(false);
    }


    /**
     * Generate and return a String representation of the current SameDiff instance<br>
     * Reports variables, ops, SameDiff function instances, and (where possible) array shapes.<br>
     * For ops, the input and output variables are reported.<br>
     * For variables, the ops that they are inputs to - or outputs of - are also reported
     *
     * @return A String representation of the SameDiff instance
     */
    public String summary(boolean printSubGraphs) {

        Map<String, SDVariable> varMap = variableMap();
        DifferentialFunction[] functions = ops();


        int countVarsWithArrays = 0;
        for (String s : varMap.keySet()) {
            if (getArrForVarName(s) != null) {
                countVarsWithArrays++;
            }
        }

        StringBuilder sb = new StringBuilder();
        String format = "%-25s%-20s";
        sb.append("--- Summary ---\n");
        sb.append(String.format(format, "Variables:", varMap.size())).append(" (").append(countVarsWithArrays).append(" with arrays)").append("\n")
                .append(String.format(format, "Functions:", functions.length)).append("\n")
                .append(String.format(format, "SameDiff Function Defs:", sameDiffFunctionInstances.size())).append("\n")
                .append("Loss function variables: ").append(getLossVariables())
                .append("\n\n");

        sb.append("--- Variables ---\n");
        //Work out which function - if any - this arg is an output of...
        Map<String, String> outputOfFn = new HashMap<>();
        int maxLengthOutputOf = 22;     //Length of "- Output Of Function -"
        int maxLengthOfName = 8;       //Length of "- Name -"
        for (String s : varMap.keySet()) {
            String outputOf = null;
            for (SameDiffOp op : ops.values()) {
                List<String> outputsOfOp = op.getOutputsOfOp();
                if (outputsOfOp != null && outputsOfOp.contains(s)) {
                    outputOf = op.getName();
                    break;
                }
            }

            if (outputOf == null) {
                outputOf = "<none>";
            } else {
                DifferentialFunction d = getOpById(outputOf);
                outputOf = d.getOwnName() + "(" + d.opName() + ")";
            }
            outputOfFn.put(s, outputOf);
            maxLengthOutputOf = Math.max(maxLengthOutputOf, outputOf.length());
            maxLengthOfName = Math.max(maxLengthOfName, s.length());
        }
        maxLengthOutputOf += 2;
        maxLengthOfName += 2;

        //Create the output for values:
        format = "%-" + maxLengthOfName + "s%-20s%-20s%-20s%-" + maxLengthOutputOf + "s%-20s";
        sb.append(String.format(format, "- Name -", "- Array Shape -", "- Variable Type -", "- Data Type-", "- Output Of Function -", "- Inputs To Functions -")).append("\n");
        for (String s : varMap.keySet()) {
            INDArray arr = getArrForVarName(s);
            String arrayShape = "-";
            if (arr != null) {
                arrayShape = Arrays.toString(arr.shape());
            } else if (varMap.get(s).isPlaceHolder()) {
                SDVariable v = varMap.get(s);
                long[] phShape = v.placeholderShape();
                if (phShape != null) {
                    arrayShape = Arrays.toString(phShape);
                }
            }
            String varType = getVariable(s).getVariableType().toString();
            String dtype = getVariable(s).dataType().toString();

            List<String> argNames = variables.get(s).getInputsForOp();
            String dfArrStr = "";
            if (argNames != null) {
                dfArrStr = argNames.toString();
            }

            String outputOfStr = outputOfFn.get(s);

            sb.append(String.format(format, s, arrayShape, varType, dtype, outputOfStr, dfArrStr)).append("\n");
        }

        sb.append("\n\n--- Functions ---\n");

        //First: work out the amount of space we need for inputs and outputs...
        List<String> dfInputStr = new ArrayList<>();
        List<String> dfOutputStr = new ArrayList<>();
        int maxInLength = 10;       //Length of "- Inputs -"
        int maxOutLength = 11;      //Length of "- Outputs -"
        int maxOpNameLength = 17;   //Default to min of 17 - length of "- Function Name -"
        int maxDfClassNameLength = 10;  //Default to min of 10
        for (DifferentialFunction df : functions) {
            String[] argNames = df.argNames();
            String[] outNames = df.outputVariablesNames();

            String argStr = Arrays.toString(argNames);
            String outStr = Arrays.toString(outNames);

            maxInLength = Math.max(maxInLength, argStr.length());
            maxOutLength = Math.max(maxOutLength, outStr.length());

            dfInputStr.add(argStr);
            dfOutputStr.add(outStr);

            String name = df.getOwnName() == null ? df.opName() : df.getOwnName();
            maxOpNameLength = Math.max(maxOpNameLength, name.length());
            maxDfClassNameLength = Math.max(maxDfClassNameLength, df.getClass().getSimpleName().length());
        }
        //Extra padding space
        maxInLength += 2;
        maxOutLength += 2;
        maxOpNameLength += 2;
        maxDfClassNameLength += 2;


        format = "%-5s%-" + maxOpNameLength + "s%-" + maxDfClassNameLength + "s%-" + maxInLength + "s%-" + maxOutLength + "s";
        sb.append(String.format(format, "", "- Function Name -", "- Op -", "- Inputs -", "- Outputs -")).append("\n");
        for (int i = 0; i < functions.length; i++) {
            DifferentialFunction df = functions[i];
            String fnName = df.getOwnName() == null ? df.opName() : df.getOwnName();

            sb.append(String.format(format, i, fnName, df.getClass().getSimpleName(), dfInputStr.get(i), dfOutputStr.get(i))).append("\n");
        }

        if (sameDiffFunctionInstances.size() > 0 && printSubGraphs) {
            sb.append("\n\n--- SameDiff Defined Functions ---\n");
            format = "%-20s%-15s%-15s%-15s";
            sb.append(String.format(format, "- Name -", "- Variables -", "- Functions -", "- Fn Defs -")).append("\n");
            for (Map.Entry<String, SameDiff> e : sameDiffFunctionInstances.entrySet()) {
                SameDiff sd = e.getValue();
                sb.append("Function of name \n" + e.getKey());
                sb.append("-----------------------------------------------------------------\n");
                sb.append(sd.summary(printSubGraphs)).append("\n");
                sb.append("-----------------------------------------------------------------\n");
            }
        } else if(printSubGraphs) {
            sb.append("\n\n--- SameDiff Defined Functions ---\n");
            format = "%-20s%-15s%-15s%-15s";
            sb.append(String.format(format, "- Name -", "- Variables -", "- Functions -", "- Fn Defs -")).append("\n");
            for (Map.Entry<String, SameDiff> e : sameDiffFunctionInstances.entrySet()) {
                SameDiff sd = e.getValue();
                int vars = sd.variableMap().size();
                int fns = (sd.ops() == null ? 0 : sd.ops().length);
                int defFns = sd.definedFunctionNames().size();

                sb.append(String.format(format, e.getKey(), vars, fns, defFns)).append("\n");
            }
        }

        return sb.toString();
    }




    /**
     * Invoke a sub graph and return the outputs
     * aliased as outputs specified in the parent graph.
     * Since no outputs are specified, this will just use the outputs
     * generated by the normal {@link #generateNewVarName(String, int)}
     *
     * Inputs will be derived from the inputs arguments of the parent
     * assuming to be the same names.
     * @return the outputs fo the op
     */
    public SDVariable[] invoke(Invoke.InvokeParams invokeParams) {
        SDVariable[] outputs =  new Invoke(this,invokeParams).outputVariables();
        return outputs;
    }


    /**
     * Performs a dry run execution to show the DAG of operations that would be executed.
     * This method traces through the execution path without actually computing arrays,
     * useful for debugging and understanding execution flow.
     *
     * @param outputs The output variables to trace execution for
     * @return A DAGExecutionPlan containing the execution order and dependencies
     */
    public DAGExecutionPlan dryRunExecutionDAG(String... outputs) {
        return dryRunExecutionDAG(Arrays.asList(outputs));
    }

    /**
     * Performs a dry run execution to show the DAG of operations that would be executed.
     * This method traces through the execution path without actually computing arrays,
     * useful for debugging and understanding execution flow with frame context for control flow.
     *
     * @param outputs The output variables to trace execution for
     * @return A DAGExecutionPlan containing the execution order and dependencies
     */
    public DAGExecutionPlan dryRunExecutionDAG(Collection<String> outputs) {
        Preconditions.checkArgument(outputs != null && !outputs.isEmpty(), "At least one output must be specified");

        // Validate all outputs exist
        for (String output : outputs) {
            Preconditions.checkState(variables.containsKey(output), "Output variable '%s' does not exist", output);
        }

        DAGExecutionPlan plan = new DAGExecutionPlan();
        Set<String> visited = new HashSet<>();
        Set<String> executing = new HashSet<>(); // For cycle detection
        Map<String, Set<String>> dependencies = new HashMap<>();
        List<String> executionOrder = new ArrayList<>();

        // Trace execution for each output starting from OUTER_FRAME
        for (String output : outputs) {
            traceExecutionDAGWithFrame(output, "OUTER_FRAME", 0, null, visited, executing, dependencies, executionOrder, plan);
        }

        plan.setExecutionOrder(executionOrder);
        plan.setDependencies(dependencies);
        plan.setRequestedOutputs(new ArrayList<>(outputs));

        return plan;
    }

    /**
     * Enhanced recursive method that tracks frame context for control flow operations
     */
    /**
     * Enhanced recursive method that tracks frame context for control flow operations
     */
    private void traceExecutionDAGWithFrame(String varName, String frame, int iteration, String parentFrame,
                                            Set<String> visited, Set<String> executing,
                                            Map<String, Set<String>> dependencies, List<String> executionOrder,
                                            DAGExecutionPlan plan) {

        String frameKey = varName + "@" + frame + ":*"; // Use * for iteration since we're analyzing structure, not executing

        if (visited.contains(frameKey)) {
            return; // Already processed in this frame context
        }

        if (executing.contains(frameKey)) {
            // This is expected for loops - mark as cycle but continue analysis
            plan.addCycle(varName + " in frame " + frame + " (loop structure)");
            return;
        }

        Variable var = variables.get(varName);
        if (var == null) {
            plan.addMissingVariable(varName);
            return;
        }

        executing.add(frameKey);

        // Add variable info to plan with frame context (iteration=0 for structure analysis)
        plan.addVariableWithFrame(varName, var.getVariable().getVariableType(), var.getVariable().dataType(),
                frame, 0, parentFrame);

        // Handle different variable types
        switch (var.getVariable().getVariableType()) {
            case CONSTANT:
            case PLACEHOLDER:
                plan.addLeafVariable(varName);
                break;

            case VARIABLE:
                plan.addTrainableVariable(varName);
                break;

            case ARRAY:
                String producingOpName = var.getOutputOfOp();
                if (producingOpName != null) {
                    SameDiffOp op = ops.get(producingOpName);
                    if (op != null) {
                        traceOperationDAGWithFrame(op, varName, frame, 0, parentFrame,
                                visited, executing, dependencies, executionOrder, plan);
                    } else {
                        plan.addOrphanedVariable(varName, producingOpName);
                    }
                } else {
                    plan.addOrphanedVariable(varName, null);
                }
                break;

            case SEQUENCE:
                plan.addSequenceVariable(varName);
                break;
        }

        executing.remove(frameKey);
        visited.add(frameKey);
    }

    /**
     * Trace the DAG for a specific operation with frame awareness
     */
    private void traceOperationDAGWithFrame(SameDiffOp op, String outputVar, String currentFrame, int currentIteration,
                                            String parentFrame, Set<String> visited, Set<String> executing,
                                            Map<String, Set<String>> dependencies, List<String> executionOrder,
                                            DAGExecutionPlan plan) {

        String opName = op.getName();
        DifferentialFunction df = op.getOp();

        // Determine frame transitions based on operation type
        FrameInfo frameInfo = analyzeFrameTransition(df, currentFrame, currentIteration, parentFrame);

        String opFrameKey = opName + "@" + frameInfo.outputFrame + ":" + frameInfo.outputIteration;

        if (plan.isOperationProcessed(opFrameKey)) {
            return; // Already processed this operation in this frame context
        }

        // For Enter operations, we need to trace what's INSIDE the frame
        if (df instanceof Enter) {
            Enter enter =
                    (Enter) df;
            String newFrame = enter.getFrameName();

            // Find all operations that execute within this frame
            traceFrameContents(newFrame, currentFrame, plan, visited, executing, dependencies, executionOrder);
        }

        // Get operation inputs and trace them in the correct frame context
        List<String> inputs = op.getInputsToOp();
        Set<String> opDependencies = new HashSet<>();

        if (inputs != null) {
            for (String input : inputs) {
                traceExecutionDAGWithFrame(input, frameInfo.inputFrame, frameInfo.inputIteration,
                        frameInfo.inputParentFrame, visited, executing, dependencies, executionOrder, plan);
                opDependencies.add(input);
            }
        }

        // Record operation in execution plan with frame information
        plan.addOperationWithFrame(opName, df.opName(), df.getClass().getSimpleName(),
                inputs, op.getOutputsOfOp(), frameInfo);

        dependencies.put(opFrameKey, opDependencies);

        if (!executionOrder.contains(opFrameKey)) {
            executionOrder.add(opFrameKey);
        }

        // Check for control dependencies
        List<String> controlDeps = op.getControlDeps();
        if (controlDeps != null && !controlDeps.isEmpty()) {
            plan.addControlDependencies(opFrameKey, controlDeps);
        }

        List<String> varControlDeps = op.getVarControlDeps();
        if (varControlDeps != null && !varControlDeps.isEmpty()) {
            plan.addVariableControlDependencies(opFrameKey, varControlDeps);
        }

        plan.addFrameOperation(opFrameKey, frameInfo.frameTransition, frameInfo.outputFrame, frameInfo.outputParentFrame);
    }

    /**
     * Trace all operations that belong to a specific frame
     */
    private void traceFrameContents(String frameName, String parentFrame, DAGExecutionPlan plan,
                                    Set<String> visited, Set<String> executing,
                                    Map<String, Set<String>> dependencies, List<String> executionOrder) {

        // Find all Enter operations that target this frame
        for (SameDiffOp op : ops.values()) {
            if (op.getOp() instanceof Enter) {
                Enter enter =
                        (Enter) op.getOp();
                if (frameName.equals(enter.getFrameName())) {
                    // Trace what this Enter operation leads to within the frame
                    List<String> outputs = op.getOutputsOfOp();
                    if (outputs != null) {
                        for (String output : outputs) {
                            traceVariableUsageInFrame(output, frameName, 0, parentFrame, plan, visited, executing, dependencies, executionOrder);
                        }
                    }
                }
            }
        }
    }

    /**
     * Trace how a variable is used within a specific frame
     */
    private void traceVariableUsageInFrame(String varName, String frame, int iteration, String parentFrame,
                                           DAGExecutionPlan plan, Set<String> visited, Set<String> executing,
                                           Map<String, Set<String>> dependencies, List<String> executionOrder) {

        Variable var = variables.get(varName);
        if (var == null) return;

        // Find all operations in this frame that use this variable
        List<String> inputsForOp = var.getInputsForOp();
        if (inputsForOp != null) {
            for (String opName : inputsForOp) {
                SameDiffOp op = ops.get(opName);
                if (op != null) {
                    // Check if this operation should execute in the current frame
                    if (shouldOpExecuteInFrame(op.getOp(), frame)) {
                        traceOperationDAGWithFrame(op, varName, frame, iteration, parentFrame,
                                visited, executing, dependencies, executionOrder, plan);
                    }
                }
            }
        }
    }

    /**
     * Determine if an operation should execute within a given frame
     */
    private boolean shouldOpExecuteInFrame(DifferentialFunction op, String frame) {
        // Exit operations move out of the frame
        if (op instanceof Exit) {
            return false;
        }

        // Enter operations transition into a new frame
        if (op instanceof Enter) {
            Enter enter =
                    (Enter) op;
            return !frame.equals(enter.getFrameName()); // Execute in parent frame, not target frame
        }

        // Most operations execute within their current frame
        return true;
    }

    /**
     * Analyze how an operation affects frame transitions
     */
    private FrameInfo analyzeFrameTransition(DifferentialFunction op, String currentFrame, int currentIteration, String parentFrame) {
        FrameInfo frameInfo = new FrameInfo();

        // Default: same frame for input and output
        frameInfo.inputFrame = currentFrame;
        frameInfo.inputIteration = currentIteration;
        frameInfo.inputParentFrame = parentFrame;
        frameInfo.outputFrame = currentFrame;
        frameInfo.outputIteration = currentIteration;
        frameInfo.outputParentFrame = parentFrame;

        // Handle control flow operations that change frames
        if (op instanceof Enter) {
            Enter enter =
                    (Enter) op;
            frameInfo.outputFrame = enter.getFrameName();
            frameInfo.outputIteration = 0;
            frameInfo.outputParentFrame = currentFrame;
            frameInfo.frameTransition = FrameTransition.ENTER;
            frameInfo.targetFrame = enter.getFrameName();

        } else if (op instanceof Exit) {
            frameInfo.outputFrame = parentFrame != null ? parentFrame : "OUTER_FRAME";
            frameInfo.outputIteration = 0;
            frameInfo.outputParentFrame = null;
            frameInfo.frameTransition = FrameTransition.EXIT;

        } else if (op instanceof NextIteration) {
            frameInfo.outputIteration = currentIteration + 1;
            frameInfo.frameTransition = FrameTransition.NEXT_ITERATION;

        } else if (op instanceof Switch) {
            frameInfo.frameTransition = FrameTransition.SWITCH;

        } else if (op instanceof Merge) {
            frameInfo.frameTransition = FrameTransition.MERGE;

        } else if (op instanceof LoopCond) {
            frameInfo.frameTransition = FrameTransition.LOOP_CONDITION;
        }

        return frameInfo;
    }

    /**
     * Recursive method to trace the execution DAG for a given variable
     */
    private void traceExecutionDAG(String varName, Set<String> visited, Set<String> executing,
                                   Map<String, Set<String>> dependencies, List<String> executionOrder,
                                   DAGExecutionPlan plan) {

        if (visited.contains(varName)) {
            return; // Already processed
        }

        if (executing.contains(varName)) {
            // Cycle detected
            plan.addCycle(varName);
            return;
        }

        Variable var = variables.get(varName);
        if (var == null) {
            plan.addMissingVariable(varName);
            return;
        }

        executing.add(varName);

        // Add variable info to plan
        plan.addVariable(varName, var.getVariable().getVariableType(), var.getVariable().dataType());

        // Handle different variable types
        switch (var.getVariable().getVariableType()) {
            case CONSTANT:
            case PLACEHOLDER:
                // These don't require computation
                plan.addLeafVariable(varName);
                break;

            case VARIABLE:
                // Training variables - check if they have dependencies
                plan.addTrainableVariable(varName);
                break;

            case ARRAY:
                // Array variables are outputs of operations
                String producingOpName = var.getOutputOfOp();
                if (producingOpName != null) {
                    SameDiffOp op = ops.get(producingOpName);
                    if (op != null) {
                        traceOperationDAG(op, varName, visited, executing, dependencies, executionOrder, plan);
                    } else {
                        plan.addOrphanedVariable(varName, producingOpName);
                    }
                } else {
                    plan.addOrphanedVariable(varName, null);
                }
                break;

            case SEQUENCE:
                plan.addSequenceVariable(varName);
                break;
        }

        executing.remove(varName);
        visited.add(varName);
    }

    /**
     * Trace the DAG for a specific operation
     */
    private void traceOperationDAG(SameDiffOp op, String outputVar, Set<String> visited, Set<String> executing,
                                   Map<String, Set<String>> dependencies, List<String> executionOrder,
                                   DAGExecutionPlan plan) {

        String opName = op.getName();

        if (plan.isOperationProcessed(opName)) {
            return; // Already processed this operation
        }

        // Get operation inputs
        List<String> inputs = op.getInputsToOp();
        Set<String> opDependencies = new HashSet<>();

        if (inputs != null) {
            for (String input : inputs) {
                // Recursively trace input dependencies
                traceExecutionDAG(input, visited, executing, dependencies, executionOrder, plan);
                opDependencies.add(input);
            }
        }

        // Record operation in execution plan
        plan.addOperation(opName, op.getOp().opName(), op.getOp().getClass().getSimpleName(),
                inputs, op.getOutputsOfOp());

        dependencies.put(opName, opDependencies);

        // Add to execution order (topological order)
        if (!executionOrder.contains(opName)) {
            executionOrder.add(opName);
        }

        // Check for control dependencies
        List<String> controlDeps = op.getControlDeps();
        if (controlDeps != null && !controlDeps.isEmpty()) {
            plan.addControlDependencies(opName, controlDeps);
        }
    }

    /**
     * Returns a formatted string representation of the execution DAG
     */
    public String getExecutionDAGSummary(String... outputs) {
        return getExecutionDAGSummary(Arrays.asList(outputs));
    }

    /**
     * Returns a formatted string representation of the execution DAG
     */
    public String getExecutionDAGSummary(Collection<String> outputs) {
        DAGExecutionPlan plan = dryRunExecutionDAG(outputs);
        return plan.formatSummary();
    }

    /**
     * Prints the execution DAG to console
     */
    public void printExecutionDAG(String... outputs) {
        log.debug("{}", getExecutionDAGSummary(outputs));
    }

    /**
     * Invoke a sub graph and return the outputs
     * aliased as outputs specified in the parent graph.
     * Since no outputs are specified, this will just use the outputs
     * generated by the normal {@link #generateNewVarName(String, int)}
     *
     * Inputs will be derived from the inputs arguments of the parent
     * assuming to be the same names.
     * @param desiredOutputNames the desired output names of the variables
     * @return the outputs fo the op
     */
    public SDVariable[] invoke(String[] desiredOutputNames, Invoke.InvokeParams invokeParams) {
        SDVariable[] outputs =  new Invoke(this,invokeParams).outputVariables();
        SDVariable[] finalRet = new SDVariable[outputs.length];
        for(int i = 0; i < outputs.length; i++) {
            finalRet[i] = sd.updateVariableNameAndReference(outputs[i],desiredOutputNames[i],true);
        }

        return finalRet;
    }



    /**
     * For internal use only.
     * Creates a new distinct block name from baseName.
     * Block names are used by If and While
     */
    public String newBlockName(String baseName) {

        if (baseName == null)
            return null;

        if (!blockNames.contains(baseName)) {
            blockNames.add(baseName);
            return baseName;
        } else {
            int i = 1;
            while (blockNames.contains(baseName + "_" + i)) {
                i++;
            }
            blockNames.add(baseName + "_" + i);
            return baseName + "_" + i;
        }
    }



    /**
     * Generate a new, distinct op name of the form &lt;base&gt;_#.
     * <p>
     * Applies name scope if active.
     *
     * @param base  The base name to use
     * @param force Whether to force the result name to be the same as base.
     */
    public String getOpName(String base, boolean force) {
        base = nameWithScope(base);

        if (force && ops.containsKey(base))
            throw new IllegalArgumentException("Op with name \"" + base + "\" already exists");
        else if (force)
            return base;

        int start = 1;

        // if we already have a name like "op_2", start from trying "op_3"
        if (base.contains("_") && base.matches(".*_\\d+")) {
            // extract number used to generate base
            Matcher num = Pattern.compile("(.*)_(\\d+)").matcher(base);
            // extract argIndex used to generate base
            if (num.find()) {
                start = Integer.parseInt(num.group(2));
                base = num.group(1);
            }
        }

        String name = base;
        for (int i = start; true; i++) {

            // ensure that there are no variables that look like they are outputs of this op
            boolean varWithName = false;
            if(!variables.prefixMap(name).isEmpty())
                varWithName = true;

            if (!ops.containsKey(name) && !varWithName)
                break;

            name = base + "_" + i;
        }
        return name;
    }

    /**
     * See {@link #getOpName(String, boolean)}
     * force is false
     */
    public String getOpName(String base) {
        return getOpName(base, false);
    }

    /**
     * Generate a new, distinct variable name of the form &lt;base&gt;_#[:#].
     * <p>
     * Applies name scopes if active.
     *
     * @param base       The base of the name.
     * @param argIndex   The argument index, used in the ":#".  A value of 0 (or negative) does not include the ":#" part.
     * @param existingOp Whether to generate an distinct operation name from base (if false), or just use base (if true).
     */
    public String generateNewVarName(String base, int argIndex, boolean existingOp) {

        base = nameWithScope(base);

        if (argIndex > 0 && base.contains(":")) {
            Matcher num = Pattern.compile("(.*):(\\d+)").matcher(base);
            // extract argIndex used to generate base
            if (num.find()) {
                argIndex = Integer.parseInt(num.group(2)) + 1;
                base = num.group(1);
            }
        }

        if (!existingOp)
            base = getOpName(base);

        if (argIndex > 0)
            base += ":" + argIndex;

        if (variables.containsKey(base))
            throw new IllegalArgumentException("Variable with name \"" + base + "\" already exists");

        return base;
    }

    /**
     * See {@link #generateNewVarName(String, int, boolean)}
     * existingOp is true.
     */
    public String generateNewVarName(String base, int argIndex) {
        return generateNewVarName(base, argIndex, true);
    }

    /**
     * Returns an unused variable name of the format &lt;base&gt;_#.
     *
     * Intended to be used for custom variables (like weights), arguments and op outputs should use {@link #generateNewVarName(String, int)}.
     */
    public String generateDistinctCustomVariableName(String base){
        if(!variables.containsKey(base))
            return base;

        int inc = 1;

        while(variables.containsKey(base + "_" + inc)){
            inc++;
        }

        return base + "_" + inc;
    }


    @Override
    public String toString(){
        return "SameDiff(nVars=" + variables.size() + ",nOps=" + ops.size() + ")";
    }



    /**
     * See {@link #ifCond(String, String, SameDiffNoArgSingleLambda, SameDiffNoArgSingleLambda, SameDiffNoArgSingleLambda)}
     */
    public SDVariable ifCond(@NonNull SameDiffNoArgSingleLambda cond,
                             @NonNull SameDiffNoArgSingleLambda trueBody, @NonNull SameDiffNoArgSingleLambda falseBody){
        return ifCond(null, null, cond, trueBody, falseBody);
    }


    /**
     * See {@link #ifCond(String, String, SameDiffNoArgSingleLambda, SameDiffNoArgSingleLambda, SameDiffNoArgSingleLambda)}
     */
    public SDVariable ifCond(String ifName, @NonNull SameDiffNoArgSingleLambda cond,
                             @NonNull SameDiffNoArgSingleLambda trueBody, @NonNull SameDiffNoArgSingleLambda falseBody){
        return ifCond(null, ifName, cond, trueBody, falseBody);
    }

    /**
     * Constructs a If statement using the tensorflow style control flow operations (Switch and Merge)
     *
     * If the result of cond is true, returns the result of trueBody, otherwise returns the result of falseBody
     *
     * Note that cond and body lambdas are only called once to construct the graph.  The constructed graph is used to evaluate.
     *
     * See <a href="http://download.tensorflow.org/paper/white_paper_tf_control_flow_implementation_2017_11_1.pdf">Tensorflow Control Flow Implementation</a>
     *
     * @param outputName Name to give the output variable.  If null, doesn't rename
     * @param ifName  The name of the if block.  If null, uses "if"
     * @param cond  A lambda evaluating to the if condition
     * @param trueBody  A lambda to be executed if cond is true (the if block)
     * @param falseBody  A lambda to be executed if cond is false (the else block)
     * @return The value of trueBody if cond is true, or falseBody if it isn't
     */
    public SDVariable ifCond(String outputName, String ifName, @NonNull SameDiffNoArgSingleLambda cond,
                             @NonNull SameDiffNoArgSingleLambda trueBody, @NonNull SameDiffNoArgSingleLambda falseBody){
        return ControlFlow.ifCond(this,outputName,ifName,cond,trueBody,falseBody);
    }

    /**
     * See {@link #whileLoop(String[], String, SDVariable[], SameDiffSingleLambda, SameDiffLambda)}
     */
    public SDVariable[] whileLoop(@NonNull SDVariable[] loopVars,
                                  @NonNull SameDiffSingleLambda cond, @NonNull SameDiffLambda body){
        return whileLoop(null, null, loopVars, cond, body);
    }

    /**
     * See {@link #whileLoop(String[], String, SDVariable[], SameDiffSingleLambda, SameDiffLambda)}
     */
    public SDVariable[] whileLoop(String loopName, @NonNull SDVariable[] loopVars,
                                  @NonNull SameDiffSingleLambda cond, @NonNull SameDiffLambda body) {
        return whileLoop(null, loopName, loopVars, cond, body);
    }


    /**
     * Constructs a While loop using the tensorflow style control flow operations (Switch, Merge, Enter, Exit, and NextIteration)
     *
     * Repeatedly executes body on the loop variables and updates them with the results, until cond evaluates to false
     *
     * Note that cond and body lambdas are only called once to construct the graph.  The constructed graph is used for further iterations.
     *
     * See <a href="http://download.tensorflow.org/paper/white_paper_tf_control_flow_implementation_2017_11_1.pdf">Tensorflow Control Flow Implementation</a>
     *
     * @param outputNames  Names to give the output variables.  If null, doesn't rename
     * @param loopName  The name of the loop block and frame (must be unique).  If null, uses "if"
     * @param loopVars  Loop variables' inputs
     * @param cond  A lambda evaluating to the loop condition
     * @param body  A lambda doing the loop operation and returning the new loop variable values
     * @return  The values of the loop variables once condition is false
     */
    public SDVariable[] whileLoop(String[] outputNames, final String loopName, @NonNull SDVariable[] loopVars,
                                  @NonNull SameDiffSingleLambda cond, @NonNull SameDiffLambda body) {

        return ControlFlow.whileLoop(this,outputNames,loopName,loopVars,cond,body);
    }

    /**
     * Loop with conditions.
     * For more information see the underlyign class
     * {@link ControlFlow#loopWithConditions(String[], String, SameDiff, SameDiff, String, SDVariable[], String[], String[])}
     * @param loopParams the loop parameters to loop with
     * @return
     */
    public SDVariable[]  loopWithConditions(ControlFlow.LoopParams loopParams) {
        return loopWithConditions(null,loopParams);
    }



    /**
     * Execute an operation once and cache all outputs
     * @param opName The name of the operation to execute
     * @param requestedOutputVariable The specific output variable requested
     * @return The array for the requested output variable
     */
    public INDArray computeOperationEagerly(String opName, String requestedOutputVariable) {
        SameDiffOp opMeta = ops.get(opName);
        if (opMeta == null) {
            log.warn("Operation not found: {}", opName);
            return null;
        }

        DifferentialFunction op = opMeta.getOp();

        // Check if all outputs for this operation are already cached
        String[] outputNames = getOutputsForOp(op);
        if (outputNames != null && areAllOutputsCached(outputNames)) {
            return getEagerArrForVarName(requestedOutputVariable);
        }

        // Validate inputs are ready
        if (!areInputsReady(opMeta)) {
            log.warn("Inputs not ready for operation: {}", opName);
            return null;
        }

        // Execute operation once using built-in shape calculation
        List<INDArray> results = executeOperationWithShapeValidation(op);

        // Cache all results
        if (results != null && outputNames != null) {
            for (int i = 0; i < Math.min(results.size(), outputNames.length); i++) {
                setEagerArrForVarName(outputNames[i], results.get(i));

                // Update variable metadata
                SDVariable outputVar = getVariable(outputNames[i]);
                if (outputVar != null) {
                    outputVar.setShape(results.get(i).shape());
                    if (outputVar.dataType() == DataType.UNKNOWN) {
                        outputVar.setDataType(results.get(i).dataType());
                    }
                }
            }
        }

        return getEagerArrForVarName(requestedOutputVariable);
    }

    /**
     * Execute operation using built-in shape calculation and validation
     */
    private List<INDArray> executeOperationWithShapeValidation(DifferentialFunction op) {
        try {
            if (op instanceof CustomOp) {
                return executeCustomOpEagerly((CustomOp) op);
            } else if (op instanceof BaseOp) {
                return executeBaseOpEagerly((BaseOp) op);
            } else {
                log.warn("Unsupported operation type: {}", op.getClass().getName());
                return null;
            }
        } catch (Exception e) {
            log.warn("Failed to execute operation {}: {}", op.opName(), e.getMessage(), e);
            return null;
        }
    }

    /**
     * Execute CustomOp with shape validation
     */
    private List<INDArray> executeCustomOpEagerly(CustomOp customOp) {
        try {
            // Ensure inputs are set from SameDiff arrays
            ensureCustomOpInputsReady(customOp);

            // Use built-in shape calculation
            List<DataBuffer> outputDescs = customOp.calculateOutputShape();
            if (outputDescs == null || outputDescs.isEmpty()) {
                log.warn("Could not calculate output shapes for CustomOp: {}", customOp.opName());
                return null;
            }

            // Allocate output arrays
            List<INDArray> outputArrays = new ArrayList<>();
            for (DataBuffer desc : outputDescs) {
                outputArrays.add(Nd4j.createFromDescriptor(desc));
            }

            // Close shape descriptors after creating arrays to prevent leak
            for (DataBuffer desc : outputDescs) {
                try {
                    desc.close();
                } catch (Exception e) {
                    // Ignore close errors
                }
            }

            // Save inputs before clearing, then set outputs for execution
            List<INDArray> savedInputs = new ArrayList<>(customOp.inputArguments());
            customOp.clearArrays();
            for (INDArray input : savedInputs) {
                customOp.addInputArgument(input);
            }
            for (INDArray output : outputArrays) {
                customOp.addOutputArgument(output);
            }

            try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
                ctx.setInputArrays(customOp.inputArguments());
                ctx.setOutputArrays(customOp.outputArguments());
                ctx.setIArguments(customOp.iArgs());
                ctx.setTArguments(customOp.tArgs());
                ctx.setBArguments(customOp.bArgs());
                ctx.setDArguments(customOp.dArgs());

                INDArray[] results = Nd4j.getExecutioner().exec(customOp, ctx);
                return Arrays.asList(results);
            }

        } catch (Exception e) {
            log.warn("Failed to execute CustomOp {}: {}", customOp.opName(), e.getMessage());
            return null;
        }
    }

    /**
     * Ensure BaseOp inputs are properly set from SameDiff arrays
     */
    private void ensureBaseOpInputsReady(BaseOp baseOp) {
        SDVariable[] args = baseOp.args();
        if (args != null && args.length > 0) {
            if (baseOp.x() == null) {
                INDArray xArr = getArrForVarName(args[0].name());
                baseOp.setX(xArr);
            }

            if (args.length > 1 && baseOp.y() == null) {
                INDArray yArr = getArrForVarName(args[1].name());
                baseOp.setY(yArr);
            }
        }
    }


    /**
     * Execute BaseOp with shape validation
     */
    private List<INDArray> executeBaseOpEagerly(BaseOp baseOp) {
        try {
            // Ensure inputs are set
            ensureBaseOpInputsReady(baseOp);

            // Calculate output shape using existing BaseOp logic
            long[] outputShape = calculateBaseOpOutputShape(baseOp);
            if (outputShape == null) {
                log.warn("Could not calculate output shape for BaseOp: {}", baseOp.opName());
                return null;
            }

            // Infer output datatype
            DataType outputDataType = inferBaseOpOutputDataType(baseOp);

            // Allocate output array
            INDArray outputArray = Nd4j.create(outputDataType, outputShape);
            baseOp.setZ(outputArray);

            // Execute
            try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
                if (baseOp.y() != null) {
                    ctx.setInputArrays(baseOp.x(), baseOp.y());
                } else {
                    ctx.setInputArrays(baseOp.x());
                }
                ctx.setOutputArrays(baseOp.z());

                INDArray result = Nd4j.getExecutioner().exec(baseOp, ctx);
                return Arrays.asList(result);
            }

        } catch (Exception e) {
            log.warn("Failed to execute BaseOp {}: {}", baseOp.opName(), e.getMessage());
            return null;
        }
    }

    /**
     * Calculate output shape for BaseOp using existing methods
     */
    private long[] calculateBaseOpOutputShape(BaseOp baseOp) {
        if (baseOp.x() == null) {
            return null;
        }

        Op.Type opType = baseOp.opType();
        switch (opType) {
            case TRANSFORM_SAME:
            case TRANSFORM_FLOAT:
            case TRANSFORM_STRICT:
                return baseOp.x().shape();

            case PAIRWISE:
            case PAIRWISE_BOOL:
                if (baseOp.y() != null) {
                    return Shape.broadcastOutputShape(baseOp.x().shape(), baseOp.y().shape());
                }
                return baseOp.x().shape();

            case REDUCE_FLOAT:
            case REDUCE_LONG:
            case REDUCE_BOOL:
            case REDUCE_SAME:
                if (baseOp instanceof ReduceOp) {
                    ReduceOp reduceOp = (ReduceOp) baseOp;
                    return Shape.reductionShape(
                            baseOp.x(),
                            reduceOp.dimensionsArr(),
                            true,
                            reduceOp.isKeepDims());
                }
                break;

            default:
                break;
        }

        return baseOp.x().shape();
    }

    /**
     * Ensure CustomOp inputs are properly set from SameDiff arrays
     */
    private void ensureCustomOpInputsReady(CustomOp customOp) {
        if (customOp.numInputArguments() == 0) {
            DynamicCustomOp dynamicCustomOp =(DynamicCustomOp)  customOp;
            SDVariable[] args = dynamicCustomOp.args();
            if (args != null) {
                for (SDVariable arg : args) {
                    INDArray arr = getArrForVarName(arg.name());
                    if (arr != null) {
                        customOp.addInputArgument(arr);
                    }
                }
            }
        }
    }

    /**
     * Infer output data type for BaseOp
     */
    private DataType inferBaseOpOutputDataType(BaseOp baseOp) {
        Op.Type opType = baseOp.opType();
        switch (opType) {
            case TRANSFORM_SAME:
            case TRANSFORM_STRICT:
                return baseOp.x().dataType();

            case TRANSFORM_FLOAT:
            case REDUCE_FLOAT:
                return baseOp.x().dataType().isFPType() ? baseOp.x().dataType() : DataType.FLOAT;

            case REDUCE_LONG:
            case INDEXREDUCE:
                return DataType.LONG;

            case REDUCE_BOOL:
            case PAIRWISE_BOOL:
                return DataType.BOOL;

            case PAIRWISE:
                return DataType.FLOAT; // Safe default

            default:
                return baseOp.x().dataType();
        }
    }

    /**
     * Check if all outputs for an operation are cached
     */
    private boolean areAllOutputsCached(String[] outputNames) {
        for (String outputName : outputNames) {
            if (!getEagerArrays().hasArray(outputName)) {
                return false;
            }
        }
        return true;
    }

    /**
     * Check if all inputs for an operation are ready with better validation
     */
    private boolean areInputsReady(SameDiffOp opMeta) {
        if (opMeta == null || opMeta.getOp() == null) {
            return false;
        }

        DifferentialFunction op = opMeta.getOp();
        String[] inputNames = getInputsForOp(op);

        if (inputNames == null || inputNames.length == 0) {
            // No inputs required - operation can execute
            return true;
        }

        for (String inputName : inputNames) {
            if (!isVariableReadyForExecution(inputName)) {
                if (log.isDebugEnabled()) {
                    log.debug("Input variable '{}' not ready for operation '{}' ({})",
                            inputName, op.getOwnName(), op.opName());
                }
                return false;
            }
        }

        return true;
    }

    /**
     * Variable-level validation: Check if a specific variable can be used as input to operations.
     * This is called by areOperationInputsReady() for each input variable.
     */
    private boolean isVariableReadyForExecution(String varName) {
        // Check if variable exists in graph
        Variable varMeta = variables.get(varName);
        if (varMeta == null) {
            return false;
        }

        // 1. Check if array is already cached/computed
        if (arrayAlreadyExistsForVarName(varName)) {
            INDArray arr = getArrForVarName(varName);
            if (arr != null && !arr.isEmpty()) {
                return true;
            }
        }

        // 2. Check eager arrays cache
        if (eagerArrays.hasArray(varName)) {
            INDArray arr = eagerArrays.getArray(varName);
            if (arr != null && !arr.isEmpty()) {
                return true;
            }
        }

        // 3. Handle different variable types
        switch (varMeta.getVariable().getVariableType()) {
            case CONSTANT:
                // Constants should always have arrays
                return arrayAlreadyExistsForVarName(varName);

            case PLACEHOLDER:
                // Placeholders are ready if:
                // a) User provided data, OR
                // b) They have defined shape and we're in appropriate execution mode
                if (arrayAlreadyExistsForVarName(varName)) {
                    return true;
                }

                // Don't auto-create placeholders during import/graph building
                if (isInGraphBuildingMode()) {
                    return false;
                }

                // Only consider placeholder ready if user explicitly provided data
                return eagerArrays.hasArray(varName);

            case ARRAY:
                // ARRAY variables need their producing operation to have executed
                String producingOp = varMeta.getOutputOfOp();
                if (producingOp == null) {
                    // Orphaned array variable
                    return false;
                }

                // Check if producing operation has already executed and cached results
                if (arrayAlreadyExistsForVarName(varName)) {
                    return true;
                }

                // This prevents infinite loops and premature execution
                return false;

            default:
                return arrayAlreadyExistsForVarName(varName);
        }
    }


    /**
     * SDVariable-level validation helper: Check if the inputs to a variable's producing operation
     * are ready. This is used by SDVariable.areInputsReady() and should NOT recurse into execution.
     *
     * This is different from areOperationInputsReady() which is used for actual execution decisions.
     */
    private boolean areProducingOperationInputsReady(Variable varMeta) {
        if (varMeta.getOutputOfOp() == null) {
            // Not an operation output - check if variable itself is ready
            return isVariableReadyForExecution(varMeta.getVariable().name());
        }

        SameDiffOp opMeta = ops.get(varMeta.getOutputOfOp());
        return areInputsReady(opMeta);
    }

    /**
     * Enhanced validation that prevents execution with malformed inputs.
     * Call this before attempting any operation execution.
     */
    private void validateInputsForExecution(DifferentialFunction op) {
        String[] inputNames = getInputsForOp(op);
        if (inputNames == null) {
            return;
        }

        for (int i = 0; i < inputNames.length; i++) {
            String inputName = inputNames[i];

            if (!isVariableReadyForExecution(inputName)) {
                throw new IllegalStateException(String.format(
                        "Input variable '%s' at index %d for operation '%s' (%s) is not ready for execution. " +
                                "Variable exists in graph but has no array data.",
                        inputName, i, op.getOwnName(), op.opName()));
            }

            // Additional validation: check array is not null/empty
            INDArray arr = getArrForVarName(inputName);
            if (arr == null) {
                throw new IllegalStateException(String.format(
                        "Input variable '%s' for operation '%s' has null array",
                        inputName, op.getOwnName()));
            }

            if (arr.isEmpty() && !isEmptyArrayExpected(op, i)) {
                throw new IllegalStateException(String.format(
                        "Input variable '%s' for operation '%s' has empty array when non-empty expected",
                        inputName, op.getOwnName()));
            }
        }
    }

    /**
     * Check if empty arrays are expected for specific operations/indices.
     */
    private boolean isEmptyArrayExpected(DifferentialFunction op, int inputIndex) {
        // Some operations legitimately accept empty arrays
        // Add operation-specific logic here if needed
        return false;
    }


    /**
     * Comprehensive check for variable array readiness
     */
    private boolean isVariableArrayReady(String varName) {
        // Check eager arrays first
        if (getEagerArrays().hasArray(varName)) {
            return true;
        }

        // Check variable arrays
        if (getVariablesArrays().hasArray(varName)) {
            return true;
        }

        // Check constant arrays
        if (getConstantArrays().hasArray(varName)) {
            return true;
        }

        // Check if variable exists and has shape info for placeholders
        Variable var = variables.get(varName);
        if (var != null && var.getVariable().getVariableType() == VariableType.PLACEHOLDER) {
            SDVariable sdVar = getVariable(varName);
            if (sdVar != null && sdVar.getShape() != null) {
                // Placeholder with known shape - can create array if needed
                return true;
            }
        }

        return false;
    }

    /**
     * Get array with proper fallback logic
     */
    private INDArray getArrayForVariable(String varName) {
        // Try eager arrays first
        if (getEagerArrays().hasArray(varName)) {
            return getEagerArrays().getArray(varName);
        }

        // Try variable arrays
        if (getVariablesArrays().hasArray(varName)) {
            return getVariablesArrays().getArray(varName);
        }

        // Try constant arrays
        if (getConstantArrays().hasArray(varName)) {
            return getConstantArrays().getArray(varName);
        }

        // Try standard getter
        INDArray arr = getArrForVarName(varName);
        if (arr != null) {
            return arr;
        }

        // Last resort: create array for placeholder if possible
        Variable var = variables.get(varName);
        if (var != null && var.getVariable().getVariableType() == VariableType.PLACEHOLDER) {
            SDVariable sdVar = getVariable(varName);
            if (sdVar != null && sdVar.getShape() != null) {
                return createPlaceholderArray(sdVar);
            }
        }

        return null;
    }

    /**
     * Create array for placeholder with validation
     */
    private INDArray createPlaceholderArray(SDVariable placeholder) {
        long[] shape = placeholder.getShape();
        DataType dataType = placeholder.dataType();

        if (shape == null) {
            log.warn("Cannot create array for placeholder {} - no shape information", placeholder.name());
            return null;
        }

        // Ensure positive dimensions
        long[] positiveShape = new long[shape.length];
        for (int i = 0; i < shape.length; i++) {
            positiveShape[i] = shape[i] <= 0 ? 1 : shape[i];
        }

        if (dataType == DataType.UNKNOWN) {
            dataType = DataType.FLOAT; // Safe default
        }

        log.debug("Creating placeholder array for {} with shape {} and type {}",
                placeholder.name(), Arrays.toString(positiveShape), dataType);

        INDArray arr = Nd4j.zeros(dataType, positiveShape);
        setEagerArrForVarName(placeholder.name(), arr);
        return arr;
    }


    /**
     * Loop with conditions.
     * For more information see the underlying class
     * {@link ControlFlow#loopWithConditions(String[], String, SameDiff, SameDiff, String, SDVariable[], String[], String[])}
     * @param loopParams the loop parameters to loop with
     * @return
     */
    public SDVariable[]  loopWithConditions(String[] outputNames,ControlFlow.LoopParams loopParams) {
        loopParams.setParent(this);
        SDVariable[] ret = ControlFlow.loopWithConditions(loopParams);
        if(outputNames != null)
            for(int i = 0; i < ret.length; i++) {
                ret[i] = updateVariableNameAndReference(ret[i],outputNames[i]);
            }

        return ret;
    }




}
