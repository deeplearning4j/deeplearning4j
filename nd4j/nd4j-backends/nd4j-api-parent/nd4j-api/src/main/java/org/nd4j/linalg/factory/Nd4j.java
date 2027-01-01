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

package org.nd4j.linalg.factory;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.imports.converters.DifferentialFunctionClassHolder;
import org.nd4j.linalg.api.concurrency.DeviceIDProvider;
import org.nd4j.linalg.api.blas.BLASLapackDelegator;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin;
import org.nd4j.common.config.ND4JClassLoading;
import org.nd4j.linalg.factory.ops.*;
import org.nd4j.linalg.profiler.data.eventlogger.EventLogger;
import org.nd4j.linalg.profiler.data.eventlogger.EventType;
import org.nd4j.linalg.profiler.data.eventlogger.LogEvent;
import org.nd4j.linalg.profiler.data.eventlogger.ObjectAllocationType;
import org.nd4j.nativeblas.BaseNativeNDArrayFactory;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.linalg.api.ops.contract.KernelSpecSideLoader;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.shade.guava.primitives.Longs;
import lombok.NonNull;
import lombok.val;
import org.apache.commons.io.FileUtils;
import org.apache.commons.io.IOUtils;
import org.apache.commons.io.LineIterator;
import org.apache.commons.lang3.ArrayUtils;
import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.indexer.*;
import org.nd4j.autodiff.samediff.serde.FlatBuffersMapper;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.context.Nd4jContext;
import org.nd4j.graph.FlatArray;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.*;
import org.nd4j.linalg.api.buffer.factory.DataBufferFactory;
import org.nd4j.linalg.api.buffer.util.DataTypeUtil;
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.api.concurrency.BasicAffinityManager;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.memory.MemoryWorkspace;
import org.nd4j.linalg.api.memory.MemoryWorkspaceManager;
import org.nd4j.linalg.api.memory.MultiBackendWorkspace;
import org.nd4j.linalg.api.memory.MultiBackendWorkspaceManager;
import org.nd4j.linalg.api.memory.conf.DeviceAwareWorkspaceConfiguration;
import org.nd4j.linalg.api.ndarray.*;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.DefaultOpExecutioner;
import org.nd4j.linalg.api.ops.executioner.DefaultMultiBackendExecutioner;
import org.nd4j.linalg.api.ops.executioner.KernelPluginManager;
import org.nd4j.linalg.api.ops.executioner.KernelSelectionConfig;
import org.nd4j.linalg.api.ops.executioner.KernelSelector;
import org.nd4j.linalg.api.ops.executioner.MultiBackendExecutioner;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.custom.Tri;
import org.nd4j.linalg.api.ops.custom.Triu;
import org.nd4j.linalg.api.ops.impl.controlflow.WhereNumpy;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.reduce.TensorMmul;
import org.nd4j.linalg.api.ops.impl.scalar.ReplaceNans;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate;
import org.nd4j.linalg.api.ops.impl.shape.Diag;
import org.nd4j.linalg.api.ops.impl.shape.DiagPart;
import org.nd4j.linalg.api.ops.impl.shape.MeshGrid;
import org.nd4j.linalg.api.ops.impl.shape.Stack;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;
import org.nd4j.linalg.api.ops.impl.transforms.Pad.Mode;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Reverse;
import org.nd4j.linalg.api.ops.impl.shape.Tile;
import org.nd4j.linalg.api.ops.random.custom.RandomExponential;
import org.nd4j.linalg.api.ops.random.impl.*;
import org.nd4j.linalg.api.rng.DefaultRandom;
import org.nd4j.linalg.api.rng.distribution.Distribution;
import org.nd4j.linalg.api.rng.distribution.factory.DefaultDistributionFactory;
import org.nd4j.linalg.api.rng.distribution.factory.DistributionFactory;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.ops.executioner.CpuBackendLoader;
import org.nd4j.linalg.api.ops.executioner.DeviceAwareOpExecutioner;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.linalg.cache.BasicConstantHandler;
import org.nd4j.linalg.cache.ConstantHandler;
import org.nd4j.linalg.compression.BasicNDArrayCompressor;
import org.nd4j.linalg.compression.CompressedDataBuffer;
import org.nd4j.linalg.convolution.ConvolutionInstance;
import org.nd4j.linalg.convolution.DefaultConvolutionInstance;
import org.nd4j.linalg.env.EnvironmentalAction;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.exception.ND4JUnknownDataTypeException;
import org.nd4j.linalg.factory.Nd4jBackend.NoAvailableBackendException;
import org.nd4j.linalg.api.memory.BasicMemoryManager;
import org.nd4j.linalg.api.memory.MemoryManager;
import org.nd4j.linalg.api.memory.deallocation.DeallocatorService;
import org.nd4j.common.primitives.Pair;
import org.nd4j.linalg.string.NDArrayStrings;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.util.LongUtils;
import org.nd4j.common.tools.PropertyParser;
import org.nd4j.versioncheck.VersionCheck;

import java.io.*;
import java.lang.reflect.Constructor;
import java.math.BigDecimal;
import java.nio.Buffer;
import java.nio.ByteBuffer;
import java.nio.channels.Channels;
import java.nio.channels.WritableByteChannel;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.text.DecimalFormat;
import java.text.NumberFormat;
import java.text.ParseException;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.logging.Logger;

@Slf4j
public class Nd4j {

    /**
     * Bitwise namespace - operations related to bitwise manipulation of arrays
     */
    public static final NDBitwise bitwise = new NDBitwise();


    /**
     * Bitwise namespace - operations related to bitwise manipulation of arrays
     */
    public static final NDLinalg linalg = new NDLinalg();

    /**
     * Bitwise namespace - operations related to bitwise manipulation of arrays
     */
    public static final NDBase base = new NDBase();

    /**
     * Math namespace - general mathematical operations
     */
    public static final NDMath math = new NDMath();
    /**
     * Graph namespace - KGE scorers + graph construction / learning operations
     */
    public static final NDGraph graph = new NDGraph();
    /**
     * Sparse namespace - sparse matrix (CSR/COO/CSC/BSR) operations
     */
    public static final NDSparse sparse = new NDSparse();

    /**
     * GNN message-passing namespace - differentiable graph neural network layers.
     */
    public static final NDGNN gnn = new NDGNN();
    /**
     * Signal namespace - signal-processing operations (DFT, windows, STFT)
     */
    public static final NDSignal signal = new NDSignal();
    /**
     * Random namespace - (pseudo) random number generation methods
     */
    public static final NDRandom random = new NDRandom();
    /**
     * Neural network namespace - operations related to neural networks
     */
    public static final NDNN nn = new NDNN();

    /**
     * Loss function namespace - operations related to loss functions.
     */
    public static final NDLoss loss = new NDLoss();

    /**
     * Convolutional network namespace - operations related to convolutional neural networks
     */
    public static final NDCNN cnn = new NDCNN();

    /**
     * Recurrent neural network namespace - operations related to recurrent neural networks
     */
    public static final NDRNN rnn = new NDRNN();

    /**
     * Image namespace - operations related to images
     */
    public static final NDImage image = new NDImage();

    /**
     * Training namespace - updater operations for neural network training
     */
    public static final NDTraining training = new NDTraining();

    /**
     * Framework namespace - unified access to ND4J internals.
     * Provides transparent access to memory management, op profiling,
     * array lifecycle tracking, and diagnostic facilities.
     * 
     * Usage:
     * <pre>
     *   Nd4j.framework.memory().stats()
     *   Nd4j.framework.profiling().enableOpTiming()
     *   Nd4j.framework.lifecycle().getArrayHistory()
     *   Nd4j.framework.diagnostics().runLeakDetection()
     * </pre>
     */
    public static final org.nd4j.linalg.framework.Framework framework = org.nd4j.linalg.framework.Framework.getInstance();



    private final static String DATA_BUFFER_OPS = "databufferfactory";
    private final static String CONVOLUTION_OPS = "convops";
    /**@deprecated Use {@link ND4JSystemProperties#DTYPE}*/
    @Deprecated
    public final static String DTYPE = ND4JSystemProperties.DTYPE;
    private final static String BLAS_OPS = "blas.ops";
    public final static String NATIVE_OPS = "native.ops";
    private final static String ORDER_KEY = "ndarray.order";
    private final static String NDARRAY_FACTORY_CLASS = "ndarrayfactory.class";
    private final static String OP_EXECUTIONER = "opexec";

    public final static String DISTRIBUTION = "dist";
    private final static String SHAPEINFO_PROVIDER = "shapeinfoprovider";
    private final static String CONSTANT_PROVIDER = "constantsprovider";
    private final static String AFFINITY_MANAGER = "affinitymanager";
    //disable toString() on compressed arrays for debugging. Should be off by default.
    private final static String COMPRESSION_DEBUG = "compressiondebug";

    private final static String BLAS_LAPACK_DELEGATOR = "blaslapackdelegator";
    private final static String STATS_PROVIDER_KEY = "statsprovider";
    private final static String DEVICE_ID_PROVDER_KEY = "deviceidprovider";


    private final static String MEMORY_MANAGER = "memorymanager";
    private final static String WORKSPACE_MANAGER = "workspacemanager";
    private final static String RANDOM_PROVIDER = "random";
    /**@deprecated Use {@link ND4JSystemProperties#LOG_INITIALIZATION}*/
    @Deprecated
    public static final String LOG_INIT_ENV_PROPERTY = ND4JSystemProperties.LOG_INITIALIZATION;

    //the datatype used for allocating buffers
    protected static DataType dtype = DataType.FLOAT;
    //the allocation mode for the heap
    public static DataBuffer.AllocationMode alloc = DataBuffer.AllocationMode.MIXED_DATA_TYPES;
    public static double EPS_THRESHOLD = 1e-5;
    private static boolean allowsOrder = false;
    public static boolean compressDebug = false;
    public static volatile boolean preventUnpack;
    public static Nd4jBackend backend;
    public static RandomFactory randomFactory;
    private static MemoryWorkspaceManager workspaceManager;
    private static DeallocatorService deallocatorService;
    private static AtomicReference<DataType> defaultFloatingPointDataType;

    private static DataBufferFactory DATA_BUFFER_FACTORY_INSTANCE;
    private static DeviceIDProvider DEVICE_ID_PROVIDER;

    private static BlasWrapper BLAS_WRAPPER_INSTANCE;
    protected static NDArrayFactory INSTANCE;
    private static ConvolutionInstance CONVOLUTION_INSTANCE;
    private static OpExecutioner OP_EXECUTIONER_INSTANCE;
    private static DistributionFactory DISTRIBUTION_FACTORY;
    private static ShapeInfoProvider shapeInfoProvider;
    private static ConstantHandler constantHandler;
    private static AffinityManager affinityManager;
    private static MemoryManager memoryManager;

    private static BLASLapackDelegator BLAS_HANDLER;

    private static INDArrayStatisticsProvider STATS_PROVIDER;

    private static KernelSelector KERNEL_SELECTOR_INSTANCE;
    private static KernelPluginManager KERNEL_PLUGIN_MANAGER_INSTANCE;

    private static AtomicBoolean fallbackMode;

    protected static Properties props = new Properties();

    private final static Logger logger = Logger.getLogger(Nd4j.class.getName());

    private static final INDArray[] EMPTY_ARRAYS = new INDArray[DataType.values().length];

    static {
        fallbackMode = new AtomicBoolean(false);
        Nd4jInitialization.begin();
        try {
            Nd4j nd4j = new Nd4j();
            nd4j.initContext();
            Nd4jInitialization.complete();
        } catch (Throwable failure) {
            Nd4jInitialization.fail(failure);
            throw Nd4jInitialization.propagate(failure);
        }
    }

    /**
     * Bitwise namespace - operations related to bitwise manipulation of arrays
     */
    public static NDBitwise bitwise() {
        return bitwise;
    }

    /**
     * Math namespace - general mathematical operations
     */
    public static NDMath math() {
        return math;
    }

    /**
     * Graph namespace - KGE scorers + graph construction / learning operations
     */
    public static NDGraph graph() {
        return graph;
    }

    /**
     * Sparse namespace - sparse matrix (CSR/COO/CSC/BSR) operations
     */
    public static NDSparse sparse() {
        return sparse;
    }

    /**
     * GNN message-passing namespace - differentiable graph neural network layers.
     */
    public static NDGNN gnn() {
        return gnn;
    }

    /**
     * Signal namespace - signal-processing operations (DFT, windows, STFT)
     */
    public static NDSignal signal() {
        return signal;
    }


    /**
     * Linalg namespace - operations related to linear algebra (lapack operations)
     */
    public static NDBase base() { return base; }

    /**
     * Linalg namespace - operations related to linear algebra (lapack operations)
     */
    public static NDLinalg linalg() { return linalg; }


    /**
     * Random namespace - (pseudo) random number generation methods
     */
    public static NDRandom random() {
        return random;
    }

    /**
     * Neural network namespace - operations related to neural networks
     */
    public static NDNN nn() {
        return nn;
    }

    /**
     * Loss function namespace - operations related to loss functions.
     */
    public static NDLoss loss() { return loss; }

    /**
     * Convolutional network namespace - operations related to convolutional neural networks
     */
    public static NDCNN cnn(){
        return cnn;
    }

    /**
     * Recurrent neural network namespace - operations related to recurrent neural networks
     */
    public static NDRNN rnn(){
        return rnn;
    }

    /**
     * Image namespace - operations related to images
     */
    public static NDImage image(){
        return image;
    }


    /**
     * Toggle tracing. Ops executed will be stored in a list
     * as trace objects. This will contain shape info and associated
     * arguments/op names.
     * Tracing is disabled by default.
     * @param trace whether to trace or not.
     */
    public static void toggleTrace(boolean trace) {
        NativeOpsHolder.getInstance().getDeviceNativeOps().toggleOpTrace(trace);
    }


    /**
     * Purge trace.  This will clear the list of ops executed.
     *
     */
    public static void purgeTrace() {
        NativeOpsHolder.getInstance().getDeviceNativeOps().purgeOpTrace();
    }


    /**
     * See {@link #pad(INDArray, INDArray)}.  Uses 0 padding.
     */
    public static INDArray pad(@NonNull INDArray toPad, @NonNull int[][] padWidth) {
        return pad(toPad, Nd4j.createFromArray(padWidth));
    }

    /**
     * See {@link #pad(INDArray, INDArray)}.  Uses 0 padding, and uses padWidth for all dimensions.
     */
    public static INDArray pad(@NonNull INDArray toPad, @NonNull int... padWidth) {
        return pad(toPad, padWidth, Mode.CONSTANT, 0);
    }

    /**
     * See {@link #pad(INDArray, INDArray, Mode, double)} with zero padding (zeros for padValue).
     */
    public static INDArray pad(INDArray toPad, INDArray padding) {
        return pad(toPad, padding, Mode.CONSTANT, 0);
    }

    /**
     * See {@link #pad(INDArray, INDArray, Mode, double)}.
     */
    public static INDArray pad(@NonNull INDArray toPad, @NonNull int[][] padWidth, @NonNull Pad.Mode padMode, double padValue){
        return pad(toPad, Nd4j.createFromArray(padWidth), padMode, padValue);
    }

    /**
     * See {@link #pad(INDArray, INDArray, Mode, double)}, uses padWidth for all dimensions.
     */
    public static INDArray pad(@NonNull INDArray toPad, @NonNull int[] padWidth, @NonNull Pad.Mode padMode, double padValue){
        int[][] pads = new int[toPad.rank()][padWidth.length];
        for(int i = 0 ; i < pads.length ; i++){
            pads[i] = padWidth;
        }
        return pad(toPad, pads, padMode, padValue);
    }

    /**
     * Pad the given ndarray to the size along each dimension.
     *
     * @param toPad the ndarray to pad
     * @param padWidth the width to pad along each dimension
     * @param padMode the mode to pad in
     * @param padValue the value used during padding.  Only used when padMode is {@link Mode#CONSTANT}.
     * @return the padded ndarray
     * based on the specified mode
     */
    public static INDArray pad(@NonNull INDArray toPad, @NonNull INDArray padWidth, @NonNull Pad.Mode padMode, double padValue) {

        Preconditions.checkArgument(toPad.rank() == padWidth.size(0),
                "Must provide padding values for each dimension.  Expected %s pairs for a rank %s array, got %s",
                toPad.rank(), toPad.rank(), padWidth.size(0));

        long[] newShape = new long[toPad.rank()];
        for(int i = 0 ; i < newShape.length ; i++){
            newShape[i] = toPad.size(i) + padWidth.getRow(i).sumNumber().intValue();
        }
        INDArray out = Nd4j.createUninitialized(toPad.dataType(), newShape);
        Pad op = new Pad(toPad, padWidth, out, padMode, padValue);

        return Nd4j.getExecutioner().exec(op)[0];
    }

    /**
     * Convert a dense matrix to a {@link org.nd4j.linalg.api.ndarray.SparseNDArray} in the
     * specified sparse format.
     *
     * <p>Supported formats: {@link org.nd4j.linalg.api.ndarray.SparseFormat#CSR},
     * {@link org.nd4j.linalg.api.ndarray.SparseFormat#COO}, and
     * {@link org.nd4j.linalg.api.ndarray.SparseFormat#CSC}.
     *
     * @param dense  a 2D dense matrix [rows, cols]
     * @param format the desired sparse storage format (CSR, COO, or CSC)
     * @return a SparseNDArray wrapping the sparse component arrays
     * @throws IllegalArgumentException if the format is unsupported or the input is not 2D
     */
    public static org.nd4j.linalg.api.ndarray.SparseNDArray toSparse(
            INDArray dense,
            org.nd4j.linalg.api.ndarray.SparseFormat format) {
        org.nd4j.common.base.Preconditions.checkArgument(dense.rank() == 2,
                "toSparse: input must be a 2D matrix, got rank %d", dense.rank());

        long[] shape = new long[]{dense.rows(), dense.columns()};

        if (format == org.nd4j.linalg.api.ndarray.SparseFormat.CSR) {
            org.nd4j.linalg.api.ops.impl.sparse.DenseToCsr op =
                    new org.nd4j.linalg.api.ops.impl.sparse.DenseToCsr(dense, 0.0);
            INDArray[] results = Nd4j.exec(op);
            return new org.nd4j.linalg.api.ndarray.SparseNDArray(
                    results[0], results[1], results[2], shape, format);
        } else if (format == org.nd4j.linalg.api.ndarray.SparseFormat.COO) {
            org.nd4j.linalg.api.ops.impl.sparse.DenseToCoo op =
                    new org.nd4j.linalg.api.ops.impl.sparse.DenseToCoo(dense, 0.0);
            INDArray[] results = Nd4j.exec(op);
            // results[0] = indices [nnz, 2] INT64, results[1] = values [nnz]
            return new org.nd4j.linalg.api.ndarray.SparseNDArray(
                    results[0], results[1], shape, format);
        } else if (format == org.nd4j.linalg.api.ndarray.SparseFormat.CSC) {
            org.nd4j.linalg.api.ops.impl.sparse.DenseToCsc op =
                    new org.nd4j.linalg.api.ops.impl.sparse.DenseToCsc(dense, 0.0);
            INDArray[] results = Nd4j.exec(op);
            // results[0] = cscValues [nnz], results[1] = cscRowIdx [nnz], results[2] = cscColPtr [cols+1]
            return new org.nd4j.linalg.api.ndarray.SparseNDArray(
                    results[0], results[1], results[2], shape, format);
        } else {
            throw new IllegalArgumentException(
                    "toSparse: unsupported SparseFormat " + format + ". Supported: CSR, COO, CSC.");
        }
    }

    /**
     * Build a COO {@link org.nd4j.linalg.api.ndarray.SparseNDArray} from parallel edge-list arrays.
     *
     * <p>The three arrays {@code src}, {@code dst}, and {@code weights} must all have the
     * same length {@code nnz} (one entry per edge).  The resulting COO matrix has shape
     * {@code [rows, cols]}.
     *
     * <p><b>Duplicate edges</b>: if the same {@code (src[k], dst[k])} pair appears more than
     * once, the COO representation stores them independently.  Calling
     * {@link org.nd4j.linalg.api.ndarray.SparseNDArray#toCsr()} on the result will
     * <em>sum</em> the duplicate entries (coalescing), because the {@code coo_to_csr} native op
     * accumulates values at the same position.  This is the standard graph-to-adjacency
     * coalescing behaviour.
     *
     * @param src     1D [nnz] source node indices (any integer or floating dtype; cast to INT64)
     * @param dst     1D [nnz] destination node indices (cast to INT64)
     * @param weights 1D [nnz] edge weights (floating dtype)
     * @param rows    number of rows in the logical output matrix (number of source nodes)
     * @param cols    number of columns in the logical output matrix (number of destination nodes)
     * @return a COO SparseNDArray of shape [rows, cols] with indices = [nnz, 2] and
     *         values = weights; call {@code toCsr()} to obtain CSR (with duplicate coalescing)
     * @throws IllegalArgumentException if src, dst, and weights do not all have the same length
     */
    public static org.nd4j.linalg.api.ndarray.SparseNDArray sparseFromEdges(
            INDArray src, INDArray dst, INDArray weights,
            long rows, long cols) {
        long nnz = src.length();
        org.nd4j.common.base.Preconditions.checkArgument(dst.length() == nnz,
                "sparseFromEdges: src and dst must have the same length; got %d vs %d",
                nnz, dst.length());
        org.nd4j.common.base.Preconditions.checkArgument(weights.length() == nnz,
                "sparseFromEdges: src and weights must have the same length; got %d vs %d",
                nnz, weights.length());
        // Build [nnz, 2] INT64 index array: column 0 = src, column 1 = dst
        INDArray srcCol = src.reshape(nnz, 1L).castTo(org.nd4j.linalg.api.buffer.DataType.INT64);
        INDArray dstCol = dst.reshape(nnz, 1L).castTo(org.nd4j.linalg.api.buffer.DataType.INT64);
        INDArray indices = Nd4j.concat(1, srcCol, dstCol);  // [nnz, 2] INT64
        return new org.nd4j.linalg.api.ndarray.SparseNDArray(
                indices, weights,
                new long[]{rows, cols},
                org.nd4j.linalg.api.ndarray.SparseFormat.COO);
    }

    /**
     * Append the given array with the specified value size along a particular axis.
     * The prepend method has the same signature and prepends the given array.
     * @param arr the array to append to
     * @param padAmount the pad amount of the array to be returned
     * @param val the value to append
     * @param axis the axis to append to
     * @return the newly created array
     */
    public static INDArray append(INDArray arr, int padAmount, double val, int axis) {
        return appendImpl(arr, padAmount, val, axis, true);
    }

    /**
     * See {@link #append(INDArray, int, double, int)}. This function calls the implementation with appendFlag = false
     * to prepend.
     */
    public static INDArray prepend(INDArray arr, int padAmount, double val, int axis) {
        return appendImpl(arr, padAmount, val, axis, false);
    }

    // For this function we actually want the 'See also' tag. (Private methods do not generate javadoc, This Javadoc for
    // maintaining the code.)
    /**
     * Append / Prepend shared implementation.
     * @param appendFlag flag to determine Append / Prepend.
     * @see #append(INDArray, int, double, int)
     */
    private static INDArray appendImpl(INDArray arr, int padAmount, double val, int axis, boolean appendFlag){
        if (padAmount == 0)
            return arr;
        long[] paShape = ArrayUtil.copy(arr.shape());
        if (axis < 0)
            axis = axis + arr.shape().length;
        paShape[axis] = padAmount;
        INDArray concatArray = Nd4j.valueArrayOf(paShape, val, arr.dataType());
        return appendFlag ? Nd4j.concat(axis, arr, concatArray) : Nd4j.concat(axis, concatArray, arr);
    }

    /**
     * Expand the array dimensions.
     * This is equivalent to
     * adding a new axis dimension
     * @param input the input array
     * @param dimension the dimension to add the
     *                  new axis at
     * @return the array with the new axis dimension
     */
    public static INDArray expandDims(INDArray input, int dimension) {
        return base().expandDims(input,dimension);
    }

    /**
     * Squeeze : removes a dimension of size 1
     * @param input the input array
     * @param dimension the dimension to remove
     * @return the array with dimension removed
     */
    public static INDArray squeeze(INDArray input, int dimension) {
        if (dimension < 0){
            dimension += input.rank();
        }
        long[] shape = input.shape();
        Preconditions.checkState(shape[dimension] == 1, String.format("Squeeze: Only dimension of size 1 can be squeezed. " +
                "Attempted to squeeze dimension %d of array with shape %s (size %d).", dimension, ArrayUtils.toString(shape), shape[dimension]));

        org.nd4j.linalg.api.ops.impl.shape.Squeeze squeeze = new org.nd4j.linalg.api.ops.impl.shape.Squeeze(input, dimension);
        return getExecutioner().exec(squeeze)[0];
    }

    /**
     * Backend specific:
     * Returns whether specifying the order
     * for the blas impl is allowed (cblas)
     * @return true if the blas impl
     * can support specifying array order
     */
    public static boolean allowsSpecifyOrdering() {
        return allowsOrder;
    }

    /**
     * In place shuffle of an ndarray
     * along a specified set of dimensions
     * @param toShuffle the ndarray to shuffle
     * @param random the random to use
     * @param dimension the dimension to do the shuffle
     */
    public static void shuffle(INDArray toShuffle, Random random, @NonNull long... dimension) {
        INSTANCE.shuffle(toShuffle, random, dimension);
    }

    /**
     * In place shuffle of an ndarray
     * along a specified set of dimensions
     * @param toShuffle the ndarray to shuffle
     * @param dimension the dimension to do the shuffle
     */
    public static void shuffle(INDArray toShuffle, @NonNull long... dimension) {
        INSTANCE.shuffle(toShuffle, new Random(), dimension);
    }

    /**
     * Symmetric in place shuffle of an ndarray
     * along a specified set of dimensions
     * @param toShuffle the ndarray to shuffle
     * @param dimension the dimension to do the shuffle
     */
    public static void shuffle(Collection<INDArray> toShuffle, @NonNull long... dimension) {
        INSTANCE.shuffle(toShuffle, new Random(), dimension);
    }

    /**
     * Symmetric in place shuffle of an ndarray
     * along a specified set of dimensions
     * @param toShuffle the ndarray to shuffle
     * @param dimension the dimension to do the shuffle
     */
    public static void shuffle(Collection<INDArray> toShuffle, Random rnd, @NonNull long... dimension) {
        INSTANCE.shuffle(toShuffle, rnd, dimension);
    }

    /**
     * Symmetric in place shuffle of an ndarray
     * along a variable dimensions
     *
     * @param toShuffle the ndarray to shuffle
     * @param dimensions the dimension to do the shuffle. Please note - order matters here.
     */
    public static void shuffle(List<INDArray> toShuffle, Random rnd, List<long[]> dimensions) {
        INSTANCE.shuffle(toShuffle, rnd, dimensions);
    }

    /**
     * Get the primary distributions
     * factory
     *
     * @return the primary distributions
     */
    public static DistributionFactory getDistributions() {
        return DISTRIBUTION_FACTORY;
    }

    /**
     * Get the current random generator
     *
     * @return the current random generator
     */
    public static org.nd4j.linalg.api.rng.Random getRandom() {
        return randomFactory.getRandom();
    }

    /**
     * Get the  RandomFactory instance
     *
     * @return the  RandomFactory instance
     */
    public static RandomFactory getRandomFactory() {
        return randomFactory;
    }

    /**
     * Get the convolution singleton
     *
     * @return the convolution singleton
     */
    public static ConvolutionInstance getConvolution() {
        return CONVOLUTION_INSTANCE;
    }

    /**
     * Set a convolution instance
     *
     * @param convolutionInstance the new convolution instance
     */
    public static void setConvolution(ConvolutionInstance convolutionInstance) {
        if (convolutionInstance == null)
            throw new IllegalArgumentException("No null instances allowed");
        CONVOLUTION_INSTANCE = convolutionInstance;
    }

    /**
     * Returns the shape of the ndarray
     * @param arr the array to get the shape of
     * @return the shape of tihs ndarray
     */
    public static long[] shape(INDArray arr) {
        return arr.shape();
    }

    /**
     * Create an ndarray based on the given data
     * @param sliceShape the shape of each slice
     * @param arrays the arrays of data to create
     * @return the ndarray of the specified shape where
     * number of slices is equal to array length and each
     * slice is the specified shape
     */
    public static INDArray create(int[] sliceShape, float[]... arrays) {
        int slices = arrays.length;
        INDArray ret = Nd4j.createUninitialized(DataType.FLOAT, ArrayUtil.toLongArray(ArrayUtil.combine(new int[] {slices}, sliceShape)));
        for (int i = 0; i < ret.slices(); i++)
            ret.putSlice(i, Nd4j.create(arrays[i]).reshape(ArrayUtil.toLongArray(sliceShape)));
        return ret;
    }

    /**
     * See {@link #create(LongShapeDescriptor, boolean)} with initialize set to true.
     */
    public static INDArray create(LongShapeDescriptor descriptor) {
        return create(descriptor, true);
    }


    /**
     * Delegates to {@link NDArrayFactory#create(DataBuffer, LongShapeDescriptor)}
     * where an array is created with the given data buffer and long shape descriptor.
     */
    public static INDArray create(DataBuffer dataBuffer,LongShapeDescriptor descriptor) {
        return Nd4j.getNDArrayFactory().create(dataBuffer,descriptor);
    }

    /**
     * Delegates to {@link NDArrayFactory#create(DataBuffer, LongShapeDescriptor)}
     * where an array is created with the given data buffer and long shape descriptor.
     */
    public static INDArray createFromDescriptor(DataBuffer dataBuffer,DataBuffer descriptor) {
        return Nd4j.getNDArrayFactory().create(dataBuffer,descriptor);
    }


    /**
     * Create an ndarray based on the given description,
     * @param descriptor object with data for array creation.
     * @param initialize true/false creates initialized/uninitialized array.
     * @return the ndarray of the specified description.
     */
    public static INDArray create(LongShapeDescriptor descriptor, boolean initialize) {
        if (descriptor.isEmpty()) {
            return Nd4j.emptyWithShape(descriptor.getShape(), descriptor.dataType());
        }
        return Nd4j.getNDArrayFactory().create(descriptor);

    }

    /**
     * See {@link #create(int[], float[]...)}
     */
    public static INDArray create(int[] sliceShape, double[]... arrays) {
        int slices = arrays.length;
        INDArray ret = Nd4j.createUninitialized(DataType.DOUBLE, ArrayUtil.toLongArray(ArrayUtil.combine(new int[] {slices}, sliceShape)));
        for (int i = 0; i < ret.slices(); i++)
            ret.putSlice(i, Nd4j.create(arrays[i]).reshape(ArrayUtil.toLongArray(sliceShape)));
        return ret;
    }

    /**
     * Get the backend Environment instance
     * @return The backend Environment instance
     */
    public static Environment getEnvironment(){
        return backend.getEnvironment();
    }


    public static NativeOps getNativeOps() {
        return NativeOpsHolder.getInstance().getDeviceNativeOps();
    }

    /**
     * Get the operation executioner instance.
     *
     * <p>When multi-backend mode is enabled (via {@link #enableMultiBackend()}),
     * returns a routing executioner that automatically determines the execution
     * device based on where the input arrays reside. This is data-dependent routing:
     * <ul>
     *   <li>If inputs are on GPU, the op executes on GPU</li>
     *   <li>If inputs are on CPU, the op executes on CPU</li>
     *   <li>If inputs are on different devices, data is transferred based on routing policy</li>
     * </ul>
     *
     * <p>When multi-backend mode is disabled, returns the default backend executioner.</p>
     *
     * @return the operation executioner instance
     */
    public static OpExecutioner getExecutioner() {
        // If multi-backend mode is enabled, use the routing executioner
        // which routes ops based on input data location
        if (multiBackendMode && MULTI_BACKEND_EXECUTIONER != null) {
            return MULTI_BACKEND_EXECUTIONER;
        }

        // Fall back to default
        return OP_EXECUTIONER_INSTANCE;
    }

    /**
     * Get the default operation executioner instance without any context-awareness.
     * This always returns the primary backend's executioner regardless of
     * multi-backend mode or thread-local device context.
     *
     * <p>Use this when you explicitly need the default executioner without routing.</p>
     *
     * @return the default operation executioner instance
     */
    public static OpExecutioner getDefaultExecutioner() {
        return OP_EXECUTIONER_INSTANCE;
    }

    /**
     * Get the device id provider
     *
     * @return the operation executioner instance.
     */
    public static DeviceIDProvider getDeviceIdProvider() {
        return DEVICE_ID_PROVIDER;
    }

    /**
     * Get the kernel selector for configuring kernel selection and auto-tuning.
     * <p>
     * The kernel selector allows you to:
     * <ul>
     *   <li>Configure auto-tuning to find the fastest kernel implementations</li>
     *   <li>Force specific backends (CUDA, oneDNN, etc.)</li>
     *   <li>Disable certain engines</li>
     *   <li>View performance statistics</li>
     * </ul>
     * <p>
     * Example usage:
     * <pre>{@code
     * KernelSelector selector = Nd4j.getKernelSelector();
     * selector.setAutoTuneEnabled(true);
     * selector.setStrategy(KernelSelectionConfig.Strategy.FASTEST);
     * }</pre>
     *
     * @return the kernel selector instance, or null if not supported by backend
     */
    public static KernelSelector getKernelSelector() {
        return KERNEL_SELECTOR_INSTANCE;
    }

    /**
     * Set the kernel selector instance (used by backend initialization).
     *
     * @param kernelSelector the kernel selector instance
     */
    public static void setKernelSelector(KernelSelector kernelSelector) {
        KERNEL_SELECTOR_INSTANCE = kernelSelector;
    }

    /**
     * Get the kernel plugin manager for loading custom kernel plugins.
     * <p>
     * The plugin manager allows you to:
     * <ul>
     *   <li>Load custom kernel implementations from shared libraries</li>
     *   <li>Hot-reload plugins during development</li>
     *   <li>Query available plugins and kernels</li>
     * </ul>
     * <p>
     * Example usage:
     * <pre>{@code
     * KernelPluginManager manager = Nd4j.getKernelPluginManager();
     * manager.loadPlugin("/path/to/my_kernels.so");
     * }</pre>
     *
     * @return the kernel plugin manager instance, or null if not supported
     */
    public static KernelPluginManager getKernelPluginManager() {
        return KERNEL_PLUGIN_MANAGER_INSTANCE;
    }

    /**
     * Set the kernel plugin manager instance (used by backend initialization).
     *
     * @param pluginManager the kernel plugin manager instance
     */
    public static void setKernelPluginManager(KernelPluginManager pluginManager) {
        KERNEL_PLUGIN_MANAGER_INSTANCE = pluginManager;
    }

    /**
     * Configure kernel selection with the specified configuration.
     * Convenience method equivalent to {@code getKernelSelector().configure(config)}.
     *
     * @param config the kernel selection configuration
     * @throws IllegalStateException if kernel selector is not available
     */
    public static void configureKernelSelection(KernelSelectionConfig config) {
        if (KERNEL_SELECTOR_INSTANCE == null) {
            throw new IllegalStateException("Kernel selector not available for this backend");
        }
        KERNEL_SELECTOR_INSTANCE.configure(config);
    }

    /**
     * Load a kernel plugin from a shared library.
     * Convenience method equivalent to {@code getKernelPluginManager().loadPlugin(path)}.
     *
     * @param path path to the shared library
     * @return true if plugin was loaded successfully
     * @throws KernelPluginManager.KernelPluginException if loading fails
     * @throws IllegalStateException if kernel plugin manager is not available
     */
    public static boolean loadKernelPlugin(String path) throws KernelPluginManager.KernelPluginException {
        if (KERNEL_PLUGIN_MANAGER_INSTANCE == null) {
            throw new IllegalStateException("Kernel plugin manager not available for this backend");
        }
        return KERNEL_PLUGIN_MANAGER_INSTANCE.loadPlugin(path);
    }

    /**
     * Get the data buffer factory instance.
     *
     * @return the data buffer factory instance.
     */
    public static DataBufferFactory getDataBufferFactory() {
        return DATA_BUFFER_FACTORY_INSTANCE;
    }

    /**
     *  Roll the specified axis backwards,
     *  until it lies in a given position.
     *  Starting ends up being zero.
     *  See numpy's rollaxis
     * @param a the array to roll
     * @param axis the axis to roll backwards
     * @return the rolled ndarray
     */
    public static INDArray rollAxis(INDArray a, int axis) {
        return rollAxis(a, axis, 0);
    }

    /**
     * Get the maximum  values for a dimension.
     * @param arr input array.
     * @param dimension the dimension along which to get the maximum
     * @return array of maximum values.
     */
    public static INDArray argMax(INDArray arr, @NonNull long... dimension) {
        val imax = new ArgMax(new INDArray[]{arr},null,false, dimension);
        return Nd4j.getExecutioner().exec(imax)[0];
    }

    /**
     * See {@link #argMax(INDArray, long...)} but return minimum values.
     */
    public static INDArray argMin(INDArray arr, @NonNull long... dimension) {
        val imin = new ArgMin(new INDArray[]{arr}, null,false,dimension);
        return Nd4j.getExecutioner().exec(imin)[0];
    }

    /**
     *  Roll the specified axis backwards,
     *  until it lies in a given position.
     *  See numpy's rollaxis
     * @param a the array to roll
     * @param axis the axis to roll backwards
     * @param start the starting point
     * @return the rolled ndarray
     */
    public static INDArray rollAxis(INDArray a, long axis, long start) {
        if (axis < 0)
            axis += a.rank();
        if (start < 0)
            start += a.rank();
        if (axis == start)
            return a;
        if (axis < start)
            start--;
        if (!(axis >= 0 && axis < a.rank()))
            throw new IllegalArgumentException("Axis must be >= 0 && < start");
        if (!(start >= 0 && axis < a.rank() + 1))
            throw new IllegalArgumentException("Axis must be >= 0 && < start");

        List<Long> range = new ArrayList<>(Longs.asList(ArrayUtil.range(0, (long)a.rank())));
        range.remove(axis);
        range.add((int) start, axis);
        long[] newRange = Longs.toArray(range);
        return a.permute(newRange);

    }

    /**
     * Tensor matrix multiplication.
     * Both tensors must be the same rank
     *
     * @param a the left tensor
     * @param b the  right tensor
     * @param result the result array
     * @param axes the axes for each array to do matrix multiply along
     * @return the result array
     */
    public static INDArray tensorMmul(INDArray a, INDArray b, INDArray result, long[][] axes) {
        int validationLength = Math.min(axes[0].length, axes[1].length);
        for (int i = 0; i < validationLength; i++) {
            if (a.size(axes[0][i]) != b.size(axes[1][i]))
                throw new IllegalArgumentException("Size of the given axes at each dimension must be the same size.");
            if (axes[0][i] < 0)
                axes[0][i] += a.rank();
            if (axes[1][i] < 0)
                axes[1][i] += b.rank();

        }

        List<Long> listA = new ArrayList<>();
        for (long i = 0; i < a.rank(); i++) {
            if (!Longs.contains(axes[0], i))
                listA.add(i);
        }

        long[] newAxesA = Longs.concat(Longs.toArray(listA), axes[0]);

        List<Long> listB = new ArrayList<>();
        for (int i = 0; i < b.rank(); i++) {
            if (!Longs.contains(axes[1], i))
                listB.add((long) i);
        }

        long[] newAxesB = Longs.concat(axes[1], Longs.toArray(listB));

        int n2 = 1;
        int aLength = Math.min(a.rank(), axes[0].length);
        for (int i = 0; i < aLength; i++) {
            n2 *= a.size(axes[0][i]);
        }

        //if listA and listB are empty these donot initialize.
        //so initializing with {1} which will then get overriden if not empty
        long[] newShapeA = {-1, n2};
        long[] oldShapeA = getOldShape(listA, a);

        int n3 = 1;
        int bNax = Math.min(b.rank(), axes[1].length);
        for (int i = 0; i < bNax; i++) {
            n3 *= b.size(axes[1][i]);
        }

        long[] newShapeB = {n3, -1};
        long[] oldShapeB = getOldShape(listB, b);

        INDArray at = a.permute(newAxesA).reshape(newShapeA);
        INDArray bt = b.permute(newAxesB).reshape(newShapeB);
        INDArray ret = at.mmul(bt,result);

        long[] aPlusB = Longs.concat(oldShapeA, oldShapeB);
        return ret.reshape(aPlusB);
    }

    // Some duplicate code that refactored out:
    private static long[] getOldShape(List<Long> list, INDArray x) {
        long[] res;
        if (list.size() == 0) {
            res = new long[] {1};
        } else {
            res= Longs.toArray(list);
            for (int i = 0; i < res.length; i++)
                res[i] = x.size((int) res[i]);
        }
        return res;
    }

    /**
     * Tensor matrix multiplication.
     * Both tensors must be the same rank
     *
     * @param a the left tensor
     * @param b the  right tensor
     * @param axes the axes for each array to do matrix multiply along
     * @return the multiplication result.
     */
    public static INDArray tensorMmul(INDArray a, INDArray b, int[][] axes) {
        TensorMmul op = new TensorMmul(a, b, axes);

        List<DataBuffer> l = op.calculateOutputShape();
        INDArray out = null;
        boolean firstBufferUsed = false;
        try {
            // First buffer is OWNED by the created array (stored as its shape info)
            out = Nd4j.createFromDescriptor(l.get(0));
            firstBufferUsed = true;
            op.addOutputArgument(out);
            Nd4j.exec(op);
        } finally {
            // NOTE: Shape buffers returned by calculateOutputShape() are CACHED by ConstantShapeHelper
            // and must NOT be closed here - they are shared across operations.
            // Closing them would corrupt the shape cache, leading to use-after-free bugs.
        }

        return out;
    }

    /**
     * matrix multiply: implements op(a)*op(b)
     *
     * where op(x) means transpose x (or not) depending on
     * setting of arguments transposea and transposeb.<br>
     * so gemm(a,b,false,false) == a.mmul(b), gemm(a,b,true,false) == a.transpose().mmul(b) etc.
     * @param a first matrix
     * @param b second matrix
     * @param transposeA if true: transpose matrix a before mmul
     * @param transposeB if true: transpose matrix b before mmul
     * @return result
     */
    public static INDArray gemm(INDArray a,
                                INDArray b,
                                boolean transposeA,
                                boolean transposeB) {
        long cRows = (transposeA ? a.columns() : a.rows());
        long cCols = (transposeB ? b.rows() : b.columns());
        INDArray c = Nd4j.createUninitialized(a.dataType(), new long[] {cRows, cCols}, a.ordering() == 'c' && b.ordering() == 'c' ? 'c' : 'f');
        return gemm(a, b, c, transposeA, transposeB, 1.0, 0.0);
    }

    /**
     *  Matrix multiply: Implements c = alpha*op(a)*op(b) + beta*c where op(X) means transpose X (or not)
     * depending on setting of arguments transposeA and transposeB.<br>
     * Note that matrix c MUST be fortran order, have zero offset and have c.data().length == c.length().
     * i.e., the result array must not be a view. An exception will be thrown otherwise.<br>
     * (Note: some views are allowed, if and only if they have f order and are contiguous in the buffer other than an
     * offset. Put another way, they must be f order and have strides identical to a non-view/default array of the same shape)<br>
     * Don't use this unless you know about level 3 blas and NDArray storage orders.
     * @param a First matrix
     * @param b Second matrix
     * @param c result matrix. Used in calculation (assuming beta != 0) and result is stored in this. f order, and not a view only
     * @param transposeA if true: transpose matrix a before mmul
     * @param transposeB if true: transpose matrix b before mmul
     * @return result, i.e., matrix c is returned for convenience
     */
    public static INDArray gemm(INDArray a,
                                INDArray b,
                                INDArray c,
                                boolean transposeA,
                                boolean transposeB,
                                double alpha,
                                double beta) {
        getBlasWrapper().level3().gemm(a, b, c, transposeA, transposeB, alpha, beta);
        return c;
    }

    /**
     * Matrix multiplication/dot product
     *
     * Depending on inputs dimensionality output result might be different.
     * matrix x matrix = BLAS gemm
     * vector x matrix = BLAS gemm
     * vector x vector = BLAS dot
     * vector x scalar = element-wise mul
     * scalar x vector = element-wise mul
     * tensor x tensor = matrix multiplication using the last two dimensions
     *
     * Transpose operations only available where applicable. In the
     * tensor x tensor case it will be applied only to the last two dimensions.
     *
     * @param a First tensor
     * @param b Second tensor
     * @param result result matrix.
     * @param transposeA if true: transpose matrix a before mmul
     * @param transposeB if true: transpose matrix b before mmul
     * @param transposeResult if true: result matrix will be transposed
     * @return result, i.e., result matrix is returned for convenience
     */
    public static INDArray matmul(INDArray a, INDArray b, INDArray result, boolean transposeA, boolean transposeB, boolean transposeResult){
        final Mmul op = new Mmul(a, b, result,
                MMulTranspose.builder()
                        .transposeA(transposeA)
                        .transposeB(transposeB)
                        .transposeResult(transposeResult).build());
        return exec(op)[0];
    }

    /**
     * Matrix multiplication/dot product.<br>
     *
     * See {@link #matmul(INDArray, INDArray, INDArray, boolean, boolean, boolean)}
     */
    public static INDArray matmul(INDArray a, INDArray b, INDArray result){
        final Mmul op = new Mmul(a, b, result, null);
        return exec(op)[0];
    }

    /**
     * Matrix multiplication/dot product.<br>
     *
     * See {@link #matmul(INDArray, INDArray, INDArray, boolean, boolean, boolean)}
     */
    public static INDArray matmul(INDArray a, INDArray b, boolean transposeA, boolean transposeB, boolean transposeResult){
        return matmul(a, b, null, transposeA, transposeB, transposeResult);
    }

    /**
     * Matrix multiplication/dot product
     *
     * See {@link #matmul(INDArray, INDArray, INDArray, boolean, boolean, boolean)}
     */
    public static INDArray matmul(INDArray a, INDArray b){
        return matmul(a,b, null);
    }

    /**
     * The factory used for creating ndarrays
     *
     * @return the factory instance used for creating ndarrays
     */
    public static NDArrayFactory factory() {
        return INSTANCE;
    }

    /**
     * See {@link INDArray#cumsum(int)} with Integer.MAX_VALUE for full array reduction.
     *
     * @return scalar ndarray.
     */
    public static INDArray cumsum(INDArray compute) {
        return compute.cumsum(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#max(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray max(INDArray compute) {
        return compute.max(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#min(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray min(INDArray compute) {
        return compute.min(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#prod(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray prod(INDArray compute) {
        return compute.prod(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#normmax(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray normmax(INDArray compute) {
        return compute.normmax(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#norm2(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray norm2(INDArray compute) {
        return compute.norm2(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#norm1(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray norm1(INDArray compute) {
        return compute.norm1(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#std(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray std(INDArray compute) {
        return compute.std(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#var(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray var(INDArray compute) {
        return compute.var(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#sum(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray sum(INDArray compute) {
        return compute.sum(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#mean(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray mean(INDArray compute) {
        return compute.mean(Integer.MAX_VALUE);
    }

    /**
     * See {@link INDArray#cumsum(int)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray cumsum(INDArray compute, int dimension) {
        return compute.cumsum(dimension);
    }

    /**
     * See {@link INDArray#max(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray max(INDArray compute, int dimension) {
        return compute.max(dimension);
    }

    /**
     * See {@link INDArray#min(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray min(INDArray compute, int dimension) {
        return compute.min(dimension);
    }

    /**
     * See {@link INDArray#prod(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray prod(INDArray compute, int dimension) {
        return compute.prod(dimension);
    }

    /**
     * See {@link INDArray#normmax(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray normmax(INDArray compute, int dimension) {
        return compute.normmax(dimension);
    }

    /**
     * See {@link INDArray#norm2(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray norm2(INDArray compute, int dimension) {
        return compute.norm2(dimension);
    }

    /**
     * See {@link INDArray#norm1(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray norm1(INDArray compute, int dimension) {
        return compute.norm1(dimension);
    }

    /**
     * See {@link INDArray#std(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray std(INDArray compute, int dimension) {
        return compute.std(dimension);
    }

    /**
     * See {@link INDArray#var(long...)} with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray var(INDArray compute, int dimension) {
        return compute.var(dimension);
    }

    /**
     * See {@link INDArray#sum(long...)}with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray sum(INDArray compute, int dimension) {
        return compute.sum(dimension);
    }

    /**
     * See {@link INDArray#mean(long...)}with Integer.MAX_VALUE for full array reduction.
     */
    public static INDArray mean(INDArray compute, int dimension) {
        return compute.mean(dimension);
    }



    /**
     * Create a buffer equal of length prod(shape)
     *
     * @param shape the shape of the buffer to create
     * @param type  the opType to create
     * @return the created buffer
     */
    public static DataBuffer createBuffer(int[] shape, DataType type, long offset) {
        int length = ArrayUtil.prod(shape);
        return type == DataType.DOUBLE ? createBuffer(new double[length], offset)
                : createBuffer(new float[length], offset);
    }



    private static boolean sameDataType(Pointer pointer,DataType dataType) {
        switch(dataType) {
            case BOOL:
                return pointer instanceof BooleanPointer;
            case FLOAT:
                return pointer instanceof FloatPointer;
            case DOUBLE:
                return pointer instanceof DoublePointer;
            case UTF8:
            case BYTE:
            case UBYTE:
                return pointer instanceof BytePointer;
            case UINT64:
            case LONG:
                return pointer instanceof LongPointer;
            case INT:
            case UINT32:
                return pointer instanceof IntPointer;
            case HALF:
                return pointer instanceof FloatPointer;
            case SHORT:
                return pointer instanceof ShortPointer;
            default:
                return false;
        }
    }

    private static DataType dataTypeForPointer(Pointer pointer) {
        if(pointer instanceof LongPointer)
            return DataType.LONG;
        else if(pointer instanceof IntPointer)
            return DataType.INT32;
        else if(pointer instanceof FloatPointer)
            return DataType.FLOAT;
        else if(pointer instanceof ShortPointer)
            return DataType.INT8;
        else if(pointer instanceof BytePointer)
            return DataType.BYTE;
        else if(pointer instanceof BooleanPointer)
            return DataType.BOOL;
        return null;
    }

    private static Indexer getIndexerByType(Pointer pointer, DataType dataType) {
        switch (dataType) {
            case UINT64:
                return ULongIndexer.create((LongPointer) pointer);
            case LONG:
                return LongIndexer.create((LongPointer) pointer);
            case UINT32:
                return UIntIndexer.create((IntPointer) pointer);
            case INT:
                return IntIndexer.create((IntPointer) pointer);
            case UINT16:
                return UShortIndexer.create((ShortPointer) pointer);
            case SHORT:
                return ShortIndexer.create((ShortPointer) pointer);
            case BYTE:
                return ByteIndexer.create((BytePointer) pointer);
            case UBYTE:
                return UByteIndexer.create((BytePointer) pointer);
            case BOOL:
                return BooleanIndexer.create((BooleanPointer) pointer);
            // Both FP8 formats are one-byte codes: the FP8 buffers read and write them through a ByteIndexer and
            // Fp8Encoding (BaseDataBuffer).
            case FLOAT8:
            case FLOAT8_E5M2:
                return ByteIndexer.create((BytePointer) pointer);
            case FLOAT:
                return FloatIndexer.create((FloatPointer) pointer);
            case BFLOAT16:
                // RneBfloat16Indexer rounds to nearest-even on write, matching libnd4j's native
                // bfloat16 conversion; the plain Bfloat16Indexer/Bfloat16RawIndexer that
                // Bfloat16Indexer.create() would build truncates instead.
                return new RneBfloat16Indexer((ShortPointer) pointer);
            case HALF:
                // RneHalfIndexer rounds to nearest-even on write, matching libnd4j's native
                // float16 conversion; the plain HalfRawIndexer that HalfIndexer.create() would build
                // rounds ties away from zero instead.
                return new RneHalfIndexer((ShortPointer) pointer);
            case DOUBLE:
                return DoubleIndexer.create((DoublePointer) pointer);
            default:
                throw new UnsupportedOperationException();
        }
    }

    /**
     * Creates a buffer of the specified type and length with the given pointer.
     *
     * @param pointer pointer to data to create from.
     * @param length the length of the buffer
     * @param dataType the opType of buffer to create,
     * @return the created buffer
     */
    public static DataBuffer createBuffer(@NonNull Pointer pointer, long length, @NonNull DataType dataType) {
        if (StringStorage.isStringType(dataType)) {
            return stringBufferFromStorage(pointer, length, dataType);
        }
        DataType dataType1 = dataTypeForPointer(pointer);
        if(dataType1 != null && dataType1 != dataTypeForPointer(pointer) ) {
            return  Nd4j.create(Nd4j.createBuffer(pointer,length,dataTypeForPointer(pointer))).castTo(dataType).data();
        }
        Pointer nPointer = getPointer(pointer, dataType);
        // Set the capacity so the indexer knows the buffer size
        nPointer.capacity(length);
        return DATA_BUFFER_FACTORY_INSTANCE.create(nPointer, dataType, length, getIndexerByType(nPointer, dataType));
    }

    /**
     * Creates a buffer of the specified type and length with the given pointer at the specified device.
     * (This method is relevant only for a CUDA backend).
     *
     * @param pointer        pointer to data to create from.
     * @param devicePointer  pointer to device to create in (only implemented in the CUDA backend)
     * @param length         the length of the buffer
     * @param dataType       the opType of buffer to create,
     * @return               the created buffer
     */
    public static DataBuffer createBuffer(@NonNull Pointer pointer,  Pointer devicePointer, long length, @NonNull DataType dataType) {
        if (StringStorage.isStringType(dataType)) {
            // String storage is host-resident (libnd4j writes it through preparePrimaryUse/registerPrimaryUse), so the
            // host pointer holds it on every backend; there is no device copy to wrap.
            return stringBufferFromStorage(pointer, length, dataType);
        }
        Pointer nPointer = getPointer(pointer, dataType);
        // Set the capacity so the indexer knows the buffer size
        nPointer.capacity(length);
        return DATA_BUFFER_FACTORY_INSTANCE.create(nPointer, devicePointer, dataType, length, getIndexerByType(nPointer, dataType));
    }

    /**
     * The string buffer holding the storage of {@code numWords} strings of {@code dataType} at {@code storage}: its
     * (numWords + 1) offset header, then the payload up to the end that header records (StringStorage). A string
     * buffer's size is that storage, not {@code numWords} elements, so it cannot wrap the pointer the way a numeric
     * buffer does; like the ByteBuffer string path of every DataBufferFactory, it is built from the storage bytes.
     */
    private static DataBuffer stringBufferFromStorage(Pointer storage, long numWords, DataType dataType) {
        if (storage == null || storage.isNull()) {
            throw new IllegalStateException(dataType + " array of " + numWords
                    + " strings has no host storage to read (string storage is host-resident)");
        }
        long bytes = StringStorage.storageBytes(storage, numWords);
        ByteBuffer view = new BytePointer(storage).capacity(bytes).limit(bytes).asByteBuffer();
        return DATA_BUFFER_FACTORY_INSTANCE.createStringBuffer(
                StringStorage.storageFrom(view, numWords, dataType), numWords, dataType);
    }

    private static Pointer getPointer(@NonNull Pointer pointer, @NonNull DataType dataType) {
        Pointer nPointer;
        switch (dataType) {
            case UINT64:
            case LONG:
                nPointer =  new LongPointer(pointer);
                break;
            case UINT32:
            case INT:
                nPointer =  new IntPointer(pointer);
                break;
            case UINT16:
            case SHORT:
                nPointer =  new ShortPointer(pointer);
                break;
            case BYTE:
                nPointer =  new BytePointer(pointer);
                break;
            case UBYTE:
                nPointer =  new BytePointer(pointer);
                break;
            // One byte per FP8 code, as the FP8 buffers store it.
            case FLOAT8:
            case FLOAT8_E5M2:
                nPointer =  new BytePointer(pointer);
                break;
            case BOOL:
                nPointer =  new BooleanPointer(pointer);
                break;
            case BFLOAT16:
            case HALF:
                nPointer =  new ShortPointer(pointer);
                break;
            case FLOAT:
                nPointer =  new FloatPointer(pointer);
                break;
            case DOUBLE:
                nPointer =  new DoublePointer(pointer);
                break;
            default:
                throw new UnsupportedOperationException("Unsupported data type: " + dataType);
        }

        return nPointer;
    }

    /**
     * Create a buffer based on the data opType
     *
     * @param data the data to create the buffer with
     * @return the created buffer
     */
    public static DataBuffer createBuffer(float[] data, long offset) {
        return  createTypedBuffer(Arrays.copyOfRange(data, (int) offset, data.length),
                DataType.FLOAT, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create a buffer based on the data opType
     *
     * @param data the data to create the buffer with
     * @return the created buffer
     */
    public static DataBuffer createBuffer(double[] data, long offset) {
        return createTypedBuffer(Arrays.copyOfRange(data, (int) offset, data.length),
                DataType.DOUBLE, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create a buffer equal of length prod(shape)
     *
     * @param shape the shape of the buffer to create
     * @param type  the opType to create
     * @return the created buffer
     */
    public static DataBuffer createBuffer(@NonNull int[] shape, @NonNull DataType type) {
        return createBuffer(ArrayUtil.toLongArray(shape), type);
    }

    /**
     * See {@link  #createBuffer(int[], DataType)}
     */
    public static DataBuffer createBuffer(@NonNull long[] shape, @NonNull DataType type) {
        long length = Shape.lengthOf(shape);

        switch (type) {
            case BOOL:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createBool(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createBool(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case UBYTE:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createUByte(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createUByte(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case UINT16:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createUShort(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createUShort(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case UINT32:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createUInt(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createUInt(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case UINT64:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createULong(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createULong(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case BYTE:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createByte(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createByte(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case SHORT:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createShort(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createShort(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case INT:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createInt(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createInt(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case LONG:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createLong(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createLong(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case HALF:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createHalf(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createHalf(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case BFLOAT16:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createBFloat16(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createBFloat16(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case FLOAT:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createFloat(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createFloat(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case DOUBLE:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createDouble(length, true) : DATA_BUFFER_FACTORY_INSTANCE.createDouble(length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case FLOAT8:
            case FLOAT8_E5M2:
                return Nd4j.getMemoryManager().getCurrentWorkspace() == null
                        ? DATA_BUFFER_FACTORY_INSTANCE.create(type, length, true)
                        : DATA_BUFFER_FACTORY_INSTANCE.create(type, length, true, Nd4j.getMemoryManager().getCurrentWorkspace());
            case UTF8:
            case COMPRESSED:
            case UNKNOWN:
            default:
                throw new UnsupportedOperationException("Cannot create type: " + type);
        }
    }

    /**
     * Create a buffer equal of length prod(shape). The buffer is 'detached': Not in any memory workspace even if a
     * workspace is currently open.
     *
     * @param shape the shape of the buffer to create
     * @param type the opType to create
     * @return the created buffer.
     */
    public static DataBuffer createBufferDetached(int[] shape, DataType type) {
        return createBufferDetachedImpl( Shape.lengthOf(shape), type);
    }

    /**
     * See {@link  #createBufferDetached(int[], DataType)}
     */
    public static DataBuffer createBufferDetached(long[] shape, DataType type) {
        return createBufferDetachedImpl( Shape.lengthOf(shape), type);
    }

    private static void logAllocationIfNeeded(DataType dataType, long bytes) {
        if(EventLogger.getInstance().isEnabled()) {
            LogEvent logEvent = LogEvent.builder()
                    .associatedWorkspace(null)
                    .objectAllocationType(ObjectAllocationType.DATA_BUFFER)
                    .eventType(EventType.ALLOCATION)
                    .bytes(bytes)
                    .eventTimeMs(System.currentTimeMillis())
                    .threadName(Thread.currentThread().getName())
                    .dataType(dataType)
                    .build();

            EventLogger.getInstance().log(logEvent);

        }
    }

    // used by createBufferDetached(long[] DataType) and createBufferDetached(int[] , DataType)
    private static DataBuffer createBufferDetachedImpl(long length, DataType type) {

        logAllocationIfNeeded(dataType(),length * type.width());
        switch (type) {
            case DOUBLE:
                return DATA_BUFFER_FACTORY_INSTANCE.createDouble(length);
            case FLOAT:
                return DATA_BUFFER_FACTORY_INSTANCE.createFloat(length);
            case HALF:
                return DATA_BUFFER_FACTORY_INSTANCE.createHalf(length);
            case BFLOAT16:
                return DATA_BUFFER_FACTORY_INSTANCE.createBFloat16(length);
            case UINT64:
                return DATA_BUFFER_FACTORY_INSTANCE.createULong(length);
            case LONG:
                return DATA_BUFFER_FACTORY_INSTANCE.createLong(length);
            case UINT32:
                return DATA_BUFFER_FACTORY_INSTANCE.createUInt(length);
            case INT:
                return DATA_BUFFER_FACTORY_INSTANCE.createInt(length);
            case UINT16:
                return DATA_BUFFER_FACTORY_INSTANCE.createUShort(length);
            case SHORT:
                return DATA_BUFFER_FACTORY_INSTANCE.createShort(length);
            case UBYTE:
                return DATA_BUFFER_FACTORY_INSTANCE.createUByte(length);
            case BYTE:
                return DATA_BUFFER_FACTORY_INSTANCE.createByte(length);
            case BOOL:
                return DATA_BUFFER_FACTORY_INSTANCE.createBool(length);
            case FLOAT8:
            case FLOAT8_E5M2:
                return DATA_BUFFER_FACTORY_INSTANCE.create(type, length, true);
            case UTF8:
            case COMPRESSED:
            case UNKNOWN:
            default:
                throw new UnsupportedOperationException("Cannot create type: " + type);
        }
    }

    /**
     * Creates a buffer of the specified opType
     * and length with the given byte buffer.
     *
     * This will wrap the buffer as a reference (no copy)
     * if the allocation opType is the same.
     * @param buffer the buffer to create from
     * @param type the opType of buffer to create
     * @param length the length of the buffer
     * @return the created buffer
     */
    public static DataBuffer createBuffer(ByteBuffer buffer, DataType type, int length) {
        return getDataBufferFactory().createBuffer(buffer, type, length);
    }

    /**
     * Creates a buffer backed by the given byte buffer without narrowing a tensor's
     * element count to 32 bits.
     *
     * @param buffer the buffer to create from
     * @param type the data type of the buffer
     * @param length the number of elements
     * @return the created buffer
     */
    public static DataBuffer createBuffer(ByteBuffer buffer, DataType type, long length) {
        return getDataBufferFactory().createBuffer(buffer, type, length);
    }

    /**
     * Create a buffer from a ByteBuffer with CPU-only allocation for lazy GPU migration.
     * On GPU backends, this allocates only the host (CPU) buffer and defers GPU allocation
     * until the data is actually needed on the device during execution.
     *
     * This is particularly useful for model loading where weights can be loaded to CPU
     * first and lazily transferred to GPU as needed, reducing initial load time and
     * memory pressure.
     *
     * @param buffer the underlying buffer to create from
     * @param type the data type
     * @param length the number of elements
     * @return a DataBuffer with CPU-only allocation (GPU allocation deferred)
     */
    public static DataBuffer createBufferCpuOnly(ByteBuffer buffer, DataType type, long length) {
        return getDataBufferFactory().createBufferCpuOnly(buffer, type, length);
    }

    /**
     * Create a buffer equal of length prod(shape)
     *
     * @param data the shape of the buffer to create
     * @return the created buffer
     */
    public static DataBuffer createBuffer(int[] data) {
        return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createInt(data) : DATA_BUFFER_FACTORY_INSTANCE.createInt(data, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create a buffer equal of length prod(shape)
     *
     * @param data the shape of the buffer to create
     * @return the created buffer
     */
    public static DataBuffer createBuffer(long[] data) {
        return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createLong(data) : DATA_BUFFER_FACTORY_INSTANCE.createLong(data, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create a buffer equal of length prod(shape). This method is NOT affected by workspaces
     *
     * @param data  the shape of the buffer to create
     * @return the created buffer
     */
    public static DataBuffer createBufferDetached(int[] data) {
        logAllocationIfNeeded(DataType.INT32,data.length * DataType.INT32.width());
        return DATA_BUFFER_FACTORY_INSTANCE.createInt(data);
    }

    /**
     * Create a buffer equal of length prod(shape). This method is NOT affected by workspaces
     *
     * @param data the shape of the buffer to create
     * @return the created buffer
     */
    public static DataBuffer createBufferDetached(long[] data) {
        logAllocationIfNeeded(DataType.INT64,data.length * DataType.INT64.width());
        return DATA_BUFFER_FACTORY_INSTANCE.createLong(data);
    }

    /**
     * Creates a buffer of the specified length based on the data opType
     *
     * @param length the length of te buffer
     * @return the buffer to create
     */
    public static DataBuffer createBuffer(long length) {
        return createBuffer(length, true);
    }

    /**
     * Create a data buffer
     * based on a pointer
     * with the given opType and length
     * @param pointer the pointer to create the buffer for
     * @param type the opType of pointer
     * @param length the length of the buffer
     * @param  indexer the indexer to use
     * @return the data buffer based on the given parameters
     */
    public static DataBuffer createBuffer(Pointer pointer, DataType type, long length, Indexer indexer) {
        return DATA_BUFFER_FACTORY_INSTANCE.create(pointer, type, length, indexer);
    }

    /**
     * See {@link #createBuffer(DataType, long, boolean)} with default datatype.
     */
    public static DataBuffer createBuffer(long length, boolean initialize) {
        return  createBuffer(Nd4j.dataType(), length, initialize);
    }

    /**
     * Create a data buffer based on datatype.
     * @param dataType the type of buffer to create
     * @param length  the length of the buffer
     * @param initialize  flag to leave the underlying memory (false) or initialize with zero (true).
     * @return the created buffer.
     */
    public static DataBuffer createBuffer(DataType dataType, long length, boolean initialize) {
        return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.create(dataType, length, initialize) : DATA_BUFFER_FACTORY_INSTANCE.create(dataType,length, initialize, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create a data buffer based on datatype, workspace.
     * @param dataType the type of buffer to create
     * @param length  the length of the buffer
     * @param initialize  flag to leave the underlying memory (false) or initialize with zero (true).
     * @param workspace workspace to use for buffer creation.
     * @return the created buffer.
     */
    public static DataBuffer createBuffer(DataType dataType, long length, boolean initialize, MemoryWorkspace workspace) {
        return workspace == null ? DATA_BUFFER_FACTORY_INSTANCE.create(dataType, length, initialize) : DATA_BUFFER_FACTORY_INSTANCE.create(dataType,length, initialize, workspace);
    }

    /**
     * Create a buffer based on the data opType
     * @param data the data to create the buffer with
     * @return the created buffer
     */
    public static DataBuffer createBuffer(float[] data) {
        return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createFloat(data) : DATA_BUFFER_FACTORY_INSTANCE.createFloat(data, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create a buffer based on underlying array.
     * @param data data to create the buffer with
     * @return the created buffer
     */
    public static DataBuffer createBufferDetached(float[] data) {
        logAllocationIfNeeded(DataType.FLOAT,data.length * DataType.FLOAT.width());
        return DATA_BUFFER_FACTORY_INSTANCE.createFloat(data);
    }

    /**
     * See {@link #createBufferDetached(float[])}
     */
    public static DataBuffer createBufferDetached(double[] data) {
        logAllocationIfNeeded(DataType.DOUBLE,data.length * DataType.DOUBLE.width());
        return DATA_BUFFER_FACTORY_INSTANCE.createDouble(data);
    }


    /**
     * Create a buffer based on the data opType
     * @param data the data to create the buffer with
     * @return
     */
    public static DataBuffer createBuffer(String[] data) {
        return DATA_BUFFER_FACTORY_INSTANCE.createTypedBuffer(data, DataType.UTF8);
    }

    /**
     * Create a buffer based on the dataType.
     * The data type must be a valid string data type such as:
     * {@link DataType#UTF8} {@link DataType#UTF16}
     * {@link DataType#UTF32}
     * @param data the data to create the buffer with
     * @param dataType the opType to create the buffer with
     * @return
     */
    public static DataBuffer createTypedBuffer(String[] data,DataType dataType) {
        return DATA_BUFFER_FACTORY_INSTANCE.createTypedBuffer(data, dataType);
    }


    /**
     * See {@link #createBuffer(float[])}
     */
    public static DataBuffer createBuffer(double[] data) {
        return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.createDouble(data) : DATA_BUFFER_FACTORY_INSTANCE.createDouble(data, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    // refactoring of duplicate code.
    private static DataBuffer getDataBuffer(int length, DataType dataType) {
        return Nd4j.getMemoryManager().getCurrentWorkspace() == null ? DATA_BUFFER_FACTORY_INSTANCE.create(dataType, length, false) : DATA_BUFFER_FACTORY_INSTANCE.create(dataType, length, false, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create a buffer based on the data of the underlying java array with the specified type..
     * @param data underlying java array
     * @param dataType specified type.
     * @return created buffer,
     */
    public static DataBuffer createTypedBuffer(double[] data, DataType dataType) {
        DataBuffer buffer = getDataBuffer(data.length, dataType);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBuffer(double[], DataType)}
     */
    public static DataBuffer createTypedBuffer(float[] data, DataType dataType) {
        DataBuffer buffer = getDataBuffer(data.length, dataType);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBuffer(float[], DataType)}
     */
    public static DataBuffer createTypedBuffer(int[] data, DataType dataType) {
        DataBuffer buffer = getDataBuffer(data.length, dataType);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBuffer(float[], DataType)}
     */
    public static DataBuffer createTypedBuffer(long[] data, DataType dataType) {
        //TODO: byte thing
        DataBuffer buffer = dataType() == DataType.INT8 ? getDataBuffer(data.length * DataType.INT8.width(),dataType) : getDataBuffer(data.length * DataType.INT8.width(),dataType);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBuffer(float[], DataType)}
     */
    public static DataBuffer createTypedBuffer(short[] data, DataType dataType) {
        DataBuffer buffer = getDataBuffer(data.length, dataType);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBuffer(float[], DataType)}
     */
    public static DataBuffer createTypedBuffer(byte[] data, DataType dataType) {
        DataBuffer buffer = getDataBuffer(data.length, dataType);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBuffer(float[], DataType)}
     */
    public static DataBuffer createTypedBuffer(boolean[] data, DataType dataType) {
        DataBuffer buffer = getDataBuffer(data.length, dataType);
        buffer.setData(data);
        return buffer;
    }


    // refactoring of duplicate code.
    private static DataBuffer getDataBuffer(int length, DataType dataType, MemoryWorkspace workspace) {
        return workspace == null ? DATA_BUFFER_FACTORY_INSTANCE.create(dataType, length, false) : DATA_BUFFER_FACTORY_INSTANCE.create(dataType, length, false, workspace);
    }

    /**
     * Create a buffer based on the data of the underlying java array, specified type and workspace
     * @param data underlying java array
     * @param dataType specified type.
     * @param workspace specified workspace.
     * @return created buffer,
     */
    public static DataBuffer createTypedBuffer(double[] data, DataType dataType, MemoryWorkspace workspace) {
        DataBuffer  buffer = getDataBuffer(data.length, dataType, workspace);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBuffer(double[], DataType, MemoryWorkspace)}
     */
    public static DataBuffer createTypedBuffer(float[] data, DataType dataType, MemoryWorkspace workspace) {
        DataBuffer  buffer = getDataBuffer(data.length, dataType, workspace);
        buffer.setData(data);
        return buffer;
    }

    public static DataBuffer createTypedBuffer(short[] data, DataType dataType, MemoryWorkspace workspace) {
        DataBuffer  buffer = getDataBuffer(data.length, dataType, workspace);
        buffer.setData(data);
        return buffer;
    }


    public static DataBuffer createTypedBuffer(byte[] data, DataType dataType, MemoryWorkspace workspace) {
        DataBuffer  buffer = getDataBuffer(data.length, dataType, workspace);
        buffer.setData(data);
        return buffer;
    }

    public static DataBuffer createTypedBuffer(boolean[] data, DataType dataType, MemoryWorkspace workspace) {
        DataBuffer  buffer = getDataBuffer(data.length, dataType, workspace);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBuffer(double[], DataType, MemoryWorkspace)}
     */
    public static DataBuffer createTypedBuffer(int[] data, DataType dataType, MemoryWorkspace workspace) {
        DataBuffer  buffer = getDataBuffer(data.length, dataType, workspace);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #create(int[], long[], long[], char, DataType)}
     */
    public static INDArray create(long[] data, long[] shape, long[]strides, char order, DataType type) {
        return INSTANCE.create(data, shape, strides, order, type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }



    /**
     * See {@link #createTypedBuffer(double[], DataType, MemoryWorkspace)}
     */
    public static DataBuffer createTypedBuffer(long[] data, DataType dataType, MemoryWorkspace workspace) {
        DataBuffer  buffer = getDataBuffer(data.length, dataType, workspace);
        buffer.setData(data);
        return buffer;
    }

    /**
     *  Create am uninitialized  buffer based on the data of the underlying java array and specified type.
     * @param data underlying java array
     * @param dataType specified type.
     * @return the created buffer.
     */
    public static DataBuffer createTypedBufferDetached(double[] data, DataType dataType) {
        logAllocationIfNeeded(DataType.DOUBLE,data.length * DataType.DOUBLE.width());
        val buffer = DATA_BUFFER_FACTORY_INSTANCE.create(dataType, data.length, false);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBufferDetached(double[], DataType)}
     */
    public static DataBuffer createTypedBufferDetached(float[] data, DataType dataType) {
        logAllocationIfNeeded(DataType.FLOAT,data.length * DataType.FLOAT.width());
        val buffer = DATA_BUFFER_FACTORY_INSTANCE.create(dataType, data.length, false);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBufferDetached(double[], DataType)}
     */
    public static DataBuffer createTypedBufferDetached(int[] data, DataType dataType) {
        logAllocationIfNeeded(DataType.INT32,data.length * DataType.INT32.width());
        val buffer = DATA_BUFFER_FACTORY_INSTANCE.create(dataType, data.length, false);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBufferDetached(double[], DataType)}
     */
    public static DataBuffer createTypedBufferDetached(long[] data, DataType dataType) {
        logAllocationIfNeeded(DataType.INT64,data.length * DataType.INT64.width());
        val buffer = DATA_BUFFER_FACTORY_INSTANCE.create(dataType, data.length, false);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBufferDetached(double[], DataType)}
     */
    public static DataBuffer createTypedBufferDetached(short[] data, DataType dataType) {
        logAllocationIfNeeded(DataType.INT16,data.length * DataType.INT16.width());
        val buffer = DATA_BUFFER_FACTORY_INSTANCE.create(dataType, data.length, false);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBufferDetached(double[], DataType)}
     */
    public static DataBuffer createTypedBufferDetached(byte[] data, DataType dataType) {
        logAllocationIfNeeded(DataType.INT8,data.length * DataType.INT8.width());
        val buffer = DATA_BUFFER_FACTORY_INSTANCE.create(dataType, data.length, false);
        buffer.setData(data);
        return buffer;
    }

    /**
     * See {@link #createTypedBufferDetached(double[], DataType)}
     */
    public static DataBuffer createTypedBufferDetached(boolean[] data, DataType dataType) {
        logAllocationIfNeeded(DataType.BOOL,data.length * DataType.BOOL.width());
        val buffer = DATA_BUFFER_FACTORY_INSTANCE.create(dataType, data.length, false);
        buffer.setData(data);
        return buffer;
    }

    /**
     * Set the factory instance for INDArray creation.
     * @param factory new INDArray factory
     */
    public static void setFactory(NDArrayFactory factory) {
        INSTANCE = factory;
    }

    /**
     * Returns the ordering of the ndarrays
     *
     * @return the ordering of the ndarrays
     */
    public static Character order() {
        return factory().order();
    }

    /**
     * Returns the data opType used for the runtime
     *
     * @return the datatype used for the runtime
     */
    public static DataType dataType() {
        return DataTypeUtil.getDtypeFromContext();
    }

    /**
     * DEPRECATED - use {@link #setDefaultDataTypes(DataType, DataType)}
     * This method sets dataType for the current JVM.
     * @param dtype Data type to set
     * @deprecated use {@link #setDefaultDataTypes(DataType, DataType)}. Equivalent to {@code setDefaultDataTypes(dtype, (dtype.isFPType() ? dtype : defaultFloatingPointType()))}
     */
    @Deprecated
    public static void setDataType(@NonNull DataType dtype) {
        setDefaultDataTypes(dtype, (dtype.isFPType() ? dtype : defaultFloatingPointType()));
    }

    /**
     * Set the default data types.<br>
     * The default data types are used for array creation methods where no data type is specified.<br>
     * When the user explicitly provides a datatype (such as in Nd4j.ones(DataType.FLOAT, 1, 10)) these default values
     * will not be used.<br>
     * defaultType: used in methods such as Nd4j.ones(1,10) and Nd4j.zeros(10).<br>
     * defaultFloatingPointType: used internally where a floating point array needs to be created, but no datatype is specified.
     * It is set on the native environment too, so a native shape function that picks a floating type for integer
     * input (a mean, for example) gives the type the Java op predicts for SameDiff.
     * defaultFloatingPointType must be a floating point type the native build includes.
     *
     * @param defaultType              Default datatype for new arrays (used when no type is specified).
     * @param defaultFloatingPointType Default datatype for new floating point arrays (used when no type is specified)
     */
    public static void setDefaultDataTypes(@NonNull DataType defaultType, @NonNull DataType defaultFloatingPointType){
        Preconditions.checkArgument(defaultFloatingPointType.isFPType(), "Invalid default floating point type: %s is not a floating point type", defaultFloatingPointType);
        // Native first: it rejects a type the build excludes, and then neither default changes.
        getEnvironment().setDefaultFloatDataType(defaultFloatingPointType);
        DataTypeUtil.setDTypeForContext(defaultType);
        Nd4j.defaultFloatingPointDataType.set(defaultFloatingPointType);
    }

    /**
     * Retrieve the Nd4J backend.
     * @return the Nd4J backend.
     */
    public static Nd4jBackend getBackend() {
        return backend;
    }

    /**
     * Retrieve the BLAS wrapper.
     * @return the BLAS wrapper.
     */
    public static BlasWrapper getBlasWrapper() {
        return BLAS_WRAPPER_INSTANCE;
    }

    /**
     * Sort an ndarray along a particular dimension.<br>
     * Note that the input array is modified in-place.
     *
     * @param ndarray   the ndarray to sort
     * @param dimension the dimension to sort
     * @return the indices and the sorted ndarray (the original array, modified in-place)
     */
    public static INDArray[] sortWithIndices(INDArray ndarray, int dimension, boolean ascending) {
        INDArray indices = Nd4j.create(ndarray.shape());
        INDArray[] ret = new INDArray[2];

        long nV = ndarray.vectorsAlongDimension(dimension);
        for (int i = 0; i < nV; i++) {
            INDArray vec = ndarray.vectorAlongDimension(i, dimension);
            INDArray indexVector = indices.vectorAlongDimension(i, dimension);
            final Double[] data = new Double[(int) vec.length()];
            final Double[] index = new Double[(int) vec.length()];

            for (int j = 0; j < vec.length(); j++) {
                data[j] = vec.getDouble(j);
                index[j] = (double) j;
            }

            /*
             * Inject a comparator that sorts indices relative to
             * the actual values in the data.
             * This allows us to retain the indices
             * and how they were rearranged.
             */
            Arrays.sort(index, (o1, o2) -> {
                int o = (int) o1.doubleValue();
                int oo2 = (int) o2.doubleValue();
                return Double.compare(data[o], data[oo2]);
            });

            if (ascending)
                for (int j = 0; j < vec.length(); j++) {
                    vec.putScalar(j, data[(int) index[j].doubleValue()]);
                    indexVector.putScalar(j, index[j]);
                }
            else {
                int count = data.length - 1;
                for (int j = 0; j < vec.length(); j++) {
                    int currCount2 = count;
                    count--;
                    vec.putScalar(j, data[(int) index[currCount2].doubleValue()]);
                    indexVector.putScalar(j, index[currCount2]);
                }
            }


        }

        ret[0] = indices;
        ret[1] = ndarray;

        return ret;
    }

    /**
     * Sort all elements of an array.
     *
     * sorts all elements of an array. For multidimensional arrays the result depends on the array ordering]
     *
     * Nd4j.factory().setOrder('f');
     * INDArray x = Nd4j.arange(4).reshape(2,2);
     * Nd4j.sort(x, true);
     * gives: [[         0,    2.0000], [    1.0000,    3.0000]]
     *
     * The same ode with .setOrder('c')
     * [[         0,    1.0000], [    2.0000,    3.0000]]
     *
     * @param ndarray array to sort
     * @param ascending true for ascending, false for descending
     * @return the sorted ndarray
     */
    public static INDArray sort(INDArray ndarray, boolean ascending) {
        return getNDArrayFactory().sort(ndarray, !ascending);
    }

    /**
     * Sort an ndarray along a particular dimension<br>
     * Note that the input array is modified in-place.
     *
     * @param ndarray   the ndarray to sort
     * @param dimension the dimension to sort
     * @return the sorted ndarray
     */
    public static INDArray sort(INDArray ndarray, int dimension, boolean ascending) {
        return getNDArrayFactory().sort(ndarray, !ascending, dimension);
    }

    /**Sort (shuffle) the rows of a 2d array according to the value at a specified column.
     * Other than the order of the rows, each row is unmodified. Copy operation: original
     * INDArray is unmodified<br>
     * So if sorting the following on values of column 2 (ascending):<br>
     * [a b 2]<br>
     * [c d 0]<br>
     * [e f -3]<br>
     * Then output is<br>
     * [e f -3]<br>
     * [c d 0]<br>
     * [a b 2]<br>
     * @param in 2d array to sort
     * @param colIdx The column to sort on
     * @param ascending true if smallest-to-largest; false if largest-to-smallest
     * @return the sorted ndarray
     */
    @SuppressWarnings("Duplicates")
    public static INDArray sortRows(final INDArray in, final int colIdx, final boolean ascending) {
        if (in.rank() != 2)
            throw new IllegalArgumentException("Cannot sort rows on non-2d matrix");
        if (colIdx < 0 || colIdx >= in.columns())
            throw new IllegalArgumentException("Cannot sort on values in column " + colIdx + ", nCols=" + in.columns());

        INDArray out = Nd4j.create(in.dataType(), in.shape());
        int nRows = in.rows();
        ArrayList<Integer> list = new ArrayList<>(nRows);
        for (int i = 0; i < nRows; i++)
            list.add(i);
        Collections.sort(list, (o1, o2) -> {
            if (ascending)
                return Double.compare(in.getDouble(o1, colIdx), in.getDouble(o2, colIdx));
            else
                return -Double.compare(in.getDouble(o1, colIdx), in.getDouble(o2, colIdx));
        });
        for (int i = 0; i < nRows; i++) {
            out.putRow(i, in.getRow(list.get(i)));
        }
        return out;
    }

    /**Sort (shuffle) the columns of a 2d array according to the value at a specified row.
     * Other than the order of the columns, each column is unmodified. Copy operation: original
     * INDArray is unmodified<br>
     * So if sorting the following on values of row 1 (ascending):<br>
     * [a b c]<br>
     * [1 -1 0]<br>
     * [d e f]<br>
     * Then output is<br>
     * [b c a]<br>
     * [-1 0 1]<br>
     * [e f d]<br>
     * @param in 2d array to sort
     * @param rowIdx The row to sort on
     * @param ascending true if smallest-to-largest; false if largest-to-smallest
     * @return the sorted array.
     */
    @SuppressWarnings("Duplicates")
    public static INDArray sortColumns(final INDArray in, final int rowIdx, final boolean ascending) {
        if (in.rank() != 2)
            throw new IllegalArgumentException("Cannot sort columns on non-2d matrix");
        if (rowIdx < 0 || rowIdx >= in.rows())
            throw new IllegalArgumentException("Cannot sort on values in row " + rowIdx + ", nRows=" + in.rows());

        INDArray out = Nd4j.create(in.shape());
        int nCols = in.columns();
        ArrayList<Integer> list = new ArrayList<>(nCols);
        for (int i = 0; i < nCols; i++)
            list.add(i);
        Collections.sort(list, (o1, o2) -> {
            if (ascending)
                return Double.compare(in.getDouble(rowIdx, o1), in.getDouble(rowIdx, o2));
            else
                return -Double.compare(in.getDouble(rowIdx, o1), in.getDouble(rowIdx, o2));
        });
        for (int i = 0; i < nCols; i++) {
            out.putColumn(i, in.getColumn(list.get(i)));
        }
        return out;
    }

    /**
     * Create an n x (shape)
     * ndarray where the ndarray is repeated num times
     *
     * @param n   the ndarray to replicate
     * @param num the number of copies to repeat
     * @return the repeated ndarray
     */
    public static INDArray repeat(INDArray n, int num) {
        List<INDArray> list = new ArrayList<>();
        for (int i = 0; i < num; i++)
            list.add(n.dup());
        long[] nShape = n.shape();
        long[] shape = n.isColumnVector() ? new long[] {n.shape()[0]} : nShape;
        long[] retShape = Longs.concat(new long[] {num}, shape);
        return Nd4j.create(list, retShape);
    }

    /**
     * Generate a linearly spaced vector: {@code num} values from {@code lower} on, {@code step} apart.
     * Note the argument order differs from {@link #linspace(DataType, double, double, long)}, which
     * takes the step before the count: {@code linspace(FLOAT, 0, 1, 100)} with integer arguments
     * resolves here and returns the single value 0.
     *
     * @param lower first value
     * @param num   number of items in the returned vector
     * @param step  difference between consecutive items
     * @return the linearly spaced vector
     */
    public static INDArray linspace(@NonNull DataType dtype, long lower, long num, long step) {
        // for now we'll temporarily keep original impl
        if(num == 1) {
            return Nd4j.scalar(dtype, lower);
        }

        return Nd4j.getExecutioner().exec(new org.nd4j.linalg.api.ops.impl.shape.Linspace((double) lower, (double)step, num, dtype, false))[0];

    }

    /**
     * Generate a linearly spaced vector with default data type
     *
     * @param lower lower bound
     * @param upper upper bound
     * @param num   number of items in returned vector
     * @return the linearly spaced vector
     */
    public static INDArray linspace(long lower, long upper, long num) {
        return linspace(lower, upper, num, Nd4j.dataType());
    }

    /**
     * Generate a linearly spaced vector
     *
     * @param lower lower bound
     * @param upper upper bound
     * @param num   number of items in returned vector
     * @return the linearly spaced vector
     */
    public static INDArray linspace(long lower, long upper, long num, @NonNull DataType dtype) {
        return Nd4j.getExecutioner().exec(new org.nd4j.linalg.api.ops.impl.shape.Linspace(lower, upper,num, dtype,true))[0];
    }

    /**
     * Generate a linearly spaced 1d vector of the specified datatype
     *
     * @param lower lower bound
     * @param step step between items
     * @param num   number of resulting items
     * @return the linearly spaced vector
     */
    public static INDArray linspace(@NonNull DataType dataType, double lower, double step, long num) {
        if (num == 1)
            return Nd4j.scalar(dataType, lower);

        return Nd4j.getExecutioner().exec(new org.nd4j.linalg.api.ops.impl.shape.Linspace(lower, step,num, dataType,false))[0];
    }

    /**
     * Generate a linearly spaced 1d vector of the specified datatype
     *
     * @param lower lower bound
     * @param upper upper bound
     * @param num   number of resulting items
     * @return the linearly spaced vector
     */
    public static INDArray linspace( double lower, double upper, long num, @NonNull DataType dataType) {
        Preconditions.checkState(dataType.isFPType(), "Datatype must be a floating point type for linspace, got %s", dataType);
        if (num == 1)
            return Nd4j.scalar(dataType, lower);
        return Nd4j.getExecutioner().exec(new org.nd4j.linalg.api.ops.impl.shape.Linspace(lower, upper, num, dataType))[0];
    }




    /**
     * Meshgrid op. Returns a pair of arrays where values are broadcast on a 2d grid.<br>
     * For example, if x = [1,2,3,4] and y = [5,6,7], then:<br>
     * out[0] =<br>
     * [1,2,3,4]<br>
     * [1,2,3,4]<br>
     * [1,2,3,4]<br>
     * <br>
     * out[1] =<br>
     * [5,5,5,5]<br>
     * [6,6,6,6]<br>
     * [7,7,7,7]<br>
     * <br>
     *
     * @param x X array input
     * @param y Y array input
     * @return INDArray[] of length 2, shape [y.length, x.length]
     */
    public static INDArray[] meshgrid(@NonNull INDArray x, @NonNull INDArray y){
        Preconditions.checkArgument(x.isVectorOrScalar(), "X must be a vector");
        Preconditions.checkArgument(y.isVectorOrScalar(), "Y must be a vector");
        if(y.dataType() != x.dataType())
            y = y.castTo(x.dataType());

        INDArray xOut = Nd4j.createUninitialized(x.dataType(), y.length(), x.length());
        INDArray yOut = Nd4j.createUninitialized(x.dataType(), y.length(), x.length());

        MeshGrid op = new MeshGrid(new INDArray[]{x, y}, true);
        op.addOutputArgument(xOut, yOut);
        Nd4j.getExecutioner().execAndReturn(op);

        return new INDArray[]{xOut, yOut};
    }


    /**
     * Create a long row vector of all of the given ndarrays
     * @param matrices the matrices to create the flattened ndarray for
     * @return the flattened representation of
     * these ndarrays
     */
    public static INDArray toFlattened(Collection<INDArray> matrices) {
        return INSTANCE.toFlattened(matrices);
    }

    /**
     * Create a long row vector of all of the given ndarrays
     * @param order the order in which to flatten the matrices
     * @param matrices the matrices to create the flattened ndarray for
     * @return the flattened representation of
     * these ndarrays
     */
    public static INDArray toFlattened(char order, Collection<INDArray> matrices) {
        return INSTANCE.toFlattened(order, matrices);
    }

    /**
     * Create a long row vector of all of the given ndarrays
     * @param matrices the matrices to create the flattened ndarray for
     * @return the flattened representation of
     * these ndarrays
     */
    public static INDArray toFlattened(@NonNull INDArray... matrices) {
        return INSTANCE.toFlattened(matrices);
    }

    /**
     * Create a long row vector of all of the given ndarrays/
     * @param order order in which to flatten ndarrays
     * @param matrices the matrices to create the flattened ndarray for

     * @return the flattened representation of
     * these ndarrays
     */
    public static INDArray toFlattened(char order, @NonNull INDArray... matrices) {
        return INSTANCE.toFlattened(order, matrices);
    }

    /**
     * Create the identity ndarray
     *
     * @param n the number for the identity
     * @return the identity array
     */
    public static INDArray eye(long n) {
        return INSTANCE.eye(n);
    }

    /**
     * Rotate a matrix 90 degrees
     *
     * @param toRotate the matrix to rotate
     */
    public static void rot90(INDArray toRotate) {
        INSTANCE.rot90(toRotate);
    }

    /**
     * Write NDArray to a text file
     *
     * @param filePath path to write to
     * @param split    the split separator, defaults to ","
     * @param precision digits after the decimal point
     * @deprecated Precision is no longer used. Split is no longer used.
     * Defaults to scientific notation with 18 digits after the decimal
     * Use {@link #writeTxt(INDArray, String)}
     */
    @SuppressWarnings("unused") //backward compatibility.
    public static void writeTxt(INDArray write, String filePath, String split, int precision) {
        writeTxt(write,filePath);
    }

    /**
     * Write NDArray to a text file
     *
     * @param write array to write
     * @param filePath path to write to
     * @param precision Precision is no longer used.
     * @deprecated
     * Defaults to scientific notation with 18 digits after the decimal
     * Use {@link #writeTxt(INDArray, String)}
     */
    @SuppressWarnings("unused") //backward compatibility.
    public static void writeTxt(INDArray write, String filePath, int precision) {
        writeTxt(write, filePath);
    }

    /**
     * Write NDArray to a text file
     *
     * @param write array to write
     * @param filePath path to write to
     * @param split the split separator, defaults to ","
     * @deprecated custom col and higher dimension separators are no longer supported; uses ","
     * Use {@link #writeTxt(INDArray, String)}
     */
    @SuppressWarnings("unused")
    public static void writeTxt(INDArray write, String filePath, String split) {
        writeTxt(write,filePath);
    }

    /**
     * Write NDArray to a text file
     *
     * @param write Array to write
     * @param filePath path to write to
     */
    public static void writeTxt(INDArray write, String filePath) {
        try {
            String toWrite = writeStringForArray(write);
            FileUtils.writeStringToFile(new File(filePath), toWrite, (String)null, false);
        } catch (IOException e) {
            throw new RuntimeException("Error writing output", e);
        }
    }

    private static String writeStringForArray(INDArray write) {
        if(write.isView() || !Shape.hasDefaultStridesForShape(write))
            write = write.dup();

        String format = "0.000000000000000000E0";

        return "{\n" +
                "\"filefrom\": \"dl4j\",\n" +
                "\"ordering\": \"" + write.ordering() + "\",\n" +
                "\"shape\":\t" + Arrays.toString(write.shape()) + ",\n" +
                "\"data\":\n" +
                new NDArrayStrings(",", format).format(write, false) +
                "\n}\n";
    }



    /**Y
     * Write an ndarray to a writer
     * @param writer the writer to write to
     * @param write the ndarray to write
     */
    public static void write(OutputStream writer, INDArray write) throws IOException {
        DataOutputStream stream = new DataOutputStream(writer);
        write(write, stream);
        stream.close();
    }


    /**
     * Close the passed in ndarrays.
     * @param close
     */
    public static void close(INDArray...close) {
        for(INDArray arr : close) {
            if(arr == null)
                continue;

            if(arr.closeable() && !arr.data().wasClosed()) {
                arr.close();
            }
        }
    }

    /**
     * Convert an ndarray to a byte array
     * @param arr the array to convert
     * @return the converted byte array
     */
    public static byte[] toByteArray(@NonNull  INDArray arr) throws IOException {
        if (arr.length() * arr.data().getElementSize() >  Integer.MAX_VALUE)
            throw new ND4JIllegalStateException("");

        ByteArrayOutputStream bos = new ByteArrayOutputStream((int) (arr.length() * arr.data().getElementSize()));
        DataOutputStream dos = new DataOutputStream(bos);
        write(arr, dos);
        return bos.toByteArray();
    }

    /**
     * Read an ndarray from a byte array
     * @param arr the array to read from
     * @return the deserialized ndarray
     */
    public static INDArray fromByteArray(@NonNull  byte[] arr) {
        ByteArrayInputStream bis = new ByteArrayInputStream(arr);
        return read(bis);
    }

    /**
     * Read line via input streams
     *
     * @param filePath the input stream ndarray
     * @param split    the split separator
     * @return the read txt method
     */
    public static INDArray readNumpy(@NonNull InputStream filePath, @NonNull String split) throws IOException {
        return readNumpy(DataType.FLOAT, filePath, split, StandardCharsets.UTF_8);
    }

    /**
     * Read array from input stream.
     *
     * @param dataType datatype of array
     * @param filePath the input stream
     * @param split    the split separator
     * @param charset the  charset
     * @return the deserialized array.
     */
    @SuppressWarnings("WeakerAccess") //really should add testing for the method.
    public static INDArray readNumpy(@NonNull DataType dataType, @NonNull InputStream filePath, @NonNull String split, @NonNull Charset charset) throws IOException {
        BufferedReader reader = new BufferedReader(new InputStreamReader(filePath, charset));
        String line;
        List<float[]> data2 = new ArrayList<>();
        int numColumns = -1;
        INDArray ret;
        while ((line = reader.readLine()) != null) {
            String[] data = line.trim().split(split);
            if (numColumns < 0) {
                numColumns = data.length;
            } else
                Preconditions.checkState(data.length == numColumns,
                        "Data has inconsistent number of columns: data length %s, numColumns %s", data.length, numColumns);
            data2.add(readSplit(data));
        }
        float[][] fArr = new float[data2.size()][0];
        for(int i=0; i<data2.size(); i++ ){
            fArr[i] = data2.get(i);
        }
        ret = Nd4j.createFromArray(fArr).castTo(dataType);
        return ret;
    }

    private static float[] readSplit(String[] split) {
        float[] ret = new float[split.length];
        for (int i = 0; i < split.length; i++) {
            try {
                ret[i] = Float.parseFloat(split[i]);
            } catch (NumberFormatException e) {
                if (split[i].equalsIgnoreCase("inf")) {
                    ret[i] = Float.POSITIVE_INFINITY;
                } else if (split[i].equalsIgnoreCase("-inf")) {
                    ret[i] = Float.NEGATIVE_INFINITY;
                } else if (split[i].equalsIgnoreCase("nan")) {
                    ret[i] = Float.NaN;
                } else
                    throw new RuntimeException(e);

            }
        }
        return ret;
    }

    /**
     * Read line via input streams
     *
     * @param filePath the input stream ndarray
     * @param split    the split separator
     * @return the read txt method
     */
    public static INDArray readNumpy(String filePath, String split) throws IOException {
        return readNumpy(DataType.FLOAT, filePath, split);
    }

    /**
     * Read array via input stream.
     *
     * See {@link #readNumpy(DataType, InputStream, String , Charset)} using standard UTF-8 encoding
     */
    public static INDArray readNumpy(DataType dataType, String filePath, String split) throws IOException {
        try(InputStream is = new FileInputStream(filePath)) {
            return readNumpy(dataType, is, split, StandardCharsets.UTF_8);
        }
    }

    /**
     * Read line via input streams
     *
     * @param filePath the input stream ndarray
     * @return the read txt method
     */
    public static INDArray readNumpy(String filePath) throws IOException {
        return readNumpy(DataType.FLOAT, filePath);
    }

    /**
     * Read array.<br>
     *
     * See {@link #readNumpy(DataType, InputStream, String , Charset)} with default split and UTF-8 encoding.
     */
    public static INDArray readNumpy(DataType dataType, String filePath) throws IOException {
        return readNumpy(dataType, filePath, " ");
    }

    /**
     * Raad an ndarray from an input stream
     *
     * See {@link #read(DataInputStream)}
     */
    public static INDArray read(InputStream reader) {
        return read(new DataInputStream(reader));
    }

    /**
     * Read line via input streams
     *
     * @param ndarray the input stream ndarray
     * @deprecated To be removed in 1.0
     * @return NDArray
     */
    @Deprecated
    @SuppressWarnings("WeakerAccess")
    public static INDArray readTxtString(InputStream ndarray) {
        String sep = ",";
        /*
         We could dump an ndarray to a file with the tostring (since that is valid json) and use put/get to parse it as json
         But here we leverage our information of the tostring method to be more efficient
         With our current toString format we use tads along dimension (rank-1,rank-2) to write to the array in two dimensional chunks at a time.
         This is more efficient than setting each value at a time with putScalar.
         This also means we can read the file one line at a time instead of loading the whole thing into memory
        */
        INDArray newArr = null;
        BufferedReader reader = new BufferedReader(new InputStreamReader(ndarray));
        LineIterator it = IOUtils.lineIterator(reader);
        DecimalFormat format = (DecimalFormat) NumberFormat.getInstance(Locale.US);
        format.setParseBigDecimal(true);
        try {
            int lineNum = 0;
            int tensorNum = 0;
            char theOrder = 'c';
            int rank = 0;
            long[] theShape = null;
            double[] subsetArr = null;
            while (it.hasNext()) {
                String line = it.nextLine();
                lineNum++;
                line = line.replaceAll("\\s", "");
                if (line.equals("") || line.equals("}"))
                    continue;
                // is it from dl4j?
                if (lineNum == 2) {
                    String[] lineArr = line.split(":");
                    String fileSource = lineArr[1].replaceAll("\\W", "");
                    if (!fileSource.equals("dl4j"))
                        throw new IllegalArgumentException("Only files written out from Nd4j.writeTxT/writeTxtString can be read with the readTxt/readTxtString methods");
                }
                // parse ordering
                if (lineNum == 3) {
                    String[] lineArr = line.split(":");
                    theOrder = lineArr[1].replaceAll("\\W", "").charAt(0);
                    continue;
                }
                // parse shape
                if (lineNum == 4) {
                    String shapeString = line.split(":")[1].replace("[", "").replace("],", "");
                    if (shapeString.isEmpty()) {
                        newArr = Nd4j.scalar(Nd4j.defaultFloatingPointType(), 0);
                    } else {
                        String[] shapeArr = shapeString.split(",");
                        rank = shapeArr.length;
                        theShape = new long[rank];
                        for (int i = 0; i < rank; i++) {
                            theShape[i] = Integer.parseInt(shapeArr[i]);
                        }
                        if (theOrder == 'f' && theShape[rank-1] == 1) {
                            //Hack fix for tad issue with 'f' order and rank-1 dim shape == 1
                            newArr = Nd4j.create(Nd4j.defaultFloatingPointType(), theShape, 'c');
                        }
                        else {
                            newArr = Nd4j.create(Nd4j.defaultFloatingPointType(), theShape, theOrder);
                        }
                        subsetArr = new double[(int) theShape[rank - 1]];
                    }
                    continue;
                }
                //parse data
                if (lineNum > 5) {
                    String[] entries = line.replace("\\],", "").replaceAll("]", "").replaceAll("\\[", "").split(sep);
                    if (rank == 0) {
                        try {
                            //noinspection ConstantConditions
                            newArr.addi((format.parse(entries[0])).doubleValue());
                        } catch (ParseException e) {
                            log.error("",e);
                        }
                    } else {
                        Preconditions.checkState(entries.length == theShape[rank-1], "Invalid number of entries - format does not match expected shape." +
                                "Expected %s values per line, got %s at line %s", theShape[rank-1], entries.length, lineNum );
                        for (int i = 0; i < theShape[rank - 1]; i++) {
                            try {
                                BigDecimal number = (BigDecimal) format.parse(entries[i]);
                                subsetArr[i] = number.doubleValue();
                            } catch (ParseException e) {
                                log.error("",e);
                            }
                        }
                        INDArray subTensor = Nd4j.create(subsetArr, new long[]{subsetArr.length}, Nd4j.defaultFloatingPointType());
                        newArr.tensorAlongDimension(tensorNum, rank - 1).addi(subTensor);
                        tensorNum++;
                    }
                }
            }
            //Hack fix for tad issue with 'f' order and rank-1 dim shape == 1
            if (theOrder == 'f' && rank > 1 && theShape[rank-1] == 1) {
                newArr = newArr.dup('f');
            }

        } finally {
            LineIterator.closeQuietly(it);
        }

        if(newArr == null){
            throw new IllegalStateException("Cannot parse file: file does not appear to represent a text serialized INDArray file");
        }

        return newArr;
    }

    /**
     * Read line via input streams
     *
     * @param filePath the input stream ndarray
     * @deprecated to be removed in 1.0
     * @return NDArray
     */
    @Deprecated()
    public static INDArray readTxt(String filePath) {
        File file = new File(filePath);
        InputStream is = null;
        try {
            is = new FileInputStream(file);
            return readTxtString(is);
        } catch (FileNotFoundException e) {
            throw new RuntimeException(e);
        } finally {
            IOUtils.closeQuietly(is);
        }
    }



    /**
     * Create array based in data buffer and shape info,
     *
     * @param data Data buffer.
     * @param shapeInfo shape information.
     * @return new INDArray.
     */
    public static INDArray createArrayFromShapeBuffer(DataBuffer data, long[] shapeInfo) {
        val jvmShapeInfo = shapeInfo;
        val dataType = ArrayOptionsHelper.dataType(jvmShapeInfo);
        val shape = Shape.shape(jvmShapeInfo);
        val strides = Shape.stridesOf(jvmShapeInfo);
        val order = Shape.order(jvmShapeInfo);
        INDArray result = Nd4j.create(data, shape, strides, 0, order, dataType);
        if (data instanceof CompressedDataBuffer)
            result.markAsCompressed(true);

        return result;
    }

    /**
     * Create array based in data buffer and shape info,
     *
     * @param data Data buffer.
     * @param shapeInfo shape information.
     * @return new INDArray.
     */
    public static INDArray createArrayFromShapeBuffer(DataBuffer data, DataBuffer shapeInfo) {
        val jvmShapeInfo = shapeInfo.asLong();
        val dataType = ArrayOptionsHelper.dataType(jvmShapeInfo);
        val shape = Shape.shape(jvmShapeInfo);
        val strides = Shape.stridesOf(jvmShapeInfo);
        val order = Shape.order(jvmShapeInfo);
        INDArray result = Nd4j.create(data, shape, strides, 0, order, dataType);
        if (data instanceof CompressedDataBuffer)
            result.markAsCompressed(true);

        return result;
    }

    /**
     * Create array based in data buffer and shape info,
     *
     * @param data data buffer.
     * @param shapeInfo shape information.
     * @return new INDArray.
     */
    public static INDArray createArrayFromShapeBuffer(DataBuffer data, Pair<DataBuffer, long[]> shapeInfo) {
        // removed offset parameter that called a deprecated method which always returns 0.
        LongShapeDescriptor longShapeDescriptor = LongShapeDescriptor.builder()
                .shape(Shape.shape(shapeInfo.getSecond()))
                .stride(Shape.stride(shapeInfo.getSecond()))
                .offset(0)
                .order(Shape.order(shapeInfo.getSecond()))
                .extras(Shape.extras(shapeInfo.getSecond()))
                .build();

        INDArray result = Nd4j.create(data,longShapeDescriptor);
        if (data instanceof CompressedDataBuffer)
            result.markAsCompressed(true);

        return result;
    }

    /**
     * Read in an ndarray from a data input stream
     *
     * @param dis the data input stream to read from
     * @return the ndarray
     */
    public static INDArray read(DataInputStream dis) {
        try(MemoryWorkspace workspace = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
            val headerShape = BaseDataBuffer.readHeader(dis);

            //noinspection UnnecessaryUnboxing
            DataBuffer shapeInformation = Nd4j.createBufferDetached(new long[]{headerShape.getMiddle().longValue()}, headerShape.getRight());
            shapeInformation.read(dis, headerShape.getLeft(), headerShape.getMiddle(), headerShape.getThird());
            DataType type;
            DataBuffer data = null;

            val headerData = BaseDataBuffer.readHeader(dis);
            try {
                // current version contains dtype in extras
                data = CompressedDataBuffer.readUnknown(dis, headerData.getFirst(), headerData.getMiddle(), headerData.getRight());
                ArrayOptionsHelper.dataType(shapeInformation.asLong());
            } catch (ND4JUnknownDataTypeException e) {
                // manually setting data type
                type = headerData.getRight();
                long extras = ArrayOptionsHelper.setOptionBit(0L, type);
                shapeInformation.put(shapeInformation.length() - 3, extras);
            }

            return createArrayFromShapeBuffer(data, shapeInformation);
        }

    }

    /**
     * Write an ndarray to the specified outputstream
     *
     * @param arr              the array to write
     * @param dataOutputStream the data output stream to write to
     */
    public static void write(INDArray arr, DataOutputStream dataOutputStream) throws IOException {
        //BaseDataBuffer.write(...) doesn't know about strides etc, so dup (or equiv. strategy) is necessary here
        //Furthermore, because we only want to save the *actual* data for a view (not the full data), the shape info
        // (mainly strides, offset, element-wise stride) may be different in the duped array vs. the view array
        if (arr.isView())
            arr = arr.dup();

        arr.shapeInfoDataBuffer().write(dataOutputStream);
        if(arr.data() != null)
            arr.data().write(dataOutputStream);
    }

    /**
     * Save an ndarray to the given file
     * @param arr the array to save
     * @param saveTo the file to save to
     */
    public static void saveBinary(INDArray arr, File saveTo) throws IOException {
        BufferedOutputStream bos = new BufferedOutputStream(new FileOutputStream(saveTo));
        DataOutputStream dos = new DataOutputStream(bos);
        Nd4j.write(arr, dos);
        dos.flush();
        dos.close();
        bos.close();
    }

    /**
     * Read a binary ndarray from the given file
     * @param read the nd array to read
     * @return the loaded ndarray
     */
    public static INDArray readBinary(File read) throws IOException {
        BufferedInputStream bis = new BufferedInputStream(new FileInputStream(read));
        DataInputStream dis = new DataInputStream(bis);
        INDArray ret = Nd4j.read(dis);
        dis.close();
        return ret;
    }

    /**
     * Clear nans from an ndarray
     *
     * @param arr the array to clear
     */
    public static void clearNans(INDArray arr) {
        getExecutioner().exec(new ReplaceNans(arr, Nd4j.EPS_THRESHOLD));
    }

    /**
     * Reverses the passed in matrix such that m[0] becomes m[m.length - 1] etc
     *
     * @param reverse the matrix to reverse
     * @return the reversed matrix
     */
    public static INDArray reverse(INDArray reverse) {
        return Nd4j.getExecutioner().exec(new Reverse(reverse))[0];
    }

    /**
     * Create a 1D array of evenly spaced values between {@code begin} (inclusive) and {@code end} (exclusive)
     * with a step size.
     *
     * @param begin the begin of the range (inclusive)
     * @param end   the end of the range (exclusive)
     * @param step spacing between values. Default value is 1.
     * @return the 1D range vector
     */
    public static INDArray arange(double begin, double end, double step) {
        return INSTANCE.arange(begin, end, step);
    }

    /**
     * Create a 1D array of evenly spaced values between {@code begin} (inclusive) and {@code end} (exclusive)
     * with a step size of 1
     *
     * See {@link #arange(double, double, double)} with step size 1.
     */
    public static INDArray arange(double begin, double end) {
        return INSTANCE.arange(begin, end, 1);
    }

    /**
     * Create a 1D array of evenly spaced values between 0 (inclusive) and {@code end} (exclusive)
     * with a step size of 1
     *
     * See {@link #arange(double, double, double)} with begin = 0 and step size 1.
     */
    public static INDArray arange(double end) {
        return arange(0, end);
    }

    /**
     * Copy a to b
     *
     * @param a the origin matrix
     * @param b the destination matrix
     */
    public static void copy(INDArray a, INDArray b) {
        INSTANCE.copy(a, b);
    }

    /**
     * Creates a new matrix where the values of the given vector are the diagonal values of
     * the matrix if a vector is passed in, if a matrix is returns the kth diagonal
     * in the matrix
     *
     * @param x the diagonal values
     * @return new matrix
     */
    public static INDArray diag(INDArray x) {
        INDArray ret;
        if(x.isVectorOrScalar() || x.isRowVector() || x.isColumnVector()) {
            ret = Nd4j.create(x.dataType(), x.length(), x.length());
            Nd4j.getExecutioner().execAndReturn(new Diag(x, ret));
        } else {
            ret = Nd4j.createUninitialized(x.dataType(), Math.min(x.size(0), x.size(1)));
            Nd4j.getExecutioner().execAndReturn(new DiagPart(x,ret));
        }
        return ret;
    }

    /**
     * This method samples value from Source array to Target, with probabilites provided in Probs argument
     *
     * @param source source array.
     * @param probs array with probabilities.
     * @param target destination array.
     * @param rng Random number generator.
     * @return the destination (target) array.
     */
    public static INDArray choice(@NonNull INDArray source, @NonNull INDArray probs, @NonNull INDArray target,
                                  @NonNull org.nd4j.linalg.api.rng.Random rng) {
        if (source.length() != probs.length())
            throw new ND4JIllegalStateException("Nd4j.choice() requires lengths of Source and Probs to be equal");

        return Nd4j.getExecutioner().exec(new Choice(source, probs, target), rng);
    }

    // @see tag works well here.
    /**
     * This method samples value from Source array to Target,the default random number generator.
     *
     * @see #choice(INDArray, INDArray, INDArray, org.nd4j.linalg.api.rng.Random)
     */
    public static INDArray choice(INDArray source, INDArray probs, INDArray target) {
        return choice(source, probs, target, Nd4j.getRandom());
    }

    // @see tag works well here.
    /**
     * This method returns new INDArray instance, sampled from Source array with probabilities given in Probs.
     *
     * @param numSamples number of samples to take. (size of the new NDArray).
     * @see #choice(INDArray, INDArray, int, org.nd4j.linalg.api.rng.Random)
     */
    public static INDArray choice(INDArray source, INDArray probs, int numSamples,
                                  @NonNull org.nd4j.linalg.api.rng.Random rng) {
        if (numSamples < 1)
            throw new ND4JIllegalStateException("Nd4j.choice() numSamples must be positive value");

        return choice(source, probs, createUninitialized(source.dataType(), numSamples), rng);
    }

    // @see tag works well here.
    /**
     * This method returns new INDArray instance, sampled from Source array with probabilities given in Probs
     * using the default random number generator.
     *
     * @see #choice(INDArray, INDArray, int, org.nd4j.linalg.api.rng.Random)
     */
    public static INDArray choice(INDArray source, INDArray probs, int numSamples) {
        return choice(source, probs, numSamples, Nd4j.getRandom());
    }

    public static INDArray appendBias(@NonNull INDArray... vectors) {
        return INSTANCE.appendBias(vectors);
    }

    ////////////////////// RANDOM ///////////////////////////////

    /**
     * Create a random ndarray with values from a uniform distribution over (0, 1) with the given shape
     *
     * @param shape the shape of the array
     * @return the random ndarray with the specified shape
     */
    public static INDArray rand(@NonNull int... shape) {
        INDArray ret = createUninitialized(shape, order()).castTo(Nd4j.defaultFloatingPointType());
        return rand(ret);
    }

    /**
     * See {@link #rand(int[])}
     */
    public static INDArray rand(@NonNull long... shape) {
        INDArray ret = createUninitialized(shape, order()).castTo(Nd4j.defaultFloatingPointType());
        return rand(ret);
    }

    /**
     * Create a random ndarray with values from a uniform distribution over (0, 1) with the given shape and data type
     *
     * @param shape the shape of the ndarray
     * @return the random ndarray with the specified shape
     */
    public static INDArray rand(@NonNull DataType dataType, @NonNull long... shape) {
        Preconditions.checkArgument(dataType.isFPType(),
                "Can't create a random array of a non-floating point data type");
        INDArray ret = createUninitialized(dataType, shape, order());
        return rand(ret);
    }

    /**
     * Create a random ndarray with the given shape and array order
     *
     * Values are sampled from a uniform distribution over (0, 1)
     *
     * @param order the order of the ndarray to return
     * @param shape the shape of the array
     * @return the random ndarray with the specified shape
     */
    public static INDArray rand(char order, @NonNull int... shape) {
        INDArray ret = Nd4j.createUninitialized(shape, order).castTo(Nd4j.defaultFloatingPointType());
        return rand(ret);
    }

    /**
     * @deprecated use {@link Nd4j#rand(DataType, char, long...)}
     */
    @Deprecated
    public static INDArray rand(@NonNull DataType dataType, int[] shape, char order) {
        return rand(dataType, order, ArrayUtil.toLongArray(shape));
    }

    /**
     * @deprecated use {@link Nd4j#rand(DataType, char, long...)}
     */
    @Deprecated
    public static INDArray rand(@NonNull DataType dataType, char order, @NonNull int... shape) {
        return rand(dataType, order, ArrayUtil.toLongArray(shape));
    }

    /**
     * Create a random ndarray with the given shape, data type, and array order
     *
     * Values are sampled from a uniform distribution over (0, 1)
     *
     * @param order the order of the ndarray to return
     * @param shape the shape of the ndarray
     * @param dataType the data type of the ndarray
     * @return the random ndarray with the specified shape
     */
    public static INDArray rand(@NonNull DataType dataType, char order, @NonNull long... shape) {
        INDArray ret = Nd4j.createUninitialized(dataType, shape, order);
        return rand(ret);
    }


    /**
     * Create a random ndarray with the given shape and data type
     *
     * Values are sampled from a uniform distribution over (0, 1)
     *
     * @param shape the shape of the ndarray
     * @param dataType the data type of the ndarray
     * @return the random ndarray with the specified shape
     */
    public static INDArray rand(@NonNull DataType dataType, @NonNull int... shape) {
        INDArray ret = Nd4j.createUninitialized(dataType, ArrayUtil.toLongArray(shape), Nd4j.order());
        return rand(ret);
    }



    /**
     * Create a random ndarray with values from a uniform distribution over (0, 1) with the given shape
     * using given seed
     *
     * @param shape the shape of the array
     * @param seed  the  seed to use
     * @return the random ndarray with the specified shape
     */
    public static INDArray randWithSeed(long seed, @NonNull long... shape) {
        INDArray ret = createUninitialized(shape, Nd4j.order());//;INSTANCE.rand(shape, seed);
        return randWithSeed(ret, seed);
    }

    /**
     * @deprecated use {@link Nd4j#randWithSeed(long, long...)}
     */
    @Deprecated
    public static INDArray randWithSeed(int[] shape, long seed) {
        return randWithSeed(seed, ArrayUtil.toLongArray(shape)).castTo(Nd4j.defaultFloatingPointType());
    }



    /**
     * @deprecated use {@link Nd4j#rand(org.nd4j.linalg.api.rng.Random, long...)}
     */
    @Deprecated
    public static INDArray rand(int[] shape, @NonNull org.nd4j.linalg.api.rng.Random rng) {
        return rand(rng, ArrayUtil.toLongArray(shape)).castTo(Nd4j.defaultFloatingPointType());
    }


    /**
     * Create a random ndarray with the given shape using the given RandomGenerator
     *
     * @param shape the shape of the array
     * @param rng     the random generator to use
     * @return the random ndarray with the specified shape
     */
    public static INDArray rand(@NonNull org.nd4j.linalg.api.rng.Random rng, DataType dataType,@NonNull long... shape) {
        INDArray ret = createUninitialized(shape, Nd4j.order()).castTo(dataType);
        return rand(ret, rng);
    }

    /**
     * Create a random ndarray with the given shape using the given RandomGenerator
     *
     * @param shape the shape of the array
     * @param rng     the random generator to use
     * @return the random ndarray with the specified shape
     */
    public static INDArray rand(@NonNull org.nd4j.linalg.api.rng.Random rng, @NonNull long... shape) {
        INDArray ret = createUninitialized(shape, Nd4j.order()).castTo(Nd4j.defaultFloatingPointType());
        return rand(ret, rng);
    }

    /**
     * @deprecated use {@link Nd4j#rand(Distribution, long...)}
     */
    @Deprecated
    public static INDArray rand(int[] shape, @NonNull Distribution dist) {
        return rand(dist, ArrayUtil.toLongArray(shape)).castTo(Nd4j.defaultFloatingPointType());
    }

    /**
     * @deprecated use
     * {@link Nd4j#rand(Distribution, long...)}
     */
    @Deprecated
    public static INDArray rand(long[] shape, @NonNull Distribution dist) {
        return rand(dist, shape);
    }

    /**
     * Create a random ndarray with the given shape using the given rng
     *
     * @param shape the shape of the array
     * @param dist  distribution to use
     * @return the random ndarray with the specified shape
     */
    public static INDArray rand(@NonNull Distribution dist, @NonNull long... shape) {
        return dist.sample(shape);
    }

    /**
     * Create a random ndarray with the given shape using the given rng
     *
     * @param rows    the number of rows in the matrix
     * @param columns the number of columns in the matrix
     * @param rng       the random generator to use
     * @return the random ndarray with the specified shape
     */
    public static INDArray rand(int rows, int columns, @NonNull org.nd4j.linalg.api.rng.Random rng) {
        INDArray ret = createUninitialized(new int[] {rows, columns}, order());
        return rand(ret, rng);
    }

    /**
     * @deprecated use {@link Nd4j#rand(double, double, org.nd4j.linalg.api.rng.Random, long...)}
     */
    @Deprecated
    public static INDArray rand(int[] shape, double min, double max, @NonNull org.nd4j.linalg.api.rng.Random rng) {
        return rand(min, max, rng, ArrayUtil.toLongArray(shape));
    }

    /**
     * @deprecated use {@link Nd4j#rand(double, double, org.nd4j.linalg.api.rng.Random, long...)}
     */
    @Deprecated
    public static INDArray rand(long[] shape, double min, double max, @NonNull org.nd4j.linalg.api.rng.Random rng) {
        INDArray ret = createUninitialized(shape, order());
        return rand(ret, min, max, rng);
    }

    /**
     * Generates a random matrix between min and max
     *
     * @param shape the number of rows of the matrix
     * @param min   the minimum number
     * @param max   the maximum number
     * @param rng   the rng to use
     * @return a random matrix of the specified shape and range
     */
    public static INDArray rand(double min, double max, @NonNull org.nd4j.linalg.api.rng.Random rng, @NonNull long... shape) {
        INDArray ret = createUninitialized(shape, order());
        return rand(ret, min, max, rng);
    }


    /**
     * Fill the given ndarray with random numbers drawn from a normal distribution
     *
     * @param target  target array
     * @return the given target array
     */
    public static INDArray randn(INDArray target) {
        return getExecutioner().exec(new GaussianDistribution(target), Nd4j.getRandom());
    }

    /**
     * Fill the given ndarray with random numbers drawn from a uniform distribution
     *
     * @param target  target array
     * @param seed the  seed to use
     * @return the given target array
     */
    public static INDArray randnWithSeed(INDArray target, long seed) {
        Nd4j.getRandom().setSeed(seed);
        return getExecutioner().exec(new GaussianDistribution(target), Nd4j.getRandom());
    }


    /**
     * Create a ndarray of the given shape with values from N(0,1)
     *
     * @param shape the shape of the array
     * @return new array with random values
     */
    public static INDArray randn(@NonNull int[] shape) {
        return randn(ArrayUtil.toLongArray(shape));
    }


    /**
     * Create a ndarray of the given shape and data type with values from N(0,1)
     *
     * @param shape the shape of the ndarray
     * @return new array with random values
     */
    public static INDArray randn(@NonNull DataType dataType, @NonNull int[] shape) {
        return randn(dataType, ArrayUtil.toLongArray(shape));
    }

    /**
     * Create a ndarray of the given shape and data type with values from N(0,1)
     *
     * @param dataType datatype to use, must be a float type datatype.
     * @param shape shape for the new array.
     * @return new array with random values
     */
    public static INDArray randn(@NonNull DataType dataType, @NonNull long... shape) {
        INDArray ret = Nd4j.createUninitialized(dataType, shape, order());
        return randn(ret);
    }


    /**
     * Create a ndarray of the given shape with values from N(0,1).
     * Defaults to FLOAT and c-order.
     *
     * @param shape shape for the new array.
     * @return new array with random values
     */
    public static INDArray randn(@NonNull long... shape) {
        INDArray ret = Nd4j.createUninitialized(shape, order());
        return randn(ret);
    }

    /**
     * Random normal N(0,1) with the specified shape and array order
     *
     * @param order order of the output ndarray
     * @param shape the shape of the array
     * @return new array with random values
     */
    public static INDArray randn(char order, @NonNull int... shape) {
        INDArray ret = Nd4j.createUninitialized(shape, order);
        return randn(ret);
    }

    /**
     * Random normal N(0,1) with the specified shape and array order
     *
     * @param order order of the output ndarray
     * @param shape the shape of the array
     * @return new array with random values
     */
    public static INDArray randn(char order, @NonNull long... shape) {
        INDArray ret = Nd4j.createUninitialized(shape, order);
        return randn(ret);
    }


    /**
     * Random normal N(0,1) with the specified shape and array order
     *
     * @param order order of the output ndarray
     * @param shape the shape of the ndarray
     * @param dataType the data type of the ndarray
     */
    public static INDArray randn(@NonNull DataType dataType, char order, @NonNull long... shape) {
        INDArray ret = createUninitialized(dataType, shape, order);
        return randn(ret);
    }

    /**
     * @deprecated use {@link Nd4j#randn(long, long[])}
     */
    @Deprecated
    public static INDArray randn(long seed, int[] shape) {
        return randn(seed, ArrayUtil.toLongArray(shape));
    }

    /**
     * Random normal N(0, 1) using the specified seed
     *
     * @param shape the shape of the array
     * @return new array with random values
     */
    public static INDArray randn(long seed, @NonNull long[] shape) {
        INDArray ret = createUninitialized(shape, order());
        return randn(ret, seed);
    }

    /**
     * @deprecated use {@link Nd4j#randn(org.nd4j.linalg.api.rng.Random, long...)}
     */
    @Deprecated
    public static INDArray randn(int[] shape, @NonNull org.nd4j.linalg.api.rng.Random r) {
        return randn(r, ArrayUtil.toLongArray(shape));
    }

    /**
     * @deprecated use {@link Nd4j#randn(org.nd4j.linalg.api.rng.Random, long...)}
     */
    @Deprecated
    public static INDArray randn(long[] shape, @NonNull org.nd4j.linalg.api.rng.Random r) {
        return randn(r, shape);
    }

    /**
     * Random normal using the given rng
     *
     * @param shape the shape of the array
     * @param r     the random generator to use
     * @return new array with random values
     */
    public static INDArray randn(@NonNull org.nd4j.linalg.api.rng.Random r, @NonNull long... shape) {
        INDArray ret = createUninitialized(shape, order());
        return randn(ret, r);
    }

    public static INDArray randn(double mean, double stddev, INDArray target, @NonNull org.nd4j.linalg.api.rng.Random rng) {
        return getExecutioner().exec(new GaussianDistribution(target, mean, stddev), rng);
    }

    public static INDArray randn(double mean, double stddev, long[] shape, @NonNull org.nd4j.linalg.api.rng.Random rng) {
        INDArray target = createUninitialized(shape);
        return getExecutioner().exec(new GaussianDistribution(target, mean, stddev), rng);
    }
    /**
     * Fill the given ndarray with random numbers drawn from a uniform distribution
     *
     * @param target  target array
     * @return the given target array
     */
    public static INDArray rand(INDArray target) {
        return getExecutioner().exec(new UniformDistribution(target), getRandom());
    }

    /**
     * Fill the given ndarray with random numbers drawn from a uniform distribution
     *
     * @param target  target array
     * @param seed the  seed to use
     * @return the given target array
     */
    public static INDArray randWithSeed(INDArray target, long seed) {
        Nd4j.getRandom().setSeed(seed);
        return getExecutioner().exec(new UniformDistribution(target), Nd4j.getRandom());
    }

    /**
     * Fill the given ndarray with random numbers drawn from a uniform distribution using the given RandomGenerator
     *
     * @param target  target array
     * @param rng     the random generator to use
     * @return the given target array
     */
    public static INDArray rand(INDArray target, @NonNull org.nd4j.linalg.api.rng.Random rng) {
        return getExecutioner().exec(new UniformDistribution(target), rng);
    }

    /**
     * Fill the given ndarray with random numbers drawn from the given distribution
     *
     * @param target  target array
     * @param dist  distribution to use
     * @return the random ndarray with the specified shape
     */
    public static INDArray rand(INDArray target, @NonNull Distribution dist) {
        return dist.sample(target);
    }

    /**
     * Fill the given ndarray with random numbers drawn from a uniform distribution using the given RandomGenerator
     *
     * @param target  target array
     * @param min   the minimum number
     * @param max   the maximum number
     * @param rng     the random generator to use
     * @return the given target array
     */
    public static INDArray rand(INDArray target,  double min, double max, @NonNull org.nd4j.linalg.api.rng.Random rng) {
        if (min > max)
            throw new IllegalArgumentException("the maximum value supplied is smaller than the minimum");
        return getExecutioner().exec(new UniformDistribution(target, min, max), rng);
    }

    /**
     * Fill the given ndarray with random numbers drawn from a normal distribution
     *
     * @param target  target array
     * @return the given target array
     */
    public static INDArray randn(INDArray target, long seed) {
        Nd4j.getRandom().setSeed(seed);
        return getExecutioner().exec(new GaussianDistribution(target), Nd4j.getRandom());
    }

    /**
     * Fill the given ndarray with random numbers drawn from a normal distribution utilizing the given random generator
     *
     * @param target  target array
     * @param rng     the random generator to use
     * @return the given target array
     */
    public static INDArray randn(INDArray target, @NonNull org.nd4j.linalg.api.rng.Random rng) {
        return getExecutioner().exec(new GaussianDistribution(target), rng);
    }

    /**
     * Generate a random array according to a binomial distribution with probability p: i.e., values 0 with probability
     * (1-p) or value 1 with probability p
     *
     * @param p     Probability. Must be in range 0 to 1
     * @param shape Shape of the result array
     * @return Result array
     */
    public static INDArray randomBernoulli(double p, @NonNull long... shape) {
        return randomBernoulli(p, Nd4j.createUninitialized(shape));
    }

    /**
     * Fill the specified array with values generated according to a binomial distribution with probability p: i.e.,
     * values 0 with probability (1-p) or value 1 with probability p
     *
     * @param p      Probability. Must be in range 0 to 1
     * @param target Result array to place generated values in
     * @return Result array
     */
    public static INDArray randomBernoulli(double p, @NonNull INDArray target) {
        Preconditions.checkArgument(p >= 0 && p <= 1.0, "Invalid probability: must be in range 0 to 1, got %s", p);
        return Nd4j.getExecutioner().exec(new BernoulliDistribution(target, p));
    }

    /**
     * Generate an array with random values generated according to a binomial distribution with the specified
     * number of trials and probability
     *
     * @param nTrials Number of trials. Must be &gt;= 0
     * @param p       Probability. Must be in range 0 to 1
     * @param shape   Shape of the result array
     * @return Result array
     */
    public static INDArray randomBinomial(int nTrials, double p, @NonNull long... shape) {
        return randomBinomial(nTrials, p, Nd4j.createUninitialized(shape));
    }

    /**
     * Fill the target array with random values generated according to a binomial distribution with the specified
     * number of trials and probability
     *
     * @param nTrials Number of trials. Must be &gt;= 0
     * @param p       Probability. Must be in range 0 to 1
     * @param target  Result array
     * @return Result array
     */
    public static INDArray randomBinomial(int nTrials, double p, INDArray target) {
        Preconditions.checkArgument(p >= 0 && p <= 1.0, "Invalid probability: must be in range 0 to 1, got %s", p);
        Preconditions.checkArgument(nTrials >= 0, "Number of trials must be positive: got %s", nTrials);
        return Nd4j.getExecutioner().exec(new BinomialDistribution(target, nTrials, p));
    }

    /**
     * Exponential distribution: P(x) = lambda * exp(-lambda * x)
     *
     * @param lambda Must be &gt; 0
     * @param shape  Shape of the array to generate
     */
    public static INDArray randomExponential(double lambda, long... shape) {
        return randomExponential(lambda, Nd4j.createUninitialized(shape));
    }

    /**
     * Exponential distribution: P(x) = lambda * exp(-lambda * x)
     *
     * @param lambda Must be &gt; 0
     * @param target Array to hold the result
     */
    public static INDArray randomExponential(double lambda, INDArray target) {
        Preconditions.checkArgument(lambda > 0, "Lambda argument must be >= 0 - got %s", lambda);
        INDArray shapeArr = Nd4j.createFromArray(target.shape());
        RandomExponential r = new RandomExponential(shapeArr, target, lambda);
        Nd4j.exec(r);
        return target;
    }

    ////////////////////// CREATE ///////////////////////////////

    /**
     * This method returns uninitialized 2D array of rows x columns
     *
     * PLEASE NOTE: memory of underlying array will be NOT initialized, and won't be set to 0.0
     *
     * @param rows rows
     * @param columns columns
     * @return uninitialized 2D array of rows x columns
     */
    /*public static INDArray createUninitialized(long rows, long columns) {
        return createUninitialized(new long[] {rows, columns});
    }*/

    /**
     * Creates a row vector with the data
     *
     * @param data the columns of the ndarray
     * @return the created ndarray
     */
    public static INDArray create(float[] data) {
        return create(data, order());
    }

    /**
     * Create a vector based on a java boolean array.
     * @param data java boolean array
     * @return the created ndarray.
     */
    public static INDArray create(boolean[] data) {
        return INSTANCE.create(data, new long[]{data.length}, new long[]{1}, DataType.BOOL, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Creates a row vector with the data
     *
     * @param list the columns of the ndarray
     * @return the created ndarray
     */
    public static INDArray create(List<? extends Number> list) {
        INDArray array = create(list.size());
        int cnt = 0;
        if (dataType() == DataType.DOUBLE) {
            for (Number element: list) {
                array.putScalar(cnt++,element.doubleValue());
            }
        } else {
            for (Number element : list) {
                array.putScalar(cnt++,element.floatValue());
            }
        }
        return array;
    }

    /**
     * Create double array based on java double array.
     *
     * @param data java double array,
     * @return the created ndarray
     */
    public static INDArray create(double[] data) {
        return create(data, order());
    }

    /**
     * Create 2D float array based on java 2d float array.
     * @param data java 2d array.
     * @return the created ndarray.
     */
    public static INDArray create(float[][] data) {
        return INSTANCE.create(data);
    }

    /**
     * Create 2D float array based on java 2d float array and ordering.
     * @param data java 2d array.
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created ndarray.
     */
    public static INDArray create(float[][] data, char ordering) {
        return INSTANCE.create(data, ordering);
    }

    /**
     * Create 2D double array based on java 2d double array. and ordering
     *
     * @param data the data to use
     * @return the created ndarray.
     */
    public static INDArray create(double[][] data) {
        return INSTANCE.create(data);
    }

    /**
     * Create 2D long array based on java 2d long array.
     * @param data java 2d long array
     * @return the created ndarray.
     */
    public static INDArray create(long[][] data) {
        val shape = new long[]{data.length, data[0].length};
        return INSTANCE.create(ArrayUtil.flatten(data), shape, getStrides(shape), DataType.LONG, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create 2D boolean array based on java 2d boolean array.
     * @param data java 2d boolean array.
     * @return the created ndarray.
     */
    public static INDArray create(boolean[][] data) {
        val shape = new long[]{data.length, data[0].length};
        return INSTANCE.create(ArrayUtil.flatten(data), shape, getStrides(shape), DataType.BOOL, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create a boolean array with given shape based on java 2d boolean array.
     * @param data java 2d boolean array.
     * @param shape desired shape of new array.
     * @return the created ndarray.
     */
    public static INDArray create(boolean[][] data, @NonNull long... shape) {
        return INSTANCE.create(ArrayUtil.flatten(data), shape, getStrides(shape), DataType.BOOL, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create a 3D double array based on the 3D java double array.
     * @param data java 3d double array.
     * @return the created ndarray.
     */
    public static INDArray create(double[][][] data) {
        return create(ArrayUtil.flatten(data), data.length, data[0].length, data[0][0].length);
    }

    /**
     * Create a 3D float array based on the 3D java float array.
     * @param data java 3d float array.
     * @return the created ndarray.
     */
    public static INDArray create(float[][][] data) {
        return create(ArrayUtil.flatten(data), data.length, data[0].length, data[0][0].length);
    }

    /**
     * Create 2D double array based on java 2d double array. and ordering
     *
     * @param data the data to use
     * @return the created ndarray.
     */
    public static INDArray create(int[][] data) {
        return createFromArray(data);
    }

    /**
     * create 3D int array based on 3D java int array.
     * @param data java 3D i array.
     * @return the created ndarray.
     */
    public static INDArray create(int[][][] data) {
        return create(ArrayUtil.flatten(data), new int[] {data.length, data[0].length, data[0][0].length});
    }

    /**
     * Create 4D double array based on 4D java double array.
     * @param data java 4D double array.
     * @return the created ndarray.
     */
    public static INDArray create(double[][][][] data) {
        return create(ArrayUtil.flatten(data), data.length, data[0].length, data[0][0].length, data[0][0][0].length);
    }

    /**
     * Create 4D float array based on 4D java float array.
     * @param data java 4D float array.
     * @return the created ndarray.
     */
    public static INDArray create(float[][][][] data) {
        return create(ArrayUtil.flatten(data), data.length, data[0].length, data[0][0].length, data[0][0][0].length);
    }

    /**
     * Create 4D int array based on 4D java int array.
     * @param data java 4D int array.
     * @return the created ndarray.
     */
    public static INDArray create(int[][][][] data) {
        return create(ArrayUtil.flatten(data), new int[] {data.length, data[0].length, data[0][0].length, data[0][0][0].length});
    }


    /**
     * Create a 2D double array based on a 2D java double array with given ordering.
     * @param data java 2D double array.
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created ndarray,
     */
    public static INDArray create(double[][] data, char ordering) {
        return INSTANCE.create(data, ordering);
    }

    /**
     * Creates a row vector with the specified number of columns
     *
     * @param columns the columns of the ndarray
     * @return the created ndarray
     */
    public static INDArray create(int columns) {
        return create(columns, order());
    }

    /**
     * Creates a row vector with the data
     *
     * @param data the columns of the ndarray
     * @param order Fortran 'f' or C/C++ 'c' ordering.
     * @return the created ndarray
     */
    public static INDArray create(float[] data, char order) {
        return INSTANCE.create(data, order);
    }

    /**
     * Creates a row vector with the data
     *
     * @param data the columns of the ndarray
     * @param order Fortran 'f' or C/C++ 'c' ordering.
     * @return the created ndarray
     */
    public static INDArray create(double[] data, char order) {
        return INSTANCE.create(data, order);
    }

    /**
     * Creates a row vector with the specified number of columns
     *
     * @param columns the columns of the ndarray
     * @param order Fortran 'f' or C/C++ 'c' ordering.
     * @return the created ndarray
     */
    public static INDArray create(int columns, char order) {
        return INSTANCE.create(new long[] {columns}, Nd4j.getStrides(new long[] {columns}, order), 0, order);
    }

    /**
     * Create a 1D float array in soecified order initialized with zero.
     * @param columns number of elements.
     * @param order Fortran 'f' or C/C++ 'c' ordering.
     * @return the created ndarray.
     */
    public static INDArray zeros(int columns, char order) {
        return Nd4j.create(columns, order);
    }

    /**
     * Create an array of the specified type and shape initialized with values from a java 1d array.
     * @param data java array used for initialisation. Must have at least the number of elements required.
     * @param shape desired shape of new array.
     * @param type Datatype of the new array. Does not need to match int. data will be converted.
     * @return the created ndarray.
     */
    public static INDArray create(int[] data, long[] shape, DataType type) {
        checkShapeValues(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape), type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(int[], long[], DataType)}
     */
    public static INDArray create(long[] data, long[] shape, DataType type) {
        checkShapeValues(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape), type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(int[], long[], DataType)}
     */
    public static INDArray create(double[] data, long[] shape, DataType type) {
        checkShapeValues(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape), type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(int[], long[], DataType)}
     */
    public static INDArray create(float[] data, long[] shape, DataType type) {
        checkShapeValues(data.length, shape);
        return  INSTANCE.create(data, shape, Nd4j.getStrides(shape), type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(int[], long[], DataType)}
     */
    public static INDArray create(short[] data, long[] shape, DataType type) {
        checkShapeValues(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape), type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(int[], long[], DataType)}
     */
    public static INDArray create(byte[] data, long[] shape, DataType type) {
        checkShapeValues(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape), type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(int[], long[], DataType)}
     */
    public static INDArray create(boolean[] data, long[] shape, DataType type) {
        checkShapeValues(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape), type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    ////////////////////////////////////////////////

    /**
     * Create an array of the specified type, shape and stride initialized with values from a java 1d array.
     * @param data java array used for initialisation. Must have at least the number of elements required.
     * @param shape desired shape of new array.
     * @param strides stride, separation of elements in each dimension.
     * @param order Fortran 'f' or C/C++ 'c' ordering.
     * @param type Datatype of the new array. Does not need to match int. data will be converted.
     * @return the created ndarray.
     */
    public static INDArray create(int[] data, long[] shape, long[]strides, char order, DataType type) {
        return INSTANCE.create(data, shape, strides, order, type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }


    /**
     * See {@link #create(int[], long[], long[], char, DataType)}
     */
    public static INDArray create(double[] data, long[] shape, long[]strides, char order, DataType type) {
        return INSTANCE.create(data, shape, strides, order, type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }




    /**
     * See {@link #create(int[], long[], long[], char, DataType)}
     */
    public static INDArray create(float[] data, long[] shape, long[]strides, char order, DataType type) {
        return INSTANCE.create(data, shape, strides, order, type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(int[], long[], long[], char, DataType)}
     */
    public static INDArray create(short[] data, long[] shape, long[]strides, char order, DataType type) {
        return INSTANCE.create(data, shape, strides, order, type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(int[], long[], long[], char, DataType)}
     */
    public static INDArray create(byte[] data, long[] shape, long[]strides, char order, DataType type) {
        return INSTANCE.create(data, shape, strides, order, type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(int[], long[], long[], char, DataType)}
     */
    public static INDArray create(boolean[] data, long[] shape, long[]strides, char order, DataType type) {
        return INSTANCE.create(data, shape, strides, order, type, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * This method creates "empty" INDArray with datatype determined by {@link #dataType()}
     *
     * @return Empty INDArray
     */
    public static INDArray empty() {
        return empty(Nd4j.dataType());
    }


    /**
     * This method creates "empty" INDArray of the specified datatype
     *
     * @return Empty INDArray
     */
    public static INDArray emptyWithShape(long[] shape,DataType type) {
        // A rank-0 empty is the per-type empty array: a descriptor of rank 0 builds a
        // one-element buffer, and the shape-info providers drop the empty flag at rank 0.
        if (shape == null || shape.length == 0) {
            return empty(type);
        }
        LongShapeDescriptor longShapeDescriptor = LongShapeDescriptor.fromShape(shape,new long[shape.length],0 ,'c',type,true);
        return INSTANCE.create(longShapeDescriptor);
    }

    /**
     * This method creates "empty" INDArray of the specified datatype
     *
     * @return Empty INDArray
     */
    public static INDArray empty(DataType type) {
        if(EMPTY_ARRAYS[type.ordinal()] == null) {
            try(MemoryWorkspace ignored = Nd4j.getMemoryManager().scopeOutOfWorkspaces()) {
                val ret = INSTANCE.empty(type);
                if (ret.shapeInfoDataBuffer() != null) {
                    ret.shapeInfoDataBuffer().setConstant(true);
                }
                // Mark the array as not closeable since it's a cached singleton
                ret.setCloseable(false);
                EMPTY_ARRAYS[type.ordinal()] = ret;
            }
        }

        return EMPTY_ARRAYS[type.ordinal()];
    }

    /**
     * Create an ndrray with the specified shape
     *
     * @param data  the data to use with tne ndarray
     * @param shape the shape of the array
     * @return the created ndarray
     */
    public static INDArray create(float[] data, int[] shape) {
        if (shape.length == 0   || ArrayUtil.prod(shape) == 0 && data.length == 1) {
            return scalar(data[0]);
        }

        if (shape.length == 1) {
            if (shape[0] != data.length)
                throw new ND4JIllegalStateException("Shape of the new array doesn't match data length");
        }
        checkShapeValues(data.length, LongUtils.toLongs(shape));
        return INSTANCE.create(data, shape);
    }

    /**
     * See {@link #create(float[], int[])}
     */
    public static INDArray create(float[] data, long... shape) {
        if (shape.length == 0 && data.length == 1) {
            return scalar(data[0]);
        }
        commonCheckCreate(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape, Nd4j.order()), DataType.FLOAT, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(float[], int[])}
     */
    public static INDArray create(double[] data, long... shape) {
        if (shape.length == 0 && data.length == 1) {
            return scalar(data[0]);
        }
        commonCheckCreate(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape, Nd4j.order()), DataType.DOUBLE, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create an array of the specified shape initialized with values from a java 1d array.
     *
     * @param data  the data to use with tne ndarray
     * @param shape the shape of the array
     * @return the created ndarray
     */
    public static INDArray create(double[] data, int[] shape) {
        commonCheckCreate(data.length, LongUtils.toLongs(shape));
        val lshape = ArrayUtil.toLongArray(shape);
        return INSTANCE.create(data, lshape, Nd4j.getStrides(lshape, Nd4j.order()), DataType.DOUBLE, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create an array.
     * Use specified shape and ordering initialized with values from a java 1d array starting at offset.
     *
     * @param data java array used for initialisation. Must have at least the number of elements required.
     * @param shape  desired shape of new array.
     * @param offset the offset of data array used for initialisation.
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created ndarray.
     */
    public static INDArray create(double[] data, int[] shape, long offset, char ordering) {
        commonCheckCreate(data.length, LongUtils.toLongs(shape));
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape, ordering), offset, ordering);
    }

    private static void  commonCheckCreate( int dataLength, long[] shape){
        if (shape.length== 1) {
            if (shape[0] != dataLength)
                throw new ND4JIllegalStateException("Shape of the new array " + Arrays.toString(shape)
                        + " doesn't match data length: " + dataLength);
        }

        checkShapeValues(dataLength, shape);
    }

    /**
     * See {@link #create(double[], int[], long, char )}
     */
    public static INDArray create(double[] data, long[] shape, long offset, char ordering) {
        commonCheckCreate(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape, ordering), offset, ordering);
    }

    /**
     * Create an array of the specified type, shape and stride initialized with values from a java 1d array using offset.
     *
     * @param data java array used for initialisation. Must have at least the number of elements required.
     * @param shape desired shape of new array.
     * @param stride stride, separation of elements in each dimension.
     * @param offset the offset of data array used for initialisation.
     * @return the instance
     */
    public static INDArray create(float[] data, int[] shape, int[] stride, long offset) {
        commonCheckCreate(data.length, LongUtils.toLongs(shape));
        return INSTANCE.create(data, shape, stride, offset);
    }

    /**
     * Creates an array with the specified shape from a list of arrays.
     *
     * @param list list of arrays.
     * @param shape desired shape of new array. Must match the resulting shape of combining the list.
     * @return the instance
     */
    public static INDArray create(List<INDArray> list, int... shape) {
        checkShapeValues(shape);
        return INSTANCE.create(list, shape);
    }

    /**
     * See {@link #create(List, int[])}
     */
    public static INDArray create(List<INDArray> list, long... shape) {
        checkShapeValues(shape);
        return INSTANCE.create(list, shape);
    }

    /**
     * Creates an ndarray with the specified shape
     *
     * @param rows    the rows of the ndarray
     * @param columns the columns of the ndarray
     * @param stride  the stride for the ndarray
     * @param offset  the offset of the ndarray
     * @return the created ndarray.
     */
    public static INDArray create(int rows, int columns, int[] stride, long offset) {
        if (rows < 1 || columns < 1)
            throw new ND4JIllegalStateException("Number of rows and columns should be positive for new INDArray");

        return  INSTANCE.create(rows, columns, stride, offset);
    }

    /**
     * See {@link #create(int , int , int[] , long )}
     */
    public static INDArray zeros(int rows, int columns, int[] stride, long offset) {
        return create(rows, columns, stride, offset);
    }

    /**
     * Creates an ndarray with the specified shape
     *
     * @param shape  the shape of the ndarray
     * @param stride the stride for the ndarray
     * @param offset the offset of the ndarray
     * @return the instance
     */
    public static INDArray create(int[] shape, int[] stride, long offset) {
        checkShapeValues(shape);
        return INSTANCE.create(shape, stride, offset);
    }

    /**
     * See {@link #create(int[] , int[] , long )}
     */
    public static INDArray zeros(int[] shape, int[] stride, long offset) {
        return create(shape, stride, offset);
    }

    /**
     * Creates an ndarray with the specified shape
     *
     * @param rows    the rows of the ndarray
     * @param columns the columns of the ndarray
     * @param stride  the stride for the ndarray
     * @return the instance
     */
    public static INDArray create(int rows, int columns, int[] stride) {
        return create(rows, columns, stride, order());
    }

    /**
     * See {@link #create(int, int, int[], char)}
     */
    public static INDArray zeros(int rows, int columns, int[] stride) {
        return create(rows, columns, stride, order());
    }

    /**
     * Creates an ndarray with the specified shape
     *
     * @param shape  the shape of the ndarray
     * @param stride the stride for the ndarray
     * @return the instance
     */
    public static INDArray create(int[] shape, int[] stride) {
        return create(shape, stride, order());
    }

    /**
     * See {@link #create(int[], int[])}
     */
    public static INDArray create(long[] shape, long[] stride) {
        return create(shape, stride, order());
    }


    /**
     * See {@link #create(int[], int[])}
     */
    public static INDArray zeros(int[] shape, int[] stride) {
        return create(shape, stride);
    }


    /**
     * Creates an ndarray with the specified shape
     *
     * @param shape the shape of the array
     * @return the instance
     */
    public static INDArray create(int... shape) {
        return create(shape, order());
    }


    /**
     * Creates an ndarray with the specified shape
     *
     * @param shape the shape of the array
     * @return the instance
     */
    public static INDArray create(long... shape) {
        return create(shape, order());
    }

    /**
     * Create an array with specified shape and datatype.
     *
     * @param type Datatype of the new array.
     * @param shape  desired shape of new array.
     * @return the created ndarray.
     */
    public static INDArray create(DataType type, long... shape) {
        return create(type, shape, order());
    }

    /**
     * Create an array based on the data buffer with given shape, stride and offset.
     *
     * @param data data buffer used for initialisation. . Must have at least the number of elements required.
     * @param shape desired shape of new array.
     * @param strides stride, separation of elements in each dimension.
     * @param offset the offset of data array used for initialisation.
     * @return the created ndarray.
     */
    public static INDArray create(DataBuffer data, int[] shape, int[] strides, long offset) {
        checkShapeValues(shape);
        return  INSTANCE.create(data, shape, strides, offset);
    }

    /**
     * See {@link #create(DataBuffer, int[], int[], long)}
     */
    public static INDArray create(DataBuffer data, long[] shape, long[] strides, long offset) {
        checkShapeValues(shape);
        return  INSTANCE.create(data, shape, strides, offset);
    }

    /**
     * See {@link #create(DataBuffer, int[], int[], long)}. Uses default strides based on shape.
     */
    public static INDArray create(DataBuffer data, int[] shape, long offset) {
        checkShapeValues(shape);
        return  INSTANCE.create(data, shape, getStrides(shape), offset);
    }

    /**
     * See {@link #create(DataBuffer data, long[], long[], long, long, char )}
     */
    public static INDArray create(DataBuffer data, int[] newShape, int[] newStride, long offset, char ordering) {
        checkShapeValues(newShape);
        return INSTANCE.create(data, newShape, newStride, offset, ordering);
    }


    /**
     * See {@link #create(DataBuffer data, long[], long[], long, long, char )}
     */
    public static INDArray create(DataBuffer data, long[] newShape, long[] newStride, long offset, char ordering,long ews,boolean isView) {
        checkShapeValues(newShape);
        return INSTANCE.create(data, newShape, newStride, offset,ews, ordering,isView);
    }

    /**
     * See {@link #create(DataBuffer data, long[], long[], long, long, char )}
     */
    public static INDArray create(DataBuffer data, long[] newShape, long[] newStride, long offset, char ordering,boolean isView) {
        checkShapeValues(newShape);
        return INSTANCE.create(data,newShape,newStride,offset,-1,ordering,isView);
    }

    /**
     * See {@link #create(DataBuffer data, long[], long[], long, long, char )}
     */
    public static INDArray create(DataBuffer data, long[] newShape, long[] newStride, long offset, char ordering) {
        checkShapeValues(newShape);
        return INSTANCE.create(data, newShape, newStride, offset, ordering);
    }

    /**
     * Create an array based on the data buffer with given shape, stride and offset.
     *
     * @param data data buffer used for initialisation. . Must have at least the number of elements required.
     * @param newShape desired shape of new array.
     * @param newStride stride, separation of elements in each dimension.
     * @param offset the offset of data array used for initialisation.
     * @param ews element wise stride.
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created ndarray.
     */
    public static INDArray create(DataBuffer data, long[] newShape, long[] newStride, long offset, long ews, char ordering) {
        checkShapeValues(newShape);
        return INSTANCE.create(data, newShape, newStride, offset, ews, ordering);
    }

    /**
     * Create an array based on the data buffer with given shape, stride, offset and data type.
     *
     * @param data data buffer used for initialisation. . Must have at least the number of elements required.
     * @param newShape desired shape of new array.
     * @param newStride stride, separation of elements in each dimension.
     * @param offset the offset of data array used for initialisation.
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @param dataType data type.
     * @return the created ndarray.
     */
    public static INDArray create(DataBuffer data, long[] newShape, long[] newStride, long offset, char ordering, DataType dataType) {
        checkShapeValues(newShape);
        return INSTANCE.create(data, newShape, newStride, offset, ordering, dataType);
    }

    // This method gets it own javadoc and not a @see because it is used  often.
    /**
     * Create an array based on the data buffer with given shape.
     *
     * @param data data data buffer used for initialisation. . Must have at least the number of elements required.
     * @param shape desired shape of new array.
     * @return the created ndarray.
     */
    public static INDArray create(DataBuffer data, int... shape) {
        checkShapeValues(shape);
        return INSTANCE.create(data, shape);
    }

    /**
     * See {@link #create(DataBuffer, int[])}
     */
    public static INDArray create(DataBuffer data, long... shape) {
        checkShapeValues(shape);
        return INSTANCE.create(data, shape);
    }

    // This method gets it own javadoc and not a @see because it is used  often.
    /**
     * Create an array based on the data buffer.
     *
     * @param buffer data data buffer used for initialisation.
     * @return the created ndarray.
     */
    public static INDArray create(DataBuffer buffer) {
        return INSTANCE.create(buffer);
    }

    /**
     * Create an array based on the data buffer.
     *
     * @param buffer data data buffer used for initialisation.
     * @return the created ndarray.
     */
    public static INDArray createFromDescriptor(DataBuffer buffer) {
        return INSTANCE.createFromDescriptor(buffer);
    }


    /**
     * Create an array of given shape and data type.
     * @param shape desired shape of new array.
     * @param dataType data type.
     * @return  the created ndarray.
     */
    public static INDArray create(int[] shape, DataType dataType) {
        checkShapeValues(shape);
        return INSTANCE.create(shape, dataType, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * @see #create(int[], DataType)
     */
    public static INDArray zeros(int[] shape, DataType dataType) {
        return create(shape, dataType);
    }

    // This method gets it own javadoc and not a @see because it is used  often.
    /**
     * Create an array withgiven shape and ordering based on a java double array.
     * @param data java array used for initialisation. Must have at least the number of elements required.
     * @param shape desired shape of new array.
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created ndarray.
     */
    public static INDArray create(double[] data, int[] shape, char ordering) {
        commonCheckCreate(data.length, LongUtils.toLongs(shape));
        val lshape = ArrayUtil.toLongArray(shape);
        return INSTANCE.create(data, lshape, Nd4j.getStrides(lshape, ordering), ordering, DataType.DOUBLE, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * See {@link #create(double[], int[], char)}
     */
    public static INDArray create(float[] data, int[] shape, char ordering) {
        commonCheckCreate(data.length, LongUtils.toLongs(shape));
        return INSTANCE.create(data, shape, ordering);
    }

    /**
     * See {@link  #create(double[], int[], char)}
     */
    public static INDArray create(float[] data, long[] shape, char ordering) {
        checkShapeValues(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape, ordering), ordering, DataType.FLOAT);
    }

    /**
     * See {@link #create(double[], int[], char)}
     */
    public static INDArray create(double[] data, long[] shape, char ordering) {
        checkShapeValues(data.length, shape);
        return INSTANCE.create(data, shape, Nd4j.getStrides(shape, ordering), ordering, DataType.DOUBLE, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Creates an ndarray with the specified shape
     *
     * @param shape  the shape of the ndarray
     * @param stride the stride for the ndarray
     * @param offset the offset of the ndarray
     * @return the instance
     */
    public static INDArray create(long[] shape, long[] stride, long offset, char ordering) {
        checkShapeValues(shape);
        return INSTANCE.create(shape, stride, offset, ordering);
    }

    /**
     * Create a 2D array with given rows, columns, stride and ordering.
     * @param rows number of rows.
     * @param columns number of columns
     * @param stride stride, separation of elements in each dimension.
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created array.
     */
    public static INDArray create(int rows, int columns, int[] stride, char ordering) {
        int[] shape = new int[]{rows, columns};
        checkShapeValues(shape);
        return INSTANCE.create(shape, stride, 0, ordering);
    }

    /**
     * Creates an ndarray with the specified shape
     *
     * @param shape  the shape of the ndarray
     * @param stride the stride for the ndarray
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the instance
     */
    public static INDArray create(int[] shape, int[] stride, char ordering) {
        checkShapeValues(shape);
        return INSTANCE.create(shape, stride, 0, ordering);
    }

    /**
     * See {@link #create(int[], int[], char)}
     */
    public static INDArray create(long[] shape, long[] stride, char ordering) {
        checkShapeValues(shape);
        return INSTANCE.create(shape, stride, 0, ordering);
    }

    /**
     * Creates an ndarray with the specified shape
     *
     * @param rows    the rows of the ndarray
     * @param columns the columns of the ndarray
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the instance
     */
    public static INDArray create(long rows, long columns, char ordering) {
        return create(new long[] {rows, columns}, ordering);
    }

    /**
     * Create a 2D array initialized with zeros.
     *
     * @param rows    the rows of the ndarray
     * @param columns the columns of the ndarray
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the instance
     */
    public static INDArray zeros(int rows, int columns, char ordering) {
        return create(new int[] {rows, columns}, ordering);
    }

    /**
     * Creates an ndarray with the specified shape
     *
     * @param shape the shape of the array
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the instance
     */
    public static INDArray create(@NonNull int[] shape, char ordering) {
        return INSTANCE.create(shape, ordering);
    }

    // used  often.
    /**
     * Create an array with given shape and ordering.
     *
     * @param shape the shape of the array
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created array.
     */
    public static INDArray create(@NonNull long[] shape, char ordering) {
        //ensure shapes that wind up being scalar end up with the right shape
        checkShapeValues(shape);
        return INSTANCE.create(shape, ordering);
    }


    /**
     * Create an array with given shape, stride  and ordering.
     *
     * @param dataType data type.
     * @param shape the shape of the array
     * @param strides stride, separation of elements in each dimension.
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created array.
     */
    public static INDArray createUninitialized(DataType dataType, @NonNull long[] shape, long[] strides, char ordering) {
        checkShapeValues(shape);
        return INSTANCE.createUninitialized(dataType, shape, strides, ordering, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Create an array with given shape, stride  and ordering.
     *
     * @param dataType data type.
     * @param shape the shape of the array
     * @param strides stride, separation of elements in each dimension.
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created array.
     */
    public static INDArray create(DataType dataType, @NonNull long[] shape, long[] strides, char ordering) {
        checkShapeValues(shape);
        return INSTANCE.create(dataType, shape, strides, ordering, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    // used often.
    /**
     * Create an array with given data type shape and ordering.
     *
     * @param dataType data type.
     * @param shape the shape of the array
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created array.
     */
    public static INDArray create(@NonNull DataType dataType, @NonNull long[] shape, char ordering) {
        //ensure shapes that wind up being scalar end up with the right shape
        checkShapeValues(shape);
        if(shape.length == 0) {
            return scalar(dataType, 0.0);
        }
        // Check if any dimension is 0 - if so, the array is empty
        boolean isEmpty = false;
        for (long dim : shape) {
            if (dim == 0) {
                isEmpty = true;
                break;
            }
        }
        LongShapeDescriptor descriptor = LongShapeDescriptor.fromShape(shape, Nd4j.getStrides(shape, ordering), 0, ordering, dataType, isEmpty);
        return INSTANCE.create(descriptor);
    }

    /**
     * Throws exception on negative shape values.
     * @param shape to check
     */
    public static void checkShapeValues(long... shape) {
        if(shape == null)
            return;
        for (long e: shape) {
            if (e < 0)
                throw new ND4JIllegalStateException("Invalid shape: Requested INDArray shape " + Arrays.toString(shape)
                        + " contains dimension size values < 0 (all dimensions must be 0 or more)");
        }
    }

    // made private as it is only used for internal checks.
    private static void checkShapeValues(int... shape) {
        checkShapeValues(LongUtils.toLongs(shape));
    }

    private static void checkShapeValues(int length, long... shape) {
        checkShapeValues(shape);
        if (ArrayUtil.prodLong(shape) != length && !(length == 1 && shape.length == 0))
            throw new ND4JIllegalStateException("Shape of the new array " + Arrays.toString(shape)
                    + " doesn't match data length: " + length + " - prod(shape) must equal the number of values provided");
    }


    /**
     * Creates an *uninitialized* array with the specified shape and ordering.<br>
     * <b>NOTE</b>: The underlying memory (DataBuffer) will not be initialized. Don't use this unless you know what you are doing.
     *
     * @param shape the shape of the array
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the instance
     */
    public static INDArray createUninitialized(int[] shape, char ordering) {
        checkShapeValues(shape);
        return INSTANCE.createUninitialized(shape, ordering);
    }

    public static INDArray createUninitialized(DataType type, long... shape) {
        return createUninitialized(type, shape, Nd4j.order());
    }

    /**
     * Creates an *uninitialized* array with the specified data type, shape and ordering.
     *
     * @param type data type
     * @param shape the shape of the array
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created array.
     */
    public static INDArray createUninitialized(DataType type, long[] shape, char ordering) {
        checkShapeValues(shape);
        return INSTANCE.createUninitialized(type, shape, ordering, Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Creates an *uninitialized* array with the specified shape and ordering.
     *
     * @param shape the shape of the array
     * @param ordering Fortran 'f' or C/C++ 'c' ordering.
     * @return the created array.
     */
    public static INDArray createUninitialized(long[] shape, char ordering) {
        checkShapeValues(shape);
        return INSTANCE.createUninitialized(shape, ordering);
    }

    /**
     * See {@link #createUninitialized(long[])}
     */
    public static INDArray createUninitialized(int... shape) {
        checkShapeValues(shape);
        //ensure shapes that wind up being scalar end up with the right shape
        return createUninitialized(shape, Nd4j.order());
    }

    /**
     * Creates an *uninitialized* ndarray with the specified shape and default ordering.<br>
     * <b>NOTE</b>: The underlying memory (DataBuffer) will not be initialized. Don't use this unless you know what you are doing.
     *
     * @param shape the shape of the array
     * @return the instance
     */
    public static INDArray createUninitialized(long... shape) {
        checkShapeValues(shape);
        //ensure shapes that wind up being scalar end up with the write shape
        return createUninitialized(shape, Nd4j.order());
    }

    /**
     * This method creates an *uninitialized* ndarray of specified length and default ordering.
     *
     * PLEASE NOTE: Do not use this method unless you're 100% sure why you use it.
     *
     * @param length length of array to create
     * @return the created INDArray
     */
    public static INDArray createUninitialized(long length) {
        long[] shape = new long[] {length};
        return INSTANCE.createUninitialized(shape, order());
    }

    /**
     * Create an uninitialized ndArray. Detached from workspace.
     * @param dataType data type. Exceptions will be thrown for UTF8, COMPRESSED and UNKNOWN data types.
     * @param ordering  Fortran 'f' or C/C++ 'c' ordering.
     * @param shape the shape of the array.
     * @return the created detached array.
     */
    @SuppressWarnings("WeakerAccess") // For now. If part of public API it will need testing.
    public static INDArray createUninitializedDetached(DataType dataType, char ordering, long... shape) {
        logAllocationIfNeeded(dataType,ArrayUtil.prod(shape) * dataType.width());
        return INSTANCE.createUninitializedDetached(dataType, ordering, shape);
    }

    /**
     * See {@link #createUninitializedDetached(DataType, char, long...)} with default ordering.
     */
    public static INDArray createUninitializedDetached(DataType dataType, long... shape) {
        return createUninitializedDetached(dataType, order(), shape);
    }


    ////////////////////// OTHER ///////////////////////////////


    /**
     * Creates an array with the specified data tyoe and shape initialized with zero.
     *
     * @param dataType data type.
     * @param shape the shape of the array
     * @return the created array.
     */
    public static INDArray zeros(DataType dataType, @NonNull long... shape) {
        return INSTANCE.create(dataType, shape, Nd4j.order(), Nd4j.getMemoryManager().getCurrentWorkspace());
    }

    /**
     * Creates an ndarray with the specified value
     * as the  only value in the ndarray.
     * Some people may know this as np.full
     *
     * @param shape the shape of the array
     * @param value the value to assign
     * @return the created ndarray
     */
    public static INDArray valueArrayOf(int[] shape, double value) {
        if (shape.length == 0 || ArrayUtil.prod(shape) == 0)
            return INSTANCE.scalar(value);

        checkShapeValues(shape);
        return INSTANCE.valueArrayOf(shape, value);
    }

    /**
     * Creates an ndarray with the specified value as the only value in the FLOAT32 datatype NDArray.
     * Equivalent to Numpy's np.full
     *
     * @param shape the shape of the array
     * @param value the value to assign
     * @return the created ndarray
     */
    public static INDArray valueArrayOf(long[] shape, float value) {
        return valueArrayOf(shape, (double)value, DataType.FLOAT);
    }

    /**
     * Creates an ndarray with the specified value as the only value in the INTEGER datatype NDArray.
     * Equivalent to Numpy's np.full
     *
     * @param shape the shape of the array
     * @param value the value to assign
     * @return the created ndarray
     */
    public static INDArray valueArrayOf(long[] shape, int value) {
        return valueArrayOf(shape, (double)value, DataType.INT);
    }

    /**
     * See {@link #valueArrayOf(long[], double, DataType)}
     */
    public static INDArray valueArrayOf(long[] shape, double value) {
        checkShapeValues(shape);
        return INSTANCE.valueArrayOf(shape, value);
    }

    /**
     * Creates an ndarray with the specified value
     * as the  only value in the ndarray.
     * Some people may know this as np.full
     *
     * @param shape the shape of the array
     * @param value the value to assign
     * @param type data type
     * @return the created ndarray
     */
    @SuppressWarnings("Duplicates")
    public static INDArray valueArrayOf(long[] shape, double value, DataType type) {;
        checkShapeValues(shape);
        INDArray ret = createUninitialized(type, shape);
        if (ret.length() > 0) {
            ret.assign(value);
        }
        return ret;
    }

    /**
     * See {@link #valueArrayOf(long[], double, DataType)}
     */
    @SuppressWarnings("Duplicates")
    public static INDArray valueArrayOf(long[] shape, long value, DataType type) {
        if (shape.length == 0)
            return scalar(type, value);

        checkShapeValues(shape);

        INDArray ret = createUninitialized(type, shape);
        if (ret.length() > 0) {
            ret.assign(value);
        }
        return ret;
    }

    /**
     * Creates a row vector ndarray with the specified value
     * as the  only value in the ndarray
     *
     * Some people may know this as np.full
     *
     * @param num   number of columns
     * @param value the value to assign
     * @return the created ndarray
     */
    public static INDArray valueArrayOf(long num, double value) {
        return INSTANCE.valueArrayOf(new long[] {num}, value);
    }

    /**
     * Creates a row vector with the specified number of columns
     *
     * Some people may know this as np.full
     *
     * @param rows    the number of rows in the matrix
     * @param columns the columns of the ndarray
     * @param value   the value to assign
     * @return the created ndarray
     */
    public static INDArray valueArrayOf(long rows, long columns, double value) {
        return INSTANCE.valueArrayOf(rows, columns, value);
    }

    /**
     * Empty like
     *
     * @param arr the array to create the ones like
     * @return ones in the shape of the given array
     */
    public static INDArray zerosLike(INDArray arr) {
        return zeros(arr.dataType(), arr.shape());
    }

    /**
     * Ones like
     *
     * @param arr the array to create the ones like
     * @return ones in the shape of the given array
     */
    public static INDArray onesLike(INDArray arr) {
        return ones(arr.dataType(), arr.shape());
    }

    /**
     * Creates an array with the specified datatype and shape, with values all set to 1
     *
     * @param shape Shape fo the array
     * @return the created ndarray
     */
    public static INDArray ones(DataType dataType, @NonNull long... shape) {
        INDArray ret = INSTANCE.createUninitialized(dataType, shape, Nd4j.order(), Nd4j.getMemoryManager().getCurrentWorkspace());
        if (ret.length() > 0) {
            ret.assign(1);
        }
        return ret;
    }

    /**
     * Concatenates two matrices horizontally. Matrices must have identical
     * numbers of rows.
     *
     * @param arrs the first matrix to concat
     */
    public static INDArray hstack(@NonNull INDArray... arrs) {
        return INSTANCE.hstack(arrs);
    }

    /**
     * Concatenates two matrices horizontally. Matrices must have identical
     * numbers of rows.
     *
     * @param arrs the first matrix to concat
     */
    public static INDArray hstack(Collection<INDArray> arrs) {
        INDArray[] arrays = arrs.toArray(new INDArray[0]);
        return  INSTANCE.hstack(arrays);
    }

    /**
     * Concatenates two matrices vertically. Matrices must have identical numbers of columns.<br>
     * Note that for vstack on rank 1 arrays, this is equivalent to {@link Nd4j#pile(INDArray...)}. Example: vstack([3],[3]) -&gt; [2,3]
     *
     * @param arrs Arrays to vstack
     */
    public static INDArray vstack(@NonNull INDArray... arrs) {
        Preconditions.checkState(arrs != null && arrs.length > 0, "No input specified to vstack (null or length 0)");
        //noinspection ConstantConditions
        if(arrs[0].rank() == 1) {
            //Edge case: vstack rank 1 arrays - gives rank 2... vstack([3],[3]) -> [2,3]
            return pile(arrs);
        }
        return  INSTANCE.vstack(arrs);
    }

    /**
     * Concatenates two matrices vertically. Matrices must have identical numbers of columns.<br>
     * Note that for vstack on rank 1 arrays, this is equivalent to {@link Nd4j#pile(INDArray...)}. Example: vstack([3],[3]) -&gt; [2,3]
     *
     * @param arrs Arrays to vstack
     */
    public static INDArray vstack(Collection<INDArray> arrs) {
        INDArray[] arrays = arrs.toArray(new INDArray[0]);
        return vstack(arrays);
    }


    /**
     * Reshapes an ndarray to remove leading 1s
     * @param toStrip the ndarray to newShapeNoCopy
     * @return the reshaped ndarray
     */
    @SuppressWarnings({"unused"}) // Needs tests if part of public API.
    public static INDArray stripOnes(INDArray toStrip) {
        if (toStrip.isVector())
            return toStrip;
        else {
            long[] shape = Shape.squeeze(toStrip.shape());
            return toStrip.reshape(shape);
        }
    }

    /**
     * This method produces concatenated array, that consist from tensors, fetched from source array, against some dimension and specified indexes
     *
     * @param source source tensor
     * @param sourceDimension dimension of source tensor
     * @param indexes indexes from source array
     * @return result array
     */
    public static INDArray pullRows(INDArray source, int sourceDimension, @NonNull int... indexes) {
        return pullRows(source, sourceDimension, indexes, Nd4j.order());
    }

    /**
     * This method produces concatenated array,
     * that consist from tensors,
     * fetched from source array,
     * against some dimension and specified indexes
     *
     * @param source source tensor
     * @param sourceDimension dimension of source tensor
     * @param indexes indexes from source array
     * @return concatenated array
     */
    @SuppressWarnings("Duplicates")
    public static INDArray pullRows(INDArray source, int sourceDimension, int[] indexes, char order) {
        if (sourceDimension >= source.rank())
            throw new IllegalStateException("Source dimension can't be higher the rank of source tensor");

        if (indexes == null || indexes.length == 0)
            throw new IllegalStateException("Indexes shouldn't be empty");

        if (order != 'c' && order != 'f' && order != 'a')
            throw new IllegalStateException("Unknown order being passed in [" + order + "]");

        for (int idx : indexes) {
            if (idx < 0 || idx >= source.shape()[source.rank() - sourceDimension - 1]) {
                throw new IllegalStateException("Index can't be < 0 and >= " + source.shape()[source.rank() - sourceDimension - 1]);
            }
        }

        Preconditions.checkArgument(source.rank() > 1, "pullRows() can't operate on 0D/1D arrays");
        return INSTANCE.pullRows(source, sourceDimension, indexes, order);
    }

    /**
     * This method produces concatenated array, that consist from tensors, fetched from source array, against some
     * dimension and specified indexes.
     * The concatenated arrays are placed in the specified array.
     *
     * @param source source tensor
     * @param destination Destination tensor (result will be placed here)
     * @param sourceDimension dimension of source tensor
     * @param indexes indexes from source array
     * @return Destination array with specified tensors
     */
    @SuppressWarnings("Duplicates")
    public static INDArray pullRows(INDArray source, INDArray destination, int sourceDimension, @NonNull int... indexes) {
        if (sourceDimension >= source.rank())
            throw new IllegalStateException("Source dimension can't be higher the rank of source tensor");

        if (indexes == null || indexes.length == 0)
            throw new IllegalStateException("Indexes shouldn't be empty");

        for (int idx : indexes) {
            if (idx < 0 || idx >= source.shape()[source.rank() - sourceDimension - 1]) {
                throw new IllegalStateException(
                        "Index can't be < 0 and >= " + source.shape()[source.rank() - sourceDimension - 1]);
            }
        }

        Preconditions.checkArgument(source.rank() > 1, "pullRows() can't operate on 0D/1D arrays");

        return INSTANCE.pullRows(source, destination, sourceDimension, indexes);
    }

    /**
     * Stack a set of N SDVariables of rank X into one rank X+1 variable.
     * If inputs have shape [a,b,c] then output has shape:<br>
     * axis = 0: [N,a,b,c]<br>
     * axis = 1: [a,N,b,c]<br>
     * axis = 2: [a,b,N,c]<br>
     * axis = 3: [a,b,c,N]<br>
     *
     * @param axis   Axis to stack on
     * @param values Input variables to stack. Must have the same shape for all inputs
     * @return Output array
     * @see #concat(int, INDArray...)
     */
    @SuppressWarnings("ConstantConditions")
    public static INDArray stack(int axis, @NonNull INDArray... values) {
        Preconditions.checkArgument(values != null && values.length > 0, "No inputs: %s", (Object[]) values);
        Preconditions.checkState(axis >= -(values[0].rank()+1) && axis < values[0].rank()+1, "Invalid axis: must be between " +
                        "%s (inclusive) and %s (exclusive) for rank %s input, got %s", -(values[0].rank()+1), values[0].rank()+1,
                values[0].rank(), axis);

        Stack stack = new Stack(values, null, axis);
        INDArray[] outputArrays = Nd4j.getExecutioner().allocateOutputArrays(stack);
        stack.addOutputArgument(outputArrays);
        Nd4j.getExecutioner().execAndReturn(stack);
        return outputArrays[0];
    }

    /**
     * Concatenate ndarrays along a dimension
     *
     * @param dimension the dimension to concatenate along
     * @param toConcat  the ndarrays to concat
     * @return the merged ndarrays with an output shape of
     * the ndarray shapes save the dimension shape specified
     * which is then the sum of the sizes along that dimension
     */
    public static INDArray concat(int dimension, @NonNull INDArray... toConcat) {
        if(dimension < 0) {
            dimension += toConcat[0].rank();
        }

        INDArray ret =  INSTANCE.concat(dimension, toConcat);
        return ret;
    }

    /**
     * Concatenate ndarrays along a dimension
     *
     * PLEASE NOTE: This method is special for GPU backend, it works on HOST side only.
     *
     * @param dimension dimension
     * @param toConcat arrays to concatenate
     * @return concatenated arrays.
     */
    public static INDArray specialConcat(int dimension, @NonNull INDArray... toConcat) {
        return INSTANCE.specialConcat(dimension, toConcat);
    }

    /**
     * Create an ndarray of zeros
     *
     * @param shape the shape of the array
     * @return an ndarray with ones filled in
     */
    public static INDArray zeros(int[] shape, char order) {
        checkShapeValues(shape);
        return INSTANCE.create(shape, order);
    }

    /**
     * See {@link #zeros(int[] , char)}
     */
    public static INDArray zeros(long[] shape, char order) {
        checkShapeValues(shape);
        return  INSTANCE.create(shape, order);
    }

    /**
     * Create an ndarray of zeros
     *
     * @param shape the shape of the array
     * @return an ndarray with ones filled in
     */
    public static INDArray zeros(@NonNull int... shape) {
        return Nd4j.create(shape);
    }


    /**
     * Create an ndarray of zeros
     *
     * @param shape the shape of the array
     * @return an ndarray with ones filled in
     */
    public static INDArray zeros(@NonNull long... shape) {
        return Nd4j.create(shape);
    }

    /**
     * Create an ndarray of ones
     *
     * @param shape the shape of the array
     * @return an ndarray with ones filled in
     */
    public static INDArray ones(@NonNull int... shape) {
        return INSTANCE.ones(shape);
    }


    /**
     * See {@link #ones(int... shape)}
     */
    public static INDArray ones(@NonNull long... shape) {
        checkShapeValues(shape);
        return INSTANCE.ones(shape);
    }

    /**
     * Create a scalar ndarray with the specified value
     *
     * @param value the value to initialize the scalar with
     * @return the created ndarray
     */
    public static INDArray scalar(Number value) {
        return INSTANCE.scalar(value);
    }

    /**
     * Create a scalar ndarray with the specified value and datatype
     *
     * @param value the value to initialize the scalar with
     * @return the created ndarray
     */
    public static INDArray scalar(DataType dataType, Number value) {
        val ws = Nd4j.getMemoryManager().getCurrentWorkspace();

        switch (dataType) {
            case DOUBLE:
                return INSTANCE.create(new double[] {value.doubleValue()}, new long[] {}, new long[] {}, dataType, ws);
            case FLOAT:
            case BFLOAT16:
            case HALF:
            // Both FP8 formats: the buffer factories encode a float into either through Fp8Encoding.
            case FLOAT8:
            case FLOAT8_E5M2:
                return INSTANCE.create(new float[] {value.floatValue()}, new long[] {}, new long[] {}, dataType, ws);
            case INT:
                return INSTANCE.create(new int[] {value.intValue()}, new long[] {}, new long[] {}, dataType, ws);
            case UINT32:
                // Number#intValue() saturates past Integer.MAX_VALUE instead of wrapping into the
                // unsigned bit pattern a native static_cast<uint32_t>(double) stores -- see
                // unsignedDoubleToBits().
                return INSTANCE.create(new int[] {(int) unsignedDoubleToBits(value.doubleValue(), 32)},
                        new long[] {}, new long[] {}, dataType, ws);
            case LONG:
                return INSTANCE.create(new long[] {value.longValue()}, new long[] {}, new long[] {}, dataType, ws);
            case UINT64:
                // Number#longValue() saturates past Long.MAX_VALUE (e.g. Math.pow(2, 63) ->
                // Long.MAX_VALUE) instead of wrapping into the unsigned bit pattern a native
                // static_cast<uint64_t>(double) stores -- see unsignedDoubleToBits().
                return INSTANCE.create(new long[] {unsignedDoubleToBits(value.doubleValue(), 64)},
                        new long[] {}, new long[] {}, dataType, ws);
            case SHORT:
                return INSTANCE.create(new short[] {value.shortValue()}, new long[] {}, new long[] {}, dataType, ws);
            case UINT16:
                return INSTANCE.create(new short[] {(short) unsignedDoubleToBits(value.doubleValue(), 16)},
                        new long[] {}, new long[] {}, dataType, ws);
            case BYTE:
                return INSTANCE.create(new byte[] {value.byteValue()}, new long[] {}, new long[] {}, dataType, ws);
            case UBYTE:
                // UBYTE's magnitude (0..255) always fits a non-negative short directly, so this
                // never takes unsignedDoubleToBits()'s top-bit branch; routed through it anyway so
                // every unsigned width shares one conversion rather than three plus a documented
                // exception.
                return INSTANCE.create(new short[] {(short) unsignedDoubleToBits(value.doubleValue(), 8)},
                        new long[] {}, new long[] {}, dataType, ws);
            case BOOL:
                return INSTANCE.create(new byte[] {value.byteValue()}, new long[] {}, new long[] {}, dataType, ws);

            default:
                throw new UnsupportedOperationException("Unsupported data type used: " + dataType + " only numerical data types supported for this method.");
        }
    }

    /**
     * Converts a double holding an unsigned integer value known to lie in {@code [0, 2^bits)}
     * into the two's-complement bit pattern a native {@code static_cast<uintN_t>(double)} stores
     * for that value, widened to {@code long} (callers narrow to the storage primitive).
     *
     * <p>{@link Number#longValue()} / {@link Number#intValue()} -- and {@code shortValue()} /
     * {@code byteValue()}, which both route through {@code intValue()} -- implement the
     * double-to-integral narrowing conversion from JLS 5.1.3, which SATURATES to the signed
     * type's max once the rounded value is too large to represent: {@code (long) Math.pow(2, 63)
     * == Long.MAX_VALUE} (0x7FFF...F), not the {@code 0x8000...0} bit pattern libnd4j's C++ side
     * (and every compiled Triton lane) produces for the same double via an unsigned cast. Splitting
     * the range at the sign bit avoids the saturation: below it, the value already fits the signed
     * primitive and the JLS narrowing is exact (no saturation to trigger); at or above it,
     * subtracting the sign bit's magnitude first brings the remainder back under the signed limit
     * (so it also converts exactly), and OR-ing the sign bit's mask back in reproduces the original
     * unsigned bit pattern.
     *
     * @param value the unsigned value, already known (by the caller) to lie in {@code [0, 2^bits)}
     * @param bits  the unsigned integer width: 8, 16, 32, or 64
     */
    private static long unsignedDoubleToBits(double value, int bits) {
        double signBitValue = Math.scalb(1.0, bits - 1); // 2^(bits-1), exact for bits in [1, 64]
        long signBitMask = 1L << (bits - 1);
        if (value < signBitValue) {
            return (long) value;
        }
        return ((long) (value - signBitValue)) + signBitMask;
    }

    /**
     * Create a scalar nd array with the specified value
     *
     * @param value the value of the scalar
     * @return the scalar nd array
     */
    public static INDArray scalar(double value) {
        return scalar(DataType.DOUBLE, value);
    }

    /**
     * Create a scalar NDArray with the specified value and FLOAT datatype
     *
     * @param value the value of the scalar
     * @return the scalar nd array
     */
    public static INDArray scalar(float value) {
        return scalar(DataType.FLOAT, value);
    }

    /**
     * Create a scalar NDArray with the specified value and BOOLEAN datatype
     *
     * @param value the value of the scalar
     * @return the scalar nd array
     */
    public static INDArray scalar(boolean value) {
        val ws = Nd4j.getMemoryManager().getCurrentWorkspace();
        return INSTANCE.create(new boolean[] {value}, new long[] {}, new long[] {}, DataType.BOOL, ws);
    }

    /**
     * Create a scalar NDArray with the specified value and INT datatype
     *
     * @param value the value of the scalar
     * @return the scalar nd array
     */
    public static INDArray scalar(int value) {
        return scalar(DataType.INT, value);
    }

    /**
     * Create a scalar NDArray with the specified value and LONG datatype
     *
     * @param value the value of the scalar
     * @return the scalar nd array
     */
    public static INDArray scalar(long value) {
        return scalar(DataType.LONG, value);
    }

    // =========================================================================
    // CONSTANT SCALAR FACTORY METHODS
    // =========================================================================

    /**
     * Create a constant scalar NDArray with the specified value and datatype.
     * The buffer is marked as constant immediately during allocation, preventing
     * premature deallocation by GC.
     *
     * @param dataType Data type for the scalar
     * @param value The value of the scalar
     * @return A constant scalar INDArray that will never be deallocated by GC
     */
    public static INDArray constantScalar(DataType dataType, Number value) {
        INDArray arr;
        try (MemoryWorkspace ws = getMemoryManager().scopeOutOfWorkspaces()) {
            arr = getDeallocatorService().registerPendingConstant(scalar(dataType, value));
        }
        try {
            // Mark as constant immediately
            if (arr.data() != null) {
                arr.data().setConstant(true);
            }
            if (arr.shapeInfoDataBuffer() != null) {
                arr.shapeInfoDataBuffer().setConstant(true);
            }
            arr.setCloseable(false);
        } finally {
            // Release from pending constants - array is now protected by constant flag
            getDeallocatorService().releasePendingConstant(arr);
        }
        return arr;
    }

    /**
     * Create a constant scalar NDArray with the specified double value.
     * The buffer is marked as constant immediately during allocation.
     *
     * @param value The value of the scalar
     * @return A constant scalar INDArray
     */
    public static INDArray constantScalar(double value) {
        return constantScalar(DataType.DOUBLE, value);
    }

    /**
     * Create a constant scalar NDArray with the specified float value.
     * The buffer is marked as constant immediately during allocation.
     *
     * @param value The value of the scalar
     * @return A constant scalar INDArray
     */
    public static INDArray constantScalar(float value) {
        return constantScalar(DataType.FLOAT, value);
    }

    /**
     * Create a constant scalar NDArray with the specified int value.
     * The buffer is marked as constant immediately during allocation.
     *
     * @param value The value of the scalar
     * @return A constant scalar INDArray
     */
    public static INDArray constantScalar(int value) {
        return constantScalar(DataType.INT, value);
    }

    /**
     * Create a constant scalar NDArray with the specified long value.
     * The buffer is marked as constant immediately during allocation.
     *
     * @param value The value of the scalar
     * @return A constant scalar INDArray
     */
    public static INDArray constantScalar(long value) {
        return constantScalar(DataType.LONG, value);
    }

    /**
     * Create a constant scalar NDArray with the specified boolean value.
     * The buffer is marked as constant immediately during allocation.
     *
     * @param value The value of the scalar
     * @return A constant scalar INDArray
     */
    public static INDArray constantScalar(boolean value) {
        return constantScalar(DataType.BOOL, value ? 1 : 0);
    }

    /**
     * Get the strides for the given order and shape
     *
     * @param shape the shape of the array
     * @param order the order to getScalar the strides for
     * @return the strides for the given shape and order
     */
    public static int[] getStrides(int[] shape, char order) {
        if (order == NDArrayFactory.FORTRAN)
            return ArrayUtil.calcStridesFortran(shape);
        return ArrayUtil.calcStrides(shape);
    }

    public static long[] getStrides(long[] shape, char order) {
        boolean hasZero = false;
        for(int i = 0; i < shape.length; i++) {
            if(shape[i] == 0) {
                hasZero = true;
            }

        }

        if(hasZero) {
            return new long[shape.length];
        }

        if (order == NDArrayFactory.FORTRAN)
            return ArrayUtil.calcStridesFortran(shape);
        return ArrayUtil.calcStrides(shape);
    }

    /**
     * Get the strides based on the shape
     * and NDArrays.order()
     *
     * @param shape the shape of the array
     * @return the strides for the given shape
     * and order specified by NDArrays.order()
     */
    public static int[] getStrides(@NonNull int... shape) {
        return getStrides(shape, Nd4j.order());
    }

    /**
     * Get the strides based on the shape
     * and NDArrays.order()
     *
     * @param shape the shape of the array
     * @return the strides for the given shape
     * and order specified by NDArrays.order()
     */
    public static long[] getStrides(@NonNull long... shape) {
        return getStrides(shape, Nd4j.order());
    }

    /**
     * An alias for repmat
     *
     * @param tile   the ndarray to tile
     * @param repeat the shape to repeat
     * @return the tiled ndarray
     */
    public static INDArray tile(INDArray tile, @NonNull int... repeat) {
        return Nd4j.exec(new Tile(new INDArray[]{tile}, new INDArray[]{}, repeat))[0];
    }




    /**
     * Initializes nd4j
     */
    private  void initContext() {
        try {
            defaultFloatingPointDataType = new AtomicReference<>();
            defaultFloatingPointDataType.set(DataType.FLOAT);
            Nd4jBackend backend = Nd4jBackend.load();
            if (backend == null) {
                throw new IllegalStateException("ND4J backend discovery returned no backend");
            }
            initWithBackend(backend);
            if (Nd4j.backend == null) {
                throw new IllegalStateException(
                        "ND4J backend initialization completed without an active backend");
            }

            // Auto-initialize multi-backend support
            // This detects all available backends/devices and configures routing
            BackendManager.getInstance().autoInitialize();
        } catch (NoAvailableBackendException e) {
            throw new RuntimeException(e);
        }
    }

    /**
     * Initialize with the specific backend
     * @param backend the backend to initialize with
     */
    @SuppressWarnings({"unchecked", "Duplicates"})
    public void initWithBackend(Nd4jBackend backend) {
        VersionCheck.checkVersions();
        try {
            if (System.getProperties().getProperty("backends") != null
                    && !System.getProperties().getProperty("backends").contains(backend.getClass().getName())) {
                return;
            }

            if (!isSupportedPlatform()) {
                showAttractiveMessage(getMessageForUnsupportedPlatform());
                return;
            }

            if(Nd4j.backend != null) {
                return;
            }

            Nd4j.backend = backend;
            updateNd4jContext();
            props = Nd4jContext.getInstance().getConf();
            PropertyParser pp = new PropertyParser(props);

            log.debug("=== ND4J Property Loading Debug Information ===");
            log.debug("Total properties loaded: {}", props.size());

            // Debug DTYPE configuration
            String otherDtype = pp.toString(ND4JSystemProperties.DTYPE);
            log.debug("DTYPE property: {} = {}", ND4JSystemProperties.DTYPE, otherDtype);

            dtype = otherDtype.equalsIgnoreCase("float") ? DataType.FLOAT
                    : otherDtype.equalsIgnoreCase("half") ? DataType.HALF : DataType.DOUBLE;
            log.debug("Resolved DataType: {}", dtype);

            if (dtype == DataType.HALF && backend.getClass().getName().equals("CpuBackend")) {
                showAttractiveMessage(getMessageForNativeHalfPrecision());
            }

            if (Nd4j.dataType() != dtype) {
                DataTypeUtil.setDTypeForContext(dtype);
            }

            compressDebug = pp.toBoolean(COMPRESSION_DEBUG);
            log.debug("Compression debug: {} = {}", COMPRESSION_DEBUG, compressDebug);

            char ORDER = pp.toChar(ORDER_KEY, NDArrayFactory.C);
            log.debug("Array order: {} = {}", ORDER_KEY, ORDER);

            // Debug Affinity Manager
            String affinityManagerName = pp.toString(AFFINITY_MANAGER);
            log.debug("Affinity Manager property: {} = {}", AFFINITY_MANAGER, affinityManagerName);
            Class<? extends BasicAffinityManager> affinityManagerClazz = ND4JClassLoading
                    .loadClassByName(affinityManagerName);
            log.debug("Affinity Manager class loaded: {}", affinityManagerClazz != null ? affinityManagerClazz.getName() : "null");
            if(affinityManagerClazz != null) {
                affinityManager = affinityManagerClazz.newInstance();
                log.debug("Affinity Manager instance created: {}", affinityManager.getClass().getName());
            }

            // Debug NDArray Factory
            String ndArrayFactoryName = pp.toString(NDARRAY_FACTORY_CLASS);
            log.debug("NDArray Factory property: {} = {}", NDARRAY_FACTORY_CLASS, ndArrayFactoryName);
            Class<? extends NDArrayFactory> ndArrayFactoryClazz = ND4JClassLoading
                    .loadClassByName(ndArrayFactoryName);
            log.debug("NDArray Factory class loaded: {}", ndArrayFactoryClazz != null ? ndArrayFactoryClazz.getName() : "null");

            // Debug Convolution Instance
            String convolutionInstanceName = pp.toString(CONVOLUTION_OPS, DefaultConvolutionInstance.class.getName());
            log.debug("Convolution Instance property: {} = {}", CONVOLUTION_OPS, convolutionInstanceName);
            log.debug("Convolution Instance default fallback: {}", DefaultConvolutionInstance.class.getName());
            Class<? extends ConvolutionInstance> convolutionInstanceClazz = ND4JClassLoading
                    .loadClassByName(convolutionInstanceName);
            log.debug("Convolution Instance class loaded: {}", convolutionInstanceClazz != null ? convolutionInstanceClazz.getName() : "null");

            // Debug Data Buffer Factory
            String defaultName = pp.toString(DATA_BUFFER_OPS, "org.nd4j.linalg.cpu.nativecpu.buffer.DefaultDataBufferFactory");
            log.debug("Data Buffer Factory property: {} = {}", DATA_BUFFER_OPS, defaultName);
            Class<? extends DataBufferFactory> dataBufferFactoryClazz = ND4JClassLoading
                    .loadClassByName(defaultName);
            log.debug("Data Buffer Factory class loaded: {}", dataBufferFactoryClazz != null ? dataBufferFactoryClazz.getName() : "null");

            // Debug Shape Info Provider
            String shapeInfoProviderName = pp.toString(SHAPEINFO_PROVIDER);
            log.debug("Shape Info Provider property: {} = {}", SHAPEINFO_PROVIDER, shapeInfoProviderName);
            Class<? extends BaseShapeInfoProvider> shapeInfoProviderClazz = ND4JClassLoading
                    .loadClassByName(shapeInfoProviderName);
            log.debug("Shape Info Provider class loaded: {}", shapeInfoProviderClazz != null ? shapeInfoProviderClazz.getName() : "null");

            // Debug Constant Provider
            String constantProviderName = pp.toString(CONSTANT_PROVIDER);
            log.debug("Constant Provider property: {} = {}", CONSTANT_PROVIDER, constantProviderName);
            Class<? extends BasicConstantHandler> constantProviderClazz = ND4JClassLoading
                    .loadClassByName(constantProviderName);
            log.debug("Constant Provider class loaded: {}", constantProviderClazz != null ? constantProviderClazz.getName() : "null");

            // Debug Memory Manager
            String memoryManagerName = pp.toString(MEMORY_MANAGER);
            log.debug("Memory Manager property: {} = {}", MEMORY_MANAGER, memoryManagerName);
            Class<? extends BasicMemoryManager> memoryManagerClazz = ND4JClassLoading
                    .loadClassByName(memoryManagerName);
            log.debug("Memory Manager class loaded: {}", memoryManagerClazz != null ? memoryManagerClazz.getName() : "null");

            allowsOrder = backend.allowsOrder();
            log.debug("Backend allows order: {}", allowsOrder);

            // Debug Random Provider
            String rand = pp.toString(RANDOM_PROVIDER, DefaultRandom.class.getName());
            log.debug("Random Provider property: {} = {}", RANDOM_PROVIDER, rand);
            log.debug("Random Provider default fallback: {}", DefaultRandom.class.getName());
            Class<? extends org.nd4j.linalg.api.rng.Random> randomClazz = ND4JClassLoading.loadClassByName(rand);
            log.debug("Random Provider class loaded: {}", randomClazz != null ? randomClazz.getName() : "null");
            randomFactory = new RandomFactory(randomClazz);

            // Debug Device ID Provider
            String deviceIDProviderName = pp.toString(DEVICE_ID_PROVDER_KEY);
            log.debug("Device ID Provider property: {} = {}", DEVICE_ID_PROVDER_KEY, deviceIDProviderName);
            Class<? extends DeviceIDProvider> deviceIDProviderClass = ND4JClassLoading
                    .loadClassByName(deviceIDProviderName);
            log.debug("Device ID Provider class loaded: {}", deviceIDProviderClass != null ? deviceIDProviderClass.getName() : "null");
            if(deviceIDProviderClass != null) {
                DEVICE_ID_PROVIDER = deviceIDProviderClass.newInstance();
                log.debug("Device ID Provider instance created: {}", DEVICE_ID_PROVIDER.getClass().getName());
            }

            // Debug Workspace Manager
            String workspaceManagerName = pp.toString(WORKSPACE_MANAGER);
            log.debug("Workspace Manager property: {} = {}", WORKSPACE_MANAGER, workspaceManagerName);
            Class<? extends MemoryWorkspaceManager> workspaceManagerClazz = ND4JClassLoading
                    .loadClassByName(workspaceManagerName);
            log.debug("Workspace Manager class loaded: {}", workspaceManagerClazz != null ? workspaceManagerClazz.getName() : "null");

            // Debug BLAS Wrapper
            String blasWrapperName = pp.toString(BLAS_OPS);
            log.debug("BLAS Wrapper property: {} = {}", BLAS_OPS, blasWrapperName);
            Class<? extends BlasWrapper> blasWrapperClazz = ND4JClassLoading.loadClassByName(blasWrapperName);
            log.debug("BLAS Wrapper class loaded: {}", blasWrapperClazz != null ? blasWrapperClazz.getName() : "null");

            // Debug Distribution Factory
            String clazzName = pp.toString(DISTRIBUTION, DefaultDistributionFactory.class.getName());
            log.debug("Distribution Factory property: {} = {}", DISTRIBUTION, clazzName);
            log.debug("Distribution Factory default fallback: {}", DefaultDistributionFactory.class.getName());
            Class<? extends DistributionFactory> distributionFactoryClazz = ND4JClassLoading.loadClassByName(clazzName);
            log.debug("Distribution Factory class loaded: {}", distributionFactoryClazz != null ? distributionFactoryClazz.getName() : "null");

            log.debug("=== Instance Creation Phase ===");

            // Construct every configured component as part of the same bootstrap
            // transaction. A required component failure must abort ND4J initialization;
            // continuing would publish an unusable, partially initialized runtime.
            memoryManager = memoryManagerClazz.newInstance();
            log.debug("Memory Manager instance created: {}", memoryManager.getClass().getName());

            constantHandler = constantProviderClazz.newInstance();
            log.debug("Constant Handler instance created: {}", constantHandler.getClass().getName());

            if (shapeInfoProviderClazz != null) {
                shapeInfoProvider = shapeInfoProviderClazz.newInstance();
                log.debug("Shape Info Provider instance created: {}", shapeInfoProvider.getClass().getName());
            }

            if (workspaceManagerClazz != null) {
                workspaceManager = workspaceManagerClazz.newInstance();
                log.debug("Workspace Manager instance created: {}", workspaceManager.getClass().getName());
            }

            // Debug Op Executioner
            String opExecutionerName = pp.toString(OP_EXECUTIONER, DefaultOpExecutioner.class.getName());
            log.debug("Op Executioner property: {} = {}", OP_EXECUTIONER, opExecutionerName);
            log.debug("Op Executioner default fallback: {}", DefaultOpExecutioner.class.getName());
            Class<? extends OpExecutioner> opExecutionerClazz = ND4JClassLoading
                    .loadClassByName(opExecutionerName);
            log.debug("Op Executioner class loaded: {}", opExecutionerClazz != null ? opExecutionerClazz.getName() : "null");

            // Host LAPACK is optional for device-only backends. A backend that omits
            // this property must expose its unsupported status explicitly instead of
            // borrowing another backend's implementation.
            String blasLapackDelegatorName = pp.toString(BLAS_LAPACK_DELEGATOR).trim();
            log.debug("BLAS Lapack Delegator property: {} = {}", BLAS_LAPACK_DELEGATOR, blasLapackDelegatorName);
            if (!blasLapackDelegatorName.isEmpty()) {
                Class<? extends BLASLapackDelegator> blasLapackDelegator = ND4JClassLoading
                        .loadClassByName(blasLapackDelegatorName);
                log.debug("BLAS Lapack Delegator class loaded: {}",
                        blasLapackDelegator != null ? blasLapackDelegator.getName() : "null");
                try {
                    BLAS_HANDLER = blasLapackDelegator.newInstance();
                    log.debug("BLAS Handler instance created: {}", BLAS_HANDLER.getClass().getName());
                } catch (Exception e) {
                    throw new IllegalStateException(
                            "Failed to create configured BLAS/LAPACK delegator " + blasLapackDelegatorName, e);
                }
            } else {
                BLAS_HANDLER = null;
                log.debug("No host BLAS/LAPACK delegator configured for this backend");
            }

            // Debug Array Stats Provider
            String arrayStatsProviderName = pp.toString(STATS_PROVIDER_KEY);
            log.debug("Array Stats Provider property: {} = {}", STATS_PROVIDER_KEY, arrayStatsProviderName);
            Class<? extends INDArrayStatisticsProvider> arrayStatsProviderClazz = ND4JClassLoading
                    .loadClassByName(arrayStatsProviderName);
            log.debug("Array Stats Provider class loaded: {}", arrayStatsProviderClazz != null ? arrayStatsProviderClazz.getName() : "null");

            STATS_PROVIDER = arrayStatsProviderClazz.newInstance();
            log.debug("Stats Provider instance created: {}", STATS_PROVIDER.getClass().getName());

            OP_EXECUTIONER_INSTANCE = opExecutionerClazz.newInstance();
            log.debug("Op Executioner instance created: {}", OP_EXECUTIONER_INSTANCE.getClass().getName());

            Constructor c2 = ndArrayFactoryClazz.getConstructor(DataType.class, char.class);
            INSTANCE = (NDArrayFactory) c2.newInstance(dtype, ORDER);
            log.debug("NDArray Factory instance created: {} with dtype={}, order={}",
                    INSTANCE.getClass().getName(), dtype, ORDER);

            CONVOLUTION_INSTANCE = convolutionInstanceClazz.newInstance();
            log.debug("Convolution Instance created: {}", CONVOLUTION_INSTANCE.getClass().getName());

            BLAS_WRAPPER_INSTANCE = blasWrapperClazz.newInstance();
            log.debug("BLAS Wrapper instance created: {}", BLAS_WRAPPER_INSTANCE.getClass().getName());

            DATA_BUFFER_FACTORY_INSTANCE = dataBufferFactoryClazz.newInstance();
            log.debug("Data Buffer Factory instance created: {}", DATA_BUFFER_FACTORY_INSTANCE.getClass().getName());

            DISTRIBUTION_FACTORY = distributionFactoryClazz.newInstance();
            log.debug("Distribution Factory instance created: {}", DISTRIBUTION_FACTORY.getClass().getName());

            // Device initialization and the CPU BLAS function table are separate native
            // phases. Prove both the configured BLAS and Environment before advertising
            // ND4J as ready or constructing the global op registry.
            if (INSTANCE.blas() == null) {
                throw new IllegalStateException("NDArray factory did not provide a BLAS implementation");
            }
            if (backend.getEnvironment() == null) {
                throw new IllegalStateException("Backend did not provide an Environment implementation");
            }
            // The device-profile override of the system property (ADR 0189) goes in before any graph is admitted or
            // compiled; a rejected value fails backend initialization rather than running on the unrestricted device.
            DeviceProfileOverride.applySystemProperty(backend.getEnvironment());
            // Forward documented DSP capture workspace system properties (-Dnd4j.dsp.captureWorkspaceMb and
            // -Dnd4j.dsp.captureHostWorkspaceMb) to the native Environment so Java -D flags work identically
            // to ND4J_DSP_CAPTURE_WORKSPACE_MB / ND4J_DSP_CAPTURE_HOST_WORKSPACE_MB env vars.
            String captureWsProp = System.getProperty(ND4JSystemProperties.DSP_CAPTURE_WORKSPACE_MB);
            if (captureWsProp != null && !captureWsProp.trim().isEmpty()) {
                backend.getEnvironment().setDspCaptureWorkspaceMb(Integer.parseInt(captureWsProp.trim()));
            }
            String captureHostWsProp = System.getProperty(ND4JSystemProperties.DSP_CAPTURE_HOST_WORKSPACE_MB);
            if (captureHostWsProp != null && !captureHostWsProp.trim().isEmpty()) {
                backend.getEnvironment().setDspCaptureHostWorkspaceMb(Integer.parseInt(captureHostWsProp.trim()));
            }

            log.debug("=== ND4J Property Loading Complete ===");
            if (isFallback()) {
                fallbackMode.set(true);
                showAttractiveMessage(getMessageForFallback());
            } else {
                fallbackMode.set(false);
            }

            String logInitProperty = System.getProperty(ND4JSystemProperties.LOG_INITIALIZATION, "true");
            if(Boolean.parseBoolean(logInitProperty)) {
                OP_EXECUTIONER_INSTANCE.printEnvironmentInformation();
            }

            // Automatic multi-backend initialization
            // When GPU backend is primary and CPU backend is available, automatically set up
            // multi-backend execution so ops can run on CPU when data spills to host memory
            initializeMultiBackendIfAvailable();

            // Prove the native shape cache before any NDArray allocations occur.
            // Failure here is a backend initialization failure, not a lazy optional path.
            NativeOpsHolder.getInstance().getDeviceNativeOps().initializeShapeCache();

            DifferentialFunctionClassHolder.initInstance();

            // Zero-code auto-discovery of post-release KernelSpec math & tuning packs
            // (META-INF/nd4j/kernelspecs/manifest.json, ServiceLoader<KernelSpecPackProvider>,
            // -Dnd4j.kernelspec.path, and ~/.nd4j/kernelspecs).
            KernelSpecSideLoader.autoDiscover();

            backend.logBackendInit();
        } catch (Exception e) {
            throw new RuntimeException(e);
        }

    }

    private static boolean isSupportedPlatform() {
        return (System.getProperty("java.vm.name").equalsIgnoreCase("Dalvik")
                || System.getProperty("os.arch").toLowerCase().startsWith("arm")
                || System.getProperty("sun.arch.data.model").equals("64"));
    }

    private static void showAttractiveMessage(String... strings) {
        log.info("{}", attract(strings));
    }

    private static String attract(String... strings) {
        String delimiter = "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!";
        String shift = "                 ";
        StringBuilder sb = new StringBuilder().append(delimiter).append("\n").append("\n");
        for (String s : strings) {
            sb.append(shift).append(s).append("\n");
        }
        sb.append("\n").append(delimiter).append("\n");
        return sb.toString();
    }

    private static String[] getMessageForUnsupportedPlatform() {
        return new String[] {"Unfortunately you can't use DL4j/ND4j on 32-bit x86 JVM",
                "Please, consider running this on 64-bit JVM instead"};
    }

    private static String[] getMessageForFallback() {
        return new String[] {"ND4J_FALLBACK environment variable is detected!", "Performance will be slightly reduced"};
    }

    private String[] getMessageForNativeHalfPrecision() {
        return new String[] {"Half-precision data opType isn't support for nd4j-native",
                "Please, consider using FLOAT or DOUBLE data opType instead"};
    }

    private void updateNd4jContext() throws IOException {
        try (InputStream is = backend.getConfigurationResource().getInputStream()) {
            Nd4jContext.getInstance().updateProperties(is);
        }
    }

    private boolean isFallback() {
        String fallback = System.getenv(ND4JEnvironmentVars.ND4J_FALLBACK);
        if (fallback == null) {
            return false;
        }
        return (fallback.equalsIgnoreCase("true") || fallback.equalsIgnoreCase("1"));
    }

    /**
     *
     * @return Shape info provider
     */
    public static ShapeInfoProvider getShapeInfoProvider() {
        return shapeInfoProvider;
    }

    /**
     *
     * @return constant handler
     */
    public static ConstantHandler getConstantHandler() {
        return constantHandler;
    }

    /**
     *
     * @return affinity manager
     */
    public static AffinityManager getAffinityManager() {
        return affinityManager;
    }

    /**
     *
     * @return NDArrayFactory
     */
    public static NDArrayFactory getNDArrayFactory() {
        return INSTANCE;
    }

    /**
     * This method returns BasicNDArrayCompressor instance,
     * suitable for NDArray compression/decompression
     * at runtime
     *
     * @return BasicNDArrayCompressor instance
     */
    public static BasicNDArrayCompressor getCompressor() {
        return BasicNDArrayCompressor.getInstance();
    }


    /**
     * Returns the statistics provider to use with the backend
     * @return
     */
    public static INDArrayStatisticsProvider getStatsProvider() {
        return STATS_PROVIDER;
    }

    /**
     * This method returns backend-specific MemoryManager implementation, for low-level memory management
     * @return MemoryManager
     */
    public static BLASLapackDelegator getBlasLapackDelegator() {
        if (BLAS_HANDLER == null) {
            throw new UnsupportedOperationException(
                    "The active backend does not provide a host BLAS/LAPACK delegator");
        }
        return BLAS_HANDLER;
    }
    /**
     * This method returns backend-specific MemoryManager implementation, for low-level memory management
     * @return MemoryManager
     */
    public static MemoryManager getMemoryManager() {
        return memoryManager;
    }



    /**
     * This method returns sizeOf(currentDataType), in bytes
     *
     * @return number of bytes per element
     * @deprecated Use DataType.width()
     */
    @Deprecated
    public static int sizeOfDataType() {
        return sizeOfDataType(Nd4j.dataType());
    }

    /**
     * This method returns size of element for specified dataType, in bytes
     *
     * @param dtype number of bytes per element
     * @return element size
     */
    public static int sizeOfDataType(DataType dtype) {
        switch (dtype) {
            case FLOAT8:
            case FLOAT8_E5M2:
                return 1;
            case BYTE:
            case BOOL:
            case UBYTE:
            case UTF8:
            case UTF16:
            case UTF32:
                // Every string buffer (UTF8/UTF16/UTF32) has elementSize 1 on every backend; the text below applies to all.
                // UTF8 string buffers are byte-addressable (Cuda/CpuUtf8Buffer set elementSize=1 and
                // use the buffer length as the byte count), so the element size is 1 byte. Returning 1
                // instead of throwing keeps length*sizeOfDataType equal to the real byte capacity, so
                // CUDA buffer dup/memcpy of a UTF8 array (e.g. a string constant fed to check_numerics)
                // works instead of failing with "Unsupported data type: [UTF8]". CPU already handles
                // this; this aligns the size lookup with the buffer model so UTF8 is not rejected.
                return 1;
            case UINT16:
            case SHORT:
            case BFLOAT16:
            case HALF:
                return 2;
            case UINT32:
            case FLOAT:
            case INT:
                return 4;
            case UINT64:
            case LONG:
            case DOUBLE:
                return 8;
            default:
                throw new ND4JIllegalStateException("Unsupported data type: [" + dtype +"]" );
        }
    }

    /**
     * This method enables fallback to safe-mode for specific operations. Use of this method will reduce performance.
     * Currently supported operations are:
     *  1) CPU GEMM
     *
     * PLEASE NOTE: Do not use this method, unless you have too.
     *
     * @param reallyEnable fallback mode
     */
    public static void enableFallbackMode(boolean reallyEnable) {
        fallbackMode.set(reallyEnable);
    }

    /**
     * This method checks, if fallback mode was enabled.
     *
     * @return fallback mode
     */
    @SuppressWarnings("BooleanMethodIsAlwaysInverted")
    public static boolean isFallbackModeEnabled() {
        return fallbackMode.get();
    }

    /**
     * Clear the TAD (Tensor Along Dimension) cache to free memory.
     * <p>
     * The TAD cache stores dimension-based tensor slices to avoid recomputation.
     * During long-running operations or when processing multiple graphs, this cache
     * can accumulate significant memory. Call this method periodically to release
     * cached TAD packs that are no longer needed.
     * </p>
     * <p>
     * This is safe to call at any time. It will clear all cached TAD packs for all devices.
     * The cache will be repopulated automatically as needed for subsequent operations.
     * </p>
     * <p>
     * <b>Thread Safety:</b> This method is synchronized to prevent concurrent access
     * from multiple threads. The native TAD cache uses per-stripe locking, but the
     * tree traversal during clear() can race with concurrent operations, leading to
     * memory corruption (SIGSEGV or "free(): invalid pointer" errors).
     * </p>
     * <p>
     * <b>Recommended usage:</b> Call after completing a batch of inferences or after
     * processing a SameDiff graph to prevent memory accumulation.
     * </p>
     *
     * @since 1.0.0-SNAPSHOT
     */
    public static void clearTADCache() {
        synchronized (TAD_CACHE_LOCK) {
            try {
                NativeOpsHolder.getInstance().getDeviceNativeOps().clearTADCache();
            } catch (Exception e) {
                log.warn("Failed to clear TAD cache", e);
            }
        }
    }

    /**
     * This method returns WorkspaceManager implementation to be used within this JVM process
     *
     * @return WorkspaceManager
     */
    public static MemoryWorkspaceManager getWorkspaceManager() {
        return workspaceManager;
    }

    // ========================
    // Multi-Backend Workspace APIs
    // ========================

    /**
     * Get the multi-backend workspace manager for device-aware workspace management.
     *
     * @return the multi-backend workspace manager
     */
    public static MultiBackendWorkspaceManager getMultiBackendWorkspaceManager() {
        return MultiBackendWorkspaceManager.getInstance();
    }

    /**
     * Create a multi-backend workspace with GPU preference.
     *
     * @param initialSize initial workspace size
     * @param id the workspace ID
     * @return the created workspace
     */
    public static MultiBackendWorkspace createGpuPreferredWorkspace(long initialSize, String id) {
        return getMultiBackendWorkspaceManager().createWorkspace(
                DeviceAwareWorkspaceConfiguration.gpuPreferred(initialSize), id);
    }

    /**
     * Create a CPU-only multi-backend workspace.
     *
     * @param initialSize initial workspace size
     * @param id the workspace ID
     * @return the created workspace
     */
    public static MultiBackendWorkspace createCpuOnlyWorkspace(long initialSize, String id) {
        return getMultiBackendWorkspaceManager().createWorkspace(
                DeviceAwareWorkspaceConfiguration.cpuOnly(initialSize), id);
    }

    /**
     * Create a mirrored multi-backend workspace (data on both CPU and GPU).
     *
     * @param initialSize initial workspace size
     * @param id the workspace ID
     * @return the created workspace
     */
    public static MultiBackendWorkspace createMirroredWorkspace(long initialSize, String id) {
        return getMultiBackendWorkspaceManager().createWorkspace(
                DeviceAwareWorkspaceConfiguration.mirrored(initialSize), id);
    }

    /**
     * Get or create a multi-backend workspace.
     *
     * @param configuration the workspace configuration
     * @param id the workspace ID
     * @return the workspace
     */
    public static MultiBackendWorkspace getOrCreateMultiBackendWorkspace(
            DeviceAwareWorkspaceConfiguration configuration, String id) {
        return getMultiBackendWorkspaceManager().getOrCreateWorkspace(configuration, id);
    }

    /**
     * Get and activate a multi-backend workspace (enter scope).
     *
     * @param configuration the workspace configuration
     * @param id the workspace ID
     * @return the activated workspace
     */
    public static MultiBackendWorkspace getAndActivateMultiBackendWorkspace(
            DeviceAwareWorkspaceConfiguration configuration, String id) {
        return getMultiBackendWorkspaceManager().getAndActivateWorkspace(configuration, id);
    }

    // ========================
    // Multi-Backend Executioner APIs
    // ========================

    // Static field for multi-backend executioner (lazily initialized)
    private static volatile MultiBackendExecutioner MULTI_BACKEND_EXECUTIONER;
    private static volatile boolean multiBackendMode = false;
    private static final Object MULTI_BACKEND_LOCK = new Object();

    // Lock for TAD cache operations to prevent concurrent access from multiple threads
    // The native TAD cache has per-stripe locking but the tree traversal during clear()
    // can still race with other operations. This lock serializes clearTADCache() calls.
    private static final Object TAD_CACHE_LOCK = new Object();

    /**
     * Automatic multi-backend initialization during Nd4j startup.
     * Called automatically when Nd4j initializes if multi-backend is enabled via properties.
     *
     * <p>Configuration options:
     * <ul>
     *   <li>{@code nd4j.multibackend.enabled=true} - Enable multi-backend execution</li>
     *   <li>{@code nd4j.backend.secondary.properties=nd4j-native.properties} - Secondary backend properties file(s)</li>
     *   <li>{@code nd4j.backend.secondary=org.nd4j.linalg.cpu.nativecpu.backend.CpuBackend} - Secondary backend class(es)</li>
     * </ul>
     *
     * <p>This enables true multi-backend execution where:
     * <ul>
     *   <li>Arrays are processed by the backend matching their device location</li>
     *   <li>CPU fallback for spillover data when GPU memory is constrained</li>
     * </ul>
     */
    private static void initializeMultiBackendIfAvailable() {
        try {
            // Check if multi-backend is explicitly disabled
            String disabledStr = System.getProperty(ND4JSystemProperties.MULTI_BACKEND_DISABLED, "false");
            if (Boolean.parseBoolean(disabledStr)) {
                log.debug("Multi-backend explicitly disabled via {}", ND4JSystemProperties.MULTI_BACKEND_DISABLED);
                return;
            }

            // Auto-discover all available backends via ServiceLoader
            ServiceLoader<Nd4jBackend> loader = ND4JClassLoading.loadService(Nd4jBackend.class);
            List<Nd4jBackend> availableBackends = new ArrayList<>();

            for (Nd4jBackend backend : loader) {
                try {
                    if (backend.isAvailable()) {
                        availableBackends.add(backend);
                        log.debug("Discovered available backend: {} (priority {})",
                            backend.getClass().getSimpleName(), backend.getPriority());
                    }
                } catch (Exception e) {
                    log.debug("Backend {} not available: {}", backend.getClass().getSimpleName(), e.getMessage());
                }
            }

            // Need at least 2 backends for multi-backend mode
            if (availableBackends.size() < 2) {
                log.debug("Single backend mode: only {} backend(s) available", availableBackends.size());
                return;
            }

            // Sort by priority (highest first) - first one is primary, rest are secondary
            availableBackends.sort((a, b) -> Integer.compare(b.getPriority(), a.getPriority()));

            Nd4jBackend primaryBackend = availableBackends.get(0);
            List<Nd4jBackend> secondaryBackends = availableBackends.subList(1, availableBackends.size());

            log.info("Multi-backend mode: {} backends available", availableBackends.size());
            log.info("  Primary: {} (priority {})", primaryBackend.getClass().getSimpleName(), primaryBackend.getPriority());

            // Create the device-aware wrapper around the primary executioner
            DeviceAwareOpExecutioner deviceAwareExec =
                new DeviceAwareOpExecutioner(OP_EXECUTIONER_INSTANCE);

            int registeredCount = 0;

            // Load each secondary backend
            for (Nd4jBackend backend : secondaryBackends) {
                try {
                    DeviceType deviceType = getDeviceTypeForBackend(backend);
                    OpExecutioner secondaryExec = (deviceType == DeviceType.CPU && CpuBackendLoader.isCpuBackendAvailable())
                            ? CpuBackendLoader.loadCpuExecutioner()
                            : loadExecutionerFromBackend(backend);

                    if (secondaryExec != null && deviceType != null) {
                        deviceAwareExec.registerBackendExecutioner(deviceType, secondaryExec);
                        registeredCount++;
                        log.info("  Secondary: {} -> {} (priority {})",
                                deviceType, backend.getClass().getSimpleName(), backend.getPriority());
                    }
                } catch (Exception e) {
                    log.debug("Failed to load secondary backend {}: {}",
                        backend.getClass().getSimpleName(), e.getMessage());
                }
            }

            if (registeredCount > 0) {
                // Replace the global executioner with the device-aware wrapper
                OP_EXECUTIONER_INSTANCE = deviceAwareExec;
                log.info("Multi-backend initialized: ops route based on data device location");
            }

        } catch (Exception e) {
            log.debug("Multi-backend auto-initialization skipped: {}", e.getMessage());
            // Continue with single-backend mode - this is not an error
        }
    }

    /**
     * Load properties from a classpath resource.
     */
    private static Properties loadPropertiesFromClasspath(String resourceName) {
        try {
            java.io.InputStream is = Nd4j.class.getClassLoader().getResourceAsStream(resourceName);
            if (is == null) {
                log.debug("Properties file not found on classpath: {}", resourceName);
                return null;
            }
            Properties props = new Properties();
            try {
                props.load(is);
            } finally {
                is.close();
            }
            return props;
        } catch (Exception e) {
            log.debug("Failed to load properties file {}: {}", resourceName, e.getMessage());
            return null;
        }
    }

    /**
     * Load an OpExecutioner from a Properties object.
     */
    private static org.nd4j.linalg.api.ops.executioner.OpExecutioner loadExecutionerFromProperties(
            Properties props) {
        try {
            String executionerClassName = props.getProperty("opexec");
            if (executionerClassName == null || executionerClassName.trim().isEmpty()) {
                return null;
            }
            executionerClassName = executionerClassName.trim();

            String nativeOpsClassName = props.getProperty("native.ops");

            Class<?> execClass = ND4JClassLoading.loadClassByName(executionerClassName);
            if (execClass == null) {
                return null;
            }

            // Try to instantiate with NativeOps if available
            if (nativeOpsClassName != null && !nativeOpsClassName.trim().isEmpty()) {
                try {
                    Class<?> nativeOpsClass = ND4JClassLoading.loadClassByName(nativeOpsClassName.trim());
                    if (nativeOpsClass != null) {
                        org.nd4j.nativeblas.NativeOps nativeOps =
                            (org.nd4j.nativeblas.NativeOps) nativeOpsClass.getDeclaredConstructor().newInstance();
                        try {
                            nativeOps.initializeDevicesAndFunctions();
                        } catch (Exception e) {
                            log.debug("NativeOps initialization warning: {}", e.getMessage());
                        }

                        try {
                            java.lang.reflect.Constructor<?> ctor = execClass.getConstructor(
                                org.nd4j.nativeblas.NativeOps.class, boolean.class);
                            return (org.nd4j.linalg.api.ops.executioner.OpExecutioner)
                                ctor.newInstance(nativeOps, true);
                        } catch (NoSuchMethodException e) {
                            // Fall through
                        }
                    }
                } catch (Exception e) {
                    log.debug("Could not load NativeOps: {}", e.getMessage());
                }
            }

            return (org.nd4j.linalg.api.ops.executioner.OpExecutioner)
                execClass.getDeclaredConstructor().newInstance();

        } catch (Exception e) {
            log.debug("Failed to load executioner from properties: {}", e.getMessage());
            return null;
        }
    }

    /**
     * Get DeviceType from a Properties object.
     */
    private static DeviceType getDeviceTypeFromProperties(Properties props) {
        String deviceTypeStr = props.getProperty("device.type");
        if (deviceTypeStr == null || deviceTypeStr.trim().isEmpty()) {
            return null;
        }
        try {
            return DeviceType.valueOf(deviceTypeStr.trim());
        } catch (IllegalArgumentException e) {
            log.warn("Invalid device.type value: {}", deviceTypeStr);
            return null;
        }
    }

    /**
     * Load an OpExecutioner from a backend's properties file.
     * Reads the 'opexec' property from the backend's configuration resource.
     */
    private static org.nd4j.linalg.api.ops.executioner.OpExecutioner loadExecutionerFromBackend(
            Nd4jBackend backend) {
        try {
            // Load properties from the backend's configuration resource
            Properties props = new Properties();
            try (java.io.InputStream is = backend.getConfigurationResource().getInputStream()) {
                props.load(is);
            }

            // Get the executioner class name from 'opexec' property
            String executionerClassName = props.getProperty("opexec");
            if (executionerClassName == null || executionerClassName.trim().isEmpty()) {
                log.debug("No 'opexec' property in backend {}", backend.getClass().getSimpleName());
                return null;
            }

            executionerClassName = executionerClassName.trim();

            // Also load the NativeOps class from 'native.ops' property
            String nativeOpsClassName = props.getProperty("native.ops");

            // Load the executioner class
            Class<?> execClass = ND4JClassLoading.loadClassByName(executionerClassName);
            if (execClass == null) {
                log.debug("Could not load executioner class: {}", executionerClassName);
                return null;
            }

            // Try to instantiate with NativeOps and isSecondary flag if possible
            if (nativeOpsClassName != null && !nativeOpsClassName.trim().isEmpty()) {
                try {
                    Class<?> nativeOpsClass = ND4JClassLoading.loadClassByName(nativeOpsClassName.trim());
                    if (nativeOpsClass != null) {
                        org.nd4j.nativeblas.NativeOps nativeOps =
                            (org.nd4j.nativeblas.NativeOps) nativeOpsClass.getDeclaredConstructor().newInstance();

                        // Initialize the native ops
                        try {
                            nativeOps.initializeDevicesAndFunctions();
                        } catch (Throwable e) {
                            log.debug("NativeOps initialization warning: {}", e.getMessage());
                        }
                        DeviceType secondaryType = getDeviceTypeForBackend(backend);
                        if (secondaryType != null) {
                            MultiBackendNativeOpsHolder.getInstance().registerPreloadedBackend(secondaryType, nativeOps);
                        }

                        // Try constructor with NativeOps and isSecondary flag
                        try {
                            Constructor<?> ctor = execClass.getConstructor(NativeOps.class, boolean.class);
                            OpExecutioner exec = (OpExecutioner) ctor.newInstance(nativeOps, true);
                            if (secondaryType == DeviceType.CPU) {
                                CpuBackendLoader.registerLoadedCpuExecutioner(exec, nativeOps);
                            }
                            return exec;
                        } catch (NoSuchMethodException e) {
                            // Fall through to default constructor
                        }
                    }
                } catch (Throwable e) {
                    // Catch Throwable to handle NoClassDefFoundError when native libraries are missing
                    log.debug("Could not load NativeOps for secondary backend: {}", e.getMessage());
                }
            }

            // Fall back to default constructor
            return (org.nd4j.linalg.api.ops.executioner.OpExecutioner)
                execClass.getDeclaredConstructor().newInstance();

        } catch (Throwable e) {
            // Catch Throwable to handle NoClassDefFoundError when native libraries are missing
            log.debug("Failed to load executioner from backend {}: {}",
                    backend.getClass().getSimpleName(), e.getMessage());
            return null;
        }
    }

    /**
     * Determine the DeviceType for a backend from its 'device.type' property.
     * The property value must match a DeviceType enum value exactly.
     */
    private static DeviceType getDeviceTypeForBackend(Nd4jBackend backend) {
        try {
            Properties props = new Properties();
            try (java.io.InputStream is = backend.getConfigurationResource().getInputStream()) {
                props.load(is);
            }

            String deviceTypeStr = props.getProperty("device.type");
            if (deviceTypeStr == null || deviceTypeStr.trim().isEmpty()) {
                log.debug("No 'device.type' property in backend {}", backend.getClass().getSimpleName());
                return null;
            }

            // Parse the DeviceType enum directly - no string matching
            return DeviceType.valueOf(deviceTypeStr.trim());

        } catch (IllegalArgumentException e) {
            log.warn("Invalid 'device.type' value in backend {}: {}",
                    backend.getClass().getSimpleName(), e.getMessage());
            return null;
        } catch (Exception e) {
            log.debug("Could not determine device type for backend {}: {}",
                    backend.getClass().getSimpleName(), e.getMessage());
            return null;
        }
    }

    /**
     * Get the DeviceType for the current primary backend.
     * This reads the 'device.type' property from the backend's configuration.
     *
     * @return the DeviceType of the current backend, or null if not determinable
     */
    public static DeviceType getBackendDeviceType() {
        return getDeviceTypeForBackend(backend);
    }

    /**
     * Get a list of all available backends with their device types.
     * This discovers all backends on the classpath via ServiceLoader.
     *
     * @return list of available backends with their device types
     */
    public static List<Map.Entry<Nd4jBackend, DeviceType>> getAvailableBackends() {
        List<Map.Entry<Nd4jBackend, DeviceType>> result = new ArrayList<>();
        ServiceLoader<Nd4jBackend> loader = ND4JClassLoading.loadService(Nd4jBackend.class);

        for (Nd4jBackend backend : loader) {
            try {
                if (backend.isAvailable()) {
                    DeviceType deviceType = getDeviceTypeForBackend(backend);
                    result.add(new java.util.AbstractMap.SimpleEntry<>(backend, deviceType));
                }
            } catch (Exception e) {
                log.debug("Backend {} not available: {}", backend.getClass().getSimpleName(), e.getMessage());
            }
        }

        // Sort by priority (highest first)
        result.sort((a, b) -> Integer.compare(b.getKey().getPriority(), a.getKey().getPriority()));
        return result;
    }

    /**
     * Check if a specific DeviceType backend is available on the classpath.
     *
     * @param deviceType the device type to check for
     * @return true if a backend for that device type is available
     */
    public static boolean isBackendAvailable(DeviceType deviceType) {
        for (Map.Entry<Nd4jBackend, DeviceType> entry : getAvailableBackends()) {
            if (entry.getValue() == deviceType) {
                return true;
            }
        }
        return false;
    }

    /**
     * Enable multi-backend mode for seamless device routing.
     * When enabled, operations will automatically route to the appropriate
     * backend based on input data location and routing policy.
     *
     * @return true if multi-backend was successfully enabled
     */
    public static boolean enableMultiBackend() {
        synchronized (MULTI_BACKEND_LOCK) {
            if (multiBackendMode && MULTI_BACKEND_EXECUTIONER != null) {
                return true;
            }

            // Initialize the backend registry
            BackendRegistry.getInstance().initialize();

            // Create the multi-backend executioner wrapping the current one
            MULTI_BACKEND_EXECUTIONER = new DefaultMultiBackendExecutioner(OP_EXECUTIONER_INSTANCE);
            multiBackendMode = true;

            log.info("Multi-backend mode enabled with {} backends and {} devices",
                    BackendRegistry.getInstance().getBackends().size(),
                    BackendRegistry.getInstance().getAllDevices().size());

            return true;
        }
    }

    /**
     * Disable multi-backend mode.
     */
    public static void disableMultiBackend() {
        synchronized (MULTI_BACKEND_LOCK) {
            multiBackendMode = false;
        }
    }

    /**
     * Check if multi-backend mode is enabled.
     *
     * @return true if multi-backend is enabled
     */
    public static boolean isMultiBackendEnabled() {
        return multiBackendMode;
    }

    // Default device for array creation (null = use backend's default)
    private static volatile DeviceDescriptor defaultCreationDevice = null;

    /**
     * Set the default device for array creation.
     * All subsequent calls to {@code Nd4j.create()} will allocate arrays on this device
     * unless overridden by a scoped context or explicit device parameter.
     *
     * <p>This is similar to PyTorch's {@code torch.set_default_device()}.</p>
     *
     * <pre>{@code
     * // Set GPU as default for all new arrays
     * Nd4j.setDefaultDevice(DeviceDescriptor.cuda(0));
     *
     * // Now all creates go to GPU
     * INDArray a = Nd4j.create(100, 100);  // on GPU
     * }</pre>
     *
     * @param device the default device, or null to use backend's default
     */
    public static void setDefaultDevice(DeviceDescriptor device) {
        defaultCreationDevice = device;
    }

    /**
     * Get the current default device for array creation.
     *
     * <p>Priority order:
     * <ol>
     *   <li>Thread-local scoped context ({@link #withDevice})</li>
     *   <li>Global default device ({@link #setDefaultDevice})</li>
     *   <li>Backend's default (typically first GPU if available, else CPU)</li>
     * </ol>
     *
     * @return the effective default device for array creation
     */
    public static DeviceDescriptor getDefaultDevice() {
        // Check thread-local scope first
        DeviceDescriptor scoped = MultiBackendContext.currentDevice();
        if (scoped != null) {
            return scoped;
        }

        // Check global default
        if (defaultCreationDevice != null) {
            return defaultCreationDevice;
        }

        // Fall back to backend registry default (prefers GPU if available)
        return BackendRegistry.getInstance().getDefaultDevice();
    }

    /**
     * Set default device to first available GPU, or CPU if no GPU available.
     * Convenience method equivalent to PyTorch's default behavior.
     */
    public static void setDefaultDeviceToGpuIfAvailable() {
        DeviceDescriptor gpu = BackendRegistry.getInstance().getDefaultGpuDevice();
        if (gpu != null) {
            setDefaultDevice(gpu);
        } else {
            setDefaultDevice(BackendRegistry.getInstance().getDefaultCpuDevice());
        }
    }

    /**
     * Get the multi-backend executioner.
     * This executioner routes operations to the appropriate backend
     * based on input data location and routing policy.
     *
     * @return the multi-backend executioner, or null if multi-backend is not enabled
     */
    public static MultiBackendExecutioner getMultiBackendExecutioner() {
        if (!multiBackendMode) {
            return null;
        }
        return MULTI_BACKEND_EXECUTIONER;
    }

    /**
     * Get the operation executioner for a specific device.
     * This allows explicit execution on a particular device.
     *
     * @param device the target device
     * @return the executioner for that device
     */
    public static OpExecutioner getExecutioner(DeviceDescriptor device) {
        if (device == null) {
            return OP_EXECUTIONER_INSTANCE;
        }
        return BackendRegistry.getInstance().getExecutioner(device);
    }

    /**
     * Get the operation executioner for a specific device type.
     *
     * @param deviceType the device type (CPU, CUDA_GPU, etc.)
     * @return the executioner for that device type
     */
    public static OpExecutioner getExecutioner(DeviceType deviceType) {
        if (deviceType == null) {
            return OP_EXECUTIONER_INSTANCE;
        }

        // Get the first device of this type
        java.util.List<DeviceDescriptor> devices = BackendRegistry.getInstance().getDevices(deviceType);
        if (devices != null && !devices.isEmpty()) {
            return BackendRegistry.getInstance().getExecutioner(devices.get(0));
        }

        return OP_EXECUTIONER_INSTANCE;
    }

    /**
     * Get the backend registry for advanced multi-backend operations.
     *
     * @return the backend registry
     */
    public static BackendRegistry getBackendRegistry() {
        return BackendRegistry.getInstance();
    }

    /**
     * Get all available devices across all backends.
     *
     * @return list of all devices
     */
    public static java.util.List<DeviceDescriptor> getAllDevices() {
        return BackendRegistry.getInstance().getAllDevices();
    }

    /**
     * Get the default GPU device if available.
     *
     * @return the default GPU, or null if none available
     */
    public static DeviceDescriptor getDefaultGpu() {
        return BackendRegistry.getInstance().getDefaultGpuDevice();
    }

    /**
     * Get the default CPU device.
     *
     * @return the default CPU device
     */
    public static DeviceDescriptor getDefaultCpu() {
        return BackendRegistry.getInstance().getDefaultCpuDevice();
    }

    /**
     * Check if any GPU devices are available.
     *
     * @return true if GPUs are available
     */
    public static boolean hasGpu() {
        return BackendRegistry.getInstance().hasGpu();
    }

    /**
     * Execute code within a specific device context for array creation.
     * New arrays created via {@code Nd4j.create()} within the supplier will
     * be allocated on the specified device.
     *
     * <p><b>Note:</b> This does NOT override data-dependent operation routing.
     * Operations still execute where their input data resides. This context
     * only affects where NEW arrays are created.</p>
     *
     * <pre>{@code
     * // Create arrays on GPU 0
     * INDArray gpuArray = Nd4j.withDevice(DeviceDescriptor.cuda(0), () -> {
     *     return Nd4j.create(new float[]{1, 2, 3});
     * });
     * }</pre>
     *
     * @param device the device where new arrays should be created
     * @param supplier the code to execute
     * @param <T> the return type
     * @return the result
     */
    public static <T> T withDevice(DeviceDescriptor device, java.util.function.Supplier<T> supplier) {
        return MultiBackendContext.withDevice(device, supplier);
    }

    /**
     * Execute code within a specific device context for array creation.
     *
     * <p><b>Note:</b> This does NOT override data-dependent operation routing.
     * See {@link #withDevice(DeviceDescriptor, java.util.function.Supplier)} for details.</p>
     *
     * @param device the device where new arrays should be created
     * @param runnable the code to execute
     */
    public static void withDevice(DeviceDescriptor device, Runnable runnable) {
        MultiBackendContext.withDevice(device, runnable);
    }

    /**
     * Execute code with new arrays created on GPU (if available).
     * Falls back to default device if no GPU is available.
     *
     * <p><b>Note:</b> This does NOT override data-dependent operation routing.
     * Operations still execute where their input data resides.</p>
     *
     * @param supplier the code to execute
     * @param <T> the return type
     * @return the result
     */
    public static <T> T onGpu(java.util.function.Supplier<T> supplier) {
        DeviceDescriptor gpu = getDefaultGpu();
        if (gpu != null) {
            return withDevice(gpu, supplier);
        }
        return supplier.get();
    }

    /**
     * Execute code with new arrays created on CPU.
     *
     * <p><b>Note:</b> This does NOT override data-dependent operation routing.
     * Operations still execute where their input data resides.</p>
     *
     * @param supplier the code to execute
     * @param <T> the return type
     * @return the result
     */
    public static <T> T onCpu(java.util.function.Supplier<T> supplier) {
        DeviceDescriptor cpu = getDefaultCpu();
        if (cpu != null) {
            return withDevice(cpu, supplier);
        }
        return supplier.get();
    }

    // ========================
    // Unified Backend Manager API
    // ========================

    /**
     * Get the unified backend manager for multi-backend configuration.
     *
     * <p>The BackendManager provides a single entry point for:</p>
     * <ul>
     *   <li>Configuring device priority and memory limits</li>
     *   <li>Querying available backends and devices</li>
     *   <li>Monitoring memory usage across devices</li>
     *   <li>Scoped device forcing for specific code blocks</li>
     * </ul>
     *
     * <p>Basic usage - everything works automatically:</p>
     * <pre>{@code
     * // Arrays are allocated on the best available device (GPU if present)
     * INDArray a = Nd4j.create(100, 100);
     *
     * // Check what's available
     * Nd4j.backends().info();
     * }</pre>
     *
     * <p>Configuration via fluent API:</p>
     * <pre>{@code
     * Nd4j.backends()
     *     .priority(DeviceType.CUDA_GPU, DeviceType.CPU)  // GPU first, CPU fallback
     *     .gpuMemoryFraction(0.9)                         // Use 90% of GPU memory
     *     .memoryFallback(true)                           // Auto-fallback on OOM
     *     .apply();
     * }</pre>
     *
     * <p>Scoped device forcing:</p>
     * <pre>{@code
     * try (var scope = Nd4j.backends().forceDevice(DeviceType.CPU)) {
     *     INDArray cpuArray = Nd4j.create(100, 100);  // Forced to CPU
     * }
     * }</pre>
     *
     * @return the BackendManager instance
     * @see BackendManager
     */
    public static BackendManager backends() {
        return BackendManager.getInstance();
    }

    /**
     * Returns true if {@code arr} has C-contiguous (row-major) strides, i.e. the strides exactly
     * match those of a freshly-allocated C-order array with the same shape.
     *
     * <p>This is stronger than {@code arr.ordering() == 'c'}: a view produced by
     * {@code NDArrayIndex.point(i)} reports ordering 'f' (or 'c') but has non-unit strides and is
     * NOT C-contiguous in memory.  The native concat fast path uses memcpy and reads raw buffer
     * positions, so it requires genuine contiguity, not just the ordering flag.</p>
     */
    private static boolean isCContiguousND(INDArray arr) {
        int rank = arr.rank();
        if (rank == 0) return true;
        long[] shape  = arr.shape();
        long[] stride = arr.stride();
        if (stride[rank - 1] != 1) return false;
        for (int i = rank - 2; i >= 0; i--) {
            if (stride[i] != stride[i + 1] * shape[i + 1]) return false;
        }
        return true;
    }

    /**
     * This method stacks vertically examples with the same shape, increasing result dimensionality.
     * I.e. if you provide bunch of 3D tensors, output will be 4D tensor. Alignment is always applied to axis 0.
     *
     * @param arrays arrays to stack
     * @return stacked arrays
     */
    public static INDArray pile(@NonNull INDArray... arrays) {
        // if we have vectors as input, it's just vstack use case

        long[] shape = arrays[0].shape();
        //noinspection deprecation
        long[] newShape = ArrayUtils.add(shape, 0, 1);

        List<INDArray> reshaped = new ArrayList<>();
        for(INDArray array: arrays) {
            // If the array is not C-contiguous (e.g., a strided view obtained via
            // NDArrayIndex.point()), reshape_no_copy creates a view whose shapeInfo
            // does NOT have the ARRAY_IS_VIEW flag set at the C++ level. The native
            // concat then incorrectly treats it as a contiguous buffer and uses memcpy,
            // reading consecutive raw buffer positions instead of the actual strided
            // element positions. To prevent this, we always dup non-contiguous arrays
            // to a fresh C-order allocation before reshaping.
            INDArray contiguous = isCContiguousND(array) ? array : array.dup('c');
            reshaped.add(contiguous.reshape('c', newShape));
        }

        return Nd4j.vstack(reshaped);
    }

    /**
     * This method stacks vertically examples with the same shape, increasing result dimensionality. I.e. if you provide bunch of 3D tensors, output will be 4D tensor. Alignment is always applied to axis 0.
     *
     * @param arrays arrays to stack
     * @return stacked array
     */
    public static INDArray pile(@NonNull Collection<INDArray> arrays) {
        return pile(arrays.toArray(new INDArray[0]));
    }

    /**
     *   Upper triangle of an array.


     Referenced from the numpy docs:

     Return a copy of a matrix with the elements below the `k`-th diagonal
     zeroed.

     Please refer to the documentation for `tril` for further details.

     See Also
     --------
     tril : lower triangle of an array

     Examples
     --------
     &gt;&gt;&gt; np.triu([[1,2,3],[4,5,6],[7,8,9],[10,11,12]], -1)
     array([[ 1,  2,  3],
     [ 4,  5,  6],
     [ 0,  8,  9],
     [ 0,  0, 12]])

     """
     m = asanyarray(m)
     mask = tri(*m.shape[-2:], k=k-1, dtype=bool)

     return where(mask, zeros(1, m.dtype), m)

     * @param m source array
     * @param k to zero below the k-th diagonal
     * @return copy with elements  below the `k`-th diagonal zeroed.
     */
    public static INDArray triu(INDArray m,int k) {

        /*
         * Find a way to apply choose with an existing condition array.
         * (This appears to be the select op in libnd4j)
         */
        INDArray result = Nd4j.createUninitialized(m.shape());

        Triu op = new Triu(m, k);
        op.addOutputArgument(result);
        Nd4j.getExecutioner().execAndReturn(op);
        return result;
    }

    /**
     * See {@link #tri(int,int,int)} with m = n, k=0.
     */
    public static INDArray tri(int n) {
        return tri(n,n,0);
    }

    /**
     * See {@link #tri(int,int,int)} with m = n.
     */
    public static INDArray tri(int n,int k) {
        return tri(n,n,k);
    }

    /**
     * Like the scipy function tri.
     * From the scipy documentation:
     *  An array with ones at and below the given diagonal and zeros elsewhere.
     * @param n number of rows in the array
     * @param m number of columns in the array ( can be just equal to n)
     * @param k    The sub-diagonal at and below which the array is filled.
     *             {@code k = 0} is the main diagonal, while {@code k < 0} is below it,
     *             and {@code k > 0} is above. The default is 0.
     * @return array with ones at and below the given diagonal and zeros elsewhere
     */
    public static INDArray tri(int n,int m,int k) {
        INDArray ret = Nd4j.createUninitialized(n, m);
        Tri op = new Tri(n, m, k);
        op.addOutputArgument(ret);
        Nd4j.getExecutioner().execAndReturn(op);
        return ret;
    }

    /**
     * Similar to numpy.where operation.
     * Supports two modes of operation:<br>
     * (a) condition array only is provided: returns N 1d arrays of the indices where "condition" values are non-zero.
     * Specifically, each output out has shape [numNonZero(condition)], such that in[out[0], ..., out[n-1]] is non-zero<br>
     * (b) all 3 arrays are provided: returns {@code out[i] = (condition[i] != 0 ? x[i] : y[i])}<br>
     * @param condition Condition array
     * @param x         X array. If null, y must be null also.
     * @param y         Y array. If null, x must be null also
     * @return Either the indices where condition is non-zero (if x and y are null), or values from x/y depending on
     * value of condition
     */
    public static INDArray[] where(INDArray condition, INDArray x, INDArray y){
        Preconditions.checkState((x == null && y == null) || (x != null && y != null), "Both X and Y must be" +
                "null, or neither must be null");
        List<DataBuffer> outShapes;
        WhereNumpy op;
        if(x == null){
            //First case: condition only...
            op = new WhereNumpy(new INDArray[]{condition}, null);
        } else {
            if(!x.equalShapes(y) || !x.equalShapes(condition)){
                //noinspection ConstantConditions
                Preconditions.throwStateEx("Shapes must be equal: condition=%s, x=%s, y=%s", condition.shape(), x.shape(), y.shape());
            }
            op = new WhereNumpy(new INDArray[]{condition, x, y}, null);
        }
        outShapes = Nd4j.getExecutioner().calculateOutputShape(op);
        INDArray[] outputs = new INDArray[outShapes.size()];

        // Track how many shape buffers were successfully used by output arrays
        int buffersUsed = 0;
        try {
            long rank = outShapes.get(0).getLong(0);
            if(x == null && (outShapes.get(0) == null || rank == 0L || rank == 0L)) {
                //Empty: no conditions match - shape buffers NOT used by arrays
                for( int i = 0 ; i < outputs.length; i++) {
                    outputs[i]  = Nd4j.empty();
                }
                return outputs;
            }

            for(int i = 0; i < outputs.length; i++) {
                outputs[i] = Nd4j.createFromDescriptor(outShapes.get(i));
                buffersUsed++;  // Track successful usage
            }
            op.addOutputArgument(outputs);

            Nd4j.getExecutioner().execAndReturn(op);
            return outputs;
        } finally {
            // NOTE: Shape buffers returned by calculateOutputShape() are CACHED by ConstantShapeHelper
            // and must NOT be closed here - they are shared across operations.
            // Closing them would corrupt the shape cache, leading to use-after-free bugs.
        }
    }


    /**
     * Write an {@link INDArray} to a {@link File} in Numpy .npy format, which can then be loaded with numpy.load
     * @param arr the array to write in Numpy .npy format
     * @param file the file to write to
     * @throws IOException if an error occurs when writing the file
     */
    @SuppressWarnings("WeakerAccess")
    public static void writeAsNumpy(INDArray arr, File file) throws IOException {
        // Before the file is opened, so a data type npy cannot describe leaves no file behind. The native
        // writer this replaces wrote the whole buffer from its start: a view wrote the wrong elements, and
        // CUDA wrote a stale host copy.
        INDArray source = BaseNativeNDArrayFactory.npySource(arr);
        try (OutputStream out = new BufferedOutputStream(new FileOutputStream(file))) {
            BaseNativeNDArrayFactory.writeNpy(source, out);
        } finally {
            if (source != arr)
                source.close();
        }
    }


    /**
     * Converts an {@link INDArray} to a numpy struct.
     *
     * @param arr the array to convert
     * @return a pointer to the numpy struct
     */
    @SuppressWarnings("WeakerAccess")
    public static DataBuffer convertToNumpy(INDArray arr)  {
        return INSTANCE.convertToNumpyBuffer(arr);
    }



    /**
     * Writes an array to an output stream
     * @param arr the array to write
     * @param writeTo the output stream to write to
     * @return returns the number of bytes written
     */
    @SuppressWarnings("WeakerAccess")
    public static long writeAsNumpy(INDArray arr, OutputStream writeTo,boolean closeFlush) throws IOException {
        // Streams the header and body: staging the whole npy file in a buffer first doubled the memory and was
        // limited to 2 GB.
        INDArray source = BaseNativeNDArrayFactory.npySource(arr);
        try {
            if (closeFlush) {
                try (OutputStream out = writeTo) {
                    long written = BaseNativeNDArrayFactory.writeNpy(source, out);
                    out.flush();
                    return written;
                }
            }
            long written = BaseNativeNDArrayFactory.writeNpy(source, writeTo);
            writeTo.flush();
            return written;
        } finally {
            if (source != arr)
                source.close();
        }
    }



    /**
     * Writes an array to an output stream
     * @param asNumpy the array to write
     * @param writeTo the output stream to write to
     * @return returns the number of bytes written
     */
    @SuppressWarnings("WeakerAccess")
    public static long writeAsNumpy(Pointer asNumpy, OutputStream writeTo,boolean closeFlush) throws IOException {
        if(closeFlush) {
            try(BufferedOutputStream bufferedOutputStream = new BufferedOutputStream(writeTo)) {
                WritableByteChannel channel = Channels.newChannel(writeTo);
                ByteBuffer byteBuffer = asNumpy.asByteBuffer();
                if(byteBuffer == null) {
                    throw new IllegalStateException("Unable to allocate numpy array byte buffer. Too large in size.");
                }
                int written = channel.write(asNumpy.asByteBuffer());
                if(written != asNumpy.capacity()) {
                    throw new IllegalStateException("Not all bytes were written! Original capacity " + asNumpy.capacity() + " but wrote " + written);
                }

                bufferedOutputStream.flush();
                return written;
            }
        } else {
            BufferedOutputStream bufferedOutputStream = new BufferedOutputStream(writeTo);
            WritableByteChannel channel = Channels.newChannel(bufferedOutputStream);

            int written = channel.write(asNumpy.asByteBuffer());
            if(written != asNumpy.capacity()) {
                throw new IllegalStateException("Not all bytes were written! Original capacity " + asNumpy.capacity() + " but wrote " + written);
            }

            bufferedOutputStream.flush();
            return written;
        }

    }



    /**
     * Writes an array to an output stream
     * @param arr the array to write
     * @param writeTo the output stream to write to
     * @return the number of bytes written
     */
    @SuppressWarnings("WeakerAccess")
    public static long writeAsNumpy(INDArray arr, OutputStream writeTo) throws IOException {
        return writeAsNumpy(arr,writeTo,true);
    }


    /**
     * Create from an in memory numpy pointer
     *
     * @param pointer the pointer to the
     *                numpy array
     * @return an ndarray created from the in memory
     * numpy pointer
     */
    @SuppressWarnings("WeakerAccess")
    public static INDArray createFromNpyPointer(Pointer pointer) {
        return INSTANCE.createFromNpyPointer(pointer);
    }



    /**
     * Create an INDArray from a given Numpy .npy file.
     *
     * @param file the file to create the ndarray from
     * @return the created ndarray
     */
    public static INDArray createFromNpyFile(@NonNull File file) {
        if (!file.exists())
            throw new IllegalArgumentException("File [" + file.getAbsolutePath() + "] doesn't exist");

        return INSTANCE.createFromNpyFile(file);
    }

    public static Map<String, INDArray> createFromNpzFile(File file) throws Exception{
        return INSTANCE.createFromNpzFile(file);
    }


    /**
     * Create a numpy array based on the passed in input stream
     * @param is the input stream to read
     * @return the loaded ndarray
     */
    @SuppressWarnings("unused")
    public static INDArray createNpyFromInputStream(@NonNull InputStream is,long lengthToRead) throws IOException {
        byte[] content = IOUtils.toByteArray(is,lengthToRead);
        return createNpyFromByteArray(content);
    }


    /**
     * Create a numpy array based on the passed in input stream
     * @param is the input stream to read
     * @return the loaded ndarray
     */
    @SuppressWarnings("unused")
    public static INDArray createNpyFromInputStream(@NonNull InputStream is) throws IOException {
        byte[] content = IOUtils.toByteArray(is);
        return createNpyFromByteArray(content);
    }


    /**
     * Create an {@link INDArray} from the given numpy input.<br>
     * The numpy input follows the format:
     * https://docs.scipy.org/doc/numpy-1.14.0/neps/npy-format.html
     *
     * @param input the input byte array with the npy format
     * @return the equivalent {@link INDArray}
     */
    public static INDArray createNpyFromByteArray(@NonNull byte[] input) {
        ByteBuffer byteBuffer = ByteBuffer.allocateDirect(input.length);
        byteBuffer.put(input);
        ((Buffer) byteBuffer).rewind();
        Pointer pointer = new Pointer(byteBuffer);
        return createFromNpyPointer(pointer);
    }

    /**
     * Converts an {@link INDArray} to a byte array
     * @param input the input array
     * @return the {@link INDArray} as a byte array
     * with the numpy format.
     * For more on the format, see: https://docs.scipy.org/doc/numpy-1.14.0/neps/npy-format.html
     */
    public static byte[] toNpyByteArray(INDArray input) {
        // The native buffer this copied out of was never freed, and a view or f-order array wrote the wrong
        // elements: the header and body are now copied straight into the result.
        INDArray source = BaseNativeNDArrayFactory.npySource(input);
        try {
            byte[] header = BaseNativeNDArrayFactory.npyHeader(source);
            long bodyBytes = source.length() * source.dataType().width();
            long total = header.length + bodyBytes;
            if (total > Integer.MAX_VALUE - 8)
                throw new IllegalArgumentException("The npy form of the array is " + total
                        + " bytes, more than a byte array holds: use writeAsNumpy");
            byte[] ret = new byte[(int) total];
            System.arraycopy(header, 0, ret, 0, header.length);
            if (bodyBytes > 0)
                BaseNativeNDArrayFactory.npyBody(source).get(ret, header.length, (int) bodyBytes);
            return ret;
        } finally {
            if (source != input)
                source.close();
        }
    }



    /**
     * FIXED: Create an {@link INDArray} from a flatbuffers {@link FlatArray}.
     * Corrects rank detection, shape info construction, extras calculation,
     * and bypasses native shape buffer creation for scalars.
     *
     * @param array the FlatArray to create the {@link INDArray} from
     * @return the created {@link INDArray}
     */
    public static INDArray createFromFlatArray(FlatArray array) {
        if (array == null) {
            log.warn("Input FlatArray is null, returning null.");
            return null;
        }

        // --- 1. Extract and Validate DataType ---
        byte faDtype = array.dtype();
        DataType dtype;
        try {
            dtype = FlatBuffersMapper.getDataTypeFromByte(faDtype);
        } catch (Exception e) {
            log.error("Failed to map DataType from FlatArray dtype byte: {}", faDtype, e);
            throw new RuntimeException("Invalid DataType encountered in FlatArray during deserialization", e);
        }
        Preconditions.checkNotNull(dtype, "DataType resolved to null from FlatArray byte: %s", faDtype);
        Preconditions.checkState(dtype != DataType.UNKNOWN && dtype != DataType.COMPRESSED,
                "Cannot create INDArray from FlatArray with UNKNOWN or COMPRESSED DataType: %s", dtype);


        int shapeInfoLength = array.shapeLength();
        long[] shapeBuffer = new long[shapeInfoLength];
        for(int i = 0; i < shapeInfoLength; i++) {
            shapeBuffer[i] = array.shape(i);
        }
        long[] shape = new long[(int) shapeBuffer[0]];
        // --- 2. Extract Rank and Shape ---
        long rank = shapeBuffer[0];
        long length = 1;
        for(int i = 0; i < rank; i++) {
            length *= shapeBuffer[i + 1];
            shape[i] = shapeBuffer[i + 1];
        }

        // --- 7. Create ND4J Shape Info Buffer ---
        DataBuffer shapeInfoBuffer = Nd4j.createBufferDetached(shapeBuffer);

        // --- 8. Check for empty array ---
        // Empty arrays are serialized with buffer = 0 and have the empty flag in shape info
        if (Shape.isEmpty(shapeBuffer)) {
            // Return an empty array of the correct data type
            return Nd4j.empty(dtype);
        }

        // --- 9. Get and Process Data Buffer ---
        java.nio.ByteBuffer bb = array.bufferAsByteBuffer();
        DataBuffer dataBuffer;

        if (bb == null) {
            log.warn("FlatArray data buffer is null for non-empty shape {}. Creating uninitialized buffer.", Arrays.toString(shape));
            dataBuffer = Nd4j.createBuffer(dtype, length, false);
        } else {
            java.nio.ByteOrder dataByteBufferOrder = FlatBuffersMapper.getOrderFromByte(array.byteOrder());
            // String types have variable-width elements: sizeOfDataType's 1 for them is their buffers' byte
            // addressing, not an element width, so use 0 to skip the size-based expectedBytes check (the ternary
            // below falls back to bufLen when 0).
            int bytesPerElement = StringStorage.isStringType(dtype) ? 0 : Nd4j.sizeOfDataType(dtype);
            int bufLen = array.bufferLength();
            long expectedBytes = (bytesPerElement > 0) ? length * bytesPerElement : bufLen;

            if (bufLen < expectedBytes) {
                log.warn("FlatArray buffer length ({}) is less than expected ({}) for shape {} and dtype {}. Data may be incomplete.",
                        bufLen, expectedBytes, Arrays.toString(shape), dtype);
            }

            // Read bytes from the FlatBuffer source buffer
            // FlatBuffer's bufferAsByteBuffer returns a slice with position=0, limit=bufLen
            // Use bufLen as the authoritative size
            byte[] bytes = new byte[bufLen];
            if (bb.remaining() >= bufLen) {
                bb.get(bytes, 0, bufLen);
            } else {
                // Buffer might have wrong position, try resetting
                bb.position(0);
                if (bb.remaining() >= bufLen) {
                    bb.get(bytes, 0, bufLen);
                } else {
                    // Read whatever is available
                    int available = bb.remaining();
                    bb.get(bytes, 0, available);
                    log.warn("FlatBuffer bb.remaining() ({}) is less than bufLen ({}). Read {} bytes.", available, bufLen, available);
                }
            }

            // String arrays: the serialized bytes are the raw string storage (StringStorage layout: offset header +
            // code units), and numWords (= number of strings) must be kept so getString(index) works. Storage is
            // read in host order, as toFlatArray() writes it (older writers marked it BE while holding host order).
            if (StringStorage.isStringType(dtype)) {
                try {
                    StringStorage.checkStorage(bytes, length, dtype);
                    dataBuffer = Nd4j.getDataBufferFactory().createStringBuffer(bytes, length, dtype);
                } catch (Exception e) {
                    log.error("Error creating {} DataBuffer for shape {}", dtype, Arrays.toString(shape), e);
                    throw new RuntimeException("Failed to create " + dtype + " data buffer from FlatArray", e);
                }
            } else {
                // Create a direct buffer in native order for the native code
                java.nio.ByteBuffer direct = ByteBuffer.allocateDirect(bufLen);
                direct.order(java.nio.ByteOrder.nativeOrder());  // Native order for native code

                // If byte orders differ, we need to convert the data
                if (dataByteBufferOrder != java.nio.ByteOrder.nativeOrder()) {
                    // Read values in source order and write in native order
                    java.nio.ByteBuffer srcBuf = java.nio.ByteBuffer.wrap(bytes).order(dataByteBufferOrder);
                    switch (dtype) {
                        case DOUBLE:
                            java.nio.DoubleBuffer srcDouble = srcBuf.asDoubleBuffer();
                            java.nio.DoubleBuffer dstDouble = direct.asDoubleBuffer();
                            while (srcDouble.hasRemaining()) {
                                dstDouble.put(srcDouble.get());
                            }
                            break;
                        case FLOAT:
                            java.nio.FloatBuffer srcFloat = srcBuf.asFloatBuffer();
                            java.nio.FloatBuffer dstFloat = direct.asFloatBuffer();
                            while (srcFloat.hasRemaining()) {
                                dstFloat.put(srcFloat.get());
                            }
                            break;
                        case LONG:
                            java.nio.LongBuffer srcLong = srcBuf.asLongBuffer();
                            java.nio.LongBuffer dstLong = direct.asLongBuffer();
                            while (srcLong.hasRemaining()) {
                                dstLong.put(srcLong.get());
                            }
                            break;
                        case INT:
                            java.nio.IntBuffer srcInt = srcBuf.asIntBuffer();
                            java.nio.IntBuffer dstInt = direct.asIntBuffer();
                            while (srcInt.hasRemaining()) {
                                dstInt.put(srcInt.get());
                            }
                            break;
                        case SHORT:
                        case HALF:
                        case BFLOAT16:
                            java.nio.ShortBuffer srcShort = srcBuf.asShortBuffer();
                            java.nio.ShortBuffer dstShort = direct.asShortBuffer();
                            while (srcShort.hasRemaining()) {
                                dstShort.put(srcShort.get());
                            }
                            break;
                        default:
                            // For single-byte types, byte order doesn't matter
                            direct.put(bytes);
                            break;
                    }
                } else {
                    // Same byte order, just copy
                    direct.put(bytes);
                }
                direct.rewind();

                // Create DataBuffer from the direct buffer
                try {
                    dataBuffer = Nd4j.createBuffer(direct, dtype, (int) length);
                } catch (Exception e) {
                    log.error("Error creating DataBuffer from ByteBuffer for dtype {} shape {}", dtype, Arrays.toString(shape), e);
                    throw new RuntimeException("Failed to create data buffer from FlatArray ByteBuffer", e);
                }
            }
        }

        // --- 10. Create final INDArray ---
        // Use the validated shapeInfoBuffer and the created dataBuffer.
        // Offset within the new dataBuffer is 0.
        // String storage holds C-order element i in slot i whatever order its writer recorded (ADR 0198): an array
        // saved with 'f' strides is read with the dense 'c' strides of its shape, which keep every value it held.
        DataBuffer resultShapeInfo = StringStorage.isStringType(dtype)
                ? Shape.allocationShapeInfo(shapeInfoBuffer) : shapeInfoBuffer;
        INDArray result = Nd4j.createArrayFromShapeBuffer(dataBuffer, resultShapeInfo);

        return result;
    }
    public static DataType defaultFloatingPointType() {
        return defaultFloatingPointDataType.get();
    }

    public static boolean isPrecisionBoostAllowed() {
        return false;
    }


    public static INDArray scalar(@NonNull String string) {
        //noinspection RedundantArrayCreation
        return create(Collections.singletonList(string), new long[0]);
    }

    public static INDArray create(@NonNull String... strings) {
        return create(Arrays.asList(strings), new long[]{strings.length}, Nd4j.order());
    }

    public static INDArray create(@NonNull Collection<String> strings, long... shape) {
        return create(strings, shape, Nd4j.order());
    }

    public static INDArray create(@NonNull Collection<String> strings, long[] shape, char order) {
        return INSTANCE.create(strings, shape, order);
    }

///////////////////

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with DOUBLE data type
     */
    public static INDArray createFromArray(double... array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        if(array.length == 0)
            return Nd4j.empty(DataType.DOUBLE);
        long[] shape = new long[]{array.length};
        return create(array, shape, ArrayUtil.calcStrides(shape), 'c', DataType.DOUBLE);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with FLOAT data type
     */
    public static INDArray createFromArray(float... array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        if(array.length == 0)
            return Nd4j.empty(DataType.FLOAT);
        long[] shape = new long[]{array.length};
        return create(array, shape, ArrayUtil.calcStrides(shape), 'c', DataType.FLOAT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with INT32 data type
     */
    public static INDArray createFromArray(int... array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        if(array.length == 0)
            return Nd4j.empty(DataType.INT);
        long[] shape = new long[]{array.length};
        return create(array, shape, ArrayUtil.calcStrides(shape), 'c', DataType.INT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with INT16 data type
     */
    public static INDArray createFromArray(short... array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        if(array.length == 0)
            return Nd4j.empty(DataType.SHORT);
        long[] shape = new long[]{array.length};
        return create(array, shape, ArrayUtil.calcStrides(shape), 'c', DataType.SHORT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with INT8 data type
     */
    public static INDArray createFromArray(byte... array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        if(array.length == 0)
            return Nd4j.empty(DataType.BYTE);
        long[] shape = new long[]{array.length};
        return create(array, shape, ArrayUtil.calcStrides(shape), 'c', DataType.BYTE);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with INT64 data type
     */
    public static INDArray createFromArray(long... array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        if(array.length == 0)
            return Nd4j.empty(DataType.LONG);
        long[] shape = new long[]{array.length};
        return create(array, shape, ArrayUtil.calcStrides(shape), 'c', DataType.LONG);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with BOOL data type
     */
    public static INDArray createFromArray(boolean... array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        if(array.length == 0)
            return Nd4j.empty(DataType.BOOL);
        long[] shape = new long[]{array.length};
        return create(array, shape, ArrayUtil.calcStrides(shape), 'c', DataType.BOOL);
    }

///////////////////

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with DOUBLE data type
     */
    public static INDArray createFromArray(double[][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0)
            return Nd4j.empty(DataType.DOUBLE);
        long[] shape = new long[]{array.length, array[0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.DOUBLE);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with FLOAT data type
     */
    public static INDArray createFromArray(float[][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0)
            return Nd4j.empty(DataType.FLOAT);
        long[] shape = new long[]{array.length, array[0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.FLOAT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with INT64 data type
     */
    public static INDArray createFromArray(long[][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0)
            return Nd4j.empty(DataType.LONG);
        long[] shape = new long[]{array.length, array[0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.LONG);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with INT32 data type
     */
    public static INDArray createFromArray(int[][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0)
            return Nd4j.empty(DataType.INT);
        long[] shape = new long[]{array.length, array[0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.INT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with INT16 data type
     */
    public static INDArray createFromArray(short[][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0)
            return Nd4j.empty(DataType.SHORT);
        long[] shape = new long[]{array.length, array[0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.SHORT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with INT8 data type
     */
    public static INDArray createFromArray(byte[][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0)
            return Nd4j.empty(DataType.BYTE);
        long[] shape = new long[]{array.length, array[0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.BYTE);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with BOOL data type
     */
    public static INDArray createFromArray(boolean[][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0)
            return Nd4j.empty(DataType.BOOL);

        long[] shape = new long[]{array.length, array[0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.BOOL);
    }

///////////////////

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with DOUBLE data type
     */
    public static INDArray createFromArray(double[][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0)
            return Nd4j.empty(DataType.DOUBLE);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.DOUBLE);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with FLOAT data type
     */
    public static INDArray createFromArray(float[][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0)
            return Nd4j.empty(DataType.FLOAT);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.FLOAT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with INT64 data type
     */
    public static INDArray createFromArray(long[][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0)
            return Nd4j.empty(DataType.LONG);

        long[] shape = new long[]{array.length, array[0].length, array[0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.LONG);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with INT32 data type
     */
    public static INDArray createFromArray(int[][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0)
            return Nd4j.empty(DataType.INT);

        long[] shape = new long[]{array.length, array[0].length, array[0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.INT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with INT16 data type
     */
    public static INDArray createFromArray(short[][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0)
            return Nd4j.empty(DataType.SHORT);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.SHORT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with INT8 data type
     */
    public static INDArray createFromArray(byte[][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0)
            return Nd4j.empty(DataType.BYTE);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.BYTE);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with BOOL data type
     */
    public static INDArray createFromArray(boolean[][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0)
            return Nd4j.empty(DataType.BOOL);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.BOOL);
    }

///////////////////

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with DOUBLE data type
     */
    public static INDArray createFromArray(double[][][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0 || array[0][0][0].length == 0)
            return Nd4j.empty(DataType.DOUBLE);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length, array[0][0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.DOUBLE);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with FLOAT data type
     */
    public static INDArray createFromArray(float[][][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0 || array[0][0][0].length == 0)
            return Nd4j.empty(DataType.FLOAT);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length, array[0][0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.FLOAT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with INT64 data type
     */
    public static INDArray createFromArray(long[][][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0 || array[0][0][0].length == 0)
            return Nd4j.empty(DataType.LONG);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length, array[0][0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.LONG);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with INT32 data type
     */
    public static INDArray createFromArray(int[][][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0 || array[0][0][0].length == 0)
            return Nd4j.empty(DataType.INT);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length, array[0][0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.INT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with INT16 data type
     */
    public static INDArray createFromArray(short[][][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0 || array[0][0][0].length == 0)
            return Nd4j.empty(DataType.SHORT);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length, array[0][0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.SHORT);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with INT8 data type
     */
    public static INDArray createFromArray(byte[][][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0 || array[0][0][0].length == 0)
            return Nd4j.empty(DataType.BYTE);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length, array[0][0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.BYTE);
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with BOOL data type
     */
    public static INDArray createFromArray(boolean[][][][] array) {
        Preconditions.checkNotNull(array, "Cannot create INDArray from null Java array");
        ArrayUtil.assertNotRagged(array);
        if(array.length == 0 || array[0].length == 0 || array[0][0].length == 0 || array[0][0][0].length == 0)
            return Nd4j.empty(DataType.BOOL);
        long[] shape = new long[]{array.length, array[0].length, array[0][0].length, array[0][0][0].length};
        return create(ArrayUtil.flatten(array), shape, ArrayUtil.calcStrides(shape), 'c', DataType.BOOL);
    }

    public static synchronized DeallocatorService getDeallocatorService() {
        if (deallocatorService == null)
            deallocatorService = new DeallocatorService();

        return deallocatorService;
    }

///////////////////

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with DOUBLE data type
     */
    public static INDArray createFromArray(Double[] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with FLOAT data type
     */
    public static INDArray createFromArray(Float[] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with INT32 data type
     */
    public static INDArray createFromArray(Integer[] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with INT16 data type
     */
    public static INDArray createFromArray(Short[] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with INT8 data type
     */
    public static INDArray createFromArray(Byte[] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with INT64 data type
     */
    public static INDArray createFromArray(Long[] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 1D INDArray with BOOL data type
     */
    public static INDArray createFromArray(Boolean[] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

///////////////////

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with DOUBLE data type
     */
    public static INDArray createFromArray(Double[][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with FLOAT data type
     */
    public static INDArray createFromArray(Float[][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with INT32 data type
     */
    public static INDArray createFromArray(Integer[][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with INT16 data type
     */
    public static INDArray createFromArray(Short[][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with INT8 data type
     */
    public static INDArray createFromArray(Byte[][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with INT64 data type
     */
    public static INDArray createFromArray(Long[][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 2D INDArray with BOOL data type
     */
    public static INDArray createFromArray(Boolean[][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

///////////////////

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with DOUBLE data type
     */
    public static INDArray createFromArray(Double[][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with FLOAT data type
     */
    public static INDArray createFromArray(Float[][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with INT32 data type
     */
    public static INDArray createFromArray(Integer[][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with INT16 data type
     */
    public static INDArray createFromArray(Short[][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with INT8 data type
     */
    public static INDArray createFromArray(Byte[][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with INT64 data type
     */
    public static INDArray createFromArray(Long[][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 3D INDArray with BOOL data type
     */
    public static INDArray createFromArray(Boolean[][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

///////////////////

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with DOUBLE data type
     */
    public static INDArray createFromArray(Double[][][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with FLOAT data type
     */
    public static INDArray createFromArray(Float[][][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with INT32 data type
     */
    public static INDArray createFromArray(Integer[][][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with INT16 data type
     */
    public static INDArray createFromArray(Short[][][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with INT8 data type
     */
    public static INDArray createFromArray(Byte[][][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with INT64 data type
     */
    public static INDArray createFromArray(Long[][][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    /**
     * This method creates INDArray from provided jvm array
     * @param array jvm array
     * @return 4D INDArray with BOOL data type
     */
    public static INDArray createFromArray(Boolean[][][][] array) {
        return createFromArray(ArrayUtil.toPrimitives(array));
    }

    public static boolean isExperimentalMode() {
        return getExecutioner().isExperimentalMode();
    }

    /**
     * Execute the operation and return the result
     *
     * @param op the operation to execute
     */
    public static INDArray exec(Op op){
        return getExecutioner().exec(op);
    }

    public static INDArray exec(Op op, OpContext context) {
        return getExecutioner().exec(op, context);
    }




    /**
     * Execute the operation and return the result.
     * If a GraphScope is active on this thread, the op will be recorded
     * into the hidden SameDiff graph instead of being executed eagerly.
     *
     * @param op the operation to execute
     */
    public static INDArray[] exec(CustomOp op) {
        GraphScope scope = GraphScope.active();
        if (scope != null) {
            return scope.recordOp(op);
        }
        return getExecutioner().exec(op);
    }

    /**
     * Execute the operation and return the result.
     * If a GraphScope is active on this thread, the op will be recorded
     * into the hidden SameDiff graph instead of being executed eagerly.
     *
     * @param op the operation to execute
     */
    public static INDArray[] exec(CustomOp op, OpContext context) {
        GraphScope scope = GraphScope.active();
        if (scope != null) {
            return scope.recordOp(op);
        }
        return getExecutioner().exec(op, context);
    }

    /**
     * Create a new GraphScope for tracing Nd4j operations into a compiled graph.
     *
     * Usage:
     * <pre>
     * try (GraphScope scope = Nd4j.graphScope()) {
     *     scope.begin();
     *     INDArray mm = Nd4j.matmul(a, b);
     *     INDArray out = Nd4j.nn.relu(mm);
     *     scope.end();
     * }
     * </pre>
     *
     * @return a new GraphScope
     */
    public static GraphScope graphScope() {
        return new GraphScope();
    }

    /**
     * Compile a reusable graph function. The function is traced on first execution,
     * compiled into a DSP plan, and replayed on subsequent calls.
     *
     * Usage:
     * <pre>
     * CompiledGraphFunction fn = Nd4j.compile(2, inputs -&gt; {
     *     INDArray mm = Nd4j.matmul(inputs[0], inputs[1]);
     *     return new INDArray[]{Nd4j.nn.relu(mm)};
     * });
     * INDArray[] result = fn.execute(a, b);
     * </pre>
     *
     * @param numInputs the number of input arrays the function expects
     * @param fn the graph function to compile
     * @return a compiled graph function that can be executed repeatedly
     */
    public static CompiledGraphFunction compile(int numInputs, GraphFunction fn) {
        return new CompiledGraphFunction(fn, numInputs);
    }

}
