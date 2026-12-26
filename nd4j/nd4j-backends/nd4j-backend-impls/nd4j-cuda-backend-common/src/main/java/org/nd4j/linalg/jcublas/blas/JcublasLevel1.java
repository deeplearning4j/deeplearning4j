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

package org.nd4j.linalg.jcublas.blas;

import lombok.val;
import org.bytedeco.javacpp.*;
import org.nd4j.common.base.Preconditions;
import org.nd4j.jita.allocator.Allocator;
import org.nd4j.jita.allocator.impl.AtomicAllocator;
import org.nd4j.jita.allocator.pointers.cuda.cublasHandle_t;
import org.nd4j.linalg.api.blas.impl.BaseLevel1;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.ops.executioner.OpExecutionerUtil;
import org.nd4j.linalg.api.ops.impl.reduce.same.ASum;
import org.nd4j.linalg.api.ops.impl.reduce3.Dot;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy;
import org.nd4j.linalg.factory.DataTypeValidation;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.jcublas.CublasPointer;
import org.nd4j.linalg.jcublas.context.CudaContext;
import org.nd4j.linalg.jcublas.ops.executioner.CudaExecutioner;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.Nd4jBlas;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * @author Adam Gibson
 */
public class JcublasLevel1 extends BaseLevel1 {
    private Allocator allocator = AtomicAllocator.getInstance();
    private Nd4jBlas nd4jBlas = (Nd4jBlas) Nd4j.factory().blas();
    private NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
    private static Logger logger = LoggerFactory.getLogger(JcublasLevel1.class);

    @Override
    protected float sdsdot(long N, float alpha, INDArray X, int incX, INDArray Y, int incY) {
        throw new UnsupportedOperationException();
    }

    @Override
    protected double dsdot(long N, INDArray X, int incX, INDArray Y, int incY) {
        throw new UnsupportedOperationException();
    }


    @Override
    protected float hdot(long N, INDArray X, int incX, INDArray Y, int incY) {
        DataTypeValidation.assertSameDataType(X, Y);
        //        CudaContext ctx = allocator.getFlowController().prepareAction(null, X, Y);

        float ret = 1f;

        //        CublasPointer xCPointer = new CublasPointer(X, ctx);
        //        CublasPointer yCPointer = new CublasPointer(Y, ctx);

        val dot = new Dot(X, Y);
        Nd4j.getExecutioner().exec(dot);

        ret = dot.getFinalResult().floatValue();
        return ret;
    }

    private static boolean isSafeForBlas(long N, INDArray arr, int inc) {
        if (inc <= 0 || N <= 0 || arr == null || arr.data() == null) {
            return false;
        }
        // A 1D BLAS stride only traverses all N elements correctly when arr is 1D/vector
        // or contiguous with default strides for its shape (never a multi-dim strided slice).
        if (arr.rank() > 1 && !arr.isVector() && !Shape.hasDefaultStridesForShape(arr)) {
            return false;
        }
        long maxIndex = arr.offset() + (N - 1) * (long) inc;
        return maxIndex < arr.data().length();
    }

    private static boolean isSafePairForBlas(long N, INDArray X, int incX, INDArray Y, int incY) {
        if (!isSafeForBlas(N, X, incX) || !isSafeForBlas(N, Y, incY)) {
            return false;
        }
        if (X.rank() > 1 && !X.isVector() && X.ordering() != Y.ordering()) {
            return false;
        }
        return true;
    }

    @Override
    protected float sdot(long N, INDArray X, int incX, INDArray Y, int incY) {
        Preconditions.checkArgument(X.dataType() == DataType.FLOAT, "Float dtype expected");

        DataTypeValidation.assertSameDataType(X, Y);

        if (!isSafePairForBlas(N, X, incX, Y, incY)) {
            val dot = new Dot(X, Y);
            Nd4j.getExecutioner().exec(dot);
            return dot.getFinalResult().floatValue();
        }

        Nd4j.getExecutioner().push();

        val ctx = allocator.getFlowController().prepareAction(null, X, Y);

        float ret = 1f;

        val xCPointer = new CublasPointer(X, ctx);
        val yCPointer = new CublasPointer(Y, ctx);

        val handle = ctx.getCublasHandle();
        synchronized (handle) {
            // Account for view offset: CublasPointer returns the base of the buffer.
            // Views (e.g. getRow()) have a non-zero offset into that buffer.
            FloatPointer xDevPtr = new FloatPointer(xCPointer.getDevicePointer()).position(X.offset());
            FloatPointer yDevPtr = new FloatPointer(yCPointer.getDevicePointer()).position(Y.offset());

            val resultPointer = new FloatPointer(0.0f);
            int result = nativeOps.cudaBlasSdot(handle, ctx.getCublasStream(), (int) N,
                    xDevPtr, incX, yDevPtr, incY, resultPointer);

            if (result != 0)
                throw new IllegalStateException("cublasSdot_v2 failed. Error code: " + result);

            ret = resultPointer.get();
        }

        allocator.registerAction(ctx, null, X, Y);

        return ret;
    }

    @Override
    protected float hdot(long N, DataBuffer X, int offsetX, int incX, DataBuffer Y, int offsetY, int incY) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected float sdot(long N, DataBuffer X, int offsetX, int incX, DataBuffer Y, int offsetY, int incY) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected double ddot(long N, INDArray X, int incX, INDArray Y, int incY) {
        Preconditions.checkArgument(X.dataType() == DataType.DOUBLE, "Double dtype expected");

        if (!isSafePairForBlas(N, X, incX, Y, incY)) {
            val dot = new Dot(X, Y);
            Nd4j.getExecutioner().exec(dot);
            return dot.getFinalResult().doubleValue();
        }

        Nd4j.getExecutioner().push();

        double ret;
        val ctx = allocator.getFlowController().prepareAction(null, X, Y);

        val xCPointer = new CublasPointer(X, ctx);
        val yCPointer = new CublasPointer(Y, ctx);

        val handle = ctx.getCublasHandle();
        synchronized (handle) {
            // Account for view offset: CublasPointer returns the base of the buffer.
            // Views (e.g. getRow()) have a non-zero offset into that buffer.
            DoublePointer xDevPtr = new DoublePointer(xCPointer.getDevicePointer()).position(X.offset());
            DoublePointer yDevPtr = new DoublePointer(yCPointer.getDevicePointer()).position(Y.offset());

            val resultPointer = new DoublePointer(0.0);
            int result = nativeOps.cudaBlasDdot(handle, ctx.getCublasStream(), (int) N,
                    xDevPtr, incX, yDevPtr, incY, resultPointer);
            if (result != 0)
                throw new IllegalStateException("cublasDdot_v2 failed. Error code: " + result);
            ret = resultPointer.get();
        }

        allocator.registerAction(ctx, null, X, Y);

        return ret;
    }

    @Override
    protected double ddot(long N, DataBuffer X, int offsetX, int incX, DataBuffer Y, int offsetY, int incY) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected float snrm2(long N, INDArray X, int incX) {
        Preconditions.checkArgument(X.dataType() == DataType.FLOAT, "Float dtype expected");

        Nd4j.getExecutioner().push();


        CudaContext ctx = allocator.getFlowController().prepareAction(null, X);
        float ret;

        CublasPointer cAPointer = new CublasPointer(X, ctx);

        cublasHandle_t handle = ctx.getCublasHandle();
        synchronized (handle) {
            FloatPointer xDevPtr = new FloatPointer(cAPointer.getDevicePointer()).position(X.offset());
            FloatPointer resultPointer = new FloatPointer(0.0f);
            nativeOps.cudaBlasSnrm2(handle, ctx.getCublasStream(), (int) N, xDevPtr, incX,
                    resultPointer);
            ret = resultPointer.get();
        }

        allocator.registerAction(ctx, null, X);

        return ret;
    }

    @Override
    protected float hasum(long N, INDArray X, int incX) {

        val asum = new ASum(X);
        Nd4j.getExecutioner().exec(asum);

        float ret = asum.getFinalResult().floatValue();

        return ret;
    }

    @Override
    protected float sasum(long N, INDArray X, int incX) {
        ASum asum = new ASum(X);
        Nd4j.getExecutioner().exec(asum);

        float ret = asum.getFinalResult().floatValue();

        return ret;
    }

    @Override
    protected float hasum(long N, DataBuffer X, int offsetX, int incX) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected float sasum(long N, DataBuffer X, int offsetX, int incX) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected double dnrm2(long N, INDArray X, int incX) {
        Preconditions.checkArgument(X.dataType() == DataType.DOUBLE, "Double dtype expected");

        Nd4j.getExecutioner().push();

        double ret;

        CudaContext ctx = allocator.getFlowController().prepareAction(null, X);

        CublasPointer cAPointer = new CublasPointer(X, ctx);

        cublasHandle_t handle = ctx.getCublasHandle();
        synchronized (handle) {
            DoublePointer xDevPtr = new DoublePointer(cAPointer.getDevicePointer()).position(X.offset());
            DoublePointer resultPointer = new DoublePointer(0.0f);
            nativeOps.cudaBlasDnrm2(handle, ctx.getCublasStream(), (int) N, xDevPtr, incX,
                    resultPointer);
            ret = resultPointer.get();
        }

        allocator.registerAction(ctx, null, X);

        return ret;
    }

    @Override
    protected double dasum(long N, INDArray X, int incX) {
        ASum asum = new ASum(X);
        Nd4j.getExecutioner().exec(asum);

        double ret = asum.getFinalResult().doubleValue();

        return ret;
    }

    @Override
    protected double dasum(long N, DataBuffer X, int offsetX, int incX) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected int isamax(long N, INDArray X, int incX) {
        Preconditions.checkArgument(X.dataType() == DataType.FLOAT, "Float dtype expected");

        Nd4j.getExecutioner().push();

        CudaContext ctx = allocator.getFlowController().prepareAction(null, X);
        int ret2;

        CublasPointer xCPointer = new CublasPointer(X, ctx);

        cublasHandle_t handle = ctx.getCublasHandle();
        synchronized (handle) {
            FloatPointer xDevPtr = new FloatPointer(xCPointer.getDevicePointer()).position(X.offset());
            IntPointer resultPointer = new IntPointer(new int[] {0});
            nativeOps.cudaBlasIsamax(handle, ctx.getCublasStream(), (int) N, xDevPtr, incX,
                    resultPointer);
            ret2 = resultPointer.get();
        }
        allocator.registerAction(ctx, null, X);

        return ret2 - 1;
    }

    @Override
    protected int isamax(long N, DataBuffer X, int offsetX, int incX) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected int idamax(long N, INDArray X, int incX) {
        Preconditions.checkArgument(X.dataType() == DataType.DOUBLE, "Double dtype expected");

        Nd4j.getExecutioner().push();

        CudaContext ctx = allocator.getFlowController().prepareAction(null, X);
        int ret2;

        CublasPointer xCPointer = new CublasPointer(X, ctx);

        cublasHandle_t handle = ctx.getCublasHandle();
        synchronized (handle) {
            DoublePointer xDevPtr = new DoublePointer(xCPointer.getDevicePointer()).position(X.offset());
            IntPointer resultPointer = new IntPointer(new int[] {0});
            nativeOps.cudaBlasIdamax(handle, ctx.getCublasStream(), (int) N, xDevPtr, incX,
                    resultPointer);
            ret2 = resultPointer.get();
        }

        allocator.registerAction(ctx, null, X);

        return ret2 - 1;
    }

    @Override
    protected int idamax(long N, DataBuffer X, int offsetX, int incX) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected void sswap(long N, INDArray X, int incX, INDArray Y, int incY) {
        Preconditions.checkArgument(X.dataType() == DataType.FLOAT, "Float dtype expected");

        Nd4j.getExecutioner().push();

        CudaContext ctx = allocator.getFlowController().prepareAction(Y, X);

        CublasPointer xCPointer = new CublasPointer(X, ctx);
        CublasPointer yCPointer = new CublasPointer(Y, ctx);

        cublasHandle_t handle = ctx.getCublasHandle();
        synchronized (handle) {
            FloatPointer xDevPtr = new FloatPointer(xCPointer.getDevicePointer()).position(X.offset());
            FloatPointer yDevPtr = new FloatPointer(yCPointer.getDevicePointer()).position(Y.offset());
            nativeOps.cudaBlasSswap(handle, ctx.getCublasStream(), (int) N, xDevPtr, incX,
                    yDevPtr, incY);
        }

        allocator.registerAction(ctx, Y, X);
        OpExecutionerUtil.checkForAny(Y);
    }

    @Override
    protected void scopy(long N, INDArray X, int incX, INDArray Y, int incY) {
        Preconditions.checkArgument(X.dataType() == DataType.FLOAT, "Float dtype expected");

        Nd4j.getExecutioner().push();


        CudaContext ctx = allocator.getFlowController().prepareAction(Y, X);

        CublasPointer xCPointer = new CublasPointer(X, ctx);
        CublasPointer yCPointer = new CublasPointer(Y, ctx);

        cublasHandle_t handle = ctx.getCublasHandle();
        synchronized (handle) {
            FloatPointer xDevPtr = new FloatPointer(xCPointer.getDevicePointer()).position(X.offset());
            FloatPointer yDevPtr = new FloatPointer(yCPointer.getDevicePointer()).position(Y.offset());
            nativeOps.cudaBlasScopy(handle, ctx.getCublasStream(), (int) N, xDevPtr, incX,
                    yDevPtr, incY);
        }

        allocator.registerAction(ctx, Y, X);
        OpExecutionerUtil.checkForAny(Y);
    }

    @Override
    protected void scopy(long N, DataBuffer x, int offsetX, int incrX, DataBuffer y, int offsetY, int incrY) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected void saxpy(long N, float alpha, INDArray X, int incX, INDArray Y, int incY) {
        //Preconditions.checkArgument(X.dataType() == DataType.FLOAT, "Float dtype expected");

        //        CudaContext ctx = allocator.getFlowController().prepareAction(Y, X);
        Nd4j.getExecutioner().exec(new Axpy(X, Y, Y, alpha));

        OpExecutionerUtil.checkForAny(Y);
    }

    @Override
    protected void haxpy(long N, float alpha, INDArray X, int incX, INDArray Y, int incY) {
        Nd4j.getExecutioner().exec(new Axpy(X, Y, Y, alpha));

        OpExecutionerUtil.checkForAny(Y);
    }

    @Override
    protected void haxpy(long N, float alpha, DataBuffer x, int offsetX, int incrX, DataBuffer y, int offsetY,
                    int incrY) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected void saxpy(long N, float alpha, DataBuffer x, int offsetX, int incrX, DataBuffer y, int offsetY,
                    int incrY) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected void dswap(long N, INDArray X, int incX, INDArray Y, int incY) {

        Nd4j.getExecutioner().push();

        CudaContext ctx = allocator.getFlowController().prepareAction(Y, X);

        CublasPointer xCPointer = new CublasPointer(X, ctx);
        CublasPointer yCPointer = new CublasPointer(Y, ctx);

        cublasHandle_t handle = ctx.getCublasHandle();
        synchronized (handle) {
            DoublePointer xDevPtr = new DoublePointer(xCPointer.getDevicePointer()).position(X.offset());
            DoublePointer yDevPtr = new DoublePointer(yCPointer.getDevicePointer()).position(Y.offset());
            nativeOps.cudaBlasDswap(handle, ctx.getCublasStream(), (int) N, xDevPtr, incX,
                    yDevPtr, incY);
        }

        allocator.registerAction(ctx, Y, X);

        OpExecutionerUtil.checkForAny(Y);
    }

    @Override
    protected void dcopy(long N, INDArray X, int incX, INDArray Y, int incY) {
        Nd4j.getExecutioner().push();

        CudaContext ctx = allocator.getFlowController().prepareAction(Y, X);

        CublasPointer xCPointer = new CublasPointer(X, ctx);
        CublasPointer yCPointer = new CublasPointer(Y, ctx);

        cublasHandle_t handle = ctx.getCublasHandle();
        synchronized (handle) {
            DoublePointer xDevPtr = new DoublePointer(xCPointer.getDevicePointer()).position(X.offset());
            DoublePointer yDevPtr = new DoublePointer(yCPointer.getDevicePointer()).position(Y.offset());
            nativeOps.cudaBlasDcopy(handle, ctx.getCublasStream(), (int) N, xDevPtr, incX,
                    yDevPtr, incY);
        }

        allocator.registerAction(ctx, Y, X);

        OpExecutionerUtil.checkForAny(Y);
    }

    @Override
    protected void dcopy(long N, DataBuffer x, int offsetX, int incrX, DataBuffer y, int offsetY, int incrY) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected void daxpy(long N, double alpha, INDArray X, int incX, INDArray Y, int incY) {
        //CudaContext ctx = allocator.getFlowController().prepareAction(Y, X);


        //    logger.info("incX: {}, incY: {}, N: {}, X.length: {}, Y.length: {}", incX, incY, N, X.length(), Y.length());

        Nd4j.getExecutioner().exec(new Axpy(X, Y, Y, alpha));

        OpExecutionerUtil.checkForAny(Y);
    }

    @Override
    protected void daxpy(long N, double alpha, DataBuffer x, int offsetX, int incrX, DataBuffer y, int offsetY,
                    int incrY) {
        throw new UnsupportedOperationException("not yet implemented");
    }

    @Override
    protected void srotg(float a, float b, float c, float s) {
        throw new UnsupportedOperationException();

    }

    @Override
    protected void srotmg(float d1, float d2, float b1, float b2, INDArray P) {
        throw new UnsupportedOperationException();

    }

    @Override
    protected void srot(long N, INDArray X, int incX, INDArray Y, int incY, float c, float s) {
        throw new UnsupportedOperationException();

    }

    @Override
    protected void srotm(long N, INDArray X, int incX, INDArray Y, int incY, INDArray P) {
        throw new UnsupportedOperationException();

    }

    @Override
    protected void drotg(double a, double b, double c, double s) {
        throw new UnsupportedOperationException();

    }

    @Override
    protected void drotmg(double d1, double d2, double b1, double b2, INDArray P) {
        throw new UnsupportedOperationException();

    }

    @Override
    protected void drot(long N, INDArray X, int incX, INDArray Y, int incY, double c, double s) {
        throw new UnsupportedOperationException();

    }

    @Override
    protected void drotm(long N, INDArray X, int incX, INDArray Y, int incY, INDArray P) {
        throw new UnsupportedOperationException();

    }

    @Override
    protected void sscal(long N, float alpha, INDArray X, int incX) {
        Preconditions.checkArgument(X.dataType() == DataType.FLOAT, "Float dtype expected");

        Nd4j.getExecutioner().push();

        CudaContext ctx = allocator.getFlowController().prepareAction(X);

        CublasPointer xCPointer = new CublasPointer(X, ctx);

        cublasHandle_t handle = ctx.getCublasHandle();
        synchronized (handle) {
            FloatPointer xDevPtr = new FloatPointer(xCPointer.getDevicePointer()).position(X.offset());
            nativeOps.cudaBlasSscal(handle, ctx.getCublasStream(), (int) N, alpha,
                    xDevPtr, incX);
        }

        allocator.registerAction(ctx, X);

        OpExecutionerUtil.checkForAny(X);
    }

    @Override
    protected void dscal(long N, double alpha, INDArray X, int incX) {
        Preconditions.checkArgument(X.dataType() == DataType.DOUBLE, "Double dtype expected");

        Nd4j.getExecutioner().push();

        CudaContext ctx = allocator.getFlowController().prepareAction(X);

        CublasPointer xCPointer = new CublasPointer(X, ctx);

        cublasHandle_t handle = ctx.getCublasHandle();
        synchronized (handle) {
            DoublePointer xDevPtr = new DoublePointer(xCPointer.getDevicePointer()).position(X.offset());
            nativeOps.cudaBlasDscal(handle, ctx.getCublasStream(), (int) N, alpha,
                    xDevPtr, incX);
        }

        allocator.registerAction(ctx, X);

        OpExecutionerUtil.checkForAny(X);
    }

    @Override
    public boolean supportsDataBufferL1Ops() {
        return false;
    }
}
