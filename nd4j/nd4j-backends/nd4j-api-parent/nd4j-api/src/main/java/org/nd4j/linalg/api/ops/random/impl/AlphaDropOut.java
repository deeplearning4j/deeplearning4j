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

package org.nd4j.linalg.api.ops.random.impl;

import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.random.BaseRandomOp;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class AlphaDropOut extends BaseRandomOp {

    private double p;
    private double a;
    private double alphaPrime;
    private double b;

    public AlphaDropOut() {

    }

    public AlphaDropOut(@NonNull INDArray x, double p, double alpha, double alphaPrime, double beta) {
        this(x, x, p, alpha, alphaPrime, beta);
    }

    public AlphaDropOut(SameDiff sameDiff, SDVariable input, double p, double alpha, double alphaPrime, double beta) {
        super(sameDiff, input);
        this.p = p;
        this.a = alpha;
        this.b = beta;
        this.alphaPrime = alphaPrime;
        this.extraArgs = new Object[] {p, a, b, alphaPrime};
    }

    /**
     * Same as {@link #AlphaDropOut(SameDiff, SDVariable, double, double, double, double)}, but with an
     * explicit output {@code DataType} -- {@code BaseRandomOp(SameDiff, SDVariable)} (the single-operand
     * constructor used above) sets {@code shape} from {@code input} but never {@code dataType}, so without
     * this overload every dtype row reaching this op silently ran {@code Nd4j.defaultFloatingPointType()}
     * instead of its own claimed dtype (see {@link #calculateOutputDataTypes} below, which now honours
     * this field instead of the inherited hardcoded-FLOAT default).
     */
    public AlphaDropOut(SameDiff sameDiff, SDVariable input, DataType dataType, double p, double alpha, double alphaPrime, double beta) {
        super(sameDiff, input);
        this.p = p;
        this.a = alpha;
        this.b = beta;
        this.alphaPrime = alphaPrime;
        this.extraArgs = new Object[] {p, a, b, alphaPrime};
        this.dataType = dataType;
    }

    public AlphaDropOut(@NonNull INDArray x, @NonNull INDArray z, double p, double alpha, double alphaPrime, double beta) {
        super(x,null,z);
        this.p = p;
        this.a = alpha;
        this.b = beta;
        this.alphaPrime = alphaPrime;
        this.extraArgs = new Object[] {p, a, b, alphaPrime};
    }

    @Override
    public int opNum() {
        return 12;
    }

    @Override
    public String opName() {
        return "alpha_dropout";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }

    @Override
    public List<DataBuffer> calculateOutputShape(OpContext oc) {
        return calculateOutputShape();
    }

    @Override
    public List<DataBuffer> calculateOutputShape() {
        LongShapeDescriptor longShapeDescriptor = LongShapeDescriptor.fromShape(shape,dataType);
        return Arrays.asList(Nd4j.createBuffer(longShapeDescriptor.toShapeInfo()));
    }

    // calculateOutputDataTypes: no override needed -- BaseRandomOp.calculateOutputDataTypes()
    // already returns this.dataType, which BaseRandomOp(SameDiff, SDVariable) now seeds from the
    // input's own dtype (and the DataType-taking constructor above can still override it).

    /**
     * random_ops.h {@code AlphaDropOut::op}: {@code out = kept ? a*x+b : a*alphaPrime+b}, so
     * {@code d(out)/dx = kept ? a : 0}. The mask itself isn't exposed as an output, but it is
     * a.e.-recoverable: the dropped value is the FIXED constant {@code a*alphaPrime+b} while the kept
     * value is affine in x, so the two coincide only on the measure-zero set
     * {@code x == alphaPrime} (where {@code a*x+b == a*alphaPrime+b}).
     */
    @Override
    public Map<String, Object> propertiesForFunction() {
        Map<String, Object> ret = new LinkedHashMap<>();
        ret.put("p", p);
        ret.put("a", a);
        ret.put("b", b);
        ret.put("alphaPrime", alphaPrime);
        return ret;
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        if (properties == null) {
            return;
        }
        boolean updated = false;
        if (properties.containsKey("p")) {
            this.p = ((Number) properties.get("p")).doubleValue();
            updated = true;
        }
        if (properties.containsKey("a")) {
            this.a = ((Number) properties.get("a")).doubleValue();
            updated = true;
        }
        if (properties.containsKey("b")) {
            this.b = ((Number) properties.get("b")).doubleValue();
            updated = true;
        }
        if (properties.containsKey("alphaPrime")) {
            this.alphaPrime = ((Number) properties.get("alphaPrime")).doubleValue();
            updated = true;
        }
        if (updated) {
            this.extraArgs = new Object[]{p, a, b, alphaPrime};
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable out = outputVariable();
        SDVariable droppedValue = sameDiff.constant(a * alphaPrime + b).castTo(out.dataType());
        SDVariable kept = out.neq(droppedValue).castTo(out.dataType());
        SDVariable dx = f1.get(0).mul(kept).mul(a);
        return Collections.singletonList(dx);
    }
}
