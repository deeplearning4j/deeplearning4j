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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.EnumMap;
import java.util.HashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * What oneDNN computes on this CPU, for the parity tests that assert "the oneDNN helper ran if and only if the
 * machine admits it".
 *
 * <p>Every answer is the native library's own, not a Java re-derivation. libnd4j's admission facts
 * ({@code graph/kernelspec/OneDnnElements.h}: {@code oneDnnIsaComputes(DataType, OneDnnTypeCheck)}, which mirrors
 * oneDNN 3.8.1's {@code platform::has_data_type_support} / {@code has_training_support} at oneDNN's effective ISA,
 * and {@code oneDnnInt8ProductExact()}) are printed into the KernelSpec inventory report
 * ({@code KernelSpecConsistency.cpp}, the {@code HAVE_ONEDNN} block) as
 * <pre>
 * ONEDNN_ISA_HOST &lt;FLOAT|BFLOAT16|HALF&gt; &lt;DATA_TYPE|TRAINING&gt; &lt;0|1&gt;
 * OPENVINO_ISA_HOST &lt;FLOAT|BFLOAT16|HALF&gt; &lt;0|1&gt;
 * ONEDNN_INT8_PRODUCT_EXACT &lt;0|1&gt;
 * </pre>
 * ({@code OPENVINO_ISA_HOST} is {@code kernelspec::openVinoCpuIsaComputes}, the OpenVINO CPU plugin's own
 * {@code hasHardwareSupport} rule, read through oneDNN's effective ISA)
 * and this class reads them through {@code NativeOps#kernelSpecCatalogInventoryReport}, the JNI the KernelSpec
 * tests already read the report through, parsed once per JVM. A machine whose ISA does not admit a case
 * registers no row for it, the generic op runs, and the test's parity assertion still holds.
 *
 * <p>Callers gate on {@code HAVE_ONEDNN} first. On such a build a missing line, or an inventory that failed to
 * build, is a broken contract and throws; there is no default answer.
 */
public final class OneDnnIsa {

    /**
     * Which oneDNN data-type check a primitive applies ({@code kernelspec::OneDnnTypeCheck}). Eager primitives
     * (eltwise forward and backward, matmul, binary, pooling, softmax, convolution, ...) check {@code DATA_TYPE}
     * only; batch-normalization training/backward, RNN backward and oneDNN Graph's training-direction partitions
     * check {@code TRAINING} as well.
     */
    public enum TypeCheck {
        DATA_TYPE,
        TRAINING
    }

    private static final Pattern HOST_LINE =
            Pattern.compile("^ONEDNN_ISA_HOST (\\S+) (DATA_TYPE|TRAINING) ([01])$", Pattern.MULTILINE);
    private static final Pattern OPENVINO_HOST_LINE =
            Pattern.compile("^OPENVINO_ISA_HOST (\\S+) ([01])$", Pattern.MULTILINE);
    private static final Pattern INT8_LINE = Pattern.compile("^ONEDNN_INT8_PRODUCT_EXACT ([01])$", Pattern.MULTILINE);

    private OneDnnIsa() {
    }

    /** The native answers, parsed from the inventory report on first use. */
    private static final class Native {
        static final Map<DataType, Map<TypeCheck, Boolean>> COMPUTES = new HashMap<>();
        static final Map<DataType, Boolean> OPENVINO_COMPUTES = new HashMap<>();
        static final boolean INT8_PRODUCT_EXACT;

        static {
            String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
            if (inventory == null || inventory.startsWith("CATALOG_INVENTORY_ERROR"))
                throw new IllegalStateException("KernelSpec inventory report unavailable: " + inventory);
            Matcher host = HOST_LINE.matcher(inventory);
            while (host.find()) {
                COMPUTES.computeIfAbsent(DataType.valueOf(host.group(1)), t -> new EnumMap<>(TypeCheck.class))
                        .put(TypeCheck.valueOf(host.group(2)), "1".equals(host.group(3)));
            }
            if (COMPUTES.isEmpty())
                throw new IllegalStateException("KernelSpec inventory report carries no ONEDNN_ISA_HOST line");
            Matcher openVino = OPENVINO_HOST_LINE.matcher(inventory);
            while (openVino.find())
                OPENVINO_COMPUTES.put(DataType.valueOf(openVino.group(1)), "1".equals(openVino.group(2)));
            if (OPENVINO_COMPUTES.isEmpty())
                throw new IllegalStateException("KernelSpec inventory report carries no OPENVINO_ISA_HOST line");
            Matcher int8 = INT8_LINE.matcher(inventory);
            if (!int8.find())
                throw new IllegalStateException("KernelSpec inventory report carries no ONEDNN_INT8_PRODUCT_EXACT line");
            INT8_PRODUCT_EXACT = "1".equals(int8.group(1));
        }
    }

    /**
     * {@code kernelspec::oneDnnIsaComputes(type, check)} on this host. The report covers every floating type
     * oneDNN computes in (FLOAT, BFLOAT16, HALF); any other type is not a oneDNN floating compute type.
     */
    public static boolean computes(DataType type, TypeCheck check) {
        Map<TypeCheck, Boolean> answers = Native.COMPUTES.get(type);
        if (answers == null) return false;
        Boolean answer = answers.get(check);
        if (answer == null)
            throw new IllegalStateException("KernelSpec inventory report carries no ONEDNN_ISA_HOST " + type + " "
                    + check + " line");
        return answer;
    }

    /** {@link #computes(DataType, TypeCheck)} under {@link TypeCheck#DATA_TYPE}, the check eager primitives apply. */
    public static boolean computes(DataType type) {
        return computes(type, TypeCheck.DATA_TYPE);
    }

    /**
     * Whether the OpenVINO CPU plugin computes {@code type} on this host ({@code kernelspec::openVinoCpuIsaComputes},
     * the OpenVINO lane's {@code openVinoIsaComputes}). The ISA is read through oneDNN, so a build without
     * {@code HAVE_ONEDNN} answers false, exactly as the native lane does; FLOAT, BFLOAT16 and HALF are reported,
     * and any other type is not an OpenVINO floating compute type.
     */
    public static boolean openVinoComputes(DataType type) {
        if (!Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN")) return false;
        Boolean answer = Native.OPENVINO_COMPUTES.get(type);
        return answer != null && answer;
    }

    /**
     * {@code kernelspec::oneDnnInt8ProductExact()} on this host: oneDNN's u8/s8 x s8 product (int8 convolution,
     * deconvolution and matmul) is the exact integer product only with VNNI (AVX2_VNNI, AVX2_VNNI_2 or
     * AVX512_CORE_VNNI and above). Without it oneDNN saturates each pair of byte products at 16 bits and halves the
     * weights of signed data, so the quantized rows are not registered and the generic op's int32 accumulation
     * runs.
     */
    public static boolean int8ProductExact() {
        return Native.INT8_PRODUCT_EXACT;
    }
}
