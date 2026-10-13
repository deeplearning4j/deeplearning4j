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

package org.nd4j.nativeblas;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Descriptor traits each libnd4j operation publishes from its own registration
 * (mirror of libnd4j/include/ops/declarable/OpDescriptor.h). JNI exposes the low
 * 32 bits. Lookups are memoised per operation name because registered descriptors
 * are immutable.
 */
public final class OpTraitCache {

    public static final int OP_TRAIT_TERNARY_ELEMENTWISE   = 1 << 2;
    public static final int OP_TRAIT_REDUCTION             = 1 << 3;
    public static final int OP_TRAIT_VIEW_PRODUCING        = 1 << 7;
    public static final int OP_TRAIT_VALUE_DEPENDENT_SHAPE = 1 << 8;
    public static final int OP_TRAIT_DATA_DEPENDENT        = 1 << 9;
    public static final int OP_TRAIT_CONCAT                = 1 << 20;
    /** The output extent depends on tensor values. Some operations narrow a capacity output during execution. */
    public static final int OP_TRAIT_DYNAMIC_OUTPUT_SIZE   = 1 << 31;

    private static final Map<String, Integer> TRAITS = new ConcurrentHashMap<>();

    private OpTraitCache() {
    }

    public static int traitsOf(String opName) {
        if (opName == null) return 0;
        Integer cached = TRAITS.get(opName);
        if (cached != null) return cached;
        int traits = NativeOpsHolder.getInstance().getDeviceNativeOps().getOpTraits(opName);
        TRAITS.put(opName, traits);
        return traits;
    }

    public static boolean has(String opName, int trait) {
        return (traitsOf(opName) & trait) != 0;
    }
}
