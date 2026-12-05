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

/**
 * Java mirrors of the FLOAT32 operand sets on which the CPU oneDNN eltwise kernels were proved to equal the native
 * functor (platform/mkldnn/onednnPrimitives.cpp). The oneDNN helpers no longer scan operands before the vendor runs:
 * every call is admitted, so these predicates only build inputs whose vendor result is known to be exact. A drift
 * between a C++ set and its mirror shows up as a bit-exact mismatch in the parity tests.
 */
public final class OneDnnVendorDomains {

    private OneDnnVendorDomains() {
    }

    /** One op's vendor-exact domain over a single operand element, read as the f32 the oneDNN kernel computes on. */
    public interface Domain {
        boolean admits(float element);
    }

    /** vendordomain::zeroOrNormalFinite: zero, or normal and finite; subnormals, infinities and NaN are outside. */
    public static boolean zeroOrNormalFinite(float f) {
        float magnitude = Math.abs(f);
        return magnitude == 0f || (magnitude >= Float.MIN_NORMAL && magnitude <= Float.MAX_VALUE);
    }

    /** ELU forward: x >= FLT_MIN or x <= -0.5; NaN, subnormals and the band around zero are outside. */
    public static final Domain ELU_FORWARD = f -> f >= Float.MIN_NORMAL || f <= -0.5f;

    /** SOFTPLUS forward: x > -0.34, zero or normal and finite. */
    public static final Domain SOFTPLUS_FORWARD = f -> f > -0.34f && zeroOrNormalFinite(f);

    /** ELU backward: x > -87 and x != 0 for the x of every (x, dL/dz) pair; dL/dz is unconstrained. */
    public static final Domain ELU_BACKWARD = x -> x > -87f && x != 0f;

    /** SOFTPLUS backward: x > -87, zero or normal and finite; dL/dz is unconstrained. */
    public static final Domain SOFTPLUS_BACKWARD = x -> x > -87f && zeroOrNormalFinite(x);

    /** CUBE forward, repeated product at two steps: x, x * x and x * x * x are zero or normal and finite. */
    public static final Domain CUBE_FORWARD = x -> {
        float product = x;
        for (int step = 0; step < 2; step++) {
            if (!zeroOrNormalFinite(product)) return false;
            product *= x;
        }
        return zeroOrNormalFinite(product);
    };

    /**
     * SWISH forward: x > -87 / beta, zero or normal and finite (vendordomain::sigmoidTailTrusted). The
     * bound is the f32 quotient the native side forms from the f32 beta. ARM Compute's aclDomainRejection admits the same
     * set for its SWISH activation.
     */
    public static Domain swishForward(double beta) {
        float lowerBound = -87.0f / (float) beta;
        return x -> x > lowerBound && zeroOrNormalFinite(x);
    }

    /** Every element: the set of an op that has no oneDNN row, so there is no vendor set to mirror. */
    public static final Domain ANY = f -> true;

    /** A copy of {@code values} with every element outside {@code domain} replaced by 1, which every domain above admits. */
    public static float[] within(Domain domain, float[] values) {
        float[] inside = values.clone();
        for (int i = 0; i < inside.length; i++)
            if (!domain.admits(inside[i])) inside[i] = 1f;
        return inside;
    }
}
