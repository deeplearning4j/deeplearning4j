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

package org.nd4j.linalg.indexing.conditions;

import org.nd4j.linalg.factory.Nd4j;

public class EpsilonNotEquals extends BaseCondition {
    private double eps = Nd4j.EPS_THRESHOLD;

    /**
     * Special constructor for pairwise boolean operations.
     */
    public EpsilonNotEquals() {
        this(0.0);
    }

    public EpsilonNotEquals(Number value) {
        this(value, Nd4j.EPS_THRESHOLD);
    }

    public EpsilonNotEquals(Number value, Number eps) {
        super(value);
        this.eps = eps.doubleValue();
    }


    @Override
    public void setValue(Number value) {
        //no op where we can pass values in
    }

    /**
     * Returns condition ID for native side
     *
     * @return
     */
    @Override
    public Conditions.ConditionMode conditionType() {
        return Conditions.ConditionMode.EPSILON_NOT_EQUALS;
    }

    @Override
    public double epsThreshold() {
        return this.eps;
    }

    /**
     * {@code |x - value| > eps} with this condition's own eps, in double, as the native EPSILON_NOT_EQUALS mode. It used to
     * return the equals test.
     */
    @Override
    public Boolean apply(Number input) {
        return !(Math.abs(input.doubleValue() - value.doubleValue()) <= eps);
    }
}
