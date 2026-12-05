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

/**
 * x == value with no tolerance: the native EQUALS mode (10), the counterpart of {@link NotEqualsCondition}'s
 * NOT_EQUALS (11). {@link Conditions#equals(Number)} is the tolerance form (EPSILON_EQUALS).
 */
public class ExactEquals extends BaseCondition {

    public ExactEquals(Number value) {
        super(value);
    }

    @Override
    public void setValue(Number value) {
        //no op where we can pass values in
    }

    @Override
    public Conditions.ConditionMode conditionType() {
        return Conditions.ConditionMode.EQUALS;
    }

    @Override
    public Boolean apply(Number input) {
        return input.doubleValue() == value.doubleValue();
    }
}
