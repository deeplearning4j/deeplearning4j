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

public class IsFinite extends BaseCondition {


    public IsFinite() {
        super(-1);
    }



    /**
     * Returns condition ID for native side
     *
     * @return
     */
    @Override
    public Conditions.ConditionMode conditionType() {
        return Conditions.ConditionMode.IS_FINITE;
    }

    /**
     * IEEE finite, as the native IS_FINITE mode: NaN is not finite. Read as a double so a finite double beyond the
     * float range is not classified as infinite.
     */
    @Override
    public Boolean apply(Number input) {
        return Double.isFinite(input.doubleValue());
    }
}
