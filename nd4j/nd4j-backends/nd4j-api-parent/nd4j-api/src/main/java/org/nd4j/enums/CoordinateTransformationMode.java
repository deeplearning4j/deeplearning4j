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

//================== GENERATED CODE - DO NOT MODIFY THIS FILE ==================

package org.nd4j.enums;

/**
 * Transformation function of the coordinate in the resized NdArray to the coordinate in the original NdArray
 * ASYMMETRIC original = resized / scale
 * HALF_PIXEL original = (resized + 0.5) / scale - 0.5
 * HALF_PIXEL_NN original = (resized + 0.5) / scale  It is used to retain old behaviour in ResizeNearest
 * PYTORCH_HALF_PIXEL original = length_resized &gt; 1 ? (resized + 0.5) / scale - 0.5 : 0
 */
public enum CoordinateTransformationMode {
    ASYMMETRIC(0),
    HALF_PIXEL(1),
    HALF_PIXEL_NN(2),
    PYTORCH_HALF_PIXEL(3);
    private final int index;
    CoordinateTransformationMode(int index) { this.index = index; }
    public int getIndex() { return index; }
}
