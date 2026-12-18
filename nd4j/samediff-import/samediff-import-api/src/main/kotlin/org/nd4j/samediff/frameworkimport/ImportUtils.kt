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
package org.nd4j.samediff.frameworkimport

import org.apache.commons.lang3.StringUtils

object ImportUtils {

    fun getDataFormat(inputRank: Int): Pair<String,String>  {
        // Spatial dimensions ordered from innermost to outermost: W, H, D.
        // Avoid List.reversed() which binds to JDK 21 SequencedCollection.reversed()
        // when compiled on JDK 21 without matching runtime.
        val spDimNamesReversed = listOf("W", "H", "D")
        val spDimBuilder = StringBuilder()
        for (i in (inputRank - 3) downTo 0) {
            spDimBuilder.append(spDimNamesReversed[i])
        }

        val spDimString = spDimBuilder.toString()
        val storageFormat = "NC$spDimString"
        val computeFormat = "N${spDimString}C"
        return Pair(storageFormat,computeFormat)
    }


    fun getPermFromFormats(from: String,to: String): LongArray {
        return to.map { x -> from.indexOf(x) }.map { x -> x.toLong() }.toLongArray()
    }

}