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

package org.nd4j.autodiff.samediff;

import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Collection;
import java.util.Collections;
import java.util.List;

public interface ArrayHolder {

    /**
     * @return True if an array by that name exists
     */
    boolean hasArray(String name);

    /**
     * @param name Name of the array to get
     * @return The array, or null if no array with that name exists
     */
    INDArray getArray(String name);

    /**
     * Set the array for the specified name (new array, or replace if it already exists)
     *
     * @param name  Name of the array
     * @param array Array to set
     */
    void setArray(String name, INDArray array);

    /**
     * Remove the array from the ArrayHolder, returning it (if it exists)
     *
     * @param name Name of the array to return
     * @return The now-removed array
     */
    INDArray removeArray(String name);

    /**
     * Remove the entry and return every array it owns, for a caller that releases the entry.
     *
     * <p>A device-local holder keeps one copy per device, and {@link #removeArray} returns only the
     * calling thread's device copy. Releasing that one alone orphans every other copy: a graph closed
     * from device 1 after its plan replicated the weights there closed the device 1 replicas and left
     * the original weights charged to device 0 for the rest of the process.</p>
     *
     * @param name Name of the array to remove
     * @return Every distinct array the entry held, or an empty list if there is no such entry
     */
    default List<INDArray> removeAllCopies(String name) {
        INDArray arr = removeArray(name);
        return arr == null ? Collections.emptyList() : Collections.singletonList(arr);
    }

    /**
     * Return every currently stored copy for {@code name} without removing the entry and
     * without triggering lazy cross-device replication.
     *
     * @param name Name of the array to inspect
     * @return Every currently resident copy held for {@code name}, or an empty list if none
     */
    default List<INDArray> peekAllCopies(String name) {
        INDArray arr = getArray(name);
        return arr == null ? Collections.emptyList() : Collections.singletonList(arr);
    }

    /**
     * @return Number of arrays in the ArrayHolder
     */
    int size();

    /**
     * Initialize from the specified array holder.
     * This clears all internal arrays, and adds all arrays from the specified array holder
     *
     * @param arrayHolder Array holder to initialize this based on
     */
    void initFrom(ArrayHolder arrayHolder);

    /**
     * @return Names of the arrays currently in the ArrayHolder
     */
    Collection<String> arrayNames();

    /**
     * Rename the entry with the specified name
     *
     * @param from Original name
     * @param to   New name
     */
    void rename(String from, String to);
}
