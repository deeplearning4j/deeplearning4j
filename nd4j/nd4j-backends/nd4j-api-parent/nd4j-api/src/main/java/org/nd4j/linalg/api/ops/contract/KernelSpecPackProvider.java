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

package org.nd4j.linalg.api.ops.contract;

import java.util.List;

/**
 * {@link java.util.ServiceLoader} SPI for zero-code post-release KernelSpec math and tuning packs.
 *
 * <p>Third-party or hardware-specific optimization JARs (e.g. {@code nd4j-tuning-pack-rpi4-v3d})
 * implement this interface and register it in
 * {@code META-INF/services/org.nd4j.linalg.api.ops.contract.KernelSpecPackProvider}.
 * {@link KernelSpecSideLoader#autoDiscover()} loads all compatible packs automatically at
 * {@code Nd4j} startup in ascending {@link #priority()} order.
 */
public interface KernelSpecPackProvider {

    /** Unique human-readable pack identifier (for diagnostics and audit logs). */
    String packId();

    /** Ordered list of JSON v1/v2 KernelSpec/tuning bundle strings provided by this pack. */
    List<String> jsonBundles();

    /** Load priority (lower values load first; higher values override matching fields). */
    default int priority() {
        return 0;
    }

    /** Optional backend filter (e.g. {@code "cpu"}, {@code "cuda"}, {@code "vulkan"}). */
    default boolean isCompatibleWithBackend(String canonicalBackend) {
        return true;
    }
}
