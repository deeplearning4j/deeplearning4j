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

package org.nd4j.ggml.architecture;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Raised by {@link ArchitectureRegistry#detectArchitecture} for a GGUF {@code general.architecture} that belongs to
 * a model family whose trunks the registry builds ({@code llama*}, {@code qwen*}) but that no registered trunk
 * implements. The graph is never assembled from a neighbouring family's trunk: the message names the architecture
 * and lists what a trunk for it would need, and the registered names of the family are listed for comparison.
 */
public class UnsupportedArchitectureException extends IllegalArgumentException {

    private final String architecture;
    private final List<String> missingTrunkPieces;

    /**
     * @param architecture       the GGUF {@code general.architecture} value as written in the file
     * @param missingTrunkPieces what a trunk for the architecture needs and no registered trunk provides
     * @param registeredNames    the registered names of the same family, listed in the message
     */
    public UnsupportedArchitectureException(String architecture, List<String> missingTrunkPieces,
            List<String> registeredNames) {
        super(describe(architecture, missingTrunkPieces, registeredNames));
        this.architecture = architecture;
        this.missingTrunkPieces = Collections.unmodifiableList(new ArrayList<>(missingTrunkPieces));
    }

    /** The GGUF {@code general.architecture} value that was refused. */
    public String getArchitecture() {
        return architecture;
    }

    /** What a trunk for the refused architecture needs and no registered trunk provides. */
    public List<String> getMissingTrunkPieces() {
        return missingTrunkPieces;
    }

    private static String describe(String architecture, List<String> missingTrunkPieces,
            List<String> registeredNames) {
        StringBuilder message = new StringBuilder();
        message.append("GGUF architecture '").append(architecture)
                .append("' has no registered trunk, so no graph is built for it (it is not built from a ")
                .append("neighbouring family's trunk by name fragment). Missing trunk pieces:");
        int index = 1;
        for (String piece : missingTrunkPieces) {
            message.append(" (").append(index++).append(") ").append(piece).append(';');
        }
        message.append(" registered names of this family: ").append(registeredNames).append('.');
        return message.toString();
    }
}
