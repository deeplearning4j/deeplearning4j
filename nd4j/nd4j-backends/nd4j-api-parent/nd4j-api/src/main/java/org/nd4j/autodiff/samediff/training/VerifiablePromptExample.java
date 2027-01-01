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

package org.nd4j.autodiff.samediff.training;

import lombok.Builder;
import lombok.Data;
import lombok.NonNull;

import java.util.Collections;
import java.util.Map;

/**
 * A prompt with optional ground-truth answer and metadata for verifiable-reward
 * online RL (GRPO, DrGRPO, DAPO, GSPO, PPO).
 */
@Data
@Builder
public class VerifiablePromptExample {

    /** Input prompt shown to the policy model. */
    @NonNull
    private final String prompt;

    /** Optional ground-truth answer or reference used by a reward verifier. */
    private final String groundTruth;

    /** Optional verifier/task type identifier (e.g. "math", "code", "exact_match"). */
    private final String verifierType;

    /** Optional extra metadata from the source dataset. */
    @Builder.Default
    private final Map<String, Object> metadata = Collections.emptyMap();
}
