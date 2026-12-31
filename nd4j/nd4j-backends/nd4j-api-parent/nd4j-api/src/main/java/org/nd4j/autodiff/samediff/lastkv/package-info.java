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

/**
 * LastKV post-training retrofit, distillation, OPD-RL, and specialist-merging tools for SameDiff.
 *
 * <p>Ported from {@code Zefan-Cai/LastKV} for 1-layer (or K-layer) shared KV cache post-training
 * and inference in DL4J/ND4J:</p>
 * <ul>
 *   <li>{@link org.nd4j.autodiff.samediff.lastkv.LastKVConfig}: unified configuration schema,
 *       APC-safe sliding window calculation, and exact KV memory compression reporting.</li>
 *   <li>{@link org.nd4j.autodiff.samediff.lastkv.LastKVOps}: exact FP32 online-softmax 2-way and
 *       3-way LSE merge (with {@code -inf}/NaN guards and per-head {@code vScale}), GQA SDPA with
 *       LSE, and dual-zone causal attention for both differentiable SameDiff graphs and eager
 *       {@link org.nd4j.linalg.api.ndarray.INDArray} execution.</li>
 *   <li>{@link org.nd4j.autodiff.samediff.lastkv.DualSubspaceAdapter},
 *       {@link org.nd4j.autodiff.samediff.lastkv.KeyRegainAdapter}, and
 *       {@link org.nd4j.autodiff.samediff.lastkv.ChunkBlendGate}: zero-KV-overhead adapters and
 *       learnable chunk-boundary blend gates shared across training and inference.</li>
 *   <li>{@link org.nd4j.autodiff.samediff.lastkv.ProgressiveGateScheduler},
 *       {@link org.nd4j.autodiff.samediff.lastkv.SubspaceDistillLoss},
 *       {@link org.nd4j.autodiff.samediff.lastkv.DeepChunkKLDistillLoss}, and
 *       {@link org.nd4j.autodiff.samediff.lastkv.LastKVOpdRlLoss}: progressive gate annealing,
 *       position-weighted deep-chunk KL distillation, and zero-extra-VRAM same-weight Full-KV to
 *       1-KV On-Policy Distillation RL (StableReinforce + exact {@code (K+1)}-bucket top-K OPD).</li>
 *   <li>{@link org.nd4j.autodiff.samediff.lastkv.LastKVModelMerger} and
 *       {@link org.nd4j.autodiff.samediff.lastkv.LastKVWeightSync}: batched randomized-SVD
 *       nullspace-protected orthogonal grafting, Polyak bus-EMA merging, MoE router trainability
 *       controls, and in-place weight synchronization with checksum verification.</li>
 *   <li>{@link org.nd4j.autodiff.samediff.lastkv.StaticLastKVCache},
 *       {@link org.nd4j.autodiff.samediff.lastkv.LastKVRetrofittedModel}, and
 *       {@link org.nd4j.autodiff.samediff.lastkv.LastKVPostTrainingPipeline}: end-to-end
 *       {@code N -> 1L} causal LM retrofitting, Split-DAG Layer-Major training, multi-stage
 *       distillation + OPD-RL orchestration, portable export/reload, and 1-KV generation.</li>
 * </ul>
 */
package org.nd4j.autodiff.samediff.lastkv;
