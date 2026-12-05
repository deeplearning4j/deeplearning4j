/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

// rmsNormBackward() relocated out of this shared-impl file (ADR-0141's CPU
// row-kernel migration): helpers/impl/*.cpp compiles into BOTH the CPU and
// CUDA backend artifacts, but this op's two backends now genuinely diverge --
// native CPU moved onto a dedicated per-row kernel that folds through the
// declared rmsNormRowBlock() tree (RowBlockFold.h), while native CUDA keeps
// running the original, UNCHANGED generic-NDArray composite. Keeping both
// definitions under one shared-impl TU would duplicate-define
// rmsNormBackward() for the CPU artifact (which now also compiles
// helpers/cpu/rms_norm_backward.cpp). The two implementations now live at:
//   - helpers/cpu/rms_norm_backward.cpp  (CPU backend only)
//   - helpers/cuda/rms_norm_backward.cu  (CUDA backend only, byte-identical
//     to this file's prior content)
// This file is intentionally left as an empty translation unit rather than
// deleted, since the build glob still expects it to exist on disk.
