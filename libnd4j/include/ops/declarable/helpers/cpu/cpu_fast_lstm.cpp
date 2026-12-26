/* ******************************************************************************
 *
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

// Wave 145: Expose the oneDNN-free ARM64 NEON direct FP32 bS=1 LSTM/BiLSTM
// fast path (tryRunCpuDirectF32LstmB1) in non-oneDNN ARM64 CPU builds
// (linux-arm64-compile, linux-arm64, macosx-arm64) with zero code duplication.
// When HAVE_ONEDNN is enabled, platform/mkldnn/lstmLayer.cpp is compiled
// directly as part of CUSTOMOPS_ONEDNN_SOURCES.

#include <config.h>
#include <system/op_boilerplate.h>

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && \
    NOT_EXCLUDED(OP_lstmLayer) && defined(__aarch64__) && !(defined(HAVE_ONEDNN) && HAVE_ONEDNN)
#include <ops/declarable/platform/mkldnn/lstmLayer.cpp>
#endif
