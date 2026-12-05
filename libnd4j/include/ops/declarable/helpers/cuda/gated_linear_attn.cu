/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Eclipse Deeplearning4j
//

#include <helpers/DebugHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <ops/declarable/helpers/gated_linear_attn.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// One thread per (b,h), no stride: the named grid cap must cover ceil(work / block). getGridStrideLaunchDims validates every axis of
// the named key (environment overrides included); the check below rejects a cap that would silently leave heads unprocessed.
static dim3 glaItemDims(LongType work) {
  const dim3 dims = getGridStrideLaunchDims("gated_linear_attn", work);
  if (work > 0 && static_cast<LongType>(dims.x) * static_cast<LongType>(dims.y) < work)
    THROW_EXCEPTION((std::string("gated_linear_attn: grid cap ") + std::to_string(dims.x) + " x block " +
                     std::to_string(dims.y) + " does not cover " + std::to_string(work) +
                     " (batch, head) pairs; glaKernel maps one thread per pair and does not stride").c_str());
  return dims;
}

// One thread per (b,h). g may be null (no decay). ss is a per-(b,h) working slice.
template <typename T>
SD_KERNEL void glaKernel(const T* q, const T* k, const T* v, const T* g, T* ss, T* out,
                         LongType B, LongType Tn, LongType H, LongType S, T scale) {
    const LongType bh = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bh >= B * H) return;
    const LongType b = bh / H, h = bh % H;
    T* st = ss + bh * S * S;

    for (LongType t = 0; t < Tn; t++) {
        const LongType base = ((b * Tn + t) * H + h) * S;
        for (LongType j = 0; j < S; j++) {
            T oj = static_cast<T>(0);
            for (LongType i = 0; i < S; i++) {
                const T gi = g != nullptr ? g[base + i] : static_cast<T>(1);
                st[i * S + j] = gi * st[i * S + j] + k[base + i] * v[base + j];
                oj += q[base + i] * st[i * S + j];
            }
            out[base + j] = oj * scale;
        }
    }
}

template <typename T>
static void glaLaunch(LaunchContext* context, NDArray* q, NDArray* k, NDArray* v, NDArray* gate,
                      NDArray* scratch, NDArray* output, double scaleD, dim3 dims) {
    const LongType B = q->sizeAt(0), Tn = q->sizeAt(1), H = q->sizeAt(2), S = q->sizeAt(3);
    auto* stream = context->getCudaStream();
    const T* g = gate != nullptr ? reinterpret_cast<const T*>(gate->specialBuffer()) : nullptr;
    glaKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const T*>(q->specialBuffer()), reinterpret_cast<const T*>(k->specialBuffer()),
        reinterpret_cast<const T*>(v->specialBuffer()), g,
        reinterpret_cast<T*>(scratch->specialBuffer()), reinterpret_cast<T*>(output->specialBuffer()),
        B, Tn, H, S, static_cast<T>(scaleD));
}

void gatedLinearAttn(LaunchContext* context, NDArray* q, NDArray* k, NDArray* v, NDArray* gate,
                     NDArray* state, NDArray* output, double scale) {
    // Validated before the scratch is created and before any bracket opens.
    const dim3 dims = glaItemDims(q->sizeAt(0) * q->sizeAt(2));

    std::vector<LongType> stShape(state->rankOf());
    for (int i = 0; i < state->rankOf(); i++) stShape[i] = state->sizeAt(i);
    NDArray scratch('c', stShape, state->dataType(), context);
    scratch.assign(state);

    // scratch is read-modify-write (glaKernel reads and rewrites the working state): it is in both lists.
    if (gate != nullptr) {
        NDArray::prepareSpecialUse({output, &scratch}, {q, k, v, gate, &scratch});
    } else {
        NDArray::prepareSpecialUse({output, &scratch}, {q, k, v, &scratch});
    }
    BUILD_SINGLE_SELECTOR(q->dataType(), glaLaunch, (context, q, k, v, gate, &scratch, output, scale, dims),
                          SD_FLOAT_TYPES);
    DebugHelper::checkGlobalErrorCode("gated_linear_attn kernel failed");
    if (gate != nullptr) {
        NDArray::registerSpecialUse({output, &scratch}, {q, k, v, gate, &scratch});
    } else {
        NDArray::registerSpecialUse({output, &scratch}, {q, k, v, &scratch});
    }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
