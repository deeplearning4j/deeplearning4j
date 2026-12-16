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

#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/rwkv_wkv.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// Layout (shared with cpu/rwkv_wkv.cpp): sequence tensors [B, T, H, S] flat 'c'; tf [H, S]; state and stateOut
// [B, H, S, S] flat 'c'.
//
// The recurrence runs in the DOUBLE_OR_FLOAT32 accumulator over the storage T
// (kernelspec/AccumulatorPolicyTypes.h), the accumulator the CPU helper takes: the working state is carried across
// the timesteps in the accumulator (float for HALF and BFLOAT16), and every output element is rounded to T once,
// the final state when it is written to stateOut.
//
// Column j of the state is independent of every other column (the update of st[i, j] reads v[j] and the column's
// own entries, and the output y[j] sums over i of that column), so one thread owns one (batch, head, column) item
// and walks the whole sequence; the per-item operations run in the CPU's order, row i ascending. `ss` is the
// accumulator-typed working state [B * H * S * S] in device scratch, seeded from `state` and read back into
// `stateOut` by the item's own thread.

template <typename T>
using RwkvAccT = kernelspec::DoubleOrFloat32AccT<T>;

template <typename T>
SD_KERNEL void rwkvWkv6Kernel(const T* k, const T* v, const T* r, const T* tf, const T* td, const T* state,
                              RwkvAccT<T>* ss, T* out, T* stateOut, LongType B, LongType Tn, LongType H,
                              LongType S) {
    using AccT = RwkvAccT<T>;
    const LongType items = B * H * S;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType item = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; item < items; item += step) {
        const LongType j = item % S;
        const LongType bh = item / S;
        const LongType b = bh / H, h = bh % H;
        AccT* st = ss + bh * S * S;
        const T* stateIn = state + bh * S * S;
        T* stateFinal = stateOut + bh * S * S;

        for (LongType i = 0; i < S; i++) st[i * S + j] = static_cast<AccT>(stateIn[i * S + j]);

        for (LongType t = 0; t < Tn; t++) {
            const LongType base = ((b * Tn + t) * H + h) * S;
            const AccT vj = static_cast<AccT>(v[base + j]);
            AccT yj = static_cast<AccT>(0);
            for (LongType i = 0; i < S; i++) {
                const AccT ki = static_cast<AccT>(k[base + i]), ri = static_cast<AccT>(r[base + i]);
                const AccT tfi = static_cast<AccT>(tf[h * S + i]), tdi = static_cast<AccT>(td[base + i]);
                const AccT kv = ki * vj;
                yj += ri * (tfi * kv + st[i * S + j]);
                st[i * S + j] = tdi * st[i * S + j] + kv;
            }
            out[base + j] = static_cast<T>(yj);
        }

        // Final state, after the whole sequence, into stateOut.
        for (LongType i = 0; i < S; i++) stateFinal[i * S + j] = static_cast<T>(st[i * S + j]);
    }
}

template <typename T>
SD_KERNEL void rwkvWkv7Kernel(const T* r, const T* w, const T* k, const T* v, const T* a, const T* bb,
                              const T* state, RwkvAccT<T>* ss, T* out, T* stateOut, LongType B, LongType Tn,
                              LongType H, LongType S) {
    using AccT = RwkvAccT<T>;
    const LongType items = B * H * S;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType item = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; item < items; item += step) {
        const LongType j = item % S;
        const LongType bh = item / S;
        const LongType b = bh / H, h = bh % H;
        AccT* st = ss + bh * S * S;
        const T* stateIn = state + bh * S * S;
        T* stateFinal = stateOut + bh * S * S;

        for (LongType i = 0; i < S; i++) st[i * S + j] = static_cast<AccT>(stateIn[i * S + j]);

        for (LongType t = 0; t < Tn; t++) {
            const LongType base = ((b * Tn + t) * H + h) * S;
            const AccT vj = static_cast<AccT>(v[base + j]);
            // sa = sum_i a[i] * state[i, j], over the state before this timestep's update
            AccT sa = static_cast<AccT>(0);
            for (LongType i = 0; i < S; i++) sa += static_cast<AccT>(a[base + i]) * st[i * S + j];
            // update the column and accumulate the output from the updated state
            AccT yj = static_cast<AccT>(0);
            for (LongType i = 0; i < S; i++) {
                const AccT ki = static_cast<AccT>(k[base + i]), wi = static_cast<AccT>(w[base + i]);
                const AccT bi = static_cast<AccT>(bb[base + i]), ri = static_cast<AccT>(r[base + i]);
                st[i * S + j] = wi * st[i * S + j] + ki * vj + bi * sa;
                yj += ri * st[i * S + j];
            }
            out[base + j] = static_cast<T>(yj);
        }

        // Final state, after the whole sequence, into stateOut.
        for (LongType i = 0; i < S; i++) stateFinal[i * S + j] = static_cast<T>(st[i * S + j]);
    }
}

// Register-resident WKV-6 kernel for S <= 64: keeps column j of state[b, h, :, j] in registers
// across all Tn timesteps, eliminating the B*H*S*S stateAcc device allocation and 2*Tn global
// state matrix HBM passes while preserving exact row-i ascending accumulation order.
template <typename T>
SD_KERNEL void rwkvWkv6RegKernel(const T* __restrict__ k, const T* __restrict__ v, const T* __restrict__ r,
                                 const T* __restrict__ tf, const T* __restrict__ td, const T* state,
                                 T* __restrict__ out, T* stateOut, LongType B, LongType Tn, LongType H, LongType S) {
    using AccT = RwkvAccT<T>;
    const LongType items = B * H * S;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType item = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; item < items; item += step) {
        const LongType j = item % S;
        const LongType bh = item / S;
        const LongType b = bh / H, h = bh % H;
        const T* stateIn = state + bh * S * S;
        T* stateFinal = stateOut + bh * S * S;

        AccT sCol[64];
        for (LongType i = 0; i < S; i++) sCol[i] = static_cast<AccT>(stateIn[i * S + j]);

        const T* tfHead = tf + h * S;
        for (LongType t = 0; t < Tn; t++) {
            const LongType base = ((b * Tn + t) * H + h) * S;
            const AccT vj = static_cast<AccT>(v[base + j]);
            AccT yj = static_cast<AccT>(0);
            for (LongType i = 0; i < S; i++) {
                const AccT ki = static_cast<AccT>(k[base + i]), ri = static_cast<AccT>(r[base + i]);
                const AccT tfi = static_cast<AccT>(tfHead[i]), tdi = static_cast<AccT>(td[base + i]);
                const AccT kv = ki * vj;
                const AccT sPrev = sCol[i];
                yj += ri * (tfi * kv + sPrev);
                sCol[i] = tdi * sPrev + kv;
            }
            out[base + j] = static_cast<T>(yj);
        }

        for (LongType i = 0; i < S; i++) stateFinal[i * S + j] = static_cast<T>(sCol[i]);
    }
}

// Register-resident WKV-7 kernel for S <= 64: keeps column j of state[b, h, :, j] in registers
// across all Tn timesteps, eliminating the B*H*S*S stateAcc device allocation and 3*Tn global
// state matrix HBM passes while preserving exact row-i ascending accumulation order.
template <typename T>
SD_KERNEL void rwkvWkv7RegKernel(const T* __restrict__ r, const T* __restrict__ w, const T* __restrict__ k,
                                 const T* __restrict__ v, const T* __restrict__ a, const T* __restrict__ bb,
                                 const T* state, T* __restrict__ out, T* stateOut, LongType B, LongType Tn,
                                 LongType H, LongType S) {
    using AccT = RwkvAccT<T>;
    const LongType items = B * H * S;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType item = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; item < items; item += step) {
        const LongType j = item % S;
        const LongType bh = item / S;
        const LongType b = bh / H, h = bh % H;
        const T* stateIn = state + bh * S * S;
        T* stateFinal = stateOut + bh * S * S;

        AccT sCol[64];
        for (LongType i = 0; i < S; i++) sCol[i] = static_cast<AccT>(stateIn[i * S + j]);

        for (LongType t = 0; t < Tn; t++) {
            const LongType base = ((b * Tn + t) * H + h) * S;
            const AccT vj = static_cast<AccT>(v[base + j]);
            AccT sa = static_cast<AccT>(0);
            for (LongType i = 0; i < S; i++) sa += static_cast<AccT>(a[base + i]) * sCol[i];
            AccT yj = static_cast<AccT>(0);
            for (LongType i = 0; i < S; i++) {
                const AccT ki = static_cast<AccT>(k[base + i]), wi = static_cast<AccT>(w[base + i]);
                const AccT bi = static_cast<AccT>(bb[base + i]), ri = static_cast<AccT>(r[base + i]);
                const AccT sNext = wi * sCol[i] + ki * vj + bi * sa;
                sCol[i] = sNext;
                yj += ri * sNext;
            }
            out[base + j] = static_cast<T>(yj);
        }

        for (LongType i = 0; i < S; i++) stateFinal[i * S + j] = static_cast<T>(sCol[i]);
    }
}

template <typename T>
static void rwkvWkv6Launch(LaunchContext* context, NDArray* k, NDArray* v, NDArray* r, NDArray* tf, NDArray* td,
                           NDArray* state, void* stateAcc, NDArray* output, NDArray* stateOut) {
    const LongType B = k->sizeAt(0), Tn = k->sizeAt(1), H = k->sizeAt(2), S = k->sizeAt(3);
    auto* stream = context->getCudaStream();
    const dim3 dims = getRwkvWkvDims(B * H * S);
    if (S <= 64 && stateAcc == nullptr) {
        rwkvWkv6RegKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
            reinterpret_cast<const T*>(k->specialBuffer()), reinterpret_cast<const T*>(v->specialBuffer()),
            reinterpret_cast<const T*>(r->specialBuffer()), reinterpret_cast<const T*>(tf->specialBuffer()),
            reinterpret_cast<const T*>(td->specialBuffer()), reinterpret_cast<const T*>(state->specialBuffer()),
            reinterpret_cast<T*>(output->specialBuffer()), reinterpret_cast<T*>(stateOut->specialBuffer()),
            B, Tn, H, S);
    } else {
        rwkvWkv6Kernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
            reinterpret_cast<const T*>(k->specialBuffer()), reinterpret_cast<const T*>(v->specialBuffer()),
            reinterpret_cast<const T*>(r->specialBuffer()), reinterpret_cast<const T*>(tf->specialBuffer()),
            reinterpret_cast<const T*>(td->specialBuffer()), reinterpret_cast<const T*>(state->specialBuffer()),
            reinterpret_cast<RwkvAccT<T>*>(stateAcc), reinterpret_cast<T*>(output->specialBuffer()),
            reinterpret_cast<T*>(stateOut->specialBuffer()), B, Tn, H, S);
    }
    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("rwkv_wkv6 kernel failed");
}

template <typename T>
static void rwkvWkv7Launch(LaunchContext* context, NDArray* r, NDArray* w, NDArray* k, NDArray* v, NDArray* a,
                           NDArray* b, NDArray* state, void* stateAcc, NDArray* output, NDArray* stateOut) {
    const LongType B = k->sizeAt(0), Tn = k->sizeAt(1), H = k->sizeAt(2), S = k->sizeAt(3);
    auto* stream = context->getCudaStream();
    const dim3 dims = getRwkvWkvDims(B * H * S);
    if (S <= 64 && stateAcc == nullptr) {
        rwkvWkv7RegKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
            reinterpret_cast<const T*>(r->specialBuffer()), reinterpret_cast<const T*>(w->specialBuffer()),
            reinterpret_cast<const T*>(k->specialBuffer()), reinterpret_cast<const T*>(v->specialBuffer()),
            reinterpret_cast<const T*>(a->specialBuffer()), reinterpret_cast<const T*>(b->specialBuffer()),
            reinterpret_cast<const T*>(state->specialBuffer()), reinterpret_cast<T*>(output->specialBuffer()),
            reinterpret_cast<T*>(stateOut->specialBuffer()), B, Tn, H, S);
    } else {
        rwkvWkv7Kernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
            reinterpret_cast<const T*>(r->specialBuffer()), reinterpret_cast<const T*>(w->specialBuffer()),
            reinterpret_cast<const T*>(k->specialBuffer()), reinterpret_cast<const T*>(v->specialBuffer()),
            reinterpret_cast<const T*>(a->specialBuffer()), reinterpret_cast<const T*>(b->specialBuffer()),
            reinterpret_cast<const T*>(state->specialBuffer()), reinterpret_cast<RwkvAccT<T>*>(stateAcc),
            reinterpret_cast<T*>(output->specialBuffer()), reinterpret_cast<T*>(stateOut->specialBuffer()), B, Tn, H, S);
    }
    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("rwkv_wkv7 kernel failed");
}

void rwkvWkv6(LaunchContext* context, NDArray* k, NDArray* v, NDArray* r, NDArray* tf, NDArray* td,
              NDArray* state, NDArray* output, NDArray* stateOut) {
    const LongType B = k->sizeAt(0), H = k->sizeAt(2), S = k->sizeAt(3);
    if (B * H * S == 0) return;

    NDArray::prepareSpecialUse({output, stateOut}, {k, v, r, tf, td, state});
    if (S <= 64) {
        BUILD_SINGLE_SELECTOR(k->dataType(), rwkvWkv6Launch,
                              (context, k, v, r, tf, td, state, nullptr, output, stateOut), SD_FLOAT_TYPES);
    } else {
        const size_t accSize = DataTypeUtils::sizeOfElement(kernelspec::doubleOrFloat32Accumulator(k->dataType()));
        PointersManager manager(context, "rwkvWkv6");
        void* stateAcc = manager.allocateDevMem(static_cast<size_t>(B * H * S * S) * accSize);
        BUILD_SINGLE_SELECTOR(k->dataType(), rwkvWkv6Launch,
                              (context, k, v, r, tf, td, state, stateAcc, output, stateOut), SD_FLOAT_TYPES);
    }
    NDArray::registerSpecialUse({output, stateOut}, {k, v, r, tf, td, state});
}

void rwkvWkv7(LaunchContext* context, NDArray* r, NDArray* w, NDArray* k, NDArray* v, NDArray* a,
              NDArray* b, NDArray* state, NDArray* output, NDArray* stateOut) {
    const LongType B = k->sizeAt(0), H = k->sizeAt(2), S = k->sizeAt(3);
    if (B * H * S == 0) return;

    NDArray::prepareSpecialUse({output, stateOut}, {r, w, k, v, a, b, state});
    if (S <= 64) {
        BUILD_SINGLE_SELECTOR(k->dataType(), rwkvWkv7Launch,
                              (context, r, w, k, v, a, b, state, nullptr, output, stateOut), SD_FLOAT_TYPES);
    } else {
        const size_t accSize = DataTypeUtils::sizeOfElement(kernelspec::doubleOrFloat32Accumulator(k->dataType()));
        PointersManager manager(context, "rwkvWkv7");
        void* stateAcc = manager.allocateDevMem(static_cast<size_t>(B * H * S * S) * accSize);
        BUILD_SINGLE_SELECTOR(k->dataType(), rwkvWkv7Launch,
                              (context, r, w, k, v, a, b, state, stateAcc, output, stateOut), SD_FLOAT_TYPES);
    }
    NDArray::registerSpecialUse({output, stateOut}, {r, w, k, v, a, b, state});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
