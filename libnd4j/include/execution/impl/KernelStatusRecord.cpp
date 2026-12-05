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

//
// Backend-neutral part of the kernel status record: producer names and diagnostics. Compiled by every
// backend (execution/impl), so a CPU throw and a decoded device record render the same text.
//
#include <execution/KernelStatusRecord.h>

#include <string>

namespace sd {

const char* kernelStatusProducer(int32_t code) {
  switch (code) {
    case KERNEL_STATUS_MATRIX_BAND_LOWER:
    case KERNEL_STATUS_MATRIX_BAND_UPPER: return "matrix_band_part";
    case KERNEL_STATUS_KV_SCATTER_POSITION: return "kv_scatter";
    case KERNEL_STATUS_SEGMENT_IDS_ORDER: return "segment";
    case KERNEL_STATUS_SEGMENT_IDS_RANGE: return "unsorted_segment";
    case KERNEL_STATUS_KV_IN_PLACE_WRITE: return "kvInPlaceWrite";
    case KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD: return "kvInPlaceWriteBSHD";
    case KERNEL_STATUS_KV_QUANTISED_INT8_WRITE: return "kvInPlaceWriteQuantisedBSHD (INT8)";
    case KERNEL_STATUS_KV_QUANTISED_FP8_WRITE: return "kvInPlaceWriteQuantisedBSHD (FP8)";
    case KERNEL_STATUS_KV_QUANTISED_INT4_WRITE: return "kvInPlaceWriteQuantisedBSHD (INT4)";
    case KERNEL_STATUS_SCATTER_INDEX: return "scatter";
    case KERNEL_STATUS_SCATTER_ND_INDEX: return "scatter_nd";
    case KERNEL_STATUS_ATTENTION_WINDOW: return "fusedGQAAttention";
    case KERNEL_STATUS_ATTENTION_WINDOW_QUANTISED: return "fusedGQAAttentionQuantised";
    case KERNEL_STATUS_ATTENTION_WINDOW_VALUE_SUM: return "boundedWeightedValueSum";
    case KERNEL_STATUS_GATHER_INDEX: return "gather";
    case KERNEL_STATUS_GATHER_ND_INDEX: return "gather_nd";
    default: return "unknown producer";
  }
}

std::string describeKernelStatus(const KernelStatusReport& report) {
  const std::string producer = kernelStatusProducer(report.code);
  const std::string position = std::to_string(report.position);
  const std::string limit = std::to_string(report.limit);
  switch (report.code) {
    case KERNEL_STATUS_MATRIX_BAND_LOWER:
      return producer + ": lower diagonal count " + position + " should be negative (keep all) or at most " + limit +
             ".";
    case KERNEL_STATUS_MATRIX_BAND_UPPER:
      return producer + ": upper diagonal count " + position + " should be negative (keep all) or at most " + limit +
             ".";
    case KERNEL_STATUS_KV_SCATTER_POSITION:
      return producer + ": cache position " + position + " is outside [0, " + limit +
             ") of the static KV buffer; nothing was written";
    case KERNEL_STATUS_SEGMENT_IDS_ORDER:
      return producer + ": id " + position + " follows id " + limit +
             "; segment ids must be non-negative and ascending";
    case KERNEL_STATUS_SEGMENT_IDS_RANGE:
      return producer + ": id " + position + " is outside [0, " + limit +
             ") of the segment classes; its row is dropped";
    case KERNEL_STATUS_KV_IN_PLACE_WRITE:
    case KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD:
    case KERNEL_STATUS_KV_QUANTISED_INT8_WRITE:
    case KERNEL_STATUS_KV_QUANTISED_FP8_WRITE:
    case KERNEL_STATUS_KV_QUANTISED_INT4_WRITE:
      return producer + ": cache window start " + position + " is outside [0, " + limit +
             "] (the KV capacity minus the window rows); nothing was written";
    case KERNEL_STATUS_SCATTER_INDEX:
    case KERNEL_STATUS_SCATTER_ND_INDEX:
      return producer + ": index " + position + " is outside [0, " + limit +
             ") of the indexed dimension; its update is dropped";
    case KERNEL_STATUS_ATTENTION_WINDOW:
    case KERNEL_STATUS_ATTENTION_WINDOW_QUANTISED:
    case KERNEL_STATUS_ATTENTION_WINDOW_VALUE_SUM:
      return producer + ": cache window start " + position + " is outside [0, " + limit +
             "] (the key capacity minus the window rows); no key was attended";
    case KERNEL_STATUS_GATHER_INDEX:
    case KERNEL_STATUS_GATHER_ND_INDEX:
      return producer + ": index " + position + " is outside [0, " + limit +
             ") of the indexed dimension; its output slice is zero";
    default:
      return "kernel status: " + producer + " code " + std::to_string(report.code) + " (position " + position +
             ", limit " + limit + ")";
  }
}

void throwKernelStatus(const KernelStatusReport& report) {
  const std::string message = describeKernelStatus(report);
  throwException(message.c_str());
}

}  // namespace sd
