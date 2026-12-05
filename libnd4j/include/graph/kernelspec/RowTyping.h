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

// ADR-0200 Decision 7 / WU-0.2: central RowTyping pass, single KernelComputeType
// resolver, unified position-index width rule, and report-mode catalog validator.
//
// Isolated header: included ONLY by RowTyping.cpp, KernelExprEmitter.cpp,
// RowDispatchSelect.cpp, and KernelSpecConsistency.cpp (no global header churn).
// Pure kernelspec/array dependencies only (passes Vulkan/LevelZero lowering ABI
// closure checks without touching OpRegistrator, DeclarableOp, or Environment).

#ifndef LIBND4J_KERNELSPEC_ROW_TYPING_H
#define LIBND4J_KERNELSPEC_ROW_TYPING_H

#include <array/DataType.h>
#include <graph/kernelspec/KernelSpec.h>

#include <cstddef>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

struct RowDispatch;

// Widen-only integral accumulator for KernelComputeType::INTEGRAL_ACCUMULATE:
// derives the accumulator from the actual integral operand types via
// integralPromotedComputeType + ADR-0166 DataTypeUtils::resultType.
//  - Narrow signed/unsigned integers (INT8/UINT8/INT16/UINT16/BOOL) promote to INT32
//    (matching native quantized conv AggregateType).
//  - Wide integers (INT64/UINT64/UINT32) are NEVER narrowed to a fixed INT32.
DataType integralAccumulateComputeType(const std::vector<DataType>& inputTypes, DataType valueStorage);

// The single merged KernelComputeType tag resolver (replaces the duplicated switches
// in KernelExprEmitter.cpp's resolveVariadicComputeType and admitKernelExpr).
// Handles all KernelComputeType values widen-only without rejecting INTEGRAL_ACCUMULATE.
DataType resolveKernelComputeType(KernelComputeType rule, const std::vector<DataType>& inputTypes,
                                  DataType outputType, DataType valueStorage);

// Unified position/index width rule (consolidates the competing hardcoded INT64,
// positionIndexType, and fitsInt32Positions rules): INT32 when allowInt32 is true
// and maxElements fits in signed 32-bit range, otherwise INT64 (never narrows).
DataType resolvePositionIndexType(LongType maxElements, bool allowInt32 = true);

struct RowTypingFinding {
  std::string rowName;
  std::string field;
  std::string kind;   // "UNKNOWN" or "NARROWING"
  std::string detail;
};

struct RowTypingReport {
  size_t rowsChecked = 0;
  size_t signaturesChecked = 0;
  size_t dispatchesChecked = 0;
  size_t unknownCount = 0;
  size_t narrowingCount = 0;
  std::vector<RowTypingFinding> findings;
};

// Central RowTyping pure report-mode pass.
// Invoked in dispatchSlot (between selectProgram and finishDispatch) and
// dispatchRowGraph (between describeRowGraph and finishDispatch) so MAP rows
// (which bypass bindTypes via planMap) and every non-MAP family (including
// recursive matmulParts, norm.accumulatorType, and linalg.work) pass through
// one typing audit.
//
// Pure report mode (never mutates dispatch; zero mutexes and zero string
// allocations on a clean dispatch):
//  - Records every UNKNOWN or narrowing finding in the process report ledger
//    and emits a deduplicated DSP_DIAG(COMPILE, "ROW_TYPING_REPORT ...") line.
void applyRowTyping(const RowDispatch& dispatch);

// Runs static widen-only validation across every registered KernelSpec row's
// signatures through resolveKernelComputeType and merges all runtime findings
// observed by applyRowTyping() (e.g. during crossCheckKernelSpecCatalogRegistration).
// Report-mode only in WU-0.2: does not fail catalog registration; returns every
// UNKNOWN and NARROWING finding for the catalog report and census diagnostics.
RowTypingReport runCatalogRowTypingReport();

// Renders ROW_TYPING_SUMMARY and ROW_TYPING_FINDING lines for the catalog report.
std::string formatCatalogRowTypingReport(const RowTypingReport& report);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ROW_TYPING_H
