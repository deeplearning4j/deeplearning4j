/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_OPERAND_TYPE_SAMPLE_H
#define LIBND4J_KERNELSPEC_OPERAND_TYPE_SAMPLE_H

// The coverage sweep is one-dimensional: one dtype cell per probe, every other
// operand typed from that cell (kernelCoverageProbeInputTypes). A call whose
// operands native types differently -- INT32 indices where the sweep binds
// INT64, a BOOL mask, an integer exponent under a float base -- is therefore
// never put through a lane's admission, and what a lane does with it was found
// by running that lane on that op.
//
// The operand-dtype census closes that for one operand at a time. For every
// row, input position and dtype native's descriptor admits there that the sweep
// never binds there, it builds the row's own sample with that one position
// retyped, keeps it only when native accepts the call (shape function plus
// validateDataTypes' checks on the call's real types), and puts it through
// every registered lane's admission on every coverage device profile -- the
// same typed table walk the row sweep does, no compiler, device or execution.
// The answer is derived on the artifact that registers the lane; it is not the
// full cross product of operand types.
//
// The output type is one more such position where an integer argument of the
// call selects it (cast's and bitcast's target type): the sweep binds the one
// value the row's sample states, so one target per base type. Which argument
// that is, is asked of native's shape function, not declared on the row. For
// such a row every swept base type is put against every other target type
// native accepts, because there the program is a function of the pair.

#include <array/DataType.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>

namespace sd {
namespace kernelspec {

// One input position of a row's sample, typed `type` instead of the type the
// sweep derives for that position.
struct OperandTypeOverride {
  int operand = -1;
  DataType type = DataType::UNKNOWN;
  // The type the call requests output 0 at through D_ARG(0), as a caller does for a free-dArg output (norm's z,
  // argmax's index type, matmul's output; KernelLaneCoverage.cpp's memoizedOutputDArgKeyed). UNKNOWN: the call passes
  // the DArgs the row's sample states. The sample builder throws when it is set on a row whose DArgs bind the census
  // dtype (KernelSpec::sampleDTypeArgumentCount).
  DataType outputDArg = DataType::UNKNOWN;
};

// describeRowSample(row, dtype, device) with input `operandType.operand` typed
// `operandType.type` and, when `operandType.outputDArg` is set, D_ARG(0)
// requesting it. `nativeAccepts` is true when native's shape function
// accepts the call and every input and output type passes the op descriptor
// (DeclarableOp::validateDataTypes' two checks). Throws what building the
// sample throws. Defined in impl/RowDispatchDescribe.cpp, beside the sample
// builder it reuses.
SlotDescriptor describeRowSampleWithOperandType(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                               const OperandTypeOverride& operandType, bool& nativeAccepts);

// The census as report lines (never catalog issues):
//   OPERAND_DTYPE_DECLINE <engine> <row> base=<DTYPE> <position>=<DTYPE> <cause> <reason>
//     a call native accepts that this lane does not admit -- it declines the
//     call, or runs the native op as a native region (cause NATIVE_SLOT:<row>;
//     native supply is never admission) -- where the lane's cell for the base
//     dtype is not unadmitted with the same cause (that cell already says so).
//     <position> is input<i> for a retyped input and output for a retyped
//     output type.
//   OPERAND_DTYPE_CENSUS_ERROR <row> input<i>=<DTYPE> <what>
//   OPERAND_DTYPE_CENSUS_ERROR <row> output=<DTYPE> base=<DTYPE> <what>
//     building or admitting that one call threw; every other call is still
//     reported.
//   OPERAND_DTYPE_OUTPUT_ARGUMENT <row> iArg=<index> <name> keys=<k>
//     one per row whose integer argument selects the type output 0 is written
//     at, found by asking native: the argument, and how many (base, output
//     type) census keys it gives.
//   OPERAND_DTYPE_OUTPUT_DARG <row> dArg=0 keys=<k>
//     one per row whose D_ARG(0) selects the type output 0 is written at (a
//     free-dArg output), found by asking native, and how many (base, output
//     type) census keys it gives.
//   OPERAND_DTYPE_CENSUS_TOTAL rows=<r> calls=<c> nativeRejected=<n> laneCells=<l> admitted=<a>
//       supplied=<s> declines=<d> inheritedDeclines=<i> errors=<e>
//     rows: rows with at least one call; calls: retyped calls native accepts;
//     nativeRejected: (input position, dtype) pairs the descriptor admits that
//     native accepts under no swept base dtype, and (base, output type) pairs
//     native rejects; laneCells: calls x lanes, each exactly one of admitted
//     (the lane's own typed tables translate the call), declines or
//     inheritedDeclines; inheritedDeclines: unadmitted calls whose base cell is
//     unadmitted with the same cause; supplied: how many of the declines and
//     inheritedDeclines are cells the lane runs as a native region (SUPPLY),
//     reported on their own and never admitted.
// Computed once per coverage fingerprint. Every lane cell ends in that lane's
// emission probe (EmissionProbe.h), a real dry-run emission that costs what a
// row-sweep cell costs, on top of the row sweep; it is therefore its own entry
// point (kernelSpecOperandDtypeCensusReport, dsp/NativeOpsDsp.h) and no part
// of the catalog report. Defined in impl/KernelLaneCoverage.cpp, beside the
// row sweep whose cells it compares against.
std::string formatOperandDtypeCensusReport();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_OPERAND_TYPE_SAMPLE_H
