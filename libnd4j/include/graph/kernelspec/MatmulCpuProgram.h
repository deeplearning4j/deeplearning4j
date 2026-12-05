/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_MATMUL_CPU_PROGRAM_H
#define LIBND4J_KERNELSPEC_MATMUL_CPU_PROGRAM_H
#include <graph/kernelspec/MatmulContract.h>

namespace sd { namespace kernelspec {
// Native CPU's contraction schedule is not always the device schedule in
// ContractTemplates.cpp. In particular rmsNormLinear_ normalizes in its AccT
// (AggregateType<promote_type3<T, G, W>>, helpers/cpu/rms_norm.cpp), stores the
// normalized matrix in that same AccT, THEN calls BLAS. Distributing that
// scale across GEMM changes rounding/overflow, even when algebra agrees.
// Keep that distinction here as program data, not as a target op-name hook.
struct MatmulCpuProgram {
  MatmulProgram program;
  DataType prologueType = DataType::UNKNOWN;
  DataType passType = DataType::UNKNOWN;
  int passLanes = 1;
  bool passesFeedLeft = false;
};

inline MatmulCpuProgram matmulCpuProgramOf(const MatmulContract& contract) {
  MatmulCpuProgram cpu;
  cpu.program = contract.program;
  // The contract's accumulator is native's AccT for every expansion, rms_norm_linear included: both the row
  // pass and the normalized matrix are AccT, so the prologue and the pass fold in it.
  cpu.prologueType = cpu.passType = contract.accumulatorType;
  if (contract.row != nullptr && contract.row->matmulExpansion == MatmulExpansion::RMS_NORM_LINEAR) {
    cpu.passLanes = 32;  // helpers/cpu/rms_norm.cpp::rowSumOfSquares
    cpu.passesFeedLeft = true;
    // INPUT(0)=x, INPUT(1)=gamma, INPUT(2)=the finalized row pass.
    cpu.program.leftPrologue = exprGraphOf([](ExprGraph& g) {
      return (g.input(0) * g.input(2)) * g.input(1);
    });
    cpu.program.epilogue = exprGraphOf([](ExprGraph& g) { return g.input(0); });
    // Program-only arity includes the finalized pass, not another NDArray.
    cpu.program.numParams += static_cast<int>(cpu.program.passes.size());
  }
  return cpu;
}
} }
#endif
