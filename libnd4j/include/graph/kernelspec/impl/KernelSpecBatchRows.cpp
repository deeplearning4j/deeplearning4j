/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169: the one place the per-batch row registrars are listed. Adding a
// batch is one line here plus its KernelSpecRows<Batch>.cpp; the batches
// themselves never touch this file or KernelSpecOpTable.cpp.

#include <graph/kernelspec/impl/KernelSpecBatchRows.h>

namespace sd {
namespace kernelspec {

bool registerBatchKernelSpecRows(std::string* failures) {
  struct Batch {
    const char* name;
    bool (*registrar)(std::string*);
  };
  // Order is the plan's (no-row-ops plan section 8): independent batches first.
  // Registration order carries no semantic weight -- no batch reads another's
  // rows -- but is fixed so the catalog report is deterministic.
  static const Batch kBatches[] = {
      {"M2", &registerM2Rows}, {"SG", &registerSGRows}, {"SP", &registerSPRows}, {"LY", &registerLYRows},
      {"RC", &registerRCRows}, {"N1", &registerN1Rows}, {"RB", &registerRBRows}, {"M1", &registerM1Rows},
      {"LB", &registerLBRows}, {"CV", &registerCVRows}, {"LS", &registerLSRows}, {"AU", &registerAURows},
      {"AT", &registerATRows}, {"QT", &registerQTRows}, {"MO", &registerMORows}, {"VL", &registerVLRows},
      {"LA", &registerLARows}, {"SM", &registerSMRows}, {"NL", &registerNLRows}, {"SH", &registerSHRows},
      {"E", &registerERows},
  };
  bool ok = true;
  for (const Batch& batch : kBatches) {
    std::string err;
    if (batch.registrar(&err)) continue;
    ok = false;
    if (failures != nullptr) {
      if (!failures->empty()) *failures += "; ";
      *failures += std::string("batch ") + batch.name + ": " + err;
    }
  }
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
