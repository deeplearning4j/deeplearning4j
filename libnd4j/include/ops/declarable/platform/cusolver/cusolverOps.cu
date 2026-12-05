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

//
// ADR-0159 Section 3p: cuSOLVER as a LINALG/1 delegation backend. Every row is a linalgRegionMapping; every
// primitive admits and runs from decodeLinalgRegion(call) alone -- never from the op name, an iArg or a bArg.
//
// The cuSOLVER bodies are stream-ordered on the LaunchContext's cuSOLVER handle bound to the context stream, and read
// no info word on the host: every singular / not-positive-definite outcome is encoded in the result
// (LinalgContract.h), so a call is capture-safe and a CUDA graph replay re-launches the recorded solver work.
//   lu, cholesky, svd: the helpers in helpers/cuda/lup.cu and svd.cu, each one cuSOLVER routine per op call (getrf
//     per matrix on a column-major gather of A, potrfBatched per batch, gesvdj per matrix).
//   qr (geqrf + orgqr, then a native R-sign normalization), solve (getrf + getrs), matrix_inverse (getrf + getrs,
//     then a native singular fill), matrix_determinant and log_matrix_determinant (getrf, then a native reduction of
//     the factors) have no row (ADR-0184): each is several cuSOLVER calls or completes the vendor result with native
//     code, so those ops run their native CUDA helpers.
//
// Rows (per storage type; HALF/BFLOAT16 compute in FLOAT32, linalgWorkType):
//   lu, cholesky: HALF, BFLOAT16, FLOAT32, DOUBLE
//   svd: FLOAT32, DOUBLE (svd.cu's gesvdj takes no other type)
// ZLUDA builds exclude this file (no cuSOLVER; ADR-0159 Section 3p, "ZLUDA lu gap").
//

#if !defined(HAVE_ZLUDA)

#include <execution/LaunchContext.h>
#include <execution/cuda/VendorCapture.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/LinalgRegionMapping.h>
#include <ops/declarable/helpers/lup.h>
#include <ops/declarable/helpers/svd.h>

#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {
namespace {

using kernelspec::LinalgContract;
using kernelspec::LinalgOpKind;

constexpr const char* kCusolverLinalgApi = "cusolver.linalg";

// cuSOLVER's dense routines take int extents, leading dimensions and batch counts.
bool fitsCusolverInt(LongType value) {
  return value >= 0 && value <= static_cast<LongType>(std::numeric_limits<int>::max());
}

// The operand counts each op binds (the native op's own order), checked against the call's bound arrays.
std::string operandRejection(const LinalgContract& c, const std::vector<NDArray*>& inputs,
                             const std::vector<NDArray*>& outputs) {
  size_t expectedOutputs = 1;
  if (c.op == LinalgOpKind::LU) expectedOutputs = 2;
  if (c.op == LinalgOpKind::SVD) expectedOutputs = c.flags.computeUV ? 3 : 1;
  if (inputs.size() != 1) return "cuSOLVER LINALG: the call binds an unexpected input count";
  for (NDArray* input : inputs)
    if (input == nullptr) return "cuSOLVER LINALG: an input is not bound";
  if (outputs.size() != expectedOutputs) return "cuSOLVER LINALG: the call binds an unexpected output count";
  for (NDArray* output : outputs)
    if (output == nullptr) return "cuSOLVER LINALG: an output is not bound";
  return "";
}

// The LINALG/1 region of `call`, decoded once per call through its DelegationCallState.
static const LinalgContract& linalgRegion(const kernelspec::ResolvedProgramCall& call,
                                          kernelspec::DelegationCallState& state) {
  return state.region<LinalgContract>(
      call, [](const kernelspec::ResolvedProgramCall& r) { return kernelspec::decodeLinalgRegion(r); });
}

// One primitive per LINALG op; the region decides everything else.
class CusolverLinalgPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  CusolverLinalgPrimitive(LinalgOpKind op, const char* name) : op_(op), name_(name) {}

  const char* name() const override { return name_; }
  LinalgOpKind op() const { return op_; }

  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const LinalgContract& c = linalgRegion(call, state);
    if (!c.supported()) return c.reason;
    if (c.op != op_) return std::string("cuSOLVER LINALG: the call's op is not ") + name_;
    for (LongType extent : {c.batch, c.m, c.n, c.m * c.n})
      if (!fitsCusolverInt(extent)) return "cuSOLVER LINALG: an extent exceeds cuSOLVER's int";
    return operandRejection(c, inputs, outputs);
  }

  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const LinalgContract& c = linalgRegion(call, state);
    if (!c.supported()) THROW_EXCEPTION(("cuSOLVER LINALG: " + c.reason).c_str());
    const std::string operands = operandRejection(c, inputs, outputs);
    if (!operands.empty()) THROW_EXCEPTION(operands.c_str());
    NDArray* input = inputs[0];
    LaunchContext* context = input->getContext();
    switch (c.op) {
      case LinalgOpKind::LU:
        helpers::lu(context, input, outputs[0], outputs[1]);
        return Status::OK;
      case LinalgOpKind::CHOLESKY:
        return helpers::cholesky(context, input, outputs[0], input == outputs[0]);
      case LinalgOpKind::SVD: {
        // svd.cu's gesvdj path does not read the native op's algorithm selector; the region carries none.
        std::vector<NDArray*> results = {outputs[0], nullptr, nullptr};
        if (c.flags.computeUV) {
          results[1] = outputs[1];
          results[2] = outputs[2];
        }
        helpers::svd(context, input, results, c.flags.fullMatrices, c.flags.computeUV, 16);
        return Status::OK;
      }
      default:
        THROW_EXCEPTION(("cuSOLVER LINALG: no cuSOLVER body for " + std::string(name_)).c_str());
    }
    return Status::KERNEL_FAILURE;
  }

  // The solver work is enqueued on the context stream; recorded into a CUDA graph it replays without run()
  // re-executing. No LINALG/1 operand is value-read, so the shared value gate never declines on this.
  bool replaysWithoutHostRerun() const override { return vendorCaptureActive(LaunchContext::defaultContext()); }

 private:
  LinalgOpKind op_;
  const char* name_;
};

CusolverLinalgPrimitive& luPrimitive() {
  static CusolverLinalgPrimitive primitive(LinalgOpKind::LU, "cusolver_lu");
  return primitive;
}
CusolverLinalgPrimitive& choleskyPrimitive() {
  static CusolverLinalgPrimitive primitive(LinalgOpKind::CHOLESKY, "cusolver_cholesky");
  return primitive;
}
CusolverLinalgPrimitive& svdPrimitive() {
  static CusolverLinalgPrimitive primitive(LinalgOpKind::SVD, "cusolver_svd");
  return primitive;
}

kernelspec::DeviceProfile cusolverDelegationDevice() {
  kernelspec::DeviceProfile device;
  device.engine = "cusolver_delegation_eager";
  device.deviceId = "cuda";
  device.ordinal = 0;
  device.apis = {{kCusolverLinalgApi, 1}};
  return device;
}

std::vector<kernelspec::DelegatedOp> cusolverDelegationOps() {
  using kernelspec::delegate;
  using kernelspec::linalgRegionMapping;
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : {DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE}) {
    for (CusolverLinalgPrimitive* primitive : {&luPrimitive(), &choleskyPrimitive()})
      rows.push_back(
          delegate(linalgRegionMapping(kCusolverLinalgApi, primitive->name(), 1, storage, primitive->op()), *primitive));
  }
  for (DataType storage : {DataType::FLOAT32, DataType::DOUBLE})
    rows.push_back(delegate(linalgRegionMapping(kCusolverLinalgApi, "cusolver_svd", 1, storage, LinalgOpKind::SVD),
                            svdPrimitive()));
  return rows;
}

// Registered from this translation unit's static initializer.
[[maybe_unused]] const bool cusolverDelegationBackendRegistered = kernelspec::registerDelegationBackendProvider(
    "cuSOLVER", samediff::Engine::ENGINE_CUDA, &cusolverDelegationDevice, &cusolverDelegationOps);

}  // namespace
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // !HAVE_ZLUDA
