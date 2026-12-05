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

#ifndef LIBND4J_ERROR_CONTEXT_PROBE_GUARD_H
#define LIBND4J_ERROR_CONTEXT_PROBE_GUARD_H

#include <execution/ErrorReference.h>
#include <system/common.h>

#include <string>

namespace sd {

// THROW_EXCEPTION (system/common.h) sets the calling thread's native error
// code+message (LaunchContext::currentErrorReference(), via
// safeSetErrorContext) as a side effect of throwing -- before the C++
// exception object even exists. Coverage computation, typed-admission
// probing, layout/order/scan program dry runs and segment-partitioning
// exploration all deliberately run a trial inside a try/catch and treat any
// exception as an ordinary decline (reason string, continue). That pattern
// must not leave THROW_EXCEPTION's side effect on the thread: the next,
// unrelated native call would otherwise surface the probe's internal
// decline as if it were its own error (see ADR discussion / w9-staleerr
// investigation: MiscMathLaneParityTest#catalogHasNoIssues leaking into the
// next test through exactly this gap).
//
// Construct this guard as the first statement inside the try block that
// wraps the trial. Its destructor restores exactly what was there
// immediately before the trial began -- on both the success path and the
// caught-exception path -- and never blindly clears to 0, so a genuine
// pre-existing, not-yet-consumed error already on the thread is preserved
// rather than erased.
//
// Do not use this at a catch site that rethrows, or that reports the
// failure as a real error meant to surface to the caller (e.g. a sticky
// registration failure, or an admitted-but-failed-to-build compile): those
// must keep the new error state. This guard is only for a try/catch that
// swallows the exception into a decline string and continues.
//
// Defined in exceptions/impl/ErrorContextProbeGuard.cpp, which reaches the
// thread's LaunchContext.
class SD_LIB_EXPORT ErrorContextProbeGuard {
 public:
  ErrorContextProbeGuard();
  ~ErrorContextProbeGuard();

  ErrorContextProbeGuard(const ErrorContextProbeGuard&) = delete;
  ErrorContextProbeGuard& operator=(const ErrorContextProbeGuard&) = delete;

 private:
  ErrorReference* _ref = nullptr;
  int _code = 0;
  std::string _message;
};

}  // namespace sd

#endif  // LIBND4J_ERROR_CONTEXT_PROBE_GUARD_H
