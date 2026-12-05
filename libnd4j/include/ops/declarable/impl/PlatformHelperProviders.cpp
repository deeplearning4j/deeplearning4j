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

#include <ops/declarable/PlatformHelperProviders.h>

#include <exceptions/ErrorContextProbeGuard.h>
#include <graph/DspDiagnosticsCore.h>
#include <graph/RegistrationProbeDiagnosticsScope.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
namespace {

struct PendingProvider {
  std::string name;
  DeferredHelperProvider provider;
  DeferredHelperPhase phase;
};

// Function-local statics: registration happens from static initializers of
// other translation units, so the state must exist on first use.
struct ProviderState {
  std::mutex mutex;
  std::vector<PendingProvider> pending;
  // True while `pending` is non-empty or a failure is recorded: the fast path
  // of every helper lookup is this one acquire load.
  std::atomic<bool> attention{false};
  std::string failure;
};

ProviderState& providerState() {
  static ProviderState state;
  return state;
}

// The thread currently running providers; its own nested lookups proceed
// against the helpers registered so far instead of re-entering the mutex.
thread_local bool tlRunningProviders = false;

// The per-op resolvers: append-only, so a lookup reads them without a lock.
constexpr int kMaxHelperResolvers = 8;

struct NamedResolver {
  const char* name = nullptr;
  DeferredHelperResolver resolver{};
};

struct ResolverState {
  std::mutex mutex;  // serializes registration
  std::array<NamedResolver, kMaxHelperResolvers> resolvers{};
  std::atomic<int> count{0};
};

ResolverState& resolverState() {
  static ResolverState state;
  return state;
}

// A resolver that throws is a defect: its failure becomes sticky like a provider's, so every later
// helper lookup rethrows it from runDeferredHelperProviders. Inside a provider's own run the provider's
// catch records it when the exception leaves the provider. Always throws: THROW_EXCEPTION reaches
// throwException, which is [[noreturn]] (system/common.h).
[[noreturn]] void failResolution(const std::string& failure) {
  if (!tlRunningProviders) {
    auto& state = providerState();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.failure.empty()) state.failure = failure;
    state.attention.store(true, std::memory_order_release);
  }
  THROW_EXCEPTION(failure.c_str());
}

template <typename Call>
void runResolvers(const Call& call) {
  auto& state = resolverState();
  const int count = state.count.load(std::memory_order_acquire);
  for (int i = 0; i < count; ++i) {
    const NamedResolver& named = state.resolvers[static_cast<size_t>(i)];
    // Every helper lookup comes through here, so nothing is set up per call: a resolver that probes guards
    // the caller's error state itself (ErrorContextProbeGuard), only when it has rows to resolve.
    try {
      call(named.resolver);
    } catch (const std::exception& e) {
      failResolution(std::string("Deferred platform-helper resolver '") + named.name + "' failed: " + e.what());
    } catch (...) {
      failResolution(std::string("Deferred platform-helper resolver '") + named.name +
                     "' failed with a non-standard exception");
    }
  }
}

}  // namespace

bool registerDeferredHelperProvider(const char* name, DeferredHelperProvider provider, DeferredHelperPhase phase) {
  if (provider == nullptr) THROW_EXCEPTION("registerDeferredHelperProvider: null provider");
  auto& state = providerState();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.pending.push_back({name == nullptr ? std::string("<unnamed>") : std::string(name), provider, phase});
  state.attention.store(true, std::memory_order_release);
  return true;
}

void runDeferredHelperProviders() {
  auto& state = providerState();
  if (!state.attention.load(std::memory_order_acquire) || tlRunningProviders) return;
  std::lock_guard<std::mutex> lock(state.mutex);
  if (!state.failure.empty()) THROW_EXCEPTION(state.failure.c_str());
  tlRunningProviders = true;
  while (!state.pending.empty()) {
    // The earliest-registered provider of the lowest pending phase.
    auto first = std::min_element(state.pending.begin(), state.pending.end(),
                                  [](const PendingProvider& a, const PendingProvider& b) { return a.phase < b.phase; });
    const PendingProvider next = *first;
    state.pending.erase(first);
    try {
      // The walk runs inside whichever call first looks a helper up, and its admission probes
      // turn native exceptions into decline reasons (each already written to the thread's error
      // reference by THROW_EXCEPTION). A provider that completes leaves the caller's error state
      // as it found it; one that fails is reported by the THROW_EXCEPTION below.
      const ErrorContextProbeGuard callerError;
      // The provider walk's bounds in the diagnostic ring: what a provider allocates and frees falls between them.
      DSP_DIAG(MEMORY, "HELPER_PROVIDER_RUN begin: provider=%s phase=%d", next.name.c_str(),
               static_cast<int>(next.phase));
      {
        const graph::RegistrationProbeDiagnosticsScope probeDiagnostics;
        next.provider();
      }
      DSP_DIAG(MEMORY, "HELPER_PROVIDER_RUN end: provider=%s phase=%d", next.name.c_str(),
               static_cast<int>(next.phase));
    } catch (const std::exception& e) {
      tlRunningProviders = false;
      state.failure = "Deferred platform-helper provider '" + next.name + "' failed: " + e.what();
      THROW_EXCEPTION(state.failure.c_str());
    } catch (...) {
      tlRunningProviders = false;
      state.failure = "Deferred platform-helper provider '" + next.name + "' failed with a non-standard exception";
      THROW_EXCEPTION(state.failure.c_str());
    }
  }
  tlRunningProviders = false;
  state.attention.store(false, std::memory_order_release);
}

bool registerDeferredHelperResolver(const char* name, DeferredHelperResolver resolver) {
  if (resolver.resolveOp == nullptr || resolver.resolveLegacy == nullptr || resolver.resolveAll == nullptr)
    THROW_EXCEPTION("registerDeferredHelperResolver: a resolver needs all three entry points");
  auto& state = resolverState();
  std::lock_guard<std::mutex> lock(state.mutex);
  const int count = state.count.load(std::memory_order_relaxed);
  if (count >= kMaxHelperResolvers) THROW_EXCEPTION("registerDeferredHelperResolver: resolver table is full");
  state.resolvers[static_cast<size_t>(count)] = {name == nullptr ? "<unnamed>" : name, resolver};
  state.count.store(count + 1, std::memory_order_release);
  return true;
}

void resolveDeferredHelpers(LongType hash, int engine) {
  runResolvers([&](const DeferredHelperResolver& resolver) { resolver.resolveOp(hash, engine); });
}

void resolveDeferredLegacyHelpers(int family, int opNum, int engine) {
  runResolvers([&](const DeferredHelperResolver& resolver) { resolver.resolveLegacy(family, opNum, engine); });
}

void resolveAllDeferredHelpers() {
  runResolvers([](const DeferredHelperResolver& resolver) { resolver.resolveAll(); });
}

SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
