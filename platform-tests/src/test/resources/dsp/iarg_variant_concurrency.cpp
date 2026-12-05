// Native contract fixture for iArg variants (libnd4j/include/graph/kernelspec/IArgVariants.h, ADR-0184). Built and run
// by IArgVariantConcurrencyTest through iarg_variant_concurrency_driver.py against the backend's own library; it
// exercises the real catalog the library registers, not a copy of it. One phase runs per process (argv[1]).
//
//  1. catalog: eight threads, released together, resolve every variant of the catalog for the first time. Each
//     (row, selector) resolves to one interned row, the same row in every thread and on every later resolution;
//     distinct keys are distinct rows; a call whose arguments name no variant, and a row with no family, resolve to
//     none; a variant is never the registered row and never replaces it in the registry.
//  2. malformed: a family whose variant is malformed, or whose build throws, makes every resolution of that
//     (row, selector) throw -- from eight threads at once and again afterwards -- with one message that names the row,
//     the selector and the defect. Each defect the variant check states has its own selector.
//  3. declarations: declareIArgVariants refuses a row that is not registered, a family with no build, and a row
//     declared again with a different family or parameter, and accepts the same declaration twice.

#include <graph/kernelspec/IArgVariants.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace sd;
using namespace sd::kernelspec;

namespace {

constexpr int kThreads = 8;
constexpr int kRounds = 64;

void require(bool condition, const std::string& detail) {
  if (!condition) throw std::runtime_error(detail);
}

const KernelSpec* registeredRow(const std::string& name) {
  const KernelSpec* row = KernelSpecRegistry::getInstance().find(name);
  require(row != nullptr, "row '" + name + "' is not registered");
  return row;
}

const KernelSpec* resolve(const KernelSpec* row, const std::vector<LongType>& iArgs) {
  return iArgVariantRow(row, iArgs.empty() ? nullptr : iArgs.data(), static_cast<int>(iArgs.size()));
}

// Runs work(thread) on `threads` threads released together; returns each thread's failure ("" when it finished).
template <typename Work>
std::vector<std::string> runConcurrently(int threads, Work work) {
  std::vector<std::string> failures(static_cast<size_t>(threads));
  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t]() {
      ready.fetch_add(1);
      while (!go.load()) std::this_thread::yield();
      try {
        work(t);
      } catch (const std::exception& error) {
        failures[static_cast<size_t>(t)] = error.what();
      } catch (...) {
        failures[static_cast<size_t>(t)] = "a non-standard exception";
      }
    });
  }
  while (ready.load() < threads) std::this_thread::yield();
  go.store(true);
  for (std::thread& thread : pool) thread.join();
  return failures;
}

void requireNoFailure(const std::vector<std::string>& failures) {
  for (size_t t = 0; t < failures.size(); ++t)
    require(failures[t].empty(), "thread " + std::to_string(t) + ": " + failures[t]);
}

// ── 1. the catalog's own families ──────────────────────────────────────────────────────────────────────────────────

struct Call {
  std::string row;
  std::vector<LongType> iArgs;
  // Calls with one key resolve to one interned row; an empty key names no variant.
  std::string key;
};

std::string describe(const Call& call) {
  std::string text = call.row + "(";
  for (size_t i = 0; i < call.iArgs.size(); ++i) text += (i == 0 ? "" : ",") + std::to_string(call.iArgs[i]);
  return text + ")";
}

std::vector<Call> catalogCalls() {
  std::vector<Call> calls;
  // ggml_dequantize: iArg 0 is the format (0..22) and native's shape function needs three integer arguments.
  for (int format = 0; format <= 22; ++format)
    calls.push_back({"ggml_dequantize", {format, 0, 32}, "ggml/" + std::to_string(format)});
  calls.push_back({"ggml_dequantize", {5, 1, 64}, "ggml/5"});  // the other arguments do not select
  calls.push_back({"ggml_dequantize", {23, 0, 32}, ""});       // beyond the formats
  calls.push_back({"ggml_dequantize", {0, 0}, ""});            // fewer than the three arguments
  // fp8_dequantize: iArg 1 is the FP8 format, default E4M3 (0).
  calls.push_back({"fp8_dequantize", {0, 0}, "fp8/0"});
  calls.push_back({"fp8_dequantize", {1, 0}, "fp8/0"});
  calls.push_back({"fp8_dequantize", {}, "fp8/0"});
  calls.push_back({"fp8_dequantize", {0, 1}, "fp8/1"});
  calls.push_back({"fp8_dequantize", {0, 2}, ""});
  // kv_cache_dequantize: iArg 0 is the KVQuantFormat (0..3).
  for (int format = 0; format <= 3; ++format)
    calls.push_back({"kv_cache_dequantize", {format}, "kv/" + std::to_string(format)});
  calls.push_back({"kv_cache_dequantize", {4}, ""});
  calls.push_back({"kv_cache_dequantize", {}, ""});
  // quantize_q4_0 / quantize_q8_0: no select; the GGML quant type is each row's declared parameter.
  calls.push_back({"quantize_q4_0", {}, "q4_0"});
  calls.push_back({"quantize_q4_0", {99}, "q4_0"});
  calls.push_back({"quantize_q8_0", {}, "q8_0"});
  // gelu_and_mul: native tests iArg 0 after it narrows to int (`int useTanh = INT_ARG(0)`), so every iArg whose int is
  // nonzero names the one tanh variant (a single selector, one interned row); an omitted or zero iArg, and a nonzero
  // iArg whose low 32 bits are zero (the erf form to native only through the narrowing), name none.
  calls.push_back({"gelu_and_mul", {1}, "gelu/tanh"});
  calls.push_back({"gelu_and_mul", {2}, "gelu/tanh"});
  calls.push_back({"gelu_and_mul", {-1}, "gelu/tanh"});
  calls.push_back({"gelu_and_mul", {static_cast<LongType>(2147483648LL)}, "gelu/tanh"});  // 2^31: the int minimum
  calls.push_back({"gelu_and_mul", {static_cast<LongType>(4294967297LL)}, "gelu/tanh"});  // 2^32 + 1: low bits are 1
  calls.push_back({"gelu_and_mul", {1, 99}, "gelu/tanh"});                                // other arguments do not select
  calls.push_back({"gelu_and_mul", {0}, ""});
  calls.push_back({"gelu_and_mul", {}, ""});
  calls.push_back({"gelu_and_mul", {static_cast<LongType>(4294967296LL)}, ""});  // 2^32: the int 0
  calls.push_back({"gelu_and_mul", {static_cast<LongType>(INT64_MIN)}, ""});     // LONG_MIN: the int 0
  // A row that declares no family.
  calls.push_back({"add", {}, ""});
  return calls;
}

void checkCatalogResolution() {
  const std::vector<Call> calls = catalogCalls();
  std::vector<const KernelSpec*> rows;
  for (const Call& call : calls) rows.push_back(registeredRow(call.row));

  // seen[thread][call]: what that thread's first resolution of the call returned.
  std::vector<std::vector<const KernelSpec*>> seen(kThreads, std::vector<const KernelSpec*>(calls.size(), nullptr));
  requireNoFailure(runConcurrently(kThreads, [&](int thread) {
    std::vector<const KernelSpec*>& mine = seen[static_cast<size_t>(thread)];
    for (int round = 0; round < kRounds; ++round) {
      for (size_t n = 0; n < calls.size(); ++n) {
        // Each thread starts at its own call, so a key's first resolutions arrive from different threads at once.
        const size_t index = (n + static_cast<size_t>(thread) * 7) % calls.size();
        const KernelSpec* row = resolve(rows[index], calls[index].iArgs);
        if (round == 0)
          mine[index] = row;
        else if (row != mine[index])
          throw std::runtime_error(describe(calls[index]) + " resolved to a different row in round " +
                                   std::to_string(round));
      }
    }
  }));

  std::map<std::string, const KernelSpec*> byKey;
  for (size_t index = 0; index < calls.size(); ++index) {
    const Call& call = calls[index];
    const KernelSpec* reference = seen[0][index];
    for (int t = 1; t < kThreads; ++t)
      require(seen[static_cast<size_t>(t)][index] == reference,
              "threads resolved " + describe(call) + " to different rows");
    if (call.key.empty()) {
      require(reference == nullptr, describe(call) + " names no variant but resolved to a row");
      continue;
    }
    require(reference != nullptr, describe(call) + " names variant '" + call.key + "' but resolved to none");
    require(reference != rows[index], describe(call) + " resolved to the registered row, not a variant");
    require(reference->name == rows[index]->name && reference->hasBody,
            describe(call) + " resolved to a row that is not a body variant of the registered row");
    require(KernelSpecRegistry::getInstance().find(reference->name) == rows[index],
            "the registry no longer holds the registered row of " + describe(call));
    const auto inserted = byKey.emplace(call.key, reference);
    require(inserted.second || inserted.first->second == reference,
            "calls of key '" + call.key + "' resolved to different rows");
  }
  std::set<const KernelSpec*> distinct;
  for (const auto& entry : byKey)
    require(distinct.insert(entry.second).second, "variant '" + entry.first + "' shares its row with another key");

  // The quantize rows share one build and differ only in their declared quant type, and the note names the row.
  const KernelSpec* q4 = byKey.at("q4_0");
  const KernelSpec* q8 = byKey.at("q8_0");
  require(q4->body.toString() != q8->body.toString(), "quantize_q4_0 and quantize_q8_0 resolved to one body");
  require(!q4->signatures.empty() && q4->signatures[0].note.rfind("quantize_q4_0", 0) == 0,
          "the quantize_q4_0 variant's note does not name its row");
  require(!q8->signatures.empty() && q8->signatures[0].note.rfind("quantize_q8_0", 0) == 0,
          "the quantize_q8_0 variant's note does not name its row");
}

// ── 2. a family whose variant is malformed, or whose build throws ─────────────────────────────────────────────────

constexpr LongType kFirstDefect = 100;

struct Defect {
  LongType selector;
  const char* expected;  // what the message must say about the defect
};

// One selector per defect the variant check states, over a registered two-input row with no scalar params.
const Defect kDefects[] = {
    {100, "its family set no body"},
    {101, "reads input 2 but the row has 2 inputs"},
    {102, "reads input 5 but the row has 2 inputs"},  // through an INPUT_GATHER
    {103, "reads scalar param 0 but the row declares 0"},
    {104, "its body has 1 outputs but the row declares 2 output specs"},
    {105, "output 1 is like input 5, which the row does not have"},
    {106, "3 alignment rules for 2 inputs"},
    {107, "signature 0 declares 1 inputs but the row has 2"},
    {108, "operand must be boolean"},  // the walk plan's rejection of the body itself
};

int64_t selectDefect(const LongType* iArgs, int numIArgs, int64_t /*param*/) {
  if (iArgs == nullptr || numIArgs < 1) return -1;
  const LongType wanted = iArgs[0];
  return wanted >= kDefects[0].selector && wanted <= kDefects[sizeof(kDefects) / sizeof(kDefects[0]) - 1].selector
             ? wanted
             : -1;
}

void buildDefect(const KernelSpec& /*base*/, int64_t selector, int64_t /*param*/, KernelSpec* variant) {
  variant->body = ExprGraph();
  ExprGraph& g = variant->body;
  variant->hasBody = true;
  switch (selector) {
    case 100:
      variant->hasBody = false;
      break;
    case 101:
      g.setRoot(g.input(0) + g.input(2));
      break;
    case 102:
      g.setRoot(g.inputGather(5, {g.c(0.0)}));
      break;
    case 103:
      g.setRoot(g.input(0) + g.scalarParam(0));
      break;
    case 104:
      g.setRoot(g.input(0) + g.input(1));
      variant->outputs = {KernelOutputSpec(), KernelOutputSpec()};
      break;
    case 105: {
      g.setRoot(g.input(0));
      g.addOutput(g.input(1));
      KernelOutputSpec first;
      KernelOutputSpec second;
      second.likeInput = 5;
      variant->outputs = {first, second};
      break;
    }
    case 106:
      g.setRoot(g.input(0) + g.input(1));
      variant->alignments = {KernelOperandAlignment::TRAILING, KernelOperandAlignment::TRAILING,
                             KernelOperandAlignment::TRAILING};
      break;
    case 107: {
      g.setRoot(g.input(0) + g.input(1));
      KernelTypeSignature signature;
      signature.inputs = {KDT_F32};
      variant->signatures = {signature};
      break;
    }
    default:
      g.setRoot(g.unary(ExprOp::NOT, g.input(0)));
      break;
  }
}

int64_t selectThree(const LongType* iArgs, int numIArgs, int64_t /*param*/) {
  return iArgs != nullptr && numIArgs > 0 && iArgs[0] == 3 ? 3 : -1;
}

void buildThrowing(const KernelSpec& /*base*/, int64_t /*selector*/, int64_t /*param*/, KernelSpec* /*variant*/) {
  throw std::runtime_error("the family's own build failure");
}

// The message `iArgVariantRow` throws for `iArgs` on `row`; fails when it resolves without throwing.
std::string thrownMessage(const KernelSpec* row, const std::vector<LongType>& iArgs) {
  try {
    resolve(row, iArgs);
  } catch (const std::exception& error) {
    return error.what();
  }
  throw std::runtime_error("a call that names an invalid variant resolved without throwing");
}

void requireNames(const std::string& message, const std::string& row, LongType selector, const std::string& defect) {
  require(message.find("row '" + row + "'") != std::string::npos, "the message does not name the row: " + message);
  require(message.find("selector " + std::to_string(selector)) != std::string::npos,
          "the message does not name the selector: " + message);
  require(message.find(defect) != std::string::npos, "the message does not state '" + defect + "': " + message);
}

// Eight threads resolve the invalid (row, selector) at once, then this thread again: one message every time.
void checkInvalidVariantThrows(const KernelSpec* row, LongType selector, const std::string& defect) {
  const std::vector<LongType> iArgs = {selector};
  std::vector<std::string> messages(kThreads);
  requireNoFailure(runConcurrently(kThreads, [&](int thread) {
    messages[static_cast<size_t>(thread)] = thrownMessage(row, iArgs);
  }));
  requireNames(messages[0], row->name, selector, defect);
  for (int t = 1; t < kThreads; ++t)
    require(messages[static_cast<size_t>(t)] == messages[0], "threads saw different messages for selector " +
                                                                 std::to_string(selector));
  require(thrownMessage(row, iArgs) == messages[0], "a later resolution threw a different message for selector " +
                                                        std::to_string(selector));
}

void checkMalformedFamilies() {
  const KernelSpec* subtract = registeredRow("subtract");
  const KernelSpec* multiply = registeredRow("multiply");
  std::string error;
  require(declareIArgVariants("subtract", IArgVariantFamily{&selectDefect, &buildDefect}, 0, &error),
          "declaring the defect family failed: " + error);
  require(declareIArgVariants("multiply", IArgVariantFamily{&selectThree, &buildThrowing}, 0, &error),
          "declaring the throwing family failed: " + error);

  for (const Defect& defect : kDefects) checkInvalidVariantThrows(subtract, defect.selector, defect.expected);
  checkInvalidVariantThrows(multiply, 3, "the family's own build failure");
  checkInvalidVariantThrows(multiply, 3, "building it threw");

  // A family whose select names no variant is not a failure: the call resolves to none, as for a row with no family.
  require(resolve(subtract, {kFirstDefect - 1}) == nullptr, "a selector below the defects resolved to a row");
  require(resolve(subtract, {kDefects[sizeof(kDefects) / sizeof(kDefects[0]) - 1].selector + 1}) == nullptr,
          "a selector above the defects resolved to a row");
  require(resolve(multiply, {2}) == nullptr, "the throwing family resolved a call that names no variant");
}

// ── 3. declarations ─────────────────────────────────────────────────────────────────────────────────────────────────

void checkDeclarations() {
  std::string error;
  const IArgVariantFamily defects{&selectDefect, &buildDefect};
  require(declareIArgVariants("subtract", defects, 0, &error), "declaring a family failed: " + error);
  require(declareIArgVariants("subtract", defects, 0, &error),
          "declaring the same family and parameter again failed: " + error);
  error.clear();
  require(!declareIArgVariants("subtract", defects, 1, &error), "a different parameter was accepted");
  require(error.find("subtract") != std::string::npos && error.find("already declared") != std::string::npos,
          "the different-parameter error does not name the row: " + error);
  error.clear();
  require(!declareIArgVariants("subtract", IArgVariantFamily{&selectThree, &buildThrowing}, 0, &error),
          "a different family was accepted");
  require(error.find("already declared") != std::string::npos, "the different-family error is wrong: " + error);
  error.clear();
  require(!declareIArgVariants("no_such_row_for_iarg_variants", defects, 0, &error), "an unregistered row was accepted");
  require(error.find("no_such_row_for_iarg_variants") != std::string::npos,
          "the unregistered-row error does not name the row: " + error);
  error.clear();
  require(!declareIArgVariants("add", IArgVariantFamily{&selectDefect, nullptr}, 0, &error),
          "a family with no build was accepted");
  require(error.find("add") != std::string::npos && error.find("no build") != std::string::npos,
          "the no-build error is wrong: " + error);
  // Neither refusal left a family on `add`.
  require(resolve(registeredRow("add"), {kFirstDefect}) == nullptr, "a refused declaration declared a family");
}

}  // namespace

// One phase per process, so every phase starts from an empty table and its first resolutions race from nothing:
// catalog | malformed | declarations.
int main(int argc, char** argv) {
  const std::string phase = argc == 2 ? argv[1] : "";
  try {
    require(phase == "catalog" || phase == "malformed" || phase == "declarations",
            "usage: iarg-variant-concurrency catalog|malformed|declarations");
    registerBuiltinKernelSpecs();
    if (phase == "catalog") checkCatalogResolution();
    if (phase == "malformed") checkMalformedFamilies();
    if (phase == "declarations") checkDeclarations();
  } catch (const std::exception& error) {
    std::cout << "FAIL iarg-variant-concurrency phase=" << phase << ": " << error.what() << std::endl;
    return 1;
  }
  std::cout << "PASS iarg-variant-concurrency phase=" << phase << " threads=" << kThreads << " rounds=" << kRounds
            << std::endl;
  return 0;
}
