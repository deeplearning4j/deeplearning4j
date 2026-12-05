/* SPDX-License-Identifier: Apache-2.0 */
// Rows whose program is selected by the call's integer arguments. See IArgVariants.h.

#include <graph/kernelspec/IArgVariants.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <system/common.h>

#include <atomic>
#include <exception>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// One interned (registered row, selector): the variant a family built, or the reason it built no usable one.
//
// The node is pushed on its family before the variant exists and the variant is built afterwards, inside `once`, holding
// no lock but this key's own once-flag. Two selectors of one family, and two families, therefore build concurrently.
struct Variant {
  Variant(int64_t selectorValue, Variant* following) : selector(selectorValue), next(following) {}

  const int64_t selector;
  Variant* const next;  // newest first; fixed before the node is published and never changed after
  std::once_flag once;
  // Written inside `once` only; read after `row` was acquired or after `once` returned.
  KernelSpec spec;
  std::string defect;
  // Non-null exactly when the variant was built and checked out. Released after `spec` is final, so a reader that
  // acquires it uses the row with no lock.
  std::atomic<const KernelSpec*> row{nullptr};
};

// A row's declared family and the variants interned for it.
struct Declared {
  Declared(const KernelSpec* registered, const IArgVariantFamily& declaredFamily, int64_t rowParam)
      : base(registered), family(declaredFamily), param(rowParam) {}

  const KernelSpec* const base;
  const IArgVariantFamily family;
  const int64_t param;
  std::mutex insertion;  // serializes pushes onto `variants`; never held while a variant is built
  std::atomic<Variant*> variants{nullptr};

  Variant* find(int64_t selector) const {
    for (Variant* variant = variants.load(std::memory_order_acquire); variant != nullptr; variant = variant->next)
      if (variant->selector == selector) return variant;
    return nullptr;
  }

  // The node for `selector`, pushed when it is new. A call that finds its variant already interned never locks.
  Variant& intern(int64_t selector) {
    if (Variant* found = find(selector)) return *found;
    std::lock_guard<std::mutex> lock(insertion);
    // Another thread may have pushed this selector while this one waited.
    if (Variant* found = find(selector)) return *found;
    Variant* fresh = new Variant(selector, variants.load(std::memory_order_relaxed));
    variants.store(fresh, std::memory_order_release);
    return *fresh;
  }
};

// The published table: an immutable map from a registered row to its family, keyed by the row's address (the registry's
// rows live in an insertion-only std::map, so an address is a row's identity for the life of the process). A
// declaration builds a complete new map and publishes it with one release store, so a resolution reads whichever map it
// acquired without a lock and never observes a half-declared family. A superseded map is never freed, because a
// concurrent reader may still hold it: declarations are catalog-registration events, one per row with a family.
using FamilyIndex = std::map<const KernelSpec*, Declared*>;

struct Catalog {
  std::mutex declaration;  // serializes declarations; a resolution never takes it
  std::atomic<const FamilyIndex*> families{nullptr};
};

// Never destroyed: a plan may ask for a variant while static destructors run.
Catalog& catalog() {
  static Catalog* const instance = new Catalog();
  return *instance;
}

// What a variant must satisfy before a lane may walk it. KernelSpec::validate() is the check for a registered row and
// does not apply: it states a row's whole contract (the category that admits a body, the dtype mask its signatures must
// cover, each described signature's compute against the ops the body reaches), while a variant is the registered row
// with the body, placement and signatures its family replaced. Every body a lane walks passes planExprWalk first
// (planKernelExprMap, admitKernelExpr), so this is that walk plus the arity facts validate() states about a body: every
// operand and scalar it reads exists, there is one output spec per body output, and one alignment rule and one signature
// operand per input. Empty when the variant is well formed, else what is wrong with it.
std::string variantDefect(const KernelSpec& variant) {
  if (!variant.hasBody) return "its family set no body";
  if (variant.numInputs < 0) return "it declares " + std::to_string(variant.numInputs) + " inputs";
  const ExprGraph& body = variant.body;
  const ExprWalkPlan walk = planExprWalk(body);  // validates the graph first: the node indices below are in range
  if (!walk.ok()) return "body: " + walk.error;

  const std::vector<ExprNode>& nodes = body.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    int32_t ordinal = -1;
    switch (nodes[i].op) {
      case ExprOp::INPUT:
      case ExprOp::INPUT_SHIFTED:
        ordinal = nodes[i].index;
        break;
      case ExprOp::INPUT_GATHER:
        ordinal = body.gatherInfo(static_cast<int32_t>(i)).inputOrdinal;
        break;
      case ExprOp::SCALAR_PARAM:
        if (nodes[i].index >= static_cast<int32_t>(variant.scalars.size()))
          return "node " + std::to_string(i) + " reads scalar param " + std::to_string(nodes[i].index) +
                 " but the row declares " + std::to_string(variant.scalars.size());
        break;
      default:
        break;
    }
    if (ordinal >= variant.numInputs)
      return "node " + std::to_string(i) + " reads input " + std::to_string(ordinal) + " but the row has " +
             std::to_string(variant.numInputs) + " inputs";
  }

  const size_t bodyOutputs = static_cast<size_t>(body.outputCount());
  if (variant.outputs.empty() ? bodyOutputs != 1 : variant.outputs.size() != bodyOutputs)
    return "its body has " + std::to_string(bodyOutputs) + " outputs but the row declares " +
           std::to_string(variant.outputs.size()) + " output specs";
  for (size_t k = 0; k < variant.outputs.size(); ++k)
    if (variant.outputs[k].likeInput < 0 || variant.outputs[k].likeInput >= variant.numInputs)
      return "output " + std::to_string(k) + " is like input " + std::to_string(variant.outputs[k].likeInput) +
             ", which the row does not have";

  const size_t inputs = static_cast<size_t>(variant.numInputs);
  if (!variant.alignments.empty() && variant.alignments.size() != inputs)
    return std::to_string(variant.alignments.size()) + " alignment rules for " + std::to_string(inputs) + " inputs";
  for (size_t i = 0; i < variant.signatures.size(); ++i)
    if (variant.signatures[i].inputs.size() != inputs)
      return "signature " + std::to_string(i) + " declares " + std::to_string(variant.signatures[i].inputs.size()) +
             " inputs but the row has " + std::to_string(inputs);
  return "";
}

// Runs once per (row, selector), inside Variant::once. A failure is recorded, not thrown through std::call_once, so it
// is the same for every caller and never re-runs the build.
void buildVariant(const Declared& declared, Variant& variant) {
  try {
    variant.spec = *declared.base;
    declared.family.build(*declared.base, variant.selector, declared.param, &variant.spec);
    variant.defect = variantDefect(variant.spec);
    // ADR-0194 section 6d (R-1): the variant keeps its base row's name, so it is named by its base and selector for
    // every intern key and artifact identity (programIdentityName). A clash is this variant's defect.
    if (variant.defect.empty())
      registerProgramIdentity(&variant.spec, programIdentityName(declared.base) + "|iArgVariant:" +
                                                 std::to_string(variant.selector));
  } catch (const std::exception& error) {
    variant.defect = std::string("building it threw: ") + error.what();
  } catch (...) {
    variant.defect = "building it threw a non-standard exception";
  }
  if (variant.defect.empty()) variant.row.store(&variant.spec, std::memory_order_release);
}

}  // namespace

bool declareIArgVariants(const char* rowName, const IArgVariantFamily& family, int64_t param, std::string* error) {
  const std::string name = rowName == nullptr ? std::string() : std::string(rowName);
  if (family.build == nullptr) {
    if (error != nullptr) *error = name + ": an iArg variant family has no build";
    return false;
  }
  const KernelSpec* row = name.empty() ? nullptr : KernelSpecRegistry::getInstance().find(name);
  if (row == nullptr) {
    if (error != nullptr)
      *error = name + ": iArg variants are declared for a registered row, and no row is registered under that name";
    return false;
  }
  Catalog& table = catalog();
  std::lock_guard<std::mutex> lock(table.declaration);
  const FamilyIndex* current = table.families.load(std::memory_order_acquire);
  if (current != nullptr) {
    const auto existing = current->find(row);
    if (existing != current->end()) {
      const Declared& declared = *existing->second;
      if (declared.family.select == family.select && declared.family.build == family.build && declared.param == param)
        return true;
      if (error != nullptr) *error = name + ": iArg variants are already declared with a different family or parameter";
      return false;
    }
  }
  FamilyIndex* next = current != nullptr ? new FamilyIndex(*current) : new FamilyIndex();
  next->emplace(row, new Declared(row, family, param));
  table.families.store(next, std::memory_order_release);
  return true;
}

bool iArgVariantsDeclared(const KernelSpec* base) {
  if (base == nullptr) return false;
  const FamilyIndex* families = catalog().families.load(std::memory_order_acquire);
  return families != nullptr && families->find(base) != families->end();
}

const KernelSpec* iArgVariantRow(const KernelSpec* base, const LongType* iArgs, int numIArgs) {
  if (base == nullptr) return nullptr;
  const FamilyIndex* families = catalog().families.load(std::memory_order_acquire);
  if (families == nullptr) return nullptr;
  const auto entry = families->find(base);
  if (entry == families->end()) return nullptr;
  Declared& declared = *entry->second;
  const int64_t selector =
      declared.family.select != nullptr ? declared.family.select(iArgs, numIArgs, declared.param) : 0;
  if (selector < 0) return nullptr;
  Variant& variant = declared.intern(selector);
  if (const KernelSpec* ready = variant.row.load(std::memory_order_acquire)) return ready;
  std::call_once(variant.once, [&declared, &variant]() { buildVariant(declared, variant); });
  if (!variant.defect.empty()) {
    const std::string message = "kernelspec: the iArg variant of row '" + base->name + "' with selector " +
                                std::to_string(selector) + " is invalid: " + variant.defect;
    THROW_EXCEPTION(message.c_str());
  }
  return variant.row.load(std::memory_order_acquire);
}

}  // namespace kernelspec
}  // namespace sd
