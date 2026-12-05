#include <graph/NativeDynamicShapePlan.h>
#include <graph/GraphBackendResolver.h>
#include <array/ArrayOptions.h>
#include <stdexcept>
#include <iostream>
#include <string>

using namespace sd;
using namespace sd::graph;

static void require(bool condition, const char* detail) {
  if (!condition) throw std::runtime_error(detail);
}

struct FailureBackend : GraphBackend {
  std::string lane;
  std::string failure;
  bool capability = true;
  bool available = true;
  bool ready = true;
  bool succeeds = false;
  bool throwsFailure = false;
  bool nativeSupply = false;
  bool backendOnlyAudit = false;
  int compiles = 0;
  int executions = 0;
  int livePartialResources = 0;
  std::vector<CompilationAuditEntry> audit;
  explicit FailureBackend(std::string name) : lane(std::move(name)) {}
  bool isAvailable() const override { return available; }
  bool isResolvable(const GraphBackendRequest&) const override { return true; }
  bool canFuseSegment(NativeSlot*, int, int) override { return capability; }
  GraphBackendCompilationReadiness compilationReadiness(
      const GraphBackendRequest&, NativeSlot*, int, int) const override {
    GraphBackendCompilationReadiness value;
    value.ready = ready;
    value.reason = ready ? "" : "source metadata pending";
    return value;
  }
  bool compileSegment(GraphSegment& segment, NativeSlot*, NDArray**, int,
                      NDArray**, int, LongType, int, int*, int) override {
    ++compiles;
    struct Partial {
      int& live;
      explicit Partial(int& count) : live(count) { ++live; }
      ~Partial() { --live; }
    } partial(livePartialResources);
    CompilationAuditEntry entry;
    entry.slotIndex = 0;
    entry.opName = "add";
    entry.wasCompiled = succeeds;
    entry.isNativeHandled = succeeds && nativeSupply;
    entry.reason = failure;
    audit = {entry};
    if (!backendOnlyAudit) segment.compilationAudit = audit;
    if (throwsFailure) throw std::runtime_error(failure);
    return succeeds;
  }
  Status executeSegment(GraphSegment&, NativeSlot*, NDArray**, int,
                        NDArray**, int, void*) override {
    ++executions;
    return Status::OK;
  }
  void invalidateCache() override {}
  const char* name() const override { return lane.c_str(); }
  std::vector<CompilationAuditEntry> getLastCompilationAudit() const override { return audit; }
};

struct Fixture {
  NativeSlot slots[1];
  GraphSegment segment;
  GraphBackendRequest request;
  LongType info[6] = {1, 4, 1, 0, 1, 'c'};
  const LongType* externalShapes[1] = {info};
  Fixture() {
    ArrayOptions::setDataType(info, DataType::FLOAT32);
    slots[0].ident.opName = "add";
    slots[0].wiring.numInputs = 1;
    slots[0].wiring.inputSourceIndices = new int[1]{-1};
    slots[0].wiring.numOutputs = 1;
    slots[0].wiring.outputSlotIndices = new int[1]{0};
    slots[0].shapeCache.cachedOutputShapes.push_back(info);
    request.externalInputShapeInfos = externalShapes;
    request.numExternalInputShapeInfos = 1;
  }
  GraphBackendResolver::LoweringResult lower(FailureBackend& first, FailureBackend& second) {
    return GraphBackendResolver::lowerSegment(request, {&first, &second}, &first,
        segment, slots, 0, 0, nullptr, 0, nullptr, 1, 1, 1, nullptr, 0);
  }
};

int main(int argc, char** argv) {
  try {
    require(argc == 2, "lane argument required");
    const std::string lane = argv[1];
    for (const std::string stage : {"emit", "JIT", "load", "partition"}) {
      for (bool throwing : {false, true}) {
        Fixture fixture;
        FailureBackend first(lane), alternate("alternate");
        first.failure = "injected " + stage + " failure";
        first.throwsFailure = throwing;
        first.backendOnlyAudit = !throwing;
        alternate.succeeds = true;
        bool failed = false;
        try {
          fixture.lower(first, alternate);
        } catch (const std::exception& error) {
          failed = true;
          const std::string reason = error.what();
          require(reason.find("ADR-0141") != std::string::npos, "missing admission invariant diagnostic");
          require(reason.find("lane=" + lane) != std::string::npos, "missing lane diagnostic");
          require(reason.find("range=[0-0]") != std::string::npos, "missing range diagnostic");
          require(reason.find("row=add") != std::string::npos, "missing row diagnostic");
          require(reason.find("signature=(FLOAT{4:1;order=c})->(FLOAT{4:1;order=c})") != std::string::npos,
                  "missing bound typed/layout signature");
          require(reason.find(first.failure) != std::string::npos, "lost original stage reason");
        }
        require(failed, "admitted failure returned a nonterminal result");
        require(first.compiles == 1, "first backend did not get exactly one admitted attempt");
        require(alternate.compiles == 0, "alternate backend compiled after admitted failure");
        require(first.executions == 0 && alternate.executions == 0, "failure executed a replacement backend");
        require(first.livePartialResources == 0, "failure leaked partial compilation resources");
        require(!fixture.segment.compilationAudit.empty(), "failed audit was lost");
        for (const auto& entry : fixture.segment.compilationAudit)
          require(!entry.wasCompiled && !entry.isNativeHandled, "failed attempt published compiled/native success audit");
      }
    }
    {
      Fixture fixture;
      FailureBackend pending(lane), alternate("alternate");
      pending.ready = false;
      alternate.succeeds = true;
      const auto result = fixture.lower(pending, alternate);
      require(result.prerequisiteBlocked() && !result.succeeded(), "pending readiness became a compile failure/success");
      require(result.prerequisiteFailureReason == "source metadata pending", "readiness reason was lost");
      require(pending.compiles == 0 && alternate.compiles == 0, "pending backend caused compilation");
      require(result.attempts.size() == 1 && !result.attempts[0].prerequisitesReady, "pending audit contract changed");
    }
    for (bool unavailable : {false, true}) {
      Fixture fixture;
      FailureBackend declined(lane), alternate("alternate");
      if (unavailable) declined.available = false; else declined.capability = false;
      alternate.succeeds = true;
      const auto result = fixture.lower(declined, alternate);
      require(result.succeeded() && result.backend == &alternate, "legitimate early decline blocked admitted alternate");
      require(declined.compiles == 0 && alternate.compiles == 1, "early decline compiled the declined backend");
    }
    {
      Fixture fixture;
      FailureBackend supplier(lane), alternate("alternate");
      supplier.succeeds = true;
      supplier.nativeSupply = true;
      const auto result = fixture.lower(supplier, alternate);
      require(result.succeeded() && result.backend == &supplier, "preselected supplier was rejected");
      require(fixture.segment.compilationAudit[0].isNativeHandled, "legitimate preselected supply audit was weakened");
      require(alternate.compiles == 0, "successful admitted backend tried alternate");
    }
    std::cout << "PASS lane=" << lane << " terminal=8 readiness=1 early-decline=2 supply=1\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
