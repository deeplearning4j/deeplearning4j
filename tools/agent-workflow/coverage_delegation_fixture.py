#!/usr/bin/env python3
"""Fixtures for coverage_delegation.py `selftest`.

Each case is a few inline C++ files (path -> text) and the inventory the reader must produce from them:
CASES compare the `backends` and `unresolved` parts of the read result, CHECK_CASES compare the `check`
command's verdict against a runtime log. A case covers one pattern of the delegation declarations:

  literal_semantic_literal_types   a mapping assigned field by field and one built by positional aggregate
  helper_table_types               type lists drawn from a constexpr array through a helper, a struct table
  builder_default_arguments        a shared builder whose defaults sit on the header prototype
  isa_conditional_list             a type list that grows with the host instruction set
  sdk_guarded_block                rows and a registration under preprocessor guards
  device_query_condition           a row registered under a vendor runtime query
  dedupe_with_methods_and_find     inline struct methods, std::find over a vector, continue
  function_pointer_predicate       a builder that keeps the types a predicate argument admits
  graph_lane_with_eager_namesake   a graph lane whose engine shares a name with an eager backend
  undecided_type_list              a type list no source text decides: reported, never guessed
"""

DATATYPE_H = ("libnd4j/include/array/DataType.h", """
namespace sd {
enum class DataType {
  INHERIT = 0, BOOL = 1, FLOAT8 = 2, HALF = 3, HALF2 = 4, FLOAT32 = 5, DOUBLE = 6, INT8 = 7, INT16 = 8, INT32 = 9,
  INT64 = 10, UINT8 = 11, UINT16 = 12, UINT32 = 13, UINT64 = 14, QINT8 = 15, QINT16 = 16, BFLOAT16 = 17,
};
}
""")

TEMPLATES_H = ("libnd4j/include/graph/kernelspec/KernelTemplates.h", """
namespace sd {
namespace kernelspec {
enum class ProgramRoute { TRANSLATE = 0, DELEGATE = 1 };
struct ProgramApiMapping {
  std::string semantic;
  ProgramRoute route = ProgramRoute::TRANSLATE;
  std::string api;
  std::string entry;
  int revision = 0;
  std::vector<DataType> computeTypes;
  std::vector<DataType> storageTypes;
};
}  // namespace kernelspec
}  // namespace sd
""")

PRELUDE = [DATATYPE_H, TEMPLATES_H]
FX_OPS = "libnd4j/include/ops/declarable/platform/fx/fxOps.cpp"


def files(*extra):
    return dict(PRELUDE + list(extra))


def line_of(text, needle, occurrence=1):
    """The 1-based line of the n-th line of `text` that contains `needle`."""
    seen = 0
    for number, line in enumerate(text.split("\n"), 1):
        if needle in line:
            seen += 1
            if seen == occurrence:
                return number
    raise AssertionError("fixture text has no line containing %r" % needle)


def provider(body, helpers="", guard_open="", guard_close="", engine="fx"):
    """An eager backend source: device profile naming `engine`, an op list built by `body`, the registration."""
    return """
namespace sd {
namespace ops {
namespace platforms {
%(helpers)s
namespace {
DeviceProfile fxDevice() {
  DeviceProfile device;
  device.engine = "%(engine)s";
  return device;
}

std::vector<DelegatedOp> fxOps() {
  std::vector<DelegatedOp> ops;
%(body)s
  return ops;
}
}  // namespace
%(guard_open)s
static const bool fxRegistered = registerDelegationBackendProvider("fx", Engine::FX, &fxDevice, &fxOps);
%(guard_close)s
}  // namespace platforms
}  // namespace ops
}  // namespace sd
""" % {"helpers": helpers, "body": body, "engine": engine, "guard_open": guard_open, "guard_close": guard_close}


def mapping(semantic, api, entry, route, compute, storage, source, conditions=()):
    return {"semantic": semantic, "route": route, "api": api, "entry": entry, "computeTypes": compute,
            "storageTypes": storage, "typeConditions": list(conditions), "source": source}


def backend(mappings, family="eager", engine=None, guard=None):
    return {"family": family, "engine": engine, "sdkGuard": guard, "mappings": mappings}


# --- literal semantic and literal types ------------------------------------------------------------------------
LITERAL = provider("""
  ProgramApiMapping exp;
  exp.semantic = "ELEMENTWISE/1";
  exp.route = ProgramRoute::DELEGATE;
  exp.api = "fx.elementwise";
  exp.entry = "fx_exp";
  exp.computeTypes = {DataType::FLOAT32};
  exp.storageTypes = {DataType::FLOAT32, DataType::DOUBLE};
  ops.push_back(delegate(exp, fxPrimitive()));
  ProgramApiMapping any;
  any.semantic = "FILL/1";
  any.route = ProgramRoute::DELEGATE;
  any.api = "fx.fill";
  any.entry = "fx_fill";
  ops.push_back(delegate(any, fxPrimitive()));
  ops.push_back(delegate(ProgramApiMapping{"REDUCE/1", ProgramRoute::TRANSLATE, "fx.reduce", "fx_sum"}, fxPrimitive()));
""")

LITERAL_CASE = {
    "name": "literal_semantic_literal_types",
    "files": files((FX_OPS, LITERAL)),
    "expect": {"backends": {"fx": backend([
        mapping("ELEMENTWISE/1", "fx.elementwise", "fx_exp", "DELEGATE", ["FLOAT32"], ["FLOAT32", "DOUBLE"],
                "%s:%d" % (FX_OPS, line_of(LITERAL, "delegate(exp"))),
        mapping("FILL/1", "fx.fill", "fx_fill", "DELEGATE", None, None,
                "%s:%d" % (FX_OPS, line_of(LITERAL, "delegate(any"))),
        mapping("REDUCE/1", "fx.reduce", "fx_sum", "TRANSLATE", None, None,
                "%s:%d" % (FX_OPS, line_of(LITERAL, 'ProgramApiMapping{"REDUCE/1"'))),
    ])}},
}

# --- type lists from helper tables -----------------------------------------------------------------------------
TABLE_HELPERS = """
static constexpr DataType kFxTypes[] = {DataType::HALF, DataType::FLOAT32, DataType::HALF};

std::vector<DataType> fxTypes() {
  std::vector<DataType> types;
  for (DataType type : kFxTypes) types.push_back(type);
  return types;
}

struct FxRow {
  const char* entry;
  DataType type;
};
static constexpr FxRow kFxRows[] = {{"fx_a", DataType::INT8}, {"fx_b", DataType::INT32}};
"""

TABLE = provider("""
  ProgramApiMapping all;
  all.semantic = "NORM/1";
  all.route = ProgramRoute::DELEGATE;
  all.api = "fx.norm";
  all.entry = "fx_norm";
  all.computeTypes = fxTypes();
  all.storageTypes = fxTypes();
  ops.push_back(delegate(all, fxPrimitive()));
  for (const FxRow& row : kFxRows) {
    ProgramApiMapping each;
    each.semantic = "CAST/1";
    each.route = ProgramRoute::DELEGATE;
    each.api = "fx.cast";
    each.entry = row.entry;
    each.computeTypes = {row.type};
    each.storageTypes = {row.type, DataType::FLOAT32};
    ops.push_back(delegate(each, fxPrimitive()));
  }
""", helpers=TABLE_HELPERS)

TABLE_CASE = {
    "name": "helper_table_types",
    "files": files((FX_OPS, TABLE)),
    "expect": {"backends": {"fx": backend([
        mapping("NORM/1", "fx.norm", "fx_norm", "DELEGATE", ["HALF", "FLOAT32"], ["HALF", "FLOAT32"],
                "%s:%d" % (FX_OPS, line_of(TABLE, "delegate(all"))),
        mapping("CAST/1", "fx.cast", "fx_a", "DELEGATE", ["INT8"], ["INT8", "FLOAT32"],
                "%s:%d" % (FX_OPS, line_of(TABLE, "delegate(each"))),
        mapping("CAST/1", "fx.cast", "fx_b", "DELEGATE", ["INT32"], ["INT32", "FLOAT32"],
                "%s:%d" % (FX_OPS, line_of(TABLE, "delegate(each"))),
    ])}},
}

# --- builder default arguments ---------------------------------------------------------------------------------
BUILDER_H = ("libnd4j/include/graph/kernelspec/FxRegionMapping.h", """
namespace sd {
namespace kernelspec {
ProgramApiMapping fxElementwiseMapping(const char* entry, DataType storage, DataType compute = DataType::FLOAT32,
                                       const char* api = "fx.elementwise", int revision = 1);
}  // namespace kernelspec
}  // namespace sd
""")

BUILDER_CPP = ("libnd4j/include/graph/kernelspec/impl/FxRegionMapping.cpp", """
namespace sd {
namespace kernelspec {
ProgramApiMapping fxElementwiseMapping(const char* entry, DataType storage, DataType compute, const char* api,
                                       int revision) {
  ProgramApiMapping mapping;
  mapping.semantic = "ELEMENTWISE/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.computeTypes = {compute};
  mapping.storageTypes = {storage};
  return mapping;
}
}  // namespace kernelspec
}  // namespace sd
""")

BUILDER = provider("""
  ops.push_back(delegate(fxElementwiseMapping("fx_exp", DataType::HALF), fxPrimitive()));
  ops.push_back(delegate(fxElementwiseMapping("fx_log", DataType::DOUBLE, DataType::DOUBLE, "fx.special"),
                         fxPrimitive()));
""")

BUILDER_CASE = {
    "name": "builder_default_arguments",
    "files": files(BUILDER_H, BUILDER_CPP, (FX_OPS, BUILDER)),
    "expect": {"backends": {"fx": backend([
        mapping("ELEMENTWISE/1", "fx.elementwise", "fx_exp", "DELEGATE", ["FLOAT32"], ["HALF"],
                "%s:%d" % (FX_OPS, line_of(BUILDER, '"fx_exp"'))),
        mapping("ELEMENTWISE/1", "fx.special", "fx_log", "DELEGATE", ["DOUBLE"], ["DOUBLE"],
                "%s:%d" % (FX_OPS, line_of(BUILDER, 'ops.push_back(delegate(fxElementwiseMapping("fx_log"'))),
    ])}},
}

# --- instruction-set conditional list --------------------------------------------------------------------------
ISA_CPP = ("libnd4j/include/graph/kernelspec/impl/FxIsa.cpp", """
namespace sd {
namespace kernelspec {
bool fxIsaComputes(DataType type) {
  switch (type) {
    case DataType::FLOAT32:
      return true;
    case DataType::BFLOAT16:
      return dnnl_get_effective_cpu_isa() >= dnnl_cpu_isa_avx512_core_bf16;
    case DataType::HALF:
      return dnnl_get_effective_cpu_isa() >= dnnl_cpu_isa_avx512_core_amx_fp16;
    default:
      return false;
  }
}

std::vector<DataType> fxIsaHalfTypes(std::vector<DataType> base, std::initializer_list<DataType> candidates) {
  for (const DataType half : candidates)
    if (fxIsaComputes(half)) base.push_back(half);
  return base;
}
}  // namespace kernelspec
}  // namespace sd
""")

ISA = provider("""
  for (DataType storage : fxIsaHalfTypes({DataType::FLOAT32}, {DataType::BFLOAT16, DataType::HALF})) {
    ProgramApiMapping row;
    row.semantic = "CONTRACT/1";
    row.route = ProgramRoute::DELEGATE;
    row.api = "fx.matmul";
    row.entry = "fx_matmul";
    row.computeTypes = {DataType::FLOAT32};
    row.storageTypes = {storage};
    ops.push_back(delegate(row, fxPrimitive()));
  }
  ProgramApiMapping whole;
  whole.semantic = "ELEMENTWISE_BINARY/1";
  whole.route = ProgramRoute::DELEGATE;
  whole.api = "fx.binary";
  whole.entry = "fx_add";
  whole.computeTypes = fxIsaHalfTypes({DataType::FLOAT32}, {DataType::BFLOAT16});
  whole.storageTypes = fxIsaHalfTypes({DataType::FLOAT32}, {DataType::BFLOAT16});
  ops.push_back(delegate(whole, fxPrimitive()));
""")

ISA_BF16 = "HOST_ISA:>=avx512_core_bf16"
ISA_FP16 = "HOST_ISA:>=avx512_core_amx_fp16"
ISA_QUERY = "HOST_ISA:dnnl_get_effective_cpu_isa"
ISA_CASE = {
    "name": "isa_conditional_list",
    "files": files(ISA_CPP, (FX_OPS, ISA)),
    "expect": {"backends": {"fx": backend([
        mapping("CONTRACT/1", "fx.matmul", "fx_matmul", "DELEGATE", ["FLOAT32"], ["FLOAT32"],
                "%s:%d" % (FX_OPS, line_of(ISA, "delegate(row"))),
        mapping("CONTRACT/1", "fx.matmul", "fx_matmul", "DELEGATE", ["FLOAT32"], ["BFLOAT16"],
                "%s:%d" % (FX_OPS, line_of(ISA, "delegate(row")), [ISA_QUERY, ISA_BF16]),
        mapping("CONTRACT/1", "fx.matmul", "fx_matmul", "DELEGATE", ["FLOAT32"], ["HALF"],
                "%s:%d" % (FX_OPS, line_of(ISA, "delegate(row")), [ISA_QUERY, ISA_FP16]),
        mapping("ELEMENTWISE_BINARY/1", "fx.binary", "fx_add", "DELEGATE", ["FLOAT32", "BFLOAT16"],
                ["FLOAT32", "BFLOAT16"], "%s:%d" % (FX_OPS, line_of(ISA, "delegate(whole")),
                [ISA_QUERY, ISA_BF16]),
    ])}},
}

# --- SDK guards ------------------------------------------------------------------------------------------------
GUARDED = provider("""
  ProgramApiMapping plain;
  plain.semantic = "POOL/1";
  plain.route = ProgramRoute::DELEGATE;
  plain.api = "fx.pool";
  plain.entry = "fx_pool_max";
  plain.computeTypes = {DataType::FLOAT32};
  plain.storageTypes = {DataType::FLOAT32};
  ops.push_back(delegate(plain, fxPrimitive()));
#if HAVE_FXSDK
  ProgramApiMapping sdk;
  sdk.semantic = "POOL/1";
  sdk.route = ProgramRoute::DELEGATE;
  sdk.api = "fx.pool";
  sdk.entry = "fx_pool_avg";
  sdk.computeTypes = {DataType::FLOAT32};
  sdk.storageTypes = {DataType::FLOAT32};
  ops.push_back(delegate(sdk, fxPrimitive()));
#endif
""", guard_open="#if defined(HAVE_FXLIB)", guard_close="#endif")

GUARDED_CASE = {
    "name": "sdk_guarded_block",
    "files": files((FX_OPS, GUARDED)),
    "expect": {"backends": {"fx": backend([
        mapping("POOL/1", "fx.pool", "fx_pool_max", "DELEGATE", ["FLOAT32"], ["FLOAT32"],
                "%s:%d" % (FX_OPS, line_of(GUARDED, "delegate(plain"))),
        mapping("POOL/1", "fx.pool", "fx_pool_avg", "DELEGATE", ["FLOAT32"], ["FLOAT32"],
                "%s:%d" % (FX_OPS, line_of(GUARDED, "delegate(sdk")), ["BUILD:HAVE_FXSDK"]),
    ], guard="defined(HAVE_FXLIB)")}},
}

# --- a vendor runtime query ------------------------------------------------------------------------------------
QUERY = provider("""
  ProgramApiMapping base;
  base.semantic = "CONVOLUTION/1";
  base.route = ProgramRoute::DELEGATE;
  base.api = "fx.conv";
  base.entry = "fx_conv_fwd";
  base.computeTypes = {DataType::FLOAT32};
  base.storageTypes = {DataType::FLOAT32};
  ops.push_back(delegate(base, fxPrimitive()));
  if (cudnnGetVersion() >= 9000) {
    ProgramApiMapping graph = base;
    graph.entry = "fx_conv_graph";
    ops.push_back(delegate(graph, fxPrimitive()));
  }
""")

QUERY_CASE = {
    "name": "device_query_condition",
    "files": files((FX_OPS, QUERY)),
    "expect": {"backends": {"fx": backend([
        mapping("CONVOLUTION/1", "fx.conv", "fx_conv_fwd", "DELEGATE", ["FLOAT32"], ["FLOAT32"],
                "%s:%d" % (FX_OPS, line_of(QUERY, "delegate(base"))),
        mapping("CONVOLUTION/1", "fx.conv", "fx_conv_graph", "DELEGATE", ["FLOAT32"], ["FLOAT32"],
                "%s:%d" % (FX_OPS, line_of(QUERY, "delegate(graph")), ["DEVICE_CAPABILITY:cudnnGetVersion"]),
    ])}},
}

# --- inline methods, std::find, continue -----------------------------------------------------------------------
DESCRIPTOR_H = ("libnd4j/include/graph/kernelspec/FxDescriptor.h", """
namespace sd {
namespace kernelspec {
struct FxDescriptor : public FxBase {
  bool bias = false;
  std::string reason;
  bool recognised() const { return reason.empty(); }
};
}  // namespace kernelspec
}  // namespace sd
""")

DEDUPE = provider("""
  std::vector<int> families;
  for (int step = 0; step < 4; ++step) {
    FxDescriptor d;
    d.bias = step == 1 || step == 3;
    if (step == 2) d.reason = "unclassified";
    if (!d.recognised()) continue;
    const int family = d.bias ? 7 : 5;
    if (std::find(families.begin(), families.end(), family) == families.end()) families.push_back(family);
  }
  for (const int family : families) {
    ProgramApiMapping row;
    row.semantic = "CONTRACT_EPILOGUE/1";
    row.route = ProgramRoute::DELEGATE;
    row.api = "fx.matmul";
    row.entry = family == 7 ? "fx_matmul_bias" : "fx_matmul_plain";
    row.computeTypes = {DataType::FLOAT32};
    row.storageTypes = {DataType::FLOAT32};
    ops.push_back(delegate(row, fxPrimitive()));
  }
""")

DEDUPE_CASE = {
    "name": "dedupe_with_methods_and_find",
    "files": files(DESCRIPTOR_H, (FX_OPS, DEDUPE)),
    "expect": {"backends": {"fx": backend([
        mapping("CONTRACT_EPILOGUE/1", "fx.matmul", "fx_matmul_plain", "DELEGATE", ["FLOAT32"], ["FLOAT32"],
                "%s:%d" % (FX_OPS, line_of(DEDUPE, "delegate(row"))),
        mapping("CONTRACT_EPILOGUE/1", "fx.matmul", "fx_matmul_bias", "DELEGATE", ["FLOAT32"], ["FLOAT32"],
                "%s:%d" % (FX_OPS, line_of(DEDUPE, "delegate(row"))),
    ])}},
}

# --- a function-pointer predicate ------------------------------------------------------------------------------
VIEW_H = ("libnd4j/include/graph/kernelspec/FxViewRegion.h", """
namespace sd {
namespace kernelspec {
ProgramApiMapping fxViewMapping(const char* semantic, const char* entry, bool (*mapped)(DataType));
bool fxStorageMapped(DataType type);
bool fxNarrowMapped(DataType type);
}  // namespace kernelspec
}  // namespace sd
""")

VIEW_CPP = ("libnd4j/include/graph/kernelspec/impl/FxViewRegion.cpp", """
namespace sd {
namespace kernelspec {
bool fxStorageMapped(DataType type) {
  return type == DataType::FLOAT32 || type == DataType::DOUBLE || type == DataType::INT8;
}
bool fxNarrowMapped(DataType type) { return fxStorageMapped(type) && type != DataType::DOUBLE; }

ProgramApiMapping fxViewMapping(const char* semantic, const char* entry, bool (*mapped)(DataType)) {
  ProgramApiMapping mapping;
  mapping.semantic = semantic;
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = "fx.view";
  mapping.entry = entry;
  for (DataType type : {DataType::FLOAT32, DataType::DOUBLE, DataType::INT8, DataType::INT64}) {
    if (!mapped(type)) continue;
    mapping.computeTypes.push_back(type);
    mapping.storageTypes.push_back(type);
  }
  return mapping;
}
}  // namespace kernelspec
}  // namespace sd
""")

VIEW = provider("""
  struct View {
    const char* semantic;
    const char* entry;
    bool (*mapped)(DataType);
  };
  for (const View& view : {View{"VIEW/RESHAPE/1", "fx_reshape", &fxStorageMapped},
                           View{"VIEW/PERMUTE/1", "fx_transpose", &fxNarrowMapped}})
    ops.push_back(delegate(fxViewMapping(view.semantic, view.entry, view.mapped), fxPrimitive()));
""")

VIEW_CASE = {
    "name": "function_pointer_predicate",
    "files": files(VIEW_H, VIEW_CPP, (FX_OPS, VIEW)),
    "expect": {"backends": {"fx": backend([
        mapping("VIEW/RESHAPE/1", "fx.view", "fx_reshape", "DELEGATE", ["FLOAT32", "DOUBLE", "INT8"],
                ["FLOAT32", "DOUBLE", "INT8"], "%s:%d" % (FX_OPS, line_of(VIEW, "ops.push_back"))),
        mapping("VIEW/PERMUTE/1", "fx.view", "fx_transpose", "DELEGATE", ["FLOAT32", "INT8"],
                ["FLOAT32", "INT8"], "%s:%d" % (FX_OPS, line_of(VIEW, "ops.push_back"))),
    ])}},
}

# --- a graph lane next to an eager backend of the same engine name ---------------------------------------------
LANE_CPP = ("libnd4j/include/graph/cpu/FxKernelExprLane.cpp", """
namespace sd {
namespace graph {
namespace {
constexpr const char* kEngineFx = "fx";

std::vector<kernelspec::ProgramApiMapping> fxApiMappings() {
  std::vector<kernelspec::ProgramApiMapping> mappings;
  for (const DataType type : {DataType::FLOAT32, DataType::INT32}) {
    kernelspec::ProgramApiMapping row;
    row.semantic = "ORDER/1";
    row.route = kernelspec::ProgramRoute::TRANSLATE;
    row.api = "fx.order";
    row.entry = "fx_sort";
    row.computeTypes = {type};
    row.storageTypes = {type};
    mappings.push_back(row);
  }
  return mappings;
}

const kernelspec::KernelLane<FxExprLane>& fxLane() {
  static const kernelspec::KernelLane<FxExprLane> lane{kEngineFx, &fxEmitters, &fxTraits, fxApiMappings()};
  return lane;
}

static const bool fxLaneRegistered = kernelspec::registerLaneTables<FxExprLane>(kEngineFx, &fxLane);
}  // namespace
}  // namespace graph
}  // namespace sd
""")

LANE_OPS = provider("""
  ProgramApiMapping row;
  row.semantic = "REDUCE/1";
  row.route = ProgramRoute::DELEGATE;
  row.api = "fx.reduce";
  row.entry = "fx_sum";
  row.computeTypes = {DataType::DOUBLE};
  row.storageTypes = {DataType::DOUBLE};
  ops.push_back(delegate(row, fxPrimitive()));
""")

LANE_CASE = {
    "name": "graph_lane_with_eager_namesake",
    "files": files(LANE_CPP, (FX_OPS, LANE_OPS)),
    "expect": {"backends": {
        "fx": backend([mapping("REDUCE/1", "fx.reduce", "fx_sum", "DELEGATE", ["DOUBLE"], ["DOUBLE"],
                               "%s:%d" % (FX_OPS, line_of(LANE_OPS, "delegate(row")))]),
        "fx_graph": backend([
            mapping("ORDER/1", "fx.order", "fx_sort", "TRANSLATE", ["FLOAT32"], ["FLOAT32"],
                    "%s:%d" % (LANE_CPP[0], line_of(LANE_CPP[1], "mappings.push_back"))),
            mapping("ORDER/1", "fx.order", "fx_sort", "TRANSLATE", ["INT32"], ["INT32"],
                    "%s:%d" % (LANE_CPP[0], line_of(LANE_CPP[1], "mappings.push_back"))),
        ], family="graph", engine="fx"),
    }},
}

# --- a type list the source text does not decide ---------------------------------------------------------------
UNDECIDED = provider("""
  ProgramApiMapping row;
  row.semantic = "ELEMENTWISE/1";
  row.route = ProgramRoute::DELEGATE;
  row.api = "fx.elementwise";
  row.entry = "fx_mystery";
  row.computeTypes = fxMysteryTypes();
  row.storageTypes = {DataType::FLOAT32};
  ops.push_back(delegate(row, fxPrimitive()));
""")

UNDECIDED_CASE = {
    "name": "undecided_type_list",
    "files": files((FX_OPS, UNDECIDED)),
    "expect": {
        "backends": {"fx": backend([
            mapping("ELEMENTWISE/1", "fx.elementwise", "fx_mystery", "DELEGATE", None, ["FLOAT32"],
                    "%s:%d" % (FX_OPS, line_of(UNDECIDED, "delegate(row")))])},
        "unresolved": [{
            "backend": "fx", "source": "%s:%d" % (FX_OPS, line_of(UNDECIDED, "delegate(row")),
            "text": "computeTypes of fx.elementwise/fx_mystery",
            "why": "call to fxMysteryTypes, which is not in the scanned source"}],
    },
}

CASES = [LITERAL_CASE, TABLE_CASE, BUILDER_CASE, ISA_CASE, GUARDED_CASE, QUERY_CASE, DEDUPE_CASE, VIEW_CASE,
         LANE_CASE, UNDECIDED_CASE]

# --- `check`: the inventory against runtime lines --------------------------------------------------------------
CHECK_FILES = files((FX_OPS, LITERAL))
CHECK_ISA_FILES = files(ISA_CPP, (FX_OPS, ISA))

CHECK_CASES = [
    {"name": "check_agreeing_log",
     "files": CHECK_FILES,
     "log": "\n".join([
         "DELEGATION_MAPPING_UNREACHED fx fx.elementwise/fx_exp ELEMENTWISE/1 compute=FLOAT32 storage=FLOAT32,DOUBLE",
         "DELEGATION_MAPPING_SEMANTIC_UNSEEN fx fx.fill/fx_fill FILL/1",
         "COVERAGE_DELEGATION_EAGER fx fx.elementwise/fx_exp DERIVED",
         "DELEGATION_MAPPING_VOCABULARY_TOTAL engines=1 mappings=3",
     ]),
     "fatal": 0,
     "contains": ["backend fx: runtime mapping lines matched=2 named-condition=0 differences=0",
                  "total mappings: runtime 3 within inventory range [3, 3]"]},
    {"name": "check_type_difference",
     "files": CHECK_FILES,
     "log": "DELEGATION_MAPPING_UNREACHED fx fx.elementwise/fx_exp ELEMENTWISE/1 compute=FLOAT32 storage=FLOAT32",
     "fatal": 1,
     "contains": ["DIFF fx: fx.elementwise/fx_exp ELEMENTWISE/1 runtime compute=FLOAT32 storage=FLOAT32"]},
    {"name": "check_mapping_missing_from_inventory",
     "files": CHECK_FILES,
     "log": "DELEGATION_MAPPING_UNREACHED fx fx.elementwise/fx_tanh ELEMENTWISE/1 compute=FLOAT32 storage=FLOAT32",
     "fatal": 1,
     "contains": ["DIFF fx: runtime UNREACHED fx.elementwise/fx_tanh ELEMENTWISE/1 is not in the inventory"]},
    {"name": "check_difference_under_named_condition",
     "files": CHECK_ISA_FILES,
     "log": "DELEGATION_MAPPING_UNREACHED fx fx.matmul/fx_matmul CONTRACT/1 compute=FLOAT32 storage=HALF,FLOAT32",
     "fatal": 0,
     "contains": ["NAMED fx: fx.matmul/fx_matmul CONTRACT/1 types differ under "]},
    {"name": "check_engine_without_backend",
     "files": CHECK_FILES,
     "log": "COVERAGE_DELEGATION_EAGER_ROUTES gx derived=1 hand_written=0",
     "fatal": 1,
     "contains": ["DIFF gx: the log covers this engine and the inventory has no eager backend for it"]},
    {"name": "check_log_without_delegation_lines",
     "files": CHECK_FILES,
     "log": "nothing about delegation here",
     "fatal": -1,
     "contains": ["the log carries no delegation lines"]},
]
