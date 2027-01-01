// Copyright (c) Eclipse Deeplearning4j
// SPDX-License-Identifier: Apache-2.0
// Strictly typed schema definitions for libnd4j KernelSpec SideLoader JSON v1.

export type KernelDtype =
  | "F32"
  | "FLOAT"
  | "FLOAT32"
  | "F64"
  | "DOUBLE"
  | "FLOAT64"
  | "F16"
  | "HALF"
  | "FLOAT16"
  | "BF16"
  | "BFLOAT16"
  | "F8"
  | "FLOAT8"
  | "F8_E5M2"
  | "FLOAT8_E5M2"
  | "I8"
  | "INT8"
  | "BYTE"
  | "U8"
  | "UINT8"
  | "UBYTE"
  | "I16"
  | "INT16"
  | "SHORT"
  | "U16"
  | "UINT16"
  | "I32"
  | "INT32"
  | "INT"
  | "U32"
  | "UINT32"
  | "I64"
  | "INT64"
  | "LONG"
  | "U64"
  | "UINT64"
  | "BOOL"
  | "BOOLEAN";

export type KernelCategory =
  | "UNARY_ELEMENTWISE"
  | "BINARY_ELEMENTWISE"
  | "TERNARY_ELEMENTWISE"
  | "SHAPE_MAPPED_ELEMENTWISE"
  | "COMPARISON"
  | "LOGICAL"
  | "CAST"
  | "REDUCTION"
  | "INDEX_REDUCTION"
  | "SCAN"
  | "NORMALIZATION"
  | "MATMUL"
  | "CONVOLUTION"
  | "FUSED_ATTENTION"
  | "ROPE"
  | "FUSED_LLM"
  | "QUANTIZED"
  | "LAYOUT"
  | "INDEXING"
  | "RANDOM"
  | "CONSTANT_GEN"
  | "RESIZE"
  | "POOLING"
  | "SORT_TOP_K"
  | "SIGNAL"
  | "LINEAR_ALGEBRA";

export type ShapeRule =
  | "SAME_AS_INPUT0"
  | "BROADCAST_INPUTS"
  | "REDUCE"
  | "ROW_GRAPH_PROPAGATE"
  | "LAST_AXIS_HALVES"
  | "LOSS_REDUCTION"
  | "MULTI_OUTPUT_LIKE_INPUTS"
  | "MATMUL"
  | "LAST_AXIS_SCALE";

export type OverrideMode = boolean | "math" | "full";

export type ExprOpName =
  | "NEG"
  | "ABS"
  | "EXP"
  | "EXPM1"
  | "LOG"
  | "LOG1P"
  | "LOG2"
  | "LOG10"
  | "SQRT"
  | "SQRT_SEED"
  | "TANH"
  | "SIN"
  | "COS"
  | "TAN"
  | "SINH"
  | "COSH"
  | "ASIN"
  | "ACOS"
  | "ATAN"
  | "ASINH"
  | "ACOSH"
  | "ATANH"
  | "FLOOR"
  | "CEIL"
  | "ROUND"
  | "RINT"
  | "TRUNC"
  | "ERF"
  | "ERFC"
  | "LGAMMA"
  | "DIGAMMA"
  | "POLYGAMMA"
  | "IGAMMA"
  | "IGAMMAC"
  | "NOT"
  | "BIT_NOT"
  | "TRUTH"
  | "STORAGE_ROUND"
  | "FAST_EXP"
  | "FAST_EXP_APPROX"
  | "EXP_SCALED"
  | "HIGH_WORD_64"
  | "WORDS_TO_64"
  | "ADD"
  | "SUB"
  | "MUL"
  | "DIV"
  | "POW"
  | "MIN"
  | "MAX"
  | "ATAN2"
  | "FMOD"
  | "REMAINDER"
  | "CMP_LT"
  | "CMP_LE"
  | "CMP_GT"
  | "CMP_GE"
  | "CMP_EQ"
  | "CMP_NE"
  | "AND"
  | "OR"
  | "BIT_AND"
  | "BIT_OR"
  | "BIT_XOR"
  | "SHL"
  | "SHR"
  | "ROTL"
  | "ROTR"
  | "MUL_HI"
  | "FMA"
  | "SELECT"
  | "CONVERT"
  | "BITCAST"
  | "INPUT_LAST_AXIS_AT"
  | "INPUT_GATHER"
  | "BOUNDED_LOOP"
  | "LOOP_RESULT";

export type ExprNodeJson = Record<string, unknown>;

export interface ExprGraphJson {
  let?: Record<string, ExprNodeJson>;
  root?: ExprNodeJson;
  extraOutputs?: ExprNodeJson[];
  [key: string]: unknown;
}

export interface ScalarSpecJson {
  name: string;
  tArgIndex: number;
  default: number;
  required: boolean;
}

export interface ReductionJson {
  init: ExprGraphJson;
  combine: ExprGraphJson;
  finalize?: ExprGraphJson;
  identity?: string;
  reduceBlock?: string;
}

export interface ScanArgsJson {
  monoid: "ADD" | "MUL" | "MAX" | "MIN" | string;
  dataOperandIndex: number;
  negateReverse: boolean;
}

export interface NormPassJson {
  monoid: "SUM" | "MAX" | "MIN" | string;
  map?: ExprGraphJson;
  finalize?: ExprGraphJson;
}

export interface NormProgramJson {
  streams: number;
  passes: NormPassJson[];
  epilogue: ExprGraphJson;
  prologue?: ExprGraphJson;
}

export interface NormAuthoredJson {
  dataInput: number;
  numParams: number;
  axisIArg: number;
  readsEpsilon: boolean;
  epsilonDefault: number;
  program: NormProgramJson;
}

export interface LossReductionAuthoredJson {
  outputCount: number;
  element: ExprGraphJson;
  dElementDPred?: ExprGraphJson;
  dElementDLabels?: ExprGraphJson;
}

export interface RowGraphRefJson {
  input?: number;
  node?: number;
  output?: number;
}

export interface RowGraphTArgJson {
  parentTArg?: number;
  default?: number;
  const?: number;
}

export interface RowGraphNodeJson {
  row: string;
  operands: RowGraphRefJson[];
  result: RowGraphRefJson;
  iArgs?: number[];
  tArgs?: (number | RowGraphTArgJson)[];
  bArgs?: boolean[];
}

export interface RowGraphJson {
  rank: number;
  realInputs: number;
  realOutputs: number;
  nodes: RowGraphNodeJson[];
}

export interface KernelOpSpec {
  name: string;
  category: KernelCategory | string;
  numInputs: number;
  numOutputs?: number;
  dtypes: (KernelDtype | string)[];
  scalars?: ScalarSpecJson[];
  iArgDefaults?: number[];
  shapeRule?: ShapeRule | string;
  override?: OverrideMode;
  body?: ExprGraphJson;
  reduction?: ReductionJson;
  scanArgs?: ScanArgsJson;
  lastAxisHalves?: ExprGraphJson;
  positionBias?: ExprGraphJson;
  normAuthored?: NormAuthoredJson;
  lossReductionAuthored?: LossReductionAuthoredJson;
  composite?: RowGraphJson;
  matmulExpansion?: string;
  matmulEpilogue?: ExprGraphJson;
  matmulArgs?: Record<string, unknown>;
  convolutionExpansion?: string;
  convolutionSpatialRank?: number;
  convolutionCausal?: boolean;
  convolutionEpilogue?: ExprGraphJson;
  rotaryArgs?: Record<string, unknown>;
  rotationPrograms?: { element: ExprGraphJson; angle: ExprGraphJson };
  attentionArgs?: Record<string, unknown>;
  layout?: Record<string, unknown>;
  constantGen?: Record<string, unknown>;
  resize?: Record<string, unknown>;
  lastAxisScaleNum?: number;
  lastAxisScaleDen?: number;
  lastAxisOffset?: number;
  alignments?: string[];
  integerOverflow?: string;
  usesOffsetRead?: boolean;
  /** Internal non-serialized reference function for JS golden test generation. */
  _jsFn?: (...args: unknown[]) => unknown;
  /** Internal metadata for automatic golden test generation. */
  _meta?: Record<string, unknown>;
}

export type JsonScalarValue = number | boolean | "NaN" | "Infinity" | "-Infinity";

export interface TensorJson {
  shape: number[];
  dtype: string;
  data: JsonScalarValue[];
}

export interface GoldenTestCase {
  op: string;
  name: string;
  dtype: string;
  inputs: TensorJson[];
  tArgs: number[];
  iArgs: number[];
  bArgs: boolean[];
  expectedOutputs: TensorJson[];
  atol: number;
  rtol: number;
  checkLayouts: boolean;
  checkSameDiff: boolean;
}

export interface KernelTuningMatchJson {
  backend?: string;
  device?: string;
  vendorId?: string;
  deviceId?: string;
  computeCap?: string;
  minSubgroupSize?: number;
  maxSubgroupSize?: number;
  op?: string;
  category?: KernelCategory | string;
  dtype?: KernelDtype | string | (KernelDtype | string)[];
  quantFormat?: string;
  shape?: {
    numel?: [number | null, number | null];
    rows?: [number | null, number | null];
    m?: [number | null, number | null];
    cols?: [number | null, number | null];
    k?: [number | null, number | null];
  };
}

export interface KernelTuningRuleJson {
  id: string;
  priority?: number;
  match?: KernelTuningMatchJson;
  lane?: string;
  lanes?: string[];
  schedule?: {
    preferredWorkgroupSize?: number;
    maxWorkgroupSize?: number;
    positionsPerProgram?: number;
    minTileAxis?: number;
    reduceThreads?: number;
    reduceMaxBlocks?: number;
    scanThreads?: number;
    scanSharedBytesBudget?: number;
  };
  cuda?: {
    blockSize?: number;
    positionsPerProgram?: number;
    tileM?: number;
    tileN?: number;
    tileK?: number;
    numWarps?: number;
    numStages?: number;
    splitK?: number;
    launchDims?: { key: string; x?: number; y?: number; z?: number };
  };
  triton?: {
    blockSize?: number;
    positionsPerProgram?: number;
    minTileAxis?: number;
    tileM?: number;
    tileN?: number;
    tileK?: number;
    numWarps?: number;
    numStages?: number;
    splitK?: number;
  };
  vulkan?: {
    preferredWorkgroupSize?: number;
    maxWorkgroupSize?: number;
    maxFusedOps?: number;
    maxFusedExprWeight?: number;
    vecWidth?: 1 | 2 | 4;
    subgroupPerRow?: boolean;
    tiledGemmMinTiles?: number;
    tileM?: number;
    tileN?: number;
    tileK?: number;
    convTileTier?: 0 | 1 | 2 | 3;
    convWPack?: boolean;
  };
  cpu?: {
    reduceThreads?: number;
    reduceMaxBlocks?: number;
    scanThreads?: number;
  };
  policy?: {
    allowGraphCapture?: boolean;
    forceComputePrecision?: "AUTO" | "F32" | "FP32" | string;
    workspaceBudgetBytes?: number;
    workspaceBudgetMB?: number;
  };
  deviceProfileOverride?: string;
}

export interface KernelRewriteNodeJson {
  var: string;
  op?: string;
  ops?: string[];
  inputs: string[];
}

export interface KernelRewriteRuleJson {
  id: string;
  priority?: number;
  match: {
    backend?: string;
    dtypes?: (KernelDtype | string)[];
    nodes: KernelRewriteNodeJson[];
    root: string;
  };
  replace: {
    op: string;
    inputs: string[];
    tArgs?: (number | { fromNode: string; tArg?: number; default?: number })[];
    iArgs?: (number | { fromNode: string; iArg?: number; default?: number })[];
    bArgs?: (boolean | { fromNode: string; bArg?: number; default?: boolean })[];
  };
}

export interface KernelBundleCompatibilityJson {
  backends?: string[];
  minDl4jVersion?: string;
  maxDl4jVersion?: string;
}

export interface KernelBundleJson {
  schemaVersion: number;
  bundleId: string;
  compatibility?: KernelBundleCompatibilityJson;
  ops?: KernelOpSpec[];
  tunings?: KernelTuningRuleJson[];
  policies?: KernelTuningRuleJson[];
  rewrites?: KernelRewriteRuleJson[];
  tests?: GoldenTestCase[];
}
