#!/bin/bash
# SmolDocling DSP Accuracy Validation — compare execution modes for correctness
#
# Validates that different DSP execution modes (SLOT_BY_SLOT, TRITON, OPTIMAL)
# produce identical or near-identical output. Uses the DSP Validation Framework
# with slot output interceptors and per-step token comparison.
#
# ┌─────────────────────────────────────────────────────────────────────┐
# │ VALIDATION TESTS                                                    │
# │                                                                     │
# │  outputAccuracy:    Compare generated tokens across configs         │
# │  perOpSlot:         Interceptor captures during OPTIMAL decode      │
# │  decodeStep:        SLOT_BY_SLOT vs OPTIMAL step-by-step compare    │
# │  tf32Isolation:     Same config with/without TF32                   │
# │                                                                     │
# │  Default: run ALL tests                                             │
# └─────────────────────────────────────────────────────────────────────┘
#
# Usage: ./run-validation.sh [OPTIONS]
#
# Test selection:
#   --test NAME         Run specific test: outputAccuracy, perOpSlot, decodeStep,
#                       tf32Isolation, or ALL (default: ALL)
#
# Configuration:
#   --tokens N          Override max decode tokens per test (default: per-test)
#   --configs LIST      Comma-separated configs for outputAccuracy
#                       (e.g., SLOT_BY_SLOT,OPTIMAL — default: all available)
#   --tolerance NAME    Tolerance preset: standard, strict, tf32 (default: standard)
#   --match-rate N      Minimum token match rate percent (default: 90)
#   --verbose           Enable per-step token logging
#
# Optimizer options:
#   --fp16              Enable FP16 weight pre-casting (DEFAULT: ON)
#   --no-fp16           Disable FP16 pre-casting
#   --no-optimizer      Disable the GraphOptimizer entirely
#
# Debug:
#   --debug             Enable DSP diagnostics and verbose tracing
#
# Examples:
#   ./run-validation.sh                               # Run all validation tests
#   ./run-validation.sh --test outputAccuracy          # Only output accuracy tests
#   ./run-validation.sh --tokens 20 --verbose          # 20 tokens with per-step log
#   ./run-validation.sh --configs OPTIMAL              # Only test OPTIMAL config
#   ./run-validation.sh --tolerance strict             # Strict tolerance thresholds
#   ./run-validation.sh --test tf32Isolation --tokens 10  # TF32 test, 10 tokens
#   ./run-validation.sh --test decodeStep --match-rate 95 # 95% match required
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

MVN="/home/agibsonccc/dev-apps/mvn/bin/mvn"
TEST_CLASS="TestDspValidation"
LOG_FILE="$SCRIPT_DIR/validation-output.log"
SUREFIRE_OUT="$SCRIPT_DIR/target/surefire-reports/org.eclipse.deeplearning4j.llm.generation.${TEST_CLASS}-output.txt"

# Defaults
TEST_NAME="ALL"
MAX_TOKENS=""
CONFIGS=""
TOLERANCE="standard"
MATCH_RATE=""
VERBOSE=false
DEBUG_MODE=false
FP16=true
NO_OPTIMIZER=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --test)
            TEST_NAME="$2"
            shift 2
            ;;
        --tokens)
            MAX_TOKENS="$2"
            shift 2
            ;;
        --configs)
            CONFIGS="$2"
            shift 2
            ;;
        --tolerance)
            TOLERANCE="$2"
            shift 2
            ;;
        --match-rate)
            MATCH_RATE="$2"
            shift 2
            ;;
        --verbose)
            VERBOSE=true
            shift
            ;;
        --debug)
            DEBUG_MODE=true
            shift
            ;;
        --fp16)
            FP16=true
            shift
            ;;
        --no-fp16)
            FP16=false
            shift
            ;;
        --no-optimizer)
            NO_OPTIMIZER=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: ./run-validation.sh [--test NAME] [--tokens N] [--configs LIST]"
            echo "       [--tolerance NAME] [--match-rate N] [--verbose] [--debug]"
            echo "       [--fp16] [--no-fp16] [--no-optimizer]"
            exit 1
            ;;
    esac
done

# Map test name to JUnit test method(s)
case "$TEST_NAME" in
    ALL|all)
        TEST_SELECTOR="${TEST_CLASS}"
        ;;
    outputAccuracy|output)
        TEST_SELECTOR="${TEST_CLASS}#testOutputAccuracy"
        ;;
    perOpSlot|perop)
        TEST_SELECTOR="${TEST_CLASS}#testPerOpSlotValidation"
        ;;
    decodeStep|decode)
        TEST_SELECTOR="${TEST_CLASS}#testDecodeStepValidation"
        ;;
    tf32Isolation|tf32)
        TEST_SELECTOR="${TEST_CLASS}#testTf32ImpactIsolation"
        ;;
    *)
        echo "Unknown test: $TEST_NAME"
        echo "Available: ALL, outputAccuracy, perOpSlot, decodeStep, tf32Isolation"
        exit 1
        ;;
esac

echo "═══════════════════════════════════════════════════════════"
echo "  SmolDocling DSP Accuracy Validation"
echo "  Test:      $TEST_NAME"
[ -n "$MAX_TOKENS" ] && echo "  Tokens:    $MAX_TOKENS"
[ -n "$CONFIGS" ]    && echo "  Configs:   $CONFIGS"
echo "  Tolerance: $TOLERANCE"
[ -n "$MATCH_RATE" ] && echo "  Match rate: ${MATCH_RATE}%"
$VERBOSE              && echo "  Verbose:   ON"
$DEBUG_MODE           && echo "  Debug:     ON"
$NO_OPTIMIZER         && echo "  Optimizer: DISABLED"
echo "═══════════════════════════════════════════════════════════"
echo ""

# Build Maven args
EXTRA_ARGS=""

# Validation properties
[ -n "$MAX_TOKENS" ] && EXTRA_ARGS="$EXTRA_ARGS -Dvlm.validation.tokens=$MAX_TOKENS"
[ -n "$CONFIGS" ]    && EXTRA_ARGS="$EXTRA_ARGS -Dvlm.validation.configs=$CONFIGS"
[ -n "$MATCH_RATE" ] && EXTRA_ARGS="$EXTRA_ARGS -Dvlm.validation.matchRate=$MATCH_RATE"
EXTRA_ARGS="$EXTRA_ARGS -Dvlm.validation.tolerance=$TOLERANCE"
$VERBOSE && EXTRA_ARGS="$EXTRA_ARGS -Dvlm.validation.verbose=true"

# Optimizer flags
if $NO_OPTIMIZER; then
    EXTRA_ARGS="$EXTRA_ARGS -Dnd4j.optimizer.enabled=false"
fi
if ! $FP16; then
    EXTRA_ARGS="$EXTRA_ARGS -Dnd4j.optimizer.fp16=false"
fi

# Debug mode
if $DEBUG_MODE; then
    EXTRA_ARGS="$EXTRA_ARGS -Dnd4j.dsp.diagnostics=ALL"
    EXTRA_ARGS="$EXTRA_ARGS -Dnd4j.dsp.native.dumpOutputs=true"
fi

RUN_START=$(date +%s)
set +e
$MVN test \
  -Dtest="$TEST_SELECTOR" \
  -Dlibnd4j.triton=ON \
  -Dbackend.artifactId=nd4j-cuda-12.9 \
  $EXTRA_ARGS \
  2>&1 | tee "$LOG_FILE"

BUILD_RESULT=${PIPESTATUS[0]}
set -e

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  VALIDATION RESULTS"
echo "═══════════════════════════════════════════════════════════"

if [ $BUILD_RESULT -ne 0 ]; then
    echo "  STATUS: FAILED (exit code $BUILD_RESULT)"
    echo ""
    # First failure lines from this run's tee log — the earliest error is the root.
    # The full output stays in $LOG_FILE.
    echo "  First failure lines (full output: $LOG_FILE):"
    grep -m 40 -E "FAILED|ERROR|Exception|assert|Token match rate" "$LOG_FILE"
    exit 1
fi

# Maven's aggregate "Tests run:" line is the authority on whether the -Dtest
# selector matched anything. Surefire reports BUILD SUCCESS for a selector that
# matches the class but none of its methods, so a zero count must fail here.
MAVEN_TESTS_RUN=$(awk '/^\[[A-Z]+\] Tests run: [0-9]+, Failures: [0-9]+, Errors: [0-9]+, Skipped: [0-9]+ *$/ { n = $4 + 0 } END { print n + 0 }' "$LOG_FILE")
if [ "$MAVEN_TESTS_RUN" -eq 0 ]; then
    echo "  STATUS: FAILED (Maven ran 0 tests — -Dtest=$TEST_SELECTOR matched nothing)"
    exit 1
fi

# The surefire report is only evidence for this run if it was written after
# RUN_START; a report left by an earlier invocation must never be summarized.
if [ -f "$SUREFIRE_OUT" ] && [ "$(stat -c %Y "$SUREFIRE_OUT")" -ge "$RUN_START" ] \
        && [ -s "$SUREFIRE_OUT" ]; then
    set +e
    python3 - "$SUREFIRE_OUT" "${MATCH_RATE:-90}" <<'PYEOF'
import sys, re

with open(sys.argv[1]) as f:
    lines = f.read().split('\n')
min_rate = float(sys.argv[2])

print("  ─────────────────────────────────")

# Extract token match rates
match_results = []
for l in lines:
    m = re.search(r'\[(\w+)\] Token match rate: (\d+)/(\d+) \(([\d.]+)%\)', l)
    if m:
        config = m.group(1)
        matched = int(m.group(2))
        total = int(m.group(3))
        pct = float(m.group(4))
        match_results.append((config, matched, total, pct))
        status = "PASS" if pct >= min_rate else "FAIL"
        print(f"  [{status}] {config}: {matched}/{total} tokens matched ({pct:.1f}%)")

    # Also catch non-prefixed match rates (decodeStep, tf32)
    m2 = re.search(r'Token match rate: (\d+)/(\d+) \(([\d.]+)%\)', l)
    if m2 and not re.search(r'\[\w+\]', l):
        matched = int(m2.group(1))
        total = int(m2.group(2))
        pct = float(m2.group(3))
        match_results.append(("decode", matched, total, pct))
        status = "PASS" if pct >= min_rate else "FAIL"
        print(f"  [{status}] decode: {matched}/{total} tokens matched ({pct:.1f}%)")

    m3 = re.search(r'TF32 token match rate: (\d+)/(\d+) \(([\d.]+)%\)', l)
    if m3:
        matched = int(m3.group(1))
        total = int(m3.group(2))
        pct = float(m3.group(3))
        match_results.append(("tf32", matched, total, pct))
        print(f"  [INFO] TF32 impact: {matched}/{total} tokens matched ({pct:.1f}%)")

# Interceptor capture info
for l in lines:
    m = re.search(r'Interceptor captured (\d+) variables across (\d+) steps', l)
    if m:
        print(f"  [INFO] Interceptor: {m.group(1)} variables, {m.group(2)} steps")

# Show captured variable shapes if verbose
captured = [l for l in lines if "Captured '" in l]
if captured:
    print(f"  [INFO] Captured variables: {len(captured)}")
    for c in captured[:5]:
        m = re.search(r"Captured '(.+?)': shape=(.+?) dtype=(.+)", c)
        if m:
            print(f"    {m.group(1)}: {m.group(2)} ({m.group(3)})")
    if len(captured) > 5:
        print(f"    ... and {len(captured) - 5} more")

# Reference/test text comparison
ref_texts = []
test_texts = []
for l in lines:
    m = re.search(r'Reference text: (.+)', l)
    if m: ref_texts.append(m.group(1))
    m = re.search(r'Test text:\s+(.+)', l)
    if m: test_texts.append(m.group(1))

if ref_texts:
    print("")
    print(f"  Reference text: {ref_texts[0][:80]}")
    if test_texts:
        print(f"  Test text:      {test_texts[0][:80]}")

# Overall status
print("")
if not match_results:
    print("  OVERALL: FAIL — no token comparison results in this run's report")
    sys.exit(1)
failing = [(c, p) for c, _, _, p in match_results if p < min_rate]
if not failing:
    print(f"  OVERALL: PASS — all configs match >={min_rate:g}%")
    sys.exit(0)
print(f"  OVERALL: FAIL — {len(failing)} config(s) below {min_rate:g}% match rate")
for c, p in failing:
    print(f"    {c}: {p:.1f}%")
sys.exit(1)

PYEOF
    SUMMARY_RESULT=$?
    set -e
    if [ $SUMMARY_RESULT -ne 0 ]; then
        echo "═══════════════════════════════════════════════════════════"
        exit $SUMMARY_RESULT
    fi
else
    echo "  STATUS: FAILED — no surefire report written by this run at: $SUREFIRE_OUT"
    echo "  Match-rate lines from this run's log:"
    grep -E "Token match rate|Interceptor captured" "$LOG_FILE"
    exit 1
fi

echo "═══════════════════════════════════════════════════════════"

if $DEBUG_MODE; then
    echo ""
    echo "  Debug files:"
    echo "    Validation log:  $LOG_FILE"
    echo "    Surefire report: $SUREFIRE_OUT"
fi
