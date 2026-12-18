#!/usr/bin/env bash
# Build sdx-llm-ios.xcframework (SdxLlm.framework: iphoneos arm64 + iphonesimulator arm64)
# using stock Oracle GraalVM 21 Native Image on Apple Silicon macOS (zero Gluon),
# statically embedding the iOS libnd4j + MLX/Metal + Rust tokenizers + JavaCPP JNI bridges
# so the framework is self-contained and coexists with other GraalVM frameworks
# (KompileHarness, KompileReasoning) with zero graal_* / JNI_OnLoad_java symbol collisions.
set -euo pipefail

fail() { echo "ERROR: $*" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
DL4J_ROOT="$(cd "$MODULE_DIR/../.." && pwd)"
GRAALVM_HOME="${GRAALVM_HOME:-${JAVA_HOME:-}}"
JAVA17_HOME="${JAVA17_HOME:-$GRAALVM_HOME}"
MAVEN_BIN="${MAVEN_BIN:-mvn}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 3)}"
MIN_IOS="${MIN_IOS:-16.0}"
SHORT_VERSION="${SHORT_VERSION:-1.0.0}"
WORK_DIR="$MODULE_DIR/target/ios-aot-work"
OUTPUT_DIR="$MODULE_DIR/target/ios-aot"
if [[ -n "${SDX_IOS_NATIVE_IMAGE_MAX_HEAP:-}" ]]; then
    NATIVE_IMAGE_MAX_HEAP="$SDX_IOS_NATIVE_IMAGE_MAX_HEAP"
else
    # Cap Native Image heap to ~75% of physical RAM (e.g. 5g on 7 GB macos-15 runners)
    # to avoid macOS swap thrashing during GraalVM analysis/GC.
    PHYS_MB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 8589934592) / 1048576 ))
    HEAP_MB=$(( PHYS_MB * 3 / 4 ))
    (( HEAP_MB < 3072 )) && HEAP_MB=3072
    (( HEAP_MB > 10240 )) && HEAP_MB=10240
    NATIVE_IMAGE_MAX_HEAP="${HEAP_MB}m"
fi
IPHONEOS_LIBS_DIR=""
IPHONESIM_LIBS_DIR=""
IPHONEOS_METALLIB=""
TOKENIZER_INCLUDE_DIR="$DL4J_ROOT/nd4j/nd4j-tokenizers/libtokenizers/include"
LIBND4J_INCLUDE_DIR="$DL4J_ROOT/libnd4j/include"
JAVACPP_JAR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --graalvm-home) GRAALVM_HOME="${2:?}"; shift 2 ;;
        --java17-home) JAVA17_HOME="${2:?}"; shift 2 ;;
        --maven) MAVEN_BIN="${2:?}"; shift 2 ;;
        --jobs) JOBS="${2:?}"; shift 2 ;;
        --min-ios) MIN_IOS="${2:?}"; shift 2 ;;
        --short-version) SHORT_VERSION="${2:?}"; shift 2 ;;
        --work-dir) WORK_DIR="${2:?}"; shift 2 ;;
        --output-dir) OUTPUT_DIR="${2:?}"; shift 2 ;;
        --iphoneos-libs-dir) IPHONEOS_LIBS_DIR="${2:?}"; shift 2 ;;
        --iphonesimulator-libs-dir) IPHONESIM_LIBS_DIR="${2:?}"; shift 2 ;;
        --iphoneos-metallib) IPHONEOS_METALLIB="${2:?}"; shift 2 ;;
        --javacpp-jar) JAVACPP_JAR="${2:?}"; shift 2 ;;
        *) fail "Unknown argument: $1" ;;
    esac
done

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || \
    fail "build-ios-xcframework.sh requires Apple Silicon macOS (arm64)"
[[ -x "$GRAALVM_HOME/bin/native-image" ]] || fail "native-image not found in $GRAALVM_HOME"
[[ -s "$MODULE_DIR/include/sdx_llm_c.h" ]] || fail "Missing sdx_llm_c.h"
[[ -s "$SCRIPT_DIR/sdx_ios_exports.txt" ]] || fail "Missing sdx_ios_exports.txt"
[[ -s "$SCRIPT_DIR/ios_compat.m" ]] || fail "Missing ios_compat.m"

mkdir -p "$WORK_DIR" "$OUTPUT_DIR"

# 1. Compile sdx-aot and build its runtime classpath (platform-independent Java jars only)
CP_FILE="$WORK_DIR/sdx-runtime.cp"
"$MAVEN_BIN" -B -ntp -q -DskipTests -f "$MODULE_DIR/pom.xml" \
    compile dependency:build-classpath \
    -DincludeScope=runtime \
    -DexcludeScope=provided \
    -Dmdep.includeScope=runtime \
    -Dmdep.excludeScope=provided \
    -Dmdep.outputFile="$CP_FILE"
[[ -s "$CP_FILE" ]] || fail "Failed to generate sdx-aot runtime classpath"

RAW_CP="$(<"$CP_FILE")"
FILTERED_CP=""
IFS=':' read -r -a CP_ENTRIES <<< "$RAW_CP"
for entry in "${CP_ENTRIES[@]}"; do
    [[ -n "$entry" ]] || continue
    base="$(basename "$entry")"
    case "$entry" in
        */org/graalvm/*) continue ;;
    esac
    # Strip host-only native classifier jars (linux/windows/macosx/android) and MKL
    if [[ "$base" =~ -(linux|windows|macosx|android)-[A-Za-z0-9_.-]+[.]jar$ ]]; then
        continue
    fi
    if [[ "$base" =~ ^mkl- ]]; then
        continue
    fi
    if [[ -z "$JAVACPP_JAR" && "$base" =~ ^javacpp-[0-9].*[.]jar$ ]]; then
        JAVACPP_JAR="$entry"
    fi
    if [[ -z "$FILTERED_CP" ]]; then
        FILTERED_CP="$entry"
    else
        FILTERED_CP="$FILTERED_CP:$entry"
    fi
done

STAGE_CLASSES="$WORK_DIR/stage-classes"
rm -rf "$STAGE_CLASSES"
mkdir -p "$STAGE_CLASSES"
cp -R "$MODULE_DIR/target/classes/." "$STAGE_CLASSES/"

SDX_CP="$STAGE_CLASSES:$FILTERED_CP"
EFFECTIVE_CP_FILE="$WORK_DIR/sdx-effective.cp"
printf '%s\n' "$SDX_CP" > "$EFFECTIVE_CP_FILE"

# 2. Generate JavaCPP reflection + JNI + runtime-init metadata for ios-arm64
REACHABILITY_GEN="$MODULE_DIR/src/main/android/JavaCppNativeImageReachability.java"
REACH_DIR="$STAGE_CLASSES/META-INF/native-image/org.eclipse.deeplearning4j/sdx-aot-javacpp"
mkdir -p "$REACH_DIR"
"$JAVA17_HOME/bin/java" \
    -Dorg.bytedeco.javacpp.platform=ios-arm64 \
    "$REACHABILITY_GEN" \
    "$EFFECTIVE_CP_FILE" \
    "$REACH_DIR/reflect-config.json" \
    "$REACH_DIR/jni-config.json" \
    "$REACH_DIR/native-image.properties" \
    "$WORK_DIR/javacpp-reachability-ios.txt"

# 3. Bake ClassGraph scan resource for native-image runtime (SdxNativeLibs loads sdx-classgraph-scan.json)
"$JAVA17_HOME/bin/java" \
    -cp "$SDX_CP" \
    org.eclipse.deeplearning4j.sdx.aot.SdxClassGraphScanBaker \
    "$STAGE_CLASSES/sdx-classgraph-scan.json"
[[ -s "$STAGE_CLASSES/sdx-classgraph-scan.json" ]] || fail "SdxClassGraphScanBaker produced empty scan"

# 4. Generate JavaCPP C++ JNI bridge sources (jnijavacpp, jnisdx, jnitokenizers, jnind4jcpu)
BRIDGE_DIR="$WORK_DIR/javacpp-bridges"
rm -rf "$BRIDGE_DIR"
mkdir -p "$BRIDGE_DIR"
if [[ -n "$IPHONEOS_LIBS_DIR" || -n "$IPHONESIM_LIBS_DIR" ]]; then
    [[ -s "$JAVACPP_JAR" ]] || fail "javacpp jar not found on classpath (pass --javacpp-jar)"
    echo "Generating JavaCPP JNI bridge sources via $JAVACPP_JAR ..."
    "$JAVA17_HOME/bin/java" -cp "$JAVACPP_JAR" org.bytedeco.javacpp.tools.Builder \
        -classpath "$SDX_CP" \
        -properties ios-arm64 \
        -d "$BRIDGE_DIR" \
        -nocompile \
        org.nd4j.dsp.runtime.bindings.SdxNative \
        org.eclipse.deeplearning4j.tokenizers.bindings.TokenizersNative \
        org.nd4j.linalg.cpu.nativecpu.bindings.Nd4jCpu
    ls -la "$BRIDGE_DIR"
fi

# 4.5. Fail-fast: compile JavaCPP JNI bridges (.mm/.cpp) for each iOS slice BEFORE
# running the long GraalVM native-image compile so header/flag issues surface immediately.
compile_slice_bridges() {
    local sdk_name="$1"
    local min_flag="$2"
    local slice_libs_dir="$3"
    local out_dir="$WORK_DIR/jni-objs/$sdk_name"
    rm -rf "$out_dir"
    mkdir -p "$out_dir"
    [[ -n "$slice_libs_dir" && -d "$slice_libs_dir" ]] || return 0

    local sdk_path
    sdk_path="$(xcrun --sdk "$sdk_name" --show-sdk-path)"
    local jni_inc="$GRAALVM_HOME/include"
    local jni_darwin_inc="$GRAALVM_HOME/include/darwin"
    local nd4j_gen_inc="$slice_libs_dir/include"
    local extra_inc=()
    [[ -d "$nd4j_gen_inc" ]] && extra_inc+=(-I"$nd4j_gen_inc")

    local compiled=0
    shopt -s nullglob
    for src in "$BRIDGE_DIR"/*.cpp "$BRIDGE_DIR"/*.mm; do
        local src_file src_base obj_out
        src_file="$(basename "$src")"
        src_base="${src_file%.*}"
        obj_out="$out_dir/${src_base}.o"
        echo "Compiling JavaCPP JNI bridge (${sdk_name}): ${src_file} ..."
        xcrun --sdk "$sdk_name" clang++ \
            -arch arm64 \
            -isysroot "$sdk_path" \
            "$min_flag" \
            -std=c++17 -O2 -fPIC -Wno-everything \
            -DIOS=1 -DSD_IOS_BUILD=1 -DJNI_STATIC=1 \
            -DJNI_OnLoad="JNI_OnLoad_${src_base}_entry" \
            -DJNI_OnUnload="JNI_OnUnload_${src_base}_entry" \
            -I"$jni_inc" -I"$jni_darwin_inc" \
            -I"$LIBND4J_INCLUDE_DIR" \
            -I"$LIBND4J_INCLUDE_DIR/ops" \
            -I"$LIBND4J_INCLUDE_DIR/helpers" \
            -I"$TOKENIZER_INCLUDE_DIR" \
            ${extra_inc[@]+"${extra_inc[@]}"} \
            -c "$src" \
            -o "$obj_out"
        compiled=$((compiled + 1))
    done
    shopt -u nullglob
    [[ "$compiled" -ge 1 ]] || fail "No JavaCPP bridge sources (.cpp/.mm) found in $BRIDGE_DIR"
    echo "Compiled ${compiled} JavaCPP JNI bridge objects for ${sdk_name}."

    # Ensure prebuilt libtokenizers_wrapper.a (e.g. reused from an earlier slice artifact)
    # includes TokenizerWrapper symbols from tokenizer_wrapper.cpp before native-image runs.
    local tok_wrapper_a="$slice_libs_dir/libtokenizers_wrapper.a"
    local tok_wrapper_src="$DL4J_ROOT/nd4j/nd4j-tokenizers/libtokenizers/src/tokenizer_wrapper.cpp"
    if [[ -s "$tok_wrapper_a" && -s "$tok_wrapper_src" ]]; then
        if ! xcrun nm -gUj "$tok_wrapper_a" 2>/dev/null | grep -q 'TokenizerWrapper'; then
            echo "Patching ${tok_wrapper_a} (${sdk_name}) with tokenizer_wrapper.o ..."
            local tok_obj="$out_dir/tokenizer_wrapper.o"
            xcrun --sdk "$sdk_name" clang++ \
                -arch arm64 \
                -isysroot "$sdk_path" \
                "$min_flag" \
                -std=c++17 -O2 -fPIC -DTOKENIZERS_EXPORTS \
                -I"$TOKENIZER_INCLUDE_DIR" \
                -c "$tok_wrapper_src" \
                -o "$tok_obj"
            xcrun libtool -static -no_warning_for_no_symbols \
                -o "${tok_wrapper_a}.patched" \
                "$tok_wrapper_a" \
                "$tok_obj"
            mv -f "${tok_wrapper_a}.patched" "$tok_wrapper_a"
        fi
    fi
}

compile_slice_bridges "iphoneos" "-miphoneos-version-min=${MIN_IOS}" "$IPHONEOS_LIBS_DIR"
compile_slice_bridges "iphonesimulator" "-mios-simulator-version-min=${MIN_IOS}" "$IPHONESIM_LIBS_DIR"

# 5. Compile stock Oracle GraalVM 21 darwin-aarch64 relocatable object
GENERATED_DIR="$WORK_DIR/generated"
IMAGE_TMP="$WORK_DIR/native-image-tmp"
rm -rf "$GENERATED_DIR" "$IMAGE_TMP"
mkdir -p "$GENERATED_DIR" "$IMAGE_TMP"

echo "Running GraalVM native-image (max heap: $NATIVE_IMAGE_MAX_HEAP, jobs: $JOBS, -Ob) ..."
"$GRAALVM_HOME/bin/native-image" \
    -J-Xmx"$NATIVE_IMAGE_MAX_HEAP" \
    -J-XX:+UseParallelGC \
    -J-XX:ActiveProcessorCount="$JOBS" \
    -Ob \
    --shared --no-fallback \
    -Dorg.bytedeco.javacpp.platform=ios-arm64 \
    -Dorg.nd4j.native.symbolResolution=process \
    -H:+UnlockExperimentalVMOptions \
    -H:NumberOfThreads="$JOBS" \
    -H:Name="$GENERATED_DIR/libsdx_llm_ios" \
    -H:+JNI \
    -H:+AddAllCharsets \
    -H:+ReportExceptionStackTraces \
    -H:+RemoveSaturatedTypeFlows \
    -H:+ExitAfterRelocatableImageWrite \
    -H:IncludeResources='sdx-classgraph-scan\.json' \
    -H:TempDirectory="$IMAGE_TMP" \
    -H:-SpawnIsolates \
    -H:-UnlockExperimentalVMOptions \
    -cp "$SDX_CP"

shopt -s nullglob
SDX_OBJECTS=("$IMAGE_TMP"/SVM-*/libsdx_llm_ios.o)
shopt -u nullglob
[[ ${#SDX_OBJECTS[@]} -eq 1 ]] || \
    fail "Expected 1 GraalVM relocatable object under $IMAGE_TMP/SVM-*, found ${#SDX_OBJECTS[@]}"
OBJECT_FILE="${SDX_OBJECTS[0]}"
echo "Built GraalVM relocatable object: $OBJECT_FILE ($(du -h "$OBJECT_FILE" | awk '{print $1}'))"

# 6. Discover GraalVM 21 darwin-aarch64 SVM + JDK static archives
SVM_CLIB_DIR="$GRAALVM_HOME/lib/svm/clibraries/darwin-aarch64"
[[ -d "$SVM_CLIB_DIR" ]] || fail "Missing GraalVM darwin-aarch64 clibraries: $SVM_CLIB_DIR"

JDK_STATIC_DIR=""
for candidate in \
    "$GRAALVM_HOME/lib/static/darwin-aarch64" \
    "$GRAALVM_HOME/lib/static" \
    "$GRAALVM_HOME/lib"; do
    if [[ -s "$candidate/libjava.a" ]]; then
        JDK_STATIC_DIR="$candidate"
        break
    fi
done
[[ -n "$JDK_STATIC_DIR" ]] || fail "Could not locate GraalVM static JDK archives (libjava.a) under $GRAALVM_HOME/lib"

SOURCE_ARCHIVES=()
for archive in "$SVM_CLIB_DIR"/*.a; do
    [[ -s "$archive" ]] || continue
    SOURCE_ARCHIVES+=("$archive")
done
for name in libjava.a libnet.a libnio.a libzip.a libprefs.a libextnet.a libfdlibm.a libverify.a; do
    if [[ -s "$JDK_STATIC_DIR/$name" ]]; then
        SOURCE_ARCHIVES+=("$JDK_STATIC_DIR/$name")
    fi
done
[[ ${#SOURCE_ARCHIVES[@]} -ge 6 ]] || fail "Too few GraalVM darwin-aarch64 static archives (${#SOURCE_ARCHIVES[@]})"

retarget_object() {
    local src_obj="$1"
    local dst_obj="$2"
    local vtool_platform="$3"
    local sdk_ver="$4"
    if python3 - "$src_obj" "$dst_obj" "$vtool_platform" "$MIN_IOS" "$sdk_ver" <<'PY'
import shutil, struct, sys

src, dst, plat_name, min_os, sdk_ver = sys.argv[1:6]
plat_map = {"ios": 2, "2": 2, "ios-simulator": 7, "iossimulator": 7, "7": 7}
plat = plat_map[plat_name]

def pack_ver(v):
    parts = [int(p) for p in v.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0] << 16) | (parts[1] << 8) | parts[2]

minos_u32 = pack_ver(min_os)
sdk_u32 = pack_ver(sdk_ver)

if src != dst:
    shutil.copyfile(src, dst)

with open(dst, "r+b") as f:
    hdr = f.read(32)
    if len(hdr) < 32:
        sys.exit(2)
    magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, reserved = struct.unpack("<IIIIIIII", hdr)
    if magic != 0xFEEDFACF:
        sys.exit(2)
    offset = 32
    patched = False
    for _ in range(ncmds):
        f.seek(offset)
        lc = f.read(8)
        if len(lc) < 8:
            break
        cmd, cmdsize = struct.unpack("<II", lc)
        if cmd == 0x32 and cmdsize >= 24:  # LC_BUILD_VERSION
            f.seek(offset + 8)
            f.write(struct.pack("<III", plat, minos_u32, sdk_u32))
            patched = True
            break
        offset += cmdsize
    if not patched:
        sys.exit(3)
PY
    then
        return 0
    fi
    xcrun vtool -set-build-version "$vtool_platform" "$MIN_IOS" "$sdk_ver" -replace -output "$dst_obj" "$src_obj"
}

retarget_archive() {
    local src_a="$1"
    local dst_a="$2"
    local vtool_platform="$3"
    local sdk_ver="$4"
    local scratch="$5"
    rm -rf "$scratch"
    mkdir -p "$scratch"
    (
        cd "$scratch"
        xcrun ar x "$src_a"
        rm -f "__.SYMDEF"*
        shopt -s nullglob
        local objs=(*.o)
        shopt -u nullglob
        if [[ ${#objs[@]} -eq 0 ]]; then
            cp "$src_a" "$dst_a"
            exit 0
        fi
        for obj in "${objs[@]}"; do
            retarget_object "$obj" "$obj" "$vtool_platform" "$sdk_ver"
        done
        xcrun libtool -static -no_warning_for_no_symbols -o "$dst_a" "${objs[@]}"
    )
}

build_slice() {
    local sdk_name="$1"           # iphoneos or iphonesimulator
    local vtool_platform="$2"     # 2 (ios) or 7 (iossimulator)
    local min_flag="$3"           # -miphoneos-version-min=... or -mios-simulator-version-min=...
    local plist_platform="$4"     # iPhoneOS or iPhoneSimulator
    local expected_platform="$5"  # IOS or IOSSIMULATOR
    local slice_libs_dir="$6"     # directory with static iOS libs (libnd4jcpu.a, libmlx.a, libtokenizers_*.a)
    local slice_metallib="$7"     # optional mlx.metallib

    local framework_name="SdxLlm"
    local bundle_id="org.eclipse.deeplearning4j.sdx.llm"
    local slice_work="$WORK_DIR/xcframework/$sdk_name"
    local fw_dir="$slice_work/${framework_name}.framework"

    rm -rf "$slice_work"
    mkdir -p "$fw_dir/Headers" "$fw_dir/Modules" "$slice_work/archives" "$slice_work/jni-objs"

    local sdk_path sdk_ver
    sdk_path="$(xcrun --sdk "$sdk_name" --show-sdk-path)"
    sdk_ver="$(xcrun --sdk "$sdk_name" --show-sdk-version)"
    echo "=== Building ${framework_name}.framework slice: ${sdk_name} (SDK ${sdk_ver}, min iOS ${MIN_IOS}) ==="

    local slice_obj="$slice_work/graal_image.o"
    retarget_object "$OBJECT_FILE" "$slice_obj" "$vtool_platform" "$sdk_ver"

    local compat_obj="$slice_work/ios_compat.o"
    xcrun --sdk "$sdk_name" clang \
        -arch arm64 \
        -isysroot "$sdk_path" \
        "$min_flag" \
        -fobjc-arc \
        -fPIC \
        -O2 \
        -Wall -Wextra \
        -c "$SCRIPT_DIR/ios_compat.m" \
        -o "$compat_obj"

    local retargeted_archives=()
    for src_a in "${SOURCE_ARCHIVES[@]}"; do
        local base
        base="$(basename "$src_a")"
        local dst_a="$slice_work/archives/$base"
        retarget_archive "$src_a" "$dst_a" "$vtool_platform" "$sdk_ver" "$slice_work/extract/${base%.a}"
        retargeted_archives+=("$dst_a")
    done

    local extra_objs=()
    local extra_libs=()
    local extra_frameworks=()
    local slice_exports="$slice_work/exports.txt"
    cp "$SCRIPT_DIR/sdx_ios_exports.txt" "$slice_exports"

    if [[ -n "$slice_libs_dir" && -d "$slice_libs_dir" ]]; then
        shopt -s nullglob
        for obj_out in "$WORK_DIR/jni-objs/$sdk_name"/*.o; do
            [[ -s "$obj_out" ]] || continue
            extra_objs+=("$obj_out")
            # Export JavaCPP/ND4J/Tokenizer JNI bridge symbols so GraalVM static JNI
            # (JNI_OnLoad_jni* + Java_org_*) resolves them in-process with zero external dylibs,
            # while keeping all graal_* / JNI_OnLoad_java / JDK internals hidden.
            xcrun nm -gUj "$obj_out" | grep -E '^_(JNI_OnLoad_jni|JNI_OnUnload_jni|Java_org_nd4j_|Java_org_bytedeco_javacpp_|Java_org_eclipse_deeplearning4j_tokenizers_)' >> "$slice_exports" || true
        done
        [[ ${#extra_objs[@]} -ge 1 ]] || fail "No precompiled JNI bridge objects found in $WORK_DIR/jni-objs/$sdk_name"
        for static_lib in "$slice_libs_dir"/*.a; do
            [[ -s "$static_lib" ]] || continue
            extra_libs+=("$static_lib")
        done
        shopt -u nullglob
        extra_frameworks+=(-framework Accelerate)
        if [[ "$sdk_name" == "iphoneos" ]]; then
            extra_frameworks+=(-framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph -framework QuartzCore)
        fi
    fi

    sort -u "$slice_exports" -o "$slice_exports"

    local fw_bin="$fw_dir/$framework_name"
    xcrun --sdk "$sdk_name" clang++ \
        -arch arm64 \
        -isysroot "$sdk_path" \
        "$min_flag" \
        -dynamiclib \
        -install_name "@rpath/${framework_name}.framework/${framework_name}" \
        -Wl,-exported_symbols_list,"$slice_exports" \
        -Wl,-dead_strip \
        -o "$fw_bin" \
        "$slice_obj" \
        "$compat_obj" \
        ${extra_objs[@]+"${extra_objs[@]}"} \
        "${retargeted_archives[@]}" \
        ${extra_libs[@]+"${extra_libs[@]}"} \
        -framework Foundation \
        -framework CoreFoundation \
        -framework CFNetwork \
        -framework Security \
        ${extra_frameworks[@]+"${extra_frameworks[@]}"} \
        -lz -liconv -lm -lc++

    xcrun strip -x "$fw_bin"

    if [[ -n "$slice_metallib" && -s "$slice_metallib" ]]; then
        cp -f "$slice_metallib" "$fw_dir/mlx.metallib"
    fi

    cp "$MODULE_DIR/include/sdx_llm_c.h" "$fw_dir/Headers/sdx_llm_c.h"
    cat > "$fw_dir/Modules/module.modulemap" <<'MAP'
framework module SdxLlm {
    header "sdx_llm_c.h"
    export *
}
MAP
    cat > "$fw_dir/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>${framework_name}</string>
    <key>CFBundleIdentifier</key>
    <string>${bundle_id}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${framework_name}</string>
    <key>CFBundlePackageType</key>
    <string>FMWK</string>
    <key>CFBundleShortVersionString</key>
    <string>${SHORT_VERSION}</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>MinimumOSVersion</key>
    <string>${MIN_IOS}</string>
    <key>CFBundleSupportedPlatforms</key>
    <array>
        <string>${plist_platform}</string>
    </array>
</dict>
</plist>
PLIST

    # Strict fail-closed verification of Mach-O platform, dylib deps, and ABI exports
    local build_info
    build_info="$(xcrun vtool -show-build "$fw_bin")"
    echo "$build_info"
    grep -Eq "platform ${expected_platform}\b" <<< "$build_info" || \
        fail "Expected Mach-O platform ${expected_platform} in $fw_bin"

    local otool_deps
    otool_deps="$(xcrun otool -L "$fw_bin")"
    echo "$otool_deps"
    if grep -Eq 'Cocoa|AppKit|JavaRuntimeSupport|CoreServices|ApplicationServices|SystemConfiguration|/opt/homebrew|/usr/local' <<< "$otool_deps"; then
        fail "Forbidden macOS/host dylib dependency detected in $fw_bin"
    fi

    local actual_exports
    actual_exports="$(xcrun nm -gUj "$fw_bin")"
    while IFS= read -r sym; do
        [[ -n "$sym" ]] || continue
        if ! grep -Fxq "$sym" <<< "$actual_exports"; then
            fail "Missing required ABI v2 exported symbol in $fw_bin: $sym"
        fi
    done < "$SCRIPT_DIR/sdx_ios_exports.txt"
    if grep -Eq '^_(graal_|JNI_OnLoad$|JNI_OnLoad_java|Java_java_)' <<< "$actual_exports"; then
        fail "Forbidden GraalVM/JDK symbol leaked into $fw_bin public exports"
    fi
    echo "Verified ${framework_name}.framework (${sdk_name}): all 21 ABI v2 symbols exported, clean iOS link closure."
}

build_slice "iphoneos" "2" "-miphoneos-version-min=${MIN_IOS}" "iPhoneOS" "IOS" "$IPHONEOS_LIBS_DIR" "$IPHONEOS_METALLIB"
build_slice "iphonesimulator" "7" "-mios-simulator-version-min=${MIN_IOS}" "iPhoneSimulator" "IOSSIMULATOR" "$IPHONESIM_LIBS_DIR" ""

OUT_XCFRAMEWORK="$OUTPUT_DIR/sdx-llm-ios.xcframework"
rm -rf "$OUT_XCFRAMEWORK"
xcodebuild -create-xcframework \
    -framework "$WORK_DIR/xcframework/iphoneos/SdxLlm.framework" \
    -framework "$WORK_DIR/xcframework/iphonesimulator/SdxLlm.framework" \
    -output "$OUT_XCFRAMEWORK"

test -f "$OUT_XCFRAMEWORK/Info.plist"
echo "Built and verified dual-slice iOS XCFramework: $OUT_XCFRAMEWORK"
