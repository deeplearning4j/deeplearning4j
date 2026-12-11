/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.nd4j.common.tests.tags.TagNames;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source-boundary regressions for the lane and contract sites that used to spell a float-type list or a
 * compute-type literal by hand: each now asks the central policy ({@code doubleOrFloat32Accumulator},
 * {@code isNativeFloatStorage}, the element table's {@code isNarrowFloat}, the vendor storage tables)
 * and states no list of its own. Every dtype the policy covers is exercised by the lane parity tests;
 * this class pins that the sites keep asking the policy. The device profiles state which storage a
 * device holds as a list derived from the device's own facts ({@code spirvStorageTypesOf},
 * {@code storageTypesWithout}, the vendor storage tables), and the central walk asks FP64 and INT64
 * only of a stage's compute type: whether a device holds a 64-bit or HALF storage type is that list,
 * asked after the walk by {@code operandDeviceRejection}.
 */
@Tag("source-lint")
@Tag(TagNames.BACKEND_FREE)
@Isolated
class AccumulatorPolicyLaneSitesContractTest {

    private static String source(String relative) throws Exception {
        return Files.readString(Path.of("..", "libnd4j", "include").resolve(relative));
    }

    static Stream<Arguments> sites() {
        return Stream.of(
                Arguments.of("graph/kernelspec/impl/KernelExprEmitter.cpp",
                        new String[] {
                                "case FLOAT8: return static_cast<double>(static_cast<float>(static_cast<float8_e4m3>(value)));",
                                "case FLOAT8_E5M2: return static_cast<double>(static_cast<float>(static_cast<float8_e5m2>(value)));"},
                        new String[] {"outputType == DOUBLE ? DOUBLE : FLOAT32", "anyDouble",
                                "storage == DOUBLE ? DOUBLE : FLOAT32"}),
                Arguments.of("graph/kernelspec/impl/RowTyping.cpp",
                        new String[] {
                                "DataType nativeFloatCompute(DataType storage) { return doubleOrFloat32Accumulator(storage); }",
                                "DataType promotedCompute(const std::vector<DataType>& inputTypes, DataType outputType) {",
                                "doubleOrFloat32Accumulator(outputType)"},
                        new String[] {"outputType == DOUBLE ? DOUBLE : FLOAT32", "anyDouble",
                                "storage == DOUBLE ? DOUBLE : FLOAT32"}),
                Arguments.of("graph/gpu/PtxKernelExprLane.h",
                        new String[] {"inline bool ptxFloatRegisterType(DataType type)",
                                "const bool fromFloat = ptxFloatRegisterType(from);",
                                "const bool toFloat = ptxFloatRegisterType(to);"},
                        new String[] {"from == DataType::FLOAT32 || from == DataType::DOUBLE"}),
                Arguments.of("graph/kernelspec/impl/AttentionContract.cpp",
                        new String[] {"isNativeFloatStorage(qType)", "isNativeFloatStorage(outputs[i].type)"},
                        new String[] {"t == FLOAT32 || t == DOUBLE || t == HALF || t == BFLOAT16",
                                "type == DataType::HALF || type == DataType::BFLOAT16 || type == DataType::FLOAT32"}),
                Arguments.of("graph/kernelspec/UpdaterStageHooks.h",
                        new String[] {"elementTypeInfo(from).isNarrowFloat()", "elementTypeInfo(to).isNarrowFloat()"},
                        new String[] {"from == DataType::HALF || from == DataType::BFLOAT16"}),
                Arguments.of("graph/kernelspec/AttentionBpTemplates.h",
                        new String[] {"elementTypeInfo(c.storageType).isNarrowFloat()"},
                        new String[] {"c.storageType == DataType::HALF || c.storageType == DataType::BFLOAT16"}),
                Arguments.of("graph/kernelspec/impl/RandomStageHooks.cpp",
                        new String[] {"isNativeFloatStorage(storage) ? storage : randomFamilyComputeType(storage)",
                                "isNativeFloatStorage(plan.storage)"},
                        new String[] {"info.isFloat() && info.storageBits >= 16"}),
                Arguments.of("graph/kernelspec/OptimizerUpdaterContract.h",
                        new String[] {"return isNativeFloatStorage(type);",
                                "BUILD_SINGLE_SELECTOR(storage, computed = computeOptimizerUpdaterCoefficients,",
                                "SD_FLOAT_TYPES"},
                        new String[] {"case DataType::HALF: return computeOptimizerUpdaterCoefficients<float16>"}),
                Arguments.of("graph/dispatch/impl/KernelSpecConsistency.cpp",
                        new String[] {"!isNativeFloatStorage(storage) || !ops::helpers::isFusedChainStorageType(storage)"},
                        new String[] {"{DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE}"}),
                Arguments.of("graph/reference/ReferenceLaneHarness.cpp",
                        new String[] {"const bool narrow = elementTypeInfo(type).isNarrowFloat();"},
                        new String[] {"const bool narrow = type == DataType::HALF"}),
                Arguments.of("graph/kernelspec/impl/DeviceProfile.cpp",
                        new String[] {"elementTypeInfo(storage).storageBits == 16",
                                "HostCpuLane::ONEDNN_GRAPH, kOneDnnSampleIsa);",
                                "if (compute == DataType::DOUBLE) {",
                                "p.storageTypes = spirvStorageTypesOf(p);",
                                "gpu.storageTypes = storageTypesWithout({DataType::DOUBLE});",
                                "npu.storageTypes = storageTypesWithout({DataType::DOUBLE, DataType::INT64, DataType::UINT64});"},
                        new String[] {"storage == DataType::HALF || storage == DataType::BFLOAT16 || storage == DataType::INT16",
                                "{compute, \"compute\"}, {storage, \"storage\"}"}),
                Arguments.of("graph/kernelspec/impl/DeviceClassFacts.cpp",
                        new String[] {"profile.storageTypes = oneDnnGraphStorageTypes();",
                                "profile.storageTypes = aclStorageTypes();",
                                "if (!isa.fp16) withholdStorage(profile, DataType::HALF);",
                                "profile.storageTypes = storageTypesWithout({DataType::DOUBLE});",
                                "std::vector<DataType> spirvStorageTypesOf(const DeviceProfile& profile) {"},
                        new String[] {"profile.storageTypes = {DataType::FLOAT32, DataType::BFLOAT16",
                                "profile.storage16 = isa.fp16;"}),
                Arguments.of("graph/kernelspec/DeviceClassFacts.h",
                        new String[] {"std::vector<DataType> storageTypesWithout(const std::vector<DataType>& excluded);",
                                "std::vector<DataType> spirvStorageTypesOf(const DeviceProfile& profile);"},
                        new String[] {}),
                Arguments.of("graph/kernelspec/impl/RowDispatchStages.cpp",
                        new String[] {"const RouteVerdict held = storageHeldRejection(device, value.type);",
                                "RouteVerdict storageHeldRejection(const DeviceProfile& device, DataType type) {",
                                "RouteVerdict unheldOperandSupply(const RowDispatch& d, const DeviceProfile& device, const char* laneName) {",
                                "RouteVerdict mappedCallDeviceRejection(const RowDispatch& d, const DeviceProfile& device) {",
                                "RouteVerdict dispatchDeviceRejection(const RowDispatch& d, const DeviceProfile& device) {"},
                        new String[] {"if (value.type == DataType::UNKNOWN || !device.holdsStorage(value.type))",
                                "std::string mappedCallDeviceRejection(const RowDispatch& d, const DeviceProfile& device) {",
                                "std::string dispatchDeviceRejection(const RowDispatch& d, const DeviceProfile& device) {"}),
                Arguments.of("graph/kernelspec/RowDispatch.h",
                        new String[] {"RouteVerdict dispatchDeviceRejection(const RowDispatch& dispatch, const DeviceProfile& device);",
                                "RouteVerdict mappedCallDeviceRejection(const RowDispatch& dispatch, const DeviceProfile& device);",
                                "RouteVerdict storageHeldRejection(const DeviceProfile& device, DataType type);",
                                "RouteVerdict unheldOperandSupply(const RowDispatch& dispatch, const DeviceProfile& device, const char* laneName);"},
                        new String[] {"std::string dispatchDeviceRejection(const RowDispatch& dispatch, const DeviceProfile& device);",
                                "std::string mappedCallDeviceRejection(const RowDispatch& dispatch, const DeviceProfile& device);"}),
                Arguments.of("graph/levelzero/LevelZeroDeviceProfile.cpp",
                        new String[] {"kernelspec::applyLevelZeroDeviceFacts(device_profile, levelZeroReportedFacts(computeProps, moduleProps));"},
                        new String[] {}),
                Arguments.of("graph/gpu/TritonGraphBackend.cpp",
                        new String[] {"kernelspec::applyCudaSmCapabilities(smMajor, smMinor, profile);"},
                        new String[] {}),
                Arguments.of("graph/cpu/MlxGraphBackend.cpp",
                        new String[] {"kernelspec::applyMlxDeviceFacts(profile,",
                                "FP64_SOFT_EXACT"},
                        new String[] {"static bool mlxIsDoubleCapabilityDecline(const std::string& reason) {"}),
                Arguments.of("graph/cpu/OneDnnGraphBackend.cpp",
                        new String[] {"kernelspec::HostCpuLane::ONEDNN_GRAPH"},
                        new String[] {"profile.storageTypes = {DataType::FLOAT32, DataType::BFLOAT16"}),
                Arguments.of("graph/kernelspec/impl/OneDnnElements.cpp",
                        new String[] {"const std::vector<DataType>& oneDnnGraphStorageTypes() {",
                                "oneDNN storage table and oneDnnGraphStorageTypes() disagree on"},
                        new String[] {}),
                Arguments.of("graph/kernelspec/impl/AclLaneMetadata.cpp",
                        new String[] {"aclLaneStorageDomain(types.compute)"},
                        new String[] {"aclLaneComputesMetadata"}),
                Arguments.of("graph/cpu/AclKernelExprLane.cpp",
                        new String[] {"bool aclLaneComputes(DataType type) { return aclLaneStorageDomain(type); }"},
                        new String[] {"type == DataType::HALF || type == DataType::BFLOAT16;"}),
                Arguments.of("graph/kernelspec/impl/NnapiLaneMetadata.cpp",
                        new String[] {"nnapiLaneStorageDomain(types.storage)"},
                        new String[] {"nnapiLaneStorageValidMetadata"}),
                Arguments.of("graph/tpu/StableHloKernelExprEmitter.cpp",
                        new String[] {"kernelspec::roundToStorage(value, type)"},
                        new String[] {"static_cast<sd::float8_e4m3>(value)", "static_cast<sd::float8_e5m2>(value)"}),
                Arguments.of("graph/kernelspec/impl/ReduceContract.cpp",
                        new String[] {"DataType momentsFoldAccumulator() { return DataType::DOUBLE; }",
                                "c.accumulatorType = momentsFoldAccumulator();"},
                        new String[] {}),
                Arguments.of("graph/kernelspec/impl/RowDispatch.cpp",
                        new String[] {"storage, momentsFoldAccumulator(), standardDeviation,"},
                        new String[] {"storage, storage, standardDeviation, biasCorrected)"}),
                Arguments.of("graph/kernelspec/impl/KernelSpecOpTable.cpp",
                        new String[] {
                                ".iArgOutputTypeCodec(&sd::ops::helpers::ggmlOutputDataType, &sd::ops::helpers::ggmlOutputDtypeCode)"},
                        new String[] {}),
                Arguments.of("graph/dispatch/impl/KernelLaneCoverage.cpp",
                        new String[] {"bool outputTypeArgumentValue(const IArgParamSpec& argument, DataType type, int64_t& value)",
                                "argument.hasTypeCodec()"},
                        new String[] {"states && static_cast<int64_t>(call.second) == row.iArgDefaults[k].defaultValue"}));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("sites")
    void siteAsksTheCentralPolicy(String file, String[] required, String[] forbidden) throws Exception {
        String text = source(file);
        for (String fragment : required) assertTrue(text.contains(fragment), file + " lacks " + fragment);
        for (String fragment : forbidden) assertFalse(text.contains(fragment), file + " still spells " + fragment);
    }
}
