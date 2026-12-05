/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
/*
 * The SPIR-V target receipt of a Level Zero replay handle (ADR-0160).
 *
 * LevelZeroReplayHandle::recordSlotProgram admits a kernel program only against a bound,
 * hardware-measured KERNEL-flavor target receipt: the canonical profile the device is
 * classified into and the SPIR-V version the device's compiler accepts. The handle binds that
 * receipt itself when it initializes its device (initDevice), so a handle that has a device
 * always has a receipt, and a device that cannot be targeted fails the init by name instead of
 * failing every slot later with levelzero_spirv_target_profile_receipt_unavailable.
 *
 * Java cannot reach a replay handle, so the receipt is read back through the one native report
 * that already describes the Level Zero device: levelZeroDeviceProfileReport() appends, for an
 * admitted device, the fields of a real handle's bound receipt beside the version the device
 * itself reports (see NativeOps.levelZeroDeviceProfileReport for the field list). Every test
 * here branches on what the report claims, so it holds on a build without Level Zero and on a
 * host without a device, and the receipt assertions run where a real device is admitted.
 */

package org.eclipse.deeplearning4j.nd4j.linalg.api;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

@Tag("levelzero")
@DisplayName("Level Zero SPIR-V target receipt")
public class LevelZeroSpirvTargetReceiptTest extends BaseNd4jTestWithBackends {

    private static final String ADMITTED = "levelzero=compiled device=admitted";
    private static final String RECEIPT_UNAVAILABLE = "levelzero_spirv_target_profile_receipt_unavailable";
    private static final String RECEIPT_UNMEASURABLE = "levelzero_spirv_target_profile_unmeasurable";
    private static final Pattern SPIRV_VERSION = Pattern.compile("v\\d+\\.\\d+");

    /** The value of a space-delimited key=value field of the report, or null when the key is absent. */
    private static String field(String report, String key) {
        Matcher matcher = Pattern.compile("(?:^| )" + Pattern.quote(key) + "=(\\S+)").matcher(report);
        return matcher.find() ? matcher.group(1) : null;
    }

    /** The report of an admitted device whose build can bind a receipt; skips anywhere else. */
    private static String admittedReportWithReceipt() {
        String report = Nd4j.getNativeOps().levelZeroDeviceProfileReport();
        assumeTrue(report != null && report.startsWith(ADMITTED),
                "requires a real admitted Level Zero device; got: " + report);
        assumeTrue(!"absent".equals(field(report, "receipt")),
                "this build has no MLIR, so no replay handle binds a receipt: " + report);
        return report;
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("A replay handle binds the receipt of the device it initialized")
    public void testHandleBindsTheMeasuredReceiptAtInit(Nd4jBackend backend) {
        String report = admittedReportWithReceipt();

        assertEquals("bound", field(report, "receipt"),
                "a handle that initialized an admitted device must hold its receipt, never leave "
                        + "every slot to fail with " + RECEIPT_UNAVAILABLE + ": " + report);
        assertFalse(report.contains(RECEIPT_UNMEASURABLE),
                "the device's target could not be measured at init: " + report);
        assertEquals("ok", field(report, "deviceInit"),
                "the handle bound its receipt but could not finish initializing the device, so no slot "
                        + "can record: " + report);

        String canonicalDeviceId = field(report, "deviceId");
        assertNotNull(canonicalDeviceId, "an admitted report names the canonical profile: " + report);
        assertEquals(canonicalDeviceId, field(report, "receiptDeviceId"),
                "recordSlotProgram admits a slot only when the receipt names the profile the slot was "
                        + "described on, which is the canonical profile of this device: " + report);
        assertEquals("KERNEL", field(report, "receiptFlavor"),
                "Level Zero consumes the Kernel-flavor SPIR-V environment: " + report);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("The bound SPIR-V version is the version the device reports accepting")
    public void testBoundSpirvVersionEqualsTheDevicesOwn(Nd4jBackend backend) {
        String report = admittedReportWithReceipt();

        String deviceSpirv = field(report, "deviceSpirv");
        assertNotNull(deviceSpirv, "the report states the device's own SPIR-V version: " + report);
        assertTrue(SPIRV_VERSION.matcher(deviceSpirv).matches(),
                "the device's SPIR-V version must be a measured v<major>.<minor>, got " + deviceSpirv
                        + ": " + report);
        assertEquals(deviceSpirv, field(report, "receiptSpirv"),
                "the receipt must target exactly the SPIR-V version the device's compiler reports "
                        + "accepting, never a default or a neighbouring version: " + report);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("The receipt gate of recordSlotProgram admits a slot on the device's canonical profile")
    public void testReceiptGateIsOpenForTheCanonicalProfile(Nd4jBackend backend) {
        String report = admittedReportWithReceipt();

        assertEquals("open", field(report, "receiptGate"),
                "a slot described on this device's canonical profile must pass the receipt gate: " + report);
        assertFalse(report.contains(RECEIPT_UNAVAILABLE),
                "recordSlotProgram would reject every slot of this device with "
                        + RECEIPT_UNAVAILABLE + ": " + report);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Each handle binds the same receipt for the same device")
    public void testEveryHandleBindsTheSameReceipt(Nd4jBackend backend) {
        String first = admittedReportWithReceipt();
        String second = Nd4j.getNativeOps().levelZeroDeviceProfileReport();

        for (String key : new String[] {"receipt", "receiptDeviceId", "receiptFlavor", "receiptSpirv",
                "deviceSpirv", "receiptGate"}) {
            assertEquals(field(first, key), field(second, key),
                    "two fresh handles on the same device must bind the same " + key
                            + ": first=" + first + " second=" + second);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("A report that did not admit a device claims no receipt")
    public void testNoDeviceMeansNoReceiptClaim(Nd4jBackend backend) {
        String report = Nd4j.getNativeOps().levelZeroDeviceProfileReport();
        assertNotNull(report, "levelZeroDeviceProfileReport() must never be null");
        assumeTrue(!report.startsWith(ADMITTED), "this host admits a Level Zero device: " + report);

        assertFalse(report.contains("receipt="),
                "a build without Level Zero, a host without a device or a declined device has no handle "
                        + "to bind a receipt, so the report must not claim one: " + report);
    }
}
