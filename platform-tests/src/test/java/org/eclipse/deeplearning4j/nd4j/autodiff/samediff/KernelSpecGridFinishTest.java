package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** The shared native DSL probe, not evidence of GPU execution or throughput. */
@Tag("dsp")
public class KernelSpecGridFinishTest {
    @Test
    void sharedGridFinishContract() {
        // The gridFinish line is catalog inventory; its probes (crossCheckGridFinish) run in the registration half of
        // the cross-check, whose issues the registration report lists.
        String report = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertTrue(report.contains("gridFinish probes=tuple-offsets,ordered-stripes,identity-padding,"
                + "all-state-members,scalar-broadcast,simt-graph,simt-grandchildren"), report);
        assertEquals(0, Nd4j.getNativeOps().kernelSpecCatalogRegistrationIssueCount(),
                () -> Nd4j.getNativeOps().kernelSpecCatalogRegistrationReport());
    }
}
