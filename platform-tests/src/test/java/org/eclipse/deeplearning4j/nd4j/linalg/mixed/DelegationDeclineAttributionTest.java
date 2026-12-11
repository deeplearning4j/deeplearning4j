/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * RowDispatch.cpp's resolveProgramRegionMapping (libnd4j/include/graph/kernelspec/impl/RowDispatch.cpp)
 * shares one semantic key (ELEMENTWISE/1, ELEMENTWISE_BINARY/1, LAYOUT/1, NORM/1, ...) across several
 * unrelated ops: ELEMENTWISE/1 covers relu/cube/square/elu/hardsigmoid/hardtanh/lrelu/silu/softplus/erfc
 * together, ELEMENTWISE_BINARY/1 covers add/divide/multiply/biasadd/prelu alongside activation-gradient
 * rows such as elu_bp, and LAYOUT/1 covers reshape/permute/squeeze alongside concat/unstack. The
 * per-mapping resolution loop used to let whichever same-semantic mapping ran LAST in the lane's table
 * overwrite the decline `rejection` text, even when that mapping was for a completely different op --
 * relu's decline read erfc's rejection text, add's read elu_bp's dtype mismatch,
 * and reshape's read unstack's dtype mismatch, purely because of registration order.
 *
 * This is a correctness bug in the eager delegation census/coverage report (the same
 * COVERAGE_DELEGATION_DECLINE lines this test reads are what
 * .kompile/coverage/*-delegation-*.md renders), not just cosmetic: a decline reason is supposed to let a
 * developer act on a specific vendor mapping gap, and the wrong mapping's reason points them at a
 * nonexistent problem (e.g. erfc's gap for a plain max(x,0)).
 *
 * Each case below forces a real oneDNN decline for one op (a dtype its own vendor mapping does not
 * cover, via a plain eager op call that runs DerivedDelegationHelper::isUsable()), then reads the live
 * delegation census (Nd4j.getNativeOps().kernelSpecDelegationCensusReport()'s COVERAGE_DELEGATION_DECLINE lines)
 * and checks the recorded reason names that op's OWN mapping family, never one of the other ops sharing
 * its semantic.
 */
@Isolated
class DelegationDeclineAttributionTest {

    private static final Pattern DECLINE_LINE =
            Pattern.compile("^COVERAGE_DELEGATION_DECLINE (\\S+) (\\S+) (\\S+) count=(\\d+) (.*)$");

    /** The most recent oneDNN (engine 12) decline reason recorded for `op`, or null if none yet. */
    private static String oneDnnDeclineReason(String report, String op) {
        String reason = null;
        for (String line : report.split("\n")) {
            Matcher m = DECLINE_LINE.matcher(line);
            if (!m.matches()) continue;
            if (!"oneDNN".equals(m.group(1)) || !op.equals(m.group(3))) continue;
            reason = m.group(5);
        }
        return reason;
    }

    private static void withHelpersOn(Runnable body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(true);
        try {
            body.run();
        } finally {
            env.allowHelpers(previous);
        }
    }

    @Test
    void reluDeclineCitesItsOwnOneDnnMappingNotErfc() {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "oneDNN delegation is CPU-only");
        // oneDNN's relu rows (onednnOps.cpp's activationRow("eltwise_relu", ...)) cover FLOAT32, BFLOAT16 and
        // HALF, the storage types oneDNN's eltwise computes; it has no DOUBLE eltwise, so DOUBLE declines.
        withHelpersOn(() -> {
            INDArray x = Nd4j.create(DataType.DOUBLE, 3, 4);
            INDArray out = Nd4j.create(DataType.DOUBLE, 3, 4);
            Nd4j.exec(DynamicCustomOp.builder("relu")
                    .addInputs(x)
                    .addOutputs(out)
                    .addFloatingPointArguments(0.0)
                    .build());
        });
        String report = Nd4j.getNativeOps().kernelSpecDelegationCensusReport();
        String reason = oneDnnDeclineReason(report, "relu");
        assertNotNull(reason, "expected a oneDNN decline for relu in:\n" + report);
        assertFalse(reason.toLowerCase().contains("erfc"),
                "relu's decline must never cite erfc's mapping: " + reason);
        assertTrue(reason.toLowerCase().contains("relu"),
                "relu's decline must cite its own relu/eltwise_relu mapping: " + reason);
    }

    @Test
    void addDeclineCitesAnElementwiseAddMappingNotEluBp() {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "oneDNN delegation is CPU-only");
        // oneDNN's add mappings (onednnOps.cpp's binary_add/binary_add_single/binary_add_broadcast)
        // never declare UINT64 compute/storage; add's row does, so this reliably declines.
        withHelpersOn(() -> {
            INDArray x = Nd4j.create(DataType.UINT64, 3, 4);
            INDArray y = Nd4j.create(DataType.UINT64, 3, 4);
            x.add(y);
        });
        String report = Nd4j.getNativeOps().kernelSpecDelegationCensusReport();
        String reason = oneDnnDeclineReason(report, "add");
        assertNotNull(reason, "expected a oneDNN decline for add in:\n" + report);
        assertFalse(reason.toLowerCase().contains("elu_bp"),
                "add's decline must never cite elu_bp's activation-gradient mapping: " + reason);
        assertTrue(reason.toLowerCase().contains("add"),
                "add's decline must cite an elementwise-add mapping: " + reason);
    }

    @Test
    void batchnormDeclineCitesItsOwnOneDnnMappingNotLrn() {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "oneDNN delegation is CPU-only");
        // oneDNN's batchnorm row (NormRegion.cpp's normRegionMapping(..., "BatchNormInference", ...),
        // registered by onednnOps.cpp's normMappings()) only claims FLOAT32 (plus HALF/BFLOAT16 where the
        // host ISA admits them); DOUBLE declines. NORM/1 also covers the unrelated LOCAL_RESPONSE (lrn)
        // mapping, which used to overwrite batchnorm's own decline text (see this class's class doc).
        withHelpersOn(() -> {
            INDArray x = Nd4j.create(DataType.DOUBLE, 1, 2, 3, 4);
            INDArray mean = Nd4j.create(DataType.DOUBLE, 2);
            INDArray variance = Nd4j.create(DataType.DOUBLE, 2).add(1.0);
            INDArray out = Nd4j.create(DataType.DOUBLE, 1, 2, 3, 4);
            Nd4j.exec(DynamicCustomOp.builder("batchnorm")
                    .addInputs(x, mean, variance)
                    .addIntegerArguments(0, 0, 1)
                    .addFloatingPointArguments(0.003)
                    .addOutputs(out)
                    .build());
        });
        String report = Nd4j.getNativeOps().kernelSpecDelegationCensusReport();
        String reason = oneDnnDeclineReason(report, "batchnorm");
        assertNotNull(reason, "expected a oneDNN decline for batchnorm in:\n" + report);
        assertFalse(reason.toLowerCase().contains("lrn"),
                "batchnorm's decline must never cite the unrelated LOCAL_RESPONSE (lrn) mapping: " + reason);
        assertTrue(reason.toLowerCase().contains("batchnorm"),
                "batchnorm's decline must cite its own BatchNormInference mapping: " + reason);
    }

    @Test
    void softmaxDeclineCitesItsOwnOneDnnMappingNotLrn() {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "oneDNN delegation is CPU-only");
        // oneDNN's softmax row (NormRegion.cpp's normRegionMapping(..., "Softmax", ...), registered by
        // onednnOps.cpp's normMappings()) only claims FLOAT32 storage (plus HALF/BFLOAT16 where the host
        // ISA admits them); DOUBLE declines. NORM/1 also covers the unrelated LOCAL_RESPONSE (lrn) mapping,
        // which used to overwrite softmax's own decline text (see this class's class doc).
        withHelpersOn(() -> {
            INDArray x = Nd4j.create(DataType.DOUBLE, 3, 4);
            Transforms.softmax(x, false);
        });
        String report = Nd4j.getNativeOps().kernelSpecDelegationCensusReport();
        String reason = oneDnnDeclineReason(report, "softmax");
        assertNotNull(reason, "expected a oneDNN decline for softmax in:\n" + report);
        assertFalse(reason.toLowerCase().contains("lrn"),
                "softmax's decline must never cite the unrelated LOCAL_RESPONSE (lrn) mapping: " + reason);
        assertTrue(reason.toLowerCase().contains("softmax"),
                "softmax's decline must cite its own Softmax mapping: " + reason);
    }

    @Test
    void reshapeDeclineCitesAReorderReshapeMappingNotUnstack() {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "oneDNN delegation is CPU-only");
        // oneDNN's RESHAPE-expansion LAYOUT/1 mappings (onednnOps.cpp's reorder_squeeze/reorder_flatten/
        // reorder_flatten_2d) require copy_order 'c'; Fortran-order ('f', -102) declines.
        withHelpersOn(() -> {
            INDArray x = Nd4j.create(DataType.UINT64, 3, 4);
            INDArray out = Nd4j.create(DataType.UINT64, 2, 6);
            Nd4j.exec(DynamicCustomOp.builder("reshape")
                    .addInputs(x)
                    .addOutputs(out)
                    .addIntegerArguments(-102, 2, 6)
                    .build());
        });
        String report = Nd4j.getNativeOps().kernelSpecDelegationCensusReport();
        String reason = oneDnnDeclineReason(report, "reshape");
        assertNotNull(reason, "expected a oneDNN decline for reshape in:\n" + report);
        assertFalse(reason.toLowerCase().contains("unstack"),
                "reshape's decline must never cite the unstack-only (expansion=UNSTACK) reorder mapping: " + reason);
        assertTrue(reason.toLowerCase().contains("reorder") || reason.toLowerCase().contains("reshape"),
                "reshape's decline must cite a reorder/reshape (expansion=RESHAPE) mapping: " + reason);
    }
}
