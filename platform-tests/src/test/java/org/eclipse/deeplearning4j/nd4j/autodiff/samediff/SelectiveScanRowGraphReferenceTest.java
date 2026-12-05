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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;

/**
 * ADR-0205 Step 3 witness: verifies {@code selective_scan} and {@code ssm_scan} lower through nested
 * {@code LOOP} + slice {@code STORE_AT(ROUND_ORDINAL)} RowGraphs, match native bit-for-bit across all
 * {@code ALL_FLOATS} dtypes and trip counts {@code {1, 2, 7}} (with and without optional state), and decline
 * cleanly past their declared loop extent bound.
 */
@Tag("fast")
@Tag("dsp")
public class SelectiveScanRowGraphReferenceTest {

  private static final DataType[] ALL_FLOATS = {
      DataType.FLOAT8, DataType.FLOAT8_E5M2, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE
  };
  private static final int[] TRIPS = {1, 2, 7};

  private static INDArray patternArray(DataType dtype, long[] shape, double scale, double offset) {
    long total = 1;
    for (long dim : shape) total *= dim;
    double[] vals = new double[(int) total];
    for (int i = 0; i < vals.length; ++i) {
      int signed = (i % 7) - 3;
      vals[i] = signed * scale + offset;
    }
    return Nd4j.create(vals, shape, DataType.DOUBLE).castTo(dtype);
  }

  private static INDArray execNativeHelpersOff(DynamicCustomOp op) {
    final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
    Nd4j.getEnvironment().allowHelpers(false);
    try {
      return Nd4j.exec(op)[0].dup();
    } finally {
      Nd4j.getEnvironment().allowHelpers(previousHelpers);
    }
  }

  private static String evaluateReference(DynamicCustomOp op, List<INDArray> outCapture) {
    final OpContext context = KernelCatalogConstruction.eagerContextWithOutputs(op);
    try {
      final String verdict =
          Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, op.opHash(), context.contextPointer());
      if (outCapture != null && verdict.isEmpty()) {
        for (INDArray arr : context.getOutputArrays()) outCapture.add(arr.dup());
      }
      return verdict;
    } finally {
      try {
        context.close();
      } catch (Exception e) {
        throw new RuntimeException("Failed closing reference OpContext", e);
      }
    }
  }

  private static void assertSameBits(INDArray expected, INDArray actual, String label) {
    assertEquals(expected.dataType(), actual.dataType(), label + ": dtype");
    assertArrayEquals(expected.shape(), actual.shape(), label + ": shape");
    double[] exp = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    double[] act = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    for (int i = 0; i < exp.length; ++i) {
      assertEquals(Double.doubleToRawLongBits(exp[i]), Double.doubleToRawLongBits(act[i]),
          label + ": element " + i + " expected=" + exp[i] + " actual=" + act[i]);
    }
  }

  @Test
  @Timeout(120)
  public void catalogRowsPassReferenceLaneReport() {
    final String report = Nd4j.getNativeOps().kernelSpecReferenceLaneRowsReport("selective_scan,ssm_scan");
    assertNotNull(report, "kernelSpecReferenceLaneRowsReport returned null");
    assertFalse(report.isEmpty(), "kernelSpecReferenceLaneRowsReport returned empty");

    int matchedCells = 0;
    final List<String> failures = new ArrayList<>();
    for (String line : report.split("\n")) {
      if (line.startsWith("REFERENCE_GRAPH ") && line.contains(" REPLAY_FAILED")) {
        failures.add(line);
      } else if (line.startsWith("REFERENCE_CELL ")) {
        if (line.contains(" MATCH")) {
          ++matchedCells;
        } else {
          failures.add(line);
        }
      }
    }
    assertTrue(matchedCells > 0, "Expected matched cells for selective_scan and ssm_scan:\n" + report);
    assertTrue(failures.isEmpty(),
        "Reference lane failures for selective_scan/ssm_scan:\n" + String.join("\n", failures));
  }

  @Test
  @Timeout(180)
  public void selectiveScanMatchesNativeBitExactOverAllFloatsAndTrips() {
    final long batch = 2;
    final long dim = 3;
    final long stateDim = 4;

    for (DataType dtype : ALL_FLOATS) {
      for (int t : TRIPS) {
        for (boolean withState : new boolean[] {false, true}) {
          final INDArray x = patternArray(dtype, new long[] {batch, t, dim}, 0.125, 0.25);
          final INDArray a = patternArray(dtype, new long[] {batch, t, stateDim}, 0.0625, 0.5);
          final INDArray b = patternArray(dtype, new long[] {batch, t, stateDim}, 0.0625, 0.125);
          final INDArray c = patternArray(dtype, new long[] {batch, t, stateDim}, 0.0625, 0.25);
          final INDArray d = patternArray(dtype, new long[] {dim}, 0.125, 0.0);
          final INDArray h0 = withState ? patternArray(dtype, new long[] {batch, dim, stateDim}, 0.0625, 0.0) : null;

          final DynamicCustomOp.DynamicCustomOpsBuilder nativeBuilder =
              DynamicCustomOp.builder("selective_scan").addInputs(x, a, b, c, d);
          final DynamicCustomOp.DynamicCustomOpsBuilder refBuilder =
              DynamicCustomOp.builder("selective_scan").addInputs(x, a, b, c, d);
          if (withState) {
            nativeBuilder.addInputs(h0);
            refBuilder.addInputs(h0);
          }

          final INDArray nativeOut = execNativeHelpersOff(nativeBuilder.build());
          final List<INDArray> refOuts = new ArrayList<>();
          final String verdict = evaluateReference(refBuilder.build(), refOuts);
          final String ctx = "selective_scan/" + dtype + "/T=" + t + "/withState=" + withState;
          assertEquals("", verdict, ctx + " reference verdict: " + verdict);
          assertEquals(1, refOuts.size(), ctx + " output count");
          assertSameBits(nativeOut, refOuts.get(0), ctx);
        }
      }
    }
  }

  @Test
  @Timeout(180)
  public void ssmScanMatchesNativeBitExactOverAllFloatsAndTrips() {
    final long batch = 2;
    final long dim = 3;
    final long stateDim = 4;

    for (DataType dtype : ALL_FLOATS) {
      for (int t : TRIPS) {
        for (boolean withState : new boolean[] {false, true}) {
          final INDArray x = patternArray(dtype, new long[] {batch, t, dim}, 0.125, 0.25);
          final INDArray dt = patternArray(dtype, new long[] {batch, t, stateDim}, 0.03125, 0.25);
          final INDArray a = patternArray(dtype, new long[] {batch, t, stateDim}, 0.0625, -0.5);
          final INDArray b = patternArray(dtype, new long[] {batch, t, stateDim}, 0.0625, 0.125);
          final INDArray c = patternArray(dtype, new long[] {batch, t, stateDim}, 0.0625, 0.25);
          final INDArray s = withState ? patternArray(dtype, new long[] {batch, dim, stateDim}, 0.0625, 0.0) : null;

          final DynamicCustomOp.DynamicCustomOpsBuilder nativeBuilder =
              DynamicCustomOp.builder("ssm_scan").addInputs(x, dt, a, b, c);
          final DynamicCustomOp.DynamicCustomOpsBuilder refBuilder =
              DynamicCustomOp.builder("ssm_scan").addInputs(x, dt, a, b, c);
          if (withState) {
            nativeBuilder.addInputs(s);
            refBuilder.addInputs(s);
          }

          final INDArray nativeOut = execNativeHelpersOff(nativeBuilder.build());
          final List<INDArray> refOuts = new ArrayList<>();
          final String verdict = evaluateReference(refBuilder.build(), refOuts);
          final String ctx = "ssm_scan/" + dtype + "/L=" + t + "/withState=" + withState;
          assertEquals("", verdict, ctx + " reference verdict: " + verdict);
          assertEquals(1, refOuts.size(), ctx + " output count");
          assertSameBits(nativeOut, refOuts.get(0), ctx);
        }
      }
    }
  }

  @Test
  @Timeout(120)
  public void boundedExtentDeclinesOverMaxTripsWhileNativeSucceeds() {
    final long seqOverBound = 257;
    final INDArray x = patternArray(DataType.FLOAT, new long[] {1, seqOverBound, 2}, 0.0625, 0.125);
    final INDArray a = patternArray(DataType.FLOAT, new long[] {1, seqOverBound, 2}, 0.03125, 0.25);
    final INDArray b = patternArray(DataType.FLOAT, new long[] {1, seqOverBound, 2}, 0.03125, 0.125);
    final INDArray c = patternArray(DataType.FLOAT, new long[] {1, seqOverBound, 2}, 0.03125, 0.25);
    final INDArray d = patternArray(DataType.FLOAT, new long[] {2}, 0.125, 0.0);

    final INDArray nativeScan = Nd4j.exec(DynamicCustomOp.builder("selective_scan").addInputs(x, a, b, c, d).build())[0];
    assertArrayEquals(new long[] {1, seqOverBound, 2}, nativeScan.shape());
    final String scanVerdict =
        evaluateReference(DynamicCustomOp.builder("selective_scan").addInputs(x, a, b, c, d).build(), null);
    assertTrue(scanVerdict.startsWith("REFERENCE_DECLINES:"), "Expected extent decline for selective_scan: " + scanVerdict);

    final INDArray dt = patternArray(DataType.FLOAT, new long[] {1, seqOverBound, 2}, 0.03125, 0.25);
    final INDArray nativeSsm = Nd4j.exec(DynamicCustomOp.builder("ssm_scan").addInputs(x, dt, a, b, c).build())[0];
    assertArrayEquals(new long[] {1, seqOverBound, 2}, nativeSsm.shape());
    final String ssmVerdict =
        evaluateReference(DynamicCustomOp.builder("ssm_scan").addInputs(x, dt, a, b, c).build(), null);
    assertTrue(ssmVerdict.startsWith("REFERENCE_DECLINES:"), "Expected extent decline for ssm_scan: " + ssmVerdict);
  }
}
