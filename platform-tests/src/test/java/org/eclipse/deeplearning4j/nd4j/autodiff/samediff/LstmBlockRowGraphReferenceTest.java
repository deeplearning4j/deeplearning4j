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
 * ADR-0205 Step 5 witness: verifies {@code lstmBlock} lowers through a {@code LOOP} carrying {@code (c, y)},
 * applies on-device {@code maxTSLength > t} tail masking, emits seven parent slice {@code STORE_AT(ROUND_ORDINAL)}
 * outputs, matches native across {@code FLOAT/DOUBLE} and {@code maxTSLength} cutoffs, and declines non-canonical
 * calls cleanly.
 */
@Tag("fast")
@Tag("dsp")
public class LstmBlockRowGraphReferenceTest {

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

  private static INDArray[] execNativeHelpersOff(DynamicCustomOp op) {
    final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
    Nd4j.getEnvironment().allowHelpers(false);
    try {
      final INDArray[] raw = Nd4j.exec(op);
      final INDArray[] out = new INDArray[raw.length];
      for (int i = 0; i < raw.length; ++i) out[i] = raw[i].dup();
      return out;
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

  private static void assertClose(INDArray expected, INDArray actual, double tol, String label) {
    assertEquals(expected.dataType(), actual.dataType(), label + ": dtype");
    assertArrayEquals(expected.shape(), actual.shape(), label + ": shape");
    double[] exp = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    double[] act = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    for (int i = 0; i < exp.length; ++i) {
      final double diff = Math.abs(exp[i] - act[i]);
      assertTrue(diff <= tol, label + ": element " + i + " expected=" + exp[i] + " actual=" + act[i] + " diff=" + diff);
    }
  }

  private static DynamicCustomOp buildLstmBlockOp(
      DataType dtype, int seqLen, int maxTS, int bS, int nIn, int n, int peephole) {
    final INDArray maxTSLength = Nd4j.create(new int[] {maxTS}, new long[] {1}, DataType.INT32);
    final INDArray x = patternArray(dtype, new long[] {seqLen, bS, nIn}, 0.0625, 0.125);
    final INDArray cLast = patternArray(dtype, new long[] {bS, n}, 0.0625, 0.05);
    final INDArray yLast = patternArray(dtype, new long[] {bS, n}, 0.0625, 0.0);
    final INDArray w = patternArray(dtype, new long[] {nIn + n, 4L * n}, 0.03125, 0.0);
    final INDArray wci = patternArray(dtype, new long[] {n}, 0.03125, 0.0);
    final INDArray wcf = patternArray(dtype, new long[] {n}, 0.03125, 0.0);
    final INDArray wco = patternArray(dtype, new long[] {n}, 0.03125, 0.0);
    final INDArray b = patternArray(dtype, new long[] {4L * n}, 0.03125, 0.1);
    return DynamicCustomOp.builder("lstmBlock")
        .addInputs(maxTSLength, x, cLast, yLast, w, wci, wcf, wco, b)
        .addIntegerArguments(peephole, 0)
        .addFloatingPointArguments(1.0, 0.0)
        .build();
  }

  @Test
  @Timeout(120)
  public void catalogRowPassesReferenceLaneReport() {
    final String report = Nd4j.getNativeOps().kernelSpecReferenceLaneRowsReport("lstmBlock");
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
        } else if (!line.contains(" NO_PROGRAM ")) {
          failures.add(line);
        }
      }
    }
    assertTrue(matchedCells >= 2, "Expected F32 and F64 matched cells for lstmBlock:\n" + report);
    assertTrue(failures.isEmpty(), "Reference lane failures for lstmBlock:\n" + String.join("\n", failures));
  }

  @Test
  @Timeout(180)
  public void lstmBlockCanonicalMatchesNativeIncludingMaxTsMasking() {
    final DataType[] types = {DataType.FLOAT, DataType.DOUBLE};
    final int[][] seqAndCutoff = {{1, 1}, {4, 2}, {4, 4}};
    for (DataType dtype : types) {
      final double tol = dtype == DataType.FLOAT ? 1e-5 : 1e-12;
      for (int[] sc : seqAndCutoff) {
        final int seqLen = sc[0];
        final int maxTS = sc[1];
        final INDArray[] nativeOuts = execNativeHelpersOff(buildLstmBlockOp(dtype, seqLen, maxTS, 2, 3, 4, 0));
        final List<INDArray> refOuts = new ArrayList<>();
        final String verdict = evaluateReference(buildLstmBlockOp(dtype, seqLen, maxTS, 2, 3, 4, 0), refOuts);
        final String ctx = "lstmBlock/" + dtype + "/T=" + seqLen + "/maxTS=" + maxTS;
        assertEquals("", verdict, ctx + " reference verdict: " + verdict);
        assertEquals(7, refOuts.size(), ctx + " output count");
        for (int o = 0; o < 7; ++o) {
          assertClose(nativeOuts[o], refOuts.get(o), tol, ctx + " out=" + o);
        }
      }
    }
  }

  @Test
  @Timeout(120)
  public void lstmBlockNonCanonicalDeclinesCleanlyWhileNativeSucceeds() {
    final INDArray[] nativeOuts = execNativeHelpersOff(buildLstmBlockOp(DataType.FLOAT, 3, 2, 2, 3, 4, 1));
    assertEquals(7, nativeOuts.length);
    assertArrayEquals(new long[] {3, 2, 4}, nativeOuts[6].shape());
    final String verdict = evaluateReference(buildLstmBlockOp(DataType.FLOAT, 3, 2, 2, 3, 4, 1), null);
    assertTrue(verdict.startsWith("REFERENCE_DECLINES:"), "Expected extent decline for peephole=1: " + verdict);
  }
}
