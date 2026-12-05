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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

/**
 * An OpenVINO refusal reads the same in every process for the same model.
 *
 * <p>OpenVINO's default node name is {@code <Type>_<instance id>}, and the id is a process-global counter. Two
 * mechanisms keep it out of the text the census reports:
 *
 * <ul>
 *   <li>compileIslandModel, the one step every probe and island compile takes, names each node of the model by its
 *       place: {@code <Type>#<i>}, or {@code <Type>#<p>/<b>#<i>} inside body b of node p. It reports the names under
 *       DSP_DIAG COMPILE as OPENVINO_MODEL_NODE_NAMES, before any import or compile
 *       ({@link #compiledModelNamesEveryNodeByPlace}).
 *   <li>Nodes the plugin inserts while compiling, and nodes an emission check names before that step, still carry
 *       default names. OpenVinoGraphBackend::withoutProcessNodeCounters renumbers each one at a node-name position by
 *       first appearance ({@code <Type>_~k}). Its native self-check is witnessed on a deterministic refusal: an invalid
 *       v1::Select constructed twice, so the raw texts differ only by the counter
 *       ({@link #refusalTextIsFreeOfProcessCounters}).
 * </ul>
 *
 * Neither case depends on some row being refused, so neither can pass vacuously.
 */
@Tag("dsp")
class OpenVinoNodeNameDeterminismTest {

  /** A name compileIslandModel gives a node: {@code <Type>#<i>}, or {@code <Type>#<p>/<b>#<i>} inside a body. */
  private static final Pattern PLACE_NAME = Pattern.compile("[A-Za-z][A-Za-z0-9]*#[0-9]+(?:/[0-9]+#[0-9]+)*");

  /**
   * OpenVINO's default node name at a node-name position: after {@code <Type>/} (the register refusal's live list),
   * {@code node=}, {@code friendly_name '} or {@code <opset>::<Type> } (OpenVINO's node description). These are the
   * positions OpenVinoGraphBackend::withoutProcessNodeCounters rewrites.
   */
  private static final Pattern PROCESS_NODE_COUNTER =
      Pattern.compile(
          "(?:(?<=node=)|(?<=friendly_name ')|(?<=[A-Za-z0-9_]/)|(?<=::[A-Za-z0-9_]{1,128} ))"
              + "[A-Z][A-Za-z0-9]*_[0-9]+(?![A-Za-z0-9_])");

  /** One part of compileIslandModel's OPENVINO_MODEL_NODE_NAMES event, as the JSON report carries it. */
  private static final Pattern NODE_NAMES =
      Pattern.compile("OPENVINO_MODEL_NODE_NAMES model=(\\w+) nodes=(\\d+) \\[part (\\d+)/(\\d+)\\]: ([^\"]*)");

  private static final Pattern SELF_CHECK =
      Pattern.compile(
          "^OPENVINO_REFUSAL_NAMES_SELF_CHECK (OK|FAIL) trigger=(\\S+) refused=([01]) named=(\\d+) rawDiffers=([01])"
              + " reportedEqual=([01]) counterFree=([01]) reported=(.*)$",
          Pattern.MULTILINE);

  /** One model's reported names: its label, its node count and the parts concatenated. */
  private static final class ReportedModel {
    final String label;
    final int nodes;
    final StringBuilder names = new StringBuilder();

    ReportedModel(String label, int nodes) {
      this.label = label;
      this.nodes = nodes;
    }
  }

  /** Every complete OPENVINO_MODEL_NODE_NAMES list in {@code json}, in order. */
  private static List<ReportedModel> reportedModels(String json) {
    List<ReportedModel> models = new ArrayList<>();
    ReportedModel open = null;
    Matcher part = NODE_NAMES.matcher(json);
    while (part.find()) {
      int index = Integer.parseInt(part.group(3));
      int parts = Integer.parseInt(part.group(4));
      if (index == 1) open = new ReportedModel(part.group(1), Integer.parseInt(part.group(2)));
      if (open == null) continue;
      open.names.append(part.group(5));
      if (index == parts) {
        models.add(open);
        open = null;
      }
    }
    return models;
  }

  /**
   * A fresh FLOAT island pinned to OpenVINO, compiled under DSP_DIAG COMPILE: every model compileIslandModel was
   * handed names each of its nodes by its place, and the names are distinct.
   */
  @Test
  void compiledModelNamesEveryNodeByPlace() {
    LaneUnderTest lane = LaneUnderTest.OPENVINO;
    lane.requireRunnable();
    boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
    int mask = Nd4j.getNativeOps().dspDiagGetEnabledMask();
    int level = Nd4j.getNativeOps().dspDiagGetLevel();
    LaneUnderTest.LanePin pin = null;
    try (SameDiff sd = SameDiff.create();
        INDArray x = Nd4j.linspace(DataType.FLOAT, -3.0, 0.5, 21).reshape(3, 7)) {
      SDVariable in = sd.placeHolder("x", DataType.FLOAT, 3, 7);
      SDVariable out = in.mul(2.5).add(1.25);
      sd.updateVariableNameAndReference(out, "out");
      sd.setOutputs("out");
      InferenceSession.setDynamicShapePlanEnabled(true);
      sd.setDspAutoCompileEnabled(true);
      sd.setDspNativeAutoCompileEnabled(true);
      DspDiagnostics.setCategories(DspDiagnostics.COMPILE);
      DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
      DspDiagnostics.clear();
      pin = lane.pinBeforeFirstCompile(sd, "node names");
      sd.output(Collections.singletonMap("x", x), "out");
      List<ReportedModel> models = reportedModels(DspDiagnostics.getJsonReport());
      assertFalse(models.isEmpty(), "no OPENVINO_MODEL_NODE_NAMES event: no model reached compileIslandModel");
      for (ReportedModel model : models) {
        String[] names = model.names.toString().split(",");
        assertEquals(model.nodes, names.length, model.label + ": node count differs from the names listed");
        Set<String> seen = new HashSet<>();
        for (String name : names) {
          assertTrue(PLACE_NAME.matcher(name).matches(), model.label + ": node named '" + name + "', not by place");
          assertTrue(seen.add(name), model.label + ": two nodes named '" + name + "'");
        }
      }
    } finally {
      if (pin != null) pin.close();
      DspDiagnostics.clear();
      DspDiagnostics.setCategories(mask);
      DspDiagnostics.setLevel(level);
      InferenceSession.setDynamicShapePlanEnabled(dsp);
    }
  }

  /**
   * The native self-check of withoutProcessNodeCounters: an invalid v1::Select constructed twice is refused twice by
   * OpenVINO's own validation, with raw texts that name default nodes and differ by their counters, and the reported
   * texts are equal and name no default node.
   */
  @Test
  void refusalTextIsFreeOfProcessCounters() {
    LaneUnderTest.OPENVINO.requireRunnable();
    String report = Nd4j.getNativeOps().openVinoIslandPrecisionSelfCheckReport();
    assertNotNull(report, "openVinoIslandPrecisionSelfCheckReport returned no report");
    Matcher check = SELF_CHECK.matcher(report);
    assertTrue(check.find(), "no OPENVINO_REFUSAL_NAMES_SELF_CHECK line in: " + report);
    String line = check.group(0);
    assertEquals("1", check.group(3), "the trigger was not refused: " + line);
    assertTrue(Integer.parseInt(check.group(4)) > 0, "the raw refusal named no default node: " + line);
    assertEquals("1", check.group(5), "both constructions gave one raw text, so no counter was exercised: " + line);
    assertEquals("1", check.group(6), "the reported texts differ between constructions: " + line);
    assertEquals("1", check.group(7), "the reported text still names a default node: " + line);
    String reported = check.group(8);
    assertTrue(reported.contains("friendly_name 'Select_~1'"), "the Select is not renumbered: " + line);
    Matcher counter = PROCESS_NODE_COUNTER.matcher(reported);
    assertFalse(counter.find(), () -> "reported text names '" + counter.group() + "': " + line);
    assertEquals("OK", check.group(1), line);
  }
}
