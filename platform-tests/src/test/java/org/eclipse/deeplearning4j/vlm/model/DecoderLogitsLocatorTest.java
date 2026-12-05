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

package org.eclipse.deeplearning4j.vlm.model;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

/**
 * {@link DecoderLogitsLocator} finds the variable a decoder's last-position logits output was selected from.
 *
 * <p>The graphs below are only built, never run: the locator reads the graph's ops and variables. They mirror the
 * shapes real decoders have: a head that produces the logits of every position followed by a {@code slice} of the
 * last one (the variable ahead of the slice is the answer), the same behind a {@code squeeze} and a {@code cast}, a
 * {@code gather} of the last position, and the shapes that have no answer - a decoder whose head sees only the last
 * position's hidden state (no full-sequence logits exist in the graph), one whose logits are not selected from
 * anything, and a selection from a placeholder.</p>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
@Tag("vlm")
public class DecoderLogitsLocatorTest extends BaseNd4jTestWithBackends {

    private static SDVariable hidden(SameDiff sd) {
        return sd.placeHolder("hidden", DataType.FLOAT, -1, -1, 4);
    }

    /** The per-position "head": {@code [batch, seq, 4]} in, {@code [batch, seq, 4]} out, named {@code logits_all}. */
    private static SDVariable head(SameDiff sd, SDVariable hidden) {
        return sd.math.abs(hidden).neg("logits_all");
    }

    /** The last position of {@code x} ({@code [batch, seq, width]}) as {@code [batch, 1, width]}, by a {@code slice}. */
    private static SDVariable lastPosition(String name, SDVariable x) {
        SameDiff sd = x.getSameDiff();
        SDVariable zero = sd.constant(Nd4j.scalar(DataType.INT64, 0L));
        SDVariable one = sd.constant(Nd4j.scalar(DataType.INT64, 1L));
        SDVariable batch = sd.sizeAt(x, 0);
        SDVariable last = sd.sizeAt(x, 1).sub(one);
        SDVariable width = sd.sizeAt(x, 2);
        SDVariable begin = sd.stack(name + "_begin", 0, zero, last, zero);
        SDVariable size = sd.stack(name + "_size", 0, batch, one, width);
        return sd.slice(name, x, begin, size);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testASliceOfTheHeadsOutputGivesTheHeadsOutput(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        lastPosition("logits", head(sd, hidden(sd)));
        sd.setOutputs("logits");
        assertEquals("logits_all", DecoderLogitsLocator.findFullSequenceLogitsName(sd, "logits"));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testASqueezeBehindTheSliceIsWalkedThrough(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable last = lastPosition("last", head(sd, hidden(sd)));
        sd.squeeze("logits", last, 1);
        sd.setOutputs("logits");
        assertEquals("logits_all", DecoderLogitsLocator.findFullSequenceLogitsName(sd, "logits"));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testCastsAroundTheSliceAreWalkedThroughAndTheSlicesDirectInputIsTheAnswer(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable asDouble = head(sd, hidden(sd)).castTo(DataType.DOUBLE);
        SDVariable last = lastPosition("last", asDouble);
        last.castTo("logits", DataType.FLOAT);
        sd.setOutputs("logits");
        // the variable the slice reads, not the head's own output one cast further up
        assertEquals(asDouble.name(), DecoderLogitsLocator.findFullSequenceLogitsName(sd, "logits"));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAGatherOfTheLastPositionGivesTheGatheredInput(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable all = head(sd, hidden(sd));
        SDVariable lastIndex = sd.sizeAt(all, 1).sub(sd.constant(Nd4j.scalar(DataType.INT64, 1L)));
        sd.gather("logits", all, lastIndex, 1);
        sd.setOutputs("logits");
        assertEquals("logits_all", DecoderLogitsLocator.findFullSequenceLogitsName(sd, "logits"));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testAHeadOverAlreadySlicedHiddenStatesHasNoAnswer(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        // the slice is ahead of the head: no variable holds the logits of the other positions
        SDVariable lastHidden = lastPosition("hidden_last", hidden(sd));
        sd.math.abs(lastHidden).neg("logits");
        sd.setOutputs("logits");
        assertNull(DecoderLogitsLocator.findFullSequenceLogitsName(sd, "logits"));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testALogitsOutputThatIsNotSelectedFromAnythingHasNoAnswer(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        head(sd, hidden(sd));
        sd.setOutputs("logits_all");
        assertNull(DecoderLogitsLocator.findFullSequenceLogitsName(sd, "logits_all"));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testASelectionFromAPlaceholderHasNoAnswer(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        // a placeholder is an input, not logits a pass computes
        lastPosition("logits", hidden(sd));
        sd.setOutputs("logits");
        assertNull(DecoderLogitsLocator.findFullSequenceLogitsName(sd, "logits"));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testUnknownAndMissingNamesHaveNoAnswer(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        lastPosition("logits", head(sd, hidden(sd)));
        sd.setOutputs("logits");
        assertNull(DecoderLogitsLocator.findFullSequenceLogitsName(sd, "no_such_variable"));
        assertNull(DecoderLogitsLocator.findFullSequenceLogitsName(sd, null));
        assertNull(DecoderLogitsLocator.findFullSequenceLogitsName(null, "logits"));
    }
}
