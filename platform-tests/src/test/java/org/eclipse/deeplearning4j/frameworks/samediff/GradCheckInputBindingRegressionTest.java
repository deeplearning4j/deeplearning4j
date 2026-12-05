/*
 *  ******************************************************************************
 *  *
 *  * Licensed under the Apache License, Version 2.0 (the "License");
 *  * you may not use this file except in compliance with the License.
 *  * You may obtain a copy of the License at
 *  *
 *  *     http://www.apache.org/licenses/LICENSE-2.0
 *  *
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS,
 *  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  * See the License for the specific language governing permissions and
 *  * limitations under the License.
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Regression tests for the effective placeholder feed used by numerical gradient checks. */
public class GradCheckInputBindingRegressionTest extends BaseNd4jTestWithBackends {

    private DataType initialDataType;

    private static Stream<Nd4jBackend> backends() {
        return BACKENDS.stream();
    }

    @BeforeEach
    public void before() {
        initialDataType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialDataType);
    }

    @ParameterizedTest
    @MethodSource("backends")
    public void testAssociatedPlaceholderWithNullAndEmptyFeedMaps(Nd4jBackend backend) {
        try (INDArray bound = Nd4j.create(new double[]{1.25, -0.7});
             SameDiff sd = quadraticGraph(false)) {
            sd.associateArrayWithVariable(bound, "x");

            assertTrue(GradCheckUtil.checkGradients(sd, null), "Null feed map must use the bound placeholder");
            assertTrue(GradCheckUtil.checkGradients(sd, Collections.emptyMap()),
                    "Empty feed map must use the bound placeholder");
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    public void testExplicitFeedOverridesAssociatedPlaceholder(Nd4jBackend backend) {
        try (INDArray bound = Nd4j.create(new double[]{1.0, 2.0});
             INDArray override = Nd4j.create(new double[]{3.0, -4.0});
             SameDiff sd = quadraticGraph(false)) {
            sd.associateArrayWithVariable(bound, "x");
            Map<String, INDArray> feeds = Collections.singletonMap("x", override);

            assertEquals(25.0, sd.outputSingle(feeds, sd.getLossVariables().get(0)).getDouble(0), 1e-12,
                    "Explicit feed must override the associated placeholder value");
            assertTrue(GradCheckUtil.checkGradients(sd, feeds),
                    "Analytic and numerical gradients must use the same explicit override");
            assertEquals(1, feeds.size(), "The caller-owned map must not be modified");
            assertSame(override, feeds.get("x"), "The caller's explicit array must be retained");
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    public void testPartialFeedUsesExplicitAndOtherAssociatedPlaceholders(Nd4jBackend backend) {
        try (INDArray boundX = Nd4j.create(new double[]{0.4, -1.3});
             INDArray boundY = Nd4j.create(new double[]{1.7, 0.8});
             INDArray overrideX = Nd4j.create(new double[]{-0.9, 2.2});
             SameDiff sd = quadraticGraph(true)) {
            sd.associateArrayWithVariable(boundX, "x");
            sd.associateArrayWithVariable(boundY, "y");
            Map<String, INDArray> feeds = Collections.singletonMap("x", overrideX);

            assertTrue(GradCheckUtil.checkGradients(sd, feeds),
                    "A partial explicit feed must override x and retain the bound y value");
            assertEquals(1, feeds.size(), "The caller-owned partial map must not be modified");
            assertSame(overrideX, feeds.get("x"), "The caller's explicit array must be retained");
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    public void testExplicitNullFeedDoesNotFallBackToBoundArray(Nd4jBackend backend) {
        try (INDArray bound = Nd4j.create(new double[]{0.5, -1.5});
             SameDiff sd = quadraticGraph(false)) {
            sd.associateArrayWithVariable(bound, "x");
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", null);

            IllegalStateException error = assertThrows(IllegalStateException.class,
                    () -> GradCheckUtil.checkGradients(sd, feeds));
            assertTrue(error.getMessage().contains("Null input value supplied"),
                    "An explicit null feed must be rejected rather than replaced by the bound value");
        }
    }

    @ParameterizedTest
    @MethodSource("backends")
    public void testTrulyUnboundPlaceholderStillFails(Nd4jBackend backend) {
        try (SameDiff sd = quadraticGraph(false)) {
            IllegalStateException error = assertThrows(IllegalStateException.class,
                    () -> GradCheckUtil.checkGradients(sd, null));
            assertTrue(error.getMessage().contains("No input value supplied"),
                    "A placeholder without an explicit or associated value must remain an error");
        }
    }

    private static SameDiff quadraticGraph(boolean includeSecondPlaceholder) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 2);
        // SameDiff differentiates trainable VARIABLEs; their gradients must depend on the feed.
        SDVariable weights = sd.var("weights", Nd4j.ones(DataType.DOUBLE, 2));
        SDVariable loss = x.mul(x).mul(weights).sum();
        if (includeSecondPlaceholder) {
            SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 2);
            loss = loss.add(y.mul(y).mul(weights).sum());
        }
        loss.markAsLoss();
        return sd;
    }
}
