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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Witness for U3-loss automatic VALUE-input widening on top of U2 (ValueInputDtypeGuard):
 * verifies integer and mixed-float operands across cosine_distance_loss(_grad),
 * mean_pairwssqerr_loss(_grad), contrastive_loss(_grad), feature_distillation_loss(_grad),
 * softmax_cross_entropy_loss(_grad), and log_poisson_loss(_grad).
 *
 * <p>Each case checks every output's dtype against the native shape contract and compares output
 * values against running the same op on operands cast up to the widened floating compute join
 * and rounding each narrower floating output once.
 */
@NativeTag
public class LossAutoWideningDtypeTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void lossOpsWidenIntegerAndMixedFloatInputs(Nd4jBackend backend) {
        DataType defaultFloat = Nd4j.defaultFloatingPointType();
        List<String> failures = new ArrayList<>();

        // 1. cosine_distance_loss & cosine_distance_loss_grad: integer and mixed-float (HALF + FLOAT)
        checkOp("cosine_distance_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{1, 2, 3}, {2, -1, 1}}),
                        Nd4j.createFromArray(new int[] {2}),
                        Nd4j.createFromArray(new int[][] {{2, 1, 0}, {1, 2, -1}})
                },
                new long[] {1, 1}, new Double[0],
                defaultFloat, new DataType[] {defaultFloat}, failures);
        checkOp("cosine_distance_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{0.5f, 0.25f, -0.5f}, {0.75f, -0.25f, 0.5f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[] {1.5f}),
                        Nd4j.createFromArray(new float[][] {{0.25f, 0.75f, 0.5f}, {-0.5f, 0.5f, 0.25f}})
                },
                new long[] {0, 1}, new Double[0],
                DataType.FLOAT, new DataType[] {DataType.HALF}, failures);
        checkOp("cosine_distance_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{1, 2, 3}, {2, -1, 1}}),
                        Nd4j.createFromArray(new int[] {2}),
                        Nd4j.createFromArray(new int[][] {{2, 1, 0}, {1, 2, -1}})
                },
                new long[] {2, 1}, new Double[0],
                defaultFloat, new DataType[] {defaultFloat, defaultFloat, defaultFloat}, failures);
        checkOp("cosine_distance_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{0.5f, 0.25f, -0.5f}, {0.75f, -0.25f, 0.5f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[] {1.5f}),
                        Nd4j.createFromArray(new float[][] {{0.25f, 0.75f, 0.5f}, {-0.5f, 0.5f, 0.25f}})
                },
                new long[] {2, 1}, new Double[0],
                DataType.FLOAT, new DataType[] {DataType.HALF, DataType.HALF, DataType.HALF}, failures);

        // 2. mean_pairwssqerr_loss (mode 0 shape-fn outType bug + mode 2) & _grad
        checkOp("mean_pairwssqerr_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{1, 3, 2}, {4, 1, 5}}),
                        Nd4j.createFromArray(new int[] {1}),
                        Nd4j.createFromArray(new int[][] {{2, 1, 4}, {1, 3, 2}})
                },
                new long[] {0}, new Double[0],
                defaultFloat, new DataType[] {defaultFloat}, failures);
        checkOp("mean_pairwssqerr_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{1, 3, 2}, {4, 1, 5}}),
                        Nd4j.createFromArray(new int[] {2}),
                        Nd4j.createFromArray(new int[][] {{2, 1, 4}, {1, 3, 2}})
                },
                new long[] {2}, new Double[0],
                defaultFloat, new DataType[] {defaultFloat}, failures);
        checkOp("mean_pairwssqerr_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{1.0f, 3.0f, 2.0f}, {4.0f, 1.0f, 5.0f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[] {1.5f}),
                        Nd4j.createFromArray(new float[][] {{2.0f, 1.0f, 4.0f}, {1.0f, 3.0f, 2.0f}})
                },
                new long[] {2}, new Double[0],
                DataType.FLOAT, new DataType[] {DataType.HALF}, failures);
        checkOp("mean_pairwssqerr_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{1, 3, 2}, {4, 1, 5}}),
                        Nd4j.createFromArray(new int[] {2}),
                        Nd4j.createFromArray(new int[][] {{2, 1, 4}, {1, 3, 2}})
                },
                new long[] {2}, new Double[0],
                defaultFloat, new DataType[] {defaultFloat, defaultFloat, defaultFloat}, failures);
        checkOp("mean_pairwssqerr_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{1.0f, 3.0f, 2.0f}, {4.0f, 1.0f, 5.0f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[] {1.5f}),
                        Nd4j.createFromArray(new float[][] {{2.0f, 1.0f, 4.0f}, {1.0f, 3.0f, 2.0f}})
                },
                new long[] {2}, new Double[0],
                DataType.FLOAT, new DataType[] {DataType.HALF, DataType.HALF, DataType.HALF}, failures);

        // 3. contrastive_loss & contrastive_loss_grad: mixed-float (HALF + FLOAT)
        checkOp("contrastive_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{0.6f, 0.8f}, {0.8f, -0.6f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[][] {{0.8f, 0.6f}, {0.6f, -0.8f}})
                },
                new long[0], new Double[] {1.0},
                DataType.FLOAT, new DataType[] {DataType.HALF}, failures);
        checkOp("contrastive_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{0.6f, 0.8f}, {0.8f, -0.6f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[][] {{0.8f, 0.6f}, {0.6f, -0.8f}})
                },
                new long[0], new Double[] {1.0},
                DataType.FLOAT, new DataType[] {DataType.HALF, DataType.FLOAT}, failures);

        // 4. feature_distillation_loss & feature_distillation_loss_grad: integer and mixed-float
        checkOp("feature_distillation_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{1, 2, 3}, {4, 5, 6}}),
                        Nd4j.createFromArray(new int[][] {{2, 1, 4}, {3, 6, 5}})
                },
                new long[0], new Double[0],
                defaultFloat, new DataType[] {defaultFloat}, failures);
        checkOp("feature_distillation_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[][] {{1.5f, 2.5f, 2.0f}, {3.5f, 4.5f, 5.5f}})
                },
                new long[0], new Double[0],
                DataType.FLOAT, new DataType[] {DataType.HALF}, failures);
        checkOp("feature_distillation_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{1, 2, 3}, {4, 5, 6}}),
                        Nd4j.createFromArray(new int[][] {{2, 1, 4}, {3, 6, 5}})
                },
                new long[0], new Double[0],
                defaultFloat, new DataType[] {defaultFloat, defaultFloat}, failures);
        checkOp("feature_distillation_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[][] {{1.5f, 2.5f, 2.0f}, {3.5f, 4.5f, 5.5f}})
                },
                new long[0], new Double[0],
                DataType.FLOAT, new DataType[] {DataType.HALF, DataType.FLOAT}, failures);

        // 5. softmax_cross_entropy_loss (mode 0 shape-fn outType + mode 2) & _grad: integer and mixed-float
        checkOp("softmax_cross_entropy_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{1, 2, 0}, {0, 1, 2}}),
                        Nd4j.createFromArray(new int[] {1}),
                        Nd4j.createFromArray(new int[][] {{0, 1, 0}, {0, 0, 1}})
                },
                new long[] {0}, new Double[] {0.0},
                defaultFloat, new DataType[] {defaultFloat}, failures);
        checkOp("softmax_cross_entropy_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{0.5f, 1.5f, -0.5f}, {-0.5f, 0.25f, 1.25f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[] {1.25f}),
                        Nd4j.createFromArray(new float[][] {{0.1f, 0.8f, 0.1f}, {0.2f, 0.2f, 0.6f}})
                },
                new long[] {2}, new Double[] {0.0},
                DataType.FLOAT, new DataType[] {DataType.HALF}, failures);
        checkOp("softmax_cross_entropy_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{1, 2, 0}, {0, 1, 2}}),
                        Nd4j.createFromArray(new int[] {1}),
                        Nd4j.createFromArray(new int[][] {{0, 1, 0}, {0, 0, 1}})
                },
                new long[] {2}, new Double[] {0.0},
                defaultFloat, new DataType[] {defaultFloat, defaultFloat, defaultFloat}, failures);
        checkOp("softmax_cross_entropy_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{0.5f, 1.5f, -0.5f}, {-0.5f, 0.25f, 1.25f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[] {1.25f}),
                        Nd4j.createFromArray(new float[][] {{0.1f, 0.8f, 0.1f}, {0.2f, 0.2f, 0.6f}})
                },
                new long[] {2}, new Double[] {0.0},
                DataType.FLOAT, new DataType[] {DataType.HALF, DataType.HALF, DataType.HALF}, failures);

        // 6. log_poisson_loss & log_poisson_loss_grad: integer and mixed-float (HALF + FLOAT)
        checkOp("log_poisson_loss",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{0.25f, 0.5f}, {-0.25f, 0.75f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[] {1.5f}),
                        Nd4j.createFromArray(new float[][] {{1.0f, 2.0f}, {0.5f, 1.5f}})
                },
                new long[] {2, 0}, new Double[0],
                DataType.FLOAT, new DataType[] {DataType.HALF}, failures);
        checkOp("log_poisson_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new int[][] {{0, 1}, {1, 0}}),
                        Nd4j.createFromArray(new int[] {2}),
                        Nd4j.createFromArray(new int[][] {{1, 2}, {2, 1}})
                },
                new long[] {2, 0}, new Double[0],
                defaultFloat, new DataType[] {defaultFloat, defaultFloat, defaultFloat}, failures);
        checkOp("log_poisson_loss_grad",
                new INDArray[] {
                        Nd4j.createFromArray(new float[][] {{0.25f, 0.5f}, {-0.25f, 0.75f}}).castTo(DataType.HALF),
                        Nd4j.createFromArray(new float[] {1.5f}),
                        Nd4j.createFromArray(new float[][] {{1.0f, 2.0f}, {0.5f, 1.5f}})
                },
                new long[] {2, 0}, new Double[0],
                DataType.FLOAT, new DataType[] {DataType.HALF, DataType.HALF, DataType.HALF}, failures);

        if (!failures.isEmpty()) {
            fail(failures.size() + " loss auto-widening failures:\n" + String.join("\n", failures));
        }
    }

    private static void checkOp(String opName, INDArray[] inputs, long[] iArgs, Double[] tArgs,
                                DataType computeType, DataType[] expectedOutputTypes, List<String> failures) {
        StringBuilder label = new StringBuilder(opName).append(" [");
        for (int i = 0; i < inputs.length; i++) {
            if (i > 0) label.append(", ");
            label.append(inputs[i].dataType());
        }
        label.append("]");
        String context = label.toString();

        INDArray[] oracleInputs = new INDArray[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            oracleInputs[i] = inputs[i].dataType() == computeType ? inputs[i] : inputs[i].castTo(computeType);
        }

        INDArray[] actual;
        INDArray[] oracle;
        try {
            actual = Nd4j.exec(DynamicCustomOp.builder(opName)
                    .addInputs(inputs)
                    .addIntegerArguments(iArgs)
                    .addFloatingPointArguments(tArgs)
                    .build());
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + e.getMessage());
            return;
        }
        try {
            oracle = Nd4j.exec(DynamicCustomOp.builder(opName)
                    .addInputs(oracleInputs)
                    .addIntegerArguments(iArgs)
                    .addFloatingPointArguments(tArgs)
                    .build());
        } catch (RuntimeException e) {
            failures.add(context + " (oracle): threw " + e.getMessage());
            return;
        }
        if (actual.length != expectedOutputTypes.length) {
            failures.add(context + ": got " + actual.length + " outputs, expected " + expectedOutputTypes.length);
            return;
        }
        for (int k = 0; k < actual.length; k++) {
            if (actual[k].dataType() != expectedOutputTypes[k]) {
                failures.add(context + ": output " + k + " dtype " + actual[k].dataType()
                        + ", expected " + expectedOutputTypes[k]);
                continue;
            }
            INDArray expected = oracle[k].dataType() == expectedOutputTypes[k]
                    ? oracle[k]
                    : oracle[k].castTo(expectedOutputTypes[k]);
            if (!actual[k].equalsWithEps(expected, 1e-3)) {
                failures.add(context + ": output " + k + " mismatch: actual=" + actual[k] + " expected=" + expected);
            }
        }
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
