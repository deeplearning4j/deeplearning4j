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


package org.nd4j.autodiff.samediff.optimize.optimizations;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.ArrayHolder;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.autodiff.samediff.optimize.OptimizationHelper;
import org.nd4j.autodiff.samediff.optimize.Optimizer;
import org.nd4j.common.function.Supplier;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.ArrayList;
import java.util.List;

@Slf4j
public class UnusedFunctionOptimizations extends BaseOptimizerSet {

    public static class RemoveUnusedConstants implements Optimizer {
        @Override
        public boolean checkAndApply(SameDiff sd, OptimizationHelper helper, SameDiffOp op, ArrayHolder constantArrays, ArrayHolder variablesArrays) {
            //TODO check this once _per graph_ not per op
            List<Variable> variables = new ArrayList<>(sd.getVariables().values());
            boolean anyRemoved = false;
            for(Variable v : variables){
                if(v.getVariable().getVariableType() == VariableType.CONSTANT){
                    List<String> inputFor = v.getInputsForOp();
                    if(inputFor == null || inputFor.isEmpty()){
                        //This constant isn't used...

                        // Skip constants that are registered graph outputs — removing
                        // them corrupts the graph output list.
                        List<String> graphOutputs = sd.outputs();
                        if (graphOutputs != null && graphOutputs.contains(v.getName())) {
                            continue;
                        }
                        // Preserve runtime sidecar metadata constants embedded in staged .sdz graphs
                        // (e.g. Qwen4 PLE n-gram hasher parameters and DFlash2 drafter metadata).
                        if (v.getName() != null
                                && (v.getName().startsWith("qwen4_ple_")
                                || v.getName().equals("dflash_meta"))) {
                            continue;
                        }
                        if (helper != null && helper.isInPlace()) {
                            List<INDArray> removed = constantArrays != null
                                    ? constantArrays.removeAllCopies(v.getName())
                                    : null;
                            sd.getVariables().remove(v.getName());
                            helper.updateVariable(v.getName(), null);
                            if (removed != null && !removed.isEmpty()) {
                                // Only force-release large non-scalar weight buffers (>= 4096 elements);
                                // small scalars/shape tensors may be backed by ND4J's global ConstantHandler cache.
                                List<INDArray> largeOnly = new ArrayList<>();
                                for (INDArray rem : removed) {
                                    if (rem != null && !rem.isScalar() && rem.length() >= 4096L) {
                                        largeOnly.add(rem);
                                    }
                                }
                                if (!largeOnly.isEmpty()) {
                                    OptimizationUtils.releaseIfUnreferenced(sd, largeOnly);
                                }
                            }
                        } else {
                            final INDArray arr = v.getVariable().getArr();
                            helper.arrayRecoveryFunction(v.getName(), new Supplier<INDArray>() {
                                @Override
                                public INDArray get() {
                                    return arr;
                                }
                            });
                            sd.getVariables().remove(v.getName());
                            // Update the helper cache so subsequent optimizers don't see
                            // the now-removed variable via helper.getVariable().
                            helper.updateVariable(v.getName(), null);
                        }
                        log.debug("Removed unused constant: {}", v.getName());
                        anyRemoved = true;
                    }
                }
            }
            return anyRemoved;
        }
    }

}
