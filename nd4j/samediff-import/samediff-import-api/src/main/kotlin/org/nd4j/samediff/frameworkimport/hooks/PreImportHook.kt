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
package org.nd4j.samediff.frameworkimport.hooks

import org.nd4j.autodiff.samediff.SDVariable
import org.nd4j.autodiff.samediff.SameDiff
import org.nd4j.autodiff.samediff.internal.SameDiffOp
import org.nd4j.ir.OpNamespace
import org.nd4j.samediff.frameworkimport.ImportGraph
import org.nd4j.samediff.frameworkimport.hooks.annotations.HookResult
import org.nd4j.samediff.frameworkimport.registry.OpMappingRegistry
import org.nd4j.shade.protobuf.GeneratedMessageV3
import org.nd4j.shade.protobuf.ProtocolMessageEnum

/**
 * The hook fore preprocessing
 * model import contexts.
 * Can be used to implement custom import flows
 * if an [MappingProcess] can't be defined for the op.
 *
 * @author Adam Gibson
 */
interface PreImportHook {

    fun preProcess(
        op: SameDiffOp,
        sd: SameDiff,
        attributes: Map<String, Any>,
        descriptor: OpNamespace.OpDescriptor,
        outputNames: List<String>,
        isFinalOutput: Boolean,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>

    ): HookResult {
        val ret =  HookResult(outputVariables = handleOutputs(
            outputNames,
            sd,
            op,
            attributes,
            mappingRegistry,
            importGraph,dynamicVariables
        ),
            proceedWithInit = false)
        //override old op (rename each multi-output creator at most once so sibling outputs never dangle)
        val renamedCreators = java.util.IdentityHashMap<org.nd4j.autodiff.functions.DifferentialFunction, Boolean>()
        ret.outputVariables.entries.forEach { entry ->
            //relative to each op's creator rename the relevant op to match the output variable name
            //this will compensate for each variable
            val op = entry.value[0].creator
            if (renamedCreators.putIfAbsent(op, true) == null) {
                val oldName = op.ownName
                if (oldName != entry.key) {
                    if (sd.ops.containsKey(entry.key)) {
                        PreImportHook.vacateOpNameCollision(sd, entry.key)
                    }
                    val renameOp = sd.ops.remove(oldName)
                    op.ownName = entry.key
                    if (renameOp != null) {
                        renameOp.name = entry.key
                        sd.ops[entry.key] = renameOp
                        renameOp.outputsOfOp?.forEach { outVarName ->
                            val outV = sd.variables[outVarName]
                            if (outV != null && outV.outputOfOp == oldName) {
                                outV.outputOfOp = entry.key
                            }
                        }
                    }
                    sd.variables.values.forEach { variable ->
                        val inputsForOp = variable.inputsForOp
                        if (inputsForOp != null) {
                            for (i in 0 until inputsForOp.size) {
                                if (inputsForOp[i] == oldName) {
                                    inputsForOp[i] = entry.key
                                }
                            }
                        }
                    }
                }
            }
            val opVar = sd.variables[entry.value[0].name()]
            opVar!!.outputOfOp = op.ownName
        }

        return ret
    }

    fun handleOutputs(
        outputNames: List<String>,
        sd: SameDiff,
        op: SameDiffOp,
        attributes: Map<String, Any>,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String,List<SDVariable>> {
        outputNames.forEach { outputVarName ->
            if (outputVarName != null) {
                val existingVar = sd.variables[outputVarName]
                if (existingVar != null && existingVar.outputOfOp != null) {
                    // Preserve internal intermediates created by earlier PreImportHooks (whose auto-generated
                    // SameDiff names like add_125/cast_607 can collide with later IR tensor names) by renaming
                    // them out of the way instead of deleting or overwriting them.
                    PreImportHook.vacateVariableNameCollision(sd, outputVarName)
                } else if (existingVar != null) {
                    sd.variables.remove(outputVarName)
                }
                if (sd.ops.containsKey(outputVarName)) {
                    PreImportHook.vacateOpNameCollision(sd, outputVarName)
                }
            }
        }

        op.outputsOfOp = outputNames

        return doImport(sd, attributes, outputNames, op, mappingRegistry, importGraph, dynamicVariables)
    }

    companion object {
        private val collisionCounter = java.util.concurrent.atomic.AtomicLong(0)

        /**
         * Rename a pre-existing op-produced SameDiff variable whose auto-generated name collides with
         * an upcoming IR graph output tensor name, preserving all producer/consumer graph edges.
         */
        @JvmStatic
        fun vacateVariableNameCollision(sd: SameDiff, targetVarName: String) {
            val existing = sd.variables[targetVarName] ?: return
            if (existing.outputOfOp == null) return
            var altName: String
            do {
                altName = "__import_internal_${targetVarName}_${collisionCounter.incrementAndGet()}"
            } while (sd.variables.containsKey(altName) || sd.ops.containsKey(altName))
            sd.renameVariable(targetVarName, altName)
        }

        /**
         * Rename a pre-existing SameDiff op whose key in {@code sd.ops} collides with an upcoming IR
         * node or output name, updating all input/output variable back-references.
         */
        @JvmStatic
        fun vacateOpNameCollision(sd: SameDiff, targetOpName: String) {
            val existingOp = sd.ops.remove(targetOpName) ?: return
            var altOpName: String
            do {
                altOpName = "__import_internal_op_${targetOpName}_${collisionCounter.incrementAndGet()}"
            } while (sd.ops.containsKey(altOpName) || sd.variables.containsKey(altOpName))
            existingOp.name = altOpName
            existingOp.op?.ownName = altOpName
            sd.ops[altOpName] = existingOp
            existingOp.inputsToOp?.forEach { inName ->
                val list = sd.variables[inName]?.inputsForOp
                if (list != null) {
                    for (i in 0 until list.size) {
                        if (list[i] == targetOpName) {
                            list[i] = altOpName
                        }
                    }
                }
            }
            existingOp.controlDeps?.forEach { cdName ->
                val list = sd.variables[cdName]?.controlDepsForOp
                if (list != null) {
                    for (i in 0 until list.size) {
                        if (list[i] == targetOpName) {
                            list[i] = altOpName
                        }
                    }
                }
            }
            existingOp.outputsOfOp?.forEach { outName ->
                val outVar = sd.variables[outName]
                if (outVar != null && outVar.outputOfOp == targetOpName) {
                    outVar.outputOfOp = altOpName
                }
            }
        }
    }

    fun doImport(
        sd: SameDiff,
        attributes: Map<String, Any>,
        outputNames: List<String>,
        op: SameDiffOp,
        mappingRegistry: OpMappingRegistry<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum, GeneratedMessageV3, GeneratedMessageV3>,
        importGraph: ImportGraph<GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, GeneratedMessageV3, ProtocolMessageEnum>,
        dynamicVariables: Map<String, GeneratedMessageV3>
    ): Map<String,List<SDVariable>>


}