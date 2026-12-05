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
package org.nd4j.linalg.api.ops.contract;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Set;
import lombok.Getter;
import org.nd4j.linalg.api.buffer.DataType;

/**
 * One dtype variant of a {@code KernelSpecContract} row's native contract (libnd4j
 * {@code KernelTypeSignature}, {@code KernelSpec.h}): the per-input accepted dtype sets, whether
 * every input must share one dtype, the output dtype set and the rule relating it to the inputs,
 * the compute domain the body evaluates in, which input positions are predicates/indices rather
 * than widened operands, and whether the signature's body is this variant's proven equation.
 *
 * <p>{@link #accepts(DataType...)} mirrors libnd4j's own admission predicate exactly
 * (KernelLaneCoverage.cpp's {@code signatureCovers} / {@code kernelCoverageProbeOutputType}): a
 * call is covered when every input position falls inside this signature's own declared mask and,
 * when {@link #isSameInputTypes()}, every input shares input 0's dtype.
 */
@Getter
public final class OpSignature {
  /** One accepted-dtype set per input position, in input order. */
  private final List<Set<DataType>> inputs;
  /** True when every input must carry one shared dtype (input 0's). */
  private final boolean sameInputTypes;
  /** The output dtype set; how it relates to the inputs is {@link #getOutputRule()}. */
  private final Set<DataType> output;
  /** {@code "SAME_AS_INPUT0"} or {@code "ANY_IN_MASK"} (libnd4j {@code KernelOutputRule}). */
  private final String outputRule;
  /** The arithmetic domain the body evaluates in (libnd4j {@code KernelComputeType}). */
  private final String compute;
  /** True when {@code output} is pinned independently of the body's own working storage type. */
  private final boolean independentOutputType;
  /** True when this variant's body is a proven description of its equation. */
  private final boolean bodyDescribes;
  /** 0-based input positions read raw as predicates (never widened to the compute type). */
  private final Set<Integer> predicateInputs;
  /** 0-based input positions read as coordinate/index operands (never widened). */
  private final Set<Integer> indexInputs;
  /** Authoring note, diagnostic only. */
  private final String note;

  OpSignature(
      List<Set<DataType>> inputs,
      boolean sameInputTypes,
      Set<DataType> output,
      String outputRule,
      String compute,
      boolean independentOutputType,
      boolean bodyDescribes,
      Set<Integer> predicateInputs,
      Set<Integer> indexInputs,
      String note) {
    this.inputs = Collections.unmodifiableList(inputs);
    this.sameInputTypes = sameInputTypes;
    this.output = Collections.unmodifiableSet(output);
    this.outputRule = outputRule;
    this.compute = compute;
    this.independentOutputType = independentOutputType;
    this.bodyDescribes = bodyDescribes;
    this.predicateInputs = Collections.unmodifiableSet(predicateInputs);
    this.indexInputs = Collections.unmodifiableSet(indexInputs);
    this.note = note;
  }

  public boolean isSameAsInput0() {
    return "SAME_AS_INPUT0".equals(outputRule);
  }

  /**
   * This variadic-family signature widened to {@code arity} inputs: every position past the ones
   * the signature states carries the family's last position's mask, which is how a variadic fold
   * (libnd4j {@code variadicSignatures}) extends -- one shared per-position type for every
   * same-position input. Returns this signature when it already has {@code arity} inputs.
   */
  OpSignature atArity(int arity) {
    if (inputs.isEmpty() || arity <= inputs.size()) return this;
    List<Set<DataType>> widened = new ArrayList<>(inputs);
    Set<DataType> last = inputs.get(inputs.size() - 1);
    while (widened.size() < arity) widened.add(last);
    return new OpSignature(
        widened,
        sameInputTypes,
        output,
        outputRule,
        compute,
        independentOutputType,
        bodyDescribes,
        predicateInputs,
        indexInputs,
        note);
  }

  /**
   * True when this signature covers a call whose concrete, per-position input dtypes are
   * {@code concreteInputs}: every position's dtype falls inside this signature's own declared
   * mask for that position, and, when {@link #isSameInputTypes()}, every position shares input
   * 0's dtype. Mirrors libnd4j's {@code signatureCovers} predicate exactly.
   */
  public boolean accepts(DataType... concreteInputs) {
    if (inputs.isEmpty() || concreteInputs == null || inputs.size() > concreteInputs.length) return false;
    for (int i = 0; i < inputs.size(); i++) {
      if (!inputs.get(i).contains(concreteInputs[i])) return false;
      if (sameInputTypes && concreteInputs[i] != concreteInputs[0]) return false;
    }
    return true;
  }
}
