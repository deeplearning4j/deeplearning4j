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

package org.nd4j.autodiff.validation;

import lombok.Builder;
import lombok.Data;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.listeners.Listener;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.autodiff.samediff.internal.Variable;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.iter.NdIndexIterator;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;

import java.lang.reflect.Field;
import java.util.*;

@Slf4j
public class GradCheckUtil {

    public enum Subset {EVERY_N, RANDOM}

    public static final boolean DEFAULT_PRINT = false;
    public static final boolean DEFAULT_EXIT_FIRST_FAILURE = false;
    public static final boolean DEFAULT_DEBUG_MODE = false;
    public static final double DEFAULT_EPS = 1e-5;
    public static final double DEFAULT_MAX_REL_ERROR = 1e-5;
    public static final double DEFAULT_MIN_ABS_ERROR = 1e-6;

    public static boolean checkGradients(TestCase t) {
        return checkGradients(t.sameDiff(), t.placeholderValues(), t.gradCheckEpsilon(), t.gradCheckMaxRelativeError(), t.gradCheckMinAbsError(),
                t.gradCheckPrint(), t.gradCheckDefaultExitFirstFailure(), false, t.gradCheckDebugMode(), t.gradCheckSkipVariables(), t.gradCheckMask());
    }

    public static boolean checkGradients(SameDiff sd, Map<String,INDArray> placeholderValues, String... skipVariables){
        Set<String> skip = null;
        if(skipVariables != null){
            skip = new HashSet<>();
            Collections.addAll(skip, skipVariables);
        }
        return checkGradients(sd, placeholderValues, DEFAULT_EPS, DEFAULT_MAX_REL_ERROR, DEFAULT_MIN_ABS_ERROR, DEFAULT_PRINT, DEFAULT_EXIT_FIRST_FAILURE,
                false, DEFAULT_DEBUG_MODE, skip, null);
    }

    public static boolean checkGradients(SameDiff sd, Map<String,INDArray> placeholderValues, boolean print, boolean exitOnFirstFailure){
        return checkGradients(sd, placeholderValues, DEFAULT_EPS, DEFAULT_MAX_REL_ERROR, DEFAULT_MIN_ABS_ERROR, print, exitOnFirstFailure);
    }


    public static boolean checkGradients(SameDiff sd, Map<String,INDArray> placeholderValues, double eps, double maxRelError, double minAbsError, boolean print,
                                         boolean exitOnFirstFailure) {
        return checkGradients(sd, placeholderValues, eps, maxRelError, minAbsError, print, exitOnFirstFailure, false, DEFAULT_DEBUG_MODE, null, null);
    }

    public static boolean checkGradients(SameDiff sd, Map<String,INDArray> placeholderValues, double eps, double maxRelError, double minAbsError, boolean print,
                                         boolean exitOnFirstFailure, boolean skipValidation, boolean debugMode, Set<String> skipVariables, Map<String,INDArray> gradCheckMask) {
        return checkGradients(sd, placeholderValues, eps, maxRelError, minAbsError, print, exitOnFirstFailure, skipValidation, debugMode,
                skipVariables, gradCheckMask, -1, null);
    }

    public static boolean checkGradients(SameDiff sd, Map<String,INDArray> placeholderValues, double eps, double maxRelError, double minAbsError, boolean print,
                                         boolean exitOnFirstFailure, boolean skipValidation, boolean debugMode, Set<String> skipVariables, Map<String,INDArray> gradCheckMask,
                                         int maxPerParam, Subset subset) {

        boolean debugBefore = sd.isDebugMode();
        if(debugMode){
            sd.enableDebugMode();
        }

        //Validation sanity checks:
        if(!skipValidation) {
            validateInternalState(sd, true);
        }

        //Check data type:
        if(Nd4j.dataType() != DataType.DOUBLE) {
            throw new IllegalStateException("Data type must be set to double");
        }

        // Snapshot the feeds used by both analytic and numerical passes. SameDiff placeholder
        // associations are thread-local defaults; explicit entries override them without mutating
        // the caller's map. Supplying an explicit null is an error rather than a request to fall
        // back to a bound value.
        Map<String, INDArray> effectivePlaceholderValues = resolvePlaceholderValues(sd, placeholderValues);

        Set<String> fnOutputs = new HashSet<>();
        for(DifferentialFunction f : sd.ops()){
            for(SDVariable s : f.outputVariables()){
                fnOutputs.add(s.name());
            }
        }

        // Validate concrete inputs without materializing symbolic intermediates.
        for (Variable v : sd.getVariables().values()) {
            VariableType type = v.getVariable().getVariableType();
            if (type == VariableType.VARIABLE || type == VariableType.CONSTANT || type == VariableType.PLACEHOLDER) {
                inputValue(sd, v.getVariable(), effectivePlaceholderValues);
            }
        }

        //Do forward pass, check that output is a scalar:
        List<String> lossFnVariables = sd.getLossVariables();
        Preconditions.checkState(lossFnVariables != null && !lossFnVariables.isEmpty(), "Expected 1 or more loss function variables for gradient check, got %s", lossFnVariables);

        //TODO also check that all inputs are non-zero (otherwise: consider out = sum(x * y) with all x and y being 0
        // in this case, gradients of x and y are all 0 too

        // Request placeholder gradients explicitly: the default training graph prunes them.
        Set<String> requestedGradients = new HashSet<>();
        for (Variable v : sd.getVariables().values()) {
            VariableType type = v.getVariable().getVariableType();
            if (v.getVariable().dataType().isFPType()
                    && (type == VariableType.VARIABLE || type == VariableType.PLACEHOLDER)) {
                requestedGradients.add(v.getName());
            }
        }
        sd.createGradFunction(requestedGradients.toArray(new String[0]));

        //Collect variables to get gradients for - we want placeholders AND variables
        Set<String> varsNeedingGrads = new HashSet<>();
        // An FP variable with no floating point path to the loss gets no gradient variable from
        // createGradFunction, and SameDiff defines that as an exact zero gradient
        // (SameDiff#variableHasGradient: "no gradient" for floating point is "always 0"; e.g. an
        // input read only through size_at/shape). Its analytic gradient is that zero, and it is
        // still perturbed and checked numerically below, so a loss that does depend on it fails.
        Set<String> zeroGradVars = new HashSet<>();
        for(Variable v : sd.getVariables().values()) {
            if(v.getVariable().dataType().isFPType() && (v.getVariable().getVariableType() == VariableType.VARIABLE || v.getVariable().getVariableType() == VariableType.PLACEHOLDER)) {
                SDVariable g = sd.getGradForVariable(v.getName());
                if (g == null) {
                    zeroGradVars.add(v.getName());
                } else {
                    varsNeedingGrads.add(v.getName());
                }
            }
        }

        // The numerical loop below perturbs every checked input in place (putScalar) and
        // re-runs sd.output() on the SAME cached DSP plan. Declare all of them mutable
        // BEFORE the first gradient/output execution, so no plan (this instance's forward
        // plan or the "grad" function plan, which inherits the marks) ever classifies a
        // checked input as an immutable weight and freezes slots derived from it.
        // Marking is monotonic and idempotent; inputs already marked cost nothing.
        Set<String> perturbedInputs = new LinkedHashSet<>();
        Set<String> checkedVars = new LinkedHashSet<>(varsNeedingGrads);
        checkedVars.addAll(zeroGradVars);
        for (String name : checkedVars) {
            if (skipVariables == null || !skipVariables.contains(name)) {
                perturbedInputs.add(name);
            }
        }
        sd.markDynamicShapePlanInputsMutable(perturbedInputs);

        // Common random numbers: every forward pass (the analytic one and each +/- eps pass)
        // starts from the same framework RNG state, so stochastic ops (e.g. training-mode
        // dropout) draw identical values and the loss is one deterministic function.
        RngSnapshot rng = new RngSnapshot();
        Map<String,INDArray> gm = varsNeedingGrads.isEmpty() ? new HashMap<>()
                : sd.calculateGradients(effectivePlaceholderValues, varsNeedingGrads);

        Map<String,INDArray> grad = new HashMap<>();
        for (String name : zeroGradVars) {
            INDArray value = inputValue(sd, sd.getVariable(name), effectivePlaceholderValues);
            grad.put(name, Nd4j.zeros(value.dataType(), value.shape()));
        }
        for(SDVariable v : sd.variables()) {
            if (!varsNeedingGrads.contains(v.name())) {
                continue;
            }
            if(!v.hasGradient()) {
                //Skip non-fp variables, or variables that don't impact loss function value
                continue;
            }
            SDVariable g = sd.grad(v.name());
            if(g == null){
                throw new IllegalStateException("Null gradient variable for \"" + v.name() + "\"");
            }
            INDArray ga = gm.get(v.name());
            if(ga == null) {
                throw new IllegalStateException("Null gradient array encountered for variable: " + v.name());
            }
            INDArray value = inputValue(sd, v, effectivePlaceholderValues);
            if (!Arrays.equals(value.shape(), ga.shape())) {
                throw new IllegalStateException("Gradient shape does not match variable shape for variable \"" +
                        v.name() + "\": shape " + Arrays.toString(value.shape()) + " vs. gradient shape " +
                        Arrays.toString(ga.shape()));
            }
            grad.put(v.name(), ga.dup());
        }

        // Close the gradient map arrays only on GPU backends — we've dup'd what we need into `grad`.
        // On CPU, these arrays are internal SameDiff state references; closing them corrupts subsequent sd.output() calls.
        if(Nd4j.getBackend().usesCudaAbi()) {
            for(INDArray arr : gm.values()) {
                if(arr != null) arr.close();
            }
        }
        gm.clear();

        // No plan invalidation here or inside the perturbation loop. The forward plan is
        // compiled once and reused for every numerical forward pass:
        //  - every perturbed input was marked mutable above, so neither the forward nor the
        //    grad plan freezes slots derived from it (a plan compiled before this call is
        //    re-classified natively on its next execute: markExternalInputVariable unseals,
        //    drops frozen-constant/snapshot/capture state and re-runs frozen-constant detection);
        //  - a host putScalar ticks the buffer host-newer, and every native execute prepares
        //    (H2D) any external input whose device copy is not actual; marked inputs on another
        //    device go through the host-aware replica copy, and captured replays read them
        //    through staging buffers refreshed after that prepare.
        // Frozen refs taken by a sealed plan only block reallocation/migration of a buffer,
        // never the same-buffer H2D sync, so the grad plan's refs on shared weight buffers
        // cannot hide a perturbation (the forward plan takes the same refs when it seals).

        //Validate gradients for each variable:
        int totalNFailures = 0;
        int totalCount = 0;
        double maxError = 0.0;
        Random r = new Random(12345);
        for(SDVariable s : sd.variables()) {
            if (fnOutputs.contains(s.name()) || !s.dataType().isFPType()) {
                //This is not an input to the graph, or is not a floating point input (so can't be gradient checked)
                continue;
            }

            if(skipVariables != null && skipVariables.contains(s.name())){
                log.info("Grad check: skipping variable \"{}\"", s.name());
                continue;
            }

            if(s.dataType() != DataType.DOUBLE) {
                log.warn("DataType for variable {} is not double (is: {}) may cause precision issues in gradient checks", s.name(), s.dataType());
            }

            String name = s.name();
            if(!grad.containsKey(name)) {
                // No analytic gradient (e.g. an FP constant): there is nothing to compare, so
                // do not perturb it — two forward passes per element would be discarded anyway.
                log.warn("No gradient array for variable \"{}\" was found, skipping variable...", name);
                continue;
            }
            // Already marked before the first execution; idempotent safety net for an input
            // that only became gradient-bearing after that point.
            sd.markDynamicShapePlanInputsMutable(Collections.singleton(name));
            INDArray a = inputValue(sd, s, effectivePlaceholderValues);
            long n = a.length();
            if(print) {
                log.info("Starting test for variable \"{}\" with {} values", s.name(), n);
            }

            Iterator<long[]> iter;
            if(maxPerParam > 0 && subset != null && maxPerParam < a.length()) {
                //Subset case
                long[] shape = a.shape();
                List<long[]> l = new ArrayList<>();
                if(subset == Subset.RANDOM) {
                    Set<Integer> set = new HashSet<>();
                    while(set.size() < maxPerParam){
                        int next = r.nextInt((int)a.length());
                        set.add(next);
                    }
                    List<Integer> sorted = new ArrayList<>(set);
                    Collections.sort(sorted);

                    for(Integer i : sorted){
                        long[] pos = Shape.ind2subC(shape, i);
                        l.add(pos);
                    }
                } else {
                    //Every N
                    long everyN = n / maxPerParam;
                    long curr = 0;
                    while(curr < n) {
                        long[] pos = Shape.ind2subC(shape, curr);
                        l.add(pos);
                        curr += everyN;
                    }
                }
                iter = l.iterator();
            } else {
                //Standard case: do all parameters
                iter = new NdIndexIterator('c',a.shape());
            }

            INDArray varMask = (gradCheckMask == null ? null : gradCheckMask.get(s.name()));

            if(varMask != null) {
                Preconditions.checkState(a.equalShapes(varMask), "Variable \"%s\": Gradient check mask and array shapes must be equal: got %s vs. mask shape %s", s.name(), a.shape(), varMask.shape());
                Preconditions.checkState(varMask.dataType() == DataType.BOOL, "Variable \"%s\": Gradient check mask must be BOOLEAN datatype, got %s", s.name(), varMask.dataType());
            }

            int i = 0;
            while(iter.hasNext()) {
                long[] idx = iter.next();
                // strIdx is always computed — it's used in FAILED log messages regardless of print flag
                String strIdx = Arrays.toString(idx).replaceAll(" ","");

                boolean maskValue = (varMask == null || (varMask.getDouble(idx) != 0));
                if(!maskValue) {
                    //Skip this specific entry (masked out)
                    continue;
                }

                totalCount++;
                double orig = a.getDouble(idx);
                // The perturbation is an in-place host write to a mutable-marked input; the
                // reused DSP plan syncs it on the next execute (see the note above the loop).
                a.putScalar(idx, orig + eps);
                double scorePlus = 0.0;
                rng.restore();
                Map<String,INDArray> m = sd.output(effectivePlaceholderValues, lossFnVariables);
                for(INDArray arr : m.values()) {
                    scorePlus += arr.sumNumber().doubleValue();
                }
                // Close output arrays only on GPU backends — on CPU these are internal SameDiff state references
                // and closing them corrupts subsequent sd.output() calls in the gradient check loop.
                if(Nd4j.getBackend().usesCudaAbi()) {
                    for(INDArray arr : m.values()) {
                        if(arr != null) arr.close();
                    }
                }

                a.putScalar(idx, orig-eps);
                rng.restore();
                m = sd.output(effectivePlaceholderValues, lossFnVariables);
                double scoreMinus = 0.0;
                for(INDArray arr : m.values()) {
                    scoreMinus += arr.sumNumber().doubleValue();
                }
                if(Nd4j.getBackend().usesCudaAbi()) {
                    for(INDArray arr : m.values()) {
                        if(arr != null) arr.close();
                    }
                }

                a.putScalar(idx, orig);

                double numericalGrad = (scorePlus - scoreMinus) / (2 * eps);
                INDArray aGrad = grad.get(s.name());
                double analyticGrad = aGrad.getDouble(idx);

                if (Double.isInfinite(numericalGrad) || Double.isNaN(numericalGrad)) {
                    throw new IllegalStateException("Numerical gradient was " + numericalGrad + " (scorePlus=" + scorePlus + ", scoreMinus=" + scoreMinus + ") for variable \"" + name
                            + "\", parameter " + i + " of " + n + " (position: " + strIdx + ")");
                }
                if (Double.isInfinite(analyticGrad) || Double.isNaN(analyticGrad)) {
                    throw new IllegalStateException("Analytic (SameDiff) gradient was " + analyticGrad + " for variable \"" + name
                            + "\", parameter " + i + " of " + n + " (position: " + strIdx + ")");
                }


                double relError;
                //Only two zeros agree exactly. With one of them zero the relative error is 1, and only the minimum
                //absolute error below can pass it: an analytic gradient of 0 against a non-zero numerical one (a
                //gradient that was never computed) used to count as no error at all.
                if(numericalGrad == 0.0 && analyticGrad == 0.0) {
                    relError = 0.0;
                } else {
                    relError = Math.abs(analyticGrad - numericalGrad) / (Math.abs(Math.abs(analyticGrad) + Math.abs(numericalGrad)));
                }

                if (relError > maxError)
                    maxError = relError;

                if (relError > maxRelError || Double.isNaN(relError)) {
                    double absError = Math.abs(analyticGrad - numericalGrad);
                    if (absError < minAbsError) {
                        if(print) {
                            log.info("Param " + i + " (" + name + strIdx + ") passed: grad= " + analyticGrad
                                    + ", numericalGrad= " + numericalGrad + ", relError= " + relError
                                    + "; absolute error = " + absError + " < minAbsoluteError = " + minAbsError);
                        }
                    } else {
                        log.info("Param " + i + " (" + name + strIdx + ") FAILED: grad= " + analyticGrad
                                + ", numericalGrad= " + numericalGrad + ", relError= " + relError
                                + ", absError=" + absError
                                + ", scorePlus=" + scorePlus + ", scoreMinus= " + scoreMinus);
                        totalNFailures++;
                        if (exitOnFirstFailure)
                            break;
                    }
                } else if (print) {
                    log.info("Param " + i + " (" + name + strIdx + ") passed: grad= " + analyticGrad + ", numericalGrad= "
                            + numericalGrad + ", relError= " + relError);
                }
                i++;
            }
        }

        int nPass = totalCount - totalNFailures;
        log.info("GradCheckUtil.checkGradients(): " + totalCount + " params checked, " + nPass + " passed, "
                + totalNFailures + " failed. Largest relative error = " + maxError);

        // Close gradient arrays to release GPU memory
        for(INDArray arr : grad.values()) {
            if(arr != null) arr.close();
        }
        grad.clear();

        // Trim GPU memory pool to release freed memory back to the driver
        try {
            Nd4j.getExecutioner().commit();
            int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
            for (int d = 0; d < numDevices; d++) {
                Nd4j.getNativeOps().trimMemoryPool(d);
            }
        } catch (Exception e) {
            // ignore — may fail on CPU backend
        }

        if(debugMode && !debugBefore){
            sd.disableDebugging();
        }

        return totalNFailures == 0;
    }


    private static Map<String, INDArray> resolvePlaceholderValues(SameDiff sd,
                                                                  Map<String, INDArray> placeholderValues) {
        Map<String, INDArray> resolved = new HashMap<>();
        if (placeholderValues != null) {
            for (Map.Entry<String, INDArray> entry : placeholderValues.entrySet()) {
                Preconditions.checkState(entry.getValue() != null,
                        "Null input value supplied for PLACEHOLDER variable \"%s\"", entry.getKey());
                resolved.put(entry.getKey(), entry.getValue());
            }
        }

        for (SDVariable placeholder : sd.placeHolders()) {
            String name = placeholder.name();
            if (resolved.containsKey(name)) {
                continue;
            }
            INDArray boundValue = sd.getArrForVarName(name);
            if (boundValue != null) {
                resolved.put(name, boundValue);
            }
        }
        return resolved;
    }

    private static INDArray inputValue(SameDiff sd, SDVariable variable, Map<String, INDArray> placeholderValues) {
        String name = variable.name();
        INDArray value;
        switch (variable.getVariableType()) {
            case PLACEHOLDER:
                value = placeholderValues == null ? null : placeholderValues.get(name);
                break;
            case VARIABLE:
                value = sd.getVariablesArrays().hasArray(name) ? sd.getVariablesArrays().getArray(name) : null;
                break;
            case CONSTANT:
                value = sd.getConstantArrays().hasArray(name) ? sd.getConstantArrays().getArray(name) : null;
                break;
            default:
                throw new IllegalArgumentException("Numerical gradient checking requires an input variable: " + name);
        }
        Preconditions.checkState(value != null, "No input value supplied for %s variable \"%s\"",
                variable.getVariableType(), name);
        return value;
    }

    /**
     * Gradient check the ACTIVATIONS (i.e., ARRAY type SDVariables) as opposed to the parameters of a network (as
     * are tested in {@link #checkGradients(SameDiff, Map, double, double, double, boolean, boolean, boolean, boolean, Set, Map, int, Subset)}
     * @param config Configuration for gradient check
     * @return True if gradient checks pass
     */
    public static boolean checkActivationGradients(ActGradConfig config){
        SameDiff sd = config.getSd();
        List<String> actGrads = config.getActivationGradsToCheck();
        double maxRelError = config.getMaxRelError();
        double minAbsError = config.getMinAbsError();

        Preconditions.checkState(sd != null, "SameDiff instance was not set in configuration");
        Preconditions.checkState(actGrads != null && !actGrads.isEmpty(), "No activation gradients were specified to gradient check");
        Preconditions.checkState(config.getEps() > 0.0, "Epsilon has not been set");
        Preconditions.checkState(maxRelError > 0.0, "Max relative error must be set (is 0.0)");

        for(String s : actGrads){
            SDVariable v = sd.getVariables().get(s).getVariable();
            Preconditions.checkState(v != null, "No variable with name \"%s\" was found", s);
            Preconditions.checkState(v.getVariableType() == VariableType.ARRAY, "Only variables with type ARRAY may be " +
                    "gradient checked using this method. Variable \"%s\" has type %s", s, v.getVariableType());
            Preconditions.checkState(v.dataType().isFPType(), "Cannot gradient check activation variable \"%s\": must be floating point type. Is type: %s", s, v.dataType());
            if(v.dataType() != DataType.DOUBLE){
                log.warn("Floating point variable {} is not double precision - this may result in spurious failures due to limited precision. Variable is type: {}", s, v.dataType());
            }
        }

        boolean debugBefore = sd.isDebugMode();
        if(config.isDebugMode()){
            sd.enableDebugMode();
        }

        //Validation sanity checks:
        if(!config.isSkipValidation()){
            validateInternalState(sd, true);
        }

        //Loss function variables
        List<String> lossFnVariables = sd.getLossVariables();
        Preconditions.checkState(lossFnVariables != null && !lossFnVariables.isEmpty(), "Expected 1 or more loss function variables for gradient check, got %s", lossFnVariables);

        //TODO also check that all inputs are non-zero (otherwise: consider out = sum(x * y) with all x and y being 0
        // in this case, gradients of x and y are all 0 too

        //Collect names of variables to get gradients for - i.e., the names of the GRADIENT variables for the specified activations.
        //Include FP VARIABLE/PLACEHOLDER leaves plus the requested activation names so placeholder-only graphs
        //(no VARIABLE parameters) do not have their placeholders pruned before computing activation gradients.
        Set<String> requestedGradTargets = new HashSet<>(actGrads);
        for (Variable v : sd.getVariables().values()) {
            VariableType type = v.getVariable().getVariableType();
            if (v.getVariable().dataType().isFPType()
                    && (type == VariableType.VARIABLE || type == VariableType.PLACEHOLDER)) {
                requestedGradTargets.add(v.getName());
            }
        }
        sd.createGradFunction(requestedGradTargets.toArray(new String[0]));
        Set<String> varsRequiringGrads = new HashSet<>();
        for(String s : actGrads){
            SDVariable grad = sd.getVariable(s).gradient();
            Preconditions.checkState( grad != null,"Could not get gradient for activation \"%s\": gradient variable is null", s);
            varsRequiringGrads.add(s);
        }

        //Calculate analytical gradients. Every forward pass below restores the same framework RNG
        // state first (common random numbers), so stochastic ops draw identical values each time.
        RngSnapshot rng = new RngSnapshot();
        Map<String,INDArray> grads = sd.calculateGradients(config.getPlaceholderValues(), new ArrayList<>(varsRequiringGrads));
        Map<String,INDArray> gradientsForAct = new HashMap<>();
        for(String s : actGrads){
            INDArray arr = grads.get(s);
            Preconditions.checkState(arr != null, "No activation gradient array for variable \"%s\"", s);
            gradientsForAct.put(s, arr.dup());
        }


        //Now, check gradients using placeholder overrides for DSP compatibility.
        // The listener-based approach (ActivationGradientCheckListener) only works in non-DSP
        // execution because it relies on mid-execution callbacks. In DSP mode, all listener
        // callbacks fire AFTER the plan completes atomically, so perturbations have no effect.
        // Instead, we use addPlaceholderOverride() to temporarily treat each activation variable
        // as an external input. DSP then reads it from the placeholder map on each call, allowing
        // direct perturbation via the placeholder values without any listener.
        int totalNFailures = 0;
        int totalCount = 0;
        double maxError = 0.0;

        Random r = new Random(12345);
        int maxPerParam = config.getMaxPerParam();
        try {
        for(String s : actGrads){
            // Step 1 (per-variable): Compute the unperturbed baseline value for this activation.
            // This runs with NO placeholder overrides active, so the activation is computed
            // naturally by the graph (e.g. sigmoid = tanh(mmul)). The returned array belongs to
            // this method, so the session teardown in addPlaceholderOverride() below
            // (invalidateAllPlanCaches()) leaves it intact; it is closed in the finally block.
            rng.restore();
            INDArray baselineArr = sd.output(config.getPlaceholderValues(), Collections.singletonList(s)).get(s);
            Preconditions.checkState(baselineArr != null, "No activation value for variable \"%s\"", s);
            Preconditions.checkState(baselineArr.equalShapes(gradientsForAct.get(s)),
                    "Gradient shape does not match activation shape for variable \"%s\": %s vs. %s",
                    s, baselineArr.shape(), gradientsForAct.get(s).shape());

            // Step 2 (per-variable): Add a placeholder override ONLY for this activation.
            // add/removePlaceholderOverride invalidate the plan caches because they change the
            // graph STRUCTURE (the activation stops being computed and becomes an external
            // input) — once per activation, never per perturbation. The perturbed values below
            // are fresh placeholder arrays, which every plan re-binds and syncs on each execute.
            // Overriding one variable at a time is essential for correctness when activations
            // depend on each other (e.g. sigmoid = tanh(mmul)): if we override both, providing
            // baseline-mmul when checking sigmoid gives wrong numerical gradients because DSP
            // bypasses the mmul→sigmoid computation path.  One override = one independent perturbation.
            sd.addPlaceholderOverride(s);

            try {
            long n = baselineArr.length();
            if(config.isPrint()){
                log.info("Starting test for variable \"{}\" with {} values", s, n);
            }

            Iterator<long[]> iter;
            if(maxPerParam > 0 && config.getSubset() != null && maxPerParam < n){
                //Subset case
                long[] shape = baselineArr.shape();
                List<long[]> l = new ArrayList<>();
                if(config.getSubset() == Subset.RANDOM){
                    Set<Integer> set = new HashSet<>();
                    while(set.size() < maxPerParam){
                        int next = r.nextInt((int)n);
                        set.add(next);
                    }
                    List<Integer> sorted = new ArrayList<>(set);
                    Collections.sort(sorted);

                    for(Integer i : sorted){
                        long[] pos = Shape.ind2subC(shape, i);
                        l.add(pos);
                    }
                } else {
                    //Every N
                    long everyN = n / maxPerParam;
                    long curr = 0;
                    while(curr < n){
                        long[] pos = Shape.ind2subC(shape, curr);
                        l.add(pos);
                        curr += everyN;
                    }
                }
                iter = l.iterator();
            } else {
                //Standard case: do all parameters
                iter = new NdIndexIterator('c',baselineArr.shape());
            }

            INDArray varMask = (config.getGradCheckMask() == null ? null : config.getGradCheckMask().get(s));

            int i=0;
            while(iter.hasNext()){
                long[] idx = iter.next();

                String strIdx = null;
                if(config.isPrint()){
                    strIdx = Arrays.toString(idx).replaceAll(" ","");
                }

                boolean maskValue = (varMask == null || (varMask.getDouble(idx) != 0));
                if(!maskValue){
                    //Skip this specific entry (masked out)
                    continue;
                }

                // Perturb activation s at idx by +eps, inject as placeholder override value.
                // Only s is overridden here; all other variables are computed naturally.
                INDArray perturbedPlus = baselineArr.dup();
                perturbedPlus.putScalar(idx, perturbedPlus.getDouble(idx) + config.getEps());
                Map<String,INDArray> plusPlaceholders = new HashMap<>(config.getPlaceholderValues() != null ? config.getPlaceholderValues() : new HashMap<>());
                plusPlaceholders.put(s, perturbedPlus);
                double scorePlus = 0.0;
                rng.restore();
                Map<String,INDArray> mPlus = sd.output(plusPlaceholders, lossFnVariables);
                for(INDArray arr : mPlus.values()){
                    scorePlus += arr.sumNumber().doubleValue();
                }

                // Perturb activation s at idx by -eps, inject as placeholder override value
                INDArray perturbedMinus = baselineArr.dup();
                perturbedMinus.putScalar(idx, perturbedMinus.getDouble(idx) - config.getEps());
                Map<String,INDArray> minusPlaceholders = new HashMap<>(config.getPlaceholderValues() != null ? config.getPlaceholderValues() : new HashMap<>());
                minusPlaceholders.put(s, perturbedMinus);
                double scoreMinus = 0.0;
                rng.restore();
                Map<String,INDArray> mMinus = sd.output(minusPlaceholders, lossFnVariables);
                for(INDArray arr : mMinus.values()){
                    scoreMinus += arr.sumNumber().doubleValue();
                }

                double numericalGrad = (scorePlus - scoreMinus) / (2 * config.getEps());
                double analyticGrad = gradientsForAct.get(s).getDouble(idx);

                if (Double.isInfinite(numericalGrad) || Double.isNaN(numericalGrad)) {
                    throw new IllegalStateException("Numerical gradient was " + numericalGrad + " for variable \"" + s
                            + "\", parameter " + i + " of " + n + " (position: " + strIdx + ")");
                }
                if (Double.isInfinite(analyticGrad) || Double.isNaN(analyticGrad)) {
                    throw new IllegalStateException("Analytic (SameDiff) gradient was " + analyticGrad + " for variable \"" + s
                            + "\", parameter " + i + " of " + n + " (position: " + strIdx + ")");
                }

                double relError;
                if(numericalGrad == 0.0 && analyticGrad == 0.0){
                    relError = 0.0;
                } else {
                    relError = Math.abs(analyticGrad - numericalGrad) / (Math.abs(Math.abs(analyticGrad) + Math.abs(numericalGrad)));
                }

                if (relError > maxError)
                    maxError = relError;

                if (relError > maxRelError || Double.isNaN(relError)) {
                    double absError = Math.abs(analyticGrad - numericalGrad);
                    if (absError < minAbsError) {
                        if(config.isPrint()) {
                            log.info("Param " + i + " (" + s + strIdx + ") passed: grad= " + analyticGrad
                                    + ", numericalGrad= " + numericalGrad + ", relError= " + relError
                                    + "; absolute error = " + absError + " < minAbsoluteError = " + minAbsError);
                        }
                    } else {
                        if (config.isPrint())
                            log.info("Param " + i + " (" + s + strIdx + ") FAILED: grad= " + analyticGrad
                                    + ", numericalGrad= " + numericalGrad + ", relError= " + relError
                                    + ", absError=" + absError
                                    + ", scorePlus=" + scorePlus + ", scoreMinus= " + scoreMinus);
                        if (config.isExitOnFirstFailure())
                            return false;
                        totalNFailures++;
                    }
                } else if (config.isPrint()) {
                    log.info("Param " + i + " (" + s + strIdx + ") passed: grad= " + analyticGrad + ", numericalGrad= "
                            + numericalGrad + ", relError= " + relError);
                }
                i++;

            }
            } finally {
                // Remove the placeholder override for s and release the baseline.
                // Both must happen regardless of failure.
                sd.removePlaceholderOverride(s);
                baselineArr.close();
            }
        }

        return totalNFailures == 0;
        } finally {
            // Safety net: clear any overrides that may remain if an exception interrupted
            // the per-variable finally blocks above.
            sd.clearPlaceholderOverrides();
        }
    }

    /**
     * Framework RNG state captured before the analytic pass and restored before every numerical
     * forward pass (common random numbers), so ops that draw from the RNG (e.g. training-mode
     * attention dropout) see identical draws in every evaluation and finite differences compare
     * one deterministic function. The SameDiff counterpart of DL4J GradientCheckUtil's
     * callEachIter RNG reset; a no-op for graphs without stochastic ops.
     */
    private static final class RngSnapshot {
        private final long root = Nd4j.getRandom().rootState();
        private final long node = Nd4j.getRandom().nodeState();

        void restore() {
            Nd4j.getRandom().setStates(root, node);
        }
    }

    @Builder
    @Data
    public static class ActGradConfig {
        private SameDiff sd;
        private Map<String,INDArray> placeholderValues;
        private List<String> activationGradsToCheck;
        @Builder.Default private double eps = DEFAULT_EPS;
        @Builder.Default private double maxRelError = DEFAULT_MAX_REL_ERROR;
        @Builder.Default private double minAbsError = DEFAULT_MIN_ABS_ERROR;
        @Builder.Default private boolean print = DEFAULT_PRINT;
        @Builder.Default boolean exitOnFirstFailure = DEFAULT_EXIT_FIRST_FAILURE;
        @Builder.Default private boolean skipValidation = false;
        @Builder.Default private boolean debugMode = DEFAULT_DEBUG_MODE;
        private Set<String> skipVariables;
        private Map<String,INDArray> gradCheckMask;
        int maxPerParam;
        private Subset subset;
    }


    public static void validateInternalState(SameDiff sd, boolean generateAndCheckGradFn){

        /*
        Some conditions that should always hold:
        1. incomingArgsReverse and outgoingArgsReverse:
            (a) all differential functions should be present here exactly once
            (b) The values should be valid variable names
        2. variableMap: should contain all variables, and only all variables
        3. functionArgsFor should contain all variables, all functions... same for functionOutputsFor
        4. Gradient function: should contain all of the existing functions, and more
         */

        DifferentialFunction[] dfs = sd.ops();
        List<SDVariable> vars = sd.variables();

        Set<String> varSetStr = new HashSet<>();
        for(SDVariable v : vars){
            if(varSetStr.contains(v.name())) {
                throw new IllegalStateException("Variable with name " + v.name() + " already encountered");
            }
            varSetStr.add(v.name());
        }
        Preconditions.checkState(vars.size() == varSetStr.size(), "Duplicate variables in variables() list");

        //1. Check incomingArgsReverse and outgoingArgsReverse
        Map<String,SameDiffOp> ops = sd.getOps();
        Preconditions.checkState(dfs.length == ops.size(), "All functions not present in incomingArgsReverse");
        for(DifferentialFunction df : dfs){
            Preconditions.checkState(ops.containsKey(df.getOwnName()), df.getOwnName() + " not present in ops map");
            SameDiffOp sameDiffOp = ops.get(df.getOwnName());
            List<String> str = sameDiffOp.getInputsToOp();
            if(str != null) {
                for (String s : str) {
                    Preconditions.checkState(varSetStr.contains(s), "Variable " + s + " in op inputs not a known variable name");
                }
            }

            str = sameDiffOp.getOutputsOfOp();
            if(str != null) {
                for (String s : str) {
                    Preconditions.checkState(varSetStr.contains(s), "Variable " + s + " in op outputs not a known variable name");
                }
            }
        }

        //Also check that outgoingArgsReverse values are unique: i.e., shouldn't have the same op appearing multiple times
        Map<String,String> seen = new HashMap<>();
        for(Map.Entry<String,SameDiffOp> e : ops.entrySet()){
            List<String> varNames = e.getValue().getOutputsOfOp();
            if(varNames != null) {
                for (String s : varNames) {
                    if (seen.containsKey(s)) {
                        throw new IllegalStateException("Already saw variable \"" + s + "\" as output for op \"" + seen.get(s)
                                + "\": expected variables to be present as an output only once; also seen as output for op \"" +
                                e.getKey() + "\"");
                    }
                    seen.put(s, e.getKey());
                }
            }
        }

        //2. Check variableMap
        Map<String, Variable> variableMap = sd.getVariables();
        Preconditions.checkState(vars.size() == variableMap.size(), "Variable map size check failed");
        for(Map.Entry<String, Variable> e : variableMap.entrySet()){
            Preconditions.checkState(e.getKey().equals(e.getValue().getVariable().name()), "Name not equal");
        }

        if(generateAndCheckGradFn) {
            //3. Check gradient function
            if(sd.getFunction("grad") == null){
                // Match the gradient request that checkGradients() itself issues afterwards (FP
                // VARIABLE and PLACEHOLDER type SDVariables): a graph whose only floating-point
                // leaves are placeholders has no VARIABLE-type trainable parameter, so the no-arg
                // overload (variablesRequiringGradients == null) would prune every placeholder as
                // non-trainable and wrongly report an empty minimal subgraph here, before the real
                // gradient computation below ever runs with the placeholder names it needs.
                Set<String> requestedGradients = new HashSet<>();
                for (Variable v : sd.getVariables().values()) {
                    VariableType type = v.getVariable().getVariableType();
                    if (v.getVariable().dataType().isFPType()
                            && (type == VariableType.VARIABLE || type == VariableType.PLACEHOLDER)) {
                        requestedGradients.add(v.getName());
                    }
                }
                sd.createGradFunction(requestedGradients.toArray(new String[0]));
            }

            SameDiff gradFn = sd.getFunction("grad");
            //Run same validation for gradient fn...
            validateInternalState(gradFn, false);

            //Check that all original functions are present in the gradient function
            for(DifferentialFunction dfOrig : dfs){
                Preconditions.checkNotNull(gradFn.getOpById(dfOrig.getOwnName()), "DifferentialFunction " + dfOrig.getOwnName()
                        + " from original SameDiff instance not present in grad fn");
            }
        }
    }

    private static <T> T getObject(String fieldName, Object from, Class<?> fromClass){
        try {
            Field f = fromClass.getDeclaredField(fieldName);
            f.setAccessible(true);
            return (T)f.get(from);
        } catch (Exception e){
            throw new RuntimeException(e);
        }
    }
}
