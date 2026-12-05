/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.descriptor.proposal.impl;

import com.github.javaparser.ParserConfiguration;
import com.github.javaparser.StaticJavaParser;
import com.github.javaparser.ast.CompilationUnit;
import com.github.javaparser.ast.Node;
import com.github.javaparser.ast.body.CallableDeclaration;
import com.github.javaparser.ast.body.ConstructorDeclaration;
import com.github.javaparser.ast.body.FieldDeclaration;
import com.github.javaparser.ast.body.MethodDeclaration;
import com.github.javaparser.ast.body.Parameter;
import com.github.javaparser.ast.body.VariableDeclarator;
import com.github.javaparser.ast.expr.ArrayCreationExpr;
import com.github.javaparser.ast.expr.AssignExpr;
import com.github.javaparser.ast.expr.BinaryExpr;
import com.github.javaparser.ast.expr.ConditionalExpr;
import com.github.javaparser.ast.expr.Expression;
import com.github.javaparser.ast.expr.FieldAccessExpr;
import com.github.javaparser.ast.expr.MethodCallExpr;
import com.github.javaparser.ast.expr.NameExpr;
import com.github.javaparser.ast.stmt.BlockStmt;
import com.github.javaparser.ast.stmt.ExplicitConstructorInvocationStmt;
import com.github.javaparser.ast.stmt.ExpressionStmt;
import com.github.javaparser.ast.stmt.Statement;
import com.github.javaparser.resolution.declarations.ResolvedConstructorDeclaration;
import com.github.javaparser.resolution.declarations.ResolvedFieldDeclaration;
import com.github.javaparser.resolution.declarations.ResolvedParameterDeclaration;
import com.github.javaparser.symbolsolver.JavaSymbolSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.CombinedTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.JavaParserTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.ReflectionTypeSolver;
import com.github.javaparser.utils.Log;
import com.github.javaparser.utils.SourceRoot;
import lombok.Builder;
import lombok.Getter;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.common.primitives.Counter;
import org.nd4j.common.primitives.CounterMap;
import org.nd4j.common.primitives.Pair;
import org.nd4j.descriptor.PublishedOpDescriptors;
import org.nd4j.descriptor.proposal.ArgDescriptorProposal;
import org.nd4j.descriptor.proposal.ArgDescriptorSource;
import org.nd4j.ir.OpNamespace;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.*;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMax;
import org.nd4j.linalg.api.ops.impl.indexaccum.custom.ArgMin;
import org.nd4j.linalg.api.ops.impl.transforms.BaseDynamicTransformOp;
import org.reflections.Reflections;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.lang.reflect.Modifier;
import java.util.*;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;

import static org.nd4j.descriptor.proposal.impl.ArgDescriptorParserUtils.*;

public class JavaSourceArgDescriptorSource implements ArgDescriptorSource {

    private static final Logger log = LoggerFactory.getLogger(JavaSourceArgDescriptorSource.class);

    private  SourceRoot sourceRoot;
    private File nd4jOpsRootDir;
    private double weight;

    /**
     *     void addTArgument(double... arg);
     *
     *     void addIArgument(int... arg);
     *
     *     void addIArgument(long... arg);
     *
     *     void addBArgument(boolean... arg);
     *
     *     void addDArgument(DataType... arg);
     */

    public final static String ADD_T_ARGUMENT_INVOCATION = "addTArgument";
    public final static String ADD_I_ARGUMENT_INVOCATION = "addIArgument";
    public final static String ADD_B_ARGUMENT_INVOCATION = "addBArgument";
    public final static String ADD_D_ARGUMENT_INVOCATION = "addDArgument";
    public final static String ADD_INPUT_ARGUMENT = "addInputArgument";
    public final static String ADD_OUTPUT_ARGUMENT = "addOutputArgument";
    @Getter
    private Map<String, OpNamespace.OpDescriptor.OpDeclarationType> opTypes;

    //report rows (PublishedOpDescriptors.Kind) for arguments handed over at no fixed slot, and the slots handed a count
    private final Set<String> findings = new LinkedHashSet<>();
    private final List<PublishedOpDescriptors.UnnamedRead> unnamedReads = new ArrayList<>();

    /** UNFIXED_INDEX rows, in the order found. */
    public List<String> getFindings() {
        return new ArrayList<>(findings);
    }

    /** Slots a class hands a count (addIArgument(dims.length)), candidates for UNNAMED rows. */
    public List<PublishedOpDescriptors.UnnamedRead> getUnnamedReads() {
        return unnamedReads;
    }

    /**
     * Whether an addIArgument argument is a count or a computed value ({@code dims.length}, {@code list.size()},
     * {@code axis + 1}): it names no argument, and no parameter of the class names its slot.
     */
    private static boolean isCountExpression(Expression argument) {
        Expression expression = argument;
        while(expression.isCastExpr() || expression.isEnclosedExpr())
            expression = expression.isCastExpr() ? expression.asCastExpr().getExpression() : expression.asEnclosedExpr().getInner();
        if(expression.isFieldAccessExpr())
            return expression.asFieldAccessExpr().getNameAsString().equals("length");
        if(expression.isMethodCallExpr()) {
            String method = expression.asMethodCallExpr().getNameAsString();
            return method.equals("size") || method.equals("length");
        }
        if(expression.isBinaryExpr()) {
            BinaryExpr.Operator operator = expression.asBinaryExpr().getOperator();
            return operator == BinaryExpr.Operator.PLUS || operator == BinaryExpr.Operator.MINUS
                    || operator == BinaryExpr.Operator.MULTIPLY || operator == BinaryExpr.Operator.DIVIDE
                    || operator == BinaryExpr.Operator.REMAINDER;
        }
        return false;
    }

    /**
     * Ops whose scalar arguments the framework reads, not the op class: REDUCTION_OP_IMPL ops, whose dimensions
     * DeclarableReductionOp takes from the integer arguments (norm.cpp:66, testreduction.cpp:30).
     */
    private static final Set<String> FRAMEWORK_READ_OPS = new HashSet<>(Arrays.asList("norm", "testreduction"));

    /**
     * The scalar argument types a class hands to its op: an add*Argument call (super. included), a call through
     * iArguments / tArguments / bArguments (ScatterUpdate's bArguments.add).
     */
    private static Set<OpNamespace.ArgDescriptor.ArgType> scalarTypesPassed(CompilationUnit cu) {
        Set<OpNamespace.ArgDescriptor.ArgType> passed = EnumSet.noneOf(OpNamespace.ArgDescriptor.ArgType.class);
        for(MethodCallExpr call : cu.findAll(MethodCallExpr.class)) {
            String method = call.getNameAsString();
            String scope = call.getScope().map(Node::toString).orElse("");
            if(method.equals(ADD_I_ARGUMENT_INVOCATION) || scope.endsWith("iArguments"))
                passed.add(OpNamespace.ArgDescriptor.ArgType.INT64);
            if(method.equals(ADD_T_ARGUMENT_INVOCATION) || scope.endsWith("tArguments"))
                passed.add(OpNamespace.ArgDescriptor.ArgType.DOUBLE);
            if(method.equals(ADD_B_ARGUMENT_INVOCATION) || scope.endsWith("bArguments"))
                passed.add(OpNamespace.ArgDescriptor.ArgType.BOOL);
        }
        return passed;
    }

    /** The names a super(...) / this(...) call of the class reads: arguments handed to another constructor. */
    private static Set<String> namesInExplicitConstructorInvocations(CompilationUnit cu) {
        Set<String> names = new HashSet<>();
        for(ExplicitConstructorInvocationStmt invocation : cu.findAll(ExplicitConstructorInvocationStmt.class)) {
            for(Expression argument : invocation.getArguments()) {
                argument.findAll(NameExpr.class).forEach(name -> names.add(name.getNameAsString()));
                argument.findAll(FieldAccessExpr.class).forEach(access -> names.add(access.getNameAsString()));
            }
        }
        return names;
    }

    /**
     * Whether the field of scalar type {@code type} is never handed to the op, which then reports it: the class passes
     * no argument of that type and no super/this call reads the field (SConv2D's hasPointWeights, a Java-side flag of a
     * class that calls no addBArgument while sconv2d reads no B_ARG). Exempt (FIELD_ORDER_EXEMPT): legacy ops (extraArgs
     * and dimensions carry their scalars), framework-read ops, and the published inPlace BOOL@0 convention.
     */
    private boolean unpassedField(String opName, Class<?> clazz, String fieldName, OpNamespace.ArgDescriptor.ArgType type,
                                  boolean fieldOrderExempt, Set<OpNamespace.ArgDescriptor.ArgType> passedScalarTypes,
                                  Set<String> invocationNames) {
        if(fieldOrderExempt || passedScalarTypes.contains(type) || invocationNames.contains(fieldName))
            return false;
        if(type == OpNamespace.ArgDescriptor.ArgType.BOOL && fieldName.equals("inPlace"))
            return false;
        findings.add(PublishedOpDescriptors.finding(PublishedOpDescriptors.Kind.UNREAD_JAVA_FIELD, opName, type.name(),
                fieldName, clazz.getSimpleName() + ".java field",
                "the class passes no " + type.name() + " argument"));
        return true;
    }

    private static boolean isArrayType(String describedType) {
        return describedType.contains("[]") || describedType.contains("...");
    }

    /** The most proposed slot of {@code counter} that holds no count, or null when it proposes none. */
    private static Integer slotOutsideCounts(Counter<Integer> counter, Set<Integer> countSlots) {
        if(counter == null)
            return null;
        Counter<Integer> named = new Counter<>();
        for(Integer slot : counter.keySet()) {
            if(!countSlots.contains(slot))
                named.incrementCount(slot, counter.getCount(slot));
        }
        return named.isEmpty() ? null : named.argMax();
    }

    private static String sourceLocation(Class<?> clazz, Node node) {
        return clazz.getSimpleName() + ".java:" + node.getBegin().map(position -> String.valueOf(position.line)).orElse("?");
    }
    static {
        Log.setAdapter(new Log.StandardOutStandardErrorAdapter());

    }

    @Builder
    public JavaSourceArgDescriptorSource(File nd4jApiRootDir,double weight) {
        this.sourceRoot = initSourceRoot(nd4jApiRootDir);
        this.nd4jOpsRootDir = nd4jApiRootDir;
        if(opTypes == null) {
            opTypes = new HashMap<>();
        }

        this.weight = weight;
    }

    public Map<String, List<ArgDescriptorProposal>> doReflectionsExtraction() {
        Map<String, List<ArgDescriptorProposal>> ret = new HashMap<>();

        Reflections reflections = new Reflections("org.nd4j");
        Set<Class<? extends DifferentialFunction>> subTypesOf = reflections.getSubTypesOf(DifferentialFunction.class);
        Set<Class<? extends CustomOp>> subTypesOfOp = reflections.getSubTypesOf(CustomOp.class);
        //Class has an identity hash code: a HashSet would visit the op classes in an order that changes with
        //any unrelated code change, and several classes share one op name (their proposals are appended to the
        //same list, where the first proposal per name wins). Visit them in class name order instead.
        Set<Class<?>> allClasses = new TreeSet<>(Comparator.comparing(Class::getName));
        allClasses.addAll(subTypesOf);
        allClasses.addAll(subTypesOfOp);
        Set<String> opNamesForDifferentialFunction = new HashSet<>();


        for(Class<?> clazz : allClasses) {
            if(Modifier.isAbstract(clazz.getModifiers()) || clazz.isInterface()) {
                continue;
            }

            processClazz(ret, opNamesForDifferentialFunction, clazz);

        }


        return ret;
    }

    private void processClazz(Map<String, List<ArgDescriptorProposal>> ret, Set<String> opNamesForDifferentialFunction, Class<?> clazz) {
        try {
            Object funcInstance = clazz.newInstance();
            String name = null;

            if(funcInstance instanceof DifferentialFunction) {
                DifferentialFunction differentialFunction = (DifferentialFunction) funcInstance;
                name = differentialFunction.opName();
            } else if(funcInstance instanceof CustomOp) {
                CustomOp customOp = (CustomOp) funcInstance;
                name = customOp.opName();
            }


            if(name == null)
                return;
            opNamesForDifferentialFunction.add(name);
            final String opName = name;
            if(!(funcInstance instanceof DynamicCustomOp))
                opTypes.put(name,OpNamespace.OpDescriptor.OpDeclarationType.LEGACY_XYZ);
            else
                opTypes.put(name,OpNamespace.OpDescriptor.OpDeclarationType.CUSTOM_OP_IMPL);


            String fileName = clazz.getName().replace(".",File.separator);
            StringBuilder fileBuilder = new StringBuilder();
            fileBuilder.append(fileName);
            fileBuilder.append(".java");
            CounterMap<Pair<String, OpNamespace.ArgDescriptor.ArgType>,Integer> paramIndicesCount = new CounterMap<>();
            //the positions explicit add*Argument calls give a name: a field's own explicit position beats its field order
            CounterMap<Pair<String, OpNamespace.ArgDescriptor.ArgType>,Integer> explicitIndicesCount = new CounterMap<>();
            //integer slots the class hands a count or a computed value (addIArgument(dims.length)): no name for them
            final Set<Integer> countSlots = new HashSet<>();

            // Our sample is in the root of this directory, so no package name.
            CompilationUnit cu = sourceRoot.parse(clazz.getPackage().getName(), clazz.getSimpleName() + ".java");
            Set<String> passedAsOutputs = namesPassedAsOutputs(cu, clazz);
            Set<String> booleansPassedAsInts = booleansPassedAsIntArguments(cu);
            cu.findAll(MethodCallExpr.class).forEach(method -> {
                        String methodInvoked = method.getNameAsString();
                        final AtomicInteger indexed = new AtomicInteger(0);
                        //need to figure out how to consolidate multiple method calls
                        //as well as the right indices
                        //typical patterns in the code base will reflect adding arguments all at once
                        //one thing we can just check for is if more than 1 argument is passed in and
                        //treat that as a complete list of arguments
                        if(methodInvoked.equals(ADD_T_ARGUMENT_INVOCATION) || methodInvoked.equals(ADD_B_ARGUMENT_INVOCATION)) {
                            //consecutive addTArgument/addBArgument statements append to one list, as addIArgument's do
                            //(an array appended before leaves the following slots unknown: -1 skips them)
                            OpNamespace.ArgDescriptor.ArgType argType = methodInvoked.equals(ADD_T_ARGUMENT_INVOCATION)
                                    ? OpNamespace.ArgDescriptor.ArgType.DOUBLE : OpNamespace.ArgDescriptor.ArgType.BOOL;
                            indexed.set(precedingArgumentCount(method, methodInvoked));
                            method.getArguments().forEach(argument -> {
                                if(indexed.get() < 0)
                                    return;
                                String argumentName = null;
                                if(argument.isNameExpr())
                                    argumentName = argument.asNameExpr().getNameAsString();
                                else if(argument.isMethodCallExpr() && argument.asMethodCallExpr().getName().toString().equals("ordinal"))
                                    argumentName = argument.toString().replace(".ordinal()","");
                                if(argumentName != null) {
                                    paramIndicesCount.incrementCount(Pair.of(argumentName, argType),indexed.get(),100.0);
                                    explicitIndicesCount.incrementCount(Pair.of(argumentName, argType),indexed.get(),100.0);
                                }
                                if(isArrayExpression(argument))
                                    indexed.set(-1);
                                else
                                    indexed.incrementAndGet();
                            });
                        } else if(methodInvoked.equals(ADD_I_ARGUMENT_INVOCATION)) {
                            //consecutive addIArgument(a); addIArgument(b); statements append to one list: b is slot 1
                            //(an array appended before leaves the following slots unknown: -1 skips them)
                            indexed.set(precedingArgumentCount(method, ADD_I_ARGUMENT_INVOCATION));
                            method.getArguments().forEach(argument -> {
                                if(indexed.get() < 0) {
                                    //after an array the slots depend on its length (LegacyScatterUpdate: indices.length)
                                    findings.add(PublishedOpDescriptors.finding(PublishedOpDescriptors.Kind.UNFIXED_INDEX, opName,
                                            OpNamespace.ArgDescriptor.ArgType.INT64.name(), sourceLocation(clazz, argument), argument.toString()));
                                    return;
                                }
                                if(isCountExpression(argument)) {
                                    //addIArgument(dims.length) hands over a count: the slot is the count, never dims
                                    countSlots.add(indexed.get());
                                    unnamedReads.add(new PublishedOpDescriptors.UnnamedRead(opName, OpNamespace.ArgDescriptor.ArgType.INT64,
                                            indexed.get(), sourceLocation(clazz, argument), argument.toString()));
                                    indexed.incrementAndGet();
                                    return;
                                }
                                if(isArrayExpression(argument)) {
                                    //the array starts at this slot; the slots after it depend on its length
                                    if(argument.isNameExpr()) {
                                        paramIndicesCount.incrementCount(Pair.of(argument.asNameExpr().getNameAsString(), OpNamespace.ArgDescriptor.ArgType.INT64),indexed.get(),100.0);
                                        explicitIndicesCount.incrementCount(Pair.of(argument.asNameExpr().getNameAsString(), OpNamespace.ArgDescriptor.ArgType.INT64),indexed.get(),100.0);
                                    }
                                    indexed.set(-1);
                                    return;
                                }
                                //a flag handed over as an integer (flag ? 1 : 0, ArrayUtil.fromBoolean(flag)) names its slot
                                String flag = intArgumentFlagName(argument);
                                if(flag != null)
                                    paramIndicesCount.incrementCount(Pair.of(flag, OpNamespace.ArgDescriptor.ArgType.INT64),indexed.get(),100.0);
                                else if(argument.isNameExpr()) {
                                    paramIndicesCount.incrementCount(Pair.of(argument.asNameExpr().getNameAsString(), OpNamespace.ArgDescriptor.ArgType.INT64),indexed.get(),100.0);
                                    explicitIndicesCount.incrementCount(Pair.of(argument.asNameExpr().getNameAsString(), OpNamespace.ArgDescriptor.ArgType.INT64),indexed.get(),100.0);
                                }
                                else if(argument.isMethodCallExpr()) {
                                    if(argument.asMethodCallExpr().getName().toString().equals("ordinal")) {
                                        paramIndicesCount.incrementCount(Pair.of(argument.toString().replace(".ordinal()",""), OpNamespace.ArgDescriptor.ArgType.INT64),indexed.get(),100.0);

                                    }
                                }

                                indexed.incrementAndGet();
                            });
                        } else if(methodInvoked.equals(ADD_D_ARGUMENT_INVOCATION)) {
                            method.getArguments().forEach(argument -> {
                                if(argument.isNameExpr())
                                    paramIndicesCount.incrementCount(Pair.of(argument.asNameExpr().getNameAsString(), OpNamespace.ArgDescriptor.ArgType.DATA_TYPE),indexed.get(),100.0);
                                else if(argument.isMethodCallExpr()) {
                                    if(argument.asMethodCallExpr().getName().toString().equals("ordinal")) {
                                        paramIndicesCount.incrementCount(Pair.of(argument.toString().replace(".ordinal()",""), OpNamespace.ArgDescriptor.ArgType.DATA_TYPE),indexed.get(),100.0);

                                    }
                                }
                                indexed.incrementAndGet();
                            });
                        } else if(methodInvoked.equals(ADD_INPUT_ARGUMENT)) {
                            method.getArguments().forEach(argument -> {
                                if(argument.isNameExpr())
                                    paramIndicesCount.incrementCount(Pair.of(argument.asNameExpr().getNameAsString(), OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR),indexed.get(),100.0);
                                else if(argument.isMethodCallExpr()) {
                                    if(argument.asMethodCallExpr().getName().toString().equals("ordinal")) {
                                        paramIndicesCount.incrementCount(Pair.of(argument.toString().replace(".ordinal()",""), OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR),indexed.get(),100.0);

                                    }
                                }
                                indexed.incrementAndGet();
                            });
                        } else if(methodInvoked.equals(ADD_OUTPUT_ARGUMENT)) {
                            method.getArguments().forEach(argument -> {
                                if(argument.isNameExpr())
                                    paramIndicesCount.incrementCount(Pair.of(argument.asNameExpr().getNameAsString(), OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR),indexed.get(),100.0);
                                else if(argument.isMethodCallExpr()) {
                                    if(argument.asMethodCallExpr().getName().toString().equals("ordinal")) {
                                        paramIndicesCount.incrementCount(Pair.of(argument.toString().replace(".ordinal()",""), OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR),indexed.get(),100.0);

                                    }
                                }
                                indexed.incrementAndGet();
                            });
                        }

                    }
            );




            //a constructor whose body starts with this(...) and takes helper objects (MMulTranspose, configs, op
            //names) only converts them into arguments of another constructor of the class, so it names no op
            //argument itself: Mmul(a, b, c, alpha, beta, MMulTranspose, Arithmetic, DataType) forwards to the
            //transpose-flag constructors, and ranking it replaced the flags with a fabricated input "c".
            //Forwarders whose parameters are all op arguments (BatchToSpace(sd, x, blocks, croppingTop,
            //croppingBottom)) still name them and stay candidates.
            List<ConstructorDeclaration> declaredConstructors = cu.findAll(ConstructorDeclaration.class);
            List<ConstructorDeclaration> definingConstructors = declaredConstructors.stream()
                    .filter(constructor -> !(forwardsToOwnConstructor(constructor) && hasHelperParam(constructor.resolve())))
                    .collect(Collectors.toList());
            List<ResolvedConstructorDeclaration> collect = (definingConstructors.isEmpty() ? declaredConstructors : definingConstructors).stream()
                    .map(input -> input.resolve())
                    .filter(constructor -> constructor.getNumberOfParams() > 0)
                    .distinct()
                    .collect(Collectors.toList());

            //a legacy scalar op's operands are x and the scalar: its INDArray constructors mirror the native exec
            //call (x, y, z, num), where y is never read. Ranking them emitted a fabricated INPUT y for rdiv_scalar
            //where add_scalar (whose widest constructor is the SameDiff one) emits input + inPlace. The graph
            //arguments of a scalar op are the ones its SameDiff constructors take.
            if(funcInstance instanceof ScalarOp && !(funcInstance instanceof DynamicCustomOp)) {
                List<ResolvedConstructorDeclaration> sameDiffConstructors = collect.stream()
                        .filter(JavaSourceArgDescriptorSource::takesSameDiff)
                        .collect(Collectors.toList());
                //every legacy scalar op is built by BaseScalarOp(sd, i_v, scalar, inPlace, extraArgs); a subclass
                //that only declares the narrow (sd, in, number) form (fmod/max/min) still takes the inPlace flag,
                //so the inherited SameDiff constructors are candidates too and the family emits one contract.
                //A subclass whose own SameDiff constructor already takes the flag keeps its own arguments
                //(RectifiedLinear(sd, i_v, inPlace, cutoff): the inherited form would drop cutoff).
                boolean ownFlag = sameDiffConstructors.stream().anyMatch(JavaSourceArgDescriptorSource::takesBoolean);
                if(!ownFlag)
                    sameDiffConstructors.addAll(inheritedSameDiffConstructors(clazz, ScalarOp.class));
                if(!sameDiffConstructors.isEmpty())
                    collect = sameDiffConstructors;
            }

            //only process final constructor with all arguments for indexing purposes.
            //Several constructors often share the maximal arity (Mmul: (x, y, alpha, beta, transposeX,
            //transposeY, transposeZ) vs (sd, a, b, alpha, beta, transA, transB)). Picking the argMax of a
            //hash-ordered Counter made the chosen constructor - and therefore the emitted names - change from
            //run to run. Break ties deterministically by source declaration order.
            int maxParams = collect.stream().filter(Objects::nonNull)
                    .mapToInt(ResolvedConstructorDeclaration::getNumberOfParams).max().orElse(-1);
            if(maxParams > 0) {
                List<ResolvedConstructorDeclaration> widest = collect.stream()
                        .filter(c -> c != null && c.getNumberOfParams() == maxParams)
                        .collect(Collectors.toList());
                //among equally wide constructors of a legacy op, the SameDiff one declares the graph arguments
                //(ScalarDivision(x, y, z, num) vs ScalarDivision(sd, i_v, scalar, inPlace))
                ResolvedConstructorDeclaration chosen = widest.get(0);
                if(!(funcInstance instanceof DynamicCustomOp)) {
                    for(ResolvedConstructorDeclaration candidate : widest) {
                        if(takesSameDiff(candidate)) {
                            chosen = candidate;
                            break;
                        }
                    }
                }
                collect = Arrays.asList(chosen);
            }

            List<ArgDescriptorProposal> argDescriptorProposals = ret.get(name);
            if(argDescriptorProposals == null) {
                argDescriptorProposals = new ArrayList<>();
                ret.put(name,argDescriptorProposals);
            }

            Set<ResolvedParameterDeclaration> parameters = new LinkedHashSet<>();

            int floatIdx = 0;
            int inputIdx = 0;
            int outputIdx = 0;
            int intIdx = 0;
            int boolIdx = 0;
            int dTypeIndex = 0;

            for(ResolvedConstructorDeclaration parameterDeclaration : collect) {
                floatIdx = 0;
                inputIdx = 0;
                outputIdx = 0;
                intIdx = 0;
                boolIdx = 0;
                dTypeIndex = 0;
                //after an integer array the integer slots depend on its length: constructor order names none of them
                boolean afterIntArray = false;
                for(int i = 0; i < parameterDeclaration.getNumberOfParams(); i++) {
                    ResolvedParameterDeclaration param = parameterDeclaration.getParam(i);
                    OpNamespace.ArgDescriptor.ArgType argType = argTypeForParam(param);
                    if(argType == OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR && passedAsOutputs.contains(param.getName()))
                        argType = OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR;
                    if(isValidParam(param)) {
                        parameters.add(param);
                        switch(argType) {
                            case INPUT_TENSOR:
                                paramIndicesCount.incrementCount(Pair.of(param.getName(),argType), inputIdx, 100.0);
                                inputIdx++;
                                break;
                            case INT64:
                            case INT32:
                                if(afterIntArray) {
                                    findings.add(PublishedOpDescriptors.finding(PublishedOpDescriptors.Kind.UNFIXED_INDEX, opName,
                                            OpNamespace.ArgDescriptor.ArgType.INT64.name(),
                                            clazz.getSimpleName() + ".java constructor parameter " + i, param.getName() + " after an integer array"));
                                    break;
                                }
                                paramIndicesCount.incrementCount(Pair.of(param.getName(), OpNamespace.ArgDescriptor.ArgType.INT64), intIdx, 100.0);
                                intIdx++;
                                if(isArrayType(param.describeType()))
                                    afterIntArray = true;
                                break;
                            case DATA_TYPE:
                                paramIndicesCount.incrementCount(Pair.of(param.getName(), OpNamespace.ArgDescriptor.ArgType.DATA_TYPE), dTypeIndex, 100.0);
                                dTypeIndex++;
                                break;
                            case DOUBLE:
                            case FLOAT:
                                paramIndicesCount.incrementCount(Pair.of(param.getName(), OpNamespace.ArgDescriptor.ArgType.FLOAT), floatIdx, 100.0);
                                paramIndicesCount.incrementCount(Pair.of(param.getName(), OpNamespace.ArgDescriptor.ArgType.DOUBLE), floatIdx, 100.0);
                                floatIdx++;
                                break;
                            case BOOL:
                                //a flag the class hands to the op as an integer argument is an integer argument
                                if(booleansPassedAsInts.contains(param.getName())) {
                                    if(afterIntArray) {
                                        findings.add(PublishedOpDescriptors.finding(PublishedOpDescriptors.Kind.UNFIXED_INDEX, opName,
                                                OpNamespace.ArgDescriptor.ArgType.INT64.name(),
                                                clazz.getSimpleName() + ".java constructor parameter " + i, param.getName() + " after an integer array"));
                                        break;
                                    }
                                    paramIndicesCount.incrementCount(Pair.of(param.getName(), OpNamespace.ArgDescriptor.ArgType.INT64), intIdx, 100.0);
                                    intIdx++;
                                    break;
                                }
                                paramIndicesCount.incrementCount(Pair.of(param.getName(),argType), boolIdx, 100.0);
                                boolIdx++;
                                break;
                            case OUTPUT_TENSOR:
                                paramIndicesCount.incrementCount(Pair.of(param.getName(),argType), outputIdx, 100.0);
                                outputIdx++;
                                break;
                            case UNRECOGNIZED:
                                continue;

                        }

                    }
                }
            }

            floatIdx = 0;
            inputIdx = 0;
            outputIdx = 0;
            intIdx = 0;
            boolIdx = 0;
            Set<List<Pair<String, String>>> typesAndParams = parameters.stream().map(collectedParam ->
                            Pair.of(collectedParam.describeType(), collectedParam.getName()))
                    .collect(Collectors.groupingBy(input -> input.getSecond())).entrySet()
                    .stream()
                    .map(inputPair -> inputPair.getValue())
                    .collect(Collectors.toSet());


            Set<String> constructorNamesEncountered = new HashSet<>();
            List<ArgDescriptorProposal> finalArgDescriptorProposals = argDescriptorProposals;
            typesAndParams.forEach(listOfTypesAndNames -> {

                listOfTypesAndNames.forEach(parameter -> {
                    if(typeNameOrArrayOfTypeNameMatches(parameter.getFirst(),SDVariable.class.getName(),INDArray.class.getName())) {
                        constructorNamesEncountered.add(parameter.getValue());
                        if(outputNames.contains(parameter.getValue()) || passedAsOutputs.contains(parameter.getValue())) {
                            Counter<Integer> counter = paramIndicesCount.getCounter(Pair.of(parameter.getSecond(), OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR));
                            if(counter != null)
                                finalArgDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .proposalWeight(99.0 * (counter == null ? 1 : counter.size()))
                                        .sourceOfProposal("java")
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR)
                                                .setName(parameter.getSecond())
                                                .setIsArray(parameter.getFirst().contains("[]") || parameter.getFirst().contains("..."))
                                                .setArgIndex(counter.argMax())
                                                .build()).build());

                        } else {
                            Counter<Integer> counter = paramIndicesCount.getCounter(Pair.of(parameter.getSecond(), OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR));
                            if(counter != null)
                                finalArgDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .proposalWeight(99.0 * (counter == null ? 1 : counter.size()))
                                        .sourceOfProposal("java")
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName(parameter.getSecond())
                                                .setIsArray(parameter.getFirst().contains("[]") || parameter.getFirst().contains("..."))
                                                .setArgIndex(counter.argMax())
                                                .build()).build());
                        }
                    } else if(typeNameOrArrayOfTypeNameMatches(parameter.getFirst(),int.class.getName(),long.class.getName(),Integer.class.getName(),Long.class.getName()) || paramIsEnum(parameter.getFirst())) {
                        constructorNamesEncountered.add(parameter.getValue());

                        Counter<Integer> counter = paramIndicesCount.getCounter(Pair.of(parameter.getSecond(), OpNamespace.ArgDescriptor.ArgType.INT64));
                        Integer slot = slotOutsideCounts(counter, countSlots);
                        if(slot != null)
                            finalArgDescriptorProposals.add(ArgDescriptorProposal.builder()
                                    .sourceOfProposal("java")
                                    .proposalWeight(99.0 * (counter == null ? 1 : counter.size()))
                                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                            .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                            .setName(parameter.getSecond())
                                            .setIsArray(parameter.getFirst().contains("[]") || parameter.getFirst().contains("..."))
                                            .setArgIndex(slot)
                                            .build()).build());
                    } else if(typeNameOrArrayOfTypeNameMatches(parameter.getFirst(),float.class.getName(),double.class.getName(),Float.class.getName(),Double.class.getName())) {
                        constructorNamesEncountered.add(parameter.getValue());
                        Counter<Integer> counter = paramIndicesCount.getCounter(Pair.of(parameter.getSecond(), OpNamespace.ArgDescriptor.ArgType.FLOAT));
                        if(counter != null)
                            finalArgDescriptorProposals.add(ArgDescriptorProposal.builder()
                                    .sourceOfProposal("java")
                                    .proposalWeight(99.0 * (counter == null ? 1 :(counter == null ? 1 : counter.size()) ))
                                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                            .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                            .setName(parameter.getSecond())
                                            .setIsArray(parameter.getFirst().contains("[]"))
                                            .setArgIndex(counter.argMax())
                                            .build()).build());
                    } else if(typeNameOrArrayOfTypeNameMatches(parameter.getFirst(),boolean.class.getName(),Boolean.class.getName())
                            && booleansPassedAsInts.contains(parameter.getSecond())) {
                        constructorNamesEncountered.add(parameter.getValue());
                        Counter<Integer> counter = paramIndicesCount.getCounter(Pair.of(parameter.getSecond(), OpNamespace.ArgDescriptor.ArgType.INT64));
                        Integer slot = slotOutsideCounts(counter, countSlots);
                        if(slot != null)
                            finalArgDescriptorProposals.add(ArgDescriptorProposal.builder()
                                    .sourceOfProposal("java")
                                    .proposalWeight(99.0 * counter.size())
                                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                            .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                            .setName(parameter.getSecond())
                                            .setIsArray(false)
                                            .setArgIndex(slot)
                                            .build()).build());
                    } else if(typeNameOrArrayOfTypeNameMatches(parameter.getFirst(),boolean.class.getName(),Boolean.class.getName())) {
                        constructorNamesEncountered.add(parameter.getValue());
                        Counter<Integer> counter = paramIndicesCount.getCounter(Pair.of(parameter.getSecond(), OpNamespace.ArgDescriptor.ArgType.BOOL));
                        if(counter != null)
                            finalArgDescriptorProposals.add(ArgDescriptorProposal.builder()
                                    .sourceOfProposal("java")
                                    .proposalWeight(99.0 * (counter == null ? 1 :(counter == null ? 1 : counter.size()) ))
                                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                            .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                            .setName(parameter.getSecond())
                                            .setIsArray(parameter.getFirst().contains("[]"))
                                            .setArgIndex(counter.argMax())
                                            .build()).build());
                    }
                });
            });




            List<ResolvedFieldDeclaration> fields = cu.findAll(FieldDeclaration.class).stream()
                    .map(input -> getResolve(input))
                    //filter fields
                    .filter(input -> input != null && !input.isStatic())
                    .collect(Collectors.toList());
            floatIdx = 0;
            inputIdx = 0;
            outputIdx = 0;
            intIdx = 0;
            boolIdx = 0;
            //after an integer array field the integer slots depend on its length: field order names none of them
            boolean afterIntArrayField = false;
            //a scalar field is an op argument only when the class hands arguments of its type to the op
            Set<OpNamespace.ArgDescriptor.ArgType> passedScalarTypes = scalarTypesPassed(cu);
            Set<String> invocationNames = namesInExplicitConstructorInvocations(cu);
            //FIELD_ORDER_EXEMPT: legacy ops carry their scalars in extraArgs/dimensions; framework-read ops
            boolean fieldOrderExempt = !(funcInstance instanceof DynamicCustomOp) || FRAMEWORK_READ_OPS.contains(opName);
            //field order fills only the slots no explicit add*Argument position claims
            Set<Integer> explicitIntSlots = explicitSlots(explicitIndicesCount, OpNamespace.ArgDescriptor.ArgType.INT64);
            Set<Integer> explicitFloatSlots = explicitSlots(explicitIndicesCount, OpNamespace.ArgDescriptor.ArgType.DOUBLE);
            Set<Integer> explicitBoolSlots = explicitSlots(explicitIndicesCount, OpNamespace.ArgDescriptor.ArgType.BOOL);

            for(ResolvedFieldDeclaration field : fields) {
                if(!constructorNamesEncountered.contains(field.getName()) && typeNameOrArrayOfTypeNameMatches(field.getType().describe(),SDVariable.class.getName(),INDArray.class.getName())) {
                    if(outputNames.contains(field.getName())) {
                        argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                .sourceOfProposal(FIELD_PROPOSAL_SOURCE)
                                .proposalWeight(99.0)
                                .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                        .setArgType(OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR)
                                        .setName(field.getName())
                                        .setIsArray(field.getType().describe().contains("[]"))
                                        .setArgIndex(outputIdx)
                                        .build()).build());
                        outputIdx++;
                    } else if(!constructorNamesEncountered.contains(field.getName())){
                        argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                .sourceOfProposal(FIELD_PROPOSAL_SOURCE)
                                .proposalWeight(99.0)
                                .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                        .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                        .setName(field.getName())
                                        .setIsArray(field.getType().describe().contains("[]"))
                                        .setArgIndex(inputIdx)
                                        .build()).build());
                        inputIdx++;
                    }
                } else if(!constructorNamesEncountered.contains(field.getName()) && typeNameOrArrayOfTypeNameMatches(field.getType().describe(),int.class.getName(),long.class.getName(),Long.class.getName(),Integer.class.getName())) {
                    Integer explicit = explicitSlot(explicitIndicesCount, field.getName(), OpNamespace.ArgDescriptor.ArgType.INT64);
                    if(unpassedField(opName, clazz, field.getName(), OpNamespace.ArgDescriptor.ArgType.INT64,
                            fieldOrderExempt, passedScalarTypes, invocationNames)) {
                        //reported: no slot
                    } else if(explicit != null) {
                        //the class hands this field to the op at an explicit addIArgument position: that is its slot
                        argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                .sourceOfProposal(FIELD_PROPOSAL_SOURCE)
                                .proposalWeight(99.0)
                                .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                        .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                        .setName(field.getName())
                                        .setIsArray(field.getType().describe().contains("[]"))
                                        .setArgIndex(explicit)
                                        .build()).build());
                        if(isArrayType(field.getType().describe()))
                            afterIntArrayField = true;
                    } else if(afterIntArrayField) {
                        findings.add(PublishedOpDescriptors.finding(PublishedOpDescriptors.Kind.UNFIXED_INDEX, opName,
                                OpNamespace.ArgDescriptor.ArgType.INT64.name(), clazz.getSimpleName() + ".java field",
                                field.getName() + " after an integer array"));
                    } else {
                        while(explicitIntSlots.contains(intIdx))
                            intIdx++;
                        if(countSlots.contains(intIdx)) {
                            //the slot holds a count (addIArgument(dims.length)): no field names it
                            intIdx++;
                        } else {
                            argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                    .sourceOfProposal(FIELD_PROPOSAL_SOURCE)
                                    .proposalWeight(99.0)
                                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                            .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                            .setName(field.getName())
                                            .setIsArray(field.getType().describe().contains("[]"))
                                            .setArgIndex(intIdx)
                                            .build()).build());
                            intIdx++;
                            if(isArrayType(field.getType().describe()))
                                afterIntArrayField = true;
                        }
                    }
                } else if(!constructorNamesEncountered.contains(field.getName()) && typeNameOrArrayOfTypeNameMatches(field.getType().describe(),double.class.getName(),float.class.getName(),Double.class.getName(),Float.class.getName())) {
                    if(!unpassedField(opName, clazz, field.getName(), OpNamespace.ArgDescriptor.ArgType.DOUBLE,
                            fieldOrderExempt, passedScalarTypes, invocationNames)) {
                        //an explicit addTArgument position is the slot; field order fills the unclaimed ones
                        Integer explicit = explicitSlot(explicitIndicesCount, field.getName(), OpNamespace.ArgDescriptor.ArgType.DOUBLE);
                        if(explicit == null)
                            while(explicitFloatSlots.contains(floatIdx))
                                floatIdx++;
                        argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                .sourceOfProposal(FIELD_PROPOSAL_SOURCE)
                                .proposalWeight(99.0)
                                .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                        .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                        .setName(field.getName())
                                        .setIsArray(field.getType().describe().contains("[]"))
                                        .setArgIndex(explicit != null ? explicit : floatIdx)
                                        .build()).build());
                        if(explicit == null)
                            floatIdx++;
                    }
                } else if(!constructorNamesEncountered.contains(field.getName()) && booleansPassedAsInts.contains(field.getName())) {
                    //a flag field the class hands to the op as an integer: its slot is where addIArgument puts it
                    Counter<Integer> counter = paramIndicesCount.getCounter(Pair.of(field.getName(), OpNamespace.ArgDescriptor.ArgType.INT64));
                    if(counter != null)
                        argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                .sourceOfProposal(FIELD_PROPOSAL_SOURCE)
                                .proposalWeight(99.0)
                                .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                        .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                        .setName(field.getName())
                                        .setIsArray(false)
                                        .setArgIndex(counter.argMax())
                                        .build()).build());
                } else if(!constructorNamesEncountered.contains(field.getName()) && !booleansPassedAsInts.contains(field.getName())
                        && typeNameOrArrayOfTypeNameMatches(field.getType().describe(),Boolean.class.getName(),boolean.class.getName())) {
                    if(!unpassedField(opName, clazz, field.getName(), OpNamespace.ArgDescriptor.ArgType.BOOL,
                            fieldOrderExempt, passedScalarTypes, invocationNames)) {
                        //an explicit addBArgument position is the slot (TensorArray: addBArgument(clearOnRead, true) puts
                        //clearOnRead at 0 though elementTypeFromWrites is declared first); field order fills the unclaimed ones
                        Integer explicit = explicitSlot(explicitIndicesCount, field.getName(), OpNamespace.ArgDescriptor.ArgType.BOOL);
                        if(explicit == null)
                            while(explicitBoolSlots.contains(boolIdx))
                                boolIdx++;
                        argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                .sourceOfProposal(FIELD_PROPOSAL_SOURCE)
                                .proposalWeight(99.0)
                                .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                        .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                        .setName(field.getName())
                                        .setIsArray(field.getType().describe().contains("[]"))
                                        .setArgIndex(explicit != null ? explicit : boolIdx)
                                        .build()).build());
                        if(explicit == null)
                            boolIdx++;
                    }
                }
            }

            if(funcInstance instanceof BaseReduceOp ||
                    funcInstance instanceof BaseReduceBoolOp || funcInstance instanceof BaseReduceSameOp) {
                if(!containsProposalWithDescriptorName("keepDims",argDescriptorProposals)) {
                    argDescriptorProposals.add(ArgDescriptorProposal.builder()
                            .sourceOfProposal("java")
                            .proposalWeight(9999.0)
                            .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                    .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                    .setName("keepDims")
                                    .setIsArray(false)
                                    .setArgIndex(boolIdx)
                                    .build()).build());



                    argDescriptorProposals.add(ArgDescriptorProposal.builder()
                            .sourceOfProposal("java")
                            .proposalWeight(9999.0)
                            .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                    .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                    .setName("dimensions")
                                    .setIsArray(true)
                                    .setArgIndex(intIdx)
                                    .build()).build());

                    argDescriptorProposals.add(ArgDescriptorProposal.builder()
                            .sourceOfProposal("java")
                            .proposalWeight(9999.0)
                            .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                    .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                    .setName("dimensions")
                                    .setIsArray(false)
                                    .setArgIndex(1)
                                    .build()).build());
                }


                if(funcInstance instanceof ArgMax || funcInstance instanceof ArgMin) {
                    argDescriptorProposals.add(ArgDescriptorProposal.builder()
                            .sourceOfProposal("java")
                            .proposalWeight(99999.0)
                            .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                    .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                    .setName("dimensions")
                                    .setIsArray(true)
                                    .setArgIndex(intIdx)
                                    .build()).build());


                }





                if(!containsProposalWithDescriptorName("dimensions",argDescriptorProposals)) {
                    argDescriptorProposals.add(ArgDescriptorProposal.builder()
                            .sourceOfProposal("java")
                            .proposalWeight(9999.0)
                            .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                    .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                    .setName("dimensions")
                                    .setIsArray(true)
                                    .setArgIndex(0)
                                    .build()).build());

                }
            }


            if(funcInstance instanceof BaseTransformBoolOp) {
                BaseTransformBoolOp baseTransformBoolOp = (BaseTransformBoolOp) funcInstance;
                if(baseTransformBoolOp.getOpType() == Op.Type.PAIRWISE_BOOL) {
                    if(numProposalsWithType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR,argDescriptorProposals) < 2) {
                        argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                .sourceOfProposal("java")
                                .proposalWeight(9999.0)
                                .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                        .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                        .setName("y")
                                        .setIsArray(false)
                                        .setArgIndex(1)
                                        .build()).build());
                    }
                }
            }

            if(funcInstance instanceof BaseDynamicTransformOp) {
                if(!containsProposalWithDescriptorName("inPlace",argDescriptorProposals)) {
                    argDescriptorProposals.add(ArgDescriptorProposal.builder()
                            .sourceOfProposal("java")
                            .proposalWeight(9999.0)
                            .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                    .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                    .setName("inPlace")
                                    .setIsArray(false)
                                    .setArgIndex(boolIdx)
                                    .build()).build());
                }
            }

            // maxpool2d/maxpool2d_bp reserve iArg 9 (extraParam0, the avg/pnorm divisor; MAX never reads it) so isNCHW keeps
            // slot 10 as in every pooling op (maxpool2d.cpp, maxpool_with_argmax.cpp). Exact names: adaptive_maxpool2d*
            // takes only outputH/outputW/isNCHW (adaptive_pooling.cpp) and has no slot 9.
            if(name.equals("maxpool2d") || name.equals("maxpool2d_bp")) {
                if(!containsProposalWithDescriptorName("extraParam0",argDescriptorProposals)) {
                    argDescriptorProposals.add(ArgDescriptorProposal.builder()
                            .sourceOfProposal("extraParam0")
                            .proposalWeight(9999.0)
                            .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                    .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                    .setName("extraParam0")
                                    .setIsArray(false)
                                    .setArgIndex(9)
                                    .build()).build());
                }
            }

            if(name.contains("scatter_update")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("java")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("indices")
                                .setIsArray(false)
                                .setArgIndex(2)
                                .build()).build());

            }


            if(name.contains("fill")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("java")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("shape")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());
                //INPUT 1 is the fill value (auto fillValue = INPUT_VARIABLE(1)); the C++ proposal names it. A
                //forced "result" here only read as an input once output names were standardized to "outputs".
            }

            if(name.contains("loop_cond")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("java")
                        .proposalWeight(9999.0)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("input")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());

            }


            if(name.equals("top_k")) {
                if(!containsProposalWithDescriptorName("sorted",argDescriptorProposals)) {
                    argDescriptorProposals.add(ArgDescriptorProposal.builder()
                            .sourceOfProposal("sorted")
                            .proposalWeight(9999.0)
                            .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                    .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                    .setName("sorted")
                                    .setIsArray(false)
                                    .setArgIndex(0)
                                    .build()).build());
                }
            }

            //dummy output tensor
            if(name.equals("next_iteration")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .proposalWeight(9999.0)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(0)
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR)
                                .setName("output").build())
                        .build());
            }

            if(!containsOutputTensor(argDescriptorProposals)) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("z")
                        .proposalWeight(9999.0)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR)
                                .setName("z")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());
            }

            if(name.equals("gather")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("axis")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                .setName("axis")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());
            }

            if(name.equals("pow")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("pow")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("pow")
                                .setIsArray(false)
                                .setArgIndex(1)
                                .build()).build());
            }

            if(name.equals("concat")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("isDynamicAxis")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                .setName("isDynamicAxis")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("concatDimension")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("isDynamicAxis")
                                .setIsArray(false)
                                .setArgIndex(1)
                                .build()).build());
            }

            if(name.equals("merge")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .proposalWeight(99999.0)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(0)
                                .setIsArray(true)
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("inputs").build())
                        .build());
            }



            // numSplit sits where each wrapper passes it: Split passes addIArgument(numSplit, splitDim), SplitV passes
            // addIArgument(splitDim, numSplit). Slot 0 of split_v is its axis (split_v.cpp reads only INT_ARG(0)).
            if(name.equals("split") || name.equals("split_v")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("numSplit")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                .setName("numSplit")
                                .setIsArray(false)
                                .setArgIndex(name.equals("split") ? 0 : 1)
                                .build()).build());
            }

            if(name.equals("reshape")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("shape")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                .setName("shape")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());

                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("shape")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("shape")
                                .setIsArray(false)
                                .setArgIndex(1)
                                .build()).build());

            }

            if(name.equals("create")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("java")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                .setName("outputType")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());

                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("java")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                .setName("order")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("java")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                .setName("outputType")
                                .setIsArray(false)
                                .setArgIndex(1)
                                .build()).build());
            }

            if(name.equals("eye")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("numRows")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                .setName("numRows")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());

                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("numCols")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                .setName("numCols")
                                .setIsArray(false)
                                .setArgIndex(1)
                                .build()).build());

                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("batchDimension")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                .setName("batchDimension")
                                .setIsArray(true)
                                .setArgIndex(2)
                                .build()).build());

                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("dataType")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                .setName("dataType")
                                .setIsArray(false)
                                .setArgIndex(3)
                                .build()).build());


                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("dataType")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                .setName("dataType")
                                .setIsArray(true)
                                .setArgIndex(0)
                                .build()).build());
            }



            if(name.equals("bincount")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("cpp")
                        .proposalWeight(Double.MAX_VALUE)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                .setName("outputType")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());

                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("cpp")
                        .proposalWeight(Double.POSITIVE_INFINITY)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("values")
                                .setIsArray(false)
                                .setArgIndex(0)
                                .build()).build());

                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("cpp")
                        .proposalWeight(Double.POSITIVE_INFINITY)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("weights")
                                .setIsArray(false)
                                .setArgIndex(1)
                                .build()).build());

                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("cpp")
                        .proposalWeight(Double.POSITIVE_INFINITY)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("min")
                                .setIsArray(false)
                                .setArgIndex(2)
                                .build()).build());


                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .sourceOfProposal("cpp")
                        .proposalWeight(Double.POSITIVE_INFINITY)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                .setName("max")
                                .setIsArray(false)
                                .setArgIndex(3)
                                .build()).build());

            }

            if(name.equals("while") || name.equals("enter") || name.equals("exit") || name.equals("next_iteration")
                    || name.equals("loop_cond") || name.equals("switch") || name.equals("While")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .proposalWeight(9999.0)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(0)
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.STRING)
                                .setName("frameName").build())
                        .build());
            }

            if(name.equals("resize_bilinear")) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .proposalWeight(99999.0)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(0)
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                .setName("alignCorners").build())
                        .build());

                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .proposalWeight(99999.0)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(1)
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                .setName("halfPixelCenters").build())
                        .build());
            }

            if(funcInstance instanceof BaseTransformSameOp || funcInstance instanceof BaseTransformOp || funcInstance instanceof BaseDynamicTransformOp) {
                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                        .proposalWeight(9999.0)
                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(0)
                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                .setName("dataType").build())
                        .build());
            }


        } catch(Exception e) {
            log.error("Failed to resolve Java source arg descriptors for op", e);
        }
    }


    private static ResolvedFieldDeclaration getResolve(FieldDeclaration input) {
        try {
            return input.resolve();
        }catch(Exception e) {
            return null;
        }
    }


    private  SourceRoot initSourceRoot(File nd4jApiRootDir) {
        CombinedTypeSolver typeSolver = new CombinedTypeSolver();
        typeSolver.add(new ReflectionTypeSolver(false));
        typeSolver.add(new JavaParserTypeSolver(nd4jApiRootDir));
        JavaSymbolSolver symbolSolver = new JavaSymbolSolver(typeSolver);
        StaticJavaParser.getConfiguration().setSymbolResolver(symbolSolver);
        SourceRoot sourceRoot = new SourceRoot(nd4jApiRootDir.toPath(),new ParserConfiguration().setSymbolResolver(symbolSolver));
        return sourceRoot;
    }

    @Override
    public Map<String, List<ArgDescriptorProposal>> getProposals() {
        return doReflectionsExtraction();
    }

    @Override
    public OpNamespace.OpDescriptor.OpDeclarationType typeFor(String name) {
        return opTypes.get(name);
    }

    /**
     * Source label of proposals derived from fields rather than constructor parameters. Field proposals carry
     * no index information (their index is the declaration order), so on equal weight a constructor parameter
     * proposal for the same slot wins.
     */
    public static final String FIELD_PROPOSAL_SOURCE = "javaField";

    private static boolean forwardsToOwnConstructor(ConstructorDeclaration constructor) {
        return !constructor.getBody().getStatements().isEmpty()
                && constructor.getBody().getStatement(0).isExplicitConstructorInvocationStmt()
                && constructor.getBody().getStatement(0).asExplicitConstructorInvocationStmt().isThis();
    }

    private static boolean takesSameDiff(ResolvedConstructorDeclaration constructor) {
        for(int i = 0; i < constructor.getNumberOfParams(); i++) {
            if(constructor.getParam(i).describeType().endsWith("SameDiff"))
                return true;
        }
        return false;
    }

    private static boolean takesBoolean(ResolvedConstructorDeclaration constructor) {
        for(int i = 0; i < constructor.getNumberOfParams(); i++) {
            if(constructor.getParam(i).describeType().equals("boolean"))
                return true;
        }
        return false;
    }

    private static boolean hasHelperParam(ResolvedConstructorDeclaration constructor) {
        for(int i = 0; i < constructor.getNumberOfParams(); i++) {
            ResolvedParameterDeclaration param = constructor.getParam(i);
            if(!isValidParam(param) && !param.describeType().endsWith("SameDiff"))
                return true;
        }
        return false;
    }

    /**
     * Names a class hands to the op only as outputs: arguments of addOutputArgument(...) and of the outputs
     * parameter of a super(...) constructor, e.g. AdaDeltaUpdater passing its state arrays to
     * super(new INDArray[]{...inputs}, new INDArray[]{...outputs}). Without this, constructor parameters
     * whose names are not in {@link ArgDescriptorParserUtils#outputNames} were emitted as extra inputs.
     * A name that is also passed as an input (in-place ops) is not an output-only name.
     */
    private Set<String> namesPassedAsOutputs(CompilationUnit cu, Class<?> clazz) {
        Set<String> outputs = new HashSet<>();
        Set<String> inputs = new HashSet<>();
        cu.findAll(MethodCallExpr.class).forEach(call -> {
            if(call.getNameAsString().equals(ADD_OUTPUT_ARGUMENT))
                call.getArguments().forEach(arg -> arg.findAll(NameExpr.class).forEach(n -> outputs.add(n.getNameAsString())));
            else if(call.getNameAsString().equals(ADD_INPUT_ARGUMENT))
                call.getArguments().forEach(arg -> arg.findAll(NameExpr.class).forEach(n -> inputs.add(n.getNameAsString())));
            else if(call.getNameAsString().equals("add") || call.getNameAsString().equals("addAll")) {
                //the argument lists filled directly: Svd(input, full_matrices, s, u, v) calls
                //outputArguments.add(s) / .add(u) / .add(v), so s/u/v are outputs, not INPUT 1-3
                String list = call.getScope().map(JavaSourceArgDescriptorSource::argumentListName).orElse(null);
                Set<String> side = "outputArguments".equals(list) ? outputs : "inputArguments".equals(list) ? inputs : null;
                if(side != null)
                    call.getArguments().forEach(arg -> arg.findAll(NameExpr.class).forEach(n -> side.add(n.getNameAsString())));
            }
        });
        cu.findAll(ExplicitConstructorInvocationStmt.class).stream().filter(call -> !call.isThis()).forEach(call -> {
            List<String> paramNames = superConstructorParamNames(call, cu, clazz);
            for(int i = 0; i < call.getArguments().size() && i < paramNames.size(); i++) {
                String paramName = paramNames.get(i);
                if(paramName == null)
                    continue;
                Set<String> side = paramName.toLowerCase().startsWith("output") ? outputs
                        : paramName.toLowerCase().startsWith("input") || paramName.equals("arg") || paramName.equals("args") ? inputs : null;
                if(side != null)
                    call.getArgument(i).findAll(NameExpr.class).forEach(n -> side.add(n.getNameAsString()));
            }
        });
        outputs.removeAll(inputs);
        return outputs;
    }

    /**
     * Boolean names a class hands to the op as integer arguments: {@code addIArgument(ArrayUtil.fromBoolean(fullUV), ...)}
     * or {@code addIArgument(flag ? 1 : 0)}, plus the names assigned to them ({@code fullUV = full_matrices}). The
     * native op reads such a flag as INT_ARG, so proposing it as a BOOL argument invents a B_ARG the op never reads
     * (svd: BOOL full_matrices / computeUv next to the INT_ARG(0..2) fullUV, calcUV, switchNum). A name the class
     * also hands to addBArgument stays a boolean argument.
     */
    private static Set<String> booleansPassedAsIntArguments(CompilationUnit cu) {
        Set<String> asInts = new HashSet<>();
        Set<String> asBools = new HashSet<>();
        cu.findAll(MethodCallExpr.class).forEach(call -> {
            if(call.getNameAsString().equals(ADD_I_ARGUMENT_INVOCATION)) {
                for(Expression argument : call.getArguments()) {
                    argument.findAll(MethodCallExpr.class).stream()
                            .filter(inner -> inner.getNameAsString().equals("fromBoolean"))
                            .forEach(inner -> inner.getArguments().forEach(flag -> addFlagName(flag, asInts)));
                    argument.findAll(ConditionalExpr.class).stream()
                            .filter(conditional -> conditional.getThenExpr().isIntegerLiteralExpr()
                                    && conditional.getElseExpr().isIntegerLiteralExpr())
                            .forEach(conditional -> addFlagName(conditional.getCondition(), asInts));
                }
            } else if(call.getNameAsString().equals(ADD_B_ARGUMENT_INVOCATION)) {
                call.getArguments().forEach(argument -> addFlagName(argument, asBools));
            }
        });
        boolean grew = !asInts.isEmpty();
        while(grew) {
            grew = false;
            for(AssignExpr assign : cu.findAll(AssignExpr.class)) {
                if(assign.getOperator() != AssignExpr.Operator.ASSIGN)
                    continue;
                Set<String> target = new HashSet<>();
                addFlagName(assign.getTarget(), target);
                if(!target.isEmpty() && asInts.contains(target.iterator().next())) {
                    Set<String> source = new HashSet<>();
                    addFlagName(assign.getValue(), source);
                    grew |= asInts.addAll(source);
                }
            }
        }
        asInts.removeAll(asBools);
        return asInts;
    }

    /**
     * The flag an integer argument expression hands over ({@code flag ? 1 : 0}, {@code ArrayUtil.fromBoolean(flag)}),
     * or null when the expression is no such flag conversion.
     */
    private static String intArgumentFlagName(Expression argument) {
        Expression expression = argument;
        while(expression.isEnclosedExpr())
            expression = expression.asEnclosedExpr().getInner();
        Set<String> names = new HashSet<>();
        if(expression.isConditionalExpr()
                && expression.asConditionalExpr().getThenExpr().isIntegerLiteralExpr()
                && expression.asConditionalExpr().getElseExpr().isIntegerLiteralExpr())
            addFlagName(expression.asConditionalExpr().getCondition(), names);
        else if(expression.isMethodCallExpr() && expression.asMethodCallExpr().getNameAsString().equals("fromBoolean")
                && expression.asMethodCallExpr().getArguments().size() == 1)
            addFlagName(expression.asMethodCallExpr().getArgument(0), names);
        return names.isEmpty() ? null : names.iterator().next();
    }

    /**
     * The position explicit add*Argument calls give {@code name} as {@code type}, or null when none does.
     */
    private static Integer explicitSlot(CounterMap<Pair<String, OpNamespace.ArgDescriptor.ArgType>, Integer> explicitIndicesCount,
                                        String name, OpNamespace.ArgDescriptor.ArgType type) {
        Counter<Integer> counter = explicitIndicesCount.getCounter(Pair.of(name, type));
        return counter == null || counter.isEmpty() ? null : counter.argMax();
    }

    /**
     * Every position explicit add*Argument calls give some name as {@code type}.
     */
    private static Set<Integer> explicitSlots(CounterMap<Pair<String, OpNamespace.ArgDescriptor.ArgType>, Integer> explicitIndicesCount,
                                              OpNamespace.ArgDescriptor.ArgType type) {
        Set<Integer> slots = new HashSet<>();
        for(Pair<String, OpNamespace.ArgDescriptor.ArgType> key : explicitIndicesCount.keySet()) {
            Integer slot = key.getSecond() == type ? explicitSlot(explicitIndicesCount, key.getFirst(), type) : null;
            if(slot != null)
                slots.add(slot);
        }
        return slots;
    }

    /**
     * The number of arguments the statements before {@code call} in its block already appended with the same
     * {@code invocation} (addIArgument, addBArgument or addTArgument, on this, super or no scope):
     * {@code addIArgument(scaleH); addIArgument(scaleW); addIArgument(nchw ? 1 : 0);} puts the flag in slot 2, not
     * slot 0. -1 after an array argument: the following positions depend on its length.
     */
    private static int precedingArgumentCount(MethodCallExpr call, String invocation) {
        Optional<Node> statement = call.getParentNode();
        while(statement.isPresent() && !(statement.get() instanceof ExpressionStmt))
            statement = statement.get().getParentNode();
        if(!statement.isPresent() || !statement.get().getParentNode().isPresent()
                || !(statement.get().getParentNode().get() instanceof BlockStmt))
            return 0;
        int count = 0;
        for(Statement sibling : ((BlockStmt) statement.get().getParentNode().get()).getStatements()) {
            if(sibling == statement.get())
                break;
            if(!sibling.isExpressionStmt() || !sibling.asExpressionStmt().getExpression().isMethodCallExpr())
                continue;
            MethodCallExpr previous = sibling.asExpressionStmt().getExpression().asMethodCallExpr();
            boolean ownCall = !previous.getScope().isPresent() || previous.getScope().get().isThisExpr()
                    || previous.getScope().get().isSuperExpr();
            if(ownCall && previous.getNameAsString().equals(invocation)) {
                for(Expression argument : previous.getArguments()) {
                    if(isArrayExpression(argument))
                        return -1;
                    count++;
                }
            }
        }
        return count;
    }

    /**
     * Whether an argument expression is an array ({@code addIArgument(axesX)} appends axesX.length slots).
     */
    private static boolean isArrayExpression(Expression argument) {
        try {
            return argument.calculateResolvedType().isArray();
        } catch(Exception | StackOverflowError e) {
            return false;
        }
    }

    /**
     * Adds the variable a plain flag expression names ({@code flag}, {@code this.flag}) to {@code names}.
     */
    private static void addFlagName(Expression expression, Set<String> names) {
        if(expression.isEnclosedExpr())
            addFlagName(expression.asEnclosedExpr().getInner(), names);
        else if(expression.isNameExpr())
            names.add(expression.asNameExpr().getNameAsString());
        else if(expression.isFieldAccessExpr() && expression.asFieldAccessExpr().getScope().isThisExpr())
            names.add(expression.asFieldAccessExpr().getNameAsString());
    }

    /**
     * The name of the op argument list an expression denotes ({@code outputArguments}, {@code this.inputArguments}),
     * or null when it is not a plain field reference.
     */
    private static String argumentListName(Expression scope) {
        if(scope.isNameExpr())
            return scope.asNameExpr().getNameAsString();
        if(scope.isFieldAccessExpr() && scope.asFieldAccessExpr().getScope().isThisExpr())
            return scope.asFieldAccessExpr().getNameAsString();
        return null;
    }

    /**
     * The SameDiff-taking constructors declared by the superclasses of {@code clazz} that still implement
     * {@code family}, nearest superclass first. Superclasses without source under the nd4j-api root contribute none.
     */
    private List<ResolvedConstructorDeclaration> inheritedSameDiffConstructors(Class<?> clazz, Class<?> family) {
        List<ResolvedConstructorDeclaration> inherited = new ArrayList<>();
        for(Class<?> superClass = clazz.getSuperclass();
            superClass != null && family.isAssignableFrom(superClass) && superClass.getPackage() != null;
            superClass = superClass.getSuperclass()) {
            CompilationUnit superUnit;
            try {
                superUnit = sourceRoot.parse(superClass.getPackage().getName(), superClass.getSimpleName() + ".java");
            } catch(Exception e) {
                continue;
            }
            String simpleName = superClass.getSimpleName();
            superUnit.findAll(ConstructorDeclaration.class).stream()
                    .filter(constructor -> constructor.getNameAsString().equals(simpleName))
                    .map(ConstructorDeclaration::resolve)
                    .filter(constructor -> constructor.getNumberOfParams() > 0)
                    .filter(JavaSourceArgDescriptorSource::takesSameDiff)
                    .forEach(inherited::add);
        }
        return inherited;
    }

    /**
     * Parameter names of the superclass constructor a super(...) call invokes. The symbol solver cannot resolve
     * every call (RmsNormBp: super(gamma != null ? new INDArray[]{...} : new INDArray[]{...}, buildOutputs(...)));
     * the target is then matched syntactically among the superclass source's constructors by arity and by the
     * static types of the arguments that can be read off the source (array creations, casts, conditionals,
     * parameters and fields, methods of the class). An argument whose type cannot be read matches any parameter;
     * a call matching no or several constructors names no parameters.
     */
    private List<String> superConstructorParamNames(ExplicitConstructorInvocationStmt call, CompilationUnit cu, Class<?> clazz) {
        List<String> names = new ArrayList<>();
        try {
            //the combined solver resolves nd4j-api classes through reflection first (ReflectionTypeSolver(false)
            //sees the classpath), and reflected parameters are named arg0, arg1, ... unless javac kept them: with
            //those names RmsNormBp's super(inputs, outputs) put gradIn/gradGamma on the input side and they were
            //emitted as INPUT[3]/INPUT[4]. Only source-backed names count; otherwise read the superclass source.
            ResolvedConstructorDeclaration target = call.resolve();
            List<String> resolvedNames = new ArrayList<>();
            boolean sourceNames = true;
            for(int i = 0; i < target.getNumberOfParams() && sourceNames; i++) {
                String paramName;
                try {
                    paramName = target.getParam(i).getName();
                } catch(Exception e) {
                    paramName = null;
                }
                sourceNames = paramName != null && !paramName.matches("arg\\d+");
                resolvedNames.add(paramName);
            }
            if(sourceNames)
                return resolvedNames;
        } catch(Exception e) {
            //fall through to the syntactic match
        }

        Class<?> superClass = clazz.getSuperclass();
        if(superClass == null || superClass.getPackage() == null)
            return names;
        CompilationUnit superUnit;
        try {
            superUnit = sourceRoot.parse(superClass.getPackage().getName(), superClass.getSimpleName() + ".java");
        } catch(Exception e) {
            return names;
        }

        List<String> argTypes = new ArrayList<>();
        for(Expression argument : call.getArguments())
            argTypes.add(staticType(argument, call, cu));

        ConstructorDeclaration match = null;
        for(ConstructorDeclaration candidate : superUnit.findAll(ConstructorDeclaration.class)) {
            if(!candidate.getNameAsString().equals(superClass.getSimpleName())
                    || candidate.getParameters().size() != argTypes.size())
                continue;
            boolean matches = true;
            for(int i = 0; i < argTypes.size() && matches; i++) {
                Parameter parameter = candidate.getParameter(i);
                String paramType = simpleTypeName(parameter.getType().asString()) + (parameter.isVarArgs() ? "[]" : "");
                matches = argTypes.get(i) == null || argTypes.get(i).equals(paramType);
            }
            if(!matches)
                continue;
            if(match != null)
                return names;
            match = candidate;
        }
        if(match != null)
            match.getParameters().forEach(parameter -> names.add(parameter.getNameAsString()));
        return names;
    }

    /**
     * The simple static type of an expression as far as the source states it ({@code INDArray[]}), or null.
     */
    private static String staticType(Expression expression, Node context, CompilationUnit cu) {
        if(expression.isEnclosedExpr())
            return staticType(expression.asEnclosedExpr().getInner(), context, cu);
        if(expression.isArrayCreationExpr()) {
            ArrayCreationExpr creation = expression.asArrayCreationExpr();
            StringBuilder type = new StringBuilder(simpleTypeName(creation.getElementType().asString()));
            for(int i = 0; i < creation.getLevels().size(); i++)
                type.append("[]");
            return type.toString();
        }
        if(expression.isCastExpr())
            return simpleTypeName(expression.asCastExpr().getType().asString());
        if(expression.isObjectCreationExpr())
            return simpleTypeName(expression.asObjectCreationExpr().getType().getNameAsString());
        if(expression.isConditionalExpr()) {
            String thenType = staticType(expression.asConditionalExpr().getThenExpr(), context, cu);
            return thenType != null ? thenType : staticType(expression.asConditionalExpr().getElseExpr(), context, cu);
        }
        if(expression.isNameExpr()) {
            String name = expression.asNameExpr().getNameAsString();
            Optional<CallableDeclaration> callable = context.findAncestor(CallableDeclaration.class);
            if(callable.isPresent()) {
                for(Object parameter : callable.get().getParameters()) {
                    Parameter p = (Parameter) parameter;
                    if(p.getNameAsString().equals(name))
                        return simpleTypeName(p.getType().asString()) + (p.isVarArgs() ? "[]" : "");
                }
            }
            for(FieldDeclaration field : cu.findAll(FieldDeclaration.class)) {
                for(VariableDeclarator variable : field.getVariables()) {
                    if(variable.getNameAsString().equals(name))
                        return simpleTypeName(variable.getType().asString());
                }
            }
            return null;
        }
        if(expression.isMethodCallExpr() && !expression.asMethodCallExpr().getScope().isPresent()) {
            String type = null;
            for(MethodDeclaration method : cu.findAll(MethodDeclaration.class)) {
                if(!method.getNameAsString().equals(expression.asMethodCallExpr().getNameAsString()))
                    continue;
                String returned = simpleTypeName(method.getType().asString());
                if(type != null && !type.equals(returned))
                    return null;
                type = returned;
            }
            return type;
        }
        return null;
    }

    /**
     * {@code org.nd4j.linalg.api.ndarray.INDArray[]} and {@code List<INDArray>} as {@code INDArray[]} and {@code List}.
     */
    private static String simpleTypeName(String type) {
        String withoutGenerics = type.replaceAll("<.*>", "").trim();
        int dot = withoutGenerics.lastIndexOf('.', withoutGenerics.indexOf('[') >= 0 ? withoutGenerics.indexOf('[') : withoutGenerics.length());
        return dot >= 0 ? withoutGenerics.substring(dot + 1) : withoutGenerics;
    }
}
