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

import lombok.Builder;
import lombok.Getter;
import lombok.SneakyThrows;
import lombok.val;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.primitives.Pair;
import org.nd4j.descriptor.OpDeclarationDescriptor;
import org.nd4j.descriptor.PublishedOpDescriptors;
import org.nd4j.descriptor.proposal.ArgDescriptorProposal;
import org.nd4j.descriptor.proposal.ArgDescriptorSource;
import org.nd4j.ir.OpNamespace;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.nio.file.FileVisitOption;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.nd4j.descriptor.proposal.impl.ArgDescriptorParserUtils.*;


public class Libnd4jArgDescriptorSource implements ArgDescriptorSource {

    private static final Logger log = LoggerFactory.getLogger(Libnd4jArgDescriptorSource.class);

    private String libnd4jPath;
    private File libnd4jRootDir;
    private double weight;

    public final static String OP_IMPL = "OP_IMPL";
    public final static String DIVERGENT_OP_IMPL = "DIVERGENT_OP_IMPL";
    public final static String CONFIGURABLE_OP_IMPL = "CONFIGURABLE_OP_IMPL";
    public final static String REDUCTION_OP_IMPL = "REDUCTION_OP_IMPL";
    public final static String BROADCASTABLE_OP_IMPL = "BROADCASTABLE_OP_IMPL";
    public final static String BROADCASTABLE_BOOL_OP_IMPL = "BROADCASTABLE_BOOL_OP_IMPL";
    public final static String PLATFORM_IMPL = "PLATFORM_IMPL";
    public final static String PLATFORM_CHECK = "PLATFORM_CHECK";
    public final static String PLATFORM_TRANSFORM_STRICT_IMPL= "PLATFORM_TRANSFORM_STRICT_IMPL";
    public final static String RETURN = "return";
    public final static String INT_ARG = "INT_ARG";
    public final static String I_ARG = "I_ARG";
    public final static String INPUT_VARIABLE = "INPUT_VARIABLE";
    public final static String OUTPUT_VARIABLE = "OUTPUT_VARIABLE";
    public final static String OUTPUT_NULLIFIED = "OUTPUT_NULLIFIED";
    public final static String INPUT_LIST = "INPUT_LIST";
    public final static String T_ARG = "T_ARG";
    public final static String B_ARG = "B_ARG";
    public final static String DECLARE_SYN = "DECLARE_SYN";
    public final static String DEFAULT_LIBND4J_DIRECTORY = "../../libnd4j";
    public final static int BROADCASTABLE_OP_IMPL_DEFAULT_NIN = 2;
    public final static int BROADCASTABLE_OP_IMPL_DEFAULT_NOUT = 1;
    public final static String CUSTOM_OP_IMPL = "CUSTOM_OP_IMPL";
    // Same signature as CUSTOM_OP_IMPL (system/op_boilerplate.h). It must be matched before the
    // bare OP_IMPL suffix check, otherwise the macro name itself is taken as the op name.
    public final static String NATIVE_HOST_LOOP_OP_IMPL = "NATIVE_HOST_LOOP_OP_IMPL";
    public final static String BOOLEAN_OP_IMPL = "BOOLEAN_OP_IMPL";
    public final static String LIST_OP_IMPL = "LIST_OP_IMPL";
    public final static String LOGIC_OP_IMPL = "LOGIC_OP_IMPL";

    //note this allows either a declaration like: auto variableNum = SOME_DECLARATION(0); or auto variableNum = SOME_DECLARATION(0) == 1;
    public final static String ARG_DECLARATION = "(\\w+\\s)+\\w+\\s*=\\s*[A-Z]+_[A-Z]+\\(\\d+\\);";
    public final static String ARG_BOOL_EQUALS_DECLARATION = "(\\w+\\s)+\\w+\\s*=\\s*[A-Z]+_[A-Z]+\\(\\d+\\)\\s*[=!]=\\s*\\d+;";
    //"const int isNCHW = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;": optional argument 0 with its default
    //also "config.numHeads = block.getIArguments()->size() > 0 ? INT_ARG(0) : query->sizeAt(2);",
    //"bool aTranspose = (block.getIArguments()->size() > 0 ? INT_ARG(0) == 1 : false);" and "block.numB() > 0 ? B_ARG(0) : true"
    public final static String ARG_OPTIONAL_DECLARATION = "(?:(?:\\w+\\s+)+\\w+|\\w+(?:\\.|->)\\w+)\\s*=\\s*\\(?\\s*\\(?\\s*"
            + "block\\.(?:get[A-Za-z]+\\(\\)->size\\(\\)|num[A-Z]\\(\\))\\s*>=?\\s*\\d+\\s*\\)?\\s*\\?[^:;?]*\\b[A-Z]+_[A-Z]+\\(\\d+\\)[^:;?]*:\\s*[^;?]+;";
    //"const auto dtype = INT_ARG(0) ? FLOAT32 : ArrayOptions::dataType(x);" declares a value the argument selects,
    //not the argument: only a flag read as "name = X_ARG(n) ? 1 : 0" / "? true : false" names the argument itself
    public final static String ARG_AS_CONDITION = ".*=\\s*\\(?\\s*[A-Z]+_[A-Z]+\\(\\d+\\)\\s*\\)?\\s*\\?\\s*([^:;]+?)\\s*:\\s*([^;]+?)\\s*;";
    public final static String ARG_DECLARATION_WITH_VARIABLE = "(\\w+\\s)+\\w+\\s*=\\s*[A-Z]+_[A-Z]+\\([\\d\\w\\+-*\\/]+);";
    public final static String ARRAY_ASSIGNMENT = "\\w+\\[[\\w\\d]\\]\\s*=\\s*[A-Z]+_[A-Z]+\\s*\\([\\w\\d\\+\\-\\*\\/\\s]+\\);";

    @Getter
    private Map<String, OpNamespace.OpDescriptor.OpDeclarationType> opTypes = new HashMap<>();

    private Set<String> unencounteredAliasKeys = new HashSet<>();

    /** The scalar argument types whose literal reads bound an op's slots of that type ({@link #literalScalarBounds}). */
    public static final List<OpNamespace.ArgDescriptor.ArgType> SCALAR_TYPES = Collections.unmodifiableList(Arrays.asList(
            OpNamespace.ArgDescriptor.ArgType.INT64, OpNamespace.ArgDescriptor.ArgType.DOUBLE,
            OpNamespace.ArgDescriptor.ArgType.BOOL));

    //report rows (PublishedOpDescriptors.Kind) for reads that give no slot, and the reads no name was found for
    private final Set<String> findings = new LinkedHashSet<>();
    private final List<PublishedOpDescriptors.UnnamedRead> unnamedReads = new ArrayList<>();
    //op -> scalar type -> highest literal slot its C++ bodies and shape functions read (Integer.MAX_VALUE: open)
    private final Map<String, Map<OpNamespace.ArgDescriptor.ArgType, Integer>> scalarReads = new HashMap<>();
    //op -> scalar type -> highest slot its declaration macro requires (CUSTOM_OP_IMPL(..., TARGS, IARGS) minus one)
    private final Map<String, Map<OpNamespace.ArgDescriptor.ArgType, Integer>> declaredScalarSlots = new HashMap<>();
    //the source file being parsed and its lines as written, for the file:line of a finding
    private Path currentSourcePath;
    private List<String> currentSourceLines;

    /** UNFIXED_INDEX rows, in the order found. */
    public List<String> getFindings() {
        return new ArrayList<>(findings);
    }

    /** Slots read at a literal index without a name, candidates for UNNAMED rows. */
    public List<PublishedOpDescriptors.UnnamedRead> getUnnamedReads() {
        return unnamedReads;
    }

    @Builder
    public Libnd4jArgDescriptorSource(String libnd4jPath,double weight) {
        if(libnd4jPath == null)
            libnd4jPath = "../libnd4j";
        if(weight == 0)
            weight = 999;
        this.weight = weight;
        libnd4jRootDir = new File(libnd4jPath);
    }



    @SneakyThrows
    public Map<String, List<ArgDescriptorProposal>> doExtractArgDescriptors() {
        Map<String, List<ArgDescriptorProposal>> ret = new HashMap<>();
        List<OpDeclarationDescriptor> opDeclarationDescriptors = new ArrayList<>();
        Map<String,OpDeclarationDescriptor> descriptorMap = new HashMap<>();
        //arguments read in DECLARE_SHAPE_FN bodies, merged into their ops once every source file is parsed
        Map<String, List<ArgDescriptorProposal>> shapeFunctionProposals = new LinkedHashMap<>();
        //only include/ops the include directory, otherwise other misc folders get scanned
        List<Path> sources;
        try(Stream<Path> walk = Files.walk(new File(libnd4jRootDir,"include/ops").toPath(), new FileVisitOption[]{
                FileVisitOption.FOLLOW_LINKS
        })) {
            sources = walk.filter(path -> path.toFile().getAbsolutePath().endsWith(".cpp"))
                    //directory listing order is file system dependent: visit sources in a fixed order so that
                    //equally weighted proposals (and aliases declared across files) resolve the same way on every run
                    .sorted()
                    .collect(Collectors.toList());
        }
        Map<String, List<List<String>>> sharedHelpers = sharedBlockHelperBodies(sources);
        sources.forEach(path -> {
            try {
                List<String> sourceLines = Files.readAllLines(path);
                currentSourcePath = path;
                currentSourceLines = sourceLines;
                List<String> lines = inlineBlockHelpers(new ArrayList<>(sourceLines), sharedHelpers);
                //what a line declares is read from its code alone: a comment or a string literal that names a
                //declaration macro (a " * called from CUSTOM_OP_IMPL" doc block line, OpRegistrator.cpp's
                //"...NATIVE_HOST_LOOP_OP_IMPL; on a " message) opens no op
                List<String> code = codeLines(lines);
                boolean inOpBlock = false;
                boolean foundOp = false;
                boolean oneLineOp = false;
                List<String> inArgNames = new ArrayList<>();
                List<String> outArgNames = new ArrayList<>();
                List<String> tArgNames = new ArrayList<>();
                List<String> iArgNames = new ArrayList<>();
                List<String> bArgNames = new ArrayList<>();
                //variables holding block.getSArguments() in the current op body
                Set<String> stringArgAliases = new HashSet<>();
                List<Integer> inArgIndices = new ArrayList<>();
                List<Integer> outArgIndices = new ArrayList<>();
                List<Integer> tArgIndices = new ArrayList<>();
                List<Integer> iArgIndices = new ArrayList<>();
                List<Integer> bArgIndices = new ArrayList<>();

                OpDeclarationDescriptor opDeclarationDescriptor = null;
                OpDeclarationDescriptor.OpDeclarationDescriptorBuilder builder = OpDeclarationDescriptor.builder();
                int currentOpNin = -1,currentOpNout = -1,currentOpIntArgs = -1,currentOutTArgs = -1, currentOpBooleanArgs = -1;
                boolean hasNin = false,hasNout = false,hasIntArgs = false,hasTArgs = false,platformImpl = false;
                List<ArgDescriptorProposal> argDescriptorProposals = null;
                int currLineIdx = 0;
                String name = null;
                for (int lineIdx = 0; lineIdx < lines.size(); lineIdx++) {
                    //a trailing comment is not code: "bool biasCorrected = false;  // ... (bool)T_ARG(1) ..." reads no argument
                    String line = withoutSlotCasts(stripTrailingComment(lines.get(lineIdx)));
                    String lineCode = code.get(lineIdx);
                    currLineIdx = lineIdx;
                    //an op block normally ends at its final return statement (see endOfBlock). Bodies whose
                    //return sits inside a macro argument (BUILD_SINGLE_SELECTOR(type, return impl, ...)) never
                    //match that, so the next op declaration also closes the current block: otherwise the next
                    //op's arguments are attributed to this op and the next op itself is never emitted.
                    boolean nextOpStarts = inOpBlock && foundOp && startsOpDeclaration(lineCode);
                    if(line.trim().isEmpty() || line.trim().startsWith("//") || line.trim().length() == 1 || line.trim().isEmpty()) {
                        currLineIdx++;
                        continue;
                    }

                    if(!inOpBlock) {
                        if (opensDeclaration(lineCode, CUSTOM_OP_IMPL) || opensDeclaration(lineCode, NATIVE_HOST_LOOP_OP_IMPL)) {
                            // CUSTOM_OP_IMPL(NAME, NIN, NOUT, INPLACEABLE, TARGS, IARGS)
                            // NATIVE_HOST_LOOP_OP_IMPL(NAME, NIN, NOUT, INPLACEABLE, TARGS, IARGS)
                            foundOp = true;
                            String macro = opensDeclaration(lineCode, NATIVE_HOST_LOOP_OP_IMPL) ? NATIVE_HOST_LOOP_OP_IMPL : CUSTOM_OP_IMPL;
                            line = removeBracesFromDeclarationMacro(line, macro);
                            String[] split = declarationFields(line, macro, 6, path);
                            name = split[0];
                            opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.CUSTOM_OP_IMPL);



                            argDescriptorProposals = new ArrayList<>();



                            if(name.equals("argmax") || name.equals("argmin")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(99999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("dimensions")
                                                .setIsArray(true)
                                                .setArgIndex(0)
                                                .build()).build());


                            }

                            if(!name.equals("randomuniform") && !name.equals("bincount"))
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(9999999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                                .setName("dtype")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
                            else if(!name.equals("bincount")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(9999999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                                .setName("dataType")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
                            }

                            if(name.equals("split")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numSplit")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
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

                            if(name.equals("concat")) {
                                //isAxisInLastArr
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("isAxisInLastArr")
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
                                                .setName("concatDimension")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());
                            }

                            if(name.equals("dynamic_partition") || name.equals("dynamic_stitch")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("numPartitions")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numPartitions")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                            }


                            if(name.equals("dilation2d")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("isSameMode")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("isSameMode")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("rates")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("rates")
                                                .setIsArray(true)
                                                .setArgIndex(1)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("strides")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("strides")
                                                .setIsArray(true)
                                                .setArgIndex(2)
                                                .build()).build());

                            }



                            if(name.equals("extract_image_patches")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("isSameMode")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                                .setName("isSameMode")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                            }


                            if(name.equals("bincount")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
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








                            if(name.equals("max_pool_with_argmax")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("kH")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("kW")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("sH")
                                                .setIsArray(false)
                                                .setArgIndex(2)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("sW")
                                                .setIsArray(false)
                                                .setArgIndex(3)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("pH")
                                                .setIsArray(false)
                                                .setArgIndex(4)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("pW")
                                                .setIsArray(false)
                                                .setArgIndex(5)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("dH")
                                                .setIsArray(false)
                                                .setArgIndex(6)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("dW")
                                                .setIsArray(false)
                                                .setArgIndex(7)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("sameMode")
                                                .setIsArray(false)
                                                .setArgIndex(8)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("extraParam0")
                                                .setIsArray(false)
                                                .setArgIndex(9)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("isNHWC")
                                                .setIsArray(false)
                                                .setArgIndex(10)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                                .setName("includeBatchInIndex")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
                            }




                            if(name.equals("batchnorm")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("axes")
                                                .setIsArray(true)
                                                .setArgIndex(2)
                                                .build()).build());

                            }


                            if(name.equals("reshape")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("shapeArr")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("shape")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());

                            }

                            if(name.equals("lin_space")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("dataType")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                                .setName("dataType")
                                                .setIsArray(false)
                                                .setArgIndex(0)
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

                            if(name.equals("extract_image_patches")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("isSameMode")
                                                .setIsArray(false)
                                                .setArgIndex(6)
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
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                                .setName("dataType")
                                                .setIsArray(true)
                                                .setArgIndex(0)
                                                .build()).build());
                            }

                            if(name.equals("range")) {
                                List<ArgDescriptorProposal> finalArgDescriptorProposals = argDescriptorProposals;
                                Arrays.asList(OpNamespace.ArgDescriptor.ArgType.DOUBLE, OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR, OpNamespace.ArgDescriptor.ArgType.INT64).forEach(
                                        dataType -> {
                                            finalArgDescriptorProposals.add(ArgDescriptorProposal.builder()
                                                    .proposalWeight(Double.MAX_VALUE)
                                                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                            .setArgType(dataType)
                                                            .setName("from")
                                                            .setIsArray(false)
                                                            .setArgIndex(0)
                                                            .build()).build());

                                            finalArgDescriptorProposals.add(ArgDescriptorProposal.builder()
                                                    .sourceOfProposal("cpp")
                                                    .proposalWeight(Double.MAX_VALUE)
                                                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                            .setArgType(dataType)
                                                            .setName("to")
                                                            .setIsArray(false)
                                                            .setArgIndex(1)
                                                            .build()).build());

                                            finalArgDescriptorProposals.add(ArgDescriptorProposal.builder()
                                                    .sourceOfProposal("cpp")
                                                    .proposalWeight(Double.MAX_VALUE)
                                                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                            .setArgType(dataType)
                                                            .setName("step")
                                                            .setIsArray(true)
                                                            .setArgIndex(2)
                                                            .build()).build());
                                        }
                                );


                            }

                            if(name.equals("onehot")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("input")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("input")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("axis")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("depth")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());


                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("on")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("on")
                                                .setIsArray(false)
                                                .setArgIndex(2)
                                                .build()).build());



                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("off")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("off")
                                                .setIsArray(true)
                                                .setArgIndex(3)
                                                .build()).build());


                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("axis")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("axis")
                                                .setIsArray(true)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("depth")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("depth")
                                                .setIsArray(true)
                                                .setArgIndex(1)
                                                .build()).build());


                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("on")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                                .setName("on")
                                                .setIsArray(true)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("off")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                                .setName("off")
                                                .setIsArray(true)
                                                .setArgIndex(1)
                                                .build()).build());

                            }

                            if(name.equals("non_max_suppression")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("maxOutputSize")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("maxOutputSize")
                                                .setIsArray(false)
                                                .setArgIndex(2)
                                                .build()).build());
                            }

                            if(name.equals("pad")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("mode")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("mode")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
                            }

                            if(name.equals("range")) {
                                //add limit since it's not parseable and is primed to be ignored
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("l")
                                        .proposalWeight(9999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("l")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("l")
                                        .proposalWeight(9999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                                .setName("l")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("l")
                                        .proposalWeight(9999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("l")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());
                            }

                            if(name.equals("repeat")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("dimensions")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("dimensions")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
                            }

                            if (name.equals("decode_bitmap")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(9999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("start")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
                            }

                            if(name.equals("dilation2d")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("isSameMode")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("rates")
                                                .setIsArray(true)
                                                .setArgIndex(1)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("strides")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("strides")
                                                .setIsArray(true)
                                                .setArgIndex(2)
                                                .build()).build());
                            }

                            if(name.equals("standardize_bp")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("dimensions")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("dimensions")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("eps")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("eps")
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
                                //INPUT 1 is the fill value, named by its C++ read (auto fillValue = INPUT_VARIABLE(1));
                                //a forced "result" only read as an input while output names were renamed to "outputs"
                            }

                            if(name.contains("unsorted_")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("c++")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("input")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("c++")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("idxSegments")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("c++")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("numSegments")
                                                .setIsArray(false)
                                                .setArgIndex(2)
                                                .build()).build());


                            }




                            if(name.equals("lin_space")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("start")
                                        .proposalWeight(9999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("start")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("finish")
                                        .proposalWeight(9999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("finish")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("numOfElements")
                                        .proposalWeight(9999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("numOfElements")
                                                .setIsArray(false)
                                                .setArgIndex(2)
                                                .build()).build());
                            }

                            if(name.equals("embedding_lookup")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("input")
                                        .proposalWeight(9999999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("input")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("indices")
                                        .proposalWeight(9999999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("indices")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());
                            }


                            ret.put(name,argDescriptorProposals);
                            int nIn = Integer.parseInt(split[1].trim());
                            int nOut = Integer.parseInt(split[2].trim());
                            currentOpNin = nIn;
                            currentOpNout = nOut;
                            hasNin = true;
                            hasNout = true;
                            boolean inplaceAble = Boolean.parseBoolean(split[3].trim());
                            int tArgs = Integer.parseInt(split[4].trim());
                            int iArgs = Integer.parseInt(split[5].trim());

                            currentOpIntArgs = iArgs;
                            currentOutTArgs = tArgs;
                            hasIntArgs = true;
                            hasTArgs = true;

                            builder.name(name)
                                    .opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.CUSTOM_OP_IMPL)
                                    .nIn(nIn).nOut(nOut)
                                    .inplaceAble(inplaceAble)
                                    .iArgs(iArgs).tArgs(tArgs);

                            inOpBlock = true;

                        } else if(opensDeclaration(lineCode, BOOLEAN_OP_IMPL)) {
                            // BOOLEAN_OP_IMPL(NAME, NIN, SCALAR)
                            foundOp = true;
                            if(line.contains(");")) {
                                oneLineOp = true;
                            }

                            line = removeBracesFromDeclarationMacro(line, BOOLEAN_OP_IMPL);

                            String[] split = declarationFields(line, BOOLEAN_OP_IMPL, 3, path);
                            name = split[0];
                            opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.BOOLEAN_OP_IMPL);

                            // BOOLEAN_OP_IMPL(NAME, NIN, SCALAR)
                            int nIn = Integer.parseInt(split[1].trim());
                            currentOpNin = nIn;
                            hasNin = true;
                            boolean inplaceAble = Boolean.parseBoolean(split[2].trim());
                            builder.name(name).opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.BOOLEAN_OP_IMPL)
                                    .nIn(nIn)
                                    .inplaceAble(inplaceAble);

                            inOpBlock = true;
                        } else if(opensDeclaration(lineCode, LIST_OP_IMPL)) {
                            // LIST_OP_IMPL(NAME, NIN, NOUT, TARGS, IARGS)
                            foundOp = true;
                            line = removeBracesFromDeclarationMacro(line, LIST_OP_IMPL);

                            String[] split = declarationFields(line, LIST_OP_IMPL, 5, path);
                            name = split[0];
                            opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.LIST_OP_IMPL);

                            argDescriptorProposals = new ArrayList<>();
                            ret.put(name,argDescriptorProposals);
                            int nIn = Integer.parseInt(split[1].trim());
                            int nOut = Integer.parseInt(split[2].trim());
                            currentOpNin = nIn;
                            currentOpNout = nOut;
                            hasNin = true;
                            hasNout = true;
                            int tArgs = Integer.parseInt(split[3].trim());
                            int iArgs = Integer.parseInt(split[4].trim());

                            currentOpIntArgs = iArgs;
                            currentOutTArgs = tArgs;
                            hasIntArgs = true;
                            hasTArgs = true;

                            builder.name(name).opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.LIST_OP_IMPL)
                                    .nIn(nIn).nOut(nOut)
                                    .iArgs(iArgs).tArgs(tArgs);

                            inOpBlock = true;

                            if(name.equals("split_list") || name.equals("scatter_list")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(0)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("list").build())
                                        .build());
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(1)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("array").build())
                                        .build());
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(2)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("sizes").build())
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                                .setName("dtype")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
                            }

                            if(name.equals("create_list")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                                .setName("importDataType")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
                            }


                            if(name.equals("create_view")) {
                                //importDataType
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("inputArray")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("indexArrays")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());
                            }

                            if(name.equals("read_list")) {
                                //importDataType
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                                .setName("importDataType")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
                            }

                            if(name.equals("gather_list") || name.equals("stack_list") || name.equals("split_list")) {
                                //importDataType
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                                .setName("dtype")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());
                            }

                        } else if(opensDeclaration(lineCode, LOGIC_OP_IMPL)) {
                            // LOGIC_OP_IMPL(NAME)
                            foundOp = true;
                            if(line.contains(");"))
                                oneLineOp = true;
                            line = removeBracesFromDeclarationMacro(line, LOGIC_OP_IMPL);

                            String[] split = line.trim().split(",");
                            name = split[0];
                            opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.LOGIC_OP_IMPL);

                            argDescriptorProposals = new ArrayList<>();
                            ret.put(name,argDescriptorProposals);
                            builder.name(name)
                                    .opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.LOGIC_OP_IMPL);

                            inOpBlock = true;
                            //dummy output for import
                            if(name.equals("While") || name.equals("Switch") | name.equals("Conditional")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .proposalWeight(9999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(0)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR)
                                                .setName("output").build())
                                        .build());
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

                            //dummy input for import
                            if(name.equals("While")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .proposalWeight(9999.0)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder().setArgIndex(0)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("condition").build())
                                        .build());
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


                        } else if(opensDeclaration(lineCode, DIVERGENT_OP_IMPL)) {
                            foundOp = true;
                            //DIVERGENT_OP_IMPL(NAME, NIN, NOUT, INPLACEABLE)
                            line = removeBracesFromDeclarationMacro(line, DIVERGENT_OP_IMPL);
                            String[] split = declarationFields(line, DIVERGENT_OP_IMPL, 4, path);
                            name = split[0];
                            opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.DIVERGENT_OP_IMPL);

                            argDescriptorProposals = new ArrayList<>();
                            ret.put(name,argDescriptorProposals);
                            int nIn = Integer.parseInt(split[1].trim());
                            int nOut = Integer.parseInt(split[2].trim());
                            currentOpNin = nIn;
                            currentOpNout = nOut;
                            hasNin = true;
                            hasNout = true;
                            boolean inplaceAble = Boolean.parseBoolean(split[3].trim());
                            builder.name(name).opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.DIVERGENT_OP_IMPL)
                                    .nIn(nIn).nOut(nOut)
                                    .inplaceAble(inplaceAble);

                            inOpBlock = true;
                        } else if(opensDeclaration(lineCode, CONFIGURABLE_OP_IMPL)) {
                            // CONFIGURABLE_OP_IMPL(NAME, NIN, NOUT, INPLACEABLE, TARGS, IARGS)
                            foundOp = true;
                            line = removeBracesFromDeclarationMacro(line, CONFIGURABLE_OP_IMPL);
                            String[] split = declarationFields(line, CONFIGURABLE_OP_IMPL, 6, path);
                            name = split[0];
                            opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.CONFIGURABLE_OP_IMPL);

                            argDescriptorProposals = new ArrayList<>();
                            ret.put(name,argDescriptorProposals);
                            int nIn = Integer.parseInt(split[1].trim());
                            int nOut = Integer.parseInt(split[2].trim());
                            currentOpNin = nIn;
                            currentOpNout = nOut;
                            hasNin = true;
                            hasNout = true;
                            boolean inplaceAble = Boolean.parseBoolean(split[3].trim());
                            int tArgs = Integer.parseInt(split[4].trim());
                            int iArgs = Integer.parseInt(split[5].trim());

                            hasIntArgs = true;
                            hasTArgs = true;

                            builder.name(name)
                                    .opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.CONFIGURABLE_OP_IMPL)
                                    .nIn(nIn).nOut(nOut)
                                    .inplaceAble(inplaceAble)
                                    .iArgs(iArgs).tArgs(tArgs);

                            inOpBlock = true;
                           if(name.equals("skipgram_inference")) {
                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(0)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                               .setName("numCodes")
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(1)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                               .setName("numIndices")
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(2)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                               .setName("numIterations")
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(3)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                               .setName("codes")
                                               .setIsArray(true)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(4)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                               .setName("indices")
                                               .setIsArray(true)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(5)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                               .setName("target")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(6)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                               .setName("ngStarter")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(7)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                               .setName("randomValue")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(8)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                               .setName("numWorkers")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(9)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                               .setName("nsRounds")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());


                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(0)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                               .setName("alpha")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(0)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                               .setName("syn0")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(1)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                               .setName("syn1")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(2)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                               .setName("syn1Neg")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(3)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                               .setName("expTable")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(4)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                               .setName("negTable")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(5)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                               .setName("inferenceVector")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(0)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                               .setName("isInference")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());

                               argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                       .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                               .setArgIndex(1)
                                               .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                               .setName("isPreciseMode")
                                               .setIsArray(false)
                                               .build())
                                       .sourceOfProposal("cpp").proposalWeight(999999.0)
                                       .build());
                           }


                            if(name.equals("cbow_inference")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(0)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numCodes")
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(1)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numIndices")
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(2)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numContext")
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(3)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numLockedWords")
                                                .setIsArray(true)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(4)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("codes")
                                                .setIsArray(true)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(5)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("indices")
                                                .setIsArray(true)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(6)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("context")
                                                .setIsArray(true)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(7)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("lockedWords")
                                                .setIsArray(true)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(8)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("target")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(9)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("ngStarter")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());


                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(10)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numLabels")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(11)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("randomValue")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(12)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("iterations")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(13)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numWorkers")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(14)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("nsRounds")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(0)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                                .setName("alpha")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(1)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                                .setName("minLearningRate")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());



                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(0)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("syn0")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());


                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(1)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("syn1")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(2)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("syn1neg")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(3)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("expTable")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());


                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(4)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("negTable")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(5)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("inferenceVector")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(0)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                                .setName("trainWords")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(1)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                                .setName("isInference")
                                                .setIsArray(false)
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());
                            }

                            if(name.equals("relu6")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(0)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DATA_TYPE)
                                                .setName("dtype")
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());
                            }

                            if(name.contains("scatter_update")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.MAX_VALUE)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("indices")
                                                .setIsArray(false)
                                                .setArgIndex(2)
                                                .build()).build());

                            }


                            if(name.equals("skipgram_inference") || name.equals("cbow_inference")) {
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numCodes")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numIndices")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numIterations")
                                                .setIsArray(false)
                                                .setArgIndex(2)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("codes")
                                                .setIsArray(true)
                                                .setArgIndex(3)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("indices")
                                                .setIsArray(true)
                                                .setArgIndex(4)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("target")
                                                .setIsArray(false)
                                                .setArgIndex(5)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("ngStarter")
                                                .setIsArray(false)
                                                .setArgIndex(6)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("randomValue")
                                                .setIsArray(false)
                                                .setArgIndex(7)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("numWorkers")
                                                .setIsArray(false)
                                                .setArgIndex(8)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                                                .setName("nsRounds")
                                                .setIsArray(false)
                                                .setArgIndex(9)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.DOUBLE)
                                                .setName("alpha")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());



                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("syn0")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());


                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("syn1")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());


                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("syn1neg")
                                                .setIsArray(false)
                                                .setArgIndex(2)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("expTable")
                                                .setIsArray(false)
                                                .setArgIndex(3)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("negTable")
                                                .setIsArray(false)
                                                .setArgIndex(4)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                                                .setName("inferenceVector")
                                                .setIsArray(false)
                                                .setArgIndex(5)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                                .setName("isInference")
                                                .setIsArray(false)
                                                .setArgIndex(0)
                                                .build()).build());

                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .sourceOfProposal("cpp")
                                        .proposalWeight(Double.POSITIVE_INFINITY)
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.BOOL)
                                                .setName("isPreciseMode")
                                                .setIsArray(false)
                                                .setArgIndex(1)
                                                .build()).build());
                            }

  
                        } else if(opensDeclaration(lineCode, REDUCTION_OP_IMPL)) {
                            //REDUCTION_OP_IMPL(NAME, NIN, NOUT, INPLACEABLE, TARGS, IARGS)
                            foundOp = true;
                            line = removeBracesFromDeclarationMacro(line, REDUCTION_OP_IMPL);
                            String[] split = declarationFields(line, REDUCTION_OP_IMPL, 6, path);
                            name = split[0];
                            opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.REDUCTION_OP_IMPL);

                            argDescriptorProposals = new ArrayList<>();
                            ret.put(name,argDescriptorProposals);

                            int nIn = Integer.parseInt(split[1].trim());
                            int nOut = Integer.parseInt(split[2].trim());
                            currentOpNin = nIn;
                            currentOpNout = nOut;
                            hasNin = true;
                            hasNout = true;
                            boolean inplaceAble = Boolean.parseBoolean(split[3].trim());
                            int tArgs = Integer.parseInt(split[4].trim());
                            int iArgs = Integer.parseInt(split[5].trim());

                            hasIntArgs = true;
                            hasTArgs = true;

                            builder.name(name).opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.REDUCTION_OP_IMPL)
                                    .nIn(nIn).nOut(nOut)
                                    .inplaceAble(inplaceAble)
                                    .iArgs(iArgs).tArgs(tArgs);

                            inOpBlock = true;
                        } else if(opensDeclaration(lineCode, BROADCASTABLE_OP_IMPL)) {
                            //BROADCASTABLE_OP_IMPL(NAME, TARGS, IARGS)
                            foundOp = true;
                            line = removeBracesFromDeclarationMacro(line, BROADCASTABLE_OP_IMPL);

                            String[] split = declarationFields(line, BROADCASTABLE_OP_IMPL, 3, path);
                            name = split[0];
                            opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.BROADCASTABLE_OP_IMPL);

                            argDescriptorProposals = new ArrayList<>();
                            ret.put(name,argDescriptorProposals);
                            int tArgs = Integer.parseInt(split[1].trim());
                            int iArgs = Integer.parseInt(split[2].trim());

                            hasTArgs = true;
                            hasIntArgs = true;

                            builder.name(name)
                                    .opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.BROADCASTABLE_OP_IMPL)
                                    .nIn(BROADCASTABLE_OP_IMPL_DEFAULT_NIN)
                                    .nOut(BROADCASTABLE_OP_IMPL_DEFAULT_NOUT)
                                    .iArgs(iArgs).tArgs(tArgs);

                            inOpBlock = true;
                        } else if(opensDeclaration(lineCode, BROADCASTABLE_BOOL_OP_IMPL)) {
                            //BROADCASTABLE_BOOL_OP_IMPL(NAME, TARGS, IARGS)
                            foundOp = true;
                            line = line.replace(BROADCASTABLE_BOOL_OP_IMPL + "(", "");
                            line = line.replace(")", "");
                            line = line.replace("{", "");
                            String[] split = declarationFields(line, BROADCASTABLE_BOOL_OP_IMPL, 3, path);
                            name = split[0];
                            opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.BROADCASTABLE_BOOL_OP_IMPL);

                            argDescriptorProposals = new ArrayList<>();
                            ret.put(name,argDescriptorProposals);
                            int tArgs = Integer.parseInt(split[1].trim());
                            int iArgs = Integer.parseInt(split[2].trim());

                            currentOpIntArgs = iArgs;
                            currentOutTArgs = tArgs;
                            hasIntArgs = true;
                            hasTArgs = true;


                            builder.name(name)
                                    .opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.BROADCASTABLE_BOOL_OP_IMPL)
                                    .nIn(BROADCASTABLE_OP_IMPL_DEFAULT_NIN)
                                    .nOut(BROADCASTABLE_OP_IMPL_DEFAULT_NOUT)
                                    .iArgs(iArgs).tArgs(tArgs);

                            inOpBlock = true;
                        } else if(opensDeclaration(lineCode, PLATFORM_IMPL)) {
                            foundOp = true;
                            line = removeBracesFromDeclarationMacro(line, PLATFORM_IMPL);
                            String[] split = line.trim().split(",");
                            name = split[0];
                            //sometimes ops can appear more than once per platform, only keep original specification in this case
                            if(name != null && !opTypes.containsKey(name))
                                opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.PLATFORM_IMPL);

                            builder.name(name)
                                    .opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.PLATFORM_IMPL);
                            inOpBlock = true;
                            hasNin = true;
                            hasNout = true;
                            platformImpl = true;
                        }


                        else if(opensDeclaration(lineCode, OP_IMPL)) {
                            //OP_IMPL(NAME, NIN, NOUT, INPLACEABLE)
                            foundOp = true;
                            line = removeBracesFromDeclarationMacro(line, OP_IMPL);
                            String[] split = declarationFields(line, OP_IMPL, 4, path);
                            name = split[0];
                            opTypes.put(name, OpNamespace.OpDescriptor.OpDeclarationType.OP_IMPL);

                            argDescriptorProposals = new ArrayList<>();
                            ret.put(name,argDescriptorProposals);
                            int nIn = Integer.parseInt(split[1].trim());
                            int nOut = Integer.parseInt(split[2].trim());
                            currentOpNin = nIn;
                            currentOpNout = nOut;
                            hasNin = true;
                            hasNout = true;
                            boolean inplaceAble = Boolean.parseBoolean(split[3].trim());
                            builder.name(name).opDeclarationType(OpDeclarationDescriptor.OpDeclarationType.OP_IMPL)
                                    .nIn(nIn).nOut(nOut)
                                    .inplaceAble(inplaceAble);

                            inOpBlock = true;
                        }
                    } else if(line.contains(PLATFORM_IMPL) || line.contains(PLATFORM_CHECK)) { // platform helpers do not declare new generic ops
                        inOpBlock = true;
                        foundOp = true;
                    }

                    line = line.trim();

                    //reset just in case we encounter another op in the file
                    //TODO: End of block needs to detect short circuits
                    if (inOpBlock && line.contains(RETURN) && endOfBlock(currLineIdx,lines) || oneLineOp || nextOpStarts) {
                        //reset op after 1 is found and current code block ends
                        if (foundOp) {
                            resolveSlotAliases(argDescriptorProposals);
                            addOffsetLists(argDescriptorProposals);
                            addElementReadInputs(argDescriptorProposals);
                            addIntArgVectorReads(argDescriptorProposals);
                            //the closing line (return ...) can still access a tensor
                            if(!nextOpStarts) {
                                trackTensorAccess(line);
                                trackScalarAccess(name, line);
                            }
                            recordTensorAccessBounds(name);
                            if(outArgNames.isEmpty()) {
                                outArgNames.add("output");
                                outArgIndices.add(0);
                                argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                        .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                                .setArgIndex(0)
                                                .setArgType(OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR)
                                                .setName("output")
                                                .build())
                                        .sourceOfProposal("cpp").proposalWeight(999999.0)
                                        .build());
                            }

                            builder.inArgNames(inArgNames);
                            builder.outArgNames(outArgNames);
                            builder.tArgNames(tArgNames);
                            builder.iArgNames(iArgNames);
                            builder.bArgNames(bArgNames);

                            opDeclarationDescriptor = builder.build();
                            recordDeclaredScalarCounts(opDeclarationDescriptor);
                            System.out.println(opDeclarationDescriptor);

                            opDeclarationDescriptors.add(opDeclarationDescriptor);

                            if (opDeclarationDescriptor != null) {
                                System.out.println("Op descriptor " + opDeclarationDescriptor);
                                System.out.println("Input arg name " + inArgNames);
                                System.out.println("Output arg names " + outArgNames);
                                System.out.println("T Arg names " + tArgNames);
                                System.out.println("Integer arg names " + iArgNames);
                                System.out.println("Boolean arg names " + bArgNames);
                                opDeclarationDescriptor.validate();
                            }
                        }

                        descriptorMap.put(opDeclarationDescriptor.getName(), opDeclarationDescriptor);

                        inOpBlock = false;
                        foundOp = false;
                        oneLineOp = false;
                        opDeclarationDescriptor = null;
                        builder = OpDeclarationDescriptor.builder();
                        //clear list references
                        inArgNames = new ArrayList<>();
                        outArgNames = new ArrayList<>();
                        tArgNames = new ArrayList<>();
                        iArgNames = new ArrayList<>();
                        bArgNames = new ArrayList<>();
                        stringArgAliases = new HashSet<>();
                        loopVariables = new HashSet<>();
                        elementReadInputs = new TreeMap<>();
                        offsetLists = new ArrayList<>();
                        intArgVectorAliases = new HashSet<>();
                        intArgVectorReads = new TreeMap<>();
                        resetTensorAccess();

                        iArgIndices = new ArrayList<>();
                        bArgIndices = new ArrayList<>();
                        inArgIndices = new ArrayList<>();
                        tArgIndices  = new ArrayList<>();
                        outArgIndices = new ArrayList<>();

                        currentOpNin = -1;
                        currentOpNout = -1;
                        hasNin = false;
                        hasNout = false;
                        hasIntArgs = false;
                        hasTArgs = false;
                        currentOpBooleanArgs = -1;
                        currentOpIntArgs = -1;
                        currentOutTArgs = -1;
                        platformImpl = false;
                        argDescriptorProposals = new ArrayList<>();
                        if(nextOpStarts) {
                            //process the declaration line again, now as the start of the next op
                            lineIdx--;
                            continue;
                        }
                    }

                    if (inOpBlock) {
                        if(argDescriptorProposals == null)
                            argDescriptorProposals = new ArrayList<>();
                        if (line.isEmpty()) {
                            //ignore
                            /**
                             * Need to add case for array matching.
                             */
                        }

                        Matcher loopHeader = FOR_LOOP_VARIABLE.matcher(line);
                        while(loopHeader.find())
                            loopVariables.add(loopHeader.group(1));

                        if (matchesArgDeclaration(INT_ARG,line)) {
                            processLine(iArgNames, iArgIndices, argDescriptorProposals, line, OpNamespace.ArgDescriptor.ArgType.INT64,name);
                            // maxpool2d/maxpool2d_bp reserve iArg 9 (extraParam0; MAX never reads it) so isNCHW keeps slot 10.
                            // Exact names: adaptive_maxpool2d* takes only outputH/outputW/isNCHW and has no slot 9.
                            if(name.equals("maxpool2d") || name.equals("maxpool2d_bp")) {
                                if(proposalWithNameAndType("extraParam0", OpNamespace.ArgDescriptor.ArgType.INT64, argDescriptorProposals) == null) {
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

                            if(name.equals("top_k")) {
                                if(proposalWithNameAndType("sorted", OpNamespace.ArgDescriptor.ArgType.INT64, argDescriptorProposals) == null) {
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


                        }

                        if (matchesArgDeclaration(OUTPUT_NULLIFIED,line)
                                || matchesArgDeclaration(OUTPUT_VARIABLE,line) && !line.contains("->rankOf()")) {
                            processLine(outArgNames, outArgIndices, argDescriptorProposals, line, OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR,name);

                        }
                        if (matchesArgDeclaration(T_ARG,line) && !line.contains("INT")) {
                            processLine(tArgNames, tArgIndices, argDescriptorProposals, line, OpNamespace.ArgDescriptor.ArgType.DOUBLE, name);
                        }
                        if (!line.contains("->rankOf()") && !line.contains("->dataType()") && matchesArgDeclaration(INPUT_VARIABLE,line) || matchesArgDeclaration(INPUT_LIST,line)) {
                            processLine(inArgNames,inArgIndices,argDescriptorProposals,line, OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR, name);
                        }

                        if (matchesArgDeclaration(B_ARG,line)) {
                            processLine(bArgNames, bArgIndices, argDescriptorProposals, line, OpNamespace.ArgDescriptor.ArgType.BOOL,name);
                        }

                        processStringArgLine(line, stringArgAliases, argDescriptorProposals);
                        processOffsetListLine(line);
                        processIntArgVectorLine(line);
                        trackTensorAccess(line);
                        trackScalarAccess(name, line);
                        if(matchesArrayArgDeclaration(line.trim())) {
                            if(line.contains(INT_ARG))
                                processArrayLine(iArgNames, iArgIndices, argDescriptorProposals, line, OpNamespace.ArgDescriptor.ArgType.INT64);

                            if(line.contains(OUTPUT_NULLIFIED) || line.contains(OUTPUT_VARIABLE)) {
                                processArrayLine(outArgNames, outArgIndices, argDescriptorProposals, line, OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR);
                            }  if(line.contains(T_ARG) && !line.contains("INT")) {
                                processArrayLine(tArgNames, tArgIndices, argDescriptorProposals, line, OpNamespace.ArgDescriptor.ArgType.DOUBLE);
                            }  if(line.contains(B_ARG)) {
                                processArrayLine(bArgNames, bArgIndices, argDescriptorProposals, line, OpNamespace.ArgDescriptor.ArgType.BOOL);

                            }
                        }
                    }

                    //add alias descriptors
                    if (line.contains(DECLARE_SYN)) {
                        line = removeBracesFromDeclarationMacro(line, DECLARE_SYN);
                        String[] args2 = line.split(",");
                        String aliasFor = args2[1].trim();
                        String newKey = args2[0].trim();
                        if(descriptorMap.isEmpty()) {
                            throw new IllegalStateException("Descriptor map should not be empty here");
                        }

                        if(!descriptorMap.containsKey(aliasFor)) {
                            unencounteredAliasKeys.add(aliasFor);
                        } else {
                            OpDeclarationDescriptor.OpDeclarationDescriptorBuilder opDescriptor2 = descriptorMap.get(aliasFor).toBuilder();

                            opDescriptor2.name(newKey);
                            OpDeclarationDescriptor newDescriptor = opDescriptor2.build();
                            opDeclarationDescriptors.add(newDescriptor);
                            descriptorMap.put(args2[1],newDescriptor);
                        }

                    }

                    currLineIdx++;
                }

                //an op block whose closing return endOfBlock does not recognise stays open to the end of the
                //file. Close it here as the end of a block would: otherwise the op's tensor bounds are never
                //recorded (so no Java constructor slot beyond the slots the C++ addresses is dropped - svd kept
                //its outputs s/u/v as INPUT 1-3) and its per-op parse state leaks into the next file's first op.
                if(inOpBlock && foundOp && name != null && !platformImpl) {
                    resolveSlotAliases(argDescriptorProposals);
                    addOffsetLists(argDescriptorProposals);
                    addElementReadInputs(argDescriptorProposals);
                    addIntArgVectorReads(argDescriptorProposals);
                    recordTensorAccessBounds(name);
                    if(outArgNames.isEmpty() && proposalWithNameAndType("output", OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR, argDescriptorProposals) == null) {
                        argDescriptorProposals.add(ArgDescriptorProposal.builder()
                                .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                                        .setArgIndex(0)
                                        .setArgType(OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR)
                                        .setName("output")
                                        .build())
                                .sourceOfProposal("cpp").proposalWeight(999999.0)
                                .build());
                    }
                }
                loopVariables = new HashSet<>();
                elementReadInputs = new TreeMap<>();
                offsetLists = new ArrayList<>();
                intArgVectorAliases = new HashSet<>();
                intArgVectorReads = new TreeMap<>();
                resetTensorAccess();

                collectShapeFunctionProposals(lines, shapeFunctionProposals);

            } catch (IOException e) {
                log.error("Failed to parse op descriptor from libnd4j source file", e);
            }
        });

        mergeShapeFunctionProposals(ret, shapeFunctionProposals);

        return ret;

    }

    private static final Pattern SHAPE_FN_DECLARATION = Pattern.compile("^\\s*DECLARE_SHAPE_FN\\s*\\(\\s*(\\w+)\\s*\\)");

    //"Status nonMaxSuppressionOp(graph::Context& block, ...)": the parameter through which a function reads the
    //arguments of the op handing it its block (INT_ARG(n) is block.getIArguments()->at(n))
    private static final Pattern BLOCK_PARAMETER = Pattern.compile("\\bContext\\s*&\\s*block\\b");
    //the block itself passed on ("helpers::nonMaxSuppressionOp(block, ...)"), not a member access ("block.width()")
    private static final Pattern BLOCK_ARGUMENT = Pattern.compile("\\bblock\\b(?!\\s*(?:\\.|->|\\(|\\[))");
    //a return type, then the name and parameter list of a function definition ("static LongType name(")
    private static final Pattern FUNCTION_DEFINITION_START = Pattern.compile(
            "^\\s*(?!(?:return|if|else|for|while|switch|case|do|throw|new|delete|goto)\\b)[\\w:<>,]+"
                    + "(?:[\\s*&]+[\\w:<>,]+)*[\\s*&]+(\\w+)\\s*\\(");
    private static final Pattern FUNCTION_CALL = Pattern.compile("\\b(\\w+)\\s*\\(");
    private static final Pattern RETURN_KEYWORD = Pattern.compile("\\breturn\\b\\s*");

    /**
     * Function name -> bodies of the functions with a {@code Context& block} parameter defined across the sources,
     * keeping only names that a single file defines: non_max_suppression_overlaps.cpp passes its block to the
     * {@code nonMaxSuppressionOp} defined in non_max_suppression.cpp, while same-named static functions in
     * different files are different functions.
     */
    static Map<String, List<List<String>>> sharedBlockHelperBodies(List<Path> sources) throws IOException {
        Map<String, List<List<String>>> helpers = new HashMap<>();
        Set<String> definedTwice = new HashSet<>();
        for(Path source : sources) {
            for(Map.Entry<String, List<List<String>>> helper : blockHelperBodies(codeLines(Files.readAllLines(source))).entrySet()) {
                if(helpers.putIfAbsent(helper.getKey(), helper.getValue()) != null)
                    definedTwice.add(helper.getKey());
            }
        }
        helpers.keySet().removeAll(definedTwice);
        return helpers;
    }

    /**
     * The file's lines with the body of each function that takes the op's {@code block} spliced in ahead of every
     * op body or shape function line that passes it the block; a function defined in the file itself takes
     * precedence over a shared one (see {@link #sharedBlockHelperBodies}).
     * non_max_suppression, non_max_suppression_v3 and non_max_suppression_overlaps share one
     * {@code nonMaxSuppressionOp(block, ...)} that reads {@code maxOutputSize = INT_ARG(0)} and the T_ARG
     * thresholds: those reads are the ops' argument contract although no op body names them. A spliced body's
     * returns end the helper, not the op, so they are dropped from the copy.
     */
    static List<String> inlineBlockHelpers(List<String> lines, Map<String, List<List<String>>> sharedHelpers) {
        List<String> codeLines = codeLines(lines);
        Map<String, List<List<String>>> helpers = new HashMap<>(sharedHelpers);
        helpers.putAll(blockHelperBodies(codeLines));
        if(helpers.isEmpty())
            return lines;
        List<String> inlined = new ArrayList<>(lines.size());
        boolean inCaller = false;
        boolean opened = false;
        int depth = 0;
        for(int lineIdx = 0; lineIdx < lines.size(); lineIdx++) {
            String line = lines.get(lineIdx);
            String code = codeLines.get(lineIdx);
            if(!inCaller && (startsOpDeclaration(code) || SHAPE_FN_DECLARATION.matcher(code).find())) {
                inCaller = true;
                opened = false;
                depth = 0;
            }
            if(inCaller) {
                inlined.addAll(calledHelperLines(code, helpers, new HashSet<>()));
                for(int c = 0; c < code.length(); c++) {
                    if(code.charAt(c) == '{') {
                        depth++;
                        opened = true;
                    } else if(code.charAt(c) == '}') {
                        depth--;
                    }
                }
                if(opened && depth <= 0)
                    inCaller = false;
            }
            inlined.add(line);
        }
        return inlined;
    }

    /**
     * The body lines of the helpers the line passes the block to, each preceded by the bodies of the helpers it
     * passes the block on to in turn.
     */
    private static List<String> calledHelperLines(String code, Map<String, List<List<String>>> helpers, Set<String> calling) {
        List<String> ret = new ArrayList<>();
        if(!BLOCK_ARGUMENT.matcher(code).find())
            return ret;
        Matcher call = FUNCTION_CALL.matcher(code);
        while(call.find()) {
            String helper = call.group(1);
            if(!helpers.containsKey(helper) || !calling.add(helper))
                continue;
            for(List<String> body : helpers.get(helper)) {
                for(String bodyLine : body) {
                    ret.addAll(calledHelperLines(bodyLine, helpers, calling));
                    ret.add(bodyLine);
                }
            }
            calling.remove(helper);
        }
        return ret;
    }

    /**
     * Function name -> body lines (one list per overload) of every function defined in the file with a
     * {@code Context& block} parameter. Body lines are code only (see {@link #codeLines}) and carry no
     * {@code return}.
     */
    private static Map<String, List<List<String>>> blockHelperBodies(List<String> code) {
        Map<String, List<List<String>>> helpers = new HashMap<>();
        for(int lineIdx = 0; lineIdx < code.size(); lineIdx++) {
            Matcher definition = FUNCTION_DEFINITION_START.matcher(code.get(lineIdx));
            if(startsOpDeclaration(code.get(lineIdx)) || !definition.find())
                continue;
            //the parameter list, which may continue on the following lines
            StringBuilder parameters = new StringBuilder();
            int row = lineIdx, col = definition.end(), depth = 1;
            for(; row < code.size() && depth > 0; row++, col = 0) {
                String text = code.get(row);
                for(; col < text.length() && depth > 0; col++) {
                    char c = text.charAt(col);
                    if(c == '(')
                        depth++;
                    else if(c == ')')
                        depth--;
                    if(depth > 0)
                        parameters.append(c);
                }
                if(depth == 0)
                    break;
                parameters.append(' ');
            }
            if(depth != 0 || !BLOCK_PARAMETER.matcher(parameters).find())
                continue;
            //a definition opens its body after the parameter list and any qualifiers; a declaration ends in ';'
            int bodyRow = -1, bodyCol = -1;
            for(; row < code.size() && bodyRow < 0; row++, col = 0) {
                String rest = code.get(row).substring(Math.min(col, code.get(row).length()))
                        .replaceAll("\\b(?:const|noexcept|override|final)\\b", "");
                String trimmed = rest.trim();
                if(trimmed.isEmpty())
                    continue;
                if(trimmed.charAt(0) != '{')
                    break;
                bodyRow = row;
                bodyCol = code.get(row).indexOf('{', col);
            }
            if(bodyRow < 0)
                continue;
            List<String> body = new ArrayList<>();
            depth = 0;
            int endRow = bodyRow;
            for(row = bodyRow, col = bodyCol; row < code.size(); row++, col = 0) {
                String text = code.get(row);
                StringBuilder segment = new StringBuilder();
                boolean closed = false;
                for(; col < text.length(); col++) {
                    char c = text.charAt(col);
                    if(c == '{' && depth++ == 0)
                        continue;
                    if(c == '}' && --depth == 0) {
                        closed = true;
                        break;
                    }
                    segment.append(c);
                }
                String statement = RETURN_KEYWORD.matcher(segment).replaceAll("");
                if(!statement.trim().isEmpty())
                    body.add(statement);
                endRow = row;
                if(closed)
                    break;
            }
            helpers.computeIfAbsent(definition.group(1), k -> new ArrayList<>()).add(body);
            lineIdx = endRow;
        }
        return helpers;
    }

    /**
     * The code of each source line: comments ({@code //} and {@code /* ... * /}, which may span lines) and string
     * and character literals removed, so that neither a brace nor a call inside them counts.
     */
    private static List<String> codeLines(List<String> lines) {
        List<String> code = new ArrayList<>(lines.size());
        boolean inBlockComment = false;
        for(String line : lines) {
            StringBuilder text = new StringBuilder();
            char quote = 0;
            for(int i = 0; i < line.length(); i++) {
                char c = line.charAt(i);
                char next = i + 1 < line.length() ? line.charAt(i + 1) : 0;
                if(inBlockComment) {
                    if(c == '*' && next == '/') {
                        inBlockComment = false;
                        i++;
                    }
                } else if(quote != 0) {
                    if(c == '\\')
                        i++;
                    else if(c == quote)
                        quote = 0;
                } else if(c == '/' && next == '/') {
                    break;
                } else if(c == '/' && next == '*') {
                    inBlockComment = true;
                    i++;
                } else if(c == '"' || c == '\'') {
                    quote = c;
                } else {
                    text.append(c);
                }
            }
            code.add(text.toString());
        }
        return code;
    }

    /**
     * Arguments an op reads only to compute its output shape. reduce_stdev reads keepDims solely in
     * {@code DECLARE_SHAPE_FN(reduce_stdev)} ({@code keepDims = B_ARG(0)} / {@code keepDims = (bool)T_ARG(0)}),
     * yet a caller must pass it at that slot all the same. Only scalar arguments (I/T/B) addressed by a literal
     * slot are collected: a shape function reads its inputs as shape infos, never as arrays.
     */
    private void collectShapeFunctionProposals(List<String> lines, Map<String, List<ArgDescriptorProposal>> shapeFunctionProposals) {
        Set<String> savedLoopVariables = loopVariables;
        try {
            for(int lineIdx = 0; lineIdx < lines.size(); lineIdx++) {
                Matcher declaration = SHAPE_FN_DECLARATION.matcher(lines.get(lineIdx));
                if(!declaration.find())
                    continue;
                String opName = declaration.group(1);
                List<ArgDescriptorProposal> proposals = shapeFunctionProposals.computeIfAbsent(opName, k -> new ArrayList<>());
                Map<OpNamespace.ArgDescriptor.ArgType, List<String>> names = new HashMap<>();
                Map<OpNamespace.ArgDescriptor.ArgType, List<Integer>> indices = new HashMap<>();
                loopVariables = new HashSet<>();
                int depth = 0;
                boolean opened = false;
                for(int bodyIdx = lineIdx; bodyIdx < lines.size(); bodyIdx++) {
                    String line = stripTrailingComment(lines.get(bodyIdx));
                    String code = withoutStringLiterals(line);
                    for(int c = 0; c < code.length(); c++) {
                        if(code.charAt(c) == '{') {
                            depth++;
                            opened = true;
                        } else if(code.charAt(c) == '}') {
                            depth--;
                        }
                    }
                    line = line.trim();
                    if(!line.isEmpty() && !line.startsWith("//")) {
                        Matcher loopHeader = FOR_LOOP_VARIABLE.matcher(line);
                        while(loopHeader.find())
                            loopVariables.add(loopHeader.group(1));
                        trackScalarAccess(opName, line);
                        processShapeFunctionLine(line, opName, OpNamespace.ArgDescriptor.ArgType.INT64, INT_ARG, proposals, names, indices);
                        if(!line.contains("INT"))
                            processShapeFunctionLine(line, opName, OpNamespace.ArgDescriptor.ArgType.DOUBLE, T_ARG, proposals, names, indices);
                        processShapeFunctionLine(line, opName, OpNamespace.ArgDescriptor.ArgType.BOOL, B_ARG, proposals, names, indices);
                    }
                    if(opened && depth <= 0) {
                        lineIdx = bodyIdx;
                        break;
                    }
                }
            }
        } finally {
            loopVariables = savedLoopVariables;
        }
    }

    private void processShapeFunctionLine(String line, String opName, OpNamespace.ArgDescriptor.ArgType argType, String accessor,
                                          List<ArgDescriptorProposal> proposals,
                                          Map<OpNamespace.ArgDescriptor.ArgType, List<String>> names,
                                          Map<OpNamespace.ArgDescriptor.ArgType, List<Integer>> indices) {
        if(!matchesArgDeclaration(accessor, line) || literalIndex(line, argType) < 0)
            return;
        processLine(names.computeIfAbsent(argType, k -> new ArrayList<>()),
                indices.computeIfAbsent(argType, k -> new ArrayList<>()),
                proposals, line, argType, opName);
    }

    /**
     * Adds the shape function arguments to their ops. A shape function argument only fills a gap: a slot of its
     * type the op body already declares, or a name the op body already declares under that type, keeps the
     * body's declaration.
     */
    private static void mergeShapeFunctionProposals(Map<String, List<ArgDescriptorProposal>> ops,
                                                    Map<String, List<ArgDescriptorProposal>> shapeFunctionProposals) {
        for(Map.Entry<String, List<ArgDescriptorProposal>> shapeFunction : shapeFunctionProposals.entrySet()) {
            List<ArgDescriptorProposal> opProposals = ops.get(shapeFunction.getKey());
            if(opProposals == null)
                continue;
            List<ArgDescriptorProposal> added = new ArrayList<>();
            for(ArgDescriptorProposal proposal : shapeFunction.getValue()) {
                OpNamespace.ArgDescriptor descriptor = proposal.getDescriptor();
                if(literalIndex(proposal.getSourceLine(), descriptor.getArgType()) != descriptor.getArgIndex())
                    continue;
                boolean declared = false;
                for(ArgDescriptorProposal existing : opProposals) {
                    OpNamespace.ArgDescriptor other = existing.getDescriptor();
                    if(other.getArgType() == descriptor.getArgType()
                            && (other.getArgIndex() == descriptor.getArgIndex() || other.getName().equals(descriptor.getName()))) {
                        declared = true;
                        break;
                    }
                }
                //a shape function read fills a slot the op body leaves open, below the Java constructor parameters:
                //reshape_no_copy's shape function reads INT_ARG(0) as the order only when the shape is an input
                if(!declared)
                    added.add(ArgDescriptorProposal.builder()
                            .descriptor(descriptor)
                            .sourceLine(proposal.getSourceLine())
                            .sourceOfProposal(SHAPE_FUNCTION_PROPOSAL_SOURCE)
                            .proposalWeight(99.0)
                            .build());
            }
            opProposals.addAll(added);
        }
    }

    /**
     * The line without a trailing {@code //} comment; a {@code //} inside a string or character literal
     * ({@code "see https://..."}) is not a comment.
     */
    static String stripTrailingComment(String line) {
        boolean inString = false;
        char quote = 0;
        for(int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if(inString) {
                if(c == '\\')
                    i++;
                else if(c == quote)
                    inString = false;
            } else if(c == '"' || c == '\'') {
                inString = true;
                quote = c;
            } else if(c == '/' && i + 1 < line.length() && line.charAt(i + 1) == '/') {
                //a line that is only a comment stays as is: it is skipped as a comment line
                return line.substring(0, i).trim().isEmpty() ? line : line.substring(0, i);
            }
        }
        return line;
    }

    private static String withoutStringLiterals(String line) {
        StringBuilder code = new StringBuilder();
        boolean inString = false;
        char quote = 0;
        for(int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if(inString) {
                if(c == '\\')
                    i++;
                else if(c == quote)
                    inString = false;
            } else if(c == '"' || c == '\'') {
                inString = true;
                quote = c;
            } else {
                code.append(c);
            }
        }
        return code.toString();
    }

    //Highest tensor slot the current op body addresses by a literal index (-1: none), and whether it also reaches
    //tensors another way (a computed slot, a list, the variable space, a result macro) so that its slots are open.
    private int maxLiteralInput = -1;
    private int maxLiteralOutput = -1;
    private boolean openInputs = false;
    private boolean openOutputs = false;
    //op name -> highest tensor slot its C++ bodies address, for ops whose bodies address tensors by literal slot only
    private final Map<String, Integer> literalInputBounds = new HashMap<>();
    private final Map<String, Integer> literalOutputBounds = new HashMap<>();
    private final Set<String> openInputOps = new HashSet<>();
    private final Set<String> openOutputOps = new HashSet<>();

    private static final String[] INDIRECT_INPUT_ACCESS = {
            INPUT_LIST, "block.array(", "block.getVariable(", "block.variable(", "block.inputs()", "fastpath_in", "getVariables("
    };
    private static final String[] INDIRECT_OUTPUT_ACCESS = {
            "OUTPUT_LIST", "fastpath_out", "block.outputs", "getZ(", "VariableSpace", "setupResult", "STORE_", "OVERWRITE_",
            "storeResult"
    };

    private void trackTensorAccess(String line) {
        String code = withoutStringLiterals(stripTrailingComment(line));
        for(String indirect : INDIRECT_INPUT_ACCESS)
            openInputs |= code.contains(indirect);
        for(String indirect : INDIRECT_OUTPUT_ACCESS)
            openOutputs |= code.contains(indirect);
        int input = maxSlot(code, INPUT_VARIABLE);
        int output = Math.max(maxSlot(code, OUTPUT_VARIABLE), maxSlot(code, OUTPUT_NULLIFIED));
        if(input == Integer.MAX_VALUE)
            openInputs = true;
        else
            maxLiteralInput = Math.max(maxLiteralInput, input);
        if(output == Integer.MAX_VALUE)
            openOutputs = true;
        else
            maxLiteralOutput = Math.max(maxLiteralOutput, output);
    }

    /**
     * The highest literal slot {@code accessor(n)} addresses in the line, -1 when the accessor is absent and
     * {@link Integer#MAX_VALUE} when any of its slots is computed ({@code OUTPUT_VARIABLE(arrayCount + arrayIndex)}).
     */
    private static int maxSlot(String code, String accessor) {
        int max = -1;
        Matcher access = Pattern.compile("\\b" + accessor + "\\s*\\(").matcher(code);
        while(access.find()) {
            int depth = 1, i = access.end();
            for(; i < code.length() && depth > 0; i++) {
                if(code.charAt(i) == '(')
                    depth++;
                else if(code.charAt(i) == ')')
                    depth--;
            }
            String slot = code.substring(access.end(), depth == 0 ? i - 1 : i).trim();
            if(!slot.matches("\\d+"))
                return Integer.MAX_VALUE;
            max = Math.max(max, Integer.parseInt(slot));
        }
        return max;
    }

    //INT_ARG_OR(INDEX, DEFAULT) / T_ARG_OR(INDEX, DEFAULT): group 1 the type, group 2 the slot expression
    private static final Pattern OPTIONAL_ARGUMENT = Pattern.compile("\\b(INT|T)_ARG_OR\\s*\\(\\s*([^,()]+?)\\s*,");

    /**
     * The scalar arguments the op's declaration macro requires (CUSTOM_OP_IMPL(name, nIn, nOut, inplace, TARGS, IARGS)):
     * DeclarableOp rejects a call with fewer, so every slot below the count is part of the op's contract even where the
     * body never reads it (alpha_dropout_bp declares 4 T arguments and reads T_ARG(0..1)). A negative count (a variable
     * number) requires none.
     */
    private void recordDeclaredScalarCounts(OpDeclarationDescriptor descriptor) {
        if(descriptor == null || descriptor.getName() == null)
            return;
        if(descriptor.getIArgs() > 0)
            declaredScalarSlots.computeIfAbsent(descriptor.getName(), k -> new EnumMap<>(OpNamespace.ArgDescriptor.ArgType.class))
                    .merge(OpNamespace.ArgDescriptor.ArgType.INT64, descriptor.getIArgs() - 1, Math::max);
        if(descriptor.getTArgs() > 0)
            declaredScalarSlots.computeIfAbsent(descriptor.getName(), k -> new EnumMap<>(OpNamespace.ArgDescriptor.ArgType.class))
                    .merge(OpNamespace.ArgDescriptor.ArgType.DOUBLE, descriptor.getTArgs() - 1, Math::max);
    }

    //get{I,T,B}Arguments() itself; a read through it other than its size makes the op's slots of that type open
    private static final Pattern ARGUMENT_VECTOR = Pattern.compile(
            "\\bget([ITB])Arguments\\s*\\(\\s*\\)(\\s*->\\s*(?:size|empty)\\s*\\()?");

    /**
     * Records the scalar slots the line of op {@code opName} reads: the highest literal slot per type, or open when it
     * reads one at a computed slot ({@code INT_ARG(e + 1)}) or through the argument vector ({@code intArgs[1]}).
     */
    private void trackScalarAccess(String opName, String line) {
        if(opName == null)
            return;
        String code = withoutStringLiterals(stripTrailingComment(line));
        for(OpNamespace.ArgDescriptor.ArgType type : SCALAR_TYPES) {
            int slot = -1;
            for(String accessor : accessorsForType(type))
                slot = Math.max(slot, maxSlot(code, accessor));
            if(slot >= 0)
                scalarReads.computeIfAbsent(opName, k -> new EnumMap<>(OpNamespace.ArgDescriptor.ArgType.class))
                        .merge(type, slot, Math::max);
        }
        //INT_ARG_OR(n, default) / T_ARG_OR(n, default) read slot n when it is present (op_boilerplate.h)
        Matcher optional = OPTIONAL_ARGUMENT.matcher(code);
        while(optional.find()) {
            OpNamespace.ArgDescriptor.ArgType type = optional.group(1).equals("INT") ? OpNamespace.ArgDescriptor.ArgType.INT64
                    : OpNamespace.ArgDescriptor.ArgType.DOUBLE;
            String index = optional.group(2).trim();
            int slot = index.matches("\\d+") ? Integer.parseInt(index) : Integer.MAX_VALUE;
            scalarReads.computeIfAbsent(opName, k -> new EnumMap<>(OpNamespace.ArgDescriptor.ArgType.class))
                    .merge(type, slot, Math::max);
        }
        Matcher vector = ARGUMENT_VECTOR.matcher(code);
        while(vector.find()) {
            if(vector.group(2) != null)
                continue;
            OpNamespace.ArgDescriptor.ArgType type = vector.group(1).equals("I") ? OpNamespace.ArgDescriptor.ArgType.INT64
                    : vector.group(1).equals("T") ? OpNamespace.ArgDescriptor.ArgType.DOUBLE : OpNamespace.ArgDescriptor.ArgType.BOOL;
            scalarReads.computeIfAbsent(opName, k -> new EnumMap<>(OpNamespace.ArgDescriptor.ArgType.class))
                    .put(type, Integer.MAX_VALUE);
        }
    }

    /**
     * For each op whose C++ bodies and shape functions read their scalar arguments of {@code type} by literal slot
     * only, the highest slot of that type in its contract: the highest slot they read, or the highest slot its
     * declaration macro requires when that is higher. upsampling2d_bp reads INT_ARG(0) alone and declares no
     * integer argument, so a Java constructor's scaleH/scaleW (parameters Upsampling2dDerivative keeps for itself)
     * are no arguments of the op. An op whose bodies read no slot of the type has no bound.
     */
    public Map<String, Integer> literalScalarBounds(OpNamespace.ArgDescriptor.ArgType type) {
        Map<String, Integer> bounds = new HashMap<>();
        for(Map.Entry<String, Map<OpNamespace.ArgDescriptor.ArgType, Integer>> op : scalarReads.entrySet()) {
            Integer slot = op.getValue().get(type);
            if(slot == null || slot == Integer.MAX_VALUE)
                continue;
            Map<OpNamespace.ArgDescriptor.ArgType, Integer> declared = declaredScalarSlots.get(op.getKey());
            Integer declaredSlot = declared == null ? null : declared.get(type);
            bounds.put(op.getKey(), declaredSlot == null ? slot : Math.max(slot, declaredSlot));
        }
        return bounds;
    }

    /** The file:line of a line of the current source file, or file:inlined for a line inlined from a helper. */
    private String location(String line) {
        String file = currentSourcePath == null ? "?" : "libnd4j/" + libnd4jRootDir.getAbsoluteFile().toPath().normalize()
                .relativize(currentSourcePath.toAbsolutePath().normalize());
        String wanted = line.trim();
        if(currentSourceLines != null) {
            for(int i = 0; i < currentSourceLines.size(); i++) {
                String source = stripTrailingComment(currentSourceLines.get(i));
                if(source.trim().equals(wanted) || withoutSlotCasts(source).trim().equals(wanted))
                    return file + ":" + (i + 1);
            }
        }
        return file + ":inlined";
    }

    /** A literal slot the line reads that it gives no name: a candidate UNNAMED row. */
    private void noteUnnamed(String opName, OpNamespace.ArgDescriptor.ArgType argType, String line, String code) {
        int literal = literalIndex(line, argType);
        if(opName != null && literal >= 0)
            unnamedReads.add(new PublishedOpDescriptors.UnnamedRead(opName, argType, literal, location(line), code));
    }

    private void recordTensorAccessBounds(String opName) {
        if(opName != null) {
            recordBound(opName, openInputs, maxLiteralInput, literalInputBounds, openInputOps);
            recordBound(opName, openOutputs, maxLiteralOutput, literalOutputBounds, openOutputOps);
        }
        resetTensorAccess();
    }

    private static void recordBound(String opName, boolean open, int maxLiteral, Map<String, Integer> bounds, Set<String> openOps) {
        if(open)
            openOps.add(opName);
        else if(maxLiteral >= 0)
            bounds.merge(opName, maxLiteral, Math::max);
    }

    private void resetTensorAccess() {
        maxLiteralInput = -1;
        maxLiteralOutput = -1;
        openInputs = false;
        openOutputs = false;
    }

    /**
     * For each op whose C++ bodies address its tensors of {@code type} by literal slot only, the highest slot they
     * address. A slot beyond it is never read or written by the op: a Java constructor that names one (the
     * shared BaseReductionBp(origInput1, origInput2, gradAtOutput, output1, output2) form of reduce_mean_bp,
     * whose kernel writes OUTPUT_VARIABLE(0) only) does not describe the op's contract.
     */
    public static boolean isLibnd4jSource(String sourceOfProposal) {
        return "cpp".equals(sourceOfProposal) || ELEMENT_READ_PROPOSAL_SOURCE.equals(sourceOfProposal)
                || SHAPE_FUNCTION_PROPOSAL_SOURCE.equals(sourceOfProposal);
    }

    public Map<String, Integer> literalTensorBounds(OpNamespace.ArgDescriptor.ArgType type) {
        Map<String, Integer> bounds = new HashMap<>(type == OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR ? literalInputBounds : literalOutputBounds);
        bounds.keySet().removeAll(type == OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR ? openInputOps : openOutputOps);
        return bounds;
    }

    private static final Pattern OP_DECLARATION_START = Pattern.compile(
            "^\\s*(?:" + CUSTOM_OP_IMPL + "|" + NATIVE_HOST_LOOP_OP_IMPL + "|" + BOOLEAN_OP_IMPL + "|" + LIST_OP_IMPL
                    + "|" + LOGIC_OP_IMPL + "|" + DIVERGENT_OP_IMPL + "|" + CONFIGURABLE_OP_IMPL + "|" + REDUCTION_OP_IMPL
                    + "|" + BROADCASTABLE_OP_IMPL + "|" + BROADCASTABLE_BOOL_OP_IMPL + "|" + OP_IMPL + ")\\s*\\(");

    /**
     * Whether the line opens a (non platform) op implementation, e.g. {@code CUSTOM_OP_IMPL(name, 1, 1, false, 0, 0)}.
     */
    private static boolean startsOpDeclaration(String line) {
        return !line.contains("ENGINE") && OP_DECLARATION_START.matcher(line).find();
    }

    private static final Pattern MACRO_CALL_START = Pattern.compile("^\\s*([A-Z_]+)\\s*\\(");

    /**
     * Whether the code of a line (see {@link #codeLines}) opens the declaration macro {@code macro}: the macro, by its
     * exact name, starts the line, as every op implementation under include/ops does. A comment or a message that
     * mentions a macro declares nothing, and OP_IMPL does not match CONFIGURABLE_OP_IMPL and its relatives.
     */
    private static boolean opensDeclaration(String code, String macro) {
        if(code.contains("ENGINE"))
            return false;
        Matcher call = MACRO_CALL_START.matcher(code);
        return call.find() && call.group(1).equals(macro);
    }

    /**
     * The comma separated fields of a declaration macro's arguments (the line with the macro name, its parentheses
     * and brace removed). THROWs, naming the source and the declaration, when the declaration carries fewer than the
     * {@code expected} fields of the macro's arity, instead of indexing past them.
     */
    static String[] declarationFields(String arguments, String macro, int expected, Path source) {
        String[] fields = arguments.trim().split(",");
        if(fields.length < expected)
            throw new IllegalStateException(source + ": " + macro + " takes " + expected + " fields, the declaration \""
                    + arguments.trim() + "\" has " + fields.length);
        return fields;
    }

    private boolean endOfBlock(int lineIndex,List<String> lines) {
        if(lineIndex < lines.size() - 2) {
            for(int i = lineIndex; i < lines.size() - 2; i++) {
                //could be last brace; a stray empty statement after the return (svd.cpp: "return Status::OK;"
                //then ";") does not continue the body either
                if(lines.get(i + 1).trim().equals("}")
                        || lines.get(i + 1).trim().equals("};")
                        || lines.get(i + 1).trim().equals(";")
                        || lines.get(i + 1).isEmpty() || lines.get(i + 1).trim().isEmpty()) {
                    continue;
                }
                if(lines.get(i + 1).contains("DECLARE_TYPES") ||
                        lines.get(i + 1).contains("DECLARE_SHAPE_FN")||
                        lines.get(i + 1).contains("DECLARE_SYN") ||
                        lines.get(i).contains("DECLARE_TYPES") ||
                        lines.get(i).contains("DECLARE_SHAPE_FN")||
                        lines.get(i).contains("DECLARE_SYN") ||
                        lines.get(i + 1).contains("OP_")
                        || lines.get( i + 1).contains("////")) {
                    return true;
                } else if(!lines.get(i + 1).contains("DECLARE_TYPES")
                        || !lines.get(i + 1).contains("DECLARE_SHAPE_FN")
                        || !lines.get(i + 1).contains("DECLARE_SYN")
                        || !lines.get(i + 1).contains("OP_")
                        || !lines.get( i + 1).contains("////")) {
                    return false;
                }
            }
        }

        return true;

    }

    private String argDeclarationForType(OpNamespace.ArgDescriptor.ArgType argType) {
        switch(argType) {
            case INPUT_TENSOR:
                return INPUT_VARIABLE;
            case INT32:
            case INT64:
                return INT_ARG;
            case FLOAT:
            case DOUBLE:
                return T_ARG;
            case BOOL:
                return B_ARG;
            case OUTPUT_TENSOR:
                return OUTPUT_VARIABLE;
            case DATA_TYPE:
            case UNRECOGNIZED:
            default:
                throw new IllegalArgumentException("Processing illegal type " + argType);

        }
    }


    private static final Pattern STRING_ARGS_ALIAS = Pattern.compile("\\b(\\w+)\\s*=\\s*block\\.getSArguments\\(\\)\\s*;");
    private static final Pattern STRING_ARG_READ = Pattern.compile(
            "\\b(\\w+)\\s*=\\s*(block\\.getSArguments\\(\\)|\\w+)\\s*->\\s*at\\s*\\(\\s*(\\d+)\\s*\\)");

    /**
     * String arguments have no accessor macro: an op reads them as
     * {@code auto sArgs = block.getSArguments(); const std::string& equation = sArgs->at(0);}
     * (or {@code block.getSArguments()->at(0)} directly). Each such read declares STRING argument N.
     */
    private void processStringArgLine(String line, Set<String> stringArgAliases, List<ArgDescriptorProposal> argDescriptorProposals) {
        Matcher alias = STRING_ARGS_ALIAS.matcher(line);
        if(alias.find()) {
            stringArgAliases.add(alias.group(1));
            return;
        }

        Matcher read = STRING_ARG_READ.matcher(line);
        if(!read.find())
            return;
        String source = read.group(2);
        if(!source.startsWith("block.") && !stringArgAliases.contains(source))
            return;
        String argName = read.group(1);
        if(!isValidIdentifier(argName) || proposalWithNameAndType(argName, OpNamespace.ArgDescriptor.ArgType.STRING, argDescriptorProposals) != null)
            return;
        argDescriptorProposals.add(ArgDescriptorProposal.builder()
                .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                        .setArgType(OpNamespace.ArgDescriptor.ArgType.STRING)
                        .setName(argName)
                        .setArgIndex(Integer.parseInt(read.group(3)))
                        .build())
                .sourceOfProposal("cpp")
                .sourceLine(line)
                .proposalWeight(weight * 1000000)
                .build());
    }

    private void processArrayLine(List<String> iArgNames, List<Integer> iArgIndices,
                                  List<ArgDescriptorProposal> argDescriptorProposals,
                                  String line, OpNamespace.ArgDescriptor.ArgType argType) {
        String[] split = line.split(" = ");
        if(split.length == 1) {
            //invalid line
            return;
        }

        String[] arrSplit = split[0].split(" ");
        String name = arrSplit[0].replaceAll("\\[.*\\]","");
        Preconditions.checkState(!name.isEmpty());
        ArgDescriptorParserUtils.addArrayNameToList(line, iArgNames, iArgIndices, argDeclarationForType(argType));


        OpNamespace.ArgDescriptor argDescriptor = OpNamespace.ArgDescriptor.newBuilder()
                .setArgType(argType)
                .setIsArray(true)
                .setConvertBoolToInt(argType == OpNamespace.ArgDescriptor.ArgType.BOOL || line.contains("B_ARG"))
                .setName(name)
                .setArgIndex(-1).build();

        double weightToIncrementBy = weight * 1000000;
        ArgDescriptorProposal argDescriptorProposal = ArgDescriptorProposal.builder()
                .descriptor(argDescriptor)
                .sourceLine(line)
                .sourceOfProposal("cpp")
                .proposalWeight(weightToIncrementBy)
                .build();
        argDescriptorProposals.add(argDescriptorProposal);
    }


    private static List<String> accessorsForType(OpNamespace.ArgDescriptor.ArgType argType) {
        switch(argType) {
            case INPUT_TENSOR:
                return Arrays.asList(INPUT_VARIABLE, INPUT_LIST);
            case OUTPUT_TENSOR:
                return Arrays.asList(OUTPUT_VARIABLE, OUTPUT_NULLIFIED);
            case INT32:
            case INT64:
                return Arrays.asList(INT_ARG, I_ARG);
            case FLOAT:
            case DOUBLE:
                return Collections.singletonList(T_ARG);
            case BOOL:
                return Collections.singletonList(B_ARG);
            default:
                throw new IllegalArgumentException("Processing illegal type " + argType);
        }
    }

    private static final Pattern ELEMENT_READ = Pattern.compile("^\\s*(?:->|\\.)\\s*(?:e|t|getScalar|asVectorT)\\s*[<(]");

    /**
     * Whether every use of the accessors on the line is an element read such as {@code INPUT_VARIABLE(2)->e<int>(0)}.
     */
    private static boolean readsElementOfAccessor(String line, List<String> accessors) {
        boolean found = false;
        for(String accessor : accessors) {
            Matcher accessorCall = Pattern.compile("\\b" + accessor + "\\([^()]*\\)").matcher(line);
            while(accessorCall.find()) {
                found = true;
                if(!ELEMENT_READ.matcher(line.substring(accessorCall.end())).find())
                    return false;
            }
        }
        return found;
    }

    /**
     * The variable a declaration or assignment target names: {@code *z}, {@code dims[i]},
     * {@code config.numHeads} and {@code config->numHeads} name {@code z}, {@code dims} and {@code numHeads}.
     * Returns null when the target is not an identifier.
     */
    private static String declaratorName(String target) {
        String name = target.trim().replaceAll("\\[.*\\]", "").replaceAll("^[*&]+", "");
        int member = Math.max(name.lastIndexOf('.'), name.lastIndexOf("->") >= 0 ? name.lastIndexOf("->") + 1 : -1);
        if(member >= 0)
            name = name.substring(member + 1);
        return name.isEmpty() ? null : name;
    }

    /**
     * The loop variable of a list access such as {@code OUTPUT_VARIABLE(i)}, or null when the line addresses
     * its slot with a literal or an expression ({@code T_ARG(count++)}, {@code INPUT_VARIABLE(block.width() - 1)}).
     */
    private static String listAccessVariable(String line, OpNamespace.ArgDescriptor.ArgType argType) {
        for(String accessor : accessorsForType(argType)) {
            Matcher accessorCall = Pattern.compile("\\b" + accessor + "\\(\\s*([A-Za-z_]\\w*)\\s*\\)").matcher(line);
            if(accessorCall.find())
                return accessorCall.group(1);
        }
        return null;
    }

    /**
     * The literal slot the line addresses with an accessor of the type ({@code INPUT_VARIABLE(2)},
     * {@code OUTPUT_NULLIFIED(1)}, {@code B_ARG(0)}), or -1 when it addresses none with a literal.
     */
    private static int literalIndex(String line, OpNamespace.ArgDescriptor.ArgType argType) {
        if(line == null)
            return -1;
        for(String accessor : accessorsForType(argType)) {
            Matcher accessorCall = Pattern.compile("\\b" + accessor + "\\((\\d+)\\)").matcher(line);
            if(accessorCall.find())
                return Integer.parseInt(accessorCall.group(1));
        }
        return -1;
    }

    private static ArgDescriptorProposal proposalWithNameAndType(String name, OpNamespace.ArgDescriptor.ArgType argType,
                                                                 List<ArgDescriptorProposal> argDescriptorProposals) {
        for(ArgDescriptorProposal proposal : argDescriptorProposals) {
            if(proposal.getDescriptor().getArgType() == argType && proposal.getDescriptor().getName().equals(name))
                return proposal;
        }
        return null;
    }

    private static boolean hasCppProposalOfType(OpNamespace.ArgDescriptor.ArgType argType, List<ArgDescriptorProposal> argDescriptorProposals) {
        for(ArgDescriptorProposal proposal : argDescriptorProposals) {
            if(proposal.getDescriptor().getArgType() == argType && "cpp".equals(proposal.getSourceOfProposal()))
                return true;
        }
        return false;
    }

    private static final Pattern FOR_LOOP_VARIABLE = Pattern.compile("\\bfor\\s*\\([^;=]*?\\b(\\w+)\\s*=");

    //for-loop variables declared so far in the current op body
    private Set<String> loopVariables = new HashSet<>();

    //input slots the current op body only reads an element of, with the name of the value read
    private Map<Integer, String> elementReadInputs = new TreeMap<>();

    /**
     * Declares the input slots the op body reads only as values ({@code height = INPUT_VARIABLE(0)->e<int>(0)})
     * and no other line names. The proposal sits below the Java constructor parameters (weight 100), which name
     * such a slot better when they name it at all.
     */
    private void addElementReadInputs(List<ArgDescriptorProposal> argDescriptorProposals) {
        for(Map.Entry<Integer, String> read : elementReadInputs.entrySet()) {
            boolean named = false;
            for(ArgDescriptorProposal proposal : argDescriptorProposals) {
                OpNamespace.ArgDescriptor descriptor = proposal.getDescriptor();
                if(descriptor.getArgType() == OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR
                        && (descriptor.getArgIndex() == read.getKey() || descriptor.getName().equals(read.getValue()))) {
                    named = true;
                    break;
                }
            }
            if(named)
                continue;
            argDescriptorProposals.add(ArgDescriptorProposal.builder()
                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                            .setArgType(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR)
                            .setName(read.getValue())
                            .setArgIndex(read.getKey())
                            .build())
                    .sourceOfProposal(ELEMENT_READ_PROPOSAL_SOURCE)
                    .proposalWeight(99.0)
                    .build());
        }
        elementReadInputs = new TreeMap<>();
    }

    //{name, type} of the lists the current op body reads at an offset behind another list (see processOffsetListLine)
    private List<Pair<String, OpNamespace.ArgDescriptor.ArgType>> offsetLists = new ArrayList<>();
    //variables holding block.getIArguments() (or its dereference) in the current op body
    private Set<String> intArgVectorAliases = new HashSet<>();
    //integer argument slots the current op body reads by literal index from the argument vector
    private Map<Integer, String> intArgVectorReads = new TreeMap<>();

    private static final Pattern TENSOR_LIST_ACCESSOR_CAST = Pattern.compile(
            "\\b(" + INPUT_VARIABLE + "|" + INPUT_LIST + "|" + OUTPUT_VARIABLE + "|" + OUTPUT_NULLIFIED
                    + ")\\(\\s*static_cast<[^<>()]+>\\s*\\(([^()]*)\\)\\s*\\)");

    /**
     * {@code INPUT_VARIABLE(static_cast<int>(arrayIndex))} addresses the same slot as {@code INPUT_VARIABLE(arrayIndex)}:
     * the cast of a slot expression is dropped so that the access parses like any other.
     */
    static String withoutSlotCasts(String line) {
        return TENSOR_LIST_ACCESSOR_CAST.matcher(line).replaceAll("$1($2)");
    }

    private static final Pattern OFFSET_LIST_ACCESS = Pattern.compile(
            "(?:^|[\\s*&])(\\w+)\\s*=\\s*(" + INPUT_VARIABLE + "|" + INPUT_LIST + "|" + OUTPUT_VARIABLE + "|" + OUTPUT_NULLIFIED
                    + ")\\(\\s*([A-Za-z_]\\w*)\\s*\\+\\s*([A-Za-z_]\\w*)\\s*\\)\\s*;");

    /**
     * A variadic list stored behind another one: dynamic_stitch reads {@code data = INPUT_VARIABLE(numOfData + e)}
     * after its indices {@code INPUT_VARIABLE(e)}, legacy_shuffle {@code moves = INPUT_VARIABLE(arrayCount + arrayIndex)}
     * after its sources. One operand is the loop variable, the other the length of the lists before it. Each such
     * list is one argument following the lists addressed from slot 0; it is placed when the op body closes, as the
     * body may read it before the list it follows.
     */
    private void processOffsetListLine(String line) {
        Matcher access = OFFSET_LIST_ACCESS.matcher(line);
        if(!access.find())
            return;
        String first = access.group(3), second = access.group(4);
        boolean firstIsLoop = loopVariables.contains(first), secondIsLoop = loopVariables.contains(second);
        if(firstIsLoop == secondIsLoop)
            return;
        String name = access.group(1);
        if(!isValidIdentifier(name))
            return;
        String accessor = access.group(2);
        OpNamespace.ArgDescriptor.ArgType argType = accessor.startsWith("INPUT")
                ? OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR : OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR;
        Pair<String, OpNamespace.ArgDescriptor.ArgType> list = Pair.of(name, argType);
        if(!offsetLists.contains(list))
            offsetLists.add(list);
    }

    private void addOffsetLists(List<ArgDescriptorProposal> argDescriptorProposals) {
        for(Pair<String, OpNamespace.ArgDescriptor.ArgType> list : offsetLists) {
            if(proposalWithNameAndType(list.getFirst(), list.getSecond(), argDescriptorProposals) != null)
                continue;
            int next = 0;
            for(ArgDescriptorProposal proposal : argDescriptorProposals) {
                if(proposal.getDescriptor().getArgType() == list.getSecond() && "cpp".equals(proposal.getSourceOfProposal()))
                    next = Math.max(next, proposal.getDescriptor().getArgIndex() + 1);
            }
            argDescriptorProposals.add(ArgDescriptorProposal.builder()
                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                            .setArgType(list.getSecond())
                            .setName(list.getFirst())
                            .setArgIndex(next)
                            .build())
                    .sourceOfProposal("cpp")
                    .proposalWeight(weight * 1000000)
                    .build());
        }
        offsetLists = new ArrayList<>();
    }

    private static final Pattern INT_ARGS_VECTOR_ALIAS = Pattern.compile(
            "\\b(\\w+)\\s*=\\s*\\*?\\s*(block\\.getIArguments\\(\\)|\\w+)\\s*;");
    private static final Pattern INT_ARGS_VECTOR_READ = Pattern.compile(
            "\\b(\\w+)\\s*=\\s*(block\\.getIArguments\\(\\)|\\w+)\\s*(?:\\[\\s*(\\d+)\\s*\\]|(?:->|\\.)\\s*at\\s*\\(\\s*(\\d+)\\s*\\))\\s*;");

    /**
     * Integer arguments read from the argument vector rather than through INT_ARG: legacy_shuffle holds
     * {@code integerArguments = block.getIArguments()}, {@code arguments = *integerArguments} and reads
     * {@code arrayCount = arguments[0]}. A read at a literal index declares that integer argument.
     */
    private void processIntArgVectorLine(String line) {
        Matcher alias = INT_ARGS_VECTOR_ALIAS.matcher(line);
        if(alias.find()) {
            String source = alias.group(2);
            if(source.startsWith("block.") || intArgVectorAliases.contains(source))
                intArgVectorAliases.add(alias.group(1));
            return;
        }
        Matcher read = INT_ARGS_VECTOR_READ.matcher(line);
        if(!read.find())
            return;
        String source = read.group(2);
        if(!source.startsWith("block.") && !intArgVectorAliases.contains(source))
            return;
        String name = read.group(1);
        if(!isValidIdentifier(name))
            return;
        int index = Integer.parseInt(read.group(3) != null ? read.group(3) : read.group(4));
        intArgVectorReads.putIfAbsent(index, name);
    }

    /**
     * Declares the integer arguments read from the argument vector that no INT_ARG read declares. Like element
     * reads of inputs they rank below the Java constructor parameters, which name such a slot better when they
     * name it at all.
     */
    private void addIntArgVectorReads(List<ArgDescriptorProposal> argDescriptorProposals) {
        for(Map.Entry<Integer, String> read : intArgVectorReads.entrySet()) {
            boolean named = false;
            for(ArgDescriptorProposal proposal : argDescriptorProposals) {
                OpNamespace.ArgDescriptor descriptor = proposal.getDescriptor();
                if(descriptor.getArgType() == OpNamespace.ArgDescriptor.ArgType.INT64
                        && (descriptor.getArgIndex() == read.getKey() || descriptor.getName().equals(read.getValue()))) {
                    named = true;
                    break;
                }
            }
            if(named)
                continue;
            argDescriptorProposals.add(ArgDescriptorProposal.builder()
                    .descriptor(OpNamespace.ArgDescriptor.newBuilder()
                            .setArgType(OpNamespace.ArgDescriptor.ArgType.INT64)
                            .setName(read.getValue())
                            .setArgIndex(read.getKey())
                            .build())
                    .sourceOfProposal(ELEMENT_READ_PROPOSAL_SOURCE)
                    .proposalWeight(99.0)
                    .build());
        }
        intArgVectorReads = new TreeMap<>();
    }

    /**
     * Source label of an input slot named after the value the op body reads from it. It ranks below the Java
     * constructor parameters and above Java fields when weights tie (see ArgDescriptorParserUtils#PROPOSAL_TIE_BREAK).
     */
    public static final String ELEMENT_READ_PROPOSAL_SOURCE = "cppElementRead";

    /**
     * Source label of an argument only the op's shape function reads; ranks like {@link #ELEMENT_READ_PROPOSAL_SOURCE}.
     */
    public static final String SHAPE_FUNCTION_PROPOSAL_SOURCE = "cppShapeFunction";

    /**
     * Two names the op body reads at one literal slot of one type are rank- or count-conditional aliases of the
     * slot (clipbynorm_bp reads gradO = INPUT_VARIABLE(1) and, without a T argument, clipNorm = INPUT_VARIABLE(1)).
     * An optional argument that also has a later slot has already moved there (see processLine); of the names
     * still sharing a slot, the best supported declaration owns it and, on equal support, the one the body
     * declares first - not the alphabetically first name.
     */
    private static void resolveSlotAliases(List<ArgDescriptorProposal> argDescriptorProposals) {
        Map<String, ArgDescriptorProposal> owners = new HashMap<>();
        Set<ArgDescriptorProposal> aliases = Collections.newSetFromMap(new IdentityHashMap<>());
        for(ArgDescriptorProposal proposal : argDescriptorProposals) {
            OpNamespace.ArgDescriptor descriptor = proposal.getDescriptor();
            if(!"cpp".equals(proposal.getSourceOfProposal()) || descriptor.getIsArray() || descriptor.getArgIndex() < 0)
                continue;
            String slot = descriptor.getArgType() + ":" + descriptor.getArgIndex();
            ArgDescriptorProposal owner = owners.get(slot);
            if(owner == null) {
                owners.put(slot, proposal);
            } else if(proposal.getProposalWeight() > owner.getProposalWeight()) {
                aliases.add(owner);
                owners.put(slot, proposal);
            } else {
                aliases.add(proposal);
            }
        }
        argDescriptorProposals.removeIf(aliases::contains);
    }

    private static boolean isFlagLiteral(String value) {
        return value.trim().matches("-?\\d+|true|false");
    }

    private void processLine(List<String> iArgNames, List<Integer> iArgIndices,
                             List<ArgDescriptorProposal> argDescriptorProposals,
                             String line, OpNamespace.ArgDescriptor.ArgType argType, String opName) {
        //a trailing comment ("... ? INT_ARG(0) : 0;  // INT_ARG(0): 0-NCHW") is no part of the declaration
        String code = stripTrailingComment(line).trim();
        //"type name = block.getIArguments()->size() > n ? INT_ARG(n) : default;" declares optional argument n as
        //plainly as "type name = INT_ARG(n);" does: its "->" is the size guard, not a read through the argument
        //(scalar arguments only: optional tensor slots keep their existing handling)
        boolean optionalDeclaration = argType != OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR
                && argType != OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR
                && Pattern.matches(ARG_OPTIONAL_DECLARATION, code);
        boolean matchesPureDeclaration = Pattern.matches(ARG_DECLARATION,code) || Pattern.matches(ARG_BOOL_EQUALS_DECLARATION,code)
                || Pattern.matches(ARRAY_ASSIGNMENT,code) || optionalDeclaration;
        String[] split = line.split("\\s*=\\s*");
        if(split.length == 1) {
            //invalid line
            noteUnnamed(opName, argType, line, code);
            return;
        }

        String[] arrSplit = split[0].split(" ");
        //type + name
        //the slot is the literal argument of the accessor the line actually uses: OUTPUT_NULLIFIED(1) and
        //INPUT_LIST(1) address the same slots as OUTPUT_VARIABLE(1)/INPUT_VARIABLE(1)
        Integer index = literalIndex(line, argType);

        if(index < 0) {
            //a slot addressed by a for-loop variable (OUTPUT_VARIABLE(i)) is an element of a variadic list.
            //When it is the first slot of the type the op declares, the list starts at slot 0. Otherwise the
            //loop re-reads slots already declared (embedding_lookup's partitions after INPUT_VARIABLE(0)/(1))
            //or a list already declared ("for (...; ++i) outArrs[i] = OUTPUT_VARIABLE(i);") and declares no
            //new slot: guessing an index made loop names such as "i" and "partition" into fabricated slots.
            String listVariable = listAccessVariable(line, argType);
            if(listVariable != null && loopVariables.contains(listVariable)) {
                if(hasCppProposalOfType(argType, argDescriptorProposals))
                    return;
                index = 0;
            } else if(argType != OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR
                    && argType != OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR) {
                //a scalar read at a computed slot (autoregressive_decode's T_ARG(cursor++), tensormmul_bp's
                //axesA[e] = INT_ARG(e + 1)) is an element of a layout the op builds at run time: a guessed index
                //(the count of arguments seen so far) made those reads into fabricated fixed slots
                findings.add(PublishedOpDescriptors.finding(PublishedOpDescriptors.Kind.UNFIXED_INDEX, opName,
                        argType.name(), location(line), code));
                return;
            } else {
                //the slot is computed (INPUT_VARIABLE(count) for optional arguments):
                //guess index based on current number of indices already added
                index = iArgIndices.size();
            }
        }


        ArgDescriptorParserUtils.addNameToList(line, iArgNames, iArgIndices,  argDeclarationForType(argType));
        //"auto value = INPUT_VARIABLE(2)->e<double>(0);" declares a scalar read from the tensor, not the tensor.
        //The slot still counts towards the guessed index of later arguments, so this check follows addNameToList.
        if((argType == OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR || argType == OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR)
                && readsElementOfAccessor(line, accessorsForType(argType))) {
            //the slot is still an input of the op (create_list: height = INPUT_VARIABLE(0)->e<int>(0) reads the
            //list height from input 0). It is named after the value read from it only if nothing else names it.
            String valueName = declaratorName(arrSplit[arrSplit.length - 1]);
            int literal = literalIndex(line, argType);
            if(argType == OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR && literal >= 0 && isValidIdentifier(valueName))
                elementReadInputs.putIfAbsent(literal, valueName);
            return;
        }
        //the argument is the condition of a selection: the declared name is the selected value
        //(modelopt_*_linear: "dtype = INT_ARG(0) ? FLOAT32 : ArrayOptions::dataType(x)" reads the floatOutput flag)
        Matcher asCondition = Pattern.compile(ARG_AS_CONDITION).matcher(code);
        if(asCondition.matches() && !(isFlagLiteral(asCondition.group(1)) && isFlagLiteral(asCondition.group(2))))
            return;
        //note sometimes we have individual array entries for names, we need to strip out index indicators like [i]
        String argName = declaratorName(arrSplit[arrSplit.length - 1]);
        if(argName == null) {
            noteUnnamed(opName, argType, line, code);
            return;
        }

        Preconditions.checkState(!argName.isEmpty());
        //more than a typename variable name present
        if(arrSplit.length > 2) {
            //skip type
            for(int i = 1; i < arrSplit.length; i++) {
                //handle inline comments
                arrSplit[i] = arrSplit[i].trim();
                arrSplit[i] = arrSplit[i].replace(";","");
                if(isValidIdentifier(arrSplit[i])) {
                    argName = arrSplit[i];
                    Preconditions.checkState(!argName.isEmpty());
                    break;
                }
            }
        }

        Preconditions.checkState(!argName.isEmpty());
        //a name that is not a C++ identifier (a call, a cast, a fragment of a condition) names no argument
        if(!isValidIdentifier(argName)) {
            noteUnnamed(opName, argType, line, code);
            return;
        }

        //an op reads one name through several accessor types (keepDims = B_ARG(0) / keepDims = (bool)T_ARG(0)):
        //each type is a separate argument, so only a proposal of the same name AND type is a repeat
        ArgDescriptorProposal sameNameAndType = proposalWithNameAndType(argName, argType, argDescriptorProposals);
        if(sameNameAndType != null) {
            //a name read at several literal slots of one type is an optional argument that moves back when
            //an earlier optional argument is present (sconv2d_bp: bias = INPUT_VARIABLE(3) without
            //weightsPoint, bias = INPUT_VARIABLE(4) with it). The full layout - every optional argument
            //present - is the op's argument contract, so the name takes its highest literal slot.
            //A slot another name of the same type already holds is a swap, not an optional layout (matmul:
            //x = INPUT_VARIABLE(1); y = INPUT_VARIABLE(0); exchanges the operands of auto x/y = INPUT_VARIABLE(0/1)).
            int literal = literalIndex(line, argType);
            boolean slotHeldByOtherName = argDescriptorProposals.stream()
                    .anyMatch(other -> other != sameNameAndType
                            && other.getDescriptor().getArgType() == argType
                            && other.getDescriptor().getArgIndex() == literal);
            if(!bannedMaxIndexOps.contains(opName)
                    && literal > sameNameAndType.getDescriptor().getArgIndex()
                    && !slotHeldByOtherName
                    && literalIndex(sameNameAndType.getSourceLine(), argType) >= 0) {
                sameNameAndType.setDescriptor(sameNameAndType.getDescriptor().toBuilder().setArgIndex(literal).build());
                sameNameAndType.setSourceLine(line);
            }
            return;
        }

        OpNamespace.ArgDescriptor argDescriptor = OpNamespace.ArgDescriptor.newBuilder()
                .setArgType(argType)
                .setConvertBoolToInt(argType == OpNamespace.ArgDescriptor.ArgType.BOOL && !line.contains("B_ARG"))
                .setName(argName)
                .setArgIndex(index).build();
        double weightToIncrementBy = matchesPureDeclaration ? weight * 1000000 : weight;
        if(line.contains("->") && !optionalDeclaration) {
            weightToIncrementBy -= 100000;
        }

        ArgDescriptorProposal argDescriptorProposal = ArgDescriptorProposal.builder()
                .descriptor(argDescriptor)
                .sourceOfProposal("cpp")
                .sourceLine(line)
                .proposalWeight(weightToIncrementBy)
                .build();
        argDescriptorProposals.add(argDescriptorProposal);

        //remove duplicate proposals of one argument (same name AND type: the same name under another type is
        //another argument) and only keep the max index, ensuring all parameters are accounted for
        val groupedByNameAndType = argDescriptorProposals.stream().collect(Collectors.groupingBy(
                proposal -> proposal.getDescriptor().getArgType() + ":" + proposal.getDescriptor().getName()));
        List<ArgDescriptorProposal> toRemove = new ArrayList<>();
        if(!bannedMaxIndexOps.contains(opName))
            for(List<ArgDescriptorProposal> proposals : groupedByNameAndType.values()) {
                if(proposals.size() > 1) {
                    ArgDescriptorProposal max = proposals.get(0);
                    for(ArgDescriptorProposal proposal : proposals) {
                        if(max.getDescriptor().getArgIndex() < proposal.getDescriptor().getArgIndex())
                            max = proposal;
                    }
                    for(ArgDescriptorProposal proposal : proposals) {
                        if(proposal != max)
                            toRemove.add(proposal);
                    }
                }
            }

        //by identity: proposals are value objects and two equal ones must not take the kept maximum with them
        Set<ArgDescriptorProposal> removed = Collections.newSetFromMap(new IdentityHashMap<>());
        removed.addAll(toRemove);
        argDescriptorProposals.removeIf(removed::contains);

    }

    @Override
    public Map<String, List<ArgDescriptorProposal>> getProposals() {
        return doExtractArgDescriptors();
    }

    @Override
    public OpNamespace.OpDescriptor.OpDeclarationType typeFor(String name) {
        return opTypes.get(name);
    }
}
