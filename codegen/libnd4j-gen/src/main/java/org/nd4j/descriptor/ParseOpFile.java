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

package org.nd4j.descriptor;

import org.apache.commons.io.FileUtils;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.primitives.Pair;
import org.nd4j.descriptor.proposal.ArgDescriptorProposal;
import org.nd4j.descriptor.proposal.ArgDescriptorSource;
import org.nd4j.descriptor.proposal.impl.JavaSourceArgDescriptorSource;
import org.nd4j.descriptor.proposal.impl.Libnd4jArgDescriptorSource;
import org.nd4j.descriptor.proposal.impl.ArgDescriptorParserUtils;
import org.nd4j.ir.OpNamespace;
import org.nd4j.shade.protobuf.TextFormat;

import java.io.File;
import java.nio.charset.Charset;
import java.util.*;
import java.util.stream.Collectors;


/**
 * Parses the libnd4j code base based on a relative path
 * default of ../deeplearning4j/libnd4j
 * or a passed in file path.
 * It generates a descriptor for each op.
 * The file properties can be found at {@link OpDeclarationDescriptor}
 *
 *
 * @author Adam Gibson
 */
public class ParseOpFile {


    public static void main(String...args) throws Exception {
        String libnd4jPath = args.length > 0 ? args[0] : Libnd4jArgDescriptorSource.DEFAULT_LIBND4J_DIRECTORY;
        String outputFilePath = args.length > 1 ? args[1] : ArgDescriptorParserUtils.DEFAULT_OUTPUT_FILE;
        //the published descriptors the output only widens (PublishedOpDescriptors)
        File publishedFile = args.length > 2 ? new File(args[2])
                : new File(new File(libnd4jPath).getParent(), PublishedOpDescriptors.DEFAULT_RELATIVE_PATH);

        File libnd4jRootDir = new File(libnd4jPath);
        StringBuilder nd4jApiSourceDir = new StringBuilder();
        nd4jApiSourceDir.append("nd4j");
        nd4jApiSourceDir.append(File.separator);
        nd4jApiSourceDir.append("nd4j-backends");
        nd4jApiSourceDir.append(File.separator);
        nd4jApiSourceDir.append("nd4j-api-parent");
        nd4jApiSourceDir.append(File.separator);
        nd4jApiSourceDir.append("nd4j-api");
        nd4jApiSourceDir.append(File.separator);
        nd4jApiSourceDir.append("src");
        nd4jApiSourceDir.append(File.separator);
        nd4jApiSourceDir.append("main");
        nd4jApiSourceDir.append(File.separator);
        nd4jApiSourceDir.append("java");
        File nd4jApiRootDir = new File(new File(libnd4jPath).getParent(),nd4jApiSourceDir.toString());
        System.out.println("Parsing  libnd4j code base at " + libnd4jRootDir.getAbsolutePath() + " and writing to " + outputFilePath);
        Libnd4jArgDescriptorSource libnd4jArgDescriptorSource = Libnd4jArgDescriptorSource.builder()
                .libnd4jPath(libnd4jPath)
                .weight(99999.0)
                .build();



        JavaSourceArgDescriptorSource javaSourceArgDescriptorSource = JavaSourceArgDescriptorSource.builder()
                .nd4jApiRootDir(nd4jApiRootDir)
                .weight(1.0)
                .build();

        Map<String, OpNamespace.OpDescriptor.OpDeclarationType> opTypes = new HashMap<>();

        Map<String,List<ArgDescriptorProposal>> proposals = new HashMap<>();
        for(ArgDescriptorSource argDescriptorSource : new ArgDescriptorSource[] {libnd4jArgDescriptorSource,javaSourceArgDescriptorSource}) {
            Map<String, List<ArgDescriptorProposal>> currProposals = argDescriptorSource.getProposals();
            for(Map.Entry<String,List<ArgDescriptorProposal>> entry : currProposals.entrySet()) {
                Preconditions.checkState(!entry.getKey().isEmpty());
                Set<String> seenNames = new HashSet<>();
                if(proposals.containsKey(entry.getKey())) {
                    List<ArgDescriptorProposal> currProposalsList = proposals.get(entry.getKey());
                    currProposalsList.addAll(entry.getValue().stream().filter(proposal -> {
                        Preconditions.checkState(!proposal.getDescriptor().getName().isEmpty());
                        boolean ret =  proposal.getDescriptor().getArgIndex() >= 0 &&  !seenNames.contains(proposal.getDescriptor().getName());
                        seenNames.add(proposal.getDescriptor().getName());
                        return ret;
                    }).collect(Collectors.toList()));

                }
                else {
                    Preconditions.checkState(!entry.getKey().isEmpty());
                    proposals.put(entry.getKey(),entry.getValue());
                }
            }
        }

        //A Java constructor can name tensor slots the op never touches (the generic 2-input/2-output
        //BaseReductionBp form of reduce_mean_bp): where the C++ bodies address an op's tensors by literal slot
        //only, no other source may declare a slot beyond the highest one they address.
        for(OpNamespace.ArgDescriptor.ArgType tensorType : new OpNamespace.ArgDescriptor.ArgType[] {
                OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR, OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR}) {
            Map<String, Integer> bounds = libnd4jArgDescriptorSource.literalTensorBounds(tensorType);
            for(Map.Entry<String, List<ArgDescriptorProposal>> opProposals : proposals.entrySet()) {
                Integer bound = bounds.get(opProposals.getKey());
                if(bound == null)
                    continue;
                opProposals.getValue().removeIf(proposal -> proposal.getDescriptor().getArgType() == tensorType
                        && proposal.getDescriptor().getArgIndex() > bound
                        && !Libnd4jArgDescriptorSource.isLibnd4jSource(proposal.getSourceOfProposal()));
            }
        }

        //A Java constructor can name scalar slots the op never reads (Upsampling2dDerivative's scaleH/scaleW, kept for
        //its own second-order call while upsampling2d_bp reads INT_ARG(0) alone): where the C++ bodies and shape
        //functions read an op's scalars of a type by literal slot only, no other source declares one beyond them.
        Set<String> unreadByNative = new LinkedHashSet<>();
        for(OpNamespace.ArgDescriptor.ArgType scalarType : Libnd4jArgDescriptorSource.SCALAR_TYPES) {
            Map<String, Integer> bounds = libnd4jArgDescriptorSource.literalScalarBounds(scalarType);
            for(Map.Entry<String, List<ArgDescriptorProposal>> opProposals : new TreeMap<>(proposals).entrySet()) {
                Integer bound = bounds.get(opProposals.getKey());
                if(bound == null)
                    continue;
                opProposals.getValue().removeIf(proposal -> {
                    OpNamespace.ArgDescriptor descriptor = proposal.getDescriptor();
                    boolean unread = descriptor.getArgType() == scalarType && descriptor.getArgIndex() > bound
                            && !Libnd4jArgDescriptorSource.isLibnd4jSource(proposal.getSourceOfProposal());
                    if(unread)
                        unreadByNative.add(PublishedOpDescriptors.finding(PublishedOpDescriptors.Kind.UNREAD_BY_NATIVE,
                                opProposals.getKey(), scalarType.name(), String.valueOf(descriptor.getArgIndex()),
                                descriptor.getName(), proposal.getSourceOfProposal(), String.valueOf(bound)));
                    return unread;
                });
            }
        }

        //every slot name is a Java identifier, whichever source proposed it: one that is not names no argument
        List<PublishedOpDescriptors.UnnamedRead> unnamedReads = new ArrayList<>(libnd4jArgDescriptorSource.getUnnamedReads());
        unnamedReads.addAll(javaSourceArgDescriptorSource.getUnnamedReads());
        for(Map.Entry<String, List<ArgDescriptorProposal>> opProposals : new TreeMap<>(proposals).entrySet()) {
            opProposals.getValue().removeIf(proposal -> {
                OpNamespace.ArgDescriptor descriptor = proposal.getDescriptor();
                String argName = descriptor.getName().replaceAll("\\[.*\\]", "").replace("*", "");
                if(ArgDescriptorParserUtils.isValidIdentifier(argName))
                    return false;
                unnamedReads.add(new PublishedOpDescriptors.UnnamedRead(opProposals.getKey(), descriptor.getArgType(),
                        descriptor.getArgIndex(), String.valueOf(proposal.getSourceOfProposal()),
                        "name '" + descriptor.getName() + "' from " + proposal.getSourceLine()));
                return true;
            });
        }

        //A scalar array read at a computed slot (tensormmul_bp's axesA[e] = INT_ARG(e + 1)) is proposed at index -1, and
        //the ranking (ArgDescriptorParserUtils.standardizeNames) places an index -1 descriptor after the op's last slot of
        //its type: a guess, axesA@2 where native's array starts at slot 1. Such an array starts at slot 0 only when the
        //op has no fixed slot of its type; otherwise no fixed slot is written for it.
        Set<String> unfixedArrays = new LinkedHashSet<>();
        for(Map.Entry<String, List<ArgDescriptorProposal>> opProposals : new TreeMap<>(proposals).entrySet()) {
            Set<OpNamespace.ArgDescriptor.ArgType> fixedTypes = opProposals.getValue().stream()
                    .filter(proposal -> proposal.getDescriptor().getArgIndex() >= 0)
                    .map(proposal -> proposal.getDescriptor().getArgType())
                    .collect(Collectors.toSet());
            opProposals.getValue().removeIf(proposal -> {
                OpNamespace.ArgDescriptor descriptor = proposal.getDescriptor();
                boolean unfixed = descriptor.getArgIndex() < 0
                        && Libnd4jArgDescriptorSource.SCALAR_TYPES.contains(descriptor.getArgType())
                        && fixedTypes.contains(descriptor.getArgType());
                if(unfixed)
                    unfixedArrays.add(PublishedOpDescriptors.finding(PublishedOpDescriptors.Kind.UNFIXED_INDEX,
                            opProposals.getKey(), descriptor.getArgType().name(),
                            String.valueOf(proposal.getSourceOfProposal()),
                            "array " + descriptor.getName() + " from " + proposal.getSourceLine()));
                return unfixed;
            });
        }

        //Opt-in audit: -Dnd4j.opdef.audit=true lists every tensor input another source still proposes for a C++ op
        //beyond the highest input slot the C++ names, or under a name the op also proposes as an output - the
        //shape of svd's former INPUT s/u/v.
        if(Boolean.getBoolean("nd4j.opdef.audit")) {
            Map<String, Integer> inputBounds = libnd4jArgDescriptorSource.literalTensorBounds(OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR);
            for(Map.Entry<String, List<ArgDescriptorProposal>> opProposals : new TreeMap<>(proposals).entrySet()) {
                List<ArgDescriptorProposal> list = opProposals.getValue();
                boolean cppOp = list.stream().anyMatch(p -> Libnd4jArgDescriptorSource.isLibnd4jSource(p.getSourceOfProposal()));
                if(!cppOp)
                    continue;
                int maxCppInput = list.stream()
                        .filter(p -> p.getDescriptor().getArgType() == OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR
                                && Libnd4jArgDescriptorSource.isLibnd4jSource(p.getSourceOfProposal()))
                        .mapToInt(p -> p.getDescriptor().getArgIndex()).max().orElse(-1);
                Set<String> outputNames = list.stream()
                        .filter(p -> p.getDescriptor().getArgType() == OpNamespace.ArgDescriptor.ArgType.OUTPUT_TENSOR)
                        .map(p -> p.getDescriptor().getName()).collect(Collectors.toSet());
                for(ArgDescriptorProposal p : list) {
                    if(p.getDescriptor().getArgType() != OpNamespace.ArgDescriptor.ArgType.INPUT_TENSOR
                            || Libnd4jArgDescriptorSource.isLibnd4jSource(p.getSourceOfProposal()))
                        continue;
                    boolean beyond = p.getDescriptor().getArgIndex() > maxCppInput;
                    boolean namedOutput = outputNames.contains(p.getDescriptor().getName());
                    if(beyond || namedOutput)
                        System.err.println("AUDIT " + opProposals.getKey() + " INPUT[" + p.getDescriptor().getArgIndex() + "] "
                                + p.getDescriptor().getName() + " src=" + p.getSourceOfProposal() + " cppMaxInput=" + maxCppInput
                                + " bound=" + (inputBounds.containsKey(opProposals.getKey()) ? inputBounds.get(opProposals.getKey()) : "open")
                                + (beyond ? " BEYOND" : "") + (namedOutput ? " OUTPUT_NAME" : ""));
                }
            }
        }

        javaSourceArgDescriptorSource.getOpTypes().forEach((k,v) -> {
            opTypes.put(k, OpNamespace.OpDescriptor.OpDeclarationType.valueOf(v.name()));
        });

        libnd4jArgDescriptorSource.getOpTypes().forEach((k,v) -> {
            opTypes.put(k, OpNamespace.OpDescriptor.OpDeclarationType.valueOf(v.name()));

        });

        opTypes.putAll(javaSourceArgDescriptorSource.getOpTypes());
        opTypes.putAll(libnd4jArgDescriptorSource.getOpTypes());

        // Opt-in diagnostics: -Dnd4j.opdef.debug=op1,op2 prints every proposal that competes for those ops.
        Set<String> debugOps = new HashSet<>(Arrays.asList(System.getProperty("nd4j.opdef.debug", "").split(",")));
        OpNamespace.OpDescriptorList.Builder listBuilder = OpNamespace.OpDescriptorList.newBuilder();
        for(Map.Entry<String,List<ArgDescriptorProposal>> proposal : proposals.entrySet()) {
            Preconditions.checkState(!proposal.getKey().isEmpty());
            if(debugOps.contains(proposal.getKey())) {
                for(ArgDescriptorProposal p : proposal.getValue()) {
                    System.err.println("DEBUG " + proposal.getKey() + " " + p.getDescriptor().getArgType() + "["
                            + p.getDescriptor().getArgIndex() + "] " + p.getDescriptor().getName() + " w="
                            + p.getProposalWeight() + " src=" + p.getSourceOfProposal() + " line=" + p.getSourceLine());
                }
            }
            Map<String, List<ArgDescriptorProposal>> collect = proposal.getValue().stream()
                    .collect(Collectors.groupingBy(input -> input.getDescriptor().getName()));
            //merge boolean and int64
            collect.entrySet().forEach(entry -> {
                ArgDescriptorParserUtils.standardizeTypes(entry.getValue());
            });

            Map<Pair<Integer, OpNamespace.ArgDescriptor.ArgType>, OpNamespace.ArgDescriptor> rankedProposals = ArgDescriptorParserUtils.
                    standardizeNames(collect, proposal.getKey());
            OpNamespace.OpDescriptor.Builder opDescriptorBuilder = OpNamespace.OpDescriptor.newBuilder()
                    .setOpDeclarationType(opTypes.get(proposal.getKey()))
                    .setName(proposal.getKey());
            rankedProposals.entrySet().stream().map(input -> input.getValue())
                    .forEach(argDescriptor -> {
                        opDescriptorBuilder.addArgDescriptor(argDescriptor);
                    });

            listBuilder.addOpList(opDescriptorBuilder.build());

        }

        OpNamespace.OpDescriptorList.Builder sortedListBuilder = OpNamespace.OpDescriptorList.newBuilder();
        List<OpNamespace.OpDescriptor> sortedDescriptors = new ArrayList<>();
        for(int i = 0; i < listBuilder.getOpListCount(); i++) {
            OpNamespace.OpDescriptor opList = listBuilder.getOpList(i);
            OpNamespace.OpDescriptor.Builder sortedOpBuilder = OpNamespace.OpDescriptor.newBuilder();
            //enum hash codes are identity hashes: a hashed grouping would order the types differently on every run
            Map<OpNamespace.ArgDescriptor.ArgType, List<OpNamespace.ArgDescriptor>> sortedByType = opList.getArgDescriptorList().stream()
                    .collect(Collectors.groupingBy(input -> input.getArgType(), TreeMap::new, Collectors.toList()));
            Set<String> namesEncountered = new HashSet<>();
            sortedByType.entrySet().forEach(entry -> {
                // Deduplicate by name within each arg type, keeping the entry with the lowest index.
                // This handles cases where DECLARE_SHAPE_FN re-parses the same INT_ARG declarations,
                // creating duplicate entries with the same name but potentially different indices.
                Map<String, OpNamespace.ArgDescriptor> dedupByName = new LinkedHashMap<>();
                for (OpNamespace.ArgDescriptor desc : entry.getValue()) {
                    String name = desc.getName();
                    if (!dedupByName.containsKey(name) || desc.getArgIndex() < dedupByName.get(name).getArgIndex()) {
                        dedupByName.put(name, desc);
                    }
                }
                List<OpNamespace.ArgDescriptor> deduped = new ArrayList<>(dedupByName.values());
                Collections.sort(deduped, Comparator.comparing(inputArg -> inputArg.getArgIndex()));

                // Preserve original arg indices — re-indexing breaks ONNX import
                // mappings that depend on specific arg positions.
                for(int j = 0; j < deduped.size(); j++) {
                    OpNamespace.ArgDescriptor currDescriptor = deduped.get(j);
                    boolean isArrayArg = false;
                    String finalName = currDescriptor.getName();
                    if(currDescriptor.getName().contains("[")) {
                        isArrayArg = true;
                        finalName = finalName.replaceAll("\\[.*\\]","").replace("*","");
                    }

                    OpNamespace.ArgDescriptor.Builder newDescriptor = OpNamespace.ArgDescriptor.newBuilder()
                            .setName(finalName)
                            .setArgIndex(currDescriptor.getArgIndex())
                            .setIsArray(isArrayArg)
                            .setArgType(currDescriptor.getArgType())
                            .setConvertBoolToInt(currDescriptor.getConvertBoolToInt());

                    sortedOpBuilder.addArgDescriptor(newDescriptor.build());

                    namesEncountered.add(finalName);

                }
            });

            sortedOpBuilder.setOpDeclarationType(opList.getOpDeclarationType());
            sortedOpBuilder.setName(opList.getName());
            sortedDescriptors.add(sortedOpBuilder.build());

        }


        //nothing published is renamed or dropped: the generator only adds (PublishedOpDescriptors)
        List<String> stabilityReport = new ArrayList<>();
        List<OpNamespace.OpDescriptor> stableDescriptors = PublishedOpDescriptors.stabilize(sortedDescriptors,
                PublishedOpDescriptors.load(publishedFile), stabilityReport);
        //what the sources found and did not write: computed slots, slots no identifier names, slots native never reads
        stabilityReport.addAll(libnd4jArgDescriptorSource.getFindings());
        stabilityReport.addAll(javaSourceArgDescriptorSource.getFindings());
        stabilityReport.addAll(unfixedArrays);
        stabilityReport.addAll(unreadByNative);
        stabilityReport.addAll(PublishedOpDescriptors.unnamedRows(unnamedReads, stableDescriptors));

        //sort alphabetically
        Collections.sort(stableDescriptors,Comparator.comparing(opDescriptor -> opDescriptor.getName()));
        //add placeholder as an op to map
        stableDescriptors.add(OpNamespace.OpDescriptor.newBuilder()
                .setName("placeholder")
                .setOpDeclarationType(OpNamespace.OpDescriptor.OpDeclarationType.LOGIC_OP_IMPL)
                .build());
        stableDescriptors.forEach(input -> {
            sortedListBuilder.addOpList(input);
        });


        String write = TextFormat.printToString(sortedListBuilder.build());
        FileUtils.writeStringToFile(new File(outputFilePath),write, Charset.defaultCharset());
        File reportFile = new File(outputFilePath + ".stability.tsv");
        FileUtils.writeStringToFile(reportFile, PublishedOpDescriptors.formatReport(stabilityReport), Charset.defaultCharset());
        System.out.println("Stabilized against " + publishedFile.getAbsolutePath() + "; report " + reportFile.getAbsolutePath()
                + " " + PublishedOpDescriptors.counts(stabilityReport));
    }


}
