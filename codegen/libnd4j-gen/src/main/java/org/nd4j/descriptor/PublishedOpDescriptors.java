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

package org.nd4j.descriptor;

import org.apache.commons.io.FileUtils;
import org.nd4j.ir.OpNamespace;
import org.nd4j.shade.protobuf.TextFormat;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.stream.Collectors;

/**
 * The published op descriptors (nd4j-api's {@code nd4j-op-def.pbtxt}) as a contract the generator only widens.
 * <p>
 * The generator derives argument names from the C++ bodies' local variables and the Java ops' constructors, so a
 * refactor that inlines a read ({@code auto seed = INT_ARG(0)} becoming {@code applySeedArgument(rng, INT_ARG(0))}) or
 * rebases a Java op loses or renames an argument that the framework-import mapping rules and the Java ops address by
 * name. {@link #stabilize} therefore keeps every published descriptor as published and only adds what the generator
 * finds beyond it:
 * <ul>
 *   <li>at an existing (op, argType, argIndex) slot the published descriptor is kept, name and flags;</li>
 *   <li>a published slot the generator no longer finds is kept;</li>
 *   <li>a published op the generator no longer emits is kept, whole;</li>
 *   <li>a generated slot at a position the op had not published, and a generated op, are added -- unless the slot's
 *       name would become ambiguous: a second slot of one name in one argType, or a slot sorting before the first
 *       slot of a name the op publishes (the import rules resolve a name's type from its first descriptor), is
 *       withheld and reported;</li>
 *   <li>an op's declaration type follows the generator, which reads it from the implementation macro.</li>
 * </ul>
 * Every kept-unfound item, every name or flag the generator gives differently and every addition is one report row
 * ({@link Kind}), the work list of contracts a person decides on. So is every argument a source finds but does not
 * write: one read at a computed slot (UNFIXED_INDEX), one no source names with a Java identifier (UNNAMED) and one a
 * Java op proposes beyond what the native op reads (UNREAD_BY_NATIVE).
 */
public class PublishedOpDescriptors {

    /** The published descriptors, relative to the repository root (the parent of the libnd4j directory). */
    public static final String DEFAULT_RELATIVE_PATH =
            "nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/resources/nd4j-op-def.pbtxt";

    /** Appended by ParseOpFile after the generated ops, never generated. */
    private static final String PLACEHOLDER = "placeholder";

    /** One report row's kind; the row's remaining columns follow it, tab separated. */
    public enum Kind {
        /** op, declarationType: published, no longer generated, kept. */
        KEPT_UNFOUND_OP,
        /** op, argType, argIndex, name: published, no longer generated, kept. */
        KEPT_UNFOUND_SLOT,
        /** op, argType, argIndex, publishedName, generatedName(s): the published name is kept. */
        NAME_CONFLICT,
        /** op, argType, argIndex, publishedIsArray/convertBoolToInt, generatedIsArray/convertBoolToInt: published kept. */
        FLAG_CONFLICT,
        /**
         * op, argType, argIndex, name, reason, slotsHoldingTheName: a generated slot NOT written because its name would
         * become ambiguous: SAME_TYPE (the op already carries the name in that argType) or PRECEDES_PUBLISHED (it would
         * sort before the name's first slot, so a lookup by name, which takes the first match, would change its answer).
         */
        WITHHELD_COLLISION,
        /**
         * op, argType, argIndex, name, slotsHoldingTheName: an added slot that gives a name the op already carries a
         * further argType, after its first slot (one logical argument as an int/float/bool argument or as a tensor, the
         * published convention: reduce_sum's dimensions INT64 and INPUT_TENSOR).
         */
        ADDED_DUAL_FORM,
        /** op, publishedType, generatedType: the generated type is written. */
        DECLARATION_TYPE_CHANGED,
        /** op, argType, argIndex, name: a slot the op had not published. */
        ADDED_SLOT,
        /** op, declarationType, argument count: an op that was not published. */
        ADDED_OP,
        /**
         * op, argType, source, expression: a scalar argument read or handed over at a computed slot (T_ARG(cursor++),
         * INT_ARG(e + 1), a Java argument after an array): an element of a layout built at run time, so no fixed slot
         * is written for it.
         */
        UNFIXED_INDEX,
        /**
         * op, argType, argIndex, source, expression: a slot a source reads or hands over without a Java identifier to
         * name it (a count such as addIArgument(dims.length), a fragment of a condition), which no other source names;
         * not written.
         */
        UNNAMED,
        /**
         * op, argType, argIndex, name, proposalSource, highestNativeSlot: a slot a non-native source proposes beyond
         * every slot of its type the native op reads (which it reads by literal slot only); not written.
         */
        UNREAD_BY_NATIVE,
        /**
         * op, argType, name, source, reason: a field of a Java op class that the class never hands to the op (it passes
         * no argument of the field's type: no add*Argument, no *Arguments list call, not in a super/this call); not
         * written.
         */
        UNREAD_JAVA_FIELD
    }

    /** A slot a source reads or hands over at a literal index without a name it can derive ({@link Kind#UNNAMED}). */
    public static final class UnnamedRead {
        private final String op;
        private final OpNamespace.ArgDescriptor.ArgType argType;
        private final int argIndex;
        private final String source;
        private final String expression;

        public UnnamedRead(String op, OpNamespace.ArgDescriptor.ArgType argType, int argIndex, String source,
                           String expression) {
            this.op = op;
            this.argType = argType;
            this.argIndex = argIndex;
            this.source = source;
            this.expression = expression;
        }
    }

    private static final Comparator<OpNamespace.ArgDescriptor> PUBLISHED_ORDER =
            Comparator.comparingInt((OpNamespace.ArgDescriptor arg) -> arg.getArgType().ordinal())
                    .thenComparingInt(OpNamespace.ArgDescriptor::getArgIndex);

    private PublishedOpDescriptors() {
    }

    /** The published descriptors; THROWs when the file is absent, since nothing may be generated without them. */
    public static OpNamespace.OpDescriptorList load(File published) throws IOException {
        if(!published.isFile())
            throw new IllegalStateException("published op descriptors not found at " + published.getAbsolutePath()
                    + ": pass the published nd4j-op-def.pbtxt as ParseOpFile's third argument");
        OpNamespace.OpDescriptorList.Builder builder = OpNamespace.OpDescriptorList.newBuilder();
        TextFormat.merge(FileUtils.readFileToString(published, StandardCharsets.UTF_8), builder);
        return builder.build();
    }

    /**
     * The generated ops (in their order) stabilized against the published ones, followed by the published ops the
     * generator no longer emits. Appends one tab separated row per finding to {@code report}.
     */
    public static List<OpNamespace.OpDescriptor> stabilize(List<OpNamespace.OpDescriptor> generated,
                                                           OpNamespace.OpDescriptorList published,
                                                           List<String> report) {
        Map<String, OpNamespace.OpDescriptor> publishedByName = new LinkedHashMap<>();
        for(OpNamespace.OpDescriptor op : published.getOpListList()) {
            if(PLACEHOLDER.equals(op.getName()))
                continue;
            if(publishedByName.put(op.getName(), op) != null)
                throw new IllegalStateException("the published op descriptors declare op " + op.getName() + " twice");
        }
        Set<String> generatedNames = new HashSet<>();
        List<OpNamespace.OpDescriptor> stable = new ArrayList<>(generated.size() + publishedByName.size());
        for(OpNamespace.OpDescriptor op : generated) {
            if(!generatedNames.add(op.getName()))
                throw new IllegalStateException("the generator emitted op " + op.getName() + " twice");
            OpNamespace.OpDescriptor publishedOp = publishedByName.get(op.getName());
            if(publishedOp == null) {
                OpNamespace.OpDescriptor added = withoutRepeatedNames(op, report);
                report.add(row(Kind.ADDED_OP, added.getName(), added.getOpDeclarationType().name(),
                        String.valueOf(added.getArgDescriptorCount())));
                stable.add(added);
            } else {
                stable.add(stabilizeOp(publishedOp, op, report));
            }
        }
        for(OpNamespace.OpDescriptor publishedOp : publishedByName.values()) {
            if(generatedNames.contains(publishedOp.getName()))
                continue;
            report.add(row(Kind.KEPT_UNFOUND_OP, publishedOp.getName(), publishedOp.getOpDeclarationType().name()));
            stable.add(publishedOp);
        }
        return stable;
    }

    private static OpNamespace.OpDescriptor stabilizeOp(OpNamespace.OpDescriptor publishedOp,
                                                        OpNamespace.OpDescriptor generatedOp,
                                                        List<String> report) {
        String op = publishedOp.getName();
        Map<String, List<OpNamespace.ArgDescriptor>> generatedBySlot = bySlot(generatedOp);
        Map<String, List<OpNamespace.ArgDescriptor>> publishedBySlot = bySlot(publishedOp);
        //every slot written so far, per name: the published ones, then the additions as they are accepted
        Map<String, List<OpNamespace.ArgDescriptor>> slotsByName = new LinkedHashMap<>();
        for(OpNamespace.ArgDescriptor publishedArg : publishedOp.getArgDescriptorList())
            slotsByName.computeIfAbsent(publishedArg.getName(), k -> new ArrayList<>()).add(publishedArg);

        List<OpNamespace.ArgDescriptor> merged = new ArrayList<>(publishedOp.getArgDescriptorList());
        for(OpNamespace.ArgDescriptor publishedArg : publishedOp.getArgDescriptorList()) {
            List<OpNamespace.ArgDescriptor> atSlot = generatedBySlot.get(slot(publishedArg));
            if(atSlot == null) {
                report.add(slotRow(Kind.KEPT_UNFOUND_SLOT, op, publishedArg));
                continue;
            }
            OpNamespace.ArgDescriptor sameName = atSlot.stream()
                    .filter(arg -> arg.getName().equals(publishedArg.getName())).findFirst().orElse(null);
            if(sameName == null) {
                report.add(row(Kind.NAME_CONFLICT, op, publishedArg.getArgType().name(),
                        String.valueOf(publishedArg.getArgIndex()), publishedArg.getName(),
                        atSlot.stream().map(OpNamespace.ArgDescriptor::getName).collect(Collectors.joining(","))));
            } else if(sameName.getIsArray() != publishedArg.getIsArray()
                    || sameName.getConvertBoolToInt() != publishedArg.getConvertBoolToInt()) {
                report.add(row(Kind.FLAG_CONFLICT, op, publishedArg.getArgType().name(),
                        String.valueOf(publishedArg.getArgIndex()),
                        publishedArg.getIsArray() + "/" + publishedArg.getConvertBoolToInt(),
                        sameName.getIsArray() + "/" + sameName.getConvertBoolToInt()));
            }
        }
        List<OpNamespace.ArgDescriptor> additions = new ArrayList<>(generatedOp.getArgDescriptorList());
        additions.sort(PUBLISHED_ORDER);
        for(OpNamespace.ArgDescriptor generatedArg : additions) {
            if(publishedBySlot.containsKey(slot(generatedArg)))
                continue;
            List<OpNamespace.ArgDescriptor> holding = slotsByName.get(generatedArg.getName());
            if(holding != null) {
                String reason = ambiguity(generatedArg, holding);
                if(reason != null) {
                    report.add(withheldRow(op, generatedArg, reason, holding));
                    continue;
                }
                report.add(row(Kind.ADDED_DUAL_FORM, op, generatedArg.getArgType().name(),
                        String.valueOf(generatedArg.getArgIndex()), generatedArg.getName(), slots(holding)));
            } else {
                report.add(slotRow(Kind.ADDED_SLOT, op, generatedArg));
            }
            merged.add(generatedArg);
            slotsByName.computeIfAbsent(generatedArg.getName(), k -> new ArrayList<>()).add(generatedArg);
        }
        merged.sort(PUBLISHED_ORDER);

        if(publishedOp.getOpDeclarationType() != generatedOp.getOpDeclarationType())
            report.add(row(Kind.DECLARATION_TYPE_CHANGED, op, publishedOp.getOpDeclarationType().name(),
                    generatedOp.getOpDeclarationType().name()));
        return OpNamespace.OpDescriptor.newBuilder()
                .setName(op)
                .setOpDeclarationType(generatedOp.getOpDeclarationType())
                .addAllArgDescriptor(merged)
                .build();
    }

    /**
     * Why writing {@code added} would make its name ambiguous, given the slots already holding the name; null when it
     * is a further argType of the name after its first slot.
     */
    private static String ambiguity(OpNamespace.ArgDescriptor added, List<OpNamespace.ArgDescriptor> holding) {
        for(OpNamespace.ArgDescriptor held : holding) {
            if(held.getArgType() == added.getArgType())
                return "SAME_TYPE";
        }
        OpNamespace.ArgDescriptor first = holding.stream().min(PUBLISHED_ORDER).get();
        return PUBLISHED_ORDER.compare(added, first) < 0 ? "PRECEDES_PUBLISHED" : null;
    }

    /** A generated op that was not published, keeping the first slot of each (name, argType) in published order. */
    private static OpNamespace.OpDescriptor withoutRepeatedNames(OpNamespace.OpDescriptor op, List<String> report) {
        List<OpNamespace.ArgDescriptor> ordered = new ArrayList<>(op.getArgDescriptorList());
        ordered.sort(PUBLISHED_ORDER);
        Map<String, List<OpNamespace.ArgDescriptor>> slotsByName = new LinkedHashMap<>();
        List<OpNamespace.ArgDescriptor> kept = new ArrayList<>(ordered.size());
        for(OpNamespace.ArgDescriptor arg : ordered) {
            List<OpNamespace.ArgDescriptor> holding = slotsByName.computeIfAbsent(arg.getName(), k -> new ArrayList<>());
            if(holding.stream().anyMatch(held -> held.getArgType() == arg.getArgType())) {
                report.add(withheldRow(op.getName(), arg, "SAME_TYPE", holding));
                continue;
            }
            holding.add(arg);
            kept.add(arg);
        }
        return op.toBuilder().clearArgDescriptor().addAllArgDescriptor(kept).build();
    }

    private static String withheldRow(String op, OpNamespace.ArgDescriptor arg, String reason,
                                      List<OpNamespace.ArgDescriptor> holding) {
        return row(Kind.WITHHELD_COLLISION, op, arg.getArgType().name(), String.valueOf(arg.getArgIndex()),
                arg.getName(), reason, slots(holding));
    }

    private static String slots(List<OpNamespace.ArgDescriptor> args) {
        return args.stream().sorted(PUBLISHED_ORDER).map(arg -> arg.getArgType().name() + "@" + arg.getArgIndex())
                .collect(Collectors.joining(","));
    }

    private static Map<String, List<OpNamespace.ArgDescriptor>> bySlot(OpNamespace.OpDescriptor op) {
        Map<String, List<OpNamespace.ArgDescriptor>> slots = new TreeMap<>();
        for(OpNamespace.ArgDescriptor arg : op.getArgDescriptorList())
            slots.computeIfAbsent(slot(arg), k -> new ArrayList<>()).add(arg);
        return slots;
    }

    private static String slot(OpNamespace.ArgDescriptor arg) {
        return arg.getArgType().name() + "#" + arg.getArgIndex();
    }

    private static String slotRow(Kind kind, String op, OpNamespace.ArgDescriptor arg) {
        return row(kind, op, arg.getArgType().name(), String.valueOf(arg.getArgIndex()), arg.getName());
    }

    private static String row(Kind kind, String... columns) {
        return kind.name() + "\t" + String.join("\t", columns);
    }

    /** One report row of a finding a source makes while proposing (source text may hold tabs: they become spaces). */
    public static String finding(Kind kind, String... columns) {
        String[] cells = new String[columns.length];
        for(int i = 0; i < columns.length; i++)
            cells[i] = String.valueOf(columns[i]).replace('\t', ' ').trim();
        return row(kind, cells);
    }

    /** One UNNAMED row per slot of {@code reads} that no descriptor of {@code written} holds, in the order read. */
    public static List<String> unnamedRows(Collection<UnnamedRead> reads, List<OpNamespace.OpDescriptor> written) {
        Map<String, Set<String>> slotsByOp = new HashMap<>();
        for(OpNamespace.OpDescriptor op : written) {
            Set<String> slots = new HashSet<>();
            for(OpNamespace.ArgDescriptor arg : op.getArgDescriptorList())
                slots.add(slot(arg));
            slotsByOp.put(op.getName(), slots);
        }
        Set<String> reported = new HashSet<>();
        List<String> rows = new ArrayList<>();
        for(UnnamedRead read : reads) {
            String slot = read.argType.name() + "#" + read.argIndex;
            Set<String> slots = slotsByOp.get(read.op);
            if(slots != null && slots.contains(slot))
                continue;
            if(!reported.add(read.op + "\t" + slot))
                continue;
            rows.add(finding(Kind.UNNAMED, read.op, read.argType.name(), String.valueOf(read.argIndex), read.source,
                    read.expression));
        }
        return rows;
    }

    /** The report as written: a header naming each kind's columns, then the rows in the order found. */
    public static String formatReport(List<String> report) {
        StringBuilder text = new StringBuilder();
        text.append("# kind\top\t...").append('\n');
        text.append("# KEPT_UNFOUND_OP\top\tdeclarationType").append('\n');
        text.append("# KEPT_UNFOUND_SLOT|ADDED_SLOT\top\targType\targIndex\tname").append('\n');
        text.append("# WITHHELD_COLLISION\top\targType\targIndex\tname\tSAME_TYPE|PRECEDES_PUBLISHED\tslotsHoldingTheName")
                .append('\n');
        text.append("# ADDED_DUAL_FORM\top\targType\targIndex\tname\tslotsHoldingTheName").append('\n');
        text.append("# NAME_CONFLICT\top\targType\targIndex\tpublishedName\tgeneratedNames").append('\n');
        text.append("# FLAG_CONFLICT\top\targType\targIndex\tpublished isArray/convertBoolToInt\tgenerated").append('\n');
        text.append("# DECLARATION_TYPE_CHANGED\top\tpublishedType\tgeneratedType").append('\n');
        text.append("# ADDED_OP\top\tdeclarationType\targumentCount").append('\n');
        text.append("# UNFIXED_INDEX\top\targType\tsource\texpression").append('\n');
        text.append("# UNNAMED\top\targType\targIndex\tsource\texpression").append('\n');
        text.append("# UNREAD_BY_NATIVE\top\targType\targIndex\tname\tproposalSource\thighestNativeSlot").append('\n');
        text.append("# UNREAD_JAVA_FIELD\top\targType\tname\tsource\treason").append('\n');
        for(String row : report)
            text.append(row).append('\n');
        return text.toString();
    }

    /** Rows per kind, in {@link Kind} order. */
    public static Map<Kind, Long> counts(List<String> report) {
        Map<Kind, Long> counts = new TreeMap<>();
        for(Kind kind : Kind.values())
            counts.put(kind, 0L);
        for(String row : report)
            counts.merge(Kind.valueOf(row.substring(0, row.indexOf('\t'))), 1L, Long::sum);
        return counts;
    }
}
