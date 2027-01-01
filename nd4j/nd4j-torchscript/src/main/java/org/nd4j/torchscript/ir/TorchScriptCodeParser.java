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

package org.nd4j.torchscript.ir;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.torchscript.format.TorchScriptTensorInfo;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Parser for TorchScript's generated Python-like IR stored in {@code code/**\/*.py}
 * inside TorchScript {@code .pt} ZIP archives.
 *
 * <p>Resolves module class definitions, recursively inlines submodule {@code forward()}
 * calls, statically folds inference-time guards such as {@code if self.training:} and
 * {@code if torch.__isnot__(bias, None):}, and produces a {@link TorchScriptGraph}
 * whose {@link TorchScriptNode}s carry exact ATen/prim op names, tensor inputs, and
 * literal attributes ready for lowering via {@code OpMappingRegistry}.
 */
@Slf4j
public class TorchScriptCodeParser {

    private static final Object NONE_SENTINEL = new Object();

    private final Map<String, ClassDef> classesByQualifiedName = new LinkedHashMap<>();
    private final Map<String, ClassDef> classesBySimpleName = new LinkedHashMap<>();
    private final Map<String, MethodDef> topLevelFunctions = new LinkedHashMap<>();
    private final Map<String, TorchScriptTensorInfo> tensorInfos;

    private final List<TorchScriptNode> emittedNodes = new ArrayList<>();
    private final Map<String, TorchScriptValue> emittedValues = new LinkedHashMap<>();
    private final List<TorchScriptValue> graphInputs = new ArrayList<>();
    private final List<TorchScriptValue> graphOutputs = new ArrayList<>();
    private int nodeCounter = 0;

    private TorchScriptCodeParser(Map<String, TorchScriptTensorInfo> tensorInfos) {
        this.tensorInfos = tensorInfos != null ? tensorInfos : Collections.emptyMap();
    }

    /**
     * Parse TorchScript {@code code/*.py} files into a {@link TorchScriptGraph}.
     *
     * @param codeFiles   map of relative entry path (e.g. {@code "code/__torch__/my_mod.py"}) to source text
     * @param parsedData  parsed root object from {@code data.pkl} (may be null)
     * @param tensorInfos extracted tensor metadata keyed by full tensor name
     * @return populated {@link TorchScriptGraph}
     */
    public static TorchScriptGraph parse(Map<String, String> codeFiles,
                                         Object parsedData,
                                         Map<String, TorchScriptTensorInfo> tensorInfos) {
        if (codeFiles == null || codeFiles.isEmpty()) {
            return TorchScriptGraph.builder().build();
        }

        TorchScriptCodeParser parser = new TorchScriptCodeParser(tensorInfos);
        for (Map.Entry<String, String> entry : codeFiles.entrySet()) {
            parser.parseSourceFile(entry.getKey(), entry.getValue());
        }

        ClassDef rootClass = parser.findRootClass(parsedData);
        if (rootClass == null) {
            log.debug("No root module class with forward() found in {} code files", codeFiles.size());
            return TorchScriptGraph.builder().build();
        }

        MethodDef forward = rootClass.methods.get("forward");
        if (forward == null) {
            return TorchScriptGraph.builder().name(rootClass.simpleName).build();
        }

        Map<Object, Object> rootState = extractStateMap(parsedData);
        ModuleRef rootModule = new ModuleRef("", rootClass.qualifiedName, rootState);

        // Register graph inputs from forward's non-self parameters
        List<Object> inputArgs = new ArrayList<>();
        for (String param : forward.params) {
            if ("self".equals(param)) {
                continue;
            }
            TorchScriptValue inVal = TorchScriptValue.builder()
                    .name(param)
                    .isInput(true)
                    .build();
            parser.graphInputs.add(inVal);
            parser.emittedValues.put(param, inVal);
            inputArgs.add(new ValueRef(param));
        }

        // Register all known tensors as values in the graph
        for (TorchScriptTensorInfo info : parser.tensorInfos.values()) {
            TorchScriptValue val = TorchScriptValue.builder()
                    .name(info.getName())
                    .shape(info.getShape())
                    .dtype(info.getDataType())
                    .isParameter(!info.isBuffer())
                    .isBuffer(info.isBuffer())
                    .requiresGrad(info.isRequiresGrad())
                    .build();
            parser.emittedValues.put(info.getName(), val);
        }

        Object result = parser.executeMethod(rootModule, forward, inputArgs, Collections.emptyMap(), 0);
        parser.registerOutputs(result);

        return TorchScriptGraph.builder()
                .name(rootClass.simpleName)
                .nodes(parser.emittedNodes)
                .inputs(parser.graphInputs)
                .outputs(parser.graphOutputs)
                .values(parser.emittedValues)
                .isTraced(true)
                .build();
    }

    private void registerOutputs(Object result) {
        if (result instanceof ValueRef) {
            addOutputValue(((ValueRef) result).name);
        } else if (result instanceof TupleVal) {
            for (Object elem : ((TupleVal) result).elements) {
                registerOutputs(elem);
            }
        }
    }

    private void addOutputValue(String name) {
        TorchScriptValue existing = emittedValues.get(name);
        if (existing != null) {
            existing.setOutput(true);
            graphOutputs.add(existing);
        } else {
            TorchScriptValue out = TorchScriptValue.builder()
                    .name(name)
                    .isOutput(true)
                    .build();
            emittedValues.put(name, out);
            graphOutputs.add(out);
        }
    }

    private ClassDef findRootClass(Object parsedData) {
        if (parsedData instanceof PickleParser.ReduceResult) {
            PickleParser.ReduceResult rr = (PickleParser.ReduceResult) parsedData;
            if (rr.callable instanceof PickleParser.GlobalRef) {
                PickleParser.GlobalRef ref = (PickleParser.GlobalRef) rr.callable;
                String qual = ref.module + "." + ref.name;
                ClassDef found = classesByQualifiedName.get(qual);
                if (found != null && found.methods.containsKey("forward")) {
                    return found;
                }
                found = classesBySimpleName.get(ref.name);
                if (found != null && found.methods.containsKey("forward")) {
                    return found;
                }
            }
        }
        // Fallback: first class defined in code/__torch__.py or first class with forward()
        for (ClassDef cd : classesByQualifiedName.values()) {
            if (cd.qualifiedName.startsWith("__torch__.") && cd.qualifiedName.indexOf('.', 10) < 0
                    && cd.methods.containsKey("forward")) {
                return cd;
            }
        }
        for (ClassDef cd : classesByQualifiedName.values()) {
            if (cd.methods.containsKey("forward")) {
                return cd;
            }
        }
        return null;
    }

    // ==================== Source File & Block Parsing ====================

    private void parseSourceFile(String entryPath, String source) {
        String modulePrefix = entryPathToModulePrefix(entryPath);
        List<LogicalLine> lines = toLogicalLines(source);

        int i = 0;
        while (i < lines.size()) {
            LogicalLine line = lines.get(i);
            String text = line.text;
            if (text.startsWith("class ") && text.endsWith(":")) {
                String header = text.substring(6, text.length() - 1).trim();
                int paren = header.indexOf('(');
                String simpleName = paren >= 0 ? header.substring(0, paren).trim() : header;
                String qualifiedName = modulePrefix.isEmpty() ? simpleName : modulePrefix + "." + simpleName;
                ClassDef cd = new ClassDef(simpleName, qualifiedName);

                int bodyEnd = findBlockEnd(lines, i + 1, line.indent);
                parseClassBody(cd, lines, i + 1, bodyEnd);
                classesByQualifiedName.put(qualifiedName, cd);
                classesBySimpleName.putIfAbsent(simpleName, cd);
                i = bodyEnd;
            } else if (text.startsWith("def ") && text.endsWith(":")) {
                MethodDef md = parseMethodHeader(text);
                int bodyEnd = findBlockEnd(lines, i + 1, line.indent);
                md.body = parseBlock(lines, i + 1, bodyEnd, line.indent);
                String qualName = modulePrefix.isEmpty() ? md.name : modulePrefix + "." + md.name;
                topLevelFunctions.put(qualName, md);
                topLevelFunctions.putIfAbsent(md.name, md);
                i = bodyEnd;
            } else {
                i++;
            }
        }
    }

    private void parseClassBody(ClassDef cd, List<LogicalLine> lines, int start, int end) {
        int i = start;
        while (i < end) {
            LogicalLine line = lines.get(i);
            String text = line.text;
            if (text.startsWith("def ") && text.endsWith(":")) {
                MethodDef md = parseMethodHeader(text);
                int bodyEnd = findBlockEnd(lines, i + 1, line.indent);
                md.body = parseBlock(lines, i + 1, bodyEnd, line.indent);
                cd.methods.put(md.name, md);
                i = bodyEnd;
            } else if (text.contains(" : ") && !text.contains("=")) {
                int colon = text.indexOf(" : ");
                String fieldName = text.substring(0, colon).trim();
                String fieldType = text.substring(colon + 3).trim();
                cd.fieldTypes.put(fieldName, fieldType);
                i++;
            } else {
                i++;
            }
        }
    }

    private MethodDef parseMethodHeader(String text) {
        int nameStart = 4; // after "def "
        int openParen = text.indexOf('(', nameStart);
        int closeParen = findMatchingParen(text, openParen);
        String name = text.substring(nameStart, openParen).trim();
        String paramsStr = text.substring(openParen + 1, closeParen).trim();

        List<String> params = new ArrayList<>();
        Map<String, String> defaults = new LinkedHashMap<>();
        if (!paramsStr.isEmpty()) {
            for (String rawParam : splitTopLevel(paramsStr, ',')) {
                String p = rawParam.trim();
                if (p.isEmpty()) {
                    continue;
                }
                if (p.startsWith("*")) {
                    p = p.replaceFirst("^\\*+", "");
                }
                int eq = findTopLevelChar(p, '=');
                String defExpr = null;
                if (eq >= 0) {
                    defExpr = p.substring(eq + 1).trim();
                    p = p.substring(0, eq).trim();
                }
                int colon = findTopLevelChar(p, ':');
                if (colon >= 0) {
                    p = p.substring(0, colon).trim();
                }
                if (!p.isEmpty()) {
                    params.add(p);
                    if (defExpr != null) {
                        defaults.put(p, defExpr);
                    }
                }
            }
        }
        return new MethodDef(name, params, defaults);
    }

    private List<Stmt> parseBlock(List<LogicalLine> lines, int start, int end, int parentIndent) {
        List<Stmt> stmts = new ArrayList<>();
        int i = start;
        while (i < end) {
            LogicalLine line = lines.get(i);
            if (line.indent <= parentIndent) {
                break;
            }
            String text = line.text;
            if (text.startsWith("if ") && text.endsWith(":")) {
                String cond = text.substring(3, text.length() - 1).trim();
                int thenEnd = findBlockEnd(lines, i + 1, line.indent);
                List<Stmt> thenBody = parseBlock(lines, i + 1, thenEnd, line.indent);
                List<Stmt> elseBody = new ArrayList<>();
                int nextIdx = thenEnd;
                if (nextIdx < end && lines.get(nextIdx).indent == line.indent) {
                    String nextText = lines.get(nextIdx).text;
                    if (nextText.equals("else:")) {
                        int elseEnd = findBlockEnd(lines, nextIdx + 1, line.indent);
                        elseBody = parseBlock(lines, nextIdx + 1, elseEnd, line.indent);
                        nextIdx = elseEnd;
                    } else if (nextText.startsWith("elif ") && nextText.endsWith(":")) {
                        // Rewrite elif as nested if inside elseBody
                        List<LogicalLine> synth = new ArrayList<>(lines.subList(nextIdx, end));
                        LogicalLine first = synth.get(0);
                        synth.set(0, new LogicalLine(first.indent, "if " + first.text.substring(5)));
                        int elifEnd = findElifChainEnd(lines, nextIdx, end, line.indent);
                        elseBody = parseBlock(synth, 0, elifEnd - nextIdx, line.indent - 1);
                        nextIdx = elifEnd;
                    }
                }
                stmts.add(new IfStmt(cond, thenBody, elseBody));
                i = nextIdx;
            } else if (text.startsWith("for ") && text.endsWith(":")) {
                String header = text.substring(4, text.length() - 1).trim();
                int inIdx = header.indexOf(" in ");
                int bodyEnd = findBlockEnd(lines, i + 1, line.indent);
                List<Stmt> body = parseBlock(lines, i + 1, bodyEnd, line.indent);
                if (inIdx > 0) {
                    String varName = header.substring(0, inIdx).trim();
                    String iterExpr = header.substring(inIdx + 4).trim();
                    stmts.add(new ForStmt(varName, iterExpr, body));
                }
                i = bodyEnd;
            } else if (text.startsWith("return")) {
                String expr = text.length() > 6 ? text.substring(6).trim() : "";
                stmts.add(new ReturnStmt(expr));
                i++;
            } else if (text.equals("pass")) {
                i++;
            } else {
                int eq = findAssignmentEquals(text);
                if (eq > 0) {
                    String lhs = text.substring(0, eq).trim();
                    String rhs = text.substring(eq + 1).trim();
                    stmts.add(new AssignStmt(lhs, rhs));
                } else {
                    stmts.add(new ExprStmt(text));
                }
                i++;
            }
        }
        return stmts;
    }

    private int findElifChainEnd(List<LogicalLine> lines, int start, int end, int indent) {
        int i = start;
        while (i < end) {
            LogicalLine l = lines.get(i);
            if (l.indent == indent && (l.text.startsWith("elif ") || l.text.equals("else:"))) {
                i = findBlockEnd(lines, i + 1, indent);
            } else {
                break;
            }
        }
        return i;
    }

    private int findBlockEnd(List<LogicalLine> lines, int start, int headerIndent) {
        int i = start;
        while (i < lines.size() && lines.get(i).indent > headerIndent) {
            i++;
        }
        return i;
    }

    private List<LogicalLine> toLogicalLines(String source) {
        List<LogicalLine> result = new ArrayList<>();
        String[] rawLines = source.split("\\r?\\n");
        StringBuilder current = new StringBuilder();
        int currentIndent = 0;
        int bracketDepth = 0;

        for (String raw : rawLines) {
            String strippedComment = stripLineComment(raw);
            String trimmed = strippedComment.trim();
            if (trimmed.isEmpty()) {
                continue;
            }
            if (current.length() == 0) {
                currentIndent = countLeadingSpaces(strippedComment);
                current.append(trimmed);
            } else {
                current.append(' ').append(trimmed);
            }
            bracketDepth += netBracketDelta(trimmed);
            if (bracketDepth <= 0) {
                result.add(new LogicalLine(currentIndent, current.toString()));
                current.setLength(0);
                bracketDepth = 0;
            }
        }
        if (current.length() > 0) {
            result.add(new LogicalLine(currentIndent, current.toString()));
        }
        return result;
    }

    private String entryPathToModulePrefix(String entryPath) {
        String p = entryPath.replace('\\', '/');
        int codeIdx = p.indexOf("code/");
        if (codeIdx >= 0) {
            p = p.substring(codeIdx + 5);
        }
        if (p.endsWith(".py")) {
            p = p.substring(0, p.length() - 3);
        }
        if (p.endsWith("/__init__")) {
            p = p.substring(0, p.length() - 9);
        }
        return p.replace('/', '.');
    }

    // ==================== Symbolic Execution / Lowering ====================

    private Object executeMethod(ModuleRef selfMod, MethodDef method,
                                 List<Object> posArgs, Map<String, Object> kwArgs, int depth) {
        if (depth > 64) {
            log.warn("Max recursion depth reached in TorchScript method: {}", method.name);
            return NONE_SENTINEL;
        }
        Map<String, Object> env = new HashMap<>();
        int argIdx = 0;
        for (String param : method.params) {
            if ("self".equals(param)) {
                env.put("self", selfMod);
            } else if (argIdx < posArgs.size()) {
                env.put(param, posArgs.get(argIdx++));
            } else if (kwArgs.containsKey(param)) {
                env.put(param, kwArgs.get(param));
            } else if (method.defaults.containsKey(param)) {
                env.put(param, evalExpr(method.defaults.get(param), env, selfMod, depth));
            } else {
                env.put(param, NONE_SENTINEL);
            }
        }

        ReturnSignal ret = executeBlock(method.body, env, selfMod, depth);
        return ret != null ? ret.value : NONE_SENTINEL;
    }

    private ReturnSignal executeBlock(List<Stmt> stmts, Map<String, Object> env,
                                      ModuleRef selfMod, int depth) {
        for (Stmt stmt : stmts) {
            if (stmt instanceof AssignStmt) {
                AssignStmt as = (AssignStmt) stmt;
                List<String> targets = parseAssignTargets(as.lhs);
                Object val = evalExpr(as.rhs, env, selfMod, depth, targets.size());
                if (targets.size() == 1) {
                    env.put(targets.get(0), val);
                } else if (val instanceof TupleVal) {
                    List<Object> elems = ((TupleVal) val).elements;
                    for (int i = 0; i < targets.size(); i++) {
                        env.put(targets.get(i), i < elems.size() ? elems.get(i) : NONE_SENTINEL);
                    }
                } else if (val instanceof List) {
                    List<?> elems = (List<?>) val;
                    for (int i = 0; i < targets.size(); i++) {
                        env.put(targets.get(i), i < elems.size() ? elems.get(i) : NONE_SENTINEL);
                    }
                } else {
                    for (int i = 0; i < targets.size(); i++) {
                        env.put(targets.get(i), val);
                    }
                }
            } else if (stmt instanceof ReturnStmt) {
                ReturnStmt rs = (ReturnStmt) stmt;
                Object val = rs.expr.isEmpty() ? NONE_SENTINEL : evalExpr(rs.expr, env, selfMod, depth);
                return new ReturnSignal(val);
            } else if (stmt instanceof IfStmt) {
                IfStmt ifs = (IfStmt) stmt;
                Object cond = evalExpr(ifs.cond, env, selfMod, depth);
                Boolean truth = toStaticBoolean(cond);
                if (Boolean.TRUE.equals(truth)) {
                    ReturnSignal r = executeBlock(ifs.thenBody, env, selfMod, depth);
                    if (r != null) return r;
                } else if (Boolean.FALSE.equals(truth)) {
                    ReturnSignal r = executeBlock(ifs.elseBody, env, selfMod, depth);
                    if (r != null) return r;
                } else {
                    // Non-constant guard: prefer branch that does NOT raise an exception
                    boolean thenRaises = blockIsRaiseOnly(ifs.thenBody);
                    List<Stmt> chosen = thenRaises ? ifs.elseBody : ifs.thenBody;
                    ReturnSignal r = executeBlock(chosen, env, selfMod, depth);
                    if (r != null) return r;
                }
            } else if (stmt instanceof ForStmt) {
                ForStmt fs = (ForStmt) stmt;
                Object iterable = evalExpr(fs.iterExpr, env, selfMod, depth);
                if (iterable instanceof List) {
                    for (Object elem : (List<?>) iterable) {
                        env.put(fs.varName, elem);
                        ReturnSignal r = executeBlock(fs.body, env, selfMod, depth);
                        if (r != null) return r;
                    }
                }
            } else if (stmt instanceof ExprStmt) {
                evalExpr(((ExprStmt) stmt).expr, env, selfMod, depth);
            }
        }
        return null;
    }

    private boolean blockIsRaiseOnly(List<Stmt> stmts) {
        if (stmts.isEmpty()) {
            return false;
        }
        Stmt first = stmts.get(0);
        return first instanceof ExprStmt && ((ExprStmt) first).expr.contains("RaiseException");
    }

    private Object evalExpr(String expr, Map<String, Object> env, ModuleRef selfMod, int depth) {
        return evalExpr(expr, env, selfMod, depth, 1);
    }

    private Object evalExpr(String rawExpr, Map<String, Object> env, ModuleRef selfMod,
                            int depth, int expectedOutputs) {
        String expr = rawExpr.trim();
        if (expr.isEmpty()) {
            return NONE_SENTINEL;
        }

        // Unwrap enclosing parentheses unless it's a tuple literal like (a, b) or (a,)
        if (expr.startsWith("(") && findMatchingParen(expr, 0) == expr.length() - 1) {
            String inner = expr.substring(1, expr.length() - 1).trim();
            if (inner.isEmpty()) {
                return new TupleVal(Collections.emptyList());
            }
            List<String> tupleParts = splitTopLevel(inner, ',');
            if (tupleParts.size() > 1 || inner.endsWith(",")) {
                List<Object> elems = new ArrayList<>();
                for (String part : tupleParts) {
                    if (!part.trim().isEmpty()) {
                        elems.add(evalExpr(part, env, selfMod, depth));
                    }
                }
                return new TupleVal(elems);
            }
            return evalExpr(inner, env, selfMod, depth, expectedOutputs);
        }

        // Top-level comma-separated tuple (e.g. "return a, b")
        List<String> topCommas = splitTopLevel(expr, ',');
        if (topCommas.size() > 1) {
            List<Object> elems = new ArrayList<>();
            for (String part : topCommas) {
                if (!part.trim().isEmpty()) {
                    elems.add(evalExpr(part, env, selfMod, depth));
                }
            }
            return new TupleVal(elems);
        }

        // Literals
        if ("None".equals(expr)) {
            return NONE_SENTINEL;
        }
        if ("True".equals(expr)) {
            return Boolean.TRUE;
        }
        if ("False".equals(expr)) {
            return Boolean.FALSE;
        }
        if ((expr.startsWith("\"") && expr.endsWith("\""))
                || (expr.startsWith("'") && expr.endsWith("'"))) {
            return expr.substring(1, expr.length() - 1);
        }

        // List literal [...]
        if (expr.startsWith("[") && findMatchingBracket(expr, 0) == expr.length() - 1) {
            String inner = expr.substring(1, expr.length() - 1).trim();
            List<Object> list = new ArrayList<>();
            if (!inner.isEmpty()) {
                for (String item : splitTopLevel(inner, ',')) {
                    if (!item.trim().isEmpty()) {
                        list.add(evalExpr(item, env, selfMod, depth));
                    }
                }
            }
            return list;
        }

        // Numeric literal
        Number num = tryParseNumber(expr);
        if (num != null) {
            return num;
        }

        // Unary 'not '
        if (expr.startsWith("not ")) {
            Boolean b = toStaticBoolean(evalExpr(expr.substring(4), env, selfMod, depth));
            return b != null ? !b : NONE_SENTINEL;
        }

        // Binary operators (lowest precedence first)
        Object binResult = tryEvalBinary(expr, env, selfMod, depth);
        if (binResult != NOT_A_BINARY) {
            return binResult;
        }

        // Unary minus on non-literal expression
        if (expr.startsWith("-")) {
            Object inner = evalExpr(expr.substring(1), env, selfMod, depth);
            if (inner instanceof Long) return -((Long) inner);
            if (inner instanceof Double) return -((Double) inner);
            if (inner instanceof ValueRef) {
                return emitOp("aten::neg", Collections.singletonList(inner), Collections.emptyMap(), 1);
            }
        }

        // Function or method call: callee(args)
        if (expr.endsWith(")")) {
            int open = findCallOpenParen(expr);
            if (open > 0) {
                String calleeStr = expr.substring(0, open).trim();
                String argsStr = expr.substring(open + 1, expr.length() - 1).trim();
                return evalCall(calleeStr, argsStr, env, selfMod, depth, expectedOutputs);
            }
        }

        // Subscript / slice: target[index]
        if (expr.endsWith("]")) {
            int open = findSubscriptOpenBracket(expr);
            if (open > 0) {
                String targetStr = expr.substring(0, open).trim();
                String indexStr = expr.substring(open + 1, expr.length() - 1).trim();
                return evalSubscript(targetStr, indexStr, env, selfMod, depth);
            }
        }

        // Dotted attribute access: obj.attr
        int lastDot = findLastTopLevelDot(expr);
        if (lastDot > 0) {
            String objStr = expr.substring(0, lastDot).trim();
            String attr = expr.substring(lastDot + 1).trim();
            return resolveAttribute(objStr, attr, env, selfMod, depth);
        }

        // Plain identifier lookup
        if (env.containsKey(expr)) {
            return env.get(expr);
        }
        if (tensorInfos.containsKey(expr)) {
            return new ValueRef(expr);
        }
        return new SymbolRef(expr);
    }

    private Object resolveAttribute(String objStr, String attr, Map<String, Object> env,
                                    ModuleRef selfMod, int depth) {
        if ("CONSTANTS".equals(objStr)) {
            String full = "CONSTANTS." + attr;
            if (tensorInfos.containsKey(full)) {
                return new ValueRef(full);
            }
            return new ValueRef(full);
        }

        Object base = evalExpr(objStr, env, selfMod, depth);
        if (base instanceof ValueRef) {
            if ("real".equals(attr)) {
                return emitOp("aten::real", Collections.singletonList(base), Collections.emptyMap(), 1);
            }
            if ("imag".equals(attr)) {
                return emitOp("aten::imag", Collections.singletonList(base), Collections.emptyMap(), 1);
            }
        }
        if (base instanceof ModuleRef) {
            return resolveModuleAttribute((ModuleRef) base, attr);
        }
        if (base instanceof SymbolRef) {
            return new SymbolRef(((SymbolRef) base).name + "." + attr);
        }
        return new SymbolRef(objStr + "." + attr);
    }

    private Object resolveModuleAttribute(ModuleRef mod, String attr) {
        String fullName = mod.prefix + attr;
        if (tensorInfos.containsKey(fullName)) {
            return new ValueRef(fullName);
        }

        // Check pickled state map for concrete value or child module
        Object stateVal = null;
        boolean hasStateKey = false;
        if (mod.state != null && mod.state.containsKey(attr)) {
            stateVal = mod.state.get(attr);
            hasStateKey = true;
        } else if (mod.state != null && mod.state.get("_modules") instanceof Map) {
            Map<?, ?> submods = (Map<?, ?>) mod.state.get("_modules");
            if (submods.containsKey(attr)) {
                stateVal = submods.get(attr);
                hasStateKey = true;
            }
        }

        if (hasStateKey) {
            if (stateVal == null) {
                return NONE_SENTINEL;
            }
            if (stateVal instanceof PickleParser.ReduceResult) {
                PickleParser.ReduceResult rr = (PickleParser.ReduceResult) stateVal;
                String childClass = rr.callable instanceof PickleParser.GlobalRef
                        ? rr.callable.toString()
                        : null;
                return new ModuleRef(fullName + ".", childClass, extractStateMap(rr));
            }
            if (stateVal instanceof Boolean || stateVal instanceof Number || stateVal instanceof String
                    || stateVal instanceof List) {
                return stateVal;
            }
        }

        // Check declared field type in the class definition for submodule type
        ClassDef cd = resolveClass(mod.className);
        if (cd != null && cd.fieldTypes.containsKey(attr)) {
            String fieldType = cd.fieldTypes.get(attr);
            if (fieldType.startsWith("Optional[") && !tensorInfos.containsKey(fullName)) {
                return NONE_SENTINEL;
            }
            ClassDef subClass = resolveClass(fieldType);
            if (subClass != null) {
                return new ModuleRef(fullName + ".", subClass.qualifiedName, Collections.emptyMap());
            }
        }

        if ("training".equals(attr)) {
            return Boolean.FALSE;
        }
        return NONE_SENTINEL;
    }

    private Object evalCall(String calleeStr, String argsStr, Map<String, Object> env,
                            ModuleRef selfMod, int depth, int expectedOutputs) {
        // Unwrap parens around callee like "(conv1).forward"
        int lastDot = findLastTopLevelDot(calleeStr);
        String objPart = lastDot > 0 ? calleeStr.substring(0, lastDot).trim() : null;
        String methodName = lastDot > 0 ? calleeStr.substring(lastDot + 1).trim() : calleeStr;

        // Special TorchScript wrapper functions: annotate(Type, expr), unchecked_cast(Type, expr)
        if ("annotate".equals(calleeStr) || "unchecked_cast".equals(calleeStr)) {
            List<String> rawArgs = splitTopLevel(argsStr, ',');
            if (rawArgs.size() >= 2) {
                return evalExpr(rawArgs.get(1), env, selfMod, depth, expectedOutputs);
            }
            return NONE_SENTINEL;
        }

        // Parse positional and keyword arguments
        List<Object> posArgs = new ArrayList<>();
        Map<String, Object> kwArgs = new LinkedHashMap<>();
        if (!argsStr.isEmpty()) {
            for (String rawArg : splitTopLevel(argsStr, ',')) {
                String a = rawArg.trim();
                if (a.isEmpty()) {
                    continue;
                }
                int eq = findAssignmentEquals(a);
                if (eq > 0 && isSimpleIdentifier(a.substring(0, eq).trim())) {
                    String k = a.substring(0, eq).trim();
                    Object v = evalExpr(a.substring(eq + 1), env, selfMod, depth);
                    kwArgs.put(k, v);
                } else {
                    posArgs.add(evalExpr(a, env, selfMod, depth));
                }
            }
        }

        // Built-in helpers
        if ("range".equals(calleeStr)) {
            return evalRange(posArgs);
        }
        if ("len".equals(calleeStr) && posArgs.size() == 1) {
            Object arg = posArgs.get(0);
            if (arg instanceof List) return (long) ((List<?>) arg).size();
            if (arg instanceof TupleVal) return (long) ((TupleVal) arg).elements.size();
            return 0L;
        }
        if ("int".equals(calleeStr) && !posArgs.isEmpty()) {
            Object a = posArgs.get(0);
            if (a instanceof Number) return ((Number) a).longValue();
            return a;
        }
        if ("float".equals(calleeStr) && !posArgs.isEmpty()) {
            Object a = posArgs.get(0);
            if (a instanceof Number) return ((Number) a).doubleValue();
            return a;
        }

        // TorchScript comparison & control helpers
        if ("torch.__is__".equals(calleeStr) && posArgs.size() == 2) {
            return isSameObject(posArgs.get(0), posArgs.get(1));
        }
        if ("torch.__isnot__".equals(calleeStr) && posArgs.size() == 2) {
            return !isSameObject(posArgs.get(0), posArgs.get(1));
        }
        if ("torch.__not__".equals(calleeStr) && posArgs.size() == 1) {
            Boolean b = toStaticBoolean(posArgs.get(0));
            return b != null ? !b : Boolean.FALSE;
        }
        if (calleeStr.endsWith("RaiseException") || calleeStr.equals("ops.prim.RaiseException")) {
            return NONE_SENTINEL;
        }

        // Check if callee is a method call on an evaluated object (submodule or tensor)
        if (objPart != null) {
            Object receiver = evalExpr(objPart, env, selfMod, depth);

            // Submodule call: (self.conv1).forward(x) or self.helper(x)
            if (receiver instanceof ModuleRef) {
                ModuleRef targetMod = (ModuleRef) receiver;
                ClassDef cd = resolveClass(targetMod.className);
                if (cd != null && cd.methods.containsKey(methodName)) {
                    return executeMethod(targetMod, cd.methods.get(methodName), posArgs, kwArgs, depth + 1);
                }
            }

            // Tensor method call: x.view(...), x.permute(...), x.contiguous(), etc.
            if (receiver instanceof ValueRef) {
                return emitTensorMethod((ValueRef) receiver, methodName, posArgs, kwArgs, expectedOutputs);
            }

            // List append/etc.
            if (receiver instanceof List && "append".equals(methodName) && posArgs.size() == 1) {
                @SuppressWarnings("unchecked")
                List<Object> list = (List<Object>) receiver;
                list.add(posArgs.get(0));
                return NONE_SENTINEL;
            }
        }

        // Top-level TorchScript helper function call
        if (topLevelFunctions.containsKey(calleeStr)) {
            return executeMethod(selfMod, topLevelFunctions.get(calleeStr), posArgs, kwArgs, depth + 1);
        }

        // Direct torch.* / ops.aten.* / ops.prim.* call
        String normalizedOp = normalizeOpName(calleeStr);
        if (normalizedOp != null) {
            return emitOp(normalizedOp, posArgs, kwArgs, expectedOutputs);
        }

        log.debug("Unresolved TorchScript call: {}", calleeStr);
        return emitOp("aten::" + methodName, posArgs, kwArgs, expectedOutputs);
    }

    private Object evalSubscript(String targetStr, String indexStr, Map<String, Object> env,
                                 ModuleRef selfMod, int depth) {
        Object target = evalExpr(targetStr, env, selfMod, depth);
        if (target instanceof TupleVal) {
            Object idx = evalExpr(indexStr, env, selfMod, depth);
            if (idx instanceof Number) {
                List<Object> elems = ((TupleVal) target).elements;
                int i = ((Number) idx).intValue();
                if (i < 0) i += elems.size();
                if (i >= 0 && i < elems.size()) {
                    return elems.get(i);
                }
            }
        } else if (target instanceof List) {
            Object idx = evalExpr(indexStr, env, selfMod, depth);
            if (idx instanceof Number) {
                List<?> elems = (List<?>) target;
                int i = ((Number) idx).intValue();
                if (i < 0) i += elems.size();
                if (i >= 0 && i < elems.size()) {
                    return elems.get(i);
                }
            }
        } else if (target instanceof ValueRef) {
            List<String> dims = splitTopLevel(indexStr, ',');
            if (dims.size() > 1) {
                // Handle Ellipsis trailing index e.g. ffted[..., 0] or ffted[..., 1]
                String first = dims.get(0).trim();
                if ("...".equals(first) && dims.size() == 2) {
                    Object idx = evalExpr(dims.get(1), env, selfMod, depth);
                    Map<String, Object> kw = new LinkedHashMap<>();
                    kw.put("dim", -1L);
                    kw.put("index", idx);
                    return emitOp("aten::select", Collections.singletonList(target), kw, 1);
                }
                // General multi-axis slicing: apply aten::slice / aten::select per axis
                Object current = target;
                int dimOffset = 0;
                for (int d = 0; d < dims.size(); d++) {
                    String part = dims.get(d).trim();
                    if (":".equals(part) || "...".equals(part)) {
                        continue;
                    }
                    int colon = findTopLevelChar(part, ':');
                    if (colon >= 0) {
                        String[] sliceParts = part.split(":", -1);
                        Map<String, Object> kw = new LinkedHashMap<>();
                        kw.put("dim", (long) (d - dimOffset));
                        if (!sliceParts[0].trim().isEmpty()) {
                            kw.put("start", evalExpr(sliceParts[0], env, selfMod, depth));
                        }
                        if (sliceParts.length > 1 && !sliceParts[1].trim().isEmpty()) {
                            kw.put("end", evalExpr(sliceParts[1], env, selfMod, depth));
                        }
                        if (sliceParts.length > 2 && !sliceParts[2].trim().isEmpty()) {
                            kw.put("step", evalExpr(sliceParts[2], env, selfMod, depth));
                        }
                        current = emitOp("aten::slice", Collections.singletonList(current), kw, 1);
                    } else {
                        Object idx = evalExpr(part, env, selfMod, depth);
                        Map<String, Object> kw = new LinkedHashMap<>();
                        kw.put("dim", (long) (d - dimOffset));
                        kw.put("index", idx);
                        current = emitOp("aten::select", Collections.singletonList(current), kw, 1);
                        dimOffset++;
                    }
                }
                return current;
            }
            Object idx = evalExpr(indexStr, env, selfMod, depth);
            Map<String, Object> kw = new LinkedHashMap<>();
            kw.put("dim", 0L);
            kw.put("index", idx);
            return emitOp("aten::select", Collections.singletonList(target), kw, 1);
        }
        return NONE_SENTINEL;
    }

    private Object emitTensorMethod(ValueRef tensor, String method, List<Object> posArgs,
                                    Map<String, Object> kwArgs, int expectedOutputs) {
        if ("contiguous".equals(method) || "detach".equals(method) || "clone".equals(method)) {
            return tensor;
        }
        if ("size".equals(method)) {
            List<Object> all = new ArrayList<>();
            all.add(tensor);
            all.addAll(posArgs);
            return emitOp("aten::size", all, kwArgs, 1);
        }
        if ("view".equals(method) || "reshape".equals(method)) {
            Map<String, Object> attrs = new LinkedHashMap<>(kwArgs);
            if (posArgs.size() == 1 && posArgs.get(0) instanceof List) {
                attrs.put("shape", posArgs.get(0));
            } else {
                attrs.put("shape", new ArrayList<>(posArgs));
            }
            return emitOp("aten::" + method, Collections.singletonList(tensor), attrs, 1);
        }
        if ("permute".equals(method)) {
            Map<String, Object> attrs = new LinkedHashMap<>(kwArgs);
            if (posArgs.size() == 1 && posArgs.get(0) instanceof List) {
                attrs.put("dims", posArgs.get(0));
            } else {
                attrs.put("dims", new ArrayList<>(posArgs));
            }
            return emitOp("aten::permute", Collections.singletonList(tensor), attrs, 1);
        }
        if ("transpose".equals(method) && posArgs.size() >= 2) {
            Map<String, Object> attrs = new LinkedHashMap<>(kwArgs);
            attrs.put("dim0", posArgs.get(0));
            attrs.put("dim1", posArgs.get(1));
            return emitOp("aten::transpose", Collections.singletonList(tensor), attrs, 1);
        }
        List<Object> all = new ArrayList<>();
        all.add(tensor);
        all.addAll(posArgs);
        return emitOp("aten::" + method, all, kwArgs, expectedOutputs);
    }

    private Object emitOp(String opType, List<Object> posArgs, Map<String, Object> kwArgs, int expectedOutputs) {
        String baseName = "node_" + (nodeCounter++);
        List<String> inputNames = new ArrayList<>();
        Map<String, Object> attributes = new LinkedHashMap<>();

        // Populate schema-aware attributes for common PyTorch ATen signatures
        mapPositionalSchema(opType, posArgs, kwArgs, inputNames, attributes);

        // Copy remaining keyword arguments (converting NONE_SENTINEL to null)
        for (Map.Entry<String, Object> e : kwArgs.entrySet()) {
            if (!attributes.containsKey(e.getKey())) {
                Object val = unwrapLiteral(e.getValue());
                if (val instanceof ValueRef) {
                    inputNames.add(((ValueRef) val).name);
                } else {
                    attributes.put(e.getKey(), val);
                }
            }
        }

        List<String> outputNames = new ArrayList<>();
        int numOuts = Math.max(1, expectedOutputs);
        for (int i = 0; i < numOuts; i++) {
            String outName = numOuts == 1 ? baseName + "_out" : baseName + "_out_" + i;
            outputNames.add(outName);
            TorchScriptValue outVal = TorchScriptValue.builder()
                    .name(outName)
                    .producerNode(baseName)
                    .producerOutputIndex(i)
                    .build();
            emittedValues.put(outName, outVal);
        }

        TorchScriptNode node = TorchScriptNode.builder()
                .name(baseName)
                .opType(opType)
                .inputNames(inputNames)
                .outputNames(outputNames)
                .attributes(attributes)
                .build();
        emittedNodes.add(node);

        if (numOuts == 1) {
            return new ValueRef(outputNames.get(0));
        }
        List<Object> tupleOuts = new ArrayList<>(numOuts);
        for (String out : outputNames) {
            tupleOuts.add(new ValueRef(out));
        }
        return new TupleVal(tupleOuts);
    }

    private void mapPositionalSchema(String opType, List<Object> posArgs, Map<String, Object> kwArgs,
                                     List<String> inputNames, Map<String, Object> attrs) {
        switch (opType) {
            case "aten::_convolution":
                // _convolution(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups, ...)
                addTensorArg(posArgs, 0, inputNames);
                addTensorArg(posArgs, 1, inputNames);
                addOptionalTensorArg(posArgs, 2, inputNames, attrs, "has_bias");
                putAttr(posArgs, 3, attrs, "stride");
                putAttr(posArgs, 4, attrs, "padding");
                putAttr(posArgs, 5, attrs, "dilation");
                putAttr(posArgs, 6, attrs, "transposed");
                putAttr(posArgs, 7, attrs, "output_padding");
                putAttr(posArgs, 8, attrs, "groups");
                return;

            case "aten::conv2d":
            case "aten::conv1d":
            case "aten::conv3d":
                // convNd(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)
                addTensorArg(posArgs, 0, inputNames);
                addTensorArg(posArgs, 1, inputNames);
                addOptionalTensorArg(posArgs, 2, inputNames, attrs, "has_bias");
                putAttr(posArgs, 3, attrs, "stride");
                putAttr(posArgs, 4, attrs, "padding");
                putAttr(posArgs, 5, attrs, "dilation");
                putAttr(posArgs, 6, attrs, "groups");
                return;

            case "aten::conv_transpose2d":
                // conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)
                addTensorArg(posArgs, 0, inputNames);
                addTensorArg(posArgs, 1, inputNames);
                addOptionalTensorArg(posArgs, 2, inputNames, attrs, "has_bias");
                putAttr(posArgs, 3, attrs, "stride");
                putAttr(posArgs, 4, attrs, "padding");
                putAttr(posArgs, 5, attrs, "output_padding");
                putAttr(posArgs, 6, attrs, "groups");
                putAttr(posArgs, 7, attrs, "dilation");
                return;

            case "aten::batch_norm":
                // batch_norm(input, weight, bias, running_mean, running_var, training, momentum, eps, cudnn_enabled)
                addTensorArg(posArgs, 0, inputNames);
                addSlotTensorArg(posArgs, 1, inputNames); // weight/gamma (may be null)
                addSlotTensorArg(posArgs, 2, inputNames); // bias/beta (may be null)
                addSlotTensorArg(posArgs, 3, inputNames); // running_mean
                addSlotTensorArg(posArgs, 4, inputNames); // running_var
                putAttr(posArgs, 5, attrs, "training");
                putAttr(posArgs, 6, attrs, "momentum");
                putAttr(posArgs, 7, attrs, "eps");
                return;

            case "aten::layer_norm":
                // layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True)
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "normalized_shape");
                addSlotTensorArg(posArgs, 2, inputNames);
                addSlotTensorArg(posArgs, 3, inputNames);
                putAttr(posArgs, 4, attrs, "eps");
                return;

            case "aten::group_norm":
                // group_norm(input, num_groups, weight=None, bias=None, eps=1e-5, cudnn_enabled=True)
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "num_groups");
                addSlotTensorArg(posArgs, 2, inputNames);
                addSlotTensorArg(posArgs, 3, inputNames);
                putAttr(posArgs, 4, attrs, "eps");
                return;

            case "aten::instance_norm":
                // instance_norm(input, weight, bias, running_mean, running_var, use_input_stats, momentum, eps, cudnn_enabled)
                addTensorArg(posArgs, 0, inputNames);
                addSlotTensorArg(posArgs, 1, inputNames);
                addSlotTensorArg(posArgs, 2, inputNames);
                putAttr(posArgs, 7, attrs, "eps");
                return;

            case "aten::max_pool2d":
            case "aten::avg_pool2d":
                // pool2d(input, kernel_size, stride=[], padding=0, dilation/ceil_mode...)
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "kernel_size");
                putAttr(posArgs, 2, attrs, "stride");
                putAttr(posArgs, 3, attrs, "padding");
                if ("aten::max_pool2d".equals(opType)) {
                    putAttr(posArgs, 4, attrs, "dilation");
                    putAttr(posArgs, 5, attrs, "ceil_mode");
                } else {
                    putAttr(posArgs, 4, attrs, "ceil_mode");
                    putAttr(posArgs, 5, attrs, "count_include_pad");
                }
                return;

            case "aten::adaptive_avg_pool2d":
            case "aten::adaptive_max_pool2d":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "output_size");
                return;

            case "aten::linear":
                // linear(input, weight, bias=None)
                addTensorArg(posArgs, 0, inputNames);
                addTensorArg(posArgs, 1, inputNames);
                addOptionalTensorArg(posArgs, 2, inputNames, attrs, "has_bias");
                return;

            case "aten::addmm":
                // addmm(bias, input, mat2, beta=1, alpha=1)
                addTensorArg(posArgs, 0, inputNames);
                addTensorArg(posArgs, 1, inputNames);
                addTensorArg(posArgs, 2, inputNames);
                putAttr(posArgs, 3, attrs, "beta");
                putAttr(posArgs, 4, attrs, "alpha");
                return;

            case "aten::cat":
                // cat([t0, t1, ...], dim=0)
                if (!posArgs.isEmpty() && posArgs.get(0) instanceof List) {
                    for (Object item : (List<?>) posArgs.get(0)) {
                        if (item instanceof ValueRef) {
                            inputNames.add(((ValueRef) item).name);
                        }
                    }
                } else if (!posArgs.isEmpty() && posArgs.get(0) instanceof TupleVal) {
                    for (Object item : ((TupleVal) posArgs.get(0)).elements) {
                        if (item instanceof ValueRef) {
                            inputNames.add(((ValueRef) item).name);
                        }
                    }
                }
                putAttr(posArgs, 1, attrs, "dim");
                return;

            case "aten::stack":
                if (!posArgs.isEmpty() && posArgs.get(0) instanceof List) {
                    for (Object item : (List<?>) posArgs.get(0)) {
                        if (item instanceof ValueRef) {
                            inputNames.add(((ValueRef) item).name);
                        }
                    }
                } else if (!posArgs.isEmpty() && posArgs.get(0) instanceof TupleVal) {
                    for (Object item : ((TupleVal) posArgs.get(0)).elements) {
                        if (item instanceof ValueRef) {
                            inputNames.add(((ValueRef) item).name);
                        }
                    }
                }
                putAttr(posArgs, 1, attrs, "dim");
                return;

            case "aten::fft_rfft2":
            case "aten::fft_irfft2":
            case "aten::fft_fft2":
            case "aten::fft_ifft2":
            case "aten::fft_rfftn":
            case "aten::fft_irfftn":
                // (input, s=None, dim=(-2, -1), norm=None)
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "s");
                putAttr(posArgs, 2, attrs, "dim");
                putAttr(posArgs, 3, attrs, "norm");
                return;

            case "aten::fft_rfft":
            case "aten::fft_irfft":
            case "aten::fft_fft":
            case "aten::fft_ifft":
                // (input, n=None, dim=-1, norm=None)
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "n");
                putAttr(posArgs, 2, attrs, "dim");
                putAttr(posArgs, 3, attrs, "norm");
                return;

            case "aten::complex":
                addTensorArg(posArgs, 0, inputNames);
                addTensorArg(posArgs, 1, inputNames);
                return;

            case "aten::view_as_real":
            case "aten::view_as_complex":
            case "aten::real":
            case "aten::imag":
                addTensorArg(posArgs, 0, inputNames);
                return;

            case "aten::rms_norm":
                // rms_norm(input, normalized_shape, weight=None, eps=None)
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "normalized_shape");
                addSlotTensorArg(posArgs, 2, inputNames);
                putAttr(posArgs, 3, attrs, "eps");
                return;

            case "aten::scaled_dot_product_attention":
                // (query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None)
                addTensorArg(posArgs, 0, inputNames);
                addTensorArg(posArgs, 1, inputNames);
                addTensorArg(posArgs, 2, inputNames);
                addSlotTensorArg(posArgs, 3, inputNames);
                putAttr(posArgs, 4, attrs, "dropout_p");
                putAttr(posArgs, 5, attrs, "is_causal");
                putAttr(posArgs, 6, attrs, "scale");
                return;

            case "aten::pixel_shuffle":
            case "aten::pixel_unshuffle":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "upscale_factor");
                return;

            case "aten::embedding":
                addTensorArg(posArgs, 0, inputNames);
                addTensorArg(posArgs, 1, inputNames);
                return;

            case "aten::interpolate":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "size");
                putAttr(posArgs, 2, attrs, "scale_factor");
                putAttr(posArgs, 3, attrs, "mode");
                putAttr(posArgs, 4, attrs, "align_corners");
                return;

            case "aten::flip":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "dims");
                return;

            case "aten::repeat":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "repeats");
                return;

            case "aten::narrow":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "dim");
                putAttr(posArgs, 2, attrs, "start");
                putAttr(posArgs, 3, attrs, "length");
                return;

            case "aten::index_select":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "dim");
                addTensorArg(posArgs, 2, inputNames);
                return;

            case "aten::masked_fill":
            case "aten::masked_fill_":
                addTensorArg(posArgs, 0, inputNames);
                addTensorArg(posArgs, 1, inputNames);
                putAttr(posArgs, 2, attrs, "value");
                return;

            case "aten::argmax":
            case "aten::argmin":
            case "aten::prod":
            case "aten::var":
            case "aten::std":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "dim");
                putAttr(posArgs, 2, attrs, "keepdim");
                return;

            case "aten::baddbmm":
                addTensorArg(posArgs, 0, inputNames);
                addTensorArg(posArgs, 1, inputNames);
                addTensorArg(posArgs, 2, inputNames);
                putAttr(posArgs, 3, attrs, "beta");
                putAttr(posArgs, 4, attrs, "alpha");
                return;

            case "aten::flatten":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "start_dim");
                putAttr(posArgs, 2, attrs, "end_dim");
                return;

            case "aten::view":
            case "aten::reshape":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "shape");
                return;

            case "aten::permute":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "dims");
                return;

            case "aten::transpose":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "dim0");
                putAttr(posArgs, 2, attrs, "dim1");
                return;

            case "aten::squeeze":
            case "aten::unsqueeze":
            case "aten::softmax":
            case "aten::log_softmax":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "dim");
                return;

            case "aten::mean":
            case "aten::sum":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "dim");
                putAttr(posArgs, 2, attrs, "keepdim");
                return;

            case "aten::leaky_relu":
            case "aten::leaky_relu_":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "negative_slope");
                return;

            case "aten::elu":
            case "aten::elu_":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "alpha");
                return;

            case "aten::dropout":
            case "aten::dropout_":
            case "aten::feature_dropout":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "p");
                putAttr(posArgs, 2, attrs, "training");
                return;

            case "aten::clamp":
            case "aten::clamp_":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "min");
                putAttr(posArgs, 2, attrs, "max");
                return;

            case "aten::pad":
            case "aten::constant_pad_nd":
            case "aten::reflection_pad2d":
            case "aten::replication_pad2d":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "pad");
                putAttr(posArgs, 2, attrs, "mode");
                putAttr(posArgs, 3, attrs, "value");
                return;

            case "aten::upsample_nearest2d":
            case "aten::upsample_bilinear2d":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "output_size");
                if ("aten::upsample_bilinear2d".equals(opType)) {
                    putAttr(posArgs, 2, attrs, "align_corners");
                    putAttr(posArgs, 3, attrs, "scale_factors");
                } else {
                    putAttr(posArgs, 2, attrs, "scale_factors");
                }
                return;

            case "aten::chunk":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "chunks");
                putAttr(posArgs, 2, attrs, "dim");
                return;

            case "aten::split":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "split_size");
                putAttr(posArgs, 2, attrs, "dim");
                return;

            case "aten::slice":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "dim");
                putAttr(posArgs, 2, attrs, "start");
                putAttr(posArgs, 3, attrs, "end");
                putAttr(posArgs, 4, attrs, "step");
                return;

            case "aten::select":
                addTensorArg(posArgs, 0, inputNames);
                putAttr(posArgs, 1, attrs, "dim");
                putAttr(posArgs, 2, attrs, "index");
                return;

            default:
                // Generic positional handling: ValueRefs go to inputNames, literals go to arg_i
                for (int i = 0; i < posArgs.size(); i++) {
                    Object arg = posArgs.get(i);
                    if (arg instanceof ValueRef) {
                        inputNames.add(((ValueRef) arg).name);
                    } else if (arg != NONE_SENTINEL) {
                        attrs.put("arg_" + i, unwrapLiteral(arg));
                    }
                }
                break;
        }
    }

    private void addTensorArg(List<Object> args, int idx, List<String> inputNames) {
        if (idx < args.size() && args.get(idx) instanceof ValueRef) {
            inputNames.add(((ValueRef) args.get(idx)).name);
        }
    }

    private void addSlotTensorArg(List<Object> args, int idx, List<String> inputNames) {
        if (idx < args.size() && args.get(idx) instanceof ValueRef) {
            inputNames.add(((ValueRef) args.get(idx)).name);
        } else {
            inputNames.add(null);
        }
    }

    private void addOptionalTensorArg(List<Object> args, int idx, List<String> inputNames,
                                      Map<String, Object> attrs, String flagName) {
        if (idx < args.size() && args.get(idx) instanceof ValueRef) {
            inputNames.add(((ValueRef) args.get(idx)).name);
            attrs.put(flagName, Boolean.TRUE);
        } else {
            attrs.put(flagName, Boolean.FALSE);
        }
    }

    private void putAttr(List<Object> args, int idx, Map<String, Object> attrs, String key) {
        if (idx < args.size()) {
            Object v = unwrapLiteral(args.get(idx));
            if (v != null) {
                attrs.put(key, v);
            }
        }
    }

    private Object unwrapLiteral(Object v) {
        if (v == NONE_SENTINEL || v == null) {
            return null;
        }
        if (v instanceof TupleVal) {
            List<Object> list = new ArrayList<>();
            for (Object e : ((TupleVal) v).elements) {
                list.add(unwrapLiteral(e));
            }
            return list;
        }
        if (v instanceof List) {
            List<Object> list = new ArrayList<>();
            for (Object e : (List<?>) v) {
                list.add(unwrapLiteral(e));
            }
            return list;
        }
        return v;
    }

    private String normalizeOpName(String callee) {
        if (callee.startsWith("torch.nn.functional.")) {
            return "aten::" + callee.substring("torch.nn.functional.".length());
        }
        if (callee.startsWith("torch.fft.")) {
            return "aten::fft_" + callee.substring("torch.fft.".length());
        }
        if (callee.startsWith("torch.")) {
            return "aten::" + callee.substring("torch.".length());
        }
        if (callee.startsWith("ops.aten.")) {
            return "aten::" + callee.substring("ops.aten.".length());
        }
        if (callee.startsWith("ops.prim.")) {
            return "prim::" + callee.substring("ops.prim.".length());
        }
        return null;
    }

    // ==================== Binary Expressions & Helpers ====================

    private static final Object NOT_A_BINARY = new Object();

    private Object tryEvalBinary(String expr, Map<String, Object> env, ModuleRef selfMod, int depth) {
        // Check lowest-precedence boolean / comparison / arithmetic operators outside brackets
        String[][] opGroups = {
                {" or "},
                {" and "},
                {" is not ", " is ", "==", "!=", "<=", ">=", "<", ">"},
                {"+", "-"},
                {"*", "//", "/"}
        };

        for (String[] ops : opGroups) {
            int pos = -1;
            String matched = null;
            for (String op : ops) {
                int idx = findRightmostTopLevelOperator(expr, op);
                if (idx > pos) {
                    pos = idx;
                    matched = op;
                }
            }
            if (pos > 0 && matched != null) {
                String leftStr = expr.substring(0, pos).trim();
                String rightStr = expr.substring(pos + matched.length()).trim();
                if (leftStr.isEmpty() || rightStr.isEmpty()) {
                    continue;
                }
                Object lhs = evalExpr(leftStr, env, selfMod, depth);
                Object rhs = evalExpr(rightStr, env, selfMod, depth);
                return applyBinaryOp(matched.trim(), lhs, rhs);
            }
        }
        return NOT_A_BINARY;
    }

    private Object applyBinaryOp(String op, Object lhs, Object rhs) {
        switch (op) {
            case "is":
                return isSameObject(lhs, rhs);
            case "is not":
                return !isSameObject(lhs, rhs);
            case "and": {
                Boolean a = toStaticBoolean(lhs);
                Boolean b = toStaticBoolean(rhs);
                if (a != null && b != null) return a && b;
                return NONE_SENTINEL;
            }
            case "or": {
                Boolean a = toStaticBoolean(lhs);
                Boolean b = toStaticBoolean(rhs);
                if (a != null && b != null) return a || b;
                return NONE_SENTINEL;
            }
            case "==":
                return isSameObject(lhs, rhs);
            case "!=":
                return !isSameObject(lhs, rhs);
            case "+":
                if (lhs instanceof Number && rhs instanceof Number) {
                    return addNumbers((Number) lhs, (Number) rhs);
                }
                return emitBinaryTensorOp("aten::add", lhs, rhs);
            case "-":
                if (lhs instanceof Number && rhs instanceof Number) {
                    return subNumbers((Number) lhs, (Number) rhs);
                }
                return emitBinaryTensorOp("aten::sub", lhs, rhs);
            case "*":
                if (lhs instanceof Number && rhs instanceof Number) {
                    return mulNumbers((Number) lhs, (Number) rhs);
                }
                return emitBinaryTensorOp("aten::mul", lhs, rhs);
            case "/":
                if (lhs instanceof Number && rhs instanceof Number) {
                    return ((Number) lhs).doubleValue() / ((Number) rhs).doubleValue();
                }
                return emitBinaryTensorOp("aten::div", lhs, rhs);
            case "//":
                if (lhs instanceof Number && rhs instanceof Number) {
                    return Math.floorDiv(((Number) lhs).longValue(), ((Number) rhs).longValue());
                }
                return emitBinaryTensorOp("aten::div", lhs, rhs);
            default:
                if (lhs instanceof Number && rhs instanceof Number) {
                    double a = ((Number) lhs).doubleValue();
                    double b = ((Number) rhs).doubleValue();
                    if ("<".equals(op)) return a < b;
                    if ("<=".equals(op)) return a <= b;
                    if (">".equals(op)) return a > b;
                    if (">=".equals(op)) return a >= b;
                }
                return NONE_SENTINEL;
        }
    }

    private Object emitBinaryTensorOp(String opType, Object lhs, Object rhs) {
        List<Object> args = new ArrayList<>();
        args.add(lhs);
        args.add(rhs);
        return emitOp(opType, args, Collections.emptyMap(), 1);
    }

    private Number addNumbers(Number a, Number b) {
        if (a instanceof Double || b instanceof Double) {
            return a.doubleValue() + b.doubleValue();
        }
        return a.longValue() + b.longValue();
    }

    private Number subNumbers(Number a, Number b) {
        if (a instanceof Double || b instanceof Double) {
            return a.doubleValue() - b.doubleValue();
        }
        return a.longValue() - b.longValue();
    }

    private Number mulNumbers(Number a, Number b) {
        if (a instanceof Double || b instanceof Double) {
            return a.doubleValue() * b.doubleValue();
        }
        return a.longValue() * b.longValue();
    }

    private List<Object> evalRange(List<Object> args) {
        long start = 0;
        long stop = 0;
        long step = 1;
        if (args.size() == 1 && args.get(0) instanceof Number) {
            stop = ((Number) args.get(0)).longValue();
        } else if (args.size() >= 2 && args.get(0) instanceof Number && args.get(1) instanceof Number) {
            start = ((Number) args.get(0)).longValue();
            stop = ((Number) args.get(1)).longValue();
            if (args.size() >= 3 && args.get(2) instanceof Number) {
                step = ((Number) args.get(2)).longValue();
            }
        }
        List<Object> out = new ArrayList<>();
        if (step > 0) {
            for (long v = start; v < stop && out.size() < 1024; v += step) {
                out.add(v);
            }
        }
        return out;
    }

    private boolean isSameObject(Object a, Object b) {
        if (a == b) return true;
        if (a == NONE_SENTINEL || b == NONE_SENTINEL) return false;
        if (a instanceof Number && b instanceof Number) {
            return Double.compare(((Number) a).doubleValue(), ((Number) b).doubleValue()) == 0;
        }
        return a != null && a.equals(b);
    }

    private Boolean toStaticBoolean(Object v) {
        if (v instanceof Boolean) return (Boolean) v;
        if (v == NONE_SENTINEL || v == null) return Boolean.FALSE;
        if (v instanceof Number) return ((Number) v).doubleValue() != 0.0;
        return null;
    }

    private ClassDef resolveClass(String name) {
        if (name == null) {
            return null;
        }
        ClassDef cd = classesByQualifiedName.get(name);
        if (cd != null) {
            return cd;
        }
        int lastDot = name.lastIndexOf('.');
        if (lastDot >= 0 && lastDot < name.length() - 1) {
            return classesBySimpleName.get(name.substring(lastDot + 1));
        }
        return classesBySimpleName.get(name);
    }

    @SuppressWarnings("unchecked")
    private static Map<Object, Object> extractStateMap(Object obj) {
        if (obj instanceof PickleParser.ReduceResult) {
            return ((PickleParser.ReduceResult) obj).getStateAsMap();
        }
        if (obj instanceof Map) {
            return (Map<Object, Object>) obj;
        }
        return Collections.emptyMap();
    }

    // ==================== Low-Level Lexing Utilities ====================

    private List<String> parseAssignTargets(String lhs) {
        String s = lhs.trim();
        if (s.startsWith("(") && s.endsWith(")")) {
            s = s.substring(1, s.length() - 1).trim();
        }
        List<String> targets = new ArrayList<>();
        for (String part : splitTopLevel(s, ',')) {
            String t = part.trim();
            int colon = findTopLevelChar(t, ':');
            if (colon >= 0) {
                t = t.substring(0, colon).trim();
            }
            if (!t.isEmpty()) {
                targets.add(t);
            }
        }
        return targets;
    }

    private static int countLeadingSpaces(String line) {
        int count = 0;
        while (count < line.length() && (line.charAt(count) == ' ' || line.charAt(count) == '\t')) {
            count += line.charAt(count) == '\t' ? 4 : 1;
        }
        return count;
    }

    private static String stripLineComment(String line) {
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (c == '\\' && (inSingle || inDouble)) {
                i++;
                continue;
            }
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (c == '#' && !inSingle && !inDouble) {
                return line.substring(0, i);
            }
        }
        return line;
    }

    private static int netBracketDelta(String s) {
        int delta = 0;
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && (inSingle || inDouble)) {
                i++;
                continue;
            }
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (!inSingle && !inDouble) {
                if (c == '(' || c == '[' || c == '{') delta++;
                else if (c == ')' || c == ']' || c == '}') delta--;
            }
        }
        return delta;
    }

    private static List<String> splitTopLevel(String s, char sep) {
        List<String> parts = new ArrayList<>();
        int depth = 0;
        boolean inSingle = false;
        boolean inDouble = false;
        int start = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && (inSingle || inDouble)) {
                i++;
                continue;
            }
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (!inSingle && !inDouble) {
                if (c == '(' || c == '[' || c == '{') depth++;
                else if (c == ')' || c == ']' || c == '}') depth--;
                else if (c == sep && depth == 0) {
                    parts.add(s.substring(start, i));
                    start = i + 1;
                }
            }
        }
        parts.add(s.substring(start));
        return parts;
    }

    private static int findTopLevelChar(String s, char target) {
        int depth = 0;
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && (inSingle || inDouble)) {
                i++;
                continue;
            }
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (!inSingle && !inDouble) {
                if (c == '(' || c == '[' || c == '{') depth++;
                else if (c == ')' || c == ']' || c == '}') depth--;
                else if (c == target && depth == 0) return i;
            }
        }
        return -1;
    }

    private static int findAssignmentEquals(String s) {
        int depth = 0;
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && (inSingle || inDouble)) {
                i++;
                continue;
            }
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (!inSingle && !inDouble) {
                if (c == '(' || c == '[' || c == '{') depth++;
                else if (c == ')' || c == ']' || c == '}') depth--;
                else if (c == '=' && depth == 0) {
                    char prev = i > 0 ? s.charAt(i - 1) : 0;
                    char next = i + 1 < s.length() ? s.charAt(i + 1) : 0;
                    if (prev != '=' && prev != '!' && prev != '<' && prev != '>' && next != '=') {
                        return i;
                    }
                }
            }
        }
        return -1;
    }

    private static int findMatchingParen(String s, int openIdx) {
        int depth = 0;
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = openIdx; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && (inSingle || inDouble)) {
                i++;
                continue;
            }
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (!inSingle && !inDouble) {
                if (c == '(') depth++;
                else if (c == ')') {
                    depth--;
                    if (depth == 0) return i;
                }
            }
        }
        return -1;
    }

    private static int findMatchingBracket(String s, int openIdx) {
        int depth = 0;
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = openIdx; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && (inSingle || inDouble)) {
                i++;
                continue;
            }
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (!inSingle && !inDouble) {
                if (c == '[') depth++;
                else if (c == ']') {
                    depth--;
                    if (depth == 0) return i;
                }
            }
        }
        return -1;
    }

    private static int findCallOpenParen(String s) {
        int depth = 0;
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = s.length() - 1; i >= 0; i--) {
            char c = s.charAt(i);
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (!inSingle && !inDouble) {
                if (c == ')') depth++;
                else if (c == '(') {
                    depth--;
                    if (depth == 0) return i;
                }
            }
        }
        return -1;
    }

    private static int findSubscriptOpenBracket(String s) {
        int depth = 0;
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = s.length() - 1; i >= 0; i--) {
            char c = s.charAt(i);
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (!inSingle && !inDouble) {
                if (c == ']') depth++;
                else if (c == '[') {
                    depth--;
                    if (depth == 0) return i;
                }
            }
        }
        return -1;
    }

    private static int findLastTopLevelDot(String s) {
        int depth = 0;
        boolean inSingle = false;
        boolean inDouble = false;
        for (int i = s.length() - 1; i >= 0; i--) {
            char c = s.charAt(i);
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (!inSingle && !inDouble) {
                if (c == ')' || c == ']' || c == '}') depth++;
                else if (c == '(' || c == '[' || c == '{') depth--;
                else if (c == '.' && depth == 0) {
                    return i;
                }
            }
        }
        return -1;
    }

    private static int findRightmostTopLevelOperator(String s, String op) {
        int depth = 0;
        boolean inSingle = false;
        boolean inDouble = false;
        int opLen = op.length();
        for (int i = s.length() - opLen; i > 0; i--) {
            char c = s.charAt(i);
            if (c == '\'' && !inDouble) inSingle = !inSingle;
            else if (c == '"' && !inSingle) inDouble = !inDouble;
            else if (!inSingle && !inDouble) {
                if (c == ')' || c == ']' || c == '}') depth++;
                else if (c == '(' || c == '[' || c == '{') depth--;
                else if (depth == 0 && s.startsWith(op, i)) {
                    // Avoid matching scientific notation exponent like 1e-05 or 1e+05
                    if (("+".equals(op) || "-".equals(op)) && i >= 2) {
                        char prev = s.charAt(i - 1);
                        char prev2 = s.charAt(i - 2);
                        if ((prev == 'e' || prev == 'E') && (Character.isDigit(prev2) || prev2 == '.')) {
                            continue;
                        }
                    }
                    // Avoid matching single '/' inside '//'
                    if ("/".equals(op) && (s.charAt(i - 1) == '/' || (i + 1 < s.length() && s.charAt(i + 1) == '/'))) {
                        continue;
                    }
                    // Avoid matching '<' or '>' inside '<=' / '>=' / '->'
                    if (("<".equals(op) || ">".equals(op)) && i + 1 < s.length() && s.charAt(i + 1) == '=') {
                        continue;
                    }
                    return i;
                }
            }
        }
        return -1;
    }

    private static boolean isSimpleIdentifier(String s) {
        if (s.isEmpty() || (!Character.isLetter(s.charAt(0)) && s.charAt(0) != '_')) {
            return false;
        }
        for (int i = 1; i < s.length(); i++) {
            char c = s.charAt(i);
            if (!Character.isLetterOrDigit(c) && c != '_') {
                return false;
            }
        }
        return true;
    }

    private static Number tryParseNumber(String s) {
        try {
            if (s.matches("-?[0-9]+")) {
                return Long.parseLong(s);
            }
            if (s.matches("-?[0-9]*\\.[0-9]+([eE][+-]?[0-9]+)?|-?[0-9]+[eE][+-]?[0-9]+|-?[0-9]+\\.")) {
                return Double.parseDouble(s);
            }
        } catch (NumberFormatException ignored) {
            // Fall through
        }
        return null;
    }

    // ==================== Internal AST / Runtime Records ====================

    private static class LogicalLine {
        final int indent;
        final String text;

        LogicalLine(int indent, String text) {
            this.indent = indent;
            this.text = text;
        }
    }

    private static class ClassDef {
        final String simpleName;
        final String qualifiedName;
        final Map<String, String> fieldTypes = new LinkedHashMap<>();
        final Map<String, MethodDef> methods = new LinkedHashMap<>();

        ClassDef(String simpleName, String qualifiedName) {
            this.simpleName = simpleName;
            this.qualifiedName = qualifiedName;
        }
    }

    private static class MethodDef {
        final String name;
        final List<String> params;
        final Map<String, String> defaults;
        List<Stmt> body = Collections.emptyList();

        MethodDef(String name, List<String> params, Map<String, String> defaults) {
            this.name = name;
            this.params = params;
            this.defaults = defaults;
        }
    }

    private interface Stmt {}

    private static class AssignStmt implements Stmt {
        final String lhs;
        final String rhs;

        AssignStmt(String lhs, String rhs) {
            this.lhs = lhs;
            this.rhs = rhs;
        }
    }

    private static class ReturnStmt implements Stmt {
        final String expr;

        ReturnStmt(String expr) {
            this.expr = expr;
        }
    }

    private static class IfStmt implements Stmt {
        final String cond;
        final List<Stmt> thenBody;
        final List<Stmt> elseBody;

        IfStmt(String cond, List<Stmt> thenBody, List<Stmt> elseBody) {
            this.cond = cond;
            this.thenBody = thenBody;
            this.elseBody = elseBody;
        }
    }

    private static class ForStmt implements Stmt {
        final String varName;
        final String iterExpr;
        final List<Stmt> body;

        ForStmt(String varName, String iterExpr, List<Stmt> body) {
            this.varName = varName;
            this.iterExpr = iterExpr;
            this.body = body;
        }
    }

    private static class ExprStmt implements Stmt {
        final String expr;

        ExprStmt(String expr) {
            this.expr = expr;
        }
    }

    private static class ReturnSignal {
        final Object value;

        ReturnSignal(Object value) {
            this.value = value;
        }
    }

    private static class ValueRef {
        final String name;

        ValueRef(String name) {
            this.name = name;
        }
    }

    private static class ModuleRef {
        final String prefix;
        final String className;
        final Map<Object, Object> state;

        ModuleRef(String prefix, String className, Map<Object, Object> state) {
            this.prefix = prefix;
            this.className = className;
            this.state = state;
        }
    }

    private static class TupleVal {
        final List<Object> elements;

        TupleVal(List<Object> elements) {
            this.elements = elements;
        }
    }

    private static class SymbolRef {
        final String name;

        SymbolRef(String name) {
            this.name = name;
        }
    }
}
