/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.jtpu;

import org.bytedeco.javacpp.BytePointer;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.config.MemoryConfig;
import org.nd4j.linalg.jtpu.bindings.Nd4jTpu;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.reflect.InvocationHandler;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** Binding-neutral Environment facade over the generated TPU JavaCPP runtime. */
public final class TpuEnvironment {

    private static final String NATIVE_ENVIRONMENT_CLASS =
            "org.nd4j.linalg.jtpu.bindings.Nd4jTpu$Environment";

    private TpuEnvironment() {
    }

    private static final class Holder {
        private static final Environment INSTANCE = createEnvironment();
    }

    public static Environment getInstance() {
        return Holder.INSTANCE;
    }

    private static Environment createEnvironment() {
        try {
            Class<?> nativeClass = Class.forName(
                    NATIVE_ENVIRONMENT_CLASS, true, TpuEnvironment.class.getClassLoader());
            Object nativeEnvironment = nativeClass.getMethod("getInstance").invoke(null);
            InvocationHandler handler = new NativeEnvironmentHandler(nativeEnvironment);
            return (Environment) Proxy.newProxyInstance(
                    TpuEnvironment.class.getClassLoader(),
                    new Class<?>[]{Environment.class}, handler);
        } catch (ReflectiveOperationException failure) {
            throw new IllegalStateException(
                    "Unable to initialize the generated TPU native Environment binding", failure);
        }
    }

    private static final class NativeEnvironmentHandler implements InvocationHandler {
        /**
         * Java Environment method to {@code {subsystem accessor, native method}} for settings that
         * sd::Environment exposes only through dsp() / triton() / pjrt() / deviceProfile(), or under another name.
         * A route whose native method is absent from the generated binding falls back to
         * the interface default, exactly like an unmatched flat name.
         */
        private static final Map<String, String[]> SUBSYSTEM_ROUTES = buildSubsystemRoutes();

        private static Map<String, String[]> buildSubsystemRoutes() {
            Map<String, String[]> routes = new HashMap<>();
            // sd::config::DspConfig (no flat Environment forwarder)
            routes.put("dspCaptureHostWorkspaceMb", new String[]{"dsp", "captureHostWorkspaceMb"});
            routes.put("setDspCaptureHostWorkspaceMb", new String[]{"dsp", "setCaptureHostWorkspaceMb"});
            routes.put("dspCaptureWorkspaceMb", new String[]{"dsp", "captureWorkspaceMb"});
            routes.put("setDspCaptureWorkspaceMb", new String[]{"dsp", "setCaptureWorkspaceMb"});
            routes.put("dspReplayCacheDir", new String[]{"dsp", "replayCacheDir"});
            routes.put("setDspReplayCacheDir", new String[]{"dsp", "setReplayCacheDir"});
            routes.put("dspReplayCacheEnabled", new String[]{"dsp", "replayCacheEnabled"});
            routes.put("setDspReplayCacheEnabled", new String[]{"dsp", "setReplayCacheEnabled"});
            routes.put("dspTraceSlot", new String[]{"dsp", "traceSlot"});
            routes.put("setDspTraceSlot", new String[]{"dsp", "setTraceSlot"});
            routes.put("mtpMultiRowCommit", new String[]{"dsp", "mtpMultiRowCommit"});
            routes.put("setMtpMultiRowCommit", new String[]{"dsp", "setMtpMultiRowCommit"});
            // sd::config::TritonConfig module residency (backend-neutral LRU budget/counters)
            routes.put("tritonModuleResidencyBudgetBytes", new String[]{"triton", "moduleResidencyBudgetBytes"});
            routes.put("setTritonModuleResidencyBudgetBytes", new String[]{"triton", "setModuleResidencyBudgetBytes"});
            routes.put("tritonModuleResidencyWarnBytes", new String[]{"triton", "moduleResidencyWarnBytes"});
            routes.put("setTritonModuleResidencyWarnBytes", new String[]{"triton", "setModuleResidencyWarnBytes"});
            routes.put("tritonModuleResidencyWarnFireCount", new String[]{"triton", "moduleResidencyWarnFireCount"});
            routes.put("clearTritonModuleResidencyWarnFireCount", new String[]{"triton", "clearModuleResidencyWarnFireCount"});
            routes.put("moduleResidencyEvictionCount", new String[]{"triton", "moduleEvictionCount"});
            routes.put("moduleResidencyEvictedBytes", new String[]{"triton", "moduleEvictedBytes"});
            routes.put("moduleResidencyReloadCount", new String[]{"triton", "moduleReloadCount"});
            routes.put("moduleResidencyPinnedOverBudgetCount", new String[]{"triton", "modulePinnedOverBudgetCount"});
            routes.put("clearModuleResidencyEvictionCounters", new String[]{"triton", "clearModuleEvictionCounters"});
            routes.put("tritonBatchPreloadModules", new String[]{"triton", "batchPreloadModules"});
            routes.put("setTritonBatchPreloadModules", new String[]{"triton", "setBatchPreloadModules"});
            // sd::config::PjrtConfig (no flat Environment forwarder): the PJRT CPU oracle target (ADR 0072)
            routes.put("pjrtCpuPlugin", new String[]{"pjrt", "cpuPlugin"});
            routes.put("setPjrtCpuPlugin", new String[]{"pjrt", "setCpuPlugin"});
            routes.put("pjrtTargetStatus", new String[]{"pjrt", "targetStatus"});
            // sd::config::DeviceProfileConfig (no flat Environment forwarder): the device-profile override (ADR 0189).
            // A binding that predates the config leaves both on the interface defaults, which throw.
            routes.put("deviceProfileOverride", new String[]{"deviceProfile", "overrideSpec"});
            routes.put("setDeviceProfileOverride", new String[]{"deviceProfile", "setOverrideSpec"});
            return Collections.unmodifiableMap(routes);
        }

        private final Object delegate;
        private final Map<String, Object> subsystems = new ConcurrentHashMap<>();
        private volatile boolean truncateLogStrings;
        private volatile boolean trackWorkspaceOpenClose;
        private volatile boolean funcTracePrintJavaOnly;
        private volatile boolean variableTracingEnabled;
        private volatile int workspaceEventsToKeep = -1;

        private NativeEnvironmentHandler(Object delegate) {
            this.delegate = delegate;
        }

        @Override
        public Object invoke(Object proxy, Method method, Object[] args) throws Throwable {
            String name = method.getName();
            if (method.getDeclaringClass() == Object.class) {
                switch (name) {
                    case "toString":
                        return "TpuEnvironment[" + delegate + "]";
                    case "hashCode":
                        return System.identityHashCode(proxy);
                    case "equals":
                        return proxy == args[0];
                    default:
                        throw new UnsupportedOperationException(name);
                }
            }

            switch (name) {
                case "isTruncateNDArrayLogStrings": return truncateLogStrings;
                case "setTruncateLogStrings": truncateLogStrings = (Boolean) args[0]; return null;
                case "numWorkspaceEventsToKeep": return workspaceEventsToKeep;
                case "isTrackWorkspaceOpenClose": return trackWorkspaceOpenClose;
                case "setTrackWorkspaceOpenClose": trackWorkspaceOpenClose = (Boolean) args[0]; return null;
                case "isFuncTracePrintJavaOnly": return funcTracePrintJavaOnly;
                case "setFuncTracePrintJavaOnly": funcTracePrintJavaOnly = (Boolean) args[0]; return null;
                case "isVariableTracingEnabled": return variableTracingEnabled;
                case "setVariableTracingEnabled": variableTracingEnabled = (Boolean) args[0]; return null;
                case "memory": return MemoryConfig.getInstance();
                // The TPU preset parses config.h, so the generated binding carries the
                // library's HAVE_MLIR; it is a compile-time constant that javac inlines,
                // so reading it does not initialize (load) the binding class.
                case "isMlirEnabled": return Nd4jTpu.HAVE_MLIR == 1;
                // The TPU artifact has no cuBLAS: the cuBLAS TF32 / capture-workspace fields
                // exist in its shared DspConfig but nothing on the TPU path reads them.
                // Answer explicitly rather than relying on the binding lacking a same-named
                // native method.
                case "isCublasTf32Supported": return false;
                case "isCublasCaptureWorkspaceSupported": return false;
                default:
                    break;
            }

            // Settings that have no flat sd::Environment forwarder live on a subsystem
            // (sd::config::DspConfig via dsp(), sd::config::TritonConfig via triton()),
            // often under a different name; route those explicitly.
            Object target = delegate;
            String nativeName;
            String[] route = SUBSYSTEM_ROUTES.get(name);
            if (route != null) {
                target = subsystem(route[0]);
                nativeName = route[1];
            } else {
                switch (name) {
                    case "setMaxSpecialMemory": nativeName = "setMaxSpecialyMemory"; break;
                    case "setFuncTraceForAllocate": nativeName = "setFuncTracePrintAllocate"; break;
                    case "setFuncTraceForDeallocate": nativeName = "setFuncTracePrintDeallocate"; break;
                    default: nativeName = name;
                }
            }
            if (args != null && args.length == 1 && args[0] == null
                    && method.getParameterTypes()[0] == String.class) {
                // std::string cannot be built from null; the native "unset" value is "".
                args = new Object[]{""};
            }
            Method nativeMethod = target == null ? null
                    : findNativeMethod(target.getClass(), nativeName, method.getParameterTypes());
            BytePointer convertedString = null;
            Object[] nativeArgs = args;
            if (nativeMethod == null && target != null && args != null && args.length == 1
                    && args[0] instanceof String) {
                nativeMethod = findNativeMethod(target.getClass(), nativeName, new Class<?>[]{BytePointer.class});
                if (nativeMethod != null) {
                    convertedString = new BytePointer((String) args[0]);
                    nativeArgs = new Object[]{convertedString};
                }
            }
            if (nativeMethod == null) {
                if (method.isDefault()) {
                    MethodHandles.Lookup lookup = MethodHandles.privateLookupIn(
                            method.getDeclaringClass(), MethodHandles.lookup());
                    MethodHandle handle = lookup.unreflectSpecial(
                            method, method.getDeclaringClass()).bindTo(proxy);
                    return handle.invokeWithArguments(args == null ? new Object[0] : args);
                }
                throw new UnsupportedOperationException(
                        "TPU native Environment does not implement " + method);
            }

            try {
                Object value = nativeMethod.invoke(target, nativeArgs);
                if (method.getReturnType() == String.class && value instanceof BytePointer) {
                    return ((BytePointer) value).getString();
                }
                if (method.getReturnType() == int.class && value instanceof Boolean) {
                    // setCudaDeviceLimit: native bool (true = applied) vs the Java
                    // 0 = success / -1 = rejected contract.
                    return ((Boolean) value) ? 0 : -1;
                }
                return value;
            } catch (InvocationTargetException failure) {
                throw failure.getCause();
            } finally {
                if (convertedString != null) {
                    convertedString.close();
                }
            }
        }

        /** Returns the native subsystem object (dsp(), triton()), or null if the binding lacks it. */
        private Object subsystem(String accessor) throws Throwable {
            Object cached = subsystems.get(accessor);
            if (cached != null) {
                return cached;
            }
            Method accessorMethod = findNativeMethod(delegate.getClass(), accessor, new Class<?>[0]);
            if (accessorMethod == null) {
                return null;
            }
            try {
                Object resolved = accessorMethod.invoke(delegate);
                if (resolved != null) {
                    subsystems.putIfAbsent(accessor, resolved);
                }
                return resolved;
            } catch (InvocationTargetException failure) {
                throw failure.getCause();
            }
        }

        private static Method findNativeMethod(Class<?> owner, String name, Class<?>[] parameterTypes) {
            try {
                return owner.getMethod(name, parameterTypes);
            } catch (NoSuchMethodException ignored) {
                for (Method candidate : owner.getMethods()) {
                    if (!candidate.getName().equals(name) ||
                            candidate.getParameterCount() != parameterTypes.length) {
                        continue;
                    }
                    Class<?>[] nativeParameters = candidate.getParameterTypes();
                    boolean compatible = true;
                    for (int i = 0; i < parameterTypes.length; ++i) {
                        if (!wrap(nativeParameters[i]).isAssignableFrom(wrap(parameterTypes[i]))) {
                            compatible = false;
                            break;
                        }
                    }
                    if (compatible) {
                        return candidate;
                    }
                }
                return null;
            }
        }

        private static Class<?> wrap(Class<?> type) {
            if (!type.isPrimitive()) return type;
            if (type == boolean.class) return Boolean.class;
            if (type == byte.class) return Byte.class;
            if (type == short.class) return Short.class;
            if (type == int.class) return Integer.class;
            if (type == long.class) return Long.class;
            if (type == float.class) return Float.class;
            if (type == double.class) return Double.class;
            if (type == char.class) return Character.class;
            return type;
        }
    }
}
