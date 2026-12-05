# Parent-owned JVM native-compiler crash attribution via the existing test.prefix.
# Prefix: gdb --batch --return-child-result -x /absolute/path/to/this/file --args
# Forward managed JVM traps unchanged. Capture compiler-library signals before
# forwarding those too; the inferior's final exit status remains authoritative.
set pagination off
set confirm off
set print thread-events off
set debuginfod enabled off
handle SIGPIPE nostop noprint pass
# GDB's noprint also enables nostop; print is required for actual interception.
handle SIGSEGV stop print pass

python
import gdb

compiler_libraries = ("libnvrtc", "libnvJitLink", "libLLVM", "libMLIR")
seen = set()
exit_status = None

def on_exit(event):
    global exit_status
    exit_status = getattr(event, "exit_code", None)

gdb.events.exited.connect(on_exit)
gdb.execute("run")
while gdb.selected_inferior().pid:
    thread = gdb.selected_thread()
    if thread is None or not thread.is_stopped():
        raise gdb.GdbError("Inferior did not stop synchronously; refusing an unattributed run")
    pc = int(gdb.parse_and_eval("$pc"))
    owner = gdb.solib_name(pc) or ""
    signal_number = int(gdb.parse_and_eval("$_siginfo.si_signo"))
    if signal_number == 11 and any(name in owner for name in compiler_libraries):
        identity = (owner, pc)
        if identity not in seen:
            seen.add(identity)
            gdb.write("\nNATIVE_COMPILER_SIGNAL signal=SIGSEGV pc=0x%x owner=%s\n" % (pc, owner))
            gdb.write("Signal observed before forwarding; final inferior status determines fatality.\n")
            gdb.execute("thread apply all bt 32")
            gdb.execute("info registers")
            gdb.execute("info proc mappings")
    if signal_number == 11:
        gdb.execute("signal SIGSEGV")
    else:
        gdb.execute("continue")

if exit_status is None:
    signal = gdb.parse_and_eval("$_exitsignal")
    if signal.type.code == gdb.TYPE_CODE_VOID:
        raise gdb.GdbError("Missing inferior exit status; refusing a success claim")
    exit_status = 128 + int(signal)
gdb.write("NATIVE_COMPILER_INFERIOR_STATUS=%d\n" % exit_status)
gdb.execute("quit %d" % exit_status)
end
