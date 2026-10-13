"""Host regression for Android importer ownership; never connects to a device.

Run from platform-tests: python3 -m unittest test_android_importer_ownership -v
Uses the Android build's cached Kotlin compiler to execute the production gate.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ANDROID = Path(__file__).resolve().parents[2] / 'kompile/kompile-chat-local/mobile/android'
SOURCE = ANDROID / 'app/src/main/java/ai/kompile/chat/local/android/model/SdxModelPreparationProcess.kt'


class ImporterOwnershipTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SOURCE.read_text()

    def test_client_holds_ownership_through_retirement(self):
        client = self.source.split('internal object SdxModelPreparationClient {', 1)[1]
        self.assertIn('fun retireForStorageMutation(context: Context) = lifecycle.withOwnership', client)
        self.assertIn('): PreparedModelInfo = lifecycle.withOwnership {\n        prepareExclusively(', client)
        self.assertIn('if (!requestRejected) retireImporter(connection, pid, processStartTimeTicks)', client)

    def test_rejection_preserves_busy_error_and_does_not_require_provider_finalization(self):
        self.assertIn('requestRejected = finalizedResponse.getBoolean(KEY_REQUEST_REJECTED, false)', self.source)
        self.assertIn('if (!requestRejected && !finalizedResponse.getBoolean(KEY_OPERATION_TERMINAL, false))', self.source)
        self.assertIn('decodeFailure(response, processName, pid)?.let { throw it }', self.source)
        self.assertIn(').apply { putBoolean(KEY_REQUEST_REJECTED, true) }', self.source)

    def test_disposable_worker_cannot_be_readmitted_after_reply(self):
        service = self.source.split('class SdxModelPreparationService : Service()', 1)[1]
        self.assertIn('activePreparation.compareAndSet(false, true)', service)
        self.assertNotIn('activePreparation.set(false)', service)
        self.assertNotIn('context.stopService(', self.source)
        self.assertIn('context.unbindService(this)', self.source)

    def test_apk_verifier_checks_binding_factory_and_nonowning_teardown(self):
        verifier = (ANDROID / 'tools/verify-offline-apk.sh').read_text()
        block = verifier.split('MODEL_PREPARATION_BINDING_CODE=', 1)[1].split(
            'for forbidden_path', 1)[0]
        self.assertIn('SdxModelPreparationConnection$Companion', block)
        self.assertIn("for contract in 'bindService' 'SdxModelPreparationService'", block)
        self.assertIn('<<<"$MODEL_PREPARATION_BINDING_CODE"', block)
        self.assertIn("'unbindService'", block)
        self.assertIn("! grep -Fq 'stopService('", block)

    def test_production_gate_concurrent_rejection_failure_and_reuse(self):
        gate = self.source.split('internal class SdxImporterLifecycle {', 1)[1].split(
            '\ninternal object SdxModelPreparationClient', 1)[0]
        gate = 'internal class SdxImporterLifecycle {' + gate
        cache = Path.home() / '.gradle/caches/modules-2/files-2.1'
        specs = [('org.jetbrains.kotlin', 'kotlin-compiler-embeddable', '2.0.21'),
                 ('org.jetbrains.kotlin', 'kotlin-stdlib', '2.0.21'),
                 ('org.jetbrains.kotlin', 'kotlin-script-runtime', '2.0.21'),
                 ('org.jetbrains.kotlin', 'kotlin-reflect', '1.9.23'),
                 ('org.jetbrains.intellij.deps', 'trove4j', '*'),
                 ('org.jetbrains.kotlinx', 'kotlinx-coroutines-core-jvm', '*'),
                 ('org.jetbrains', 'annotations', '*')]
        jars = []
        for group, artifact, version in specs:
            matches = sorted((cache / group / artifact).glob(version + '/*/*.jar'))
            self.assertTrue(matches, f'Missing cached compiler dependency: {artifact}')
            jars.append(str(matches[-1]))
        cp = os.pathsep.join(jars)
        harness = '''
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
class ChatException(message: String) : RuntimeException(message)
''' + gate + '''
fun main() {
    val gate = SdxImporterLifecycle()
    val entered = CountDownLatch(1)
    val release = CountDownLatch(1)
    val failure = AtomicReference<Throwable?>()
    val owner = Thread {
        try { gate.withOwnership { entered.countDown(); check(release.await(5, TimeUnit.SECONDS)) } }
        catch (t: Throwable) { failure.set(t) }
    }
    owner.start()
    check(entered.await(5, TimeUnit.SECONDS))
    try {
        repeat(20) {
            var called = false
            try { gate.withOwnership { called = true }; error("accepted competing owner") }
            catch (e: ChatException) { check(e.message!!.contains("already in progress")) }
            check(!called)
        }
    } finally { release.countDown(); owner.join(5000) }
    check(!owner.isAlive); check(failure.get() == null)
    check(gate.withOwnership { 42 } == 42)
    try { gate.withOwnership<Unit> { throw IllegalArgumentException("owner failure") } }
    catch (e: IllegalArgumentException) { check(e.message == "owner failure") }
    check(gate.withOwnership { 43 } == 43)
    gate.withOwnership {
        try { gate.withOwnership { error("reentrant admission") }; error("accepted reentry") }
        catch (_: ChatException) { }
    }
    println("OWNERSHIP_PASS")
}
'''
        with tempfile.TemporaryDirectory(prefix='android-importer-ownership-') as temp:
            root = Path(temp)
            source = root / 'Ownership.kt'
            source.write_text(harness)
            output = root / 'classes'
            result = subprocess.run(['java', '-cp', cp, 'org.jetbrains.kotlin.cli.jvm.K2JVMCompiler',
                                     '-no-stdlib', '-no-reflect', '-classpath', cp,
                                     '-d', str(output), str(source)], capture_output=True, text=True, timeout=90)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            result = subprocess.run(['java', '-cp', str(output) + os.pathsep + cp, 'OwnershipKt'],
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertIn('OWNERSHIP_PASS', result.stdout)


if __name__ == '__main__':
    unittest.main()
