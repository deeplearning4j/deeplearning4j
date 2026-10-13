"""Execute the production CPU slot-validation method against a minimal ownership fixture.
This checks lifecycle policy, not native allocator or model numerics.
Run from platform-tests: python3 -m unittest test_cpu_slot_materialization -v
"""
from pathlib import Path
import subprocess
import tempfile
import unittest


class CpuSlotMaterializationTest(unittest.TestCase):
    def test_owned_metadata_materializes_without_replacing_aliases(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / 'libnd4j/include/graph/cpu/NativeDynamicShapePlan_cuda_stubs.cpp').read_text()
        begin = source.index('bool NativeDynamicShapePlan::platformValidateReusableSlotBuffer(')
        end = source.index('void NativeDynamicShapePlan::platformSetLtEpilogue', begin)
        method = source[begin:end]
        fixture = r'''
#include <cassert>
#include <stdexcept>
#include <unordered_set>
struct DataBuffer {
    bool valid = true, closed = false, fail = false;
    int allocations = 0;
    void* payload = nullptr;
    bool isValid() { return valid; }
    bool isClosed() { return closed; }
    void* primary() { return payload; }
    void allocatePrimary() {
        if (fail) throw std::runtime_error("allocation failure");
        ++allocations; payload = this;
    }
};
struct NDArray {
    DataBuffer* db;
    bool empty = false, view = false;
    long start = 0;
    DataBuffer* dataBuffer() { return db; }
    bool isEmpty() { return empty; }
    bool isView() { return view; }
    long offset() { return start; }
};
struct NativeDynamicShapePlan {
    std::unordered_set<NDArray*> planOwnedArrays_;
    bool platformValidateReusableSlotBuffer(NDArray*);
};
''' + method + r'''
int main() {
    NativeDynamicShapePlan plan;
    DataBuffer owned;
    NDArray output{&owned};
    NDArray* alias = &output;
    auto* originalBuffer = output.dataBuffer();
    plan.planOwnedArrays_.insert(&output);
    assert(plan.platformValidateReusableSlotBuffer(&output));
    assert(alias == &output && alias->dataBuffer() == originalBuffer);
    assert(alias->dataBuffer()->primary() != nullptr && owned.allocations == 1);
    assert(plan.platformValidateReusableSlotBuffer(alias));
    assert(owned.allocations == 1);

    DataBuffer borrowed;
    NDArray input{&borrowed};
    assert(!plan.platformValidateReusableSlotBuffer(&input));
    assert(borrowed.allocations == 0);
    for (int mode = 0; mode < 4; ++mode) {
        DataBuffer buffer;
        NDArray invalid{&buffer};
        if (mode == 0) invalid.view = true;
        if (mode == 1) invalid.start = 2;
        if (mode == 2) buffer.closed = true;
        if (mode == 3) buffer.valid = false;
        plan.planOwnedArrays_.insert(&invalid);
        assert(!plan.platformValidateReusableSlotBuffer(&invalid));
        assert(buffer.allocations == 0);
        plan.planOwnedArrays_.erase(&invalid);
    }
    DataBuffer emptyBuffer;
    NDArray empty{&emptyBuffer, true};
    plan.planOwnedArrays_.insert(&empty);
    assert(plan.platformValidateReusableSlotBuffer(&empty));
    assert(emptyBuffer.allocations == 0);
    DataBuffer failing;
    failing.fail = true;
    NDArray failed{&failing};
    plan.planOwnedArrays_.insert(&failed);
    bool threw = false;
    try { plan.platformValidateReusableSlotBuffer(&failed); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw && failed.dataBuffer() == &failing && failing.primary() == nullptr);
}
'''
        with tempfile.TemporaryDirectory(prefix='cpu-slot-materialization-') as tmp:
            cpp = Path(tmp) / 'test.cpp'
            binary = Path(tmp) / 'test'
            cpp.write_text(fixture)
            compile_result = subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                                             str(cpp), '-o', str(binary)], capture_output=True,
                                            text=True, timeout=30)
            self.assertEqual(0, compile_result.returncode, compile_result.stdout + compile_result.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
