/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <execution/ExpertStreamStore.h>
#include <array/DataBuffer.h>
#include <array/NDArray.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/logger.h>
#include <ops/declarable/helpers/moe_routing.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <malloc.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

// Android Zygote installs a seccomp-bpf filter that kills app processes with SIGSYS
// on syscall(__NR_io_uring_setup, ...). Restrict raw io_uring to non-Android Linux
// so Android cleanly uses ParallelPreadPool + O_DIRECT (with buffered fallback).
#if defined(__linux__) && !defined(__ANDROID__)
#include <sys/syscall.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define SD_HAS_LINUX_IO_URING 1
#endif
#endif
#endif

#ifndef SD_HAS_LINUX_IO_URING
#define SD_HAS_LINUX_IO_URING 0
#endif

namespace sd {
namespace execution {

namespace {

constexpr size_t kDirectAlign = 4096;
constexpr size_t kSlotAlign = 256;
constexpr size_t kRingEntries = 64;
constexpr size_t kRingBufCount = 32;
constexpr size_t kRingBufPayload = 1024 * 1024;               // 1 MiB payload per registered buffer
constexpr size_t kRingBufStride = kRingBufPayload + 2 * kDirectAlign;  // room for front+tail 4 KiB alignment

inline size_t alignUp(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

#if defined(_WIN32)
inline std::wstring utf8ToWide(const std::string& s) {
    if (s.empty()) return std::wstring();
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) {
        needed = MultiByteToWideChar(CP_ACP, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
        if (needed <= 0) return std::wstring();
        std::wstring out(static_cast<size_t>(needed), L'\0');
        MultiByteToWideChar(CP_ACP, 0, s.data(), static_cast<int>(s.size()), &out[0], needed);
        return out;
    }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &out[0], needed);
    return out;
}
#endif

inline bool readTextFileLines(const std::string& path, std::vector<std::string>& linesOut) {
    linesOut.clear();
#if defined(_WIN32)
    std::wstring wpath = utf8ToWide(path);
    FILE* fp = _wfopen(wpath.c_str(), L"rb");
    if (fp == nullptr) return false;
    std::string content;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
        content.append(buf, n);
    }
    std::fclose(fp);
    std::istringstream iss(content);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        linesOut.push_back(std::move(line));
    }
    return true;
#else
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        linesOut.push_back(std::move(line));
    }
    return true;
#endif
}

inline std::vector<LongType> shapeVecOf(NDArray* arr) {
    std::vector<LongType> dims(static_cast<size_t>(arr->rankOf()));
    for (int d = 0; d < arr->rankOf(); ++d) {
        dims[static_cast<size_t>(d)] = arr->sizeAt(d);
    }
    return dims;
}

inline int64_t packExpertKey(int layerIdx, int expertIdx) {
    return (static_cast<int64_t>(static_cast<uint32_t>(layerIdx)) << 32)
           | static_cast<int64_t>(static_cast<uint32_t>(expertIdx));
}

inline int unpackLayer(int64_t key) {
    return static_cast<int>(static_cast<uint32_t>(static_cast<uint64_t>(key) >> 32));
}

inline int unpackExpert(int64_t key) {
    return static_cast<int>(static_cast<uint32_t>(key & 0xFFFFFFFFLL));
}

inline std::string basenameOf(const std::string& path) {
    auto pos = path.find_last_of("/\\");
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

inline void* allocAligned4K(size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t sz = alignUp(bytes, kDirectAlign);
#if defined(_WIN32)
    return _aligned_malloc(sz, kDirectAlign);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kDirectAlign, sz) != 0) return nullptr;
    return ptr;
#endif
}

inline void freeAligned4K(void* ptr) {
    if (ptr == nullptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// ---------------------------------------------------------------------------
// Default CPU ExpertDeviceBackend
// ---------------------------------------------------------------------------
class CpuExpertDeviceBackend final : public ExpertDeviceBackend {
public:
    bool isCuda() const override { return false; }
    bool isUnifiedMemory(int /*deviceId*/) const override { return true; }

    void* allocateDevice(size_t bytes, bool /*unified*/, int /*deviceId*/) override {
        return allocAligned4K(bytes);
    }
    void freeDevice(void* ptr, bool /*unified*/, int /*deviceId*/) override {
        freeAligned4K(ptr);
    }
    void* allocatePinnedHost(size_t bytes) override {
        return allocAligned4K(bytes);
    }
    void freePinnedHost(void* ptr) override {
        freeAligned4K(ptr);
    }
    bool copyH2DAsync(void* dstDevice, const void* srcHost, size_t bytes, int /*deviceId*/) override {
        if (bytes > 0 && dstDevice != srcHost) {
            std::memcpy(dstDevice, srcHost, bytes);
        }
        return true;
    }
    void recordH2DDone(int /*deviceId*/) override {}
    void waitH2DOnStream(LaunchContext* /*computeCtx*/, int /*deviceId*/) override {}
    void syncH2DHost(int /*deviceId*/) override {}

    void accumulateInto(LaunchContext* /*computeCtx*/, NDArray* dst, NDArray* src) override {
        if (dst == nullptr || src == nullptr) return;
        const LongType n = dst->lengthOf();
        if (n <= 0) return;
        NDArray::preparePrimaryUse({dst}, {dst, src});
        switch (dst->dataType()) {
            case DataType::FLOAT32: {
                auto* d = static_cast<float*>(dst->buffer());
                const auto* s = static_cast<const float*>(src->buffer());
                for (LongType i = 0; i < n; ++i) d[i] += s[i];
                break;
            }
            case DataType::HALF: {
                auto* d = static_cast<float16*>(dst->buffer());
                const auto* s = static_cast<const float16*>(src->buffer());
                for (LongType i = 0; i < n; ++i) {
                    d[i] = static_cast<float16>(static_cast<float>(d[i]) + static_cast<float>(s[i]));
                }
                break;
            }
            case DataType::BFLOAT16: {
                auto* d = static_cast<bfloat16*>(dst->buffer());
                const auto* s = static_cast<const bfloat16*>(src->buffer());
                for (LongType i = 0; i < n; ++i) {
                    d[i] = static_cast<bfloat16>(static_cast<float>(d[i]) + static_cast<float>(s[i]));
                }
                break;
            }
            case DataType::DOUBLE: {
                auto* d = static_cast<double*>(dst->buffer());
                const auto* s = static_cast<const double*>(src->buffer());
                for (LongType i = 0; i < n; ++i) d[i] += s[i];
                break;
            }
            default:
                break;
        }
        NDArray::registerPrimaryUse({dst}, {dst, src});
    }

    bool copyD2H(void* dstHost, const void* srcDevice, size_t bytes, LaunchContext* /*ctx*/) override {
        if (bytes > 0 && dstHost != srcDevice) {
            std::memcpy(dstHost, srcDevice, bytes);
        }
        return true;
    }

    bool copyH2DSync(void* dstDevice, const void* srcHost, size_t bytes, LaunchContext* /*ctx*/) override {
        if (bytes > 0 && dstDevice != srcHost) {
            std::memcpy(dstDevice, srcHost, bytes);
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// File descriptor / handle entry with O_DIRECT / F_NOCACHE / FILE_FLAG_NO_BUFFERING
// and automatic thread-safe buffered fallback
// ---------------------------------------------------------------------------
struct ShardFd {
    std::string path;
#if defined(_WIN32)
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hBufferedFile = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    std::atomic<bool> direct{false};
    bool noCache = false;
    int64_t fileSize = 0;
    std::mutex reopenMu;

    bool isOpen() const {
#if defined(_WIN32)
        return hFile != INVALID_HANDLE_VALUE;
#else
        return fd >= 0;
#endif
    }

#if defined(_WIN32)
    HANDLE activeHandle() {
        if (direct.load(std::memory_order_acquire)) {
            return hFile;
        }
        std::lock_guard<std::mutex> lk(reopenMu);
        return hBufferedFile != INVALID_HANDLE_VALUE ? hBufferedFile : hFile;
    }

    HANDLE getBufferedHandle() {
        std::lock_guard<std::mutex> lk(reopenMu);
        if (!direct.load(std::memory_order_acquire)) {
            return hBufferedFile != INVALID_HANDLE_VALUE ? hBufferedFile : hFile;
        }
        if (hBufferedFile == INVALID_HANDLE_VALUE) {
            std::wstring wpath = utf8ToWide(path);
            hBufferedFile = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr);
        }
        if (hBufferedFile != INVALID_HANDLE_VALUE) {
            direct.store(false, std::memory_order_release);
            return hBufferedFile;
        }
        return hFile;
    }
#endif

    bool openFile(const std::string& p, bool wantDirect) {
        closeFile();
        path = p;
#if defined(_WIN32)
        std::wstring wpath = utf8ToWide(p);
        const DWORD shareMode = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        if (wantDirect) {
            hFile = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                shareMode,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS,
                nullptr);
            if (hFile != INVALID_HANDLE_VALUE) {
                direct.store(true, std::memory_order_release);
            }
        }
        if (hFile == INVALID_HANDLE_VALUE) {
            hFile = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                shareMode,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr);
            direct.store(false, std::memory_order_release);
        }
        if (hFile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        if (GetFileSizeEx(hFile, &li)) {
            fileSize = static_cast<int64_t>(li.QuadPart);
        }
        return true;
#else
        int flags = O_RDONLY;
#if defined(O_DIRECT)
        if (wantDirect) {
            fd = ::open(p.c_str(), flags | O_DIRECT);
            if (fd >= 0) {
                direct.store(true, std::memory_order_release);
            }
        }
#endif
        if (fd < 0) {
            fd = ::open(p.c_str(), flags);
            direct.store(false, std::memory_order_release);
        }
        if (fd < 0) return false;
#if defined(__APPLE__)
        if (wantDirect) {
            // Bypass macOS Unified Buffer Cache & sequential read-ahead without requiring 4 KiB bounce alignment.
            if (::fcntl(fd, F_NOCACHE, 1) == 0) {
                noCache = true;
            }
            ::fcntl(fd, F_RDAHEAD, 0);
        }
#else
        (void)wantDirect;
#endif
        struct stat st{};
        if (::fstat(fd, &st) == 0) fileSize = static_cast<int64_t>(st.st_size);
        return true;
#endif
    }

    bool reopenBuffered() {
#if defined(_WIN32)
        return getBufferedHandle() != INVALID_HANDLE_VALUE;
#else
        std::lock_guard<std::mutex> lk(reopenMu);
        if (!direct.load(std::memory_order_acquire) && fd >= 0) return true;
        int newFd = ::open(path.c_str(), O_RDONLY);
        if (newFd < 0) return false;
        if (fd >= 0) {
            // Atomically replace fd's open file description without closing/reusing the slot across threads.
            if (::dup2(newFd, fd) < 0) {
                ::close(newFd);
                return false;
            }
            ::close(newFd);
        } else {
            fd = newFd;
        }
        direct.store(false, std::memory_order_release);
        return true;
#endif
    }

    void closeFile() {
#if defined(_WIN32)
        if (hBufferedFile != INVALID_HANDLE_VALUE) {
            CloseHandle(hBufferedFile);
            hBufferedFile = INVALID_HANDLE_VALUE;
        }
        if (hFile != INVALID_HANDLE_VALUE) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
        }
#else
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        direct.store(false, std::memory_order_release);
        noCache = false;
        fileSize = 0;
    }

    ~ShardFd() { closeFile(); }
};

struct ReadSegment {
    ShardFd* primaryShard = nullptr;
    ShardFd* mirrorShard = nullptr;  // optional mirror shard on second NVMe
    int64_t fileOffset = 0;
    size_t length = 0;
    uint8_t* dst = nullptr;
    bool useMirror = false;          // set by dual-ring planner
};

// Portable lock-free positioned pread (handles partial reads, EINTR, and direct-I/O alignment fallback).
bool preadFull(ShardFd* shard, int64_t offset, size_t len, uint8_t* dst) {
    if (shard == nullptr || !shard->isOpen()) return false;
    if (len == 0) return true;

#if defined(_WIN32)
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) return false;

    auto readAlignedRange = [&](HANDLE h, uint64_t startOff, size_t totalBytes, uint8_t* buf,
                                size_t minRequiredBytes, bool& invalidParam) -> bool {
        invalidParam = false;
        size_t done = 0;
        while (done < totalBytes) {
            const uint64_t curOff = startOff + done;
            // Keep chunks <= 512 MiB and 4 KiB-aligned for FILE_FLAG_NO_BUFFERING
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(totalBytes - done, 512u * 1024u * 1024u));
            ResetEvent(ev);
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(curOff & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(curOff >> 32);
            ov.hEvent = ev;

            DWORD got = 0;
            const bool ok = ReadFile(h, buf + done, chunk, &got, &ov) != 0;
            if (!ok) {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    if (!GetOverlappedResult(h, &ov, &got, TRUE)) {
                        DWORD ovErr = GetLastError();
                        if (ovErr == ERROR_HANDLE_EOF) {
                            done += static_cast<size_t>(got);
                            return done >= minRequiredBytes;
                        }
                        if (ovErr == ERROR_INVALID_PARAMETER) {
                            invalidParam = true;
                        }
                        return false;
                    }
                } else if (err == ERROR_HANDLE_EOF) {
                    return done >= minRequiredBytes;
                } else {
                    if (err == ERROR_INVALID_PARAMETER) {
                        invalidParam = true;
                    }
                    return false;
                }
            }
            if (got == 0) {
                return done >= minRequiredBytes;
            }
            done += static_cast<size_t>(got);
        }
        return done >= minRequiredBytes;
    };

    if (shard->direct.load(std::memory_order_acquire)) {
        const uint64_t uOff = static_cast<uint64_t>(offset);
        const uint64_t alignedOff = uOff & ~static_cast<uint64_t>(kDirectAlign - 1);
        const size_t delta = static_cast<size_t>(uOff - alignedOff);
        const size_t alignedLen = alignUp(delta + len, kDirectAlign);
        uint8_t* bounce = static_cast<uint8_t*>(allocAligned4K(alignedLen));
        if (bounce == nullptr) {
            CloseHandle(ev);
            return false;
        }
        bool invalidParam = false;
        bool ok = readAlignedRange(shard->activeHandle(), alignedOff, alignedLen, bounce, delta + len, invalidParam);
        if (ok) {
            std::memcpy(dst, bounce + delta, len);
            freeAligned4K(bounce);
            CloseHandle(ev);
            return true;
        }
        freeAligned4K(bounce);
        CloseHandle(ev);
        if (invalidParam && shard->reopenBuffered()) {
            return preadFull(shard, offset, len, dst);
        }
        return false;
    }

    bool invalidParam = false;
    bool ok = readAlignedRange(shard->activeHandle(), static_cast<uint64_t>(offset), len, dst, len, invalidParam);
    CloseHandle(ev);
    return ok;
#else
    // If opened O_DIRECT, align read via temporary 4 KiB bounce buffer if needed.
    if (shard->direct.load(std::memory_order_acquire)) {
        const uint64_t uOff = static_cast<uint64_t>(offset);
        const uint64_t alignedOff = uOff & ~static_cast<uint64_t>(kDirectAlign - 1);
        const size_t delta = static_cast<size_t>(uOff - alignedOff);
        const size_t alignedLen = alignUp(delta + len, kDirectAlign);
        uint8_t* bounce = static_cast<uint8_t*>(allocAligned4K(alignedLen));
        if (bounce == nullptr) return false;
        size_t done = 0;
        bool ok = true;
        while (done < alignedLen) {
            ssize_t r = ::pread(shard->fd, bounce + done, alignedLen - done,
                                static_cast<off_t>(alignedOff + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EINVAL) {
                    // Filesystem rejected O_DIRECT (e.g., tmpfs); switch to buffered and retry.
                    freeAligned4K(bounce);
                    if (!shard->reopenBuffered()) return false;
                    return preadFull(shard, offset, len, dst);
                }
                ok = false;
                break;
            }
            if (r == 0) {
                // EOF reached after covering requested range is valid for aligned tail!
                if (done >= delta + len) break;
                ok = false;
                break;
            }
            done += static_cast<size_t>(r);
        }
        if (ok && done >= delta + len) {
            std::memcpy(dst, bounce + delta, len);
            freeAligned4K(bounce);
            return true;
        }
        freeAligned4K(bounce);
        return false;
    }

    size_t done = 0;
    while (done < len) {
        ssize_t r = ::pread(shard->fd, dst + done, len - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
#endif
}

// ---------------------------------------------------------------------------
// Raw Linux io_uring single-ring wrapper (zero liburing dependency)
// ---------------------------------------------------------------------------
#if SD_HAS_LINUX_IO_URING && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
class RawIoUring {
public:
    RawIoUring() = default;
    ~RawIoUring() { destroy(); }

    RawIoUring(const RawIoUring&) = delete;
    RawIoUring& operator=(const RawIoUring&) = delete;

    bool init(unsigned entries, size_t numBufs, size_t bufSize) {
        destroy();
        struct io_uring_params params{};
        int fd = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &params));
        if (fd < 0) {
            return false;
        }
        _ringFd = fd;
        _sqSize = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
        _cqSize = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
        if (params.features & IORING_FEAT_SINGLE_MMAP) {
            if (_cqSize > _sqSize) _sqSize = _cqSize;
            _cqSize = _sqSize;
        }

        _sqPtr = ::mmap(nullptr, _sqSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        _ringFd, IORING_OFF_SQ_RING);
        if (_sqPtr == MAP_FAILED) {
            _sqPtr = nullptr;
            destroy();
            return false;
        }
        if (params.features & IORING_FEAT_SINGLE_MMAP) {
            _cqPtr = _sqPtr;
        } else {
            _cqPtr = ::mmap(nullptr, _cqSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                            _ringFd, IORING_OFF_CQ_RING);
            if (_cqPtr == MAP_FAILED) {
                _cqPtr = nullptr;
                destroy();
                return false;
            }
        }

        _sqeSize = params.sq_entries * sizeof(struct io_uring_sqe);
        _sqes = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, _sqeSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   _ringFd, IORING_OFF_SQES));
        if (_sqes == MAP_FAILED) {
            _sqes = nullptr;
            destroy();
            return false;
        }

        auto* sqBase = static_cast<uint8_t*>(_sqPtr);
        auto* cqBase = static_cast<uint8_t*>(_cqPtr);
        _sqHead = reinterpret_cast<uint32_t*>(sqBase + params.sq_off.head);
        _sqTail = reinterpret_cast<uint32_t*>(sqBase + params.sq_off.tail);
        _sqMask = *reinterpret_cast<uint32_t*>(sqBase + params.sq_off.ring_mask);
        _sqArray = reinterpret_cast<uint32_t*>(sqBase + params.sq_off.array);

        _cqHead = reinterpret_cast<uint32_t*>(cqBase + params.cq_off.head);
        _cqTail = reinterpret_cast<uint32_t*>(cqBase + params.cq_off.tail);
        _cqMask = *reinterpret_cast<uint32_t*>(cqBase + params.cq_off.ring_mask);
        _cqes = reinterpret_cast<struct io_uring_cqe*>(cqBase + params.cq_off.cqes);

        // Allocate 4 KiB-aligned bounce buffers and try IORING_REGISTER_BUFFERS.
        _bufSize = alignUp(bufSize, kDirectAlign);
        _bufs.resize(numBufs, nullptr);
        std::vector<struct iovec> iovs(numBufs);
        for (size_t i = 0; i < numBufs; ++i) {
            _bufs[i] = static_cast<uint8_t*>(allocAligned4K(_bufSize));
            if (_bufs[i] == nullptr) {
                destroy();
                return false;
            }
            iovs[i].iov_base = _bufs[i];
            iovs[i].iov_len = _bufSize;
        }
        int reg = static_cast<int>(::syscall(__NR_io_uring_register, _ringFd,
                                             IORING_REGISTER_BUFFERS, iovs.data(),
                                             static_cast<unsigned>(numBufs)));
        _registeredBuffers = (reg == 0);
        return true;
    }

    void destroy() {
        if (_ringFd >= 0 && _registeredBuffers) {
            ::syscall(__NR_io_uring_register, _ringFd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
            _registeredBuffers = false;
        }
        for (uint8_t* p : _bufs) freeAligned4K(p);
        _bufs.clear();
        if (_sqes != nullptr) {
            ::munmap(_sqes, _sqeSize);
            _sqes = nullptr;
        }
        if (_cqPtr != nullptr && _cqPtr != _sqPtr) {
            ::munmap(_cqPtr, _cqSize);
        }
        _cqPtr = nullptr;
        if (_sqPtr != nullptr) {
            ::munmap(_sqPtr, _sqSize);
            _sqPtr = nullptr;
        }
        if (_ringFd >= 0) {
            ::close(_ringFd);
            _ringFd = -1;
        }
    }

    bool valid() const { return _ringFd >= 0; }
    size_t numBuffers() const { return _bufs.size(); }
    uint8_t* buffer(size_t idx) const { return _bufs[idx]; }

    bool queueRead(int fd, uint64_t offset, uint32_t len, uint16_t bufIdx, uint64_t userData) {
        uint32_t tail = *_sqTail;
        uint32_t head = __atomic_load_n(_sqHead, __ATOMIC_ACQUIRE);
        if (tail - head > _sqMask) return false;
        uint32_t idx = tail & _sqMask;
        struct io_uring_sqe& sqe = _sqes[idx];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = _registeredBuffers ? IORING_OP_READ_FIXED : IORING_OP_READ;
        sqe.fd = fd;
        sqe.off = offset;
        sqe.addr = reinterpret_cast<uint64_t>(_bufs[bufIdx]);
        sqe.len = len;
        sqe.buf_index = bufIdx;
        sqe.user_data = userData;
        _sqArray[idx] = idx;
        __atomic_store_n(_sqTail, tail + 1, __ATOMIC_RELEASE);
        ++_pendingSubmit;
        return true;
    }

    int submit(uint32_t minComplete = 0) {
        uint32_t toSubmit = _pendingSubmit;
        uint32_t flags = (minComplete > 0) ? IORING_ENTER_GETEVENTS : 0u;
        if (toSubmit == 0 && minComplete == 0) return 0;
        int ret = 0;
        do {
            ret = static_cast<int>(::syscall(__NR_io_uring_enter, _ringFd, toSubmit, minComplete,
                                             flags, nullptr, 0));
        } while (ret < 0 && errno == EINTR);
        if (ret >= 0) {
            if (static_cast<uint32_t>(ret) <= _pendingSubmit) {
                _pendingSubmit -= static_cast<uint32_t>(ret);
            } else {
                _pendingSubmit = 0;
            }
        }
        return ret;
    }

    bool popCqe(uint64_t& userData, int32_t& res) {
        uint32_t head = *_cqHead;
        uint32_t tail = __atomic_load_n(_cqTail, __ATOMIC_ACQUIRE);
        if (head == tail) return false;
        struct io_uring_cqe& cqe = _cqes[head & _cqMask];
        userData = cqe.user_data;
        res = cqe.res;
        __atomic_store_n(_cqHead, head + 1, __ATOMIC_RELEASE);
        return true;
    }

private:
    int _ringFd = -1;
    void* _sqPtr = nullptr;
    void* _cqPtr = nullptr;
    struct io_uring_sqe* _sqes = nullptr;
    size_t _sqSize = 0;
    size_t _cqSize = 0;
    size_t _sqeSize = 0;
    uint32_t* _sqHead = nullptr;
    uint32_t* _sqTail = nullptr;
    uint32_t _sqMask = 0;
    uint32_t* _sqArray = nullptr;
    uint32_t* _cqHead = nullptr;
    uint32_t* _cqTail = nullptr;
    uint32_t _cqMask = 0;
    struct io_uring_cqe* _cqes = nullptr;
    uint32_t _pendingSubmit = 0;
    bool _registeredBuffers = false;
    size_t _bufSize = 0;
    std::vector<uint8_t*> _bufs;
};
#endif

struct ChunkOp {
    ShardFd* shard = nullptr;
    uint64_t alignedOff = 0;
    uint32_t alignedLen = 0;
    size_t delta = 0;
    size_t copyLen = 0;
    uint8_t* dst = nullptr;
    bool useMirror = false;
};

#if defined(_WIN32)
// ---------------------------------------------------------------------------
// Native Windows IOCP QD=32 async unbuffered reader (primary + mirror drives)
// ---------------------------------------------------------------------------
class WinIocpReader {
public:
    WinIocpReader() = default;
    ~WinIocpReader() { destroy(); }

    bool init(size_t numBufs, size_t bufSize) {
        destroy();
        _iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (_iocp == nullptr) return false;
        _bufSize = bufSize;
        _bufs.resize(numBufs, nullptr);
        for (size_t i = 0; i < numBufs; ++i) {
            _bufs[i] = static_cast<uint8_t*>(allocAligned4K(bufSize));
            if (_bufs[i] == nullptr) {
                destroy();
                return false;
            }
        }
        return true;
    }

    void destroy() {
        _associated.clear();
        for (uint8_t* b : _bufs) {
            freeAligned4K(b);
        }
        _bufs.clear();
        if (_iocp != nullptr) {
            CloseHandle(_iocp);
            _iocp = nullptr;
        }
        _bufSize = 0;
    }

    bool valid() const { return _iocp != nullptr && !_bufs.empty(); }

    bool executeChunks(const std::vector<ChunkOp>& chunks,
                       bool allowPreempt,
                       const std::function<bool()>& hasDemandWaiting,
                       std::atomic<int64_t>& mirrorCounter) {
        if (chunks.empty()) return true;
        if (!valid()) return false;

        struct IocpSlot {
            OVERLAPPED ov;  // must remain first member for pointer recovery
            size_t slotIdx;
            size_t chunkIdx;
            bool busy;
        };

        std::vector<IocpSlot> slots(_bufs.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            std::memset(&slots[i].ov, 0, sizeof(OVERLAPPED));
            slots[i].slotIdx = i;
            slots[i].chunkIdx = 0;
            slots[i].busy = false;
        }

        size_t nextIdx = 0;
        size_t active = 0;
        bool allOk = true;
        bool preempted = false;

        auto associateHandle = [this](HANDLE h) -> bool {
            if (h == INVALID_HANDLE_VALUE) return false;
            if (_associated.find(h) != _associated.end()) return true;
            HANDLE res = CreateIoCompletionPort(h, _iocp, reinterpret_cast<ULONG_PTR>(h), 0);
            if (res == nullptr && GetLastError() != ERROR_INVALID_PARAMETER) {
                return false;
            }
            _associated.insert(h);
            return true;
        };

        auto findFree = [&]() -> int {
            for (size_t i = 0; i < slots.size(); ++i) {
                if (!slots[i].busy) return static_cast<int>(i);
            }
            return -1;
        };

        while (nextIdx < chunks.size() || active > 0) {
            if (allowPreempt && !preempted && hasDemandWaiting()) {
                preempted = true;
            }

            while (!preempted && nextIdx < chunks.size() && active < slots.size()) {
                int b = findFree();
                if (b < 0) break;
                const ChunkOp& op = chunks[nextIdx];
                if (op.shard == nullptr || !op.shard->isOpen()) {
                    allOk = false;
                    ++nextIdx;
                    continue;
                }
                if (op.useMirror) {
                    mirrorCounter.fetch_add(1, std::memory_order_relaxed);
                }
                HANDLE h = op.shard->activeHandle();
                if (!associateHandle(h)) {
                    if (!preadFull(op.shard, static_cast<int64_t>(op.alignedOff + op.delta), op.copyLen, op.dst)) {
                        allOk = false;
                    }
                    ++nextIdx;
                    continue;
                }

                IocpSlot& slot = slots[static_cast<size_t>(b)];
                std::memset(&slot.ov, 0, sizeof(OVERLAPPED));
                slot.ov.Offset = static_cast<DWORD>(op.alignedOff & 0xFFFFFFFFULL);
                slot.ov.OffsetHigh = static_cast<DWORD>(op.alignedOff >> 32);
                slot.chunkIdx = nextIdx;
                slot.busy = true;

                DWORD bytesRead = 0;
                const bool ok = ReadFile(h, _bufs[static_cast<size_t>(b)], op.alignedLen, &bytesRead, &slot.ov) != 0;
                if (!ok) {
                    DWORD err = GetLastError();
                    if (err != ERROR_IO_PENDING) {
                        slot.busy = false;
                        if (err == ERROR_INVALID_PARAMETER && op.shard->direct.load(std::memory_order_acquire)) {
                            op.shard->reopenBuffered();
                        }
                        if (!preadFull(op.shard, static_cast<int64_t>(op.alignedOff + op.delta), op.copyLen, op.dst)) {
                            allOk = false;
                        }
                        ++nextIdx;
                        continue;
                    }
                }
                // Without FILE_SKIP_COMPLETION_PORT_ON_SUCCESS, both immediate TRUE and ERROR_IO_PENDING
                // post a completion packet to _iocp.
                ++active;
                ++nextIdx;
            }

            if (active == 0) {
                if (preempted) return false;
                break;
            }

            bool firstWait = true;
            while (active > 0) {
                DWORD bytesTransferred = 0;
                ULONG_PTR compKey = 0;
                LPOVERLAPPED completedOv = nullptr;
                DWORD timeoutMs = firstWait ? INFINITE : 0;
                const bool ok = GetQueuedCompletionStatus(_iocp, &bytesTransferred, &compKey, &completedOv, timeoutMs) != 0;
                if (completedOv == nullptr) {
                    break;
                }
                firstWait = false;
                auto* slot = reinterpret_cast<IocpSlot*>(completedOv);
                size_t b = slot->slotIdx;
                size_t ci = slot->chunkIdx;
                slot->busy = false;
                --active;

                const ChunkOp& op = chunks[ci];
                DWORD err = ok ? ERROR_SUCCESS : GetLastError();
                if ((ok || err == ERROR_HANDLE_EOF)
                    && static_cast<size_t>(bytesTransferred) >= op.delta + op.copyLen) {
                    std::memcpy(op.dst, _bufs[b] + op.delta, op.copyLen);
                } else {
                    if (err == ERROR_INVALID_PARAMETER && op.shard != nullptr
                        && op.shard->direct.load(std::memory_order_acquire)) {
                        op.shard->reopenBuffered();
                    }
                    if (!preadFull(op.shard, static_cast<int64_t>(op.alignedOff + op.delta), op.copyLen, op.dst)) {
                        allOk = false;
                    }
                }
            }
        }
        return allOk && !preempted;
    }

private:
    HANDLE _iocp = nullptr;
    size_t _bufSize = 0;
    std::vector<uint8_t*> _bufs;
    std::unordered_set<HANDLE> _associated;
};
#endif

// ---------------------------------------------------------------------------
// Portable parallel pread worker pool (saturates Apple Silicon NVMe on macOS
// and provides high queue depth on BSD / Linux when io_uring is disabled)
// ---------------------------------------------------------------------------
class ParallelPreadPool {
public:
    ParallelPreadPool() = default;
    ~ParallelPreadPool() { destroy(); }

    void init(size_t numThreads) {
        destroy();
        if (numThreads < 2) numThreads = 2;
        _stop = false;
        _batchGen = 0;
        _activeWorkers = 0;
        _curWork = nullptr;
        _workers.reserve(numThreads);
        for (size_t i = 0; i < numThreads; ++i) {
            _workers.emplace_back([this]() { workerMain(); });
        }
    }

    void destroy() {
        {
            std::lock_guard<std::mutex> lk(_mu);
            if (_workers.empty()) return;
            _stop = true;
        }
        _startCv.notify_all();
        for (auto& t : _workers) {
            if (t.joinable()) t.join();
        }
        _workers.clear();
    }

    bool valid() const { return !_workers.empty(); }

    bool execute(const std::vector<ReadSegment>& segs,
                 bool allowPreempt,
                 const std::function<bool()>& hasDemandWaiting,
                 std::atomic<int64_t>& mirrorCounter) {
        if (segs.empty()) return true;
        if (_workers.empty() || segs.size() == 1) {
            for (const auto& s : segs) {
                if (allowPreempt && hasDemandWaiting()) return false;
                ShardFd* target = (s.useMirror && s.mirrorShard != nullptr && s.mirrorShard->isOpen())
                                      ? s.mirrorShard
                                      : s.primaryShard;
                if (target == s.mirrorShard && s.mirrorShard != nullptr) {
                    mirrorCounter.fetch_add(1, std::memory_order_relaxed);
                }
                if (!preadFull(target, s.fileOffset, s.length, s.dst)) {
                    return false;
                }
            }
            return true;
        }

        std::atomic<size_t> nextIdx{0};
        std::atomic<bool> allOk{true};
        std::atomic<bool> preempted{false};

        std::function<void()> workFn = [&]() {
            while (true) {
                if (allowPreempt && hasDemandWaiting()) {
                    preempted.store(true, std::memory_order_relaxed);
                    break;
                }
                size_t idx = nextIdx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= segs.size()) break;
                const ReadSegment& s = segs[idx];
                ShardFd* target = (s.useMirror && s.mirrorShard != nullptr && s.mirrorShard->isOpen())
                                      ? s.mirrorShard
                                      : s.primaryShard;
                if (target == s.mirrorShard && s.mirrorShard != nullptr) {
                    mirrorCounter.fetch_add(1, std::memory_order_relaxed);
                }
                if (!preadFull(target, s.fileOffset, s.length, s.dst)) {
                    allOk.store(false, std::memory_order_relaxed);
                }
            }
        };

        {
            std::lock_guard<std::mutex> lk(_mu);
            _curWork = &workFn;
            _activeWorkers = _workers.size();
            ++_batchGen;
        }
        _startCv.notify_all();

        // Calling thread also participates in work stealing.
        workFn();

        {
            std::unique_lock<std::mutex> lk(_mu);
            _doneCv.wait(lk, [this]() { return _activeWorkers == 0; });
            _curWork = nullptr;
        }
        return allOk.load(std::memory_order_relaxed) && !preempted.load(std::memory_order_relaxed);
    }

private:
    void workerMain() {
        uint64_t seenGen = 0;
        while (true) {
            std::function<void()>* work = nullptr;
            {
                std::unique_lock<std::mutex> lk(_mu);
                _startCv.wait(lk, [this, seenGen]() { return _stop || _batchGen != seenGen; });
                if (_stop) return;
                seenGen = _batchGen;
                work = _curWork;
            }
            if (work != nullptr) {
                (*work)();
            }
            {
                std::lock_guard<std::mutex> lk(_mu);
                if (_activeWorkers > 0 && --_activeWorkers == 0) {
                    _doneCv.notify_one();
                }
            }
        }
    }

    std::mutex _mu;
    std::condition_variable _startCv;
    std::condition_variable _doneCv;
    bool _stop = false;
    uint64_t _batchGen = 0;
    size_t _activeWorkers = 0;
    std::function<void()>* _curWork = nullptr;
    std::vector<std::thread> _workers;
};

// ---------------------------------------------------------------------------
// Async I/O engine:
//   - Linux: io_uring primary + optional dual-NVMe mirror ring (codes 1, 2)
//   - Windows: Win32 IOCP QD=32 unbuffered overlapped I/O (codes 3, 4)
//   - macOS / BSD / Linux(useIoUring=false): 8-thread parallel pread pool (codes 5, 6)
//   - Plus APST keep-alive + preemptible background prefetch
// ---------------------------------------------------------------------------
class ExpertIoEngine {
public:
    struct DemandTask {
        std::vector<ReadSegment> segments;
        std::promise<bool> done;
    };

    struct PrefetchTask {
        std::vector<ReadSegment> segments;
        std::function<void(bool)> onComplete;
    };

    ExpertIoEngine() = default;
    ~ExpertIoEngine() { shutdown(); }

    void start(bool wantIoUring, bool wantMirrorRing, bool apstKeepAlive, ShardFd* apstShard) {
        shutdown();
        _apstKeepAlive = apstKeepAlive;
        _apstShard = apstShard;
        _stop.store(false, std::memory_order_release);

#if SD_HAS_LINUX_IO_URING && defined(__NR_io_uring_setup)
        if (wantIoUring) {
            if (_primaryRing.init(kRingEntries, kRingBufCount, kRingBufStride)) {
                _ioBackendCode = 1;
                if (wantMirrorRing && _mirrorRing.init(kRingEntries, kRingBufCount, kRingBufStride)) {
                    _ioBackendCode = 2;
                }
            }
        }
#elif defined(_WIN32)
        if (wantIoUring) {
            if (_winIocp.init(kRingBufCount, kRingBufStride)) {
                _ioBackendCode = wantMirrorRing ? 4 : 3;
            }
        }
#else
        (void)wantIoUring;
#endif
        if (_ioBackendCode == 0) {
            const unsigned hw = std::thread::hardware_concurrency();
#if defined(__ANDROID__) || (defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
            const unsigned maxMobileThreads = 4u;
            const size_t poolThreads = static_cast<size_t>(
                std::min<unsigned>(maxMobileThreads, std::max<unsigned>(2u, hw)));
#else
            const size_t poolThreads = static_cast<size_t>(std::min<unsigned>(8u, std::max<unsigned>(2u, hw)));
#endif
            _preadPool.init(poolThreads);
            if (_preadPool.valid()) {
                _ioBackendCode = wantMirrorRing ? 6 : 5;
            }
        }
        _worker = std::thread([this]() { workerLoop(); });
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(_mu);
            _stop.store(true, std::memory_order_release);
            _prefetchQueue.clear();
        }
        _cv.notify_all();
        if (_worker.joinable()) {
            _worker.join();
        }
#if SD_HAS_LINUX_IO_URING && defined(__NR_io_uring_setup)
        _mirrorRing.destroy();
        _primaryRing.destroy();
#elif defined(_WIN32)
        _winIocp.destroy();
#endif
        _preadPool.destroy();
        _ioBackendCode = 0;
    }

    int ioBackendCode() const { return _ioBackendCode; }

    std::future<bool> submitDemandAsync(std::vector<ReadSegment> segments) {
        auto task = std::make_shared<DemandTask>();
        task->segments = std::move(segments);
        std::future<bool> fut = task->done.get_future();
        {
            std::lock_guard<std::mutex> lk(_mu);
            _demandQueue.push_back(std::move(task));
        }
        _cv.notify_one();
        return fut;
    }

    void submitPrefetch(std::vector<ReadSegment> segments, std::function<void(bool)> onComplete) {
        {
            std::lock_guard<std::mutex> lk(_mu);
            if (_stop.load(std::memory_order_acquire) || _prefetchQueue.size() >= 16) {
                if (onComplete) onComplete(false);
                return;
            }
            PrefetchTask pt;
            pt.segments = std::move(segments);
            pt.onComplete = std::move(onComplete);
            _prefetchQueue.push_back(std::move(pt));
        }
        _cv.notify_one();
    }

    void clearPrefetch() {
        std::deque<PrefetchTask> dropped;
        {
            std::lock_guard<std::mutex> lk(_mu);
            dropped.swap(_prefetchQueue);
        }
        for (auto& pt : dropped) {
            if (pt.onComplete) pt.onComplete(false);
        }
    }

    int64_t mirrorRingReads() const { return _mirrorRingReads.load(std::memory_order_relaxed); }

private:
    std::vector<ChunkOp> splitIntoChunks(const std::vector<ReadSegment>& segs) {
        std::vector<ChunkOp> ops;
        ops.reserve(segs.size());
        for (const auto& s : segs) {
            ShardFd* target = (s.useMirror && s.mirrorShard != nullptr && s.mirrorShard->isOpen())
                                  ? s.mirrorShard
                                  : s.primaryShard;
            bool mirrored = (target == s.mirrorShard && s.mirrorShard != nullptr);
            size_t rem = s.length;
            int64_t curOff = s.fileOffset;
            uint8_t* curDst = s.dst;
            while (rem > 0) {
                size_t take = std::min<size_t>(rem, kRingBufPayload);
                uint64_t uOff = static_cast<uint64_t>(curOff);
                uint64_t aOff = uOff & ~static_cast<uint64_t>(kDirectAlign - 1);
                size_t delta = static_cast<size_t>(uOff - aOff);
                size_t aLen = alignUp(delta + take, kDirectAlign);
                if (aLen > kRingBufStride) {
                    take = kRingBufStride - delta - kDirectAlign;
                    aLen = alignUp(delta + take, kDirectAlign);
                }
                ChunkOp op;
                op.shard = target;
                op.alignedOff = aOff;
                op.alignedLen = static_cast<uint32_t>(aLen);
                op.delta = delta;
                op.copyLen = take;
                op.dst = curDst;
                op.useMirror = mirrored;
                ops.push_back(op);
                rem -= take;
                curOff += static_cast<int64_t>(take);
                curDst += take;
            }
        }
        return ops;
    }

    bool executeSegments(const std::vector<ReadSegment>& segs, bool allowPreempt) {
        if (segs.empty()) return true;

#if SD_HAS_LINUX_IO_URING && defined(__NR_io_uring_setup)
        if ((_ioBackendCode == 1 || _ioBackendCode == 2) && _primaryRing.valid()) {
            return executeSegmentsIoUring(segs, allowPreempt);
        }
#elif defined(_WIN32)
        if ((_ioBackendCode == 3 || _ioBackendCode == 4) && _winIocp.valid()) {
            std::vector<ChunkOp> chunks = splitIntoChunks(segs);
            return _winIocp.executeChunks(
                chunks, allowPreempt, [this]() { return hasDemandWaiting(); }, _mirrorRingReads);
        }
#endif
        if ((_ioBackendCode == 5 || _ioBackendCode == 6) && _preadPool.valid()) {
            return _preadPool.execute(
                segs, allowPreempt, [this]() { return hasDemandWaiting(); }, _mirrorRingReads);
        }
        for (const auto& s : segs) {
            if (allowPreempt && hasDemandWaiting()) return false;
            ShardFd* target = (s.useMirror && s.mirrorShard != nullptr && s.mirrorShard->isOpen())
                                  ? s.mirrorShard
                                  : s.primaryShard;
            if (target == s.mirrorShard && s.mirrorShard != nullptr) {
                _mirrorRingReads.fetch_add(1, std::memory_order_relaxed);
            }
            if (!preadFull(target, s.fileOffset, s.length, s.dst)) {
                return false;
            }
        }
        return true;
    }

#if SD_HAS_LINUX_IO_URING && defined(__NR_io_uring_setup)
    struct InFlightSlot {
        bool busy = false;
        size_t chunkIdx = 0;
    };

    bool executeSegmentsIoUring(const std::vector<ReadSegment>& segs, bool allowPreempt) {
        std::vector<ChunkOp> chunks = splitIntoChunks(segs);
        const bool dual = (_ioBackendCode == 2 && _mirrorRing.valid());

        std::vector<size_t> priQueue;
        std::vector<size_t> mirQueue;
        priQueue.reserve(chunks.size());
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (dual && chunks[i].useMirror) {
                mirQueue.push_back(i);
            } else {
                priQueue.push_back(i);
            }
        }

        auto runTwoRings = [&](bool& allOk) {
            std::vector<InFlightSlot> priInFlight(_primaryRing.numBuffers());
            std::vector<InFlightSlot> mirInFlight(dual ? _mirrorRing.numBuffers() : 0);
            size_t priNext = 0, mirNext = 0;
            size_t priActive = 0, mirActive = 0;
            allOk = true;

            auto findFree = [](const std::vector<InFlightSlot>& v) -> int {
                for (size_t i = 0; i < v.size(); ++i) {
                    if (!v[i].busy) return static_cast<int>(i);
                }
                return -1;
            };

            while ((priNext < priQueue.size() || priActive > 0) ||
                   (mirNext < mirQueue.size() || mirActive > 0)) {
                if (allowPreempt && priActive == 0 && mirActive == 0 && hasDemandWaiting()) {
                    allOk = false;
                    return;
                }
                // Fill primary ring SQEs
                uint32_t priQueuedNow = 0;
                while (priNext < priQueue.size() && priActive < priInFlight.size()) {
                    int b = findFree(priInFlight);
                    if (b < 0) break;
                    size_t ci = priQueue[priNext];
                    const ChunkOp& op = chunks[ci];
                    if (op.shard == nullptr || op.shard->fd < 0) {
                        allOk = false;
                        ++priNext;
                        continue;
                    }
                    if (!_primaryRing.queueRead(op.shard->fd, op.alignedOff, op.alignedLen,
                                                static_cast<uint16_t>(b), static_cast<uint64_t>(b))) {
                        break;
                    }
                    priInFlight[static_cast<size_t>(b)].busy = true;
                    priInFlight[static_cast<size_t>(b)].chunkIdx = ci;
                    ++priActive;
                    ++priNext;
                    ++priQueuedNow;
                }

                // Fill mirror ring SQEs concurrently
                uint32_t mirQueuedNow = 0;
                if (dual) {
                    while (mirNext < mirQueue.size() && mirActive < mirInFlight.size()) {
                        int b = findFree(mirInFlight);
                        if (b < 0) break;
                        size_t ci = mirQueue[mirNext];
                        const ChunkOp& op = chunks[ci];
                        if (op.shard == nullptr || op.shard->fd < 0) {
                            allOk = false;
                            ++mirNext;
                            continue;
                        }
                        if (!_mirrorRing.queueRead(op.shard->fd, op.alignedOff, op.alignedLen,
                                                   static_cast<uint16_t>(b), static_cast<uint64_t>(b))) {
                            break;
                        }
                        mirInFlight[static_cast<size_t>(b)].busy = true;
                        mirInFlight[static_cast<size_t>(b)].chunkIdx = ci;
                        ++mirActive;
                        ++mirNext;
                        ++mirQueuedNow;
                        _mirrorRingReads.fetch_add(1, std::memory_order_relaxed);
                    }
                }

                // Submit BOTH rings before blocking so both NVMe drives run in parallel
                if (priQueuedNow > 0) {
                    _primaryRing.submit((mirActive == 0) ? 1u : 0u);
                } else if (priActive > 0 && mirActive == 0) {
                    _primaryRing.submit(1u);
                }
                if (dual) {
                    if (mirQueuedNow > 0) {
                        _mirrorRing.submit((priActive == 0) ? 1u : 0u);
                    } else if (mirActive > 0 && priActive == 0) {
                        _mirrorRing.submit(1u);
                    }
                }

                // Reap available CQEs from both rings
                auto drainRing = [&](RawIoUring& ring, std::vector<InFlightSlot>& slots, size_t& active) -> bool {
                    bool progressed = false;
                    uint64_t ud = 0;
                    int32_t res = 0;
                    while (ring.popCqe(ud, res)) {
                        progressed = true;
                        size_t b = static_cast<size_t>(ud);
                        size_t ci = slots[b].chunkIdx;
                        slots[b].busy = false;
                        --active;
                        ChunkOp& op = chunks[ci];
                        if (res >= 0 && static_cast<size_t>(res) >= op.delta + op.copyLen) {
                            std::memcpy(op.dst, ring.buffer(b) + op.delta, op.copyLen);
                        } else if (res == -EINVAL && op.shard != nullptr && op.shard->direct.load(std::memory_order_acquire)) {
                            // Filesystem rejected O_DIRECT; fallback to buffered pread for this shard
                            op.shard->reopenBuffered();
                            if (!preadFull(op.shard, static_cast<int64_t>(op.alignedOff + op.delta),
                                           op.copyLen, op.dst)) {
                                allOk = false;
                            }
                        } else {
                            // Short read or error: retry once via preadFull before failing
                            if (!preadFull(op.shard, static_cast<int64_t>(op.alignedOff + op.delta),
                                           op.copyLen, op.dst)) {
                                allOk = false;
                            }
                        }
                    }
                    return progressed;
                };

                bool gotAny = drainRing(_primaryRing, priInFlight, priActive);
                if (dual) {
                    gotAny = drainRing(_mirrorRing, mirInFlight, mirActive) || gotAny;
                }
                if (!gotAny && (priActive > 0 || mirActive > 0)) {
                    // Wait for at least one completion on whichever ring is active
                    if (priActive > 0) _primaryRing.submit(1u);
                    else if (dual && mirActive > 0) _mirrorRing.submit(1u);
                }
            }
        };

        bool ok = false;
        runTwoRings(ok);
        return ok;
    }
#endif

    bool hasDemandWaiting() const {
        std::lock_guard<std::mutex> lk(_mu);
        return !_demandQueue.empty();
    }

    void workerLoop() {
        auto lastDemandAt = std::chrono::steady_clock::now() - std::chrono::seconds(10);
        auto lastKeepAliveAt = lastDemandAt;

        while (true) {
            std::shared_ptr<DemandTask> demand;
            PrefetchTask prefetch;
            bool hasPrefetch = false;

            {
                std::unique_lock<std::mutex> lk(_mu);
                auto waitPred = [this]() {
                    return _stop.load(std::memory_order_acquire)
                           || !_demandQueue.empty()
                           || !_prefetchQueue.empty();
                };
                if (!waitPred()) {
                    if (_apstKeepAlive && _apstShard != nullptr && _apstShard->isOpen()) {
                        auto now = std::chrono::steady_clock::now();
                        auto idleMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastDemandAt).count();
                        if (idleMs < 250) {
                            _cv.wait_for(lk, std::chrono::milliseconds(10), waitPred);
                        } else {
                            _cv.wait(lk, waitPred);
                        }
                    } else {
                        _cv.wait(lk, waitPred);
                    }
                }
                if (_stop.load(std::memory_order_acquire) && _demandQueue.empty()) {
                    break;
                }
                if (!_demandQueue.empty()) {
                    demand = std::move(_demandQueue.front());
                    _demandQueue.pop_front();
                } else if (!_prefetchQueue.empty()) {
                    prefetch = std::move(_prefetchQueue.front());
                    _prefetchQueue.pop_front();
                    hasPrefetch = true;
                }
            }

            if (demand != nullptr) {
                bool ok = executeSegments(demand->segments, false);
                lastDemandAt = std::chrono::steady_clock::now();
                demand->done.set_value(ok);
            } else if (hasPrefetch) {
                bool ok = executeSegments(prefetch.segments, true);
                if (prefetch.onComplete) prefetch.onComplete(ok);
            } else if (_apstKeepAlive && _apstShard != nullptr && _apstShard->isOpen()) {
                auto now = std::chrono::steady_clock::now();
                auto sinceDemand = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastDemandAt).count();
                auto sinceKa = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastKeepAliveAt).count();
                if (sinceDemand < 250 && sinceKa >= 10 && _apstShard->fileSize >= static_cast<int64_t>(kDirectAlign)) {
                    alignas(kDirectAlign) uint8_t keepAliveBuf[kDirectAlign];
                    ReadSegment seg;
                    seg.primaryShard = _apstShard;
                    seg.fileOffset = 0;
                    seg.length = kDirectAlign;
                    seg.dst = keepAliveBuf;
                    executeSegments({seg}, true);
                    lastKeepAliveAt = now;
                }
            }
        }
    }

    mutable std::mutex _mu;
    std::condition_variable _cv;
    std::atomic<bool> _stop{false};
    std::deque<std::shared_ptr<DemandTask>> _demandQueue;
    std::deque<PrefetchTask> _prefetchQueue;
    std::thread _worker;
    int _ioBackendCode = 0;
    bool _apstKeepAlive = false;
    ShardFd* _apstShard = nullptr;
    std::atomic<int64_t> _mirrorRingReads{0};

#if SD_HAS_LINUX_IO_URING && defined(__NR_io_uring_setup)
    RawIoUring _primaryRing;
    RawIoUring _mirrorRing;
#elif defined(_WIN32)
    WinIocpReader _winIocp;
#endif
    ParallelPreadPool _preadPool;
};

// ---------------------------------------------------------------------------
// Size-class descriptor & slot pools
// ---------------------------------------------------------------------------
struct SizeClassKey {
    bool fusedGateUp = false;
    int64_t gateBytes = 0;
    int64_t upBytes = 0;
    int64_t downBytes = 0;
    int64_t gateRows = 0;
    int64_t gateRowBytes = 0;
    int64_t upRows = 0;
    int64_t upRowBytes = 0;
    int64_t downRows = 0;
    int64_t downRowBytes = 0;
    int gateQuant = -1;
    int upQuant = -1;
    int downQuant = -1;
    int gateDtype = 0;
    int upDtype = 0;
    int downDtype = 0;

    bool operator==(const SizeClassKey& o) const {
        return fusedGateUp == o.fusedGateUp &&
               gateBytes == o.gateBytes && upBytes == o.upBytes && downBytes == o.downBytes &&
               gateRows == o.gateRows && gateRowBytes == o.gateRowBytes &&
               upRows == o.upRows && upRowBytes == o.upRowBytes &&
               downRows == o.downRows && downRowBytes == o.downRowBytes &&
               gateQuant == o.gateQuant && upQuant == o.upQuant && downQuant == o.downQuant &&
               gateDtype == o.gateDtype && upDtype == o.upDtype && downDtype == o.downDtype;
    }
};

struct SizeClassKeyHash {
    size_t operator()(const SizeClassKey& k) const {
        size_t h = static_cast<size_t>(k.fusedGateUp ? 1 : 0);
        auto mix = [&](int64_t v) { h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(k.gateBytes); mix(k.upBytes); mix(k.downBytes);
        mix(k.gateRows); mix(k.gateRowBytes);
        mix(k.upRows); mix(k.upRowBytes);
        mix(k.downRows); mix(k.downRowBytes);
        mix(k.gateQuant); mix(k.upQuant); mix(k.downQuant);
        mix(k.gateDtype); mix(k.upDtype); mix(k.downDtype);
        return h;
    }
};

static constexpr uint8_t kMaxHeat = 15;

struct SlotMeta {
    bool valid = false;
    int64_t expertKey = -1;
    uint8_t heat = 0;             // 4-bit saturated frequency-decaying CLOCK heat (0..15)
    int leaseCount = 0;
    bool loadedByPrefetch = false;
    bool touchedByDemand = false;
    bool disabled = false;        // set when temporarily released under memory pressure
    bool everExecutedOnDevice = false;
};

struct SizeClassPool {
    SizeClassKey key;
    int64_t expertTotalBytes = 0;
    int totalExpertsInClass = 0;
    int layerCount = 0;

    // Tier-0 (Device: VRAM / Unified / Aligned CPU RAM)
    int capacityDeviceSlots = 0;
    int activeDeviceSlots = 0;
    uint8_t* devGatePool = nullptr;
    uint8_t* devUpPool = nullptr;
    uint8_t* devDownPool = nullptr;
    std::unique_ptr<NDArray> devGateView;
    std::unique_ptr<NDArray> devUpView;
    std::unique_ptr<NDArray> devDownView;
    std::vector<SlotMeta> devSlots;
    std::unordered_map<int64_t, int> devExpertToSlot;
    int devClockHand = 0;

    // Tier-1 (Pinned Host RAM warm cache — used in DISCRETE_3TIER)
    int capacityHostSlots = 0;
    uint8_t* hostGatePool = nullptr;
    uint8_t* hostUpPool = nullptr;
    uint8_t* hostDownPool = nullptr;
    std::vector<SlotMeta> hostSlots;
    std::unordered_map<int64_t, int> hostExpertToSlot;
    int hostClockHand = 0;

    // Scratch pinned staging buffer for direct-to-VRAM SSD load when capacityHostSlots == 0
    uint8_t* stagingGate = nullptr;
    uint8_t* stagingUp = nullptr;
    uint8_t* stagingDown = nullptr;
    int stagingSlots = 0;
};

struct RegisteredLayer {
    ExpertLayerDescriptor desc;
    int classIdx = -1;
    ShardFd* gatePrimary = nullptr;
    ShardFd* gateMirror = nullptr;
    ShardFd* upPrimary = nullptr;
    ShardFd* upMirror = nullptr;
    ShardFd* downPrimary = nullptr;
    ShardFd* downMirror = nullptr;
    std::vector<std::atomic<uint64_t>> routeCounts;
    bool countsInitialized = false;
};

// Build a non-owning NDArray view over a pre-allocated piece pool ([capacitySlots, rows, dim2]).
std::unique_ptr<NDArray> makePoolView(void* poolPtr, bool isCudaDevicePtr,
                                      int capacitySlots, int64_t rows, int64_t rowBytes,
                                      int quantType, DataType dtype, LaunchContext* ctx) {
    if (poolPtr == nullptr || capacitySlots <= 0) return nullptr;
    const DataType viewDtype = (quantType >= 0) ? DataType::UINT8 : dtype;
    const int64_t elemWidth = static_cast<int64_t>(DataTypeUtils::sizeOf(viewDtype));
    const int64_t dim2 = (quantType >= 0) ? rowBytes : (rowBytes / std::max<int64_t>(1, elemWidth));
    std::vector<LongType> shape = {static_cast<LongType>(capacitySlots),
                                   static_cast<LongType>(rows),
                                   static_cast<LongType>(dim2)};
    const size_t totalBytes = static_cast<size_t>(capacitySlots) * static_cast<size_t>(rows) * static_cast<size_t>(rowBytes);
    auto* shapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(viewDtype, 'c', shape);

    DataBuffer* db = nullptr;
    if (isCudaDevicePtr) {
        db = new DataBuffer(nullptr, poolPtr, totalBytes, viewDtype, false, false, nullptr);
        db->writeSpecial();
    } else {
        db = new DataBuffer(poolPtr, nullptr, totalBytes, viewDtype, false, false, nullptr);
        db->writePrimary();
    }
    return std::unique_ptr<NDArray>(new NDArray(db, shapeInfo, ctx, 0, true));
}

}  // namespace

// ---------------------------------------------------------------------------
// ExpertStreamStore::Impl
// ---------------------------------------------------------------------------
struct ExpertStreamStore::Impl {
    ExpertStreamConfig config;
    std::unique_ptr<ExpertDeviceBackend> backend;
    ExpertTierMode effectiveTier = ExpertTierMode::CPU_2TIER;
    bool finalized = false;

    mutable std::mutex metaMu;
    std::mutex execMu;
    std::unordered_map<int, std::unique_ptr<RegisteredLayer>> layers;
    std::vector<std::unique_ptr<SizeClassPool>> classes;
    std::unordered_map<std::string, std::unique_ptr<ShardFd>> shardFds;
    ExpertIoEngine ioEngine;

    // Active token row limit for padded fixed-chunk prefill (<= 0 disables limiting)
    std::atomic<int> activeTokenLimit{-1};

    // Persistent reusable scratch buffers for executeLayer / executeWave (guarded by execMu)
    int64_t* hostIdxPinned = nullptr;
    size_t hostIdxCap = 0;
    int32_t* hostIdx32Pinned = nullptr;
    size_t hostIdx32Cap = 0;
    int64_t* hitRemapHost = nullptr;
    void* hitRemapDev = nullptr;
    size_t hitRemapCap = 0;
    int64_t* missRemapHost = nullptr;
    void* missRemapDev = nullptr;
    size_t missRemapCap = 0;
    void* accumTmpDev = nullptr;
    size_t accumTmpCapBytes = 0;
    std::vector<int> scratchExpertToSlot;

    // Live telemetry counters
    std::atomic<int64_t> tier0Hits{0};
    std::atomic<int64_t> tier1HostHits{0};
    std::atomic<int64_t> tier2SsdMisses{0};
    std::atomic<int64_t> ssdBytesRead{0};
    std::atomic<int64_t> hostH2dBytes{0};
    std::atomic<int64_t> ssdReadMicros{0};
    std::atomic<int64_t> h2dTransferMicros{0};
    std::atomic<int64_t> prefetchLoads{0};
    std::atomic<int64_t> prefetchHits{0};
    std::atomic<int64_t> carSubstitutions{0};
    std::atomic<int64_t> overlapWaves{0};
    std::atomic<int64_t> multiWaveSplits{0};
    std::atomic<int64_t> decodeTokensSinceFlush{0};
    int64_t totalDevicePoolBytes = 0;
    int64_t totalHostPoolBytes = 0;
    int64_t releasedDeviceBytes = 0;

    explicit Impl(const ExpertStreamConfig& cfg) : config(cfg) {
#if defined(SD_CUDA)
        backend = createCudaExpertDeviceBackend();
#else
        backend = std::unique_ptr<ExpertDeviceBackend>(new CpuExpertDeviceBackend());
#endif
    }

    ~Impl() {
        if (config.autoHistogram && !config.histogramPath.empty() && finalized) {
            saveHistogram(config.histogramPath);
        }
        ioEngine.shutdown();
        freePools();
    }

    void freeScratchBuffers() {
        const bool unified = (effectiveTier == ExpertTierMode::UNIFIED_2TIER);
        if (hostIdxPinned != nullptr) {
            backend->freePinnedHost(hostIdxPinned);
            hostIdxPinned = nullptr;
            hostIdxCap = 0;
        }
        if (hostIdx32Pinned != nullptr) {
            backend->freePinnedHost(hostIdx32Pinned);
            hostIdx32Pinned = nullptr;
            hostIdx32Cap = 0;
        }
        if (hitRemapHost != nullptr) {
            backend->freePinnedHost(hitRemapHost);
            hitRemapHost = nullptr;
        }
        if (hitRemapDev != nullptr) {
            backend->freeDevice(hitRemapDev, unified, config.deviceId);
            hitRemapDev = nullptr;
        }
        hitRemapCap = 0;
        if (missRemapHost != nullptr) {
            backend->freePinnedHost(missRemapHost);
            missRemapHost = nullptr;
        }
        if (missRemapDev != nullptr) {
            backend->freeDevice(missRemapDev, unified, config.deviceId);
            missRemapDev = nullptr;
        }
        missRemapCap = 0;
        if (accumTmpDev != nullptr) {
            backend->freeDevice(accumTmpDev, unified, config.deviceId);
            accumTmpDev = nullptr;
            accumTmpCapBytes = 0;
        }
        scratchExpertToSlot.clear();
    }

    bool ensureHostIdxScratch(size_t needSlots, bool need32) {
        if (needSlots > hostIdxCap) {
            size_t newCap = std::max<size_t>(needSlots, std::max<size_t>(64, hostIdxCap * 2));
            if (hostIdxPinned != nullptr) {
                backend->freePinnedHost(hostIdxPinned);
                hostIdxPinned = nullptr;
                hostIdxCap = 0;
            }
            hostIdxPinned = static_cast<int64_t*>(backend->allocatePinnedHost(newCap * sizeof(int64_t)));
            if (hostIdxPinned == nullptr) return false;
            hostIdxCap = newCap;
        }
        if (need32 && needSlots > hostIdx32Cap) {
            size_t newCap = std::max<size_t>(needSlots, std::max<size_t>(64, hostIdx32Cap * 2));
            if (hostIdx32Pinned != nullptr) {
                backend->freePinnedHost(hostIdx32Pinned);
                hostIdx32Pinned = nullptr;
                hostIdx32Cap = 0;
            }
            hostIdx32Pinned = static_cast<int32_t*>(backend->allocatePinnedHost(newCap * sizeof(int32_t)));
            if (hostIdx32Pinned == nullptr) return false;
            hostIdx32Cap = newCap;
        }
        return true;
    }

    bool ensureRemapScratch(size_t needSlots) {
        const bool isCuda = backend->isCuda();
        const bool unified = (effectiveTier == ExpertTierMode::UNIFIED_2TIER);
        if (needSlots > hitRemapCap) {
            size_t newCap = std::max<size_t>(needSlots, std::max<size_t>(64, hitRemapCap * 2));
            if (hitRemapHost != nullptr) { backend->freePinnedHost(hitRemapHost); hitRemapHost = nullptr; }
            if (hitRemapDev != nullptr) { backend->freeDevice(hitRemapDev, unified, config.deviceId); hitRemapDev = nullptr; }
            hitRemapCap = 0;
            hitRemapHost = static_cast<int64_t*>(backend->allocatePinnedHost(newCap * sizeof(int64_t)));
            if (hitRemapHost == nullptr) return false;
            if (isCuda) {
                hitRemapDev = backend->allocateDevice(newCap * sizeof(int64_t), unified, config.deviceId);
                if (hitRemapDev == nullptr) return false;
            }
            hitRemapCap = newCap;
        }
        if (needSlots > missRemapCap) {
            size_t newCap = std::max<size_t>(needSlots, std::max<size_t>(64, missRemapCap * 2));
            if (missRemapHost != nullptr) { backend->freePinnedHost(missRemapHost); missRemapHost = nullptr; }
            if (missRemapDev != nullptr) { backend->freeDevice(missRemapDev, unified, config.deviceId); missRemapDev = nullptr; }
            missRemapCap = 0;
            missRemapHost = static_cast<int64_t*>(backend->allocatePinnedHost(newCap * sizeof(int64_t)));
            if (missRemapHost == nullptr) return false;
            if (isCuda) {
                missRemapDev = backend->allocateDevice(newCap * sizeof(int64_t), unified, config.deviceId);
                if (missRemapDev == nullptr) return false;
            }
            missRemapCap = newCap;
        }
        return true;
    }

    bool ensureAccumScratch(size_t needBytes) {
        if (needBytes <= accumTmpCapBytes && accumTmpDev != nullptr) return true;
        const bool unified = (effectiveTier == ExpertTierMode::UNIFIED_2TIER);
        size_t newCap = std::max<size_t>(needBytes, std::max<size_t>(4096, accumTmpCapBytes * 2));
        if (accumTmpDev != nullptr) {
            backend->freeDevice(accumTmpDev, unified, config.deviceId);
            accumTmpDev = nullptr;
            accumTmpCapBytes = 0;
        }
        accumTmpDev = backend->allocateDevice(newCap, unified, config.deviceId);
        if (accumTmpDev == nullptr) return false;
        accumTmpCapBytes = newCap;
        return true;
    }

    void freePools() {
        freeScratchBuffers();
        const bool unified = (effectiveTier == ExpertTierMode::UNIFIED_2TIER);
        for (auto& cls : classes) {
            cls->devGateView.reset();
            cls->devUpView.reset();
            cls->devDownView.reset();
            if (cls->devGatePool) backend->freeDevice(cls->devGatePool, unified, config.deviceId);
            if (cls->devUpPool) backend->freeDevice(cls->devUpPool, unified, config.deviceId);
            if (cls->devDownPool) backend->freeDevice(cls->devDownPool, unified, config.deviceId);
            if (cls->hostGatePool) backend->freePinnedHost(cls->hostGatePool);
            if (cls->hostUpPool) backend->freePinnedHost(cls->hostUpPool);
            if (cls->hostDownPool) backend->freePinnedHost(cls->hostDownPool);
            if (cls->stagingGate) backend->freePinnedHost(cls->stagingGate);
            if (cls->stagingUp) backend->freePinnedHost(cls->stagingUp);
            if (cls->stagingDown) backend->freePinnedHost(cls->stagingDown);
        }
        classes.clear();
        shardFds.clear();
        totalDevicePoolBytes = 0;
        totalHostPoolBytes = 0;
    }

    ShardFd* openOrGetShard(const std::string& path) {
        if (path.empty()) return nullptr;
        auto it = shardFds.find(path);
        if (it != shardFds.end()) return it->second.get();
        auto fd = std::unique_ptr<ShardFd>(new ShardFd());
        if (!fd->openFile(path, config.useODirect)) {
            return nullptr;
        }
        ShardFd* raw = fd.get();
        shardFds.emplace(path, std::move(fd));
        return raw;
    }

    ShardFd* tryOpenMirror(const ExpertPieceDescriptor& piece) {
        std::string mPath = piece.mirrorPath;
        if (mPath.empty() && !config.mirrorDir.empty() && !piece.shardPath.empty()) {
            mPath = config.mirrorDir;
            if (!mPath.empty() && mPath.back() != '/' && mPath.back() != '\\') {
                mPath.push_back('/');
            }
            mPath += basenameOf(piece.shardPath);
        }
        if (mPath.empty() || mPath == piece.shardPath) return nullptr;
        return openOrGetShard(mPath);
    }

    static SizeClassKey keyForLayer(const ExpertLayerDescriptor& d) {
        SizeClassKey k;
        k.fusedGateUp = d.fusedGateUp;
        k.gateBytes = d.fusedGateUp ? 0 : d.gate.pieceBytes;
        k.upBytes = d.up.pieceBytes;
        k.downBytes = d.down.pieceBytes;
        k.gateRows = d.fusedGateUp ? 0 : d.gate.rows;
        k.gateRowBytes = d.fusedGateUp ? 0 : d.gate.rowBytes;
        k.upRows = d.up.rows;
        k.upRowBytes = d.up.rowBytes;
        k.downRows = d.down.rows;
        k.downRowBytes = d.down.rowBytes;
        k.gateQuant = d.fusedGateUp ? -1 : d.gate.quantType;
        k.upQuant = d.up.quantType;
        k.downQuant = d.down.quantType;
        k.gateDtype = d.fusedGateUp ? 0 : static_cast<int>(d.gate.dataType);
        k.upDtype = static_cast<int>(d.up.dataType);
        k.downDtype = static_cast<int>(d.down.dataType);
        return k;
    }

    bool finalizeLayout() {
        std::lock_guard<std::mutex> lk(metaMu);
        if (finalized) return true;
        if (layers.empty()) return false;

        // Resolve effective tier mode
        if (config.tierMode == ExpertTierMode::AUTO) {
            if (backend->isCuda()) {
                effectiveTier = backend->isUnifiedMemory(config.deviceId)
                                    ? ExpertTierMode::UNIFIED_2TIER
                                    : ExpertTierMode::DISCRETE_3TIER;
            } else {
                effectiveTier = ExpertTierMode::CPU_2TIER;
            }
        } else if (!backend->isCuda() && config.tierMode != ExpertTierMode::CPU_2TIER) {
            effectiveTier = ExpertTierMode::CPU_2TIER;
        } else {
            effectiveTier = config.tierMode;
        }

        // Open shards + group layers into size classes
        std::unordered_map<SizeClassKey, int, SizeClassKeyHash> classMap;
        bool anyMirror = false;
        ShardFd* firstShard = nullptr;
        int64_t totalColdBytes = 0;

        for (auto& kv : layers) {
            RegisteredLayer& rl = *kv.second;
            const auto& d = rl.desc;
            if (!d.fusedGateUp) {
                rl.gatePrimary = openOrGetShard(d.gate.shardPath);
                if (rl.gatePrimary == nullptr) return false;
                rl.gateMirror = tryOpenMirror(d.gate);
                if (rl.gateMirror != nullptr) anyMirror = true;
                if (firstShard == nullptr) firstShard = rl.gatePrimary;
            }
            rl.upPrimary = openOrGetShard(d.up.shardPath);
            rl.downPrimary = openOrGetShard(d.down.shardPath);
            if (rl.upPrimary == nullptr || rl.downPrimary == nullptr) return false;
            rl.upMirror = tryOpenMirror(d.up);
            rl.downMirror = tryOpenMirror(d.down);
            if (rl.upMirror != nullptr || rl.downMirror != nullptr) anyMirror = true;
            if (firstShard == nullptr) firstShard = rl.upPrimary;

            SizeClassKey ck = keyForLayer(d);
            auto cit = classMap.find(ck);
            if (cit == classMap.end()) {
                int cidx = static_cast<int>(classes.size());
                auto pool = std::unique_ptr<SizeClassPool>(new SizeClassPool());
                pool->key = ck;
                pool->expertTotalBytes = ck.gateBytes + ck.upBytes + ck.downBytes;
                classes.push_back(std::move(pool));
                classMap.emplace(ck, cidx);
                rl.classIdx = cidx;
            } else {
                rl.classIdx = cit->second;
            }
            auto& pool = *classes[static_cast<size_t>(rl.classIdx)];
            pool.layerCount += 1;
            pool.totalExpertsInClass += d.numExperts;
            totalColdBytes += static_cast<int64_t>(d.numExperts) * pool.expertTotalBytes;

            rl.routeCounts = std::vector<std::atomic<uint64_t>>(static_cast<size_t>(std::max(1, d.numExperts)));
            for (auto& c : rl.routeCounts) c.store(0, std::memory_order_relaxed);
            rl.countsInitialized = true;
        }

        const bool useHostTier = (effectiveTier == ExpertTierMode::DISCRETE_3TIER && config.hostCacheBytes > 0);
        const bool isCudaDev = (effectiveTier == ExpertTierMode::DISCRETE_3TIER || effectiveTier == ExpertTierMode::UNIFIED_2TIER);
        const bool unified = (effectiveTier == ExpertTierMode::UNIFIED_2TIER);
        auto* ctx = LaunchContext::defaultContext();

        // Proportionally budget Tier-0 and Tier-1 slots across size classes
        for (auto& poolPtr : classes) {
            SizeClassPool& pool = *poolPtr;
            if (pool.expertTotalBytes <= 0) return false;
            const double weightShare = totalColdBytes > 0
                ? (static_cast<double>(pool.totalExpertsInClass) * static_cast<double>(pool.expertTotalBytes))
                      / static_cast<double>(totalColdBytes)
                : (1.0 / static_cast<double>(classes.size()));

            int64_t classDevBudget = static_cast<int64_t>(std::floor(static_cast<double>(config.deviceCacheBytes) * weightShare));
            int devSlots = static_cast<int>(classDevBudget / pool.expertTotalBytes);
            devSlots = std::max(1, std::min(devSlots, pool.totalExpertsInClass));
            pool.capacityDeviceSlots = devSlots;
            pool.activeDeviceSlots = devSlots;
            pool.devSlots.resize(static_cast<size_t>(devSlots));

            const size_t gatePoolBytes = static_cast<size_t>(devSlots) * static_cast<size_t>(pool.key.gateBytes);
            const size_t upPoolBytes = static_cast<size_t>(devSlots) * static_cast<size_t>(pool.key.upBytes);
            const size_t downPoolBytes = static_cast<size_t>(devSlots) * static_cast<size_t>(pool.key.downBytes);

            if (!pool.key.fusedGateUp) {
                pool.devGatePool = static_cast<uint8_t*>(backend->allocateDevice(gatePoolBytes, unified, config.deviceId));
                if (pool.devGatePool == nullptr) return false;
                pool.devGateView = makePoolView(pool.devGatePool, isCudaDev, devSlots,
                                                pool.key.gateRows, pool.key.gateRowBytes,
                                                pool.key.gateQuant, static_cast<DataType>(pool.key.gateDtype), ctx);
            }
            pool.devUpPool = static_cast<uint8_t*>(backend->allocateDevice(upPoolBytes, unified, config.deviceId));
            pool.devDownPool = static_cast<uint8_t*>(backend->allocateDevice(downPoolBytes, unified, config.deviceId));
            if (pool.devUpPool == nullptr || pool.devDownPool == nullptr) return false;
            pool.devUpView = makePoolView(pool.devUpPool, isCudaDev, devSlots,
                                          pool.key.upRows, pool.key.upRowBytes,
                                          pool.key.upQuant, static_cast<DataType>(pool.key.upDtype), ctx);
            pool.devDownView = makePoolView(pool.devDownPool, isCudaDev, devSlots,
                                            pool.key.downRows, pool.key.downRowBytes,
                                            pool.key.downQuant, static_cast<DataType>(pool.key.downDtype), ctx);
            totalDevicePoolBytes += static_cast<int64_t>(gatePoolBytes + upPoolBytes + downPoolBytes);

            if (useHostTier) {
                int64_t classHostBudget = static_cast<int64_t>(std::floor(static_cast<double>(config.hostCacheBytes) * weightShare));
                int hostSlots = static_cast<int>(classHostBudget / pool.expertTotalBytes);
                hostSlots = std::max(devSlots, std::min(hostSlots, pool.totalExpertsInClass));
                pool.capacityHostSlots = hostSlots;
                pool.hostSlots.resize(static_cast<size_t>(hostSlots));
                const size_t hGateBytes = static_cast<size_t>(hostSlots) * static_cast<size_t>(pool.key.gateBytes);
                const size_t hUpBytes = static_cast<size_t>(hostSlots) * static_cast<size_t>(pool.key.upBytes);
                const size_t hDownBytes = static_cast<size_t>(hostSlots) * static_cast<size_t>(pool.key.downBytes);
                if (!pool.key.fusedGateUp) {
                    pool.hostGatePool = static_cast<uint8_t*>(backend->allocatePinnedHost(hGateBytes));
                    if (pool.hostGatePool == nullptr) return false;
                }
                pool.hostUpPool = static_cast<uint8_t*>(backend->allocatePinnedHost(hUpBytes));
                pool.hostDownPool = static_cast<uint8_t*>(backend->allocatePinnedHost(hDownBytes));
                if (pool.hostUpPool == nullptr || pool.hostDownPool == nullptr) return false;
                totalHostPoolBytes += static_cast<int64_t>(hGateBytes + hUpBytes + hDownBytes);
            } else if (effectiveTier == ExpertTierMode::DISCRETE_3TIER) {
                // No Tier-1 warm host cache requested, allocate small pinned staging slots for DMA
                pool.stagingSlots = std::min(devSlots, 16);
                if (!pool.key.fusedGateUp) {
                    pool.stagingGate = static_cast<uint8_t*>(backend->allocatePinnedHost(
                        static_cast<size_t>(pool.stagingSlots) * static_cast<size_t>(pool.key.gateBytes)));
                }
                pool.stagingUp = static_cast<uint8_t*>(backend->allocatePinnedHost(
                    static_cast<size_t>(pool.stagingSlots) * static_cast<size_t>(pool.key.upBytes)));
                pool.stagingDown = static_cast<uint8_t*>(backend->allocatePinnedHost(
                    static_cast<size_t>(pool.stagingSlots) * static_cast<size_t>(pool.key.downBytes)));
            }
        }

        ioEngine.start(config.useIoUring, anyMirror, config.apstKeepAlive, firstShard);
        finalized = true;
        return true;
    }

    // Select a CLOCK eviction victim from unleased, non-disabled slots (caller holds metaMu).
    int selectVictimLocked(std::vector<SlotMeta>& slots, int& clockHand, int limit) {
        if (limit <= 0) return -1;
        // Prefer an invalid (empty) slot first
        for (int i = 0; i < limit; ++i) {
            int idx = (clockHand + i) % limit;
            if (!slots[static_cast<size_t>(idx)].disabled
                && !slots[static_cast<size_t>(idx)].valid
                && slots[static_cast<size_t>(idx)].leaseCount == 0) {
                clockHand = (idx + 1) % limit;
                return idx;
            }
        }
        // Scan-resistant multi-bit frequency-decaying CLOCK sweep:
        // Pass 0 recycles any unleased heat==0 (wide-prefill / unconsumed prefetch) slot WITHOUT
        // decaying hot decode experts. Passes 1..5 halve heat (15 -> 7 -> 3 -> 1 -> 0) only when
        // all unleased slots are warm (normal decode working-set aging).
        for (int pass = 0; pass < 6; ++pass) {
            for (int i = 0; i < limit; ++i) {
                int idx = (clockHand + i) % limit;
                SlotMeta& sm = slots[static_cast<size_t>(idx)];
                if (sm.disabled || sm.leaseCount > 0) continue;
                if (sm.heat == 0) {
                    clockHand = (idx + 1) % limit;
                    return idx;
                }
                if (pass > 0) {
                    sm.heat >>= 1;
                }
            }
        }
        return -1;
    }

    void evictSlotLocked(std::vector<SlotMeta>& slots,
                         std::unordered_map<int64_t, int>& map,
                         int slotIdx) {
        SlotMeta& sm = slots[static_cast<size_t>(slotIdx)];
        if (sm.valid) {
            auto it = map.find(sm.expertKey);
            if (it != map.end() && it->second == slotIdx) {
                map.erase(it);
            }
            sm.valid = false;
            sm.expertKey = -1;
            sm.heat = 0;
            sm.loadedByPrefetch = false;
            sm.touchedByDemand = false;
        }
    }

    void appendExpertReadSegments(const RegisteredLayer& rl, int expertIdx,
                                  uint8_t* dstGate, uint8_t* dstUp, uint8_t* dstDown,
                                  bool useMirror, std::vector<ReadSegment>& out) const {
        const auto& d = rl.desc;
        if (!d.fusedGateUp && dstGate != nullptr && d.gate.pieceBytes > 0) {
            ReadSegment s;
            s.primaryShard = rl.gatePrimary;
            s.mirrorShard = rl.gateMirror;
            s.fileOffset = d.gate.baseOffsetBytes + static_cast<int64_t>(expertIdx) * d.gate.expertStrideBytes;
            s.length = static_cast<size_t>(d.gate.pieceBytes);
            s.dst = dstGate;
            s.useMirror = useMirror;
            out.push_back(s);
        }
        if (dstUp != nullptr && d.up.pieceBytes > 0) {
            ReadSegment s;
            s.primaryShard = rl.upPrimary;
            s.mirrorShard = rl.upMirror;
            s.fileOffset = d.up.baseOffsetBytes + static_cast<int64_t>(expertIdx) * d.up.expertStrideBytes;
            s.length = static_cast<size_t>(d.up.pieceBytes);
            s.dst = dstUp;
            s.useMirror = useMirror;
            out.push_back(s);
        }
        if (dstDown != nullptr && d.down.pieceBytes > 0) {
            ReadSegment s;
            s.primaryShard = rl.downPrimary;
            s.mirrorShard = rl.downMirror;
            s.fileOffset = d.down.baseOffsetBytes + static_cast<int64_t>(expertIdx) * d.down.expertStrideBytes;
            s.length = static_cast<size_t>(d.down.pieceBytes);
            s.dst = dstDown;
            s.useMirror = useMirror;
            out.push_back(s);
        }
    }

    bool shouldRouteToMirror(int layerIdx, int expertIdx, int totalSsdMisses) const {
        if (totalSsdMisses < config.mirrorMinExperts) return false;
        uint32_t h = (static_cast<uint32_t>(layerIdx) * 1315423911u)
                   ^ (static_cast<uint32_t>(expertIdx) * 2654435761u);
        h ^= (h >> 16);
        return static_cast<int>(h % 10000u) >= config.mirrorHeadPpm;
    }

    // Queue async H2D copy for one expert from host pointer(s) into Tier-0 device slot
    bool enqueueSlotH2D(SizeClassPool& pool, int devSlot,
                        const uint8_t* srcGate, const uint8_t* srcUp, const uint8_t* srcDown) {
        bool ok = true;
        if (!pool.key.fusedGateUp && pool.key.gateBytes > 0) {
            ok = ok && backend->copyH2DAsync(
                pool.devGatePool + static_cast<size_t>(devSlot) * static_cast<size_t>(pool.key.gateBytes),
                srcGate, static_cast<size_t>(pool.key.gateBytes), config.deviceId);
        }
        if (pool.key.upBytes > 0) {
            ok = ok && backend->copyH2DAsync(
                pool.devUpPool + static_cast<size_t>(devSlot) * static_cast<size_t>(pool.key.upBytes),
                srcUp, static_cast<size_t>(pool.key.upBytes), config.deviceId);
        }
        if (pool.key.downBytes > 0) {
            ok = ok && backend->copyH2DAsync(
                pool.devDownPool + static_cast<size_t>(devSlot) * static_cast<size_t>(pool.key.downBytes),
                srcDown, static_cast<size_t>(pool.key.downBytes), config.deviceId);
        }
        if (ok) {
            hostH2dBytes.fetch_add(pool.expertTotalBytes, std::memory_order_relaxed);
        }
        return ok;
    }

    // Apply opt-in decode-only bounded Cache-Aware Routing (CAR) on host routing arrays.
    void applyBoundedCarLocked(int layerIdx, SizeClassPool& pool, int numExperts,
                               int64_t numTokens, int topK,
                               int64_t* hostIdx,
                               std::vector<float>& hostWgt,
                               const std::vector<float>& hostProbs) {
        if (hostProbs.size() < static_cast<size_t>(numTokens * numExperts)) return;
        // Collect resident expert IDs for this layer in Tier-0
        std::vector<int> resident;
        resident.reserve(static_cast<size_t>(pool.activeDeviceSlots));
        for (const auto& kv : pool.devExpertToSlot) {
            if (unpackLayer(kv.first) == layerIdx) {
                int s = kv.second;
                if (s >= 0 && s < pool.capacityDeviceSlots && pool.devSlots[static_cast<size_t>(s)].valid) {
                    resident.push_back(unpackExpert(kv.first));
                }
            }
        }
        if (resident.empty()) return;

        for (int64_t t = 0; t < numTokens; ++t) {
            const float* probs = hostProbs.data() + t * numExperts;
            float origWeightSum = 0.0f;
            bool changed = false;
            std::vector<int64_t> chosen(static_cast<size_t>(topK));
            for (int k = 0; k < topK; ++k) {
                chosen[static_cast<size_t>(k)] = hostIdx[static_cast<size_t>(t * topK + k)];
                origWeightSum += hostWgt[static_cast<size_t>(t * topK + k)];
            }

            for (int k = 0; k < topK; ++k) {
                int64_t origE = chosen[static_cast<size_t>(k)];
                if (origE < 0 || origE >= numExperts) continue;
                int64_t ek = packExpertKey(layerIdx, static_cast<int>(origE));
                if (pool.devExpertToSlot.find(ek) != pool.devExpertToSlot.end()) continue;  // already a hit

                const float pOrig = probs[origE];
                if (pOrig <= 0.0f) continue;
                const float tau = (k == 0) ? config.carTau0 : config.carTau;
                const float minAcceptable = pOrig * (1.0f - tau);

                int bestRes = -1;
                float bestProb = minAcceptable;
                for (int re : resident) {
                    if (re < 0 || re >= numExperts) continue;
                    bool dup = false;
                    for (int j = 0; j < topK; ++j) {
                        if (chosen[static_cast<size_t>(j)] == re) { dup = true; break; }
                    }
                    if (dup) continue;
                    float pr = probs[re];
                    if (pr >= bestProb && pr > 0.0f) {
                        bestProb = pr;
                        bestRes = re;
                    }
                }
                if (bestRes >= 0) {
                    chosen[static_cast<size_t>(k)] = bestRes;
                    hostIdx[static_cast<size_t>(t * topK + k)] = bestRes;
                    hostWgt[static_cast<size_t>(t * topK + k)] = bestProb;
                    carSubstitutions.fetch_add(1, std::memory_order_relaxed);
                    changed = true;
                }
            }

            if (changed && origWeightSum > 0.0f) {
                float newSum = 0.0f;
                for (int k = 0; k < topK; ++k) newSum += hostWgt[static_cast<size_t>(t * topK + k)];
                if (newSum > 0.0f) {
                    const float scale = origWeightSum / newSum;
                    for (int k = 0; k < topK; ++k) hostWgt[static_cast<size_t>(t * topK + k)] *= scale;
                }
            }
        }
    }

    struct MissLoadPlan {
        int expertIdx = -1;
        int64_t expertKey = -1;
        int devSlot = -1;
        int hostSlot = -1;     // Tier-1 slot (when DISCRETE_3TIER with host cache)
        int stagingSlot = -1;  // fallback staging slot (when DISCRETE_3TIER without host cache)
        bool tier1Hit = false; // true -> already in hostSlot, only needs H2D
    };

    // Execute one wave of active experts (`waveExperts.size() <= pool.activeDeviceSlots`).
    // If `accumulate` is false, writes directly into `output`; otherwise accumulates into `output`.
    Status executeWave(LaunchContext* context,
                       RegisteredLayer& rl,
                       SizeClassPool& pool,
                       NDArray* x,
                       const int64_t* hostIdx,
                       size_t totalSlots,
                       size_t effectiveSlots,
                       NDArray* topkWeightsForWave,
                       NDArray* output,
                       const std::vector<int>& waveExperts,
                       int64_t numTokens,
                       int topK,
                       int actKind,
                       float clampScale,
                       bool accumulate,
                       bool isDecodeStep) {
        const auto& d = rl.desc;
        const bool discrete3Tier = (effectiveTier == ExpertTierMode::DISCRETE_3TIER);
        const bool hasHostCache = (discrete3Tier && pool.capacityHostSlots > 0);
        const int layerIdx = d.layerIdx;
        const int numExperts = std::max(1, d.numExperts);
        const uint8_t hitBoost = isDecodeStep ? 3 : 1;
        const uint8_t admitHeat = isDecodeStep ? 2 : 0;  // scan-resistant wide-prefill admission

        if (scratchExpertToSlot.size() < static_cast<size_t>(numExperts)) {
            scratchExpertToSlot.assign(static_cast<size_t>(numExperts), -1);
        }

        std::vector<int> hitExperts;
        hitExperts.reserve(waveExperts.size());
        std::vector<MissLoadPlan> misses;
        std::vector<int> leasedDevSlots;
        std::vector<int> leasedHostSlots;
        bool reusedExecutedDeviceSlot = false;

        // 1. Acquire whole-window union leases under metadata lock:
        //    Pass 1 pins ALL Tier-0 hits FIRST so later hits can never be evicted by earlier misses.
        {
            std::lock_guard<std::mutex> lk(metaMu);
            for (int e : waveExperts) {
                int64_t key = packExpertKey(layerIdx, e);
                auto it = pool.devExpertToSlot.find(key);
                if (it != pool.devExpertToSlot.end()) {
                    int s = it->second;
                    SlotMeta& sm = pool.devSlots[static_cast<size_t>(s)];
                    sm.leaseCount++;
                    sm.heat = static_cast<uint8_t>(std::min<int>(kMaxHeat, static_cast<int>(sm.heat) + hitBoost));
                    if (sm.loadedByPrefetch && !sm.touchedByDemand) {
                        prefetchHits.fetch_add(1, std::memory_order_relaxed);
                    }
                    sm.touchedByDemand = true;
                    scratchExpertToSlot[static_cast<size_t>(e)] = s;
                    hitExperts.push_back(e);
                    leasedDevSlots.push_back(s);
                    tier0Hits.fetch_add(1, std::memory_order_relaxed);
                }
            }

            // Pass 2 leases victim Tier-0 slots (and Tier-1 slots in DISCRETE_3TIER) for misses.
            int stagingCursor = 0;
            for (int e : waveExperts) {
                if (scratchExpertToSlot[static_cast<size_t>(e)] >= 0) continue;
                int64_t key = packExpertKey(layerIdx, e);
                int devVictim = selectVictimLocked(pool.devSlots, pool.devClockHand, pool.capacityDeviceSlots);
                if (devVictim < 0) {
                    // Rollback leases and clear flat scratch table
                    for (int he : hitExperts) scratchExpertToSlot[static_cast<size_t>(he)] = -1;
                    for (int s : leasedDevSlots) pool.devSlots[static_cast<size_t>(s)].leaseCount--;
                    for (int s : leasedHostSlots) pool.hostSlots[static_cast<size_t>(s)].leaseCount--;
                    return Status::VALIDATION;
                }
                if (pool.devSlots[static_cast<size_t>(devVictim)].everExecutedOnDevice) {
                    reusedExecutedDeviceSlot = true;
                }
                evictSlotLocked(pool.devSlots, pool.devExpertToSlot, devVictim);
                pool.devSlots[static_cast<size_t>(devVictim)].leaseCount++;
                leasedDevSlots.push_back(devVictim);

                MissLoadPlan plan;
                plan.expertIdx = e;
                plan.expertKey = key;
                plan.devSlot = devVictim;

                if (hasHostCache) {
                    auto hit = pool.hostExpertToSlot.find(key);
                    if (hit != pool.hostExpertToSlot.end()) {
                        int hs = hit->second;
                        pool.hostSlots[static_cast<size_t>(hs)].leaseCount++;
                        SlotMeta& hsm = pool.hostSlots[static_cast<size_t>(hs)];
                        hsm.heat = static_cast<uint8_t>(std::min<int>(kMaxHeat, static_cast<int>(hsm.heat) + hitBoost));
                        leasedHostSlots.push_back(hs);
                        plan.hostSlot = hs;
                        plan.tier1Hit = true;
                        tier1HostHits.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        int hostVictim = selectVictimLocked(pool.hostSlots, pool.hostClockHand, pool.capacityHostSlots);
                        if (hostVictim < 0) {
                            for (int he : hitExperts) scratchExpertToSlot[static_cast<size_t>(he)] = -1;
                            for (int s : leasedDevSlots) pool.devSlots[static_cast<size_t>(s)].leaseCount--;
                            for (int s : leasedHostSlots) pool.hostSlots[static_cast<size_t>(s)].leaseCount--;
                            return Status::VALIDATION;
                        }
                        evictSlotLocked(pool.hostSlots, pool.hostExpertToSlot, hostVictim);
                        pool.hostSlots[static_cast<size_t>(hostVictim)].leaseCount++;
                        leasedHostSlots.push_back(hostVictim);
                        plan.hostSlot = hostVictim;
                        plan.tier1Hit = false;
                        tier2SsdMisses.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    if (discrete3Tier) {
                        plan.stagingSlot = stagingCursor % std::max(1, pool.stagingSlots);
                        stagingCursor++;
                    }
                    tier2SsdMisses.fetch_add(1, std::memory_order_relaxed);
                }
                misses.push_back(plan);
            }
        }

        auto releaseAllLeases = [&]() {
            std::lock_guard<std::mutex> lk(metaMu);
            for (int s : leasedDevSlots) {
                SlotMeta& sm = pool.devSlots[static_cast<size_t>(s)];
                if (sm.leaseCount > 0) sm.leaseCount--;
                sm.everExecutedOnDevice = true;
            }
            for (int s : leasedHostSlots) {
                SlotMeta& sm = pool.hostSlots[static_cast<size_t>(s)];
                if (sm.leaseCount > 0) sm.leaseCount--;
            }
        };

        // Ensure prior compute kernels reading any evicted Tier-0 device slot — or any prior wave's
        // async H2D DMA from hitRemapHost/missRemapHost — have retired before overwriting them.
        if (backend->isCuda() && ((reusedExecutedDeviceSlot && !misses.empty()) || accumulate)) {
            uint32_t dummy = 0;
            if (x != nullptr && x->specialBuffer() != nullptr) {
                backend->copyD2H(&dummy, x->specialBuffer(), std::min<size_t>(sizeof(dummy), x->sizeOfT()), context);
            }
        }

        std::vector<LongType> idxShape;
        idxShape.reserve(static_cast<size_t>(x->rankOf()));
        for (int r = 0; r < x->rankOf() - 1; ++r) idxShape.push_back(x->sizeAt(r));
        idxShape.push_back(static_cast<LongType>(topK));
        auto* idxShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(DataType::INT64, 'c', idxShape);
        const size_t idxBytes = totalSlots * sizeof(int64_t);

        // Zero-allocation helper to invoke moeIndexedFfnExtended with persistent remap buffers.
        auto runMoePass = [&](int64_t* remapHost, void* remapDev, NDArray* dstOut) {
            DataBuffer* slotDb = nullptr;
            if (backend->isCuda()) {
                backend->copyH2DSync(remapDev, remapHost, idxBytes, context);
                slotDb = new DataBuffer(nullptr, remapDev, idxBytes, DataType::INT64, false, false, nullptr);
                slotDb->writeSpecial();
            } else {
                slotDb = new DataBuffer(remapHost, nullptr, idxBytes, DataType::INT64, false, false, nullptr);
                slotDb->writePrimary();
            }
            NDArray slotIdxArr(slotDb, idxShapeInfo, context, 0, true);

#if !defined(SD_VULKAN)
            ops::helpers::moeIndexedFfnExtended(
                context,
                x,
                pool.key.fusedGateUp ? nullptr : pool.devGateView.get(),
                pool.devUpView.get(),
                pool.devDownView.get(),
                &slotIdxArr,
                topkWeightsForWave,
                dstOut,
                actKind,
                clampScale,
                pool.key.gateQuant,
                pool.key.upQuant,
                pool.key.downQuant,
                d.hExp);
#else
            sd_printf("ExpertStreamStore: moeIndexedFfnExtended is not yet implemented for the Vulkan backend.\n", "");
            (void)dstOut;
#endif
        };

        auto runMoePassAccum = [&](int64_t* remapHost, void* remapDev) -> bool {
            const size_t outBytes = static_cast<size_t>(output->lengthOf()) * static_cast<size_t>(output->sizeOfT());
            if (!ensureAccumScratch(outBytes)) return false;
            auto outShape = shapeVecOf(output);
            auto* tmpShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(output->dataType(), 'c', outShape);
            DataBuffer* tmpDb = nullptr;
            if (backend->isCuda()) {
                tmpDb = new DataBuffer(nullptr, accumTmpDev, outBytes, output->dataType(), false, false, nullptr);
                tmpDb->writeSpecial();
            } else {
                tmpDb = new DataBuffer(accumTmpDev, nullptr, outBytes, output->dataType(), false, false, nullptr);
                tmpDb->writePrimary();
            }
            NDArray tmpOut(tmpDb, tmpShapeInfo, context, 0, true);
            runMoePass(remapHost, remapDev, &tmpOut);
            backend->accumulateInto(context, output, &tmpOut);
            return true;
        };

        // 2. Kick off async SSD reads + Tier-1 H2D transfers for misses BEFORE launching hit pass!
        int ssdMissCount = 0;
        for (const auto& m : misses) {
            if (!m.tier1Hit) ++ssdMissCount;
        }

        std::vector<ReadSegment> ssdSegments;
        ssdSegments.reserve(static_cast<size_t>(ssdMissCount) * 3);
        int64_t waveSsdBytes = 0;

        for (const auto& m : misses) {
            if (m.tier1Hit) continue;
            bool useMirror = shouldRouteToMirror(layerIdx, m.expertIdx, ssdMissCount);
            uint8_t* dstGate = nullptr;
            uint8_t* dstUp = nullptr;
            uint8_t* dstDown = nullptr;
            if (hasHostCache) {
                dstGate = pool.hostGatePool ? (pool.hostGatePool + static_cast<size_t>(m.hostSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                dstUp = pool.hostUpPool + static_cast<size_t>(m.hostSlot) * static_cast<size_t>(pool.key.upBytes);
                dstDown = pool.hostDownPool + static_cast<size_t>(m.hostSlot) * static_cast<size_t>(pool.key.downBytes);
            } else if (discrete3Tier) {
                dstGate = pool.stagingGate ? (pool.stagingGate + static_cast<size_t>(m.stagingSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                dstUp = pool.stagingUp + static_cast<size_t>(m.stagingSlot) * static_cast<size_t>(pool.key.upBytes);
                dstDown = pool.stagingDown + static_cast<size_t>(m.stagingSlot) * static_cast<size_t>(pool.key.downBytes);
            } else {
                // UNIFIED_2TIER or CPU_2TIER: SSD io_uring lands directly in Tier-0 slot!
                dstGate = pool.devGatePool ? (pool.devGatePool + static_cast<size_t>(m.devSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                dstUp = pool.devUpPool + static_cast<size_t>(m.devSlot) * static_cast<size_t>(pool.key.upBytes);
                dstDown = pool.devDownPool + static_cast<size_t>(m.devSlot) * static_cast<size_t>(pool.key.downBytes);
            }
            appendExpertReadSegments(rl, m.expertIdx, dstGate, dstUp, dstDown, useMirror, ssdSegments);
            waveSsdBytes += pool.expertTotalBytes;
        }

        auto ssdStart = std::chrono::steady_clock::now();
        std::future<bool> ssdFuture;
        bool launchedSsd = !ssdSegments.empty();
        if (launchedSsd) {
            ssdFuture = ioEngine.submitDemandAsync(std::move(ssdSegments));
        }

        // Immediately enqueue Tier-1 Host-Hit H2D copies asynchronously on h2dStream!
        bool queuedAnyH2D = false;
        auto h2dStart = std::chrono::steady_clock::now();
        if (discrete3Tier) {
            for (const auto& m : misses) {
                if (!m.tier1Hit) continue;
                const uint8_t* srcGate = pool.hostGatePool
                    ? (pool.hostGatePool + static_cast<size_t>(m.hostSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                const uint8_t* srcUp = pool.hostUpPool + static_cast<size_t>(m.hostSlot) * static_cast<size_t>(pool.key.upBytes);
                const uint8_t* srcDown = pool.hostDownPool + static_cast<size_t>(m.hostSlot) * static_cast<size_t>(pool.key.downBytes);
                if (enqueueSlotH2D(pool, m.devSlot, srcGate, srcUp, srcDown)) {
                    queuedAnyH2D = true;
                }
            }
        }

        // 3. PASS 1 (RESIDENT HITS): runs on compute stream IN PARALLEL with SSD + H2D miss transfers!
        const bool hasHits = !hitExperts.empty();
        const bool hasMisses = !misses.empty();
        bool outputWritten = accumulate;

        if (hasHits) {
            if (hasMisses) {
                overlapWaves.fetch_add(1, std::memory_order_relaxed);
            }
            for (size_t i = 0; i < effectiveSlots; ++i) {
                const int64_t e = hostIdx[i];
                hitRemapHost[i] = (e >= 0 && e < numExperts) ? scratchExpertToSlot[static_cast<size_t>(e)] : -1;
            }
            for (size_t i = effectiveSlots; i < totalSlots; ++i) {
                hitRemapHost[i] = -1;
            }
            for (int he : hitExperts) {
                scratchExpertToSlot[static_cast<size_t>(he)] = -1;
            }
            if (!outputWritten) {
                runMoePass(hitRemapHost, hitRemapDev, output);
                outputWritten = true;
            } else {
                if (!runMoePassAccum(hitRemapHost, hitRemapDev)) {
                    releaseAllLeases();
                    return Status::VALIDATION;
                }
            }
        }

        // 4. Complete miss I/O + H2D transfers, publish slots, and launch PASS 2 (MISSES)
        if (hasMisses) {
            bool ssdOk = true;
            if (launchedSsd) {
                ssdOk = ssdFuture.get();
                auto ssdUs = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - ssdStart).count();
                if (ssdOk) {
                    ssdBytesRead.fetch_add(waveSsdBytes, std::memory_order_relaxed);
                    ssdReadMicros.fetch_add(ssdUs, std::memory_order_relaxed);
                }
            }
            if (!ssdOk) {
                releaseAllLeases();
                return Status::VALIDATION;
            }

            // Enqueue H2D copies for newly-read SSD misses in DISCRETE_3TIER
            if (discrete3Tier) {
                for (const auto& m : misses) {
                    if (m.tier1Hit) continue;
                    const uint8_t* srcGate = nullptr;
                    const uint8_t* srcUp = nullptr;
                    const uint8_t* srcDown = nullptr;
                    if (hasHostCache) {
                        srcGate = pool.hostGatePool
                            ? (pool.hostGatePool + static_cast<size_t>(m.hostSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                        srcUp = pool.hostUpPool + static_cast<size_t>(m.hostSlot) * static_cast<size_t>(pool.key.upBytes);
                        srcDown = pool.hostDownPool + static_cast<size_t>(m.hostSlot) * static_cast<size_t>(pool.key.downBytes);
                    } else {
                        srcGate = pool.stagingGate
                            ? (pool.stagingGate + static_cast<size_t>(m.stagingSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                        srcUp = pool.stagingUp + static_cast<size_t>(m.stagingSlot) * static_cast<size_t>(pool.key.upBytes);
                        srcDown = pool.stagingDown + static_cast<size_t>(m.stagingSlot) * static_cast<size_t>(pool.key.downBytes);
                    }
                    if (!enqueueSlotH2D(pool, m.devSlot, srcGate, srcUp, srcDown)) {
                        releaseAllLeases();
                        return Status::VALIDATION;
                    }
                    queuedAnyH2D = true;
                }
                if (queuedAnyH2D) {
                    backend->recordH2DDone(config.deviceId);
                    backend->waitH2DOnStream(context, config.deviceId);
                    auto h2dUs = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - h2dStart).count();
                    h2dTransferMicros.fetch_add(h2dUs, std::memory_order_relaxed);
                }
            }

            // Publish loaded miss slots into cache maps ONLY after all reads & copies succeeded
            {
                std::lock_guard<std::mutex> lk(metaMu);
                for (const auto& m : misses) {
                    SlotMeta& dsm = pool.devSlots[static_cast<size_t>(m.devSlot)];
                    dsm.valid = true;
                    dsm.expertKey = m.expertKey;
                    dsm.heat = admitHeat;
                    dsm.loadedByPrefetch = false;
                    dsm.touchedByDemand = true;
                    pool.devExpertToSlot[m.expertKey] = m.devSlot;
                    scratchExpertToSlot[static_cast<size_t>(m.expertIdx)] = m.devSlot;

                    if (hasHostCache && !m.tier1Hit && m.hostSlot >= 0) {
                        SlotMeta& hsm = pool.hostSlots[static_cast<size_t>(m.hostSlot)];
                        hsm.valid = true;
                        hsm.expertKey = m.expertKey;
                        hsm.heat = admitHeat;
                        hsm.loadedByPrefetch = false;
                        hsm.touchedByDemand = true;
                        pool.hostExpertToSlot[m.expertKey] = m.hostSlot;
                    }
                }
            }

            // Build remapped slot index for misses (hits & padded rows -> -1)
            for (size_t i = 0; i < effectiveSlots; ++i) {
                const int64_t e = hostIdx[i];
                missRemapHost[i] = (e >= 0 && e < numExperts) ? scratchExpertToSlot[static_cast<size_t>(e)] : -1;
            }
            for (size_t i = effectiveSlots; i < totalSlots; ++i) {
                missRemapHost[i] = -1;
            }
            for (const auto& m : misses) {
                scratchExpertToSlot[static_cast<size_t>(m.expertIdx)] = -1;
            }

            if (!outputWritten) {
                runMoePass(missRemapHost, missRemapDev, output);
                outputWritten = true;
            } else {
                if (!runMoePassAccum(missRemapHost, missRemapDev)) {
                    releaseAllLeases();
                    return Status::VALIDATION;
                }
            }
        }

        releaseAllLeases();
        return Status::OK;
    }

    Status executeLayer(LaunchContext* context,
                        int layerIdx,
                        NDArray* x,
                        NDArray* topkIdx,
                        NDArray* topkWeights,
                        NDArray* routerProbsOpt,
                        NDArray* output,
                        int actKind,
                        float clampScale,
                        bool allowCar) {
#if defined(SD_VULKAN)
        (void)context; (void)layerIdx; (void)x; (void)topkIdx; (void)topkWeights;
        (void)routerProbsOpt; (void)output; (void)actKind; (void)clampScale; (void)allowCar;
        sd_printf("ExpertStreamStore: moe_stream_ffn execution is not yet supported on the Vulkan backend.\n", "");
        return Status::VALIDATION;
#endif
        if (!finalized) {
            if (!finalizeLayout()) return Status::VALIDATION;
        }
        RegisteredLayer* rl = nullptr;
        SizeClassPool* pool = nullptr;
        {
            std::lock_guard<std::mutex> lk(metaMu);
            auto it = layers.find(layerIdx);
            if (it == layers.end()) return Status::VALIDATION;
            rl = it->second.get();
            pool = classes[static_cast<size_t>(rl->classIdx)].get();
        }

        std::lock_guard<std::mutex> execLk(execMu);

        const LongType dIn = x->sizeAt(-1);
        const LongType numTokens = dIn > 0 ? (x->lengthOf() / dIn) : 0;
        const int topK = static_cast<int>(topkIdx->sizeAt(-1));
        if (numTokens <= 0 || topK <= 0) return Status::OK;

        const int limit = activeTokenLimit.load(std::memory_order_acquire);
        const LongType effectiveTokens = (limit > 0 && static_cast<LongType>(limit) < numTokens)
            ? static_cast<LongType>(limit)
            : numTokens;
        const size_t totalSlots = static_cast<size_t>(numTokens) * static_cast<size_t>(topK);
        const size_t effectiveSlots = static_cast<size_t>(effectiveTokens) * static_cast<size_t>(topK);
        const bool isInt64Idx = (topkIdx->dataType() == DataType::INT64);

        if (!ensureHostIdxScratch(totalSlots, !isInt64Idx) || !ensureRemapScratch(totalSlots)) {
            return Status::VALIDATION;
        }

        if (backend->isCuda()) {
            NDArray::prepareSpecialUse({}, {topkIdx});
            if (isInt64Idx) {
                if (!backend->copyD2H(hostIdxPinned, topkIdx->specialBuffer(), effectiveSlots * sizeof(int64_t), context)) {
                    return Status::VALIDATION;
                }
            } else {
                if (!backend->copyD2H(hostIdx32Pinned, topkIdx->specialBuffer(), effectiveSlots * sizeof(int32_t), context)) {
                    return Status::VALIDATION;
                }
                for (size_t i = 0; i < effectiveSlots; ++i) hostIdxPinned[i] = static_cast<int64_t>(hostIdx32Pinned[i]);
            }
        } else {
            NDArray::preparePrimaryUse({}, {topkIdx});
            if (isInt64Idx) {
                std::memcpy(hostIdxPinned, topkIdx->buffer(), effectiveSlots * sizeof(int64_t));
            } else {
                const auto* p32 = static_cast<const int32_t*>(topkIdx->buffer());
                for (size_t i = 0; i < effectiveSlots; ++i) hostIdxPinned[i] = static_cast<int64_t>(p32[i]);
            }
        }
        for (size_t i = effectiveSlots; i < totalSlots; ++i) {
            hostIdxPinned[i] = -1;
        }

        const bool isDecodeStep = (effectiveTokens <= static_cast<LongType>(std::max(1, config.carMaxTokens)));

        // Opt-in decode-only bounded Cache-Aware Routing (prefill always stays 100% exact)
        NDArray* effectiveWeights = topkWeights;
        std::unique_ptr<NDArray> carWeightsOwned;
        if (config.carEnabled && allowCar && routerProbsOpt != nullptr
            && effectiveTokens == numTokens
            && numTokens <= static_cast<LongType>(config.carMaxTokens)) {
            const int numExperts = rl->desc.numExperts;
            std::vector<float> hostWgt(totalSlots, 0.0f);
            std::vector<float> hostProbs(static_cast<size_t>(numTokens) * static_cast<size_t>(numExperts), 0.0f);

            auto pullFloats = [&](NDArray* arr, std::vector<float>& dst) -> bool {
                const size_t n = dst.size();
                if (arr->dataType() == DataType::FLOAT32) {
                    if (backend->isCuda()) {
                        NDArray::prepareSpecialUse({}, {arr});
                        return backend->copyD2H(dst.data(), arr->specialBuffer(), n * sizeof(float), context);
                    }
                    NDArray::preparePrimaryUse({}, {arr});
                    std::memcpy(dst.data(), arr->buffer(), n * sizeof(float));
                    return true;
                }
                // Cast HALF/BF16/DOUBLE cleanly on host
                const size_t rawBytes = n * static_cast<size_t>(arr->sizeOfT());
                std::vector<uint8_t> raw(rawBytes);
                if (backend->isCuda()) {
                    NDArray::prepareSpecialUse({}, {arr});
                    if (!backend->copyD2H(raw.data(), arr->specialBuffer(), rawBytes, context)) return false;
                } else {
                    NDArray::preparePrimaryUse({}, {arr});
                    std::memcpy(raw.data(), arr->buffer(), rawBytes);
                }
                if (arr->dataType() == DataType::HALF) {
                    const auto* p = reinterpret_cast<const float16*>(raw.data());
                    for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(p[i]);
                } else if (arr->dataType() == DataType::BFLOAT16) {
                    const auto* p = reinterpret_cast<const bfloat16*>(raw.data());
                    for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(p[i]);
                } else if (arr->dataType() == DataType::DOUBLE) {
                    const auto* p = reinterpret_cast<const double*>(raw.data());
                    for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(p[i]);
                }
                return true;
            };

            if (pullFloats(topkWeights, hostWgt) && pullFloats(routerProbsOpt, hostProbs)) {
                int64_t beforeSubs = carSubstitutions.load(std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(metaMu);
                    applyBoundedCarLocked(layerIdx, *pool, numExperts, numTokens, topK, hostIdxPinned, hostWgt, hostProbs);
                }
                if (carSubstitutions.load(std::memory_order_relaxed) > beforeSubs) {
                    auto wgtShape = shapeVecOf(topkWeights);
                    carWeightsOwned.reset(new NDArray('c', wgtShape, DataType::FLOAT32, context));
                    if (backend->isCuda()) {
                        backend->copyH2DSync(carWeightsOwned->specialBuffer(), hostWgt.data(),
                                             hostWgt.size() * sizeof(float), context);
                        carWeightsOwned->tickWriteDevice();
                    } else {
                        std::memcpy(carWeightsOwned->buffer(), hostWgt.data(), hostWgt.size() * sizeof(float));
                        carWeightsOwned->tickWriteHost();
                    }
                    effectiveWeights = carWeightsOwned.get();
                }
            }
        }

        // Deduplicate active experts over [0, effectiveSlots) only and record auto-histogram decode counts
        const int numExperts = rl->desc.numExperts;
        std::vector<int> uniqueActive;
        std::vector<uint8_t> seen(static_cast<size_t>(std::max(1, numExperts)), 0);
        const bool recordDecodeHist = (config.autoHistogram && isDecodeStep && effectiveTokens == numTokens);
        for (size_t i = 0; i < effectiveSlots; ++i) {
            const int64_t e = hostIdxPinned[i];
            if (e < 0 || e >= numExperts) continue;
            if (recordDecodeHist && rl->countsInitialized) {
                rl->routeCounts[static_cast<size_t>(e)].fetch_add(1, std::memory_order_relaxed);
            }
            if (!seen[static_cast<size_t>(e)]) {
                seen[static_cast<size_t>(e)] = 1;
                uniqueActive.push_back(static_cast<int>(e));
            }
        }
        if (recordDecodeHist && !config.histogramPath.empty() && config.autoHistogramFlushTokens > 0) {
            int64_t toks = decodeTokensSinceFlush.fetch_add(numTokens, std::memory_order_relaxed) + numTokens;
            if (toks >= config.autoHistogramFlushTokens) {
                decodeTokensSinceFlush.store(0, std::memory_order_relaxed);
                saveHistogram(config.histogramPath);
            }
        }

        if (uniqueActive.empty()) {
            output->nullify();
            return Status::OK;
        }

        int maxWaveCap = 1;
        {
            std::lock_guard<std::mutex> lk(metaMu);
            maxWaveCap = std::max(1, pool->activeDeviceSlots);
        }

        // Fast single-wave path (covers all decode steps and typical prefill)
        if (static_cast<int>(uniqueActive.size()) <= maxWaveCap) {
            return executeWave(context, *rl, *pool, x, hostIdxPinned, totalSlots, effectiveSlots,
                               effectiveWeights, output, uniqueActive, numTokens, topK, actKind,
                               clampScale, false, isDecodeStep);
        }

        // Multi-wave split path (wide prefill where active union > activeDeviceSlots):
        // Put already-resident Tier-0 hits FIRST so Wave 0 gets maximum hits with zero eviction!
        multiWaveSplits.fetch_add(1, std::memory_order_relaxed);
        std::vector<int> ordered;
        ordered.reserve(uniqueActive.size());
        {
            std::lock_guard<std::mutex> lk(metaMu);
            for (int e : uniqueActive) {
                if (pool->devExpertToSlot.find(packExpertKey(layerIdx, e)) != pool->devExpertToSlot.end()) {
                    ordered.push_back(e);
                }
            }
            for (int e : uniqueActive) {
                if (pool->devExpertToSlot.find(packExpertKey(layerIdx, e)) == pool->devExpertToSlot.end()) {
                    ordered.push_back(e);
                }
            }
        }

        bool firstWave = true;
        for (size_t offset = 0; offset < ordered.size(); offset += static_cast<size_t>(maxWaveCap)) {
            size_t end = std::min(ordered.size(), offset + static_cast<size_t>(maxWaveCap));
            std::vector<int> wave(ordered.begin() + static_cast<ptrdiff_t>(offset),
                                  ordered.begin() + static_cast<ptrdiff_t>(end));
            Status st = executeWave(context, *rl, *pool, x, hostIdxPinned, totalSlots, effectiveSlots,
                                    effectiveWeights, output, wave, numTokens, topK, actKind,
                                    clampScale, !firstWave, isDecodeStep);
            if (st != Status::OK) return st;
            firstWave = false;
        }
        return Status::OK;
    }

    int prefetchLayerAsync(int layerIdx, const int* expertIds, int count, int maxLoads) {
        if (!finalized || expertIds == nullptr || count <= 0 || maxLoads <= 0) return 0;
        RegisteredLayer* rl = nullptr;
        SizeClassPool* pool = nullptr;
        const bool discrete3Tier = (effectiveTier == ExpertTierMode::DISCRETE_3TIER);
        const bool hasHostCache = (discrete3Tier && true);

        struct PfJob {
            int expertIdx = -1;
            int64_t key = -1;
            int slot = -1;
            bool intoHost = false;
        };
        std::vector<PfJob> jobs;
        {
            std::lock_guard<std::mutex> lk(metaMu);
            auto it = layers.find(layerIdx);
            if (it == layers.end()) return 0;
            rl = it->second.get();
            pool = classes[static_cast<size_t>(rl->classIdx)].get();
            const bool targetHost = (discrete3Tier && pool->capacityHostSlots > 0);
            (void)hasHostCache;

            for (int i = 0; i < count && static_cast<int>(jobs.size()) < maxLoads; ++i) {
                int e = expertIds[i];
                if (e < 0 || e >= rl->desc.numExperts) continue;
                int64_t key = packExpertKey(layerIdx, e);
                if (pool->devExpertToSlot.find(key) != pool->devExpertToSlot.end()) continue;
                if (targetHost && pool->hostExpertToSlot.find(key) != pool->hostExpertToSlot.end()) continue;

                int victim = targetHost
                    ? selectVictimLocked(pool->hostSlots, pool->hostClockHand, pool->capacityHostSlots)
                    : selectVictimLocked(pool->devSlots, pool->devClockHand, pool->capacityDeviceSlots);
                if (victim < 0) break;

                if (targetHost) {
                    evictSlotLocked(pool->hostSlots, pool->hostExpertToSlot, victim);
                    pool->hostSlots[static_cast<size_t>(victim)].leaseCount++;
                } else {
                    if (pool->devSlots[static_cast<size_t>(victim)].everExecutedOnDevice && backend->isCuda()) {
                        continue;  // Never race an active GPU compute slot during async prefetch
                    }
                    evictSlotLocked(pool->devSlots, pool->devExpertToSlot, victim);
                    pool->devSlots[static_cast<size_t>(victim)].leaseCount++;
                }
                PfJob j;
                j.expertIdx = e;
                j.key = key;
                j.slot = victim;
                j.intoHost = targetHost;
                jobs.push_back(j);
            }
        }

        if (jobs.empty()) return 0;

        int submitted = 0;
        for (const auto& j : jobs) {
            std::vector<ReadSegment> segs;
            uint8_t* dstGate = nullptr;
            uint8_t* dstUp = nullptr;
            uint8_t* dstDown = nullptr;
            if (j.intoHost) {
                dstGate = pool->hostGatePool ? (pool->hostGatePool + static_cast<size_t>(j.slot) * static_cast<size_t>(pool->key.gateBytes)) : nullptr;
                dstUp = pool->hostUpPool + static_cast<size_t>(j.slot) * static_cast<size_t>(pool->key.upBytes);
                dstDown = pool->hostDownPool + static_cast<size_t>(j.slot) * static_cast<size_t>(pool->key.downBytes);
            } else {
                dstGate = pool->devGatePool ? (pool->devGatePool + static_cast<size_t>(j.slot) * static_cast<size_t>(pool->key.gateBytes)) : nullptr;
                dstUp = pool->devUpPool + static_cast<size_t>(j.slot) * static_cast<size_t>(pool->key.upBytes);
                dstDown = pool->devDownPool + static_cast<size_t>(j.slot) * static_cast<size_t>(pool->key.downBytes);
            }
            appendExpertReadSegments(*rl, j.expertIdx, dstGate, dstUp, dstDown, false, segs);
            ioEngine.submitPrefetch(std::move(segs), [this, pool, j](bool ok) {
                std::lock_guard<std::mutex> lk(metaMu);
                auto& slots = j.intoHost ? pool->hostSlots : pool->devSlots;
                auto& map = j.intoHost ? pool->hostExpertToSlot : pool->devExpertToSlot;
                SlotMeta& sm = slots[static_cast<size_t>(j.slot)];
                if (ok) {
                    sm.valid = true;
                    sm.expertKey = j.key;
                    sm.heat = 0;
                    sm.loadedByPrefetch = true;
                    sm.touchedByDemand = false;
                    map[j.key] = j.slot;
                    prefetchLoads.fetch_add(1, std::memory_order_relaxed);
                    ssdBytesRead.fetch_add(pool->expertTotalBytes, std::memory_order_relaxed);
                }
                if (sm.leaseCount > 0) sm.leaseCount--;
            });
            ++submitted;
        }
        return submitted;
    }

    int seedFromHistogram(const std::string& path) {
        if (!finalized) {
            if (!finalizeLayout()) return 0;
        }
        std::vector<std::string> lines;
        if (!readTextFileLines(path, lines)) return 0;

        struct RankedEntry {
            int layer = 0;
            int expert = 0;
            double weight = 0.0;
        };
        std::vector<RankedEntry> entries;
        for (const auto& line : lines) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            RankedEntry re;
            if (iss >> re.layer >> re.expert >> re.weight) {
                entries.push_back(re);
            }
        }
        if (entries.empty()) return 0;
        std::stable_sort(entries.begin(), entries.end(),
                         [](const RankedEntry& a, const RankedEntry& b) { return a.weight > b.weight; });

        const bool discrete3Tier = (effectiveTier == ExpertTierMode::DISCRETE_3TIER);
        int loaded = 0;

        struct SeedItem {
            RegisteredLayer* rl = nullptr;
            SizeClassPool* pool = nullptr;
            int expertIdx = 0;
            int64_t key = 0;
            int devSlot = -1;
            int hostSlot = -1;
            int stagingSlot = -1;
        };
        std::vector<SeedItem> batch;
        std::vector<ReadSegment> segs;

        {
            std::lock_guard<std::mutex> lk(metaMu);
            for (const auto& re : entries) {
                auto lit = layers.find(re.layer);
                if (lit == layers.end()) continue;
                RegisteredLayer* rl = lit->second.get();
                if (re.expert < 0 || re.expert >= rl->desc.numExperts) continue;
                SizeClassPool* pool = classes[static_cast<size_t>(rl->classIdx)].get();
                int64_t key = packExpertKey(re.layer, re.expert);
                if (pool->devExpertToSlot.find(key) != pool->devExpertToSlot.end()) continue;

                // Only fill empty (invalid) Tier-0 slots first, then empty Tier-1 slots
                int freeDev = -1;
                for (int s = 0; s < pool->capacityDeviceSlots; ++s) {
                    if (!pool->devSlots[static_cast<size_t>(s)].disabled
                        && !pool->devSlots[static_cast<size_t>(s)].valid
                        && pool->devSlots[static_cast<size_t>(s)].leaseCount == 0) {
                        freeDev = s;
                        break;
                    }
                }
                int freeHost = -1;
                if (discrete3Tier && pool->capacityHostSlots > 0) {
                    if (pool->hostExpertToSlot.find(key) == pool->hostExpertToSlot.end()) {
                        for (int s = 0; s < pool->capacityHostSlots; ++s) {
                            if (!pool->hostSlots[static_cast<size_t>(s)].valid
                                && pool->hostSlots[static_cast<size_t>(s)].leaseCount == 0) {
                                freeHost = s;
                                break;
                            }
                        }
                    }
                }
                if (freeDev < 0 && freeHost < 0) continue;

                SeedItem item;
                item.rl = rl;
                item.pool = pool;
                item.expertIdx = re.expert;
                item.key = key;
                item.devSlot = freeDev;
                item.hostSlot = freeHost;

                if (freeDev >= 0) {
                    pool->devSlots[static_cast<size_t>(freeDev)].leaseCount++;
                    pool->devSlots[static_cast<size_t>(freeDev)].valid = true;
                    pool->devSlots[static_cast<size_t>(freeDev)].expertKey = key;
                    pool->devExpertToSlot[key] = freeDev;
                }
                if (freeHost >= 0) {
                    pool->hostSlots[static_cast<size_t>(freeHost)].leaseCount++;
                    pool->hostSlots[static_cast<size_t>(freeHost)].valid = true;
                    pool->hostSlots[static_cast<size_t>(freeHost)].expertKey = key;
                    pool->hostExpertToSlot[key] = freeHost;
                }
                batch.push_back(item);
            }
        }

        if (batch.empty()) return 0;

        // Read in bounded chunks so staging stays tiny even without Tier-1 host cache
        constexpr size_t kSeedChunk = 16;
        for (size_t off = 0; off < batch.size(); off += kSeedChunk) {
            size_t end = std::min(batch.size(), off + kSeedChunk);
            segs.clear();
            int chunkCount = static_cast<int>(end - off);
            for (size_t i = off; i < end; ++i) {
                auto& item = batch[i];
                SizeClassPool& pool = *item.pool;
                bool useMirror = shouldRouteToMirror(item.rl->desc.layerIdx, item.expertIdx, chunkCount);
                uint8_t* dstGate = nullptr;
                uint8_t* dstUp = nullptr;
                uint8_t* dstDown = nullptr;
                if (item.hostSlot >= 0) {
                    dstGate = pool.hostGatePool ? (pool.hostGatePool + static_cast<size_t>(item.hostSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                    dstUp = pool.hostUpPool + static_cast<size_t>(item.hostSlot) * static_cast<size_t>(pool.key.upBytes);
                    dstDown = pool.hostDownPool + static_cast<size_t>(item.hostSlot) * static_cast<size_t>(pool.key.downBytes);
                } else if (discrete3Tier) {
                    item.stagingSlot = static_cast<int>((i - off) % static_cast<size_t>(std::max(1, pool.stagingSlots)));
                    dstGate = pool.stagingGate ? (pool.stagingGate + static_cast<size_t>(item.stagingSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                    dstUp = pool.stagingUp + static_cast<size_t>(item.stagingSlot) * static_cast<size_t>(pool.key.upBytes);
                    dstDown = pool.stagingDown + static_cast<size_t>(item.stagingSlot) * static_cast<size_t>(pool.key.downBytes);
                } else {
                    dstGate = pool.devGatePool ? (pool.devGatePool + static_cast<size_t>(item.devSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                    dstUp = pool.devUpPool + static_cast<size_t>(item.devSlot) * static_cast<size_t>(pool.key.upBytes);
                    dstDown = pool.devDownPool + static_cast<size_t>(item.devSlot) * static_cast<size_t>(pool.key.downBytes);
                }
                appendExpertReadSegments(*item.rl, item.expertIdx, dstGate, dstUp, dstDown, useMirror, segs);
            }

            bool ok = ioEngine.submitDemandAsync(std::move(segs)).get();
            if (ok && discrete3Tier) {
                for (size_t i = off; i < end; ++i) {
                    const auto& item = batch[i];
                    if (item.devSlot < 0) continue;
                    SizeClassPool& pool = *item.pool;
                    const uint8_t* srcGate = nullptr;
                    const uint8_t* srcUp = nullptr;
                    const uint8_t* srcDown = nullptr;
                    if (item.hostSlot >= 0) {
                        srcGate = pool.hostGatePool ? (pool.hostGatePool + static_cast<size_t>(item.hostSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                        srcUp = pool.hostUpPool + static_cast<size_t>(item.hostSlot) * static_cast<size_t>(pool.key.upBytes);
                        srcDown = pool.hostDownPool + static_cast<size_t>(item.hostSlot) * static_cast<size_t>(pool.key.downBytes);
                    } else {
                        srcGate = pool.stagingGate ? (pool.stagingGate + static_cast<size_t>(item.stagingSlot) * static_cast<size_t>(pool.key.gateBytes)) : nullptr;
                        srcUp = pool.stagingUp + static_cast<size_t>(item.stagingSlot) * static_cast<size_t>(pool.key.upBytes);
                        srcDown = pool.stagingDown + static_cast<size_t>(item.stagingSlot) * static_cast<size_t>(pool.key.downBytes);
                    }
                    enqueueSlotH2D(pool, item.devSlot, srcGate, srcUp, srcDown);
                }
                backend->syncH2DHost(config.deviceId);
            }

            std::lock_guard<std::mutex> lk(metaMu);
            for (size_t i = off; i < end; ++i) {
                const auto& item = batch[i];
                SizeClassPool& pool = *item.pool;
                if (item.devSlot >= 0) {
                    SlotMeta& sm = pool.devSlots[static_cast<size_t>(item.devSlot)];
                    if (!ok) {
                        evictSlotLocked(pool.devSlots, pool.devExpertToSlot, item.devSlot);
                    } else {
                        sm.heat = 6;
                    }
                    if (sm.leaseCount > 0) sm.leaseCount--;
                }
                if (item.hostSlot >= 0) {
                    SlotMeta& sm = pool.hostSlots[static_cast<size_t>(item.hostSlot)];
                    if (!ok) {
                        evictSlotLocked(pool.hostSlots, pool.hostExpertToSlot, item.hostSlot);
                    } else {
                        sm.heat = 6;
                    }
                    if (sm.leaseCount > 0) sm.leaseCount--;
                }
                if (ok) {
                    ++loaded;
                    ssdBytesRead.fetch_add(pool.expertTotalBytes, std::memory_order_relaxed);
                }
            }
        }
        return loaded;
    }

    bool saveHistogram(const std::string& path) {
        if (path.empty()) return false;
        // Blend existing weights (EMA decay=0.95) with live atomic route counters
        std::unordered_map<int64_t, double> blended;
        {
            std::vector<std::string> lines;
            if (readTextFileLines(path, lines)) {
                for (const auto& line : lines) {
                    if (line.empty() || line[0] == '#') continue;
                    std::istringstream iss(line);
                    int l = 0, e = 0;
                    double w = 0.0;
                    if (iss >> l >> e >> w) {
                        blended[packExpertKey(l, e)] = w * 0.95;
                    }
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(metaMu);
            for (const auto& kv : layers) {
                const RegisteredLayer& rl = *kv.second;
                if (!rl.countsInitialized) continue;
                for (size_t e = 0; e < rl.routeCounts.size(); ++e) {
                    uint64_t c = rl.routeCounts[e].load(std::memory_order_relaxed);
                    if (c > 0) {
                        blended[packExpertKey(rl.desc.layerIdx, static_cast<int>(e))] += static_cast<double>(c);
                    }
                }
            }
        }
        if (blended.empty()) return true;

        std::vector<std::pair<int64_t, double>> sorted(blended.begin(), blended.end());
        std::sort(sorted.begin(), sorted.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });

        std::string tmpPath = path + ".tmp";
#if defined(_WIN32)
        std::wstring wTmp = utf8ToWide(tmpPath);
        std::wstring wDst = utf8ToWide(path);
        FILE* fp = _wfopen(wTmp.c_str(), L"wb");
        if (fp == nullptr) return false;
        std::fprintf(fp, "# DL4J_EXPERT_HISTOGRAM_V1\n");
        for (const auto& kv : sorted) {
            std::fprintf(fp, "%d %d %.4f\n", unpackLayer(kv.first), unpackExpert(kv.first), kv.second);
        }
        std::fflush(fp);
        _commit(_fileno(fp));
        std::fclose(fp);
        return MoveFileExW(wTmp.c_str(), wDst.c_str(),
                           MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
        FILE* fp = std::fopen(tmpPath.c_str(), "wb");
        if (fp == nullptr) return false;
        std::fprintf(fp, "# DL4J_EXPERT_HISTOGRAM_V1\n");
        for (const auto& kv : sorted) {
            std::fprintf(fp, "%d %d %.4f\n", unpackLayer(kv.first), unpackExpert(kv.first), kv.second);
        }
        std::fflush(fp);
#if defined(__APPLE__)
        if (::fcntl(fileno(fp), F_FULLFSYNC) != 0) {
            ::fsync(fileno(fp));
        }
#else
        ::fsync(fileno(fp));
#endif
        std::fclose(fp);
        return std::rename(tmpPath.c_str(), path.c_str()) == 0;
#endif
    }

    int64_t releaseBytes(int64_t bytesToRelease) {
        if (bytesToRelease <= 0) return 0;
        ioEngine.clearPrefetch();
        std::lock_guard<std::mutex> lk(metaMu);
        int64_t released = 0;
        for (auto& poolPtr : classes) {
            SizeClassPool& pool = *poolPtr;
            // Always retain at least 1 active slot per size class so execution remains possible
            for (int s = pool.capacityDeviceSlots - 1; s >= 1 && released < bytesToRelease; --s) {
                SlotMeta& sm = pool.devSlots[static_cast<size_t>(s)];
                if (sm.disabled || sm.leaseCount > 0) continue;
                evictSlotLocked(pool.devSlots, pool.devExpertToSlot, s);
                sm.disabled = true;
                if (pool.activeDeviceSlots > 1) pool.activeDeviceSlots--;
                released += pool.expertTotalBytes;
            }
        }
        releasedDeviceBytes += released;
        return released;
    }

    void restoreCapacity() {
        std::lock_guard<std::mutex> lk(metaMu);
        for (auto& poolPtr : classes) {
            SizeClassPool& pool = *poolPtr;
            for (int s = 0; s < pool.capacityDeviceSlots; ++s) {
                pool.devSlots[static_cast<size_t>(s)].disabled = false;
            }
            pool.activeDeviceSlots = pool.capacityDeviceSlots;
        }
        releasedDeviceBytes = 0;
    }
};

// ---------------------------------------------------------------------------
// Public ExpertStreamStore methods + global store registry
// ---------------------------------------------------------------------------
ExpertStreamStore::ExpertStreamStore(const ExpertStreamConfig& config)
    : _impl(new Impl(config)) {}

ExpertStreamStore::~ExpertStreamStore() = default;

bool ExpertStreamStore::registerLayer(const ExpertLayerDescriptor& desc) {
    std::lock_guard<std::mutex> lk(_impl->metaMu);
    if (_impl->finalized) return false;
    if (desc.numExperts <= 0 || desc.topK <= 0 || desc.hExp <= 0 || desc.dIn <= 0) return false;
    auto rl = std::unique_ptr<RegisteredLayer>(new RegisteredLayer());
    rl->desc = desc;
    _impl->layers[desc.layerIdx] = std::move(rl);
    return true;
}

bool ExpertStreamStore::finalizeLayout() {
    bool ok = _impl->finalizeLayout();
    if (ok && !_impl->config.histogramPath.empty()) {
        _impl->seedFromHistogram(_impl->config.histogramPath);
    }
    return ok;
}

Status ExpertStreamStore::executeLayer(LaunchContext* context,
                                       int layerIdx,
                                       NDArray* x,
                                       NDArray* topkIdx,
                                       NDArray* topkWeights,
                                       NDArray* routerProbsOpt,
                                       NDArray* output,
                                       int actKind,
                                       float clampScale,
                                       bool allowCar) {
    return _impl->executeLayer(context, layerIdx, x, topkIdx, topkWeights, routerProbsOpt,
                               output, actKind, clampScale, allowCar);
}

int ExpertStreamStore::prefetchLayerAsync(int layerIdx, const int* expertIds, int count, int maxLoads) {
    return _impl->prefetchLayerAsync(layerIdx, expertIds, count, maxLoads);
}

int ExpertStreamStore::seedFromHistogram(const std::string& path) {
    return _impl->seedFromHistogram(path);
}

bool ExpertStreamStore::saveHistogram(const std::string& path) {
    return _impl->saveHistogram(path);
}

int64_t ExpertStreamStore::releaseBytes(int64_t bytesToRelease) {
    return _impl->releaseBytes(bytesToRelease);
}

void ExpertStreamStore::restoreCapacity() {
    _impl->restoreCapacity();
}

ExpertStreamStats ExpertStreamStore::getStats() const {
    ExpertStreamStats st{};
    std::lock_guard<std::mutex> lk(_impl->metaMu);
    st.effectiveTierMode = static_cast<int>(_impl->effectiveTier);
    st.ioBackendCode = _impl->ioEngine.ioBackendCode();
    for (const auto& cls : _impl->classes) {
        st.totalDeviceSlots += cls->capacityDeviceSlots;
        st.activeDeviceSlots += cls->activeDeviceSlots;
        st.totalHostSlots += cls->capacityHostSlots;
        st.activeHostSlots += static_cast<int>(cls->hostExpertToSlot.size());
    }
    st.devicePoolBytes = _impl->totalDevicePoolBytes;
    st.hostPoolBytes = _impl->totalHostPoolBytes;
    st.releasedDeviceBytes = _impl->releasedDeviceBytes;
    st.tier0Hits = _impl->tier0Hits.load(std::memory_order_relaxed);
    st.tier1HostHits = _impl->tier1HostHits.load(std::memory_order_relaxed);
    st.tier2SsdMisses = _impl->tier2SsdMisses.load(std::memory_order_relaxed);
    st.ssdBytesRead = _impl->ssdBytesRead.load(std::memory_order_relaxed);
    st.hostH2dBytes = _impl->hostH2dBytes.load(std::memory_order_relaxed);
    st.ssdReadMicros = _impl->ssdReadMicros.load(std::memory_order_relaxed);
    st.h2dTransferMicros = _impl->h2dTransferMicros.load(std::memory_order_relaxed);
    st.prefetchLoads = _impl->prefetchLoads.load(std::memory_order_relaxed);
    st.prefetchHits = _impl->prefetchHits.load(std::memory_order_relaxed);
    st.carSubstitutions = _impl->carSubstitutions.load(std::memory_order_relaxed);
    st.overlapWaves = _impl->overlapWaves.load(std::memory_order_relaxed);
    st.multiWaveSplits = _impl->multiWaveSplits.load(std::memory_order_relaxed);
    st.mirrorRingReads = _impl->ioEngine.mirrorRingReads();
    return st;
}

void ExpertStreamStore::setCarConfig(bool enabled, float tau0, float tau, int maxTokens) {
    std::lock_guard<std::mutex> lk(_impl->metaMu);
    _impl->config.carEnabled = enabled;
    _impl->config.carTau0 = tau0;
    _impl->config.carTau = tau;
    _impl->config.carMaxTokens = std::max(1, maxTokens);
}

void ExpertStreamStore::setActiveTokenLimit(int maxTokens) {
    _impl->activeTokenLimit.store(maxTokens, std::memory_order_release);
}

bool ExpertStreamStore::isFinalized() const {
    std::lock_guard<std::mutex> lk(_impl->metaMu);
    return _impl->finalized;
}

namespace {
std::mutex& registryMutex() {
    static std::mutex mu;
    return mu;
}
std::unordered_map<int64_t, std::shared_ptr<ExpertStreamStore>>& registryMap() {
    static std::unordered_map<int64_t, std::shared_ptr<ExpertStreamStore>> m;
    return m;
}
std::atomic<int64_t>& nextStoreId() {
    static std::atomic<int64_t> id{1};
    return id;
}
}  // namespace

int64_t ExpertStreamStore::registerStore(std::shared_ptr<ExpertStreamStore> store) {
    if (!store) return 0;
    int64_t id = nextStoreId().fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(registryMutex());
    registryMap().emplace(id, std::move(store));
    return id;
}

std::shared_ptr<ExpertStreamStore> ExpertStreamStore::lookupStore(int64_t storeId) {
    std::lock_guard<std::mutex> lk(registryMutex());
    auto& m = registryMap();
    auto it = m.find(storeId);
    return it == m.end() ? nullptr : it->second;
}

bool ExpertStreamStore::unregisterStore(int64_t storeId) {
    std::lock_guard<std::mutex> lk(registryMutex());
    return registryMap().erase(storeId) > 0;
}

}  // namespace execution
}  // namespace sd
