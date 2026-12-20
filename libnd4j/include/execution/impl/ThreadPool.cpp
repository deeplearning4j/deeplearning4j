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

//
// @author raver119@gmail.com
//
#include <execution/ThreadPool.h>
#include <helpers/logger.h>
#include <system/Environment.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LINUX_BUILD
#include <pthread.h>
#include <sched.h>
#endif


namespace samediff {

// this function executed once per thread, it polls functions from queue, and executes them via wrapper
static void executionLoop_(int thread_id, BlockingQueue<CallableWithArguments *> *queue) {
  while (true) {
    // this method blocks until there's something within queue
    auto c = queue->poll();
    switch (c->dimensions()) {
      case 0: {
        c->function_do()(c->threadId(), c->numThreads());
        c->finish();
      } break;
      case 1: {
        auto args = c->arguments();
        c->function_1d()(c->threadId(), args[0], args[1], args[2]);
        c->finish();
      } break;
      case 2: {
        auto args = c->arguments();
        c->function_2d()(c->threadId(), args[0], args[1], args[2], args[3], args[4], args[5]);
        c->finish();
      } break;
      case 3: {
        auto args = c->arguments();
        c->function_3d()(c->threadId(), args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7],
                         args[8]);
        c->finish();
      } break;
      default:
        THROW_EXCEPTION("Don't know what to do with provided Callable");
    }
  }
}

static void executionLoopWithInterface_(int thread_id, CallableInterface *c) {
  while (true) {
    // blocking here until there's something to do
    c->waitForTask();

    // Check if shutdown was requested
    if (c->isShutdown()) {
      break;
    }

    // execute whatever we have
    c->execute();
  }
}

ThreadPool::ThreadPool() {
  _available = sd::Environment::getInstance().maxThreads();
  _teamLimit = _available.load();

  _queues.resize(_available.load());
  _threads.resize(_available.load());
  _interfaces.resize(_available.load());

  // Thread affinity is currently implemented for Linux only (LINUX_BUILD). Worker e is pinned to the e-th CPU this
  // process may run on, wrapping by their number: a process confined to a CPU subset (a cgroup cpuset, taskset) does
  // not own CPUs 0..n-1, and pinning a worker to a CPU outside its set fails. Read before any worker starts, so a
  // failure here leaves nothing to stop.
#ifdef LINUX_BUILD
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(cpu_set_t), &allowed) != 0) {
    const int error = errno;
    const std::string message = "ThreadPool: sched_getaffinity failed: errno " + std::to_string(error) + " (" +
                                std::strerror(error) + ")";
    THROW_EXCEPTION(message.c_str());
  }
  std::vector<int> allowedCpus;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
    if (CPU_ISSET(cpu, &allowed)) allowedCpus.push_back(cpu);
  if (allowedCpus.empty()) THROW_EXCEPTION("ThreadPool: sched_getaffinity reported no CPU this process may run on");
#endif

  // Unwinding out of the constructor with a joinable std::thread member calls std::terminate, and the destructor does
  // not run for a constructor that throws. So whatever fails below (an allocation, a thread that cannot start, an
  // affinity the kernel refuses), every started worker is shut down and joined and what the pool allocated is freed
  // before the exception leaves; getInstance publishes no pool, and its next call constructs again.
  const auto releasePartialPool = [this]() {
    for (CallableInterface* callable : _interfaces)
      if (callable != nullptr) callable->shutdown();
    for (std::thread& thread : _threads)
      if (thread.joinable()) thread.join();
    for (BlockingQueue<CallableWithArguments *>* queue : _queues) delete queue;
    for (CallableInterface* callable : _interfaces) delete callable;
    _queues.clear();
    _interfaces.clear();
    _threads.clear();
    while (!_tickets.empty()) {
      delete _tickets.front();
      _tickets.pop();
    }
  };

  // we're not creating threadpool on aurora
  // creating threads here
  try {
    for (int e = 0; e < _available.load(); e++) {
      _queues[e] = new BlockingQueue<CallableWithArguments *>(2);
      _interfaces[e] = new CallableInterface();
      _threads[e] = std::thread(executionLoopWithInterface_, e, _interfaces[e]);
      _tickets.push(new Ticket());
      // _threads[e] = new std::thread(executionLoop_, e, _queues[e]);

#ifdef LINUX_BUILD
#if defined(__aarch64__)
      // On <=4-core single-cluster ARM64 systems (e.g. Raspberry Pi 4B), hard-pinning workers 0..2
      // to CPUs 0..2 collides with the caller thread 75% of the time at 4T while CPU 3 sits idle,
      // and collides with OpenBLAS/ACL/JVM threads on the exact same 4 cores. Leave workers
      // unpinned so Linux CFS places them on the cores the caller is not occupying.
      const bool pinThreadPoolWorkers = (allowedCpus.size() > 4);
#else
      const bool pinThreadPoolWorkers = true;
#endif
      if (pinThreadPoolWorkers) {
        const int cpu = allowedCpus[static_cast<size_t>(e) % allowedCpus.size()];
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(cpu, &cpuset);
        // pthread_setaffinity_np returns the error number itself (errno is not set). A CPU of the process's own allowed
        // set that the kernel refuses is a real error, never skipped.
        const int rc = pthread_setaffinity_np(_threads[e].native_handle(), sizeof(cpu_set_t), &cpuset);
        if (rc != 0) {
          const std::string message = "ThreadPool: pthread_setaffinity_np(worker " + std::to_string(e) + ", cpu " +
                                      std::to_string(cpu) + ") failed: errno " + std::to_string(rc) + " (" +
                                      std::strerror(rc) + ")";
          THROW_EXCEPTION(message.c_str());
        }
      }
#endif
    }
    //add an extra ticket to minimize the risk of running out of tickets due to race conditions
    _tickets.push(new Ticket());
  } catch (...) {
    releasePartialPool();
    throw;
  }
}

ThreadPool::~ThreadPool() {
  // Signal all threads to shutdown BEFORE destroying anything
  for (size_t e = 0; e < _interfaces.size(); e++) {
    _interfaces[e]->shutdown();
  }

  // Wait for all threads to finish
  for (size_t e = 0; e < _threads.size(); e++) {
    if (_threads[e].joinable()) {
      _threads[e].join();
    }
  }

  // Now it's safe to delete resources
  for (size_t e = 0; e < _queues.size(); e++) {
    delete _queues[e];
    delete _interfaces[e];
  }

  while (!_tickets.empty()) {
    auto t = _tickets.front();
    _tickets.pop();
    delete t;
  }
}

ThreadPool &ThreadPool::getInstance() {
  // Published only after the constructor returns: a constructor that throws (after stopping every worker it started)
  // leaves it null and the next call constructs again. std::call_once's retry after a throw is not relied on
  // (libstdc++ PR 66146). The fast path is one acquire load; the lock is held across the construction.
  static std::atomic<ThreadPool*> instance{nullptr};
  ThreadPool* current = instance.load(std::memory_order_acquire);
  if (current != nullptr) return *current;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  current = instance.load(std::memory_order_relaxed);
  if (current == nullptr) {
    current = new ThreadPool();
    instance.store(current, std::memory_order_release);
  }
  return *current;
}

void ThreadPool::release(int numThreads) { _available += numThreads; }

Ticket *ThreadPool::lendLocked(int numThreads) {
  _available -= numThreads;

  // getting a ticket from the queue
  Ticket *t = _tickets.front();
  _tickets.pop();

  // ticket must contain information about number of threads for the current session
  t->acquiredThreads(numThreads);

  // filling ticket with executable interfaces
  for (size_t e = 0, i = 0; e < _interfaces.size() && i < static_cast<size_t>(numThreads); e++) {
    if (_interfaces[e]->available()) {
      t->attach(i++, _interfaces[e]);
      _interfaces[e]->markUnavailable();
    }
  }
  return t;
}

Ticket *ThreadPool::tryAcquire(int numThreads) {
  if (numThreads <= 0) return nullptr;
  std::unique_lock<std::mutex> lock(_lock);
  // test for both _available and _tickets in order to deal with race conditions caused by the
  // fact that marking threads as available AND releasing tickets does not happen atomically
  if (_available < numThreads || _tickets.empty()) return nullptr;
  return lendLocked(numThreads);
}

int ThreadPool::teamLimit() const { return _teamLimit.load(); }

void ThreadPool::setTeamLimit(int limit) { _teamLimit.store(limit < 1 ? 1 : limit); }

Ticket *ThreadPool::tryAcquireTeam(int members, int &workers) {
  workers = 0;
  if (members < 2) return nullptr;
  std::unique_lock<std::mutex> lock(_lock);
  const int free = _available.load();
  const int lent = static_cast<int>(_threads.size()) - free;
  int wanted = members - 1;
  wanted = std::min(wanted, teamLimit() - 1 - lent);
  wanted = std::min(wanted, free);
  if (wanted <= 0 || _tickets.empty()) return nullptr;
  workers = wanted;
  return lendLocked(wanted);
}

void ThreadPool::release(samediff::Ticket *ticket) {
  // returning ticket back to the queue
  std::unique_lock<std::mutex> lock(_lock);
  _tickets.push(ticket);
}
}  // namespace samediff
