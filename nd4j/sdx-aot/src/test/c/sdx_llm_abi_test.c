/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

/*
 * Model-free C ABI verification test for libsdx_llm (sdx_llm_c.h, ABI v2).
 *
 * Verifies:
 *   1. sdxLlmCreateRuntime / sdxLlmAbiVersion == SDX_LLM_ABI_VERSION (2)
 *   2. sdxLlmGetIsolate + worker pthread sdxLlmAttachThread / sdxLlmDetachThread
 *   3. Thread-local sdxLlmGetLastError isolation across attached isolate threads
 *   4. Clean sdxLlmDestroyRuntime teardown
 */

#include "sdx_llm_c.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  sdx_llm_isolate_t* isolate;
  int ok;
} worker_ctx_t;

static void* worker_main(void* arg) {
  worker_ctx_t* ctx = (worker_ctx_t*) arg;
  sdx_llm_runtime_t* rt = sdxLlmAttachThread(ctx->isolate);
  if (!rt) {
    fprintf(stderr, "FAIL worker: sdxLlmAttachThread returned NULL\n");
    return NULL;
  }
  int abi = sdxLlmAbiVersion(rt);
  if (abi != SDX_LLM_ABI_VERSION) {
    fprintf(stderr, "FAIL worker: abi=%d expected=%d\n", abi, SDX_LLM_ABI_VERSION);
    sdxLlmDetachThread(rt);
    return NULL;
  }
  /* Trigger an INVALID_ARGUMENT error on the worker thread only. */
  sdx_llm_model_t* m = sdxLlmLoadModel(rt, NULL, NULL, NULL);
  if (m != NULL) {
    fprintf(stderr, "FAIL worker: expected NULL model for NULL path\n");
    sdxLlmDetachThread(rt);
    return NULL;
  }
  char err[512] = {0};
  int err_len = sdxLlmGetLastError(rt, err, (int32_t) sizeof(err));
  if (err_len <= 0 || strstr(err, "modelPath") == NULL) {
    fprintf(stderr, "FAIL worker: unexpected lastError '%s'\n", err);
    sdxLlmDetachThread(rt);
    return NULL;
  }
  if (sdxLlmDetachThread(rt) != 0) {
    fprintf(stderr, "FAIL worker: sdxLlmDetachThread failed\n");
    return NULL;
  }
  ctx->ok = 1;
  return NULL;
}

int main(void) {
  sdx_llm_runtime_t* rt = sdxLlmCreateRuntime();
  if (!rt) {
    fprintf(stderr, "FAIL: sdxLlmCreateRuntime returned NULL\n");
    return 1;
  }
  int abi = sdxLlmAbiVersion(rt);
  if (abi != SDX_LLM_ABI_VERSION) {
    fprintf(stderr, "FAIL: sdxLlmAbiVersion=%d expected=%d\n", abi, SDX_LLM_ABI_VERSION);
    sdxLlmDestroyRuntime(rt);
    return 1;
  }
  sdx_llm_isolate_t* iso = sdxLlmGetIsolate(rt);
  if (!iso) {
    fprintf(stderr, "FAIL: sdxLlmGetIsolate returned NULL\n");
    sdxLlmDestroyRuntime(rt);
    return 1;
  }

  /* Trigger a distinct error on main thread before spawning worker. */
  char* out = NULL;
  if (sdxLlmResolveModelBundle(rt, NULL, NULL, NULL, &out) != SDX_LLM_STATUS_INVALID_ARGUMENT) {
    fprintf(stderr, "FAIL: expected INVALID_ARGUMENT from sdxLlmResolveModelBundle\n");
    sdxLlmDestroyRuntime(rt);
    return 1;
  }

  worker_ctx_t wctx = { iso, 0 };
  pthread_t tid;
  if (pthread_create(&tid, NULL, worker_main, &wctx) != 0) {
    fprintf(stderr, "FAIL: pthread_create failed\n");
    sdxLlmDestroyRuntime(rt);
    return 1;
  }
  pthread_join(tid, NULL);
  if (!wctx.ok) {
    sdxLlmDestroyRuntime(rt);
    return 1;
  }

  /* Main thread's ThreadLocal lastError must be untouched by worker thread's error! */
  char main_err[512] = {0};
  int main_len = sdxLlmGetLastError(rt, main_err, (int32_t) sizeof(main_err));
  if (main_len <= 0 || strstr(main_err, "source_sdz") == NULL) {
    fprintf(stderr, "FAIL: main thread lastError was clobbered: '%s'\n", main_err);
    sdxLlmDestroyRuntime(rt);
    return 1;
  }

  if (sdxLlmDestroyRuntime(rt) != 0) {
    fprintf(stderr, "FAIL: sdxLlmDestroyRuntime failed\n");
    return 1;
  }
  printf("PASS: libsdx_llm ABI v%d multi-thread attach/detach + ThreadLocal error isolation\n", abi);
  return 0;
}
