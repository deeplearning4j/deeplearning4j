//
// Created by agibsonccc on 5/11/23.
//
#include <system/op_boilerplate.h>
#include <execution/LaunchContext.h>

#if defined(SD_GCC_FUNCTRACE)
#include <exceptions/backward.hpp>
using namespace backward;
#endif

// Safe helper function for setting error context in exception handlers
// This should be used in ALL catch blocks in JNI code instead of directly
// calling LaunchContext::defaultContext()->errorReference()
void safeSetErrorContext(int errorCode, const char* errorMessage) {
  // The thread's error reference needs no LaunchContext and no device
  // buffers. Gating on LaunchContext::isInitialized() dropped every error
  // raised on a CUDA thread that had not yet run device work.
  sd::ErrorReference* errorReference = nullptr;
#ifdef __cpp_exceptions
  try {
    errorReference = sd::LaunchContext::currentErrorReference();
  } catch (...) {
    errorReference = nullptr;
  }
#else
  errorReference = sd::LaunchContext::currentErrorReference();
#endif
  if (errorReference != nullptr) {
#ifdef __cpp_exceptions
    try {
      errorReference->setErrorCode(errorCode);
      errorReference->setErrorMessage(errorMessage);
    } catch (...) {
      // If setting error context fails, just log to stderr
      // Don't let this cause another exception
      fprintf(stderr, "Warning: Failed to set error context (code=%d): %s\n", errorCode, errorMessage);
    }
#else
    errorReference->setErrorCode(errorCode);
    errorReference->setErrorMessage(errorMessage);
#endif
  } else {
    // LaunchContext not ready - just log to stderr
    // This is normal during early JVM initialization
    fprintf(stderr, "Error (code=%d) during early initialization: %s\n", errorCode, errorMessage);
  }
}

#if defined(SD_GCC_FUNCTRACE)
void throwException(const char* exceptionMessage) {
#ifndef __CUDA_CC__
  // Print exception message first
  fprintf(stderr, "=== EXCEPTION: %s ===\n", exceptionMessage);
  fflush(stderr);

  // Capture and print stack trace
  StackTrace st;
  st.load_here(64);

  if (st.size() > 0) {
    fprintf(stderr, "Stack trace (%zu frames):\n", st.size());
    fflush(stderr);
    Printer p;
    p.snippet = false;
    p.color_mode = ColorMode::never;
    p.address = true;
    p.object = true;
    p.print(st, stderr);
    fflush(stderr);
  } else {
    fprintf(stderr, "Stack trace: Unable to capture (0 frames captured)\n");
    fprintf(stderr, "This may indicate missing unwind tables or debug info\n");
    fflush(stderr);
  }
  fprintf(stderr, "=== END STACK TRACE ===\n\n");
  fflush(stderr);
#endif

  // Set error context for Java to retrieve using safe wrapper
  safeSetErrorContext(1, exceptionMessage);

#ifdef __cpp_exceptions
  throw std::runtime_error(exceptionMessage);
#endif
}
#else
void throwException(const char* exceptionMessage) {
  // Set error context for Java to retrieve using safe wrapper
  safeSetErrorContext(1, exceptionMessage);

#ifdef __cpp_exceptions
  throw std::runtime_error(exceptionMessage);
#endif
}
#endif