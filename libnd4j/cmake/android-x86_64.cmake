################################################################################
#
#
# This program and the accompanying materials are made available under the
# terms of the Apache License, Version 2.0 which is available at
# https://www.apache.org/licenses/LICENSE-2.0.
#
# See the NOTICE file distributed with this work for additional
# information regarding copyright ownership.

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations
# under the License.
#
# SPDX-License-Identifier: Apache-2.0
################################################################################
# CMake toolchain to build for Android 5.0 or newer. Sample usage:

set(CMAKE_SYSTEM_NAME Android)
set(CMAKE_ANDROID_ARCH_ABI x86_64)
set(CMAKE_ANDROID_NDK "$ENV{ANDROID_NDK}")
set(CMAKE_ANDROID_STL_TYPE c++_shared)
set(CMAKE_SYSTEM_VERSION  "$ENV{ANDROID_VERSION}")
set(CMAKE_ANDROID_NDK_TOOLCHAIN_VERSION clang)

set(ANDROID TRUE)
if (WIN32)
   set(CMAKE_C_COMPILER   "$ENV{ANDROID_CC}.exe")
   set(CMAKE_CXX_COMPILER "$ENV{ANDROID_CC}++.exe")
else()
   set(CMAKE_C_COMPILER   "$ENV{ANDROID_CC}")
   set(CMAKE_CXX_COMPILER "$ENV{ANDROID_CC}++")
endif (WIN32)


# __ANDROID_API__ comes from the -target triple's built-in __ANDROID_MIN_SDK_VERSION__
# (NDK r26+); a command-line redefinition trips -Werror -Wmacro-redefined in
# third-party builds such as Triton. Always include the resolved API level in the
# -target triple so a bare triple never overrides --target=x86_64-none-linux-android<api>
# with __ANDROID_API_FUTURE__ (which emits API 24+ fortify symbols like __fwrite_chk
# when linking against API 23 libc).
if(DEFINED ANDROID_PLATFORM AND NOT "${ANDROID_PLATFORM}" STREQUAL "")
   string(REGEX REPLACE "^android-" "" _sd_android_x86_64_api "${ANDROID_PLATFORM}")
elseif(DEFINED ANDROID_NATIVE_API_LEVEL AND NOT "${ANDROID_NATIVE_API_LEVEL}" STREQUAL "")
   set(_sd_android_x86_64_api "${ANDROID_NATIVE_API_LEVEL}")
elseif(DEFINED CMAKE_SYSTEM_VERSION AND NOT "${CMAKE_SYSTEM_VERSION}" STREQUAL "")
   set(_sd_android_x86_64_api "${CMAKE_SYSTEM_VERSION}")
elseif(DEFINED ENV{ANDROID_VERSION} AND NOT "$ENV{ANDROID_VERSION}" STREQUAL "")
   set(_sd_android_x86_64_api "$ENV{ANDROID_VERSION}")
else()
   set(_sd_android_x86_64_api "23")
endif()
add_definitions(-DANDROID -fPIC -ffunction-sections -funwind-tables -fstack-protector-strong -target x86_64-none-linux-android${_sd_android_x86_64_api})
