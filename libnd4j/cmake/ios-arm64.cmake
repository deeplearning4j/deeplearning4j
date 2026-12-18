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
# Modern Xcode iOS arm64 CMake toolchain for libnd4j (iphoneos and iphonesimulator).
# Usage:
#   cmake -DCMAKE_TOOLCHAIN_FILE=cmake/ios-arm64.cmake \
#         -DCMAKE_OSX_SYSROOT=iphoneos \
#         -DCMAKE_OSX_DEPLOYMENT_TARGET=16.0 ...

set(CMAKE_SYSTEM_NAME iOS)
set(CMAKE_SYSTEM_PROCESSOR arm64)
set(IOS TRUE)
set(SD_IOS_BUILD TRUE)
set(SD_ARM_BUILD TRUE)
set(SD_ARCH "armv8-a" CACHE STRING "Target architecture for iOS arm64")

if(NOT DEFINED CMAKE_OSX_ARCHITECTURES OR CMAKE_OSX_ARCHITECTURES STREQUAL "")
    set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "iOS target architecture" FORCE)
endif()
if(NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET OR CMAKE_OSX_DEPLOYMENT_TARGET STREQUAL "")
    set(CMAKE_OSX_DEPLOYMENT_TARGET "16.0" CACHE STRING "Minimum iOS deployment target" FORCE)
endif()
if(NOT DEFINED CMAKE_OSX_SYSROOT OR CMAKE_OSX_SYSROOT STREQUAL "")
    if(DEFINED ENV{IOS_SDK} AND NOT "$ENV{IOS_SDK}" STREQUAL "")
        set(CMAKE_OSX_SYSROOT "$ENV{IOS_SDK}" CACHE PATH "iOS SDK path" FORCE)
    else()
        set(CMAKE_OSX_SYSROOT "iphoneos" CACHE STRING "iOS SDK name" FORCE)
    endif()
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH NO)
set(CMAKE_MACOSX_BUNDLE OFF)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

# Cross-compile search roots: find build tools on macOS host, libraries/headers only in iOS SDK.
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

add_compile_definitions(IOS=1 SD_IOS_BUILD=1)

