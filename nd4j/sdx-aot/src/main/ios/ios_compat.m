/*
 * ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 * ******************************************************************************
 *
 * Narrow iOS (iphoneos / iphonesimulator) compatibility layer for stock Oracle
 * GraalVM 21 Native Image libraries.
 *
 * Replaces macOS-only JavaRuntimeSupport / SystemConfiguration / KeychainStore
 * symbols referenced by JDK 21 Darwin static archives with real iOS Foundation /
 * CoreFoundation / sysctl implementations. All symbols stay hidden from the
 * public framework ABI via -exported_symbols_list.
 */
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#include <errno.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

#define SDX_IOS_WEAK __attribute__((weak))

SDX_IOS_WEAK CFStringRef JRSCopyOSName(void) {
    return CFStringCreateCopy(kCFAllocatorDefault, CFSTR("iOS"));
}

SDX_IOS_WEAK CFStringRef JRSCopyOSVersion(void) {
    @autoreleasepool {
        NSOperatingSystemVersion v = [[NSProcessInfo processInfo] operatingSystemVersion];
        NSString *ver = [NSString stringWithFormat:@"%ld.%ld.%ld",
                                                   (long)v.majorVersion,
                                                   (long)v.minorVersion,
                                                   (long)v.patchVersion];
        return CFBridgingRetain(ver);
    }
}

SDX_IOS_WEAK CFStringRef JRSCopyPrimaryLanguage(void) {
    @autoreleasepool {
        NSArray<NSString *> *langs = [NSLocale preferredLanguages];
        NSString *primary = langs.count > 0 ? langs[0] : @"en";
        return CFBridgingRetain(primary);
    }
}

SDX_IOS_WEAK CFStringRef JRSCopyCanonicalLanguageForPrimaryLanguage(CFStringRef primaryLanguage) {
    if (primaryLanguage == NULL) {
        return CFStringCreateCopy(kCFAllocatorDefault, CFSTR("en"));
    }
    return CFStringCreateCopy(kCFAllocatorDefault, primaryLanguage);
}

SDX_IOS_WEAK void JRSSetDefaultLocalization(CFStringRef language) {
    (void)language;
}

SDX_IOS_WEAK CFDictionaryRef SCDynamicStoreCopyProxies(const void *store) {
    (void)store;
    return NULL;
}

SDX_IOS_WEAK unsigned char JVM_IsUseContainerSupport(void) {
    return 0;
}

SDX_IOS_WEAK char *JVM_NativePath(char *path) {
    return path;
}

SDX_IOS_WEAK void *JVM_RawMonitorCreate(void) {
    pthread_mutex_t *monitor = (pthread_mutex_t *)malloc(sizeof(*monitor));
    if (monitor == NULL) {
        return NULL;
    }
    if (pthread_mutex_init(monitor, NULL) != 0) {
        free(monitor);
        return NULL;
    }
    return monitor;
}

SDX_IOS_WEAK void JVM_RawMonitorDestroy(void *monitor) {
    if (monitor != NULL) {
        pthread_mutex_destroy((pthread_mutex_t *)monitor);
        free(monitor);
    }
}

SDX_IOS_WEAK int JVM_RawMonitorEnter(void *monitor) {
    if (monitor == NULL) {
        return EINVAL;
    }
    return pthread_mutex_lock((pthread_mutex_t *)monitor);
}

SDX_IOS_WEAK void JVM_RawMonitorExit(void *monitor) {
    if (monitor != NULL) {
        (void)pthread_mutex_unlock((pthread_mutex_t *)monitor);
    }
}

SDX_IOS_WEAK void Java_com_sun_management_internal_OperatingSystemImpl_initialize0(
        void *environment, void *operating_system_class) {
    (void)environment;
    (void)operating_system_class;
}

SDX_IOS_WEAK int64_t Java_com_sun_management_internal_OperatingSystemImpl_getTotalMemorySize0(
        void *environment, void *obj) {
    (void)environment;
    (void)obj;
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, NULL, 0) == 0 && memsize > 0) {
        return (int64_t)memsize;
    }
    return -1;
}

SDX_IOS_WEAK int64_t Java_com_sun_management_internal_OperatingSystemImpl_getFreeMemorySize0(
        void *environment, void *obj) {
    (void)environment;
    (void)obj;
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    if (host_page_size(host, &page_size) != KERN_SUCCESS || page_size == 0) {
        return -1;
    }
    vm_statistics64_data_t vm_stat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm_stat, &count) != KERN_SUCCESS) {
        return -1;
    }
    uint64_t free_pages = (uint64_t)vm_stat.free_count + (uint64_t)vm_stat.inactive_count;
    return (int64_t)(free_pages * (uint64_t)page_size);
}

SDX_IOS_WEAK int32_t Java_com_sun_management_internal_OperatingSystemImpl_getHostOnlineCpuCount0(
        void *environment, void *obj) {
    (void)environment;
    (void)obj;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0) {
        return -1;
    }
    return (int32_t)n;
}

SDX_IOS_WEAK double Java_com_sun_management_internal_OperatingSystemImpl_getCpuLoad0(
        void *environment, void *obj) {
    (void)environment;
    (void)obj;
    return -1.0;
}

SDX_IOS_WEAK double Java_com_sun_management_internal_OperatingSystemImpl_getSingleCpuLoad0(
        void *environment, void *obj, int32_t cpuNum) {
    (void)environment;
    (void)obj;
    (void)cpuNum;
    return -1.0;
}

SDX_IOS_WEAK void Java_apple_security_KeychainStore__1scanKeychain(void *env, void *obj) {
    (void)env;
    (void)obj;
}

SDX_IOS_WEAK void Java_apple_security_KeychainStore__1releaseKeychainItemRef(
        void *env, void *obj, int64_t itemRef) {
    (void)env;
    (void)obj;
    (void)itemRef;
}

SDX_IOS_WEAK int64_t Java_apple_security_KeychainStore__1addItemToKeychain(
        void *env, void *obj, void *alias, unsigned char isCert, void *data, void *pass) {
    (void)env;
    (void)obj;
    (void)alias;
    (void)isCert;
    (void)data;
    (void)pass;
    return 0;
}

SDX_IOS_WEAK int32_t Java_apple_security_KeychainStore__1removeItemFromKeychain(
        void *env, void *obj, int64_t itemRef) {
    (void)env;
    (void)obj;
    (void)itemRef;
    return 0;
}
