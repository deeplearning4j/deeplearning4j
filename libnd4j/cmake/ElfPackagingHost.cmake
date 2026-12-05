# cmake/ElfPackagingHost.cmake
#
# The ONE definition of "this packaging step edits ELF files": the gate in front of
# every patchelf-related decision (the zluda-amd RUNPATH / DT_NEEDED block of
# StageSharedRuntime.cmake, the patchelf requirement of CudaConfiguration.cmake, the
# forwarding of BuildSDX.cmake, and the SD_BUILD_TESTS registration decision of the
# patchelf contracts in PatchelfResolution.cmake). It is a property of the TARGET
# platform: ELF packaging happens for Linux targets, not on Windows or Apple
# platforms.
function(dl4j_elf_packaging_host out_var)
    if(UNIX AND NOT APPLE)
        set(${out_var} TRUE PARENT_SCOPE)
    else()
        set(${out_var} FALSE PARENT_SCOPE)
    endif()
endfunction()
