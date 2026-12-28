param(
  [Parameter(Mandatory = $true)]
  [string]$Shard
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-ExecutionPolicy Bypass -Scope Process -Force

$isWindowsArm64 = $Shard -like 'windows-arm64-*'

if ($isWindowsArm64) {
  choco install -y --no-progress cmake git maven ninja 7zip
  rustup toolchain install stable-aarch64-pc-windows-msvc
  rustup default stable-aarch64-pc-windows-msvc
} else {
  choco install -y --no-progress cmake git maven ninja temurin11 7zip
  rustup toolchain install stable-x86_64-pc-windows-gnu
  rustup default stable-x86_64-pc-windows-gnu
}
if (-not (Get-Command cbindgen -ErrorAction SilentlyContinue)) {
  cargo install --locked cbindgen
}
$gitBash = 'C:\Program Files\Git\bin\bash.exe'
if (-not (Test-Path -LiteralPath $gitBash)) {
  throw "Git Bash was not installed at $gitBash"
}
Add-Content -Path $env:GITHUB_ENV -Value "DL4J_BASH_EXE=$gitBash"
if (-not $isWindowsArm64) {
  # The MSYS2 setup action installs the pinned MINGW64 toolchain before this
  # script runs. Prefer that root explicitly; falling back to PATH is allowed
  # for older callers, but never mix gcc and g++ from different installations.
  $preferredMingwPath = 'C:\msys64\mingw64\bin'
  $preferredGcc = Join-Path $preferredMingwPath 'gcc.exe'
  $gccCommand = Get-Command gcc.exe -ErrorAction SilentlyContinue
  $gccPath = if (Test-Path -LiteralPath $preferredGcc) {
    $preferredGcc
  } elseif ($gccCommand) {
    $gccCommand.Source
  } else {
    $null
  }
  if ([string]::IsNullOrWhiteSpace($gccPath)) {
    throw 'Pinned MSYS2 MinGW64 gcc.exe was not found; toolchain setup did not complete'
  }
  $mingwPath = Split-Path -Parent $gccPath
  $gxxPath = Join-Path $mingwPath 'g++.exe'
  if (-not (Test-Path -LiteralPath $gxxPath)) {
    throw "MinGW g++.exe is missing beside gcc.exe at $mingwPath"
  }
  $mingwTarget = (& $gccPath -dumpmachine | Out-String).Trim()
  if ($mingwTarget -notmatch '^x86_64-w64-mingw32') {
    throw "Expected an x86_64 MinGW compiler, got '$mingwTarget' from $gccPath"
  }
  $runtimeNames = @('libstdc++-6.dll', 'libgcc_s_seh-1.dll', 'libwinpthread-1.dll')
  $missingRuntime = @($runtimeNames | Where-Object { -not (Test-Path -LiteralPath (Join-Path $mingwPath $_)) })
  if ($missingRuntime.Count -gt 0) {
    throw "MinGW runtime is incomplete under ${mingwPath}: $($missingRuntime -join ', ')"
  }
  $msysRoot = Split-Path -Parent (Split-Path -Parent $mingwPath)
  $msysPath = Join-Path $msysRoot 'usr\bin'
  if (Test-Path -LiteralPath $msysPath) {
    Add-Content -Path $env:GITHUB_PATH -Value $msysPath
  }
  Add-Content -Path $env:GITHUB_PATH -Value $mingwPath
  Add-Content -Path $env:GITHUB_ENV -Value "DL4J_MINGW_BIN=$mingwPath"
  Add-Content -Path $env:GITHUB_ENV -Value "DL4J_MINGW_GCC=$gccPath"
  Add-Content -Path $env:GITHUB_ENV -Value "DL4J_MINGW_GXX=$gxxPath"
  Write-Host "[dl4j-bootstrap] mingw-target=$mingwTarget gcc=$gccPath gxx=$gxxPath"
}

# Use the exact upstream host compiler for schema generation. The MinGW-built
# flatc from the same source tree has crashed while executing on hosted Windows
# runners; the official binary avoids making schema generation depend on that
# host compiler/runtime combination.
$flatbuffersVersion = '25.2.10'
$flatcZip = Join-Path $env:RUNNER_TEMP "flatc-$flatbuffersVersion.zip"
$flatcDir = Join-Path $env:RUNNER_TEMP "flatc-$flatbuffersVersion"
Invoke-WebRequest "https://github.com/google/flatbuffers/releases/download/v$flatbuffersVersion/Windows.flatc.binary.zip" -OutFile $flatcZip -UseBasicParsing
Remove-Item -LiteralPath $flatcDir -Recurse -Force -ErrorAction SilentlyContinue
Expand-Archive -LiteralPath $flatcZip -DestinationPath $flatcDir -Force
$flatc = Get-ChildItem -LiteralPath $flatcDir -Filter flatc.exe -File -Recurse | Select-Object -First 1
if ($null -eq $flatc) {
  throw "FlatBuffers $flatbuffersVersion archive did not contain flatc.exe"
}
$flatcVersion = (& $flatc.FullName --version | Out-String).Trim()
if ($flatcVersion -notmatch [regex]::Escape($flatbuffersVersion)) {
  throw "Expected flatc $flatbuffersVersion, got '$flatcVersion'"
}
$flatcPath = $flatc.FullName.Replace('\', '/')
Add-Content -Path $env:GITHUB_ENV -Value "DL4J_FLATC_EXECUTABLE=$flatcPath"
Write-Host "[dl4j-bootstrap] flatc=$flatcVersion path=$flatcPath"

if ($isWindowsArm64) {
  # nd4j-api's protoc-provided-binaries profile activates only on os.arch=amd64,
  # so windows-arm64 activates -Posx-aarch64-protoc and expects protoc on PATH.
  # Windows 11 ARM64 executes the official win64 protoc.exe cleanly under Prism.
  $protocVersion = '21.7'
  $protocZip = Join-Path $env:RUNNER_TEMP "protoc-$protocVersion-win64.zip"
  $protocDir = Join-Path $env:RUNNER_TEMP "protoc-$protocVersion"
  Invoke-WebRequest "https://github.com/protocolbuffers/protobuf/releases/download/v$protocVersion/protoc-$protocVersion-win64.zip" -OutFile $protocZip -UseBasicParsing
  Remove-Item -LiteralPath $protocDir -Recurse -Force -ErrorAction SilentlyContinue
  Expand-Archive -LiteralPath $protocZip -DestinationPath $protocDir -Force
  $protoc = Get-ChildItem -LiteralPath $protocDir -Filter protoc.exe -File -Recurse | Select-Object -First 1
  if ($null -eq $protoc) {
    throw "Protobuf $protocVersion archive did not contain protoc.exe"
  }
  $protocActualVersion = (& $protoc.FullName --version | Out-String).Trim()
  if ($protocActualVersion -notmatch '3\.21\.7') {
    throw "Expected protoc 3.21.7, got '$protocActualVersion'"
  }
  $protocBinDir = Split-Path -Parent $protoc.FullName
  $protocPath = $protoc.FullName.Replace('\', '/')
  Add-Content -Path $env:GITHUB_PATH -Value $protocBinDir
  Add-Content -Path $env:GITHUB_ENV -Value "DL4J_PROTOC_COMMAND=$protocPath"
  Write-Host "[dl4j-bootstrap] protoc=$protocActualVersion path=$protocPath"
}

# JavaCPP's Windows SDX builder uses MSVC's cl.exe. GitHub-hosted Windows
# runners have Visual Studio installed, but its compiler environment is not
# active in a normal PowerShell/Git Bash step, so materialize vcvars64 for this
# worker and persist the required variables for the later shared-worker step.
  $vsWhereRoot = ${env:ProgramFiles(x86)}
  if (-not $vsWhereRoot) { $vsWhereRoot = $env:ProgramFiles }
  $vsWhere = Join-Path $vsWhereRoot 'Microsoft Visual Studio\Installer\vswhere.exe'
  if (-not (Test-Path -LiteralPath $vsWhere)) {
    throw "Visual Studio locator was not found at $vsWhere"
  }
  $vsRequiredComponent = if ($isWindowsArm64) {
    'Microsoft.VisualStudio.Component.VC.Tools.ARM64'
  } else {
    'Microsoft.VisualStudio.Component.VC.Tools.x86.x64'
  }
  $vsInstall = (& $vsWhere -latest -products '*' -version '[17.0,18.0)' -requires $vsRequiredComponent -property installationPath | Select-Object -First 1)
  if (-not $vsInstall -and $isWindowsArm64) {
    $vsInstall = (& $vsWhere -latest -products '*' -requires $vsRequiredComponent -property installationPath | Select-Object -First 1)
  }
  if (-not $vsInstall) {
    throw "Visual Studio C++ Build Tools installation with $vsRequiredComponent was not found"
  }
  $vcVarsVersion = $null
  if ($Shard -match 'cuda-(12-6|13-1)') {
    # CUDA 12.6 and 13.1 support Visual Studio 2022 with the MSVC 193x
    # compiler family. Current hosted runners default to a newer 194x
    # compiler, so install and select a supported toolset explicitly.
    $cudaSupportedToolsetVersion = '14.38'
    $cudaSupportedToolsetComponent = 'Microsoft.VisualStudio.Component.VC.14.38.17.8.x86.x64'
    $toolsetRoot = Join-Path $vsInstall 'VC\Tools\MSVC'
    $cudaSupportedToolset = Get-ChildItem -LiteralPath $toolsetRoot -Directory -ErrorAction SilentlyContinue |
      Where-Object { $_.Name -like "$cudaSupportedToolsetVersion.*" } |
      Sort-Object Name -Descending |
      Select-Object -First 1
    if ($null -eq $cudaSupportedToolset) {
      $vsSetup = Join-Path $vsWhereRoot 'Microsoft Visual Studio\Installer\setup.exe'
      if (-not (Test-Path -LiteralPath $vsSetup)) {
        throw "Visual Studio installer was not found at $vsSetup"
      }
      $setupArguments = @(
        'modify', '--installPath', "`"$vsInstall`"",
        '--channelId', 'VisualStudio.17.Release',
        '--productId', 'Microsoft.VisualStudio.Product.Enterprise',
        '--add', $cudaSupportedToolsetComponent,
        '--quiet', '--norestart'
      )
      $setup = Start-Process -FilePath $vsSetup -ArgumentList $setupArguments -Wait -PassThru
      if ($setup.ExitCode -notin @(0, 3010)) {
        throw "Installing $cudaSupportedToolsetComponent failed with exit code $($setup.ExitCode)"
      }
      $cudaSupportedToolset = Get-ChildItem -LiteralPath $toolsetRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "$cudaSupportedToolsetVersion.*" } |
        Sort-Object Name -Descending |
        Select-Object -First 1
    }
    if ($null -eq $cudaSupportedToolset) {
      throw "CUDA shard $Shard requires MSVC 193x, but toolset $cudaSupportedToolsetVersion was not installed"
    }
    $vcVarsVersion = $cudaSupportedToolsetVersion
  }
  $vcVars = if ($isWindowsArm64) {
    $nativeArm64Vars = Join-Path $vsInstall 'VC\Auxiliary\Build\vcvarsarm64.bat'
    if (Test-Path -LiteralPath $nativeArm64Vars) {
      $nativeArm64Vars
    } else {
      Join-Path $vsInstall 'VC\Auxiliary\Build\vcvarsamd64_arm64.bat'
    }
  } else {
    Join-Path $vsInstall 'VC\Auxiliary\Build\vcvars64.bat'
  }
  if (-not (Test-Path -LiteralPath $vcVars)) {
    throw "Visual Studio environment script was not found at $vcVars"
  }
  $originalPathSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
  foreach ($pathEntry in ($env:PATH -split ';')) {
    if ($pathEntry) { [void]$originalPathSet.Add($pathEntry) }
  }
  $vcVarsCommand = "`"$vcVars`""
  if ($vcVarsVersion) {
    $vcVarsCommand += " -vcvars_ver=$vcVarsVersion"
  }
  $environmentLines = & $env:ComSpec /d /s /c "$vcVarsCommand >nul && set"
  if ($LASTEXITCODE -ne 0) {
    throw "Visual Studio x64 environment initialization failed with exit code $LASTEXITCODE"
  }
  foreach ($line in $environmentLines) {
    if ($line -match '^([^=]+)=(.*)$') {
      [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
    }
  }
  if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw 'Visual Studio environment did not expose cl.exe on PATH'
  }
  if ($vcVarsVersion -and $env:VCToolsVersion -notlike "$vcVarsVersion.*") {
    throw "Requested MSVC $vcVarsVersion for CUDA shard $Shard, but vcvars selected $($env:VCToolsVersion)"
  }

  $vsEnvironmentNames = @(
    'CL', 'DevEnvDir', 'Framework40Version', 'FrameworkDir',
    'FrameworkDir32', 'FrameworkVersion', 'FrameworkVersion32', 'INCLUDE',
    'LIB', 'LIBPATH', 'NETFXSDKDir', 'UCRTVersion', 'UniversalCRTSdkDir',
    'VCIDEInstallDir', 'VCINSTALLDIR', 'VCToolsInstallDir',
    'VCToolsRedistDir', 'VCToolsVersion', 'VisualStudioVersion',
    'VS170COMNTOOLS', 'VSCMD_ARG_app_plat', 'VSCMD_ARG_HOST_ARCH',
    'VSCMD_ARG_TGT_ARCH', 'VSCMD_VER', 'VSINSTALLDIR', 'WindowsLibPath',
    'WindowsSdkBinPath', 'WindowsSdkDir', 'WindowsSDKLibVersion',
    'WindowsSdkVerBinPath', 'WindowsSDKVersion'
  )
  foreach ($name in $vsEnvironmentNames) {
    $value = [Environment]::GetEnvironmentVariable($name, 'Process')
    if ($null -ne $value) {
      Add-Content -Path $env:GITHUB_ENV -Value "$name=$value"
    }
  }
  # GITHUB_PATH augments the next step's existing PATH. Persisting the complete
  # vcvars PATH duplicates every hosted-runner entry and can make nvcc's own
  # vcvars64 invocation exceed cmd.exe's command-line limit. Persist only the
  # Visual Studio entries that vcvars added.
  foreach ($pathEntry in ($env:PATH -split ';')) {
    if ($pathEntry -and -not $originalPathSet.Contains($pathEntry)) {
      Add-Content -Path $env:GITHUB_PATH -Value $pathEntry
    }
  }
  Write-Host "[dl4j-bootstrap] visual-studio=$vsInstall cl=$((Get-Command cl.exe).Source)"

if ($Shard -match 'cuda-(12-([69])|13-[15])' -or $Shard -match 'zluda') {
  $cudaVersion = if ($Shard -match '13-5') {
    '13.5'
  } elseif ($Shard -match '13-1') {
    '13.1'
  } elseif ($Shard -match '12-6') {
    '12.6'
  } else {
    '12.9'
  }
  $cudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v$cudaVersion"
  if ($cudaVersion -eq '13.5' -and $isWindowsArm64) {
    # NVIDIA CUDA 13.5.0 redistrib_13.5.0.json (2026-11-04) — official windows-arm64 archives.
    New-Item -ItemType Directory -Force -Path $cudaPath | Out-Null
    $cudaRedistBase = 'https://developer.download.nvidia.com/compute/cuda/redist'
    $cudaArm64Packages = @(
      @{ Path = 'cccl/windows-arm64/cccl-windows-arm64-13.3.5.0.6-archive.zip'; Sha256 = 'b640d71365ed2f0c70de918f41ded5e84474f773cefeff094f395c5d1e5a7a53' }
      @{ Path = 'cuda_crt/windows-arm64/cuda_crt-windows-arm64-13.5.37-archive.zip'; Sha256 = 'd473996aed38f077a59fdf3bae637da5f424dc41dc3db26a7eedf3f5710d2144' }
      @{ Path = 'cuda_cudart/windows-arm64/cuda_cudart-windows-arm64-13.5.37-archive.zip'; Sha256 = '2327bb5c60b24dfdfec4ab12504afc32d93eb22b35c116d1ba8a6f63648e2376' }
      @{ Path = 'cuda_nvcc/windows-arm64/cuda_nvcc-windows-arm64-13.5.37-archive.zip'; Sha256 = '95257306e88e163f6c23ddba8708111db0422ec18b7901e121bfe21acff5ea98' }
      @{ Path = 'cuda_nvml_dev/windows-arm64/cuda_nvml_dev-windows-arm64-13.5.37-archive.zip'; Sha256 = 'b163899dc00918585c3bcaf578f1804a306dc534dbb893f65073206767e34d81' }
      @{ Path = 'cuda_nvrtc/windows-arm64/cuda_nvrtc-windows-arm64-13.5.37-archive.zip'; Sha256 = '273de63a64bbea79e657693d8c2a7157e3ab6b94048ea757055f625f47235b55' }
      @{ Path = 'libcublas/windows-arm64/libcublas-windows-arm64-13.10.0.20-archive.zip'; Sha256 = '346c7a5a18b2b1955b48d8a9daf7b7090eba3175e3b721538b2b41ac61954685' }
      @{ Path = 'libcufft/windows-arm64/libcufft-windows-arm64-12.5.0.14-archive.zip'; Sha256 = '96d6b5496e3a1ed692f079338ef4c5f393f4652cce72088b8e5ea2beebfcdc32' }
      @{ Path = 'libcurand/windows-arm64/libcurand-windows-arm64-10.4.5.25-archive.zip'; Sha256 = '39495f3b4073236b8ad906ab22c3413192da76885ded7cf9be2d8aab17936f96' }
      @{ Path = 'libcusolver/windows-arm64/libcusolver-windows-arm64-12.4.1.2-archive.zip'; Sha256 = 'f973a0b1c5507068fac63d9c57667ed3dbb07c3d8ba25d7d7a403c799f9814dd' }
      @{ Path = 'libcusparse/windows-arm64/libcusparse-windows-arm64-12.9.4.2-archive.zip'; Sha256 = 'd01a5dbbabf5fa37f20b83481952ad0550c9713fd28b1bc9eb53ae980604323a' }
      @{ Path = 'libnvfatbin/windows-arm64/libnvfatbin-windows-arm64-13.5.37-archive.zip'; Sha256 = '354eae8b0cdee659d107547c6438cfb67dcd5c6482e0a27ff80b086c1f0247a3' }
      @{ Path = 'libnvjitlink/windows-arm64/libnvjitlink-windows-arm64-13.5.37-archive.zip'; Sha256 = '2a025b50ddb9a83e5da6031bfa0755fababe6062af254df84c95b5cfdb9eff36' }
      @{ Path = 'libnvptxcompiler/windows-arm64/libnvptxcompiler-windows-arm64-13.5.37-archive.zip'; Sha256 = '678b11ef15fe634a89214b4c2d9fba620b5e64ba225475797374a344a0486206' }
      @{ Path = 'libnvvm/windows-arm64/libnvvm-windows-arm64-13.5.37-archive.zip'; Sha256 = '69c107867727c4bc2d52c4db8307256ec6f5207eeb466526d774bd8bc390208e' }
    )
    foreach ($pkg in $cudaArm64Packages) {
      $pkgName = [System.IO.Path]::GetFileNameWithoutExtension($pkg.Path)
      $pkgZip = Join-Path $env:RUNNER_TEMP "$pkgName.zip"
      $pkgDir = Join-Path $env:RUNNER_TEMP $pkgName
      Invoke-WebRequest "$cudaRedistBase/$($pkg.Path)" -OutFile $pkgZip -UseBasicParsing
      $actualSha256 = (Get-FileHash -LiteralPath $pkgZip -Algorithm SHA256).Hash.ToLowerInvariant()
      if ($actualSha256 -ne $pkg.Sha256) {
        throw "CUDA 13.5.0 windows-arm64 package $($pkg.Path) SHA-256 mismatch: expected $($pkg.Sha256), got $actualSha256"
      }
      Remove-Item -LiteralPath $pkgDir -Recurse -Force -ErrorAction SilentlyContinue
      $sevenZip = (Get-Command 7z.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1)
      if (-not $sevenZip -and (Test-Path -LiteralPath 'C:\Program Files\7-Zip\7z.exe')) {
        $sevenZip = 'C:\Program Files\7-Zip\7z.exe'
      }
      if ($sevenZip) {
        & $sevenZip x -y "-o$pkgDir" $pkgZip | Out-Null
        if ($LASTEXITCODE -ne 0) {
          throw "7z extraction failed for $($pkg.Path) with exit code $LASTEXITCODE"
        }
      } else {
        Expand-Archive -LiteralPath $pkgZip -DestinationPath $pkgDir -Force
      }
      $pkgRoot = Get-ChildItem -LiteralPath $pkgDir -Directory | Select-Object -First 1
      if ($null -eq $pkgRoot) {
        throw "CUDA 13.5.0 archive $($pkg.Path) did not contain a redistribution root"
      }
      Copy-Item "$($pkgRoot.FullName)\*" $cudaPath -Recurse -Force
      Remove-Item -LiteralPath $pkgDir,$pkgZip -Recurse -Force -ErrorAction SilentlyContinue
    }
  } elseif ($cudaVersion -eq '13.1') {
    $cudaInstaller = Join-Path $env:RUNNER_TEMP 'cuda_13.1.2_windows_network.exe'
    $cudaInstallerUrl = 'https://developer.download.nvidia.com/compute/cuda/13.1.2/network_installers/cuda_13.1.2_windows_network.exe'
    $cudaInstallerMd5 = '2d5ebeee9c16f9fbe7186ac663bc0d58'
    Invoke-WebRequest $cudaInstallerUrl -OutFile $cudaInstaller -UseBasicParsing
    $actualCudaInstallerMd5 = (Get-FileHash -LiteralPath $cudaInstaller -Algorithm MD5).Hash.ToLowerInvariant()
    if ($actualCudaInstallerMd5 -ne $cudaInstallerMd5) {
      throw "CUDA 13.1.2 installer MD5 mismatch: expected $cudaInstallerMd5, got $actualCudaInstallerMd5"
    }
    # CUDA 13.1 Update 2 ships CRT, NVVM and CCCL separately from nvcc.
    $cudaPackages = 'nvcc_13.1 crt_13.1 nvvm_13.1 thrust_13.1 visual_studio_integration_13.1 cublas_dev_13.1 cusolver_dev_13.1 curand_dev_13.1 nvrtc_dev_13.1 cudart_13.1 cusparse_dev_13.1'
    $cudaInstall = Start-Process -FilePath $cudaInstaller -ArgumentList "-s -n $cudaPackages" -Wait -PassThru
    if ($cudaInstall.ExitCode -ne 0) {
      throw "CUDA 13.1.2 installer failed with exit code $($cudaInstall.ExitCode)"
    }

    $cudnnVersion = '9.19.1.2'
    $cudnnSha256 = 'ffe9788ec702b8b0d26f43cf1fd6f099e312e62dd0b82e9793ff5ee21bd8e00a'
    $cudnnZip = Join-Path $env:RUNNER_TEMP "cudnn-$cudnnVersion-cuda13.zip"
    $cudnnDir = Join-Path $env:RUNNER_TEMP "cudnn-$cudnnVersion-cuda13"
    Invoke-WebRequest "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-$($cudnnVersion)_cuda13-archive.zip" -OutFile $cudnnZip -UseBasicParsing
    $actualCudnnSha256 = (Get-FileHash -LiteralPath $cudnnZip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualCudnnSha256 -ne $cudnnSha256) {
      throw "cuDNN $cudnnVersion archive SHA-256 mismatch: expected $cudnnSha256, got $actualCudnnSha256"
    }
    Remove-Item -LiteralPath $cudnnDir -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive -LiteralPath $cudnnZip -DestinationPath $cudnnDir -Force
    $cudnnRoot = Get-ChildItem -LiteralPath $cudnnDir -Directory | Select-Object -First 1
    if ($null -eq $cudnnRoot) {
      throw "cuDNN $cudnnVersion archive did not contain a redistribution root"
    }
    Copy-Item "$($cudnnRoot.FullName)\*" $cudaPath -Recurse -Force
  } else {
    $installer = Join-Path $env:RUNNER_TEMP 'install_cuda_windows.ps1'
    Invoke-WebRequest 'https://raw.githubusercontent.com/KonduitAI/cuda-install/1bd33888dea7d372de612ec9ecc87343ec8dba4a/.github/actions/install-cuda-windows/install_cuda_windows.ps1' -OutFile $installer -UseBasicParsing
    $env:CUDA_VERSION = $cudaVersion
    $maxAttempts = 3
    for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
      try {
        & $installer
        break
      } catch {
        if ($attempt -ge $maxAttempts) {
          throw
        }
        Write-Warning "Windows CUDA $cudaVersion installer failed on attempt $attempt/$maxAttempts ($($_.Exception.Message)); retrying in 15s..."
        Start-Sleep -Seconds 15
      }
    }
  }

  if (-not (Test-Path -LiteralPath (Join-Path $cudaPath 'bin\nvcc.exe'))) {
    throw "CUDA bootstrap did not create nvcc.exe under $cudaPath"
  }
  if (-not (Test-Path "$cudaPath\include\crt\host_config.h")) {
    throw "CUDA installation is missing compiler runtime headers under $cudaPath"
  }

  # The upstream installer omits cuSPARSE. libnd4j includes cusparse_v2.h and
  # links its import library, so install the version from the matching CUDA
  # redistribution manifest into the same toolkit root.
  $sparseSha256 = ''
  switch ($cudaVersion) {
    '12.6' { $sparseVersion = '12.5.4.2' }
    '12.9' { $sparseVersion = '12.5.10.65' }
    '13.1' {
      $sparseVersion = '12.7.3.1'
      $sparseSha256 = '602cf803627f75a2b123bbf7bf735389721274d0ad486697b43c1f1f74eb29cf'
    }
    '13.5' {
      $sparseVersion = '12.9.4.2'
      $sparseSha256 = 'd01a5dbbabf5fa37f20b83481952ad0550c9713fd28b1bc9eb53ae980604323a'
    }
    default { throw "No cuSPARSE redistribution is pinned for CUDA $cudaVersion" }
  }
  if (-not (Test-Path -LiteralPath (Join-Path $cudaPath 'include\cusparse_v2.h'))) {
    $sparseZip = Join-Path $env:RUNNER_TEMP "cusparse-$cudaVersion.zip"
    $sparseDir = Join-Path $env:RUNNER_TEMP "cusparse-$cudaVersion"
    Invoke-WebRequest "https://developer.download.nvidia.com/compute/cuda/redist/libcusparse/windows-x86_64/libcusparse-windows-x86_64-$sparseVersion-archive.zip" -OutFile $sparseZip -UseBasicParsing
    if ($sparseSha256) {
      $actualSparseSha256 = (Get-FileHash -LiteralPath $sparseZip -Algorithm SHA256).Hash.ToLowerInvariant()
      if ($actualSparseSha256 -ne $sparseSha256) {
        throw "cuSPARSE $sparseVersion archive SHA-256 mismatch: expected $sparseSha256, got $actualSparseSha256"
      }
    }
    Remove-Item -LiteralPath $sparseDir -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive -LiteralPath $sparseZip -DestinationPath $sparseDir -Force
    $sparseRoot = Get-ChildItem -LiteralPath $sparseDir -Directory | Select-Object -First 1
    if ($null -eq $sparseRoot) {
      throw "cuSPARSE $sparseVersion archive did not contain a redistribution root"
    }
    Copy-Item "$($sparseRoot.FullName)\include\*" "$cudaPath\include\" -Recurse -Force
    Copy-Item "$($sparseRoot.FullName)\lib\x64\*" "$cudaPath\lib\x64\" -Recurse -Force
    if (Test-Path -LiteralPath "$($sparseRoot.FullName)\bin") {
      Copy-Item "$($sparseRoot.FullName)\bin\*" "$cudaPath\bin\" -Recurse -Force
    }
  }
  if (-not (Test-Path -LiteralPath (Join-Path $cudaPath 'include\cusparse_v2.h'))) {
    throw "cuSPARSE $sparseVersion installation is incomplete under $cudaPath"
  }

  Add-Content -Path $env:GITHUB_ENV -Value "CUDA_PATH=$cudaPath"
  Add-Content -Path $env:GITHUB_ENV -Value "CUDNN_ROOT_DIR=$cudaPath"
  Add-Content -Path $env:GITHUB_PATH -Value (Join-Path $cudaPath 'bin')
}

Write-Host "[dl4j-bootstrap] shard=$Shard status=complete"
