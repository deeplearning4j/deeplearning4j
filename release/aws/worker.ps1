$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$ConfigB64 = '__DL4J_WORKER_CONFIG_B64__'
$BuildDriverB64 = '__DL4J_BUILD_DRIVER_B64__'
$LogForwarderB64 = '__DL4J_LOG_FORWARDER_B64__'
$WorkRoot = 'C:\dl4j-release'
$ToolchainRoot = Join-Path $WorkRoot 'toolchains'
$env:CARGO_HOME = Join-Path $ToolchainRoot 'cargo'
$env:RUSTUP_HOME = Join-Path $ToolchainRoot 'rustup'
$env:TEMP = Join-Path $WorkRoot 'tmp'
$env:TMP = $env:TEMP
$env:PATH = "$($env:CARGO_HOME)\bin;$env:PATH"
$SourceDir = Join-Path $WorkRoot 'source'
$OutputDir = Join-Path $WorkRoot 'output'
$MavenRepo = Join-Path $WorkRoot 'm2'
$ConfigFile = Join-Path $WorkRoot 'worker.json'
$BuildDriver = Join-Path $WorkRoot 'build-platform.py'
$LogForwarder = Join-Path $WorkRoot 'log-forwarder.py'
$LogForwarderStop = Join-Path $WorkRoot 'log-forwarder.stop'
$LogForwarderError = Join-Path $WorkRoot 'log-forwarder.err'
$BootstrapLog = Join-Path $OutputDir 'bootstrap.log'
$BuildLog = Join-Path $OutputDir 'build.log'
New-Item -ItemType Directory -Force -Path $WorkRoot,$OutputDir,$MavenRepo,$env:CARGO_HOME,$env:RUSTUP_HOME,$env:TEMP | Out-Null
[IO.File]::WriteAllBytes($ConfigFile, [Convert]::FromBase64String($ConfigB64))
[IO.File]::WriteAllBytes($BuildDriver, [Convert]::FromBase64String($BuildDriverB64))
[IO.File]::WriteAllBytes($LogForwarder, [Convert]::FromBase64String($LogForwarderB64))
$Config = Get-Content -Raw $ConfigFile | ConvertFrom-Json
$Region = $Config.region
$Shard = $Config.shard
$Prefix = "s3://$($Config.bucket)/$($Config.artifactPrefix)/$($Config.runId)/$($Shard.id)"
$ExitCode = 1
$LogForwarderProcess = $null
$TranscriptStarted = $false

function Upload-IfPresent([string]$Path, [string]$Name) {
  if (Test-Path $Path) { aws --region $Region s3 cp $Path "$Prefix/$Name" --only-show-errors; if ($LASTEXITCODE -ne 0) { Write-Warning "Upload failed: $Name" } }
}

function Write-Phase([string]$Phase, [string]$Status, [string]$Detail = '') {
  $Message = "[dl4j-phase] timestamp=$([DateTimeOffset]::UtcNow.ToString('o')) phase=$Phase status=$Status $Detail"
  Write-Output $Message
  Add-Content -Path $BuildLog -Value $Message
}

function Start-LogForwarder {
  if ($LogForwarderProcess) { return }
  Write-Phase 'cloudwatch-forwarder' 'started'
  $LogArguments = @(
    $LogForwarder, '--file', $BuildLog, '--stop-file', $LogForwarderStop,
    '--region', $Region, '--group', $Config.logGroupName, '--stream', $Config.logStreamName
  )
  $script:LogForwarderProcess = Start-Process python -ArgumentList $LogArguments -RedirectStandardOutput $LogForwarderError -RedirectStandardError "$LogForwarderError.stderr" -PassThru -NoNewWindow
  Write-Phase 'cloudwatch-forwarder' 'complete' "pid=$($LogForwarderProcess.Id)"
}

function Import-VisualStudioEnvironment {
  Write-Phase 'visual-studio-environment' 'started'
  $VsWhereRoot = ${env:ProgramFiles(x86)}
  if (-not $VsWhereRoot) { $VsWhereRoot = $env:ProgramFiles }
  $VsWhere = Join-Path $VsWhereRoot 'Microsoft Visual Studio\Installer\vswhere.exe'
  if (-not (Test-Path -LiteralPath $VsWhere)) {
    throw "Visual Studio locator was not found at $VsWhere"
  }
  $VsInstall = (& $VsWhere -latest -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
  if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($VsInstall)) {
    throw 'Visual Studio 2022 C++ Build Tools installation was not found'
  }
  $VsInstall = $VsInstall.Trim()
  $VcVarsVersion = $null
  if ($Shard.build.backend -eq 'cuda' -and $Shard.build.cudaVersion -in @('12.6', '13.1')) {
    $SupportedToolsetVersion = '14.38'
    $SupportedToolsetComponent = 'Microsoft.VisualStudio.Component.VC.14.38.17.8.x86.x64'
    $ToolsetRoot = Join-Path $VsInstall 'VC\Tools\MSVC'
    $SupportedToolset = Get-ChildItem -LiteralPath $ToolsetRoot -Directory -ErrorAction SilentlyContinue |
      Where-Object { $_.Name -like "$SupportedToolsetVersion.*" } |
      Sort-Object Name -Descending |
      Select-Object -First 1
    if ($null -eq $SupportedToolset) {
      $VsSetup = Join-Path $VsWhereRoot 'Microsoft Visual Studio\Installer\setup.exe'
      if (-not (Test-Path -LiteralPath $VsSetup)) {
        throw "Visual Studio installer was not found at $VsSetup"
      }
      $SetupArguments = @(
        'modify', '--installPath', "`"$VsInstall`"",
        '--channelId', 'VisualStudio.17.Release',
        '--productId', 'Microsoft.VisualStudio.Product.BuildTools',
        '--add', $SupportedToolsetComponent,
        '--quiet', '--norestart'
      )
      $Setup = Start-Process -FilePath $VsSetup -ArgumentList $SetupArguments -Wait -PassThru
      if ($Setup.ExitCode -notin @(0, 3010)) {
        throw "Installing $SupportedToolsetComponent failed with exit code $($Setup.ExitCode)"
      }
      $SupportedToolset = Get-ChildItem -LiteralPath $ToolsetRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "$SupportedToolsetVersion.*" } |
        Sort-Object Name -Descending |
        Select-Object -First 1
    }
    if ($null -eq $SupportedToolset) {
      throw "CUDA $($Shard.build.cudaVersion) requires MSVC 193x, but toolset $SupportedToolsetVersion was not installed"
    }
    $VcVarsVersion = $SupportedToolsetVersion
  }
  $VcVars = Join-Path $VsInstall 'VC\Auxiliary\Build\vcvars64.bat'
  if (-not (Test-Path -LiteralPath $VcVars)) {
    throw "Visual Studio x64 environment script was not found at $VcVars"
  }
  $VcVarsCommand = "`"$VcVars`""
  if ($VcVarsVersion) { $VcVarsCommand += " -vcvars_ver=$VcVarsVersion" }
  $EnvironmentLines = & $env:ComSpec /d /s /c "$VcVarsCommand >nul && set"
  if ($LASTEXITCODE -ne 0) {
    throw "Visual Studio x64 environment initialization failed with exit code $LASTEXITCODE"
  }
  foreach ($Line in $EnvironmentLines) {
    $Separator = $Line.IndexOf('=')
    if ($Separator -le 0) { continue }
    $Name = $Line.Substring(0, $Separator)
    $Value = $Line.Substring($Separator + 1)
    [Environment]::SetEnvironmentVariable($Name, $Value, 'Process')
  }
  if (-not $env:VCINSTALLDIR -or -not $env:INCLUDE -or -not $env:LIB) {
    throw 'Visual Studio environment is missing VCINSTALLDIR, INCLUDE, or LIB'
  }
  if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw 'Visual Studio environment did not expose cl.exe on PATH'
  }
  if ($VcVarsVersion -and $env:VCToolsVersion -notlike "$VcVarsVersion.*") {
    throw "Requested MSVC $VcVarsVersion for CUDA $($Shard.build.cudaVersion), but vcvars selected $($env:VCToolsVersion)"
  }
  Write-Phase 'visual-studio-environment' 'complete' "installation=$VsInstall toolset=$($env:VCToolsVersion)"
}

Write-Phase 'worker' 'started' "pid=$PID"
try {
  Start-Transcript -Path $BootstrapLog -Append -Force | Out-Null
  $TranscriptStarted = $true
  Set-ExecutionPolicy Bypass -Scope Process -Force
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  Write-Phase 'chocolatey-bootstrap' 'started'
  if (-not (Get-Command choco -ErrorAction SilentlyContinue)) {
    Invoke-Expression ((New-Object Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))
  }
  Write-Phase 'chocolatey-bootstrap' 'complete'
  Write-Phase 'logging-prerequisites' 'started'
  choco install -y --no-progress awscli python312
  $env:PATH = "C:\Program Files\Amazon\AWSCLIV2;C:\ProgramData\chocolatey\bin;$env:PATH"
  Write-Phase 'logging-prerequisites' 'complete'
  Start-LogForwarder
  Write-Phase 'toolchain-packages' 'started'
  choco install -y --no-progress cmake git maven ninja temurin11 7zip rustup.install visualstudio2022buildtools visualstudio2022-workload-vctools
  choco install -y --no-progress msys2 --params "/NoUpdate"
  Write-Phase 'toolchain-packages' 'complete'
  Import-VisualStudioEnvironment
  $env:PATH = "C:\Program Files\Git\cmd;C:\Program Files\Git\bin;C:\tools\msys64\mingw64\bin;C:\tools\msys64\usr\bin;$env:PATH"
  $JavaHome = Get-ChildItem 'C:\Program Files\Eclipse Adoptium' -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
  if (-not $JavaHome) { $JavaHome = Get-ChildItem 'C:\Program Files\Java' -Directory | Sort-Object Name -Descending | Select-Object -First 1 }
  $env:JAVA_HOME = $JavaHome.FullName
  $env:PATH = "$env:JAVA_HOME\bin;$env:PATH"
  Write-Phase 'msys-toolchain' 'started'
  & C:\tools\msys64\usr\bin\bash.exe -lc "pacman-key --init && pacman-key --populate msys2 && pacman -S --needed --noconfirm base-devel git tar pkg-config unzip p7zip zip autoconf autoconf-archive automake patch make diffutils grep gzip mingw-w64-x86_64-make mingw-w64-x86_64-gnupg mingw-w64-x86_64-cmake mingw-w64-x86_64-nasm mingw-w64-x86_64-toolchain mingw-w64-x86_64-libtool mingw-w64-x86_64-gcc mingw-w64-x86_64-gcc-fortran mingw-w64-x86_64-libwinpthread-git mingw-w64-x86_64-SDL2 mingw-w64-x86_64-ragel mingw-w64-x86_64-sed mingw-w64-x86_64-ninja mingw-w64-x86_64-vulkan-headers mingw-w64-x86_64-vulkan-loader"
  Write-Phase 'msys-toolchain' 'complete'
  Write-Phase 'rust-toolchain' 'started'
  rustup toolchain install stable-x86_64-pc-windows-gnu
  rustup default stable-x86_64-pc-windows-gnu
  $env:CARGO_BUILD_TARGET = 'x86_64-pc-windows-gnu'
  cargo install --locked cbindgen
  if ($LASTEXITCODE -ne 0) { throw 'cbindgen installation failed' }
  Write-Phase 'rust-toolchain' 'complete'
  $SccacheVersion = 'v0.17.0'
  $SccacheFile = "sccache-$SccacheVersion-x86_64-pc-windows-msvc"
  $SccacheDir = Join-Path $ToolchainRoot 'sccache'
  New-Item -ItemType Directory -Force -Path $SccacheDir | Out-Null
  Invoke-WebRequest "https://github.com/mozilla/sccache/releases/download/$SccacheVersion/$SccacheFile.tar.gz" -OutFile (Join-Path $env:TEMP 'sccache.tar.gz') -UseBasicParsing
  tar -xzf (Join-Path $env:TEMP 'sccache.tar.gz') -C $env:TEMP
  Copy-Item (Join-Path $env:TEMP "$SccacheFile\sccache.exe") (Join-Path $SccacheDir 'sccache.exe') -Force
  $env:PATH = "$SccacheDir;$env:PATH"
  $env:SCCACHE_DIR = Join-Path $WorkRoot 'sccache'
  $env:SCCACHE_CACHE_SIZE = '100G'
  $env:SCCACHE_IDLE_TIMEOUT = '0'
  if ($Shard.build.backend -eq 'cuda') {
    Write-Phase 'cuda-toolchain' 'started' "version=$($Shard.build.cudaVersion)"
    $env:CUDA_VERSION = $Shard.build.cudaVersion
    $CudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v$($Shard.build.cudaVersion)"
    if ($Shard.build.cudaVersion -eq '13.5' -and $Shard.architecture -eq 'arm64') {
      New-Item -ItemType Directory -Force -Path $CudaPath | Out-Null
      $CudaRedistBase = 'https://developer.download.nvidia.com/compute/cuda/redist'
      $CudaArm64Packages = @(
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
      foreach ($pkg in $CudaArm64Packages) {
        $pkgName = [System.IO.Path]::GetFileNameWithoutExtension($pkg.Path)
        $pkgZip = Join-Path $WorkRoot "$pkgName.zip"
        $pkgDir = Join-Path $WorkRoot $pkgName
        Invoke-WebRequest "$CudaRedistBase/$($pkg.Path)" -OutFile $pkgZip -UseBasicParsing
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
          if ($LASTEXITCODE -ne 0) { throw "7z extraction failed for $($pkg.Path) with exit code $LASTEXITCODE" }
        } else {
          Expand-Archive -LiteralPath $pkgZip -DestinationPath $pkgDir -Force
        }
        $pkgRoot = Get-ChildItem -LiteralPath $pkgDir -Directory | Select-Object -First 1
        if ($null -eq $pkgRoot) { throw "CUDA 13.5.0 archive $($pkg.Path) did not contain a redistribution root" }
        Copy-Item "$($pkgRoot.FullName)\*" $CudaPath -Recurse -Force
        Remove-Item -LiteralPath $pkgDir,$pkgZip -Recurse -Force -ErrorAction SilentlyContinue
      }
    } elseif ($Shard.build.cudaVersion -eq '13.1') {
      $CudaInstaller = Join-Path $WorkRoot 'cuda_13.1.2_windows_network.exe'
      $CudaInstallerUrl = 'https://developer.download.nvidia.com/compute/cuda/13.1.2/network_installers/cuda_13.1.2_windows_network.exe'
      $CudaInstallerMd5 = '2d5ebeee9c16f9fbe7186ac663bc0d58'
      Invoke-WebRequest $CudaInstallerUrl -OutFile $CudaInstaller -UseBasicParsing
      $ActualCudaInstallerMd5 = (Get-FileHash -LiteralPath $CudaInstaller -Algorithm MD5).Hash.ToLowerInvariant()
      if ($ActualCudaInstallerMd5 -ne $CudaInstallerMd5) {
        throw "CUDA 13.1.2 installer MD5 mismatch: expected $CudaInstallerMd5, got $ActualCudaInstallerMd5"
      }
      # CUDA 13.1 Update 2 ships CRT, NVVM and CCCL separately from nvcc.
      $CudaPackages = 'nvcc_13.1 crt_13.1 nvvm_13.1 thrust_13.1 visual_studio_integration_13.1 cublas_dev_13.1 cusolver_dev_13.1 curand_dev_13.1 nvrtc_dev_13.1 cudart_13.1 cusparse_dev_13.1'
      $CudaInstall = Start-Process -FilePath $CudaInstaller -ArgumentList "-s -n $CudaPackages" -Wait -PassThru
      if ($CudaInstall.ExitCode -ne 0) {
        throw "CUDA 13.1.2 installer failed with exit code $($CudaInstall.ExitCode)"
      }

      $CudnnVersion = '9.19.1.2'
      $CudnnSha256 = 'ffe9788ec702b8b0d26f43cf1fd6f099e312e62dd0b82e9793ff5ee21bd8e00a'
      $CudnnZip = Join-Path $WorkRoot "cudnn-$CudnnVersion-cuda13.zip"
      $CudnnDir = Join-Path $WorkRoot "cudnn-$CudnnVersion-cuda13"
      Invoke-WebRequest "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-$($CudnnVersion)_cuda13-archive.zip" -OutFile $CudnnZip -UseBasicParsing
      $ActualCudnnSha256 = (Get-FileHash -LiteralPath $CudnnZip -Algorithm SHA256).Hash.ToLowerInvariant()
      if ($ActualCudnnSha256 -ne $CudnnSha256) {
        throw "cuDNN $CudnnVersion archive SHA-256 mismatch: expected $CudnnSha256, got $ActualCudnnSha256"
      }
      Remove-Item -LiteralPath $CudnnDir -Recurse -Force -ErrorAction SilentlyContinue
      Expand-Archive -LiteralPath $CudnnZip -DestinationPath $CudnnDir -Force
      $CudnnRoot = Get-ChildItem -LiteralPath $CudnnDir -Directory | Select-Object -First 1
      if ($null -eq $CudnnRoot) { throw "cuDNN $CudnnVersion archive did not contain a redistribution root" }
      Copy-Item "$($CudnnRoot.FullName)\*" $CudaPath -Recurse -Force
    } else {
      $Installer = Join-Path $WorkRoot 'install_cuda_windows.ps1'
      Invoke-WebRequest 'https://raw.githubusercontent.com/KonduitAI/cuda-install/master/.github/actions/install-cuda-windows/install_cuda_windows.ps1' -OutFile $Installer -UseBasicParsing
      & $Installer
    }
    if (-not (Test-Path "$CudaPath\bin\nvcc.exe")) { throw "CUDA installation is incomplete under $CudaPath" }
    if (-not (Test-Path "$CudaPath\include\crt\host_config.h")) {
      throw "CUDA installation is missing compiler runtime headers under $CudaPath"
    }
    $SparseSha256 = ''
    switch ($Shard.build.cudaVersion) {
      '12.6' { $SparseVersion = '12.5.4.2' }
      '12.9' { $SparseVersion = '12.5.10.65' }
      '13.1' {
        $SparseVersion = '12.7.3.1'
        $SparseSha256 = '602cf803627f75a2b123bbf7bf735389721274d0ad486697b43c1f1f74eb29cf'
      }
      default { throw "No cuSPARSE redistribution is pinned for CUDA $($Shard.build.cudaVersion)" }
    }
    $SparseZip = Join-Path $WorkRoot 'cusparse.zip'
    $SparseDir = Join-Path $WorkRoot 'cusparse'
    Invoke-WebRequest "https://developer.download.nvidia.com/compute/cuda/redist/libcusparse/windows-x86_64/libcusparse-windows-x86_64-$SparseVersion-archive.zip" -OutFile $SparseZip -UseBasicParsing
    if ($SparseSha256) {
      $ActualSparseSha256 = (Get-FileHash -LiteralPath $SparseZip -Algorithm SHA256).Hash.ToLowerInvariant()
      if ($ActualSparseSha256 -ne $SparseSha256) {
        throw "cuSPARSE $SparseVersion archive SHA-256 mismatch: expected $SparseSha256, got $ActualSparseSha256"
      }
    }
    Expand-Archive $SparseZip $SparseDir -Force
    $SparseRoot = Get-ChildItem $SparseDir -Directory | Select-Object -First 1
    Copy-Item "$($SparseRoot.FullName)\include\*" "$CudaPath\include\" -Recurse -Force
    Copy-Item "$($SparseRoot.FullName)\lib\x64\*" "$CudaPath\lib\x64\" -Recurse -Force
    if (Test-Path "$($SparseRoot.FullName)\bin") { Copy-Item "$($SparseRoot.FullName)\bin\*" "$CudaPath\bin\" -Recurse -Force }
    if (-not (Test-Path "$CudaPath\include\cusparse_v2.h")) { throw 'cuSPARSE installation is incomplete' }
    $env:CUDA_PATH = $CudaPath
    $env:CUDNN_ROOT_DIR = $CudaPath
    $env:PATH = "$CudaPath\bin;$CudaPath\libnvvp;$env:PATH"
    Write-Phase 'cuda-toolchain' 'complete' "version=$($Shard.build.cudaVersion)"
  }

  $Kill = aws --region $Region ssm get-parameter --name $Config.killSwitchParameter --query 'Parameter.Value' --output text
  if ($LASTEXITCODE -ne 0 -or $Kill -eq 'true') { throw 'Global kill switch is enabled or unreadable' }

  Write-Phase 'source-checkout' 'started' "commit=$($Config.commit)"
  git clone --filter=blob:none $Config.repository $SourceDir
  git -C $SourceDir fetch --depth=1 origin $Config.commit
  git -C $SourceDir checkout --detach $Config.commit
  $Actual = git -C $SourceDir rev-parse HEAD
  if ($Actual.Trim() -ne $Config.commit) { throw "Commit mismatch: $Actual" }
  Write-Phase 'source-checkout' 'complete' "commit=$($Config.commit)"

  $MavenOutput = Join-Path $OutputDir 'maven-repository'
  $SdkOutput = Join-Path $OutputDir 'sdk-assets'
  New-Item -ItemType Directory -Force -Path $MavenOutput,$SdkOutput | Out-Null
  Stop-Transcript | Out-Null
  $TranscriptStarted = $false
  Get-Content $BootstrapLog | Add-Content $BuildLog
  $Arguments = @(
    $BuildDriver, '--config', $ConfigFile,
    '--source', $SourceDir, '--repository', $MavenRepo,
    '--maven-output', $MavenOutput, '--sdk-output', $SdkOutput
  )
  Write-Phase 'matrix-build' 'started'
  $Process = Start-Process python -ArgumentList $Arguments -RedirectStandardOutput $BuildLog -RedirectStandardError "$BuildLog.err" -PassThru -NoNewWindow
  while (-not $Process.HasExited) {
    Start-Sleep -Seconds 15
    $Kill = aws --region $Region ssm get-parameter --name $Config.killSwitchParameter --query 'Parameter.Value' --output text 2>$null
    if ($LASTEXITCODE -ne 0 -or $Kill -eq 'true') {
      taskkill /PID $Process.Id /T /F | Out-Null
      shutdown.exe /s /t 0 /f
      throw 'Global kill switch stopped the build'
    }
    $Process.Refresh()
  }
  if ($Process.ExitCode -ne 0) { throw "Build failed with exit code $($Process.ExitCode)" }
  if (Test-Path "$BuildLog.err") { Get-Content "$BuildLog.err" | Add-Content $BuildLog }
  Write-Phase 'matrix-build' 'complete'
  Write-Phase 'artifact-packaging' 'started'

  python -c "import hashlib,json,pathlib,sys; root=pathlib.Path(sys.argv[1]); c=json.load(open(sys.argv[2])); files=[]; [(lambda p: files.append({'path':p.relative_to(root).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'size':p.stat().st_size}))(p) for p in sorted(root.rglob('*')) if p.is_file()]; json.dump({'schemaVersion':1,'runId':c['runId'],'shard':c['shard']['id'],'commit':c['commit'],'releaseVersion':c['releaseVersion'],'workloads':c['shard']['workloads'],'os':c['shard']['os'],'platform':c['shard']['build']['javacppPlatform'],'backend':c['shard']['build']['backend'],'files':files},open(root/'shard-manifest.json','w'),indent=2,sort_keys=True)" $OutputDir $ConfigFile
  tar -C $MavenOutput -czf (Join-Path $OutputDir 'maven-repository.tar.gz') .
  tar -C $SdkOutput -czf (Join-Path $OutputDir 'sdk-assets.tar.gz') .
  Write-Phase 'artifact-packaging' 'complete'
  $ExitCode = 0
}
catch {
  Write-Phase 'worker' 'failed' $_.Exception.Message
  $_ | Out-String | Tee-Object -FilePath $BuildLog -Append
  $ExitCode = 1
}
finally {
  Write-Phase 'finalize' 'started' "exitCode=$ExitCode"
  if ($TranscriptStarted) {
    Stop-Transcript | Out-Null
    Get-Content $BootstrapLog | Add-Content $BuildLog
    $TranscriptStarted = $false
  }
  New-Item -ItemType File -Force -Path $LogForwarderStop | Out-Null
  if ($LogForwarderProcess) {
    Wait-Process -Id $LogForwarderProcess.Id -Timeout 40 -ErrorAction SilentlyContinue
    $LogForwarderProcess.Refresh()
    if (-not $LogForwarderProcess.HasExited) { Stop-Process -Id $LogForwarderProcess.Id -Force -ErrorAction SilentlyContinue }
  }
  if (Test-Path $LogForwarderError) { Get-Content $LogForwarderError | Add-Content $BuildLog }
  if (Test-Path "$LogForwarderError.stderr") { Get-Content "$LogForwarderError.stderr" | Add-Content $BuildLog }
  @{shard=$Shard.id; exitCode=$ExitCode; completedAt=[DateTimeOffset]::UtcNow.ToUnixTimeSeconds()} | ConvertTo-Json | Set-Content (Join-Path $OutputDir 'status.json')
  Upload-IfPresent $BuildLog 'build.log'
  Upload-IfPresent (Join-Path $OutputDir 'status.json') 'status.json'
  Upload-IfPresent (Join-Path $OutputDir 'maven-repository.tar.gz') 'maven-repository.tar.gz'
  Upload-IfPresent (Join-Path $OutputDir 'sdk-assets.tar.gz') 'sdk-assets.tar.gz'
  Upload-IfPresent (Join-Path $OutputDir 'shard-manifest.json') 'shard-manifest.json'
  shutdown.exe /s /t 0 /f
}
exit $ExitCode
