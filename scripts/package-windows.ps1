param(
  [Parameter(Mandatory = $true)]
  [ValidateSet("x64", "arm64")]
  [string]$Arch,
  [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$HostArch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToLowerInvariant()
if ($HostArch -ne $Arch) {
  throw (
    "A native $Arch Electron package requires a $Arch Windows host. " +
    "The worker follows the architecture of the selected Python runtime. Current host: $HostArch."
  )
}
if ($env:OMNI_ENGINE_BUILD_PROFILE -ceq "cuda128" -and ($Arch -ne "x64" -or $SkipBuild.IsPresent)) {
  throw "Packaging the cuda128 profile requires a fresh worker build on native Windows x64."
}
if ($Arch -eq "arm64" -and -not $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT -and -not $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT_SHA256) {
  if ($SkipBuild.IsPresent) { throw "Native ARM64 -SkipBuild requires its prepared sealed worker stage." }
  $NativeStage = Join-Path ([System.IO.Path]::GetTempPath()) ("omni-arm64-runtime-" + [System.Guid]::NewGuid().ToString("N"))
  $NativeEnvironmentFile = "$NativeStage.environment.json"
  try {
    & python -I (Join-Path $PSScriptRoot "prepare-windows-arm64-runtime.py") --output-directory $NativeStage --environment-file $NativeEnvironmentFile
    if ($LASTEXITCODE -ne 0) { throw "Native Windows ARM64 runtime preparation failed." }
    $NativeEnvironment = Get-Content -LiteralPath $NativeEnvironmentFile -Raw | ConvertFrom-Json
    foreach ($Property in $NativeEnvironment.PSObject.Properties) {
      [System.Environment]::SetEnvironmentVariable($Property.Name, [string]$Property.Value, "Process")
    }
  } finally {
    if (Test-Path -LiteralPath $NativeEnvironmentFile -PathType Leaf) { Remove-Item -LiteralPath $NativeEnvironmentFile }
  }
}
$NativeSourceBuild = $env:OMNI_WINDOWS_ARM64_SOURCE_BUILD -ceq "1"
$NativeCandidate = $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT -or $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT_SHA256
$NativeSignedQualification = -not [string]::IsNullOrEmpty($env:OMNI_NATIVE_ARM64_SIGNED_COMMIT)
if (($env:OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE -or $NativeSignedQualification) -and -not $NativeCandidate) {
  throw "Native ARM64 signing or CUDA staging requires the exact native worker qualification inputs."
}
if ($NativeCandidate) {
  if ($Arch -ne "arm64" -or (-not $NativeSourceBuild -and ($SkipBuild.IsPresent -or $env:GITHUB_ACTIONS -ceq "true" -or $env:OMNI_RELEASE_COMMIT)) -or
      $env:OMNI_MINI_CUDA_SIDECAR_STAGE -or
      ($env:OMNI_ENGINE_BUILD_PROFILE -and $env:OMNI_ENGINE_BUILD_PROFILE -cne "default")) {
    throw "The native ARM64 worker candidate requires a fresh local ARM64 desktop package without hosted release or x64 CUDA stages."
  }
  if (-not $NativeSourceBuild -and -not $NativeSignedQualification -and ($env:WIN_CSC_LINK -or $env:WIN_CSC_KEY_PASSWORD -or $env:CSC_LINK -or $env:CSC_KEY_PASSWORD)) {
    throw "Unsigned native ARM64 qualification cannot use signing credentials."
  }
  if (-not $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT -or $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT_SHA256 -cnotmatch '^[a-f0-9]{64}$') {
    throw "Select both the native ARM64 worker qualification receipt and its exact SHA-256."
  }
  if ((Get-FileHash -LiteralPath $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT -Algorithm SHA256).Hash.ToLowerInvariant() -cne $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT_SHA256) {
    throw "The selected native ARM64 worker receipt differs from its original SHA-256."
  }
  if ($NativeSignedQualification) {
    & node (Join-Path $RepoRoot "tests\checks\windows-arm64-signed-qualification.cjs") package | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Signed native ARM64 preflight failed." }
  } elseif ($NativeSourceBuild) {
    & node (Join-Path $RepoRoot "tests\checks\windows-arm64-source-build.cjs") | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Native ARM64 source package preflight failed." }
  }
}

Push-Location $RepoRoot
try {
  if (-not $SkipBuild.IsPresent) {
    & npm.cmd run build
    if ($LASTEXITCODE -ne 0) {
      throw "Desktop build failed with exit code $LASTEXITCODE."
    }
    if (-not $NativeCandidate) {
      & npm.cmd run build:engine:win
      if ($LASTEXITCODE -ne 0) {
        throw "Engine build failed with exit code $LASTEXITCODE."
      }
    }
  } elseif (-not $NativeSourceBuild) {
    $EngineExecutable = Join-Path $RepoRoot "engine-dist\\omni-engine\\omni-engine.exe"
    if (-not (Test-Path -LiteralPath $EngineExecutable -PathType Leaf)) {
      throw "-SkipBuild requires an existing worker at $EngineExecutable."
    }
  }

  $SigningLink = if ($env:WIN_CSC_LINK) {
    $env:WIN_CSC_LINK
  } else {
    $env:CSC_LINK
  }
  $SigningPassword = if ($env:WIN_CSC_KEY_PASSWORD) {
    $env:WIN_CSC_KEY_PASSWORD
  } else {
    $env:CSC_KEY_PASSWORD
  }
  if (
    [string]::IsNullOrWhiteSpace($SigningLink) -and
    -not [string]::IsNullOrWhiteSpace($SigningPassword)
  ) {
    throw "A signing password was provided without a Windows signing certificate."
  }
  if ([string]::IsNullOrWhiteSpace($SigningLink)) {
    # Avoid silently signing with an unrelated certificate installed on the
    # runner. Unsigned output is explicitly recorded as signed-ready evidence.
    $env:CSC_IDENTITY_AUTO_DISCOVERY = "false"
  }
  $ForceCodeSigning = if ([string]::IsNullOrWhiteSpace($SigningLink)) {
    "false"
  } else {
    "true"
  }
  $BuilderArguments = @(
    "electron-builder",
    "--win",
    "nsis",
    "zip",
    "--$Arch",
    "--publish",
    "never"
  )
  if ($NativeCandidate) {
    $BuilderArguments += @("--config", (Join-Path $PSScriptRoot "windows-arm64-qualification-builder.cjs"))
  } else {
    $BuilderArguments += "--config.forceCodeSigning=$ForceCodeSigning"
  }
  & npx.cmd @BuilderArguments
  if ($LASTEXITCODE -ne 0) {
    throw "Windows packaging failed with exit code $LASTEXITCODE."
  }
}
finally {
  Pop-Location
}
