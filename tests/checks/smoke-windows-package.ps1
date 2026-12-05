param(
  [Parameter(Mandatory = $true)]
  [ValidateSet("x64", "arm64")]
  [string]$Arch,
  [Parameter(Mandatory = $true)]
  [ValidateSet("x64", "arm64")]
  [string]$ExpectedWorkerArch,
  [string]$SourceCommit = "",
  [string]$ReleaseRoot = ""
)

$ErrorActionPreference = "Stop"
$NativeSourceBuild = $env:OMNI_WINDOWS_ARM64_SOURCE_BUILD -ceq "1"
if ($env:GITHUB_ACTIONS -ceq "true" -and -not $env:OMNI_MINI_CUDA_SIDECAR_STAGE -and -not ($NativeSourceBuild -and $env:OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE)) {
  throw "The Windows $Arch CI package needs its compiled Mini CUDA sidecar stage."
}
if ($env:OMNI_MINI_CUDA_SIDECAR_STAGE -and $ExpectedWorkerArch -cne "x64") {
  throw "The Windows Mini CUDA sidecar requires the verified x64 worker ABI."
}
$ExpectedSigningText = if ($env:OMNI_EXPECT_SIGNED) {
  $env:OMNI_EXPECT_SIGNED.Trim()
} else {
  "0"
}
if ($ExpectedSigningText -notin @("0", "1")) {
  throw "OMNI_EXPECT_SIGNED must be 0 or 1."
}
$ExpectedSigned = $ExpectedSigningText -eq "1"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$PackageMetadata = Get-Content -LiteralPath (Join-Path $RepoRoot "package.json") -Raw | ConvertFrom-Json
$ProductName = [string]$PackageMetadata.build.productName
if (-not (
  ($PackageMetadata.name -ceq "magnum-ai" -and $ProductName -ceq "Magnum AI" -and $PackageMetadata.build.appId -ceq "ai.magnum.studio") -or
  ($PackageMetadata.name -ceq "omni-agi-studio" -and $ProductName -ceq "Omni AGI Studio" -and $PackageMetadata.build.appId -ceq "ai.omniagi.studio")
)) { throw "The package product identity is unsupported or inconsistent." }
$DesktopExecutableName = "$ProductName.exe"
$NativeCandidate = $ExpectedWorkerArch -ceq "arm64" -or $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT -or $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT_SHA256
$NativeCudaStage = $env:OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE
$NativeSignedQualification = -not [string]::IsNullOrEmpty($env:OMNI_NATIVE_ARM64_SIGNED_COMMIT)
$NativeCodecBundle = $env:OMNI_NATIVE_ARM64_CODEC_BUNDLE
$RequestedCudaProbe = $env:OMNI_NATIVE_ARM64_CUDA_PROBE
if ($RequestedCudaProbe -and $RequestedCudaProbe -cnotin @("0", "1")) {
  throw "OMNI_NATIVE_ARM64_CUDA_PROBE must be 0 or 1."
}
$NativeCudaProbe = $RequestedCudaProbe -ceq "1"
if (($NativeCodecBundle -or $NativeCudaProbe) -and -not $NativeSignedQualification) {
  throw "Installed native codec and CUDA qualification require the explicit signed ARM64 package mode."
}
if (($NativeCudaStage -or $NativeSignedQualification) -and -not $NativeCandidate) {
  throw "Native ARM64 signing or CUDA evidence requires the native ARM64 worker qualification."
}
$VerifiedSourceCommit = $null
if ($NativeCandidate) {
  if ($Arch -ne "arm64" -or $ExpectedWorkerArch -ne "arm64" -or
      (-not $NativeSourceBuild -and ($env:GITHUB_ACTIONS -ceq "true" -or $env:OMNI_RELEASE_COMMIT)) -or $env:OMNI_MINI_CUDA_SIDECAR_STAGE -or
      -not $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT -or $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT_SHA256 -cnotmatch '^[a-f0-9]{64}$') {
    throw "Native ARM64 qualification smoke requires the exact candidate receipt/SHA and a local ARM64 package."
  }
  if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString() -ne "Arm64") {
    throw "Native ARM64 qualification smoke requires a Windows ARM64 host."
  }
  $CandidateReceipt = (Resolve-Path -LiteralPath $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT).Path
  if ($NativeSourceBuild) {
    $VerifiedSourceCommit = (& node (Join-Path $PSScriptRoot "windows-arm64-source-build.cjs") | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $VerifiedSourceCommit -cnotmatch '^[a-f0-9]{40}$' -or
        ($SourceCommit -and $SourceCommit -cne $VerifiedSourceCommit)) {
      throw "Native ARM64 source package smoke requires the exact verified source commit."
    }
  } elseif ($NativeSignedQualification) {
    if (-not $ExpectedSigned) { throw "Set OMNI_EXPECT_SIGNED=1 for signed native ARM64 qualification smoke." }
    $VerifiedSourceCommit = (& node (Join-Path $PSScriptRoot "windows-arm64-signed-qualification.cjs") smoke | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $VerifiedSourceCommit -cnotmatch '^[a-f0-9]{40}$' -or
        ($SourceCommit -and $SourceCommit -cne $VerifiedSourceCommit)) {
      throw "Signed native ARM64 smoke requires the exact verified source commit."
    }
  } elseif ($SourceCommit -or $ExpectedSigned) {
    throw "Unsigned native ARM64 qualification does not accept a release commit or signing expectation."
  }
  if (-not $ReleaseRoot) {
    if ($NativeSourceBuild) { $ReleaseRoot = Join-Path $RepoRoot "release" }
    else {
      $Folder = if ($NativeSignedQualification) { "desktop-native-arm64-signed-qualification" } else { "desktop-native-arm64-candidate" }
      $ReleaseRoot = Join-Path (Split-Path -Parent $CandidateReceipt) $Folder
    }
  }
} else {
  $ActualSourceCommit = (& git -C $RepoRoot rev-parse --verify "HEAD^{commit}" | Out-String).Trim().ToLowerInvariant()
  if ($LASTEXITCODE -ne 0 -or $ActualSourceCommit -notmatch '^[a-f0-9]{40}$') {
    throw "Could not resolve the checked-out package source commit."
  }
  $VerifiedSourceCommit = if (-not [string]::IsNullOrWhiteSpace($SourceCommit)) {
    $SourceCommit.Trim().ToLowerInvariant()
  } elseif (-not [string]::IsNullOrWhiteSpace($env:OMNI_RELEASE_COMMIT)) {
    $env:OMNI_RELEASE_COMMIT.Trim().ToLowerInvariant()
  } elseif (-not [string]::IsNullOrWhiteSpace($env:GITHUB_SHA)) {
    $env:GITHUB_SHA.Trim().ToLowerInvariant()
  } else {
    $ActualSourceCommit
  }
  if ($VerifiedSourceCommit -notmatch '^[a-f0-9]{40}$') {
    throw "-SourceCommit must be a full 40-hex Git commit SHA."
  }
  if ($VerifiedSourceCommit -ne $ActualSourceCommit) {
    throw "Package source commit $ActualSourceCommit does not match verified commit $VerifiedSourceCommit."
  }
}
if (-not $ReleaseRoot) {
  $ReleaseRoot = Join-Path $RepoRoot "release"
}
$ReleaseRoot = (Resolve-Path -LiteralPath $ReleaseRoot).Path
$Scratch = Join-Path ([System.IO.Path]::GetTempPath()) (
  "omni-package-smoke-$Arch-" + [System.Guid]::NewGuid().ToString("N")
)
$ZipRoot = Join-Path $Scratch "zip"
$InstallRoot = Join-Path $Scratch "installed"
[System.IO.Directory]::CreateDirectory($Scratch) | Out-Null
$SmokeFailure = $null

function Get-OneArtifact {
  param(
    [Parameter(Mandatory = $true)]
    [string]$Extension
  )
  $CandidateSuffix = if ($NativeCandidate -and -not $NativeSourceBuild -and -not $NativeSignedQualification) { "-native-candidate" } else { "" }
  $Matches = @(
    Get-ChildItem -LiteralPath $ReleaseRoot -File |
      Where-Object {
        $_.Name -like "*-Windows-$Arch$CandidateSuffix.$Extension"
      }
  )
  if ($Matches.Count -ne 1) {
    throw "Expected one Windows $Arch .$Extension artifact, found $($Matches.Count)."
  }
  return $Matches[0]
}

function Get-PeArchitecture {
  param(
    [Parameter(Mandatory = $true)]
    [string]$Path
  )
  $Stream = [System.IO.File]::OpenRead($Path)
  $Reader = [System.IO.BinaryReader]::new($Stream)
  try {
    if ($Reader.ReadUInt16() -ne 0x5A4D) {
      throw "$Path is not a PE executable."
    }
    $Stream.Seek(0x3C, [System.IO.SeekOrigin]::Begin) | Out-Null
    $PeOffset = $Reader.ReadInt32()
    $Stream.Seek($PeOffset, [System.IO.SeekOrigin]::Begin) | Out-Null
    if ($Reader.ReadUInt32() -ne 0x00004550) {
      throw "$Path has an invalid PE signature."
    }
    $Machine = $Reader.ReadUInt16()
    switch ($Machine) {
      0x8664 { return "x64" }
      0xAA64 { return "arm64" }
      default { throw ("Unsupported PE machine 0x{0:X4} in {1}." -f $Machine, $Path) }
    }
  }
  finally {
    $Reader.Dispose()
  }
}

function Get-SignatureRecord {
  param(
    [Parameter(Mandatory = $true)]
    [string]$Path
  )
  $Signature = Get-AuthenticodeSignature -LiteralPath $Path
  return @{
    status = $Signature.Status.ToString()
    valid = $Signature.Status -eq [System.Management.Automation.SignatureStatus]::Valid
    signerSubject = if ($null -ne $Signature.SignerCertificate) {
      $Signature.SignerCertificate.Subject
    } else {
      ""
    }
    signerThumbprint = if ($null -ne $Signature.SignerCertificate) {
      $Signature.SignerCertificate.Thumbprint
    } else {
      ""
    }
    timestampSubject = if ($null -ne $Signature.TimeStamperCertificate) {
      $Signature.TimeStamperCertificate.Subject
    } else {
      ""
    }
  }
}

function Get-DesktopCompliance {
  param(
    [Parameter(Mandatory = $true)]
    [string]$PackageRoot,
    [Parameter(Mandatory = $true)]
    [string]$Label
  )
  $Serialized = @(
    & node (Join-Path $RepoRoot "tests\checks\verify-packaged-compliance.mjs") `
      --repo-root $RepoRoot `
      --desktop-dir $PackageRoot
  ) -join [Environment]::NewLine
  if ($LASTEXITCODE -ne 0) {
    throw "$Label packaged compliance verification failed with exit code $LASTEXITCODE."
  }
  $Report = $Serialized | ConvertFrom-Json
  if (
    $Report.schemaVersion -ne 1 -or
    $Report.kind -ne "desktop-artifact-compliance" -or
    [int64]$Report.legalFilesVerified -lt 10 -or
    $Report.ffmpegExecutableBundled -ne $false -or
    [string]$Report.ffmpegPolicySha256 -notmatch '^[a-f0-9]{64}$'
  ) {
    throw "$Label did not pass packaged desktop legal and FFmpeg compliance."
  }
  return $Report
}

function Get-PortableRuntimeRecord {
  param([Parameter(Mandatory = $true)][string]$PackageRoot)
  $ReceiptArguments = @("--directory", $PackageRoot)
  if ($VerifiedSourceCommit) { $ReceiptArguments += @("--source-commit", $VerifiedSourceCommit) }
  $Serialized = @(& node (Join-Path $RepoRoot "tests\checks\verify-portable-runtime.mjs") @ReceiptArguments) -join [Environment]::NewLine
  if ($LASTEXITCODE -ne 0) { throw "Packaged portable runtime receipt verification failed." }
  $Record = $Serialized | ConvertFrom-Json
  if ($Record.portableProtocol -ne 1 -or $Record.sourceCommit -ne $VerifiedSourceCommit -or $Record.runtimeReceiptVerified -ne $true -or $Record.selectedInstanceTested -ne $false -or $Record.destinationReservationTested -ne $false -or $Record.neuralAcceptanceTested -ne $false) {
    throw "Portable runtime verification returned an invalid or overstated receipt."
  }
  return $Record
}

function Remove-TreeWithRetry {
  param(
    [Parameter(Mandatory = $true)]
    [string]$Path,
    [int]$Attempts = 60
  )
  for ($Attempt = 1; $Attempt -le $Attempts; $Attempt++) {
    if (-not (Test-Path -LiteralPath $Path)) {
      return
    }
    try {
      Remove-Item -LiteralPath $Path -Recurse -Force -ErrorAction Stop
      return
    }
    catch {
      if ($Attempt -eq $Attempts) {
        throw
      }
      # Windows can briefly retain mapped PyInstaller extensions while an
      # emulated worker finishes process teardown.
      Start-Sleep -Milliseconds 1000
    }
  }
}

function Stop-ProcessesUnderRoot {
  param(
    [Parameter(Mandatory = $true)]
    [string]$Root,
    [int]$Attempts = 20
  )
  $NormalizedRoot = [System.IO.Path]::GetFullPath($Root).TrimEnd(
    [System.IO.Path]::DirectorySeparatorChar,
    [System.IO.Path]::AltDirectorySeparatorChar
  ) + [System.IO.Path]::DirectorySeparatorChar
  for ($Attempt = 1; $Attempt -le $Attempts; $Attempt++) {
    $Processes = @(
      Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object {
          if (-not $_.ExecutablePath) {
            return $false
          }
          try {
            $ExecutablePath = [System.IO.Path]::GetFullPath(
              [string]$_.ExecutablePath
            )
            return $ExecutablePath.StartsWith(
              $NormalizedRoot,
              [System.StringComparison]::OrdinalIgnoreCase
            )
          }
          catch {
            return $false
          }
        }
    )
    if ($Processes.Count -eq 0) {
      return
    }
    foreach ($Process in $Processes) {
      & taskkill.exe /PID $Process.ProcessId /T /F *> $null
    }
    Start-Sleep -Milliseconds 500
  }
  throw "Processes launched from $Root did not exit during package cleanup."
}

function Get-InstalledAppExecutable {
  param(
    [Parameter(Mandatory = $true)]
    [string]$InstallRoot,
    [Parameter(Mandatory = $true)]
    [string]$WorkerPath
  )
  # The worker is at <app>/resources/engine-runtime/omni-engine.exe.
  $WorkerAppRoot = Split-Path -Parent (
    Split-Path -Parent (
      Split-Path -Parent $WorkerPath
    )
  )
  $Expected = Join-Path $WorkerAppRoot $DesktopExecutableName
  $Matches = if (Test-Path -LiteralPath $Expected -PathType Leaf) {
    @((Get-Item -LiteralPath $Expected -Force))
  } else {
    @(
      Get-ChildItem `
        -LiteralPath $InstallRoot `
        -Recurse `
        -Force `
        -File `
        -Filter $DesktopExecutableName
    )
  }
  if ($Matches.Count -ne 1) {
    $InstalledExecutables = @(
      Get-ChildItem -LiteralPath $InstallRoot -Recurse -Force -File -Filter "*.exe" |
        ForEach-Object { $_.FullName.Substring($InstallRoot.Length) }
    )
    throw (
      "Installed package must contain exactly one $DesktopExecutableName; found " +
      "$($Matches.Count). Installed executables: " +
      ($InstalledExecutables -join ", ")
    )
  }
  return $Matches[0]
}

function Get-MiniCudaSidecar([System.IO.FileInfo]$Worker) {
  $Resources = Split-Path -Parent $Worker.DirectoryName
  $Python = if ($env:OMNI_BUILD_PYTHON) { $env:OMNI_BUILD_PYTHON } else { "python" }
  if ($env:GITHUB_ACTIONS -ceq "true") {
    & $Python (Join-Path $PSScriptRoot "verify-mini-vulkan-package.py") --resources $Resources `
      --platform windows --worker-arch $ExpectedWorkerArch | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Packaged Mini Vulkan sidecar verification failed." }
  }
  $CudaStage = if ($NativeCandidate) { $NativeCudaStage } else { $env:OMNI_MINI_CUDA_SIDECAR_STAGE }
  if (-not $CudaStage) { return }
  $Receipt = & $Python (Join-Path $RepoRoot "scripts\build-mini-cuda-kernel.py") `
    --verify-desktop-package $Resources --staged-directory $CudaStage --desktop-arch $Arch
  if ($LASTEXITCODE -ne 0) { throw "Packaged Mini CUDA sidecar verification failed." }
  return ($Receipt | ConvertFrom-Json)
}

function Get-NativeArm64CandidateRecord([System.IO.FileInfo]$Worker) {
  if (-not $NativeCandidate) { return }
  $Resources = Split-Path -Parent $Worker.DirectoryName
  $Python = if ($env:OMNI_BUILD_PYTHON) { $env:OMNI_BUILD_PYTHON } else { "python" }
  $PayloadArguments = @("-I", (Join-Path $RepoRoot "scripts\build-windows-arm64-frozen-candidate.py"),
    "--verify-package-candidate", $CandidateReceipt, "--receipt-sha256", $env:OMNI_NATIVE_ARM64_WORKER_RECEIPT_SHA256, "--resources", $Resources)
  if ($NativeCudaStage) { $PayloadArguments += @("--native-cuda-stage", $NativeCudaStage) }
  $Payload = & $Python @PayloadArguments
  if ($LASTEXITCODE -ne 0) { throw "Packaged native ARM64 candidate did not match its sealed payload." }
  $Vulkan = & $Python -I (Join-Path $PSScriptRoot "verify-mini-vulkan-package.py") --resources $Resources `
    --platform windows --worker-arch arm64
  if ($LASTEXITCODE -ne 0) { throw "Packaged native ARM64 Mini Vulkan verification failed." }
  $Record = $Payload | ConvertFrom-Json
  return @{
    workerReceiptSha256 = $Record.receiptSha256
    desktopPayloadInventorySha256 = $Record.desktopPayloadInventorySha256
    payloadInventorySha256 = $Record.desktopPayloadInventorySha256
    workerExecutableSha256 = $Record.workerExecutableSha256
    pythonDllSha256 = $Record.pythonDllSha256
    workerPeMachine = $Record.workerPeMachine
    pythonPeMachine = $Record.pythonPeMachine
    nativeFormatLibrariesPeVerified = $Record.nativeFormatLibrariesPeVerified
    workerArchitecture = $Record.workerArchitecture
    payloadBytesVerified = $true
    miniVulkan = $Vulkan | ConvertFrom-Json
  }
}

try {
  $Zip = Get-OneArtifact -Extension "zip"
  $Installer = Get-OneArtifact -Extension "exe"
  Write-Host "Package smoke [$Arch]: expanding ZIP artifact."
  Expand-Archive -LiteralPath $Zip.FullName -DestinationPath $ZipRoot
  $ZipWorkers = @(
    Get-ChildItem -Path $ZipRoot -Recurse -File -Filter "omni-engine.exe" |
      Where-Object { $_.FullName -like "*engine-runtime*" }
  )
  if ($ZipWorkers.Count -ne 1) {
    throw "ZIP package must contain exactly one resources/engine-runtime/omni-engine.exe."
  }
  $ZipWorkerArch = Get-PeArchitecture -Path $ZipWorkers[0].FullName
  if ($ZipWorkerArch -ne $ExpectedWorkerArch) {
    throw "ZIP worker architecture $ZipWorkerArch does not match expected $ExpectedWorkerArch."
  }
  $ZipMiniCuda = Get-MiniCudaSidecar $ZipWorkers[0]
  $ZipNativeCandidate = Get-NativeArm64CandidateRecord $ZipWorkers[0]
  $ZipApps = @(
    Get-ChildItem -Path $ZipRoot -Recurse -Force -File -Filter $DesktopExecutableName
  )
  if ($ZipApps.Count -ne 1) {
    throw "ZIP package must contain exactly one $DesktopExecutableName."
  }
  $ZipAppArch = Get-PeArchitecture -Path $ZipApps[0].FullName
  if ($ZipAppArch -ne $Arch) {
    throw "ZIP desktop architecture $ZipAppArch does not match package architecture $Arch."
  }
  $ZipSmoke = & (Join-Path $PSScriptRoot "smoke-engine.ps1") `
    -Executable $ZipWorkers[0].FullName `
    -BrainRoot (Join-Path $Scratch "zip-brain") `
    -HealthOnly

  Write-Host "Package smoke [$Arch]: silently installing NSIS artifact."
  $Install = Start-Process `
    -FilePath $Installer.FullName `
    -ArgumentList @("/S", "/D=$InstallRoot") `
    -Wait `
    -PassThru
  if ($Install.ExitCode -ne 0) {
    throw "NSIS silent installation failed with exit code $($Install.ExitCode)."
  }
  $InstalledWorkers = @(
    Get-ChildItem -Path $InstallRoot -Recurse -File -Filter "omni-engine.exe" |
      Where-Object { $_.FullName -like "*engine-runtime*" }
  )
  if ($InstalledWorkers.Count -ne 1) {
    throw "Installed package must contain exactly one resources/engine-runtime/omni-engine.exe."
  }
  $InstalledWorkerArch = Get-PeArchitecture -Path $InstalledWorkers[0].FullName
  if ($InstalledWorkerArch -ne $ExpectedWorkerArch) {
    throw "Installed worker architecture $InstalledWorkerArch does not match expected $ExpectedWorkerArch."
  }
  $InstalledMiniCuda = Get-MiniCudaSidecar $InstalledWorkers[0]
  $InstalledNativeCandidate = Get-NativeArm64CandidateRecord $InstalledWorkers[0]
  # Resolve the desktop binary immediately after installation. This separates
  # extraction failures from anything exercised by the neural worker smoke.
  $AppExecutable = Get-InstalledAppExecutable `
    -InstallRoot $InstallRoot `
    -WorkerPath $InstalledWorkers[0].FullName
  $AppArch = Get-PeArchitecture -Path $AppExecutable.FullName
  if ($AppArch -ne $Arch) {
    throw "Installed app architecture $AppArch does not match package architecture $Arch."
  }
  $ZipCompliance = Get-DesktopCompliance `
    -PackageRoot $ZipRoot `
    -Label "Windows ZIP"
  $InstalledCompliance = Get-DesktopCompliance `
    -PackageRoot $InstallRoot `
    -Label "Windows NSIS install"
  $ZipPortable = Get-PortableRuntimeRecord -PackageRoot $ZipApps[0].DirectoryName
  $InstalledPortable = Get-PortableRuntimeRecord -PackageRoot $AppExecutable.DirectoryName
  if (
    $ZipCompliance.ffmpegPolicySha256 -ne
    $InstalledCompliance.ffmpegPolicySha256
  ) {
    throw "Windows package formats were verified against different FFmpeg policies."
  }
  $InstallerSignature = Get-SignatureRecord -Path $Installer.FullName
  $ZipAppSignature = Get-SignatureRecord -Path $ZipApps[0].FullName
  $InstalledAppSignature = Get-SignatureRecord -Path $AppExecutable.FullName
  $SignatureRecords = @(
    $InstallerSignature,
    $ZipAppSignature,
    $InstalledAppSignature
  )
  $ValidSignatureCount = @(
    $SignatureRecords | Where-Object { $_.valid -eq $true }
  ).Count
  $InvalidSignatureCount = @(
    $SignatureRecords |
      Where-Object { $_.status -notin @("Valid", "NotSigned") }
  ).Count
  $FullySigned = $ValidSignatureCount -eq $SignatureRecords.Count
  if ($InvalidSignatureCount -gt 0) {
    throw "One or more Windows artifacts has an invalid Authenticode signature."
  }
  if ($ValidSignatureCount -gt 0 -and -not $FullySigned) {
    throw "Windows package signing is inconsistent across installer and desktop binaries."
  }
  if ($ExpectedSigned -and -not $FullySigned) {
    throw "Signing credentials were configured, but the Windows package is not fully signed."
  }
  if ($NativeCandidate -and -not $NativeSourceBuild -and -not $NativeSignedQualification -and $FullySigned) {
    throw "Unsigned native ARM64 qualification artifacts must remain unsigned."
  }
  if ($NativeSignedQualification -or ($NativeSourceBuild -and $FullySigned)) {
    $Signer = $SignatureRecords[0].signerThumbprint
    foreach ($Record in $SignatureRecords) {
      if (-not $Record.valid -or $Record.signerThumbprint -cne $Signer -or $Signer -notmatch '^[a-f0-9A-F]{40}$' -or
          [string]::IsNullOrWhiteSpace($Record.timestampSubject)) {
        throw "Signed native ARM64 qualification needs matching timestamped signatures on the installer and both app copies."
      }
    }
  }

  Write-Host "Package smoke [$Arch]: checking installed worker health."
  $InstalledSmoke = & (Join-Path $PSScriptRoot "smoke-engine.ps1") `
    -Executable $InstalledWorkers[0].FullName `
    -BrainRoot (Join-Path $Scratch "installed-brain") `
    -HealthOnly

  if (-not (Test-Path -LiteralPath $AppExecutable.FullName -PathType Leaf)) {
    throw "Installed desktop executable disappeared during the worker smoke."
  }

  $AppLaunched = $false
  $DesktopShellLaunched = $false
  $HostArch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToLowerInvariant()
  if ($Arch -eq $HostArch) {
    $PreviousExecutable = $env:OMNI_E2E_EXECUTABLE
    try {
      Write-Host "Package smoke [$Arch]: opening the installed desktop shell."
      $env:OMNI_E2E_EXECUTABLE = $AppExecutable.FullName
      Push-Location $RepoRoot
      try {
        & npm.cmd run test:ui:packaged-shell
        if ($LASTEXITCODE -ne 0) {
          throw "Installed $Arch desktop shell test failed with exit code $LASTEXITCODE."
        }
      }
      finally {
        Pop-Location
        try {
          Stop-ProcessesUnderRoot -Root $InstallRoot
        }
        catch {
          Write-Warning "Installed desktop teardown will be retried during package cleanup: $_"
        }
      }
      $AppLaunched = $true
      $DesktopShellLaunched = $true
    }
    finally {
      $env:OMNI_E2E_EXECUTABLE = $PreviousExecutable
    }
  }

  $EvidencePath = Join-Path $ReleaseRoot "windows-package-smoke-$Arch.json"
  $LaunchSkipReason = if ($AppLaunched) {
    ""
  } else {
    "Package architecture $Arch does not match runner architecture $HostArch."
  }
  $PackageEvidence = @{
    sourceCommit = $VerifiedSourceCommit
    architecture = $Arch
    zip = @{
      name = $Zip.Name
      bytes = (Get-Item -LiteralPath $Zip.FullName).Length
      sha256 = (Get-FileHash -Algorithm SHA256 $Zip.FullName).Hash.ToLowerInvariant()
      packagedWorker = $ZipWorkers[0].FullName.Substring($ZipRoot.Length)
      packagedWorkerArchitecture = $ZipWorkerArch
      desktopArchitecture = $ZipAppArch
      desktopSignature = $ZipAppSignature
      rpcSmoke = $ZipSmoke | ConvertFrom-Json
      compliance = $ZipCompliance
      portableRuntime = $ZipPortable
      miniCudaSidecar = $ZipMiniCuda
    }
    nsis = @{
      name = $Installer.Name
      bytes = (Get-Item -LiteralPath $Installer.FullName).Length
      sha256 = (Get-FileHash -Algorithm SHA256 $Installer.FullName).Hash.ToLowerInvariant()
      silentInstall = $true
      packagedWorker = $InstalledWorkers[0].FullName.Substring($InstallRoot.Length)
      packagedWorkerArchitecture = $InstalledWorkerArch
      desktopArchitecture = $AppArch
      installerSignature = $InstallerSignature
      desktopSignature = $InstalledAppSignature
      rpcSmoke = $InstalledSmoke | ConvertFrom-Json
      desktopLaunch = $AppLaunched
      desktopShellLaunched = $DesktopShellLaunched
      neuralAcceptanceTested = $false
      desktopLaunchSkippedReason = $LaunchSkipReason
      compliance = $InstalledCompliance
      portableRuntime = $InstalledPortable
      miniCudaSidecar = $InstalledMiniCuda
    }
    signing = @{
      expectedSigned = $ExpectedSigned
      fullySigned = $FullySigned
      state = if ($FullySigned) {
        "signed"
      } else {
        "unsigned-signed-ready"
      }
    }
  }
  if ($NativeCandidate) {
    if (-not $DesktopShellLaunched) { throw "Native ARM64 package qualification requires its installed desktop shell smoke." }
    $PackageEvidence["cudaDeviceTested"] = $false
    if ($NativeSourceBuild) {
      $CurrentSourceCommit = (& node (Join-Path $PSScriptRoot "windows-arm64-source-build.cjs") | Out-String).Trim()
      if ($LASTEXITCODE -ne 0 -or $CurrentSourceCommit -cne $VerifiedSourceCommit) {
        throw "Native ARM64 source changed before recording package smoke evidence."
      }
      $DependencyReceipt = Join-Path (Split-Path -Parent $CandidateReceipt) "dependency-qualification.json"
      $DependencyLock = $env:OMNI_NATIVE_ARM64_DEPENDENCY_LOCK
      $PackageEvidence["scope"] = "native-windows-arm64-source-package-smoke"
      $PackageEvidence.zip["nativeWorker"] = $ZipNativeCandidate
      $PackageEvidence.nsis["nativeWorker"] = $InstalledNativeCandidate
      $PackageEvidence["nativeSourceBuild"] = @{
        dependencyReceiptSha256 = (Get-FileHash -LiteralPath $DependencyReceipt -Algorithm SHA256).Hash.ToLowerInvariant()
        runtimeWheelLockSha256 = (Get-FileHash -LiteralPath $DependencyLock -Algorithm SHA256).Hash.ToLowerInvariant()
        dependencyReceipt = [System.IO.File]::ReadAllText($DependencyReceipt)
        runtimeWheelLock = [System.IO.File]::ReadAllText($DependencyLock)
      }
    } elseif ($NativeSignedQualification) {
      $CurrentSignedCommit = (& node (Join-Path $PSScriptRoot "windows-arm64-signed-qualification.cjs") smoke | Out-String).Trim()
      if ($LASTEXITCODE -ne 0 -or $CurrentSignedCommit -cne $VerifiedSourceCommit) {
        throw "Signed native ARM64 qualification source changed before publishing local smoke evidence."
      }
      $PackageEvidence["scope"] = "native-windows-arm64-signed-package-smoke"
      $PackageEvidence["stablePromotionApplied"] = $false
      $PackageEvidence.zip["nativeWorker"] = $ZipNativeCandidate
      $PackageEvidence.nsis["nativeWorker"] = $InstalledNativeCandidate
      if ($NativeCodecBundle) {
        $WorkerExecutable = $InstalledWorkers[0].FullName
        $CodecOutput = @(& $WorkerExecutable "--windows-arm64-codec-probe" $NativeCodecBundle) -join [Environment]::NewLine
        if ($LASTEXITCODE -ne 0 -or $CodecOutput.Length -gt 4096) { throw "Installed ARM64 codec probe failed." }
        $Codec = $CodecOutput | ConvertFrom-Json
        if ($Codec.format -cne "omni-windows-arm64-installed-codec-probe" -or $Codec.version -ne 1 -or
            $Codec.hostArchitecture -cne "arm64" -or $Codec.workerExecutableSha256 -cne $InstalledNativeCandidate.workerExecutableSha256 -or
            $Codec.win32EncodedAudioRoundtrip -ne $true -or $Codec.h264Mp4Roundtrip -ne $true -or
            $Codec.decodedVideoFrames -ne 4 -or $Codec.decodedAudioSamples -lt 12000 -or $Codec.decodedAudioSamples -gt 18000) {
          throw "Installed native codec evidence is incomplete or belongs to another worker."
        }
        # The frozen probe alone cannot attest installation. Set this only
        # after signed NSIS installation, shell launch and the installed probe.
        $Codec | Add-Member -NotePropertyName installedApplicationTested -NotePropertyValue $true
        $PackageEvidence["nativeCodecQualification"] = $Codec
      }
      if ($NativeCudaProbe) {
        $WorkerExecutable = $InstalledWorkers[0].FullName
        $CudaOutput = @(& $WorkerExecutable "--windows-arm64-cuda-probe") -join [Environment]::NewLine
        if ($LASTEXITCODE -ne 0 -or $CudaOutput.Length -gt 4096) { throw "Installed native RTX Spark probe failed." }
        $Cuda = $CudaOutput | ConvertFrom-Json
        if ($Cuda.format -cne "omni-windows-arm64-installed-cuda-probe" -or $Cuda.version -ne 1 -or
            $Cuda.hostArchitecture -cne "arm64" -or $Cuda.workerExecutableSha256 -cne $InstalledNativeCandidate.workerExecutableSha256 -or
            $Cuda.device -cne "rtx-spark" -or $Cuda.physicalDeviceTested -ne $true -or $Cuda.computeCapability -cne "12.1" -or
            [string]::IsNullOrWhiteSpace($Cuda.driverVersion) -or $Cuda.binaryPeMachine -cne "arm64" -or
            $Cuda.binarySha256 -cne $InstalledMiniCuda.manifest.sha256 -or $Cuda.sourceSha256 -cne $InstalledMiniCuda.manifest.sourceSha256 -or
            $Cuda.operation -cne "mini-littlebit-ordered-f64" -or $Cuda.timingScope -cne "warmed-tile-with-host-transfers" -or
            $Cuda.cpuOutputSha256 -cnotmatch '^[a-f0-9]{64}$' -or $Cuda.cudaOutputSha256 -cne $Cuda.cpuOutputSha256 -or
            $Cuda.fallbackObserved -ne $false -or $Cuda.samples -lt 3 -or
            $Cuda.cudaMedianMs -le 0 -or $Cuda.cpuMedianMs -le $Cuda.cudaMedianMs) {
          throw "Installed native CUDA evidence differs from its worker, DLL or exact measured operation."
        }
        $Cuda | Add-Member -NotePropertyName installedApplicationTested -NotePropertyValue $true
        $PackageEvidence["nativeCudaQualification"] = $Cuda
        $PackageEvidence["cudaDeviceTested"] = $true
      }
    } else {
      $EvidencePath = Join-Path $ReleaseRoot "windows-native-arm64-candidate-smoke.json"
      $PackageEvidence["scope"] = "native-windows-arm64-desktop-candidate"
      $PackageEvidence["releaseQualified"] = $false
      $PackageEvidence.signing.state = "unsigned-native-candidate"
      $PackageEvidence.zip["nativeArm64Candidate"] = $ZipNativeCandidate
      $PackageEvidence.nsis["nativeArm64Candidate"] = $InstalledNativeCandidate
    }
  }
  $PackageEvidence | ConvertTo-Json -Depth 20 | Set-Content -Encoding UTF8 $EvidencePath
  Write-Host "Windows package smoke evidence: $EvidencePath"
}
catch {
  $SmokeFailure = $_
  throw
}
finally {
  Write-Host "Package smoke [$Arch]: cleaning temporary package state."
  $CleanupErrors = [System.Collections.Generic.List[object]]::new()
  if (Test-Path $InstallRoot) {
    try {
      Stop-ProcessesUnderRoot -Root $InstallRoot
    }
    catch {
      $CleanupErrors.Add($_)
    }
  }
  if (Test-Path $Scratch) {
    try {
      Remove-TreeWithRetry -Path $Scratch
    }
    catch {
      $CleanupErrors.Add($_)
    }
  }
  if ($CleanupErrors.Count -gt 0) {
    if ($null -ne $SmokeFailure) {
      foreach ($CleanupError in $CleanupErrors) {
        Write-Warning "Package cleanup also failed after the original smoke failure: $CleanupError"
      }
    }
    else {
      throw $CleanupErrors[0]
    }
  }
}
