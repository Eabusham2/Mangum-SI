# Shipped with Studio. Called as trusted script text, never from the downloaded ZIP.
$ErrorActionPreference = 'Stop'
$stage = [IO.Path]::GetFullPath($env:OMNI_DESKTOP_UPDATE_STAGE)
$nonce = $env:OMNI_DESKTOP_UPDATE_NONCE
[Environment]::SetEnvironmentVariable('OMNI_DESKTOP_UPDATE_STAGE', $null)
[Environment]::SetEnvironmentVariable('OMNI_DESKTOP_UPDATE_NONCE', $null)
$directories = @('locales', 'resources')
$files = @('chrome_100_percent.pak', 'chrome_200_percent.pak', 'chrome_crashpad_handler.exe',
  'd3dcompiler_47.dll', 'dxcompiler.dll', 'dxil.dll', 'ffmpeg.dll', 'icudtl.dat', 'libEGL.dll', 'libGLESv2.dll', 'resources.pak',
  'snapshot_blob.bin', 'v8_context_snapshot.bin', 'vk_swiftshader.dll', 'vk_swiftshader_icd.json', 'vulkan-1.dll', 'LICENSE', 'LICENSES.chromium.html')
$incoming = [IO.Path]::Combine($stage, 'incoming')
$previous = [IO.Path]::Combine($stage, 'previous')
$planPath = [IO.Path]::Combine($stage, 'plan.json')
$knownStage = $false
$orderlyExit = $false
$newProcessStarted = $false
$retired = @()
$moved = @()

function Get-Kind([string]$EntryPath) {
  try { $attributes = [IO.File]::GetAttributes($EntryPath) }
  catch {
    $cause = $_.Exception.GetBaseException()
    if ($cause -is [IO.FileNotFoundException] -or $cause -is [IO.DirectoryNotFoundException]) { return 'missing' }
    throw
  }
  if ($attributes -band [IO.FileAttributes]::ReparsePoint) { throw "A Windows update path is a reparse point: $EntryPath" }
  if ($attributes -band [IO.FileAttributes]::Directory) { return 'directory' }
  return 'file'
}

function Write-StageFile([string]$Name, [string]$Text) {
  $temporary = [IO.Path]::Combine($stage, "$Name.pending")
  $target = [IO.Path]::Combine($stage, $Name)
  $bytes = [Text.Encoding]::UTF8.GetBytes($Text)
  $handle = [IO.File]::Open($temporary, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
  try { $handle.Write($bytes, 0, $bytes.Length); $handle.Flush($true) } finally { $handle.Dispose() }
  [IO.File]::Move($temporary, $target)
}

function Write-Result([string]$State, [string]$Detail = '') {
  Write-StageFile 'result.json' (@{ version = 1; state = $State; target = $plan.target; detail = $Detail } | ConvertTo-Json -Compress)
}

function Move-Entry([string]$From, [string]$To, $Entry) {
  if ((Get-Kind $From) -ne 'directory' -or (Get-Kind $To) -ne 'directory') { throw 'An update directory changed before a move.' }
  $source = [IO.Path]::Combine($From, $Entry.name)
  $target = [IO.Path]::Combine($To, $Entry.name)
  $kind = if ($Entry.directory) { 'directory' } else { 'file' }
  for ($attempt = 0; ; $attempt++) {
    if ((Get-Kind $source) -ne $kind -or (Get-Kind $target) -ne 'missing') { throw "Refusing to overwrite a changed update path: $($Entry.name)" }
    try {
      if ($Entry.directory) { [IO.Directory]::Move($source, $target) } else { [IO.File]::Move($source, $target) }
      return
    } catch {
      $code = $_.Exception.GetBaseException().HResult -band 0xffff
      if ($attempt -ge 5 -or $code -notin @(5, 32, 33)) { throw }
      Start-Sleep -Milliseconds 200
    }
  }
}

function Confirm-Operands {
  if ((Get-Kind $root) -ne 'directory' -or (Get-Kind $stage) -ne 'directory' -or
      (Get-Kind $incoming) -ne 'directory' -or (Get-Kind $previous) -ne 'directory') { throw 'An update directory is missing or changed.' }
  if ([IO.Directory]::GetFileSystemEntries($previous).Length -ne 0) { throw 'The update backup directory is not empty.' }
  foreach ($entry in $plan.entries) {
    $kind = if ($entry.directory) { 'directory' } else { 'file' }
    $oldKind = if ($entry.previous) { $kind } else { 'missing' }
    $newKind = if ($entry.incoming) { $kind } else { 'missing' }
    if ((Get-Kind ([IO.Path]::Combine($root, $entry.name))) -ne $oldKind -or
        (Get-Kind ([IO.Path]::Combine($incoming, $entry.name))) -ne $newKind) { throw "An update payload changed: $($entry.name)" }
  }
}

function Open-Studio {
  $start = New-Object Diagnostics.ProcessStartInfo
  $start.FileName = $studioPath
  $start.WorkingDirectory = $root
  $start.UseShellExecute = $false
  $studio = [Diagnostics.Process]::Start($start)
  if ($null -eq $studio) { throw 'Windows did not create the Studio process.' }
  try { $studio.Dispose() } catch { }
}

try {
  if ($nonce -cnotmatch '^[a-f0-9]{64}$' -or [IO.Path]::GetFileName($stage) -cnotmatch '^\.omni-desktop-update-[A-Za-z0-9]{6}$' -or
      (Get-Kind $stage) -ne 'directory' -or (Get-Kind $planPath) -ne 'file' -or (Get-Item -LiteralPath $planPath).Length -gt 16384) {
    throw 'Invalid Windows update staging directory.'
  }
  $plan = [IO.File]::ReadAllText($planPath, [Text.Encoding]::UTF8) | ConvertFrom-Json
  if ($plan.version -ne 1 -or $plan.nonce -cne $nonce -or $plan.target -cnotmatch '^\d+\.\d+\.\d+$' -or $plan.parentPid -lt 1) { throw 'Invalid Windows update handoff.' }
  if ($null -eq $plan.productName -or $plan.productName -ceq 'Omni AGI Studio') { $productName = 'Omni AGI Studio' }
  elseif ($plan.productName -ceq 'Mangum SI') { $productName = 'Mangum SI' }
  else { throw 'Unsupported Windows update product identity.' }
  $exe = "$productName.exe"
  $files = @($exe) + $files
  $root = [IO.Path]::GetFullPath($plan.root)
  $stageParent = [IO.Path]::GetDirectoryName($stage)
  if ($stageParent -ne $root -and $stageParent -ne [IO.Path]::GetDirectoryName($root)) { throw 'The Windows update stage is outside the installation volume boundary.' }
  $knownStage = $true
  $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
  foreach ($entry in $plan.entries) {
    if ($entry.name -isnot [string] -or $entry.directory -isnot [bool] -or $entry.previous -isnot [bool] -or $entry.incoming -isnot [bool] -or
        (-not $entry.previous -and -not $entry.incoming) -or -not $seen.Add($entry.name)) { throw 'Invalid Windows update entry.' }
    if (($entry.directory -and $directories -cnotcontains $entry.name) -or (-not $entry.directory -and $files -cnotcontains $entry.name)) { throw 'Windows update attempted to touch a non-runtime path.' }
  }
  $entryExe = $plan.entries | Where-Object { $_.name -ceq $exe }
  if (-not $entryExe.previous -or -not $entryExe.incoming) { throw 'The Windows update does not contain both Studio executables.' }
  $studioPath = [IO.Path]::Combine($root, $exe)
  Confirm-Operands
  $policy = Microsoft.PowerShell.Security\Get-ExecutionPolicy
  if ($policy -eq 'AllSigned' -or ($policy -eq 'Restricted' -and @(Microsoft.PowerShell.Security\Get-ExecutionPolicy -List | Where-Object { $_.ExecutionPolicy -ne 'Undefined' }).Count)) {
    throw 'Windows policy does not allow the bundled update helper. Verify and install a trusted release manually.'
  }
  # Never replace a trusted Windows signer with an unsigned or different one.
  # Certificate rotation can be performed through a separately verified manual update.
  $installedSignature = Microsoft.PowerShell.Security\Get-AuthenticodeSignature -LiteralPath $studioPath
  if ($installedSignature.Status -ne 'Valid' -and $installedSignature.Status -ne 'NotSigned') { throw 'Windows could not establish the running Omni publisher. The existing runtime was kept.' }
  if ($installedSignature.Status -eq 'Valid') {
    $stagedSignature = Microsoft.PowerShell.Security\Get-AuthenticodeSignature -LiteralPath ([IO.Path]::Combine($incoming, $exe))
    if ($stagedSignature.Status -ne 'Valid' -or -not $installedSignature.SignerCertificate.Thumbprint -or
        $stagedSignature.SignerCertificate.Thumbprint -cne $installedSignature.SignerCertificate.Thumbprint) {
      throw 'The update is not signed with the installed Studio signing certificate. Verify and install a trusted release manually.'
    }
  }

  # Retain a handle to this exact process before acknowledging, not just its PID.
  $parent = [Diagnostics.Process]::GetProcessById([int]$plan.parentPid)
  try {
    $null = $parent.Handle
    if ($parent.HasExited -or [IO.Path]::GetFullPath($parent.MainModule.FileName) -ne $studioPath) { throw 'The Windows update parent does not match Studio.' }
    Write-StageFile 'ready' $nonce
    if (-not $parent.WaitForExit(120000)) { throw 'Studio did not exit after its saved-work checkpoint.' }
    if ($parent.ExitCode -ne 0) { throw 'Studio did not exit normally; the existing runtime was kept.' }
  } finally { $parent.Dispose() }
  $orderlyExit = $true
  Confirm-Operands

  # Remove the old launch point first; expose the new launch point last.
  foreach ($entry in @($entryExe) + @($plan.entries | Where-Object { $_.name -cne $exe -and $_.previous })) {
    Move-Entry $root $previous $entry
    $retired += $entry
  }
  foreach ($entry in @($plan.entries | Where-Object { $_.name -cne $exe -and $_.incoming }) + @($entryExe)) {
    Move-Entry $incoming $root $entry
    $moved += $entry
  }
  Open-Studio
  $newProcessStarted = $true
  # Process creation is not a data health check. Retain the previous runtime;
  # never automatically downgrade a copy that may already have changed data.
  try { Write-Result 'launched' } catch { }
} catch {
  $failure = $_.Exception.Message
  $rollback = @()
  if ($orderlyExit -and -not $newProcessStarted) {
    for ($i = $moved.Count - 1; $i -ge 0; $i--) {
      try { Move-Entry $root $incoming $moved[$i] } catch { $rollback += $_.Exception.Message }
    }
    for ($i = $retired.Count - 1; $i -ge 0; $i--) {
      try { Move-Entry $previous $root $retired[$i] } catch { $rollback += $_.Exception.Message }
    }
    if ($rollback.Count -eq 0) { try { Open-Studio } catch { $rollback += $_.Exception.Message } }
  }
  if ($knownStage) {
    $detail = (@($failure) + $rollback) -join "`n"
    try { Write-Result $(if ($rollback.Count) { 'recovery-required' } elseif ($orderlyExit) { 'rolled-back' } else { 'not-applied' }) $detail } catch { }
    if ($orderlyExit) {
      try {
        Add-Type -AssemblyName PresentationFramework
        $null = [Windows.MessageBox]::Show("Studio could not apply the update.`n$detail`n`nRecovery files: $stage", "$productName update")
      } catch { }
    }
  }
  exit 1
}
