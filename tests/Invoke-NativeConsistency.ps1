param(
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",

    [ValidateSet("x64", "ARM64")]
    [string]$Platform = "x64",

    [string]$SamplePath,

    [double]$Tolerance = 0.25,

    [switch]$SkipBuild,

    [switch]$SkipNative
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$solution = Join-Path $repoRoot "Xdows-Model.slnx"
$msbuild = "D:\Visual-Studio\MSBuild\Current\Bin\amd64\MSBuild.exe"

function Invoke-DotNetBuild {
    $projects = @(
        "Xdows-Model-Invoker",
        "Xdows-Model-Config",
        "Xdows-Model-Caller",
        "Xdows-Model-Maker",
        "Xdows-Model-Evaluator"
    )

    foreach ($proj in $projects) {
        $csproj = Join-Path $repoRoot "$proj\$proj.csproj"
        dotnet build $csproj -c $Configuration --nologo -v q
        if ($LASTEXITCODE -ne 0) {
            throw "dotnet build failed for $proj"
        }
    }
}

if (!$SkipBuild) {
    if (Test-Path $msbuild) {
        & $msbuild $solution /p:Configuration=$Configuration /p:Platform=$Platform /m
        if ($LASTEXITCODE -ne 0) {
            throw "MSBuild failed with exit code $LASTEXITCODE"
        }
    }
    else {
        Write-Warning "MSBuild not found at $msbuild; building managed projects only."
        Invoke-DotNetBuild
    }
}

$nativeDir = Join-Path $repoRoot (Join-Path $Platform $Configuration)
$nativeDll = Join-Path $nativeDir "Xdows-Model-Native.dll"
$modelDir = Join-Path $repoRoot "Xdows-Model-Invoker\Models"

$nativeAvailable = !$SkipNative -and (Test-Path $nativeDll)
if ($nativeAvailable) {
    foreach ($required in @($nativeDll, (Join-Path $nativeDir "onnxruntime.dll"), (Join-Path $nativeDir "onnxruntime_providers_shared.dll"))) {
        if (!(Test-Path $required)) {
            throw "Native runtime asset was not found: $required"
        }
    }
}

$requiredModels = @(
    "Xdows-Model-Flash.onnx",
    "Xdows-Model-Adaptive.onnx",
    "Xdows-Model-Pro.onnx",
    "Xdows-Model-Pro-Standard.onnx",
    "Xdows-Model-Pro-Flash.onnx",
    "Xdows-Model-Pro-RawStat.onnx",
    "Xdows-Model-Pro-Structural.onnx",
    "Xdows-Model-Pro-ImportBehavior.onnx",
    "Xdows-Model-Pro.manifest.json"
)

foreach ($required in $requiredModels) {
    $path = Join-Path $modelDir $required
    if (!(Test-Path $path)) {
        throw "Model file was not found: $path"
    }
}

$callerCandidates = @(
    (Join-Path $repoRoot "Xdows-Model-Caller\bin\$Platform\$Configuration\net11.0-windows10.0.26100.0\Xdows-Model-Caller.exe"),
    (Join-Path $repoRoot "Xdows-Model-Caller\bin\$Configuration\net11.0-windows10.0.26100.0\Xdows-Model-Caller.exe"),
    (Join-Path $repoRoot "Xdows-Model-Caller\bin\$Platform\$Configuration\net10.0-windows10.0.26100.0\Xdows-Model-Caller.exe"),
    (Join-Path $repoRoot "Xdows-Model-Caller\bin\$Configuration\net10.0-windows10.0.26100.0\Xdows-Model-Caller.exe"),
    (Join-Path $repoRoot "Xdows-Model-Caller\bin\$Platform\$Configuration\net10.0-windows\Xdows-Model-Caller.exe"),
    (Join-Path $repoRoot "Xdows-Model-Caller\bin\$Configuration\net10.0-windows\Xdows-Model-Caller.exe")
)

$callerExe = $callerCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (!$callerExe) {
    throw "Xdows-Model-Caller.exe was not found. Build the model solution first."
}

$tempDir = Join-Path $env:TEMP "XdowsModelConsistency-$(Get-Random)"
New-Item -ItemType Directory -Path $tempDir -Force | Out-Null

try {
    $eicarPath = Join-Path $tempDir "eicar.com"
    "X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*" | Set-Content -Path $eicarPath -NoNewline -Encoding ASCII

    $emptyPath = Join-Path $tempDir "empty.exe"
    [System.IO.File]::WriteAllBytes($emptyPath, [byte[]]::new(0))

    $truncatedPePath = Join-Path $tempDir "truncated.exe"
    [System.IO.File]::WriteAllBytes($truncatedPePath, [byte[]](0x4D, 0x5A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00))

    $nonPePath = Join-Path $tempDir "notpe.txt"
    "This is not a PE file." | Set-Content -Path $nonPePath -Encoding UTF8 -NoNewline

    if ([string]::IsNullOrWhiteSpace($SamplePath)) {
        $SamplePath = $callerExe
    }
    $SamplePath = (Resolve-Path -LiteralPath $SamplePath).Path

    $managedSamples = @($SamplePath, $truncatedPePath, $nonPePath, $emptyPath)
    $nativeSamples = if ($nativeAvailable) { @($SamplePath) } else { @() }

    if ($nativeAvailable) {
        $source = @"
using System;
using System.Runtime.InteropServices;

public static class XdowsModelNativeProbe
{
    [StructLayout(LayoutKind.Sequential)]
    public struct ScanResult
    {
        public int Size;
        public int Status;
        public int IsThreat;
        public float Probability;
        public IntPtr DetectionName;
        public IntPtr ErrorMessage;
        public int Verdict;
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    public static extern bool SetDllDirectory(string lpPathName);

    [DllImport("Xdows-Model-Native.dll", CharSet = CharSet.Unicode, CallingConvention = CallingConvention.StdCall)]
    public static extern int XdowsModelNativeInitialize(string modelDirectory, int mode, out IntPtr session);

    [DllImport("Xdows-Model-Native.dll", CharSet = CharSet.Unicode, CallingConvention = CallingConvention.StdCall)]
    public static extern int XdowsModelNativeScanFile(IntPtr session, string filePath, out ScanResult result);

    [DllImport("Xdows-Model-Native.dll", CallingConvention = CallingConvention.StdCall)]
    public static extern void XdowsModelNativeShutdown(IntPtr session);

    [DllImport("Xdows-Model-Native.dll", CallingConvention = CallingConvention.StdCall)]
    public static extern void XdowsModelNativeFreeString(IntPtr value);

    [StructLayout(LayoutKind.Sequential)]
    public struct SessionInfo
    {
        public int Size, Mode, FeatureCount, AutoThresholdSelection;
        public float FixedFlash, FixedPro, RecommendedFlash, RecommendedPro;
        public IntPtr ModelPath;
    }

    [DllImport("Xdows-Model-Native.dll", CallingConvention = CallingConvention.StdCall)]
    public static extern int XdowsModelNativeGetSessionInfo(IntPtr session, ref SessionInfo info);

    [DllImport("Xdows-Model-Native.dll", CallingConvention = CallingConvention.StdCall)]
    public static extern int XdowsModelNativeConfigureThresholds(float[] thresholds, int autoSelection);

    public static void CheckContract(string modelDirectory)
    {
        IntPtr handle;
        foreach (int mode in new[] { -1, 3 })
            if (XdowsModelNativeInitialize(modelDirectory, mode, out handle) != 1 || handle != IntPtr.Zero)
                throw new InvalidOperationException("Invalid mode accepted: " + mode);

        if (XdowsModelNativeConfigureThresholds(new[] { 87f, 91f }, 0) != 0)
            throw new InvalidOperationException("Could not configure Flash/Pro thresholds.");
        handle = IntPtr.Zero;
        try
        {
            if (XdowsModelNativeInitialize(modelDirectory, 2, out handle) != 0)
                throw new InvalidOperationException("Could not initialize Adaptive.");
            int size = Marshal.SizeOf(typeof(SessionInfo));
            var info = new SessionInfo { Size = size + 2 * sizeof(float) };
            if (XdowsModelNativeGetSessionInfo(handle, ref info) != 1)
                throw new InvalidOperationException("Obsolete session layout accepted.");
            info.Size = size;
            if (XdowsModelNativeGetSessionInfo(handle, ref info) != 0 ||
                String.IsNullOrEmpty(ReadAndFree(info.ModelPath)) || info.Mode != 2 || info.FeatureCount != 0 ||
                info.AutoThresholdSelection != 0 || info.FixedFlash != 87f || info.FixedPro != 91f ||
                info.RecommendedFlash != 87f || info.RecommendedPro != 91f)
                throw new InvalidOperationException("Invalid Adaptive session info or threshold order.");
        }
        finally
        {
            if (handle != IntPtr.Zero) XdowsModelNativeShutdown(handle);
            XdowsModelNativeConfigureThresholds(new[] { 96f, 94f }, 1);
        }
    }

    public static string ReadAndFree(IntPtr value)
    {
        if (value == IntPtr.Zero)
        {
            return string.Empty;
        }

        try
        {
            return Marshal.PtrToStringUni(value) ?? string.Empty;
        }
        finally
        {
            XdowsModelNativeFreeString(value);
        }
    }

    public static int ScanResultSize()
    {
        return Marshal.SizeOf(typeof(ScanResult));
    }
}
"@

        Add-Type -TypeDefinition $source
        [XdowsModelNativeProbe]::SetDllDirectory($nativeDir) | Out-Null
        [XdowsModelNativeProbe]::CheckContract($modelDir)
    }

    function Invoke-ManagedScan {
        param(
            [string]$Sample,
            [string]$ModeName,
            [string]$ModeFlag
        )

        $callerDir = Split-Path -Parent $callerExe
        Push-Location $callerDir
        try {
            # 重定向的调用器按 BrewTotal NDJSON 通讯，首帧为 ready，按 task_id 取扫描帧。
            $request = @{
                task_info = @{ task_id = "consistency-$ModeName"; timeout_ms = 30000 }
                target = @{ type = 'LOCAL_PATH'; file_path = $Sample.Replace('\', '/') }
            } | ConvertTo-Json -Compress -Depth 4
            $frames = @($request, '{"command":"EXIT"}') | & $callerExe --engine $ModeFlag
            $responses = @($frames | ForEach-Object { $_ | ConvertFrom-Json } |
                Where-Object { $_.target_info.task_id -eq "consistency-$ModeName" })
            if ($LASTEXITCODE -ne 0 -or $responses.Count -ne 1) {
                throw "Invalid $ModeName engine response: $frames"
            }
            $response = $responses[0]
            $output = $response | ConvertTo-Json -Depth 6 -Compress
            if ($response.engine_status.code -eq 'SUCCESS') {
                $verdictName = switch ($response.scan_result.verdict) {
                    'Benign' { 'Clean' }
                    'Suspicious' { 'Suspicious' }
                    'Malware' { 'Malware' }
                    default { throw "Invalid $ModeName verdict: $output" }
                }
                [pscustomobject]@{
                    Success = $true
                    IsThreat = $verdictName -ne "Clean"
                    VerdictName = $verdictName
                    Probability = [double]$response.scan_result.confidence
                    ExpectedFailure = $false
                    FailureReason = $null
                    Raw = $output.Trim()
                }
            }
            else {
                $expectedFailure = $Sample -ne $SamplePath -and $response.engine_status.code -eq 'ERR_UNSUPPORTED'

                [pscustomobject]@{
                    Success = $false
                    IsThreat = $false
                    VerdictName = "Unknown"
                    Probability = 0.0
                    ExpectedFailure = $expectedFailure
                    FailureReason = $response.engine_status.code
                    Raw = $output
                }
            }
        }
        finally {
            Pop-Location
        }
    }

    function Invoke-NativeScan {
        param(
            [int]$Mode
        )

        Push-Location $nativeDir
        $session = [IntPtr]::Zero
        try {
            $initStatus = [XdowsModelNativeProbe]::XdowsModelNativeInitialize($modelDir, $Mode, [ref]$session)
            if ($initStatus -ne 0 -or $session -eq [IntPtr]::Zero) {
                throw "Native initialize failed for mode $Mode with status $initStatus"
            }

            $scanResult = New-Object XdowsModelNativeProbe+ScanResult
            $scanResult.Size = [XdowsModelNativeProbe]::ScanResultSize()
            $scanStatus = [XdowsModelNativeProbe]::XdowsModelNativeScanFile($session, $SamplePath, [ref]$scanResult)
            $detectionName = [XdowsModelNativeProbe]::ReadAndFree($scanResult.DetectionName)
            $errorMessage = [XdowsModelNativeProbe]::ReadAndFree($scanResult.ErrorMessage)

            if ($scanStatus -ne 0 -or $scanResult.Status -ne 0) {
                throw "Native scan failed for mode $Mode with status $scanStatus/$($scanResult.Status): $errorMessage"
            }

            $verdictName = switch ($scanResult.Verdict) {
                0 { "Clean" }
                1 { "Suspicious" }
                2 { "Malware" }
                default { throw "Native verdict $($scanResult.Verdict) is outside 0..2 for mode $Mode" }
            }

            [pscustomobject]@{
                IsThreat = $scanResult.IsThreat -ne 0
                Verdict = $scanResult.Verdict
                VerdictName = $verdictName
                Probability = [double]$scanResult.Probability
                DetectionName = $detectionName
                ErrorMessage = $errorMessage
            }
        }
        finally {
            if ($session -ne [IntPtr]::Zero) {
                [XdowsModelNativeProbe]::XdowsModelNativeShutdown($session)
            }

            Pop-Location
        }
    }

    $managedResults = foreach ($sample in $managedSamples) {
        foreach ($mode in @(
            @{ Name = "Flash"; Flag = "-f" },
            @{ Name = "Pro"; Flag = "-p" },
            @{ Name = "Adaptive"; Flag = "-a" }
        )) {
            $result = Invoke-ManagedScan -Sample $sample -ModeName $mode.Name -ModeFlag $mode.Flag
            [pscustomobject]@{
                Sample = Split-Path $sample -Leaf
                Mode = $mode.Name
                Success = $result.Success
                ExpectedFailure = $result.ExpectedFailure
                FailureReason = $result.FailureReason
                IsThreat = $result.IsThreat
                VerdictName = $result.VerdictName
                Probability = $result.Probability
                Raw = $result.Raw
            }
        }
    }

    $failedManaged = $managedResults | Where-Object { !$_.Success -and !$_.ExpectedFailure -and $_.Sample -eq (Split-Path $SamplePath -Leaf) }
    if ($failedManaged) {
        Write-Warning "Managed scan had unexpected failures for primary sample: $($failedManaged | ForEach-Object { $_.Raw })"
    }

    if ($nativeAvailable) {
        $modes = @(
            @{ Name = "Flash"; NativeMode = 0; Flag = "-f" },
            @{ Name = "Pro"; NativeMode = 1; Flag = "-p" },
            @{ Name = "Adaptive"; NativeMode = 2; Flag = "-a" }
        )

        $nativeResults = foreach ($mode in $modes) {
            $managed = $managedResults | Where-Object { $_.Sample -eq (Split-Path $SamplePath -Leaf) -and $_.Mode -eq $mode.Name } | Select-Object -First 1
            if (!$managed -or !$managed.Success) {
                Write-Warning "Skipping Native $($mode.Name) consistency because Managed scan did not succeed."
                continue
            }

            $native = Invoke-NativeScan -Mode $mode.NativeMode
            $delta = [Math]::Abs($managed.Probability - $native.Probability)

            if ($managed.IsThreat -ne $native.IsThreat) {
                throw "$($mode.Name) threat decision mismatch. Managed=$($managed.IsThreat), Native=$($native.IsThreat)"
            }

            if ($managed.VerdictName -ne $native.VerdictName) {
                throw "$($mode.Name) verdict mismatch. Managed=$($managed.VerdictName), Native=$($native.VerdictName)"
            }

            if ($delta -gt $Tolerance) {
                throw "$($mode.Name) probability delta $delta exceeds tolerance $Tolerance. Managed=$($managed.Probability), Native=$($native.Probability)"
            }

            [pscustomobject]@{
                Mode = $mode.Name
                ManagedVerdict = $managed.VerdictName
                ManagedThreat = $managed.IsThreat
                ManagedProbability = [Math]::Round($managed.Probability, 4)
                NativeVerdict = $native.VerdictName
                NativeThreat = $native.IsThreat
                NativeProbability = [Math]::Round($native.Probability, 4)
                Delta = [Math]::Round($delta, 4)
                DetectionName = $native.DetectionName
            }
        }

        $nativeResults | Format-Table -AutoSize
    }
    else {
        Write-Warning "Native DLL not available; skipping Native consistency checks."
    }

    $managedResults | Format-Table -AutoSize

    $unexpectedFailures = $managedResults | Where-Object { !$_.Success -and !$_.ExpectedFailure }
    $expectedFailures = $managedResults | Where-Object { $_.ExpectedFailure }

    $report = [pscustomobject]@{
        Timestamp = [DateTime]::UtcNow.ToString("O")
        NativeAvailable = $nativeAvailable
        ManagedResults = $managedResults
        NativeResults = if ($nativeAvailable) { $nativeResults } else { $null }
        Summary = [pscustomobject]@{
            TotalManagedRuns = $managedResults.Count
            UnexpectedFailures = $unexpectedFailures.Count
            ExpectedFailures = $expectedFailures.Count
        }
    }

    $reportPath = Join-Path (Join-Path $repoRoot "tests") "NativeConsistencyReport.json"
    $report | ConvertTo-Json -Depth 4 | Set-Content -Path $reportPath -Encoding UTF8
    Write-Host "Report written to $reportPath"

    if ($unexpectedFailures) {
        throw "Native consistency smoke had $($unexpectedFailures.Count) unexpected failure(s)."
    }

    Write-Host "Native consistency smoke completed for sample: $SamplePath"
}
finally {
    if (Test-Path $tempDir) {
        Remove-Item -Path $tempDir -Recurse -Force
    }
}
