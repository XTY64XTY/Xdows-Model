# Xdows-Model v2

此版本基于 LightGBM

## Native ONNX Runtime

`Xdows-Model-Native` exposes a stable C ABI for Xdows Security driver protection. The main app loads `Xdows-Model-Native.dll` directly through P/Invoke; it does not start `Xdows-Model-Caller.exe` in the protection path.

Native modes:

- Recommended for routine use: Flash for a lightweight, lower-false-positive scan; Adaptive for staged scanning that balances detection and false positives.
- Standard and Pro remain available as direct model modes for compatibility, debugging, and evaluation. Adaptive already uses Flash first, then Standard, and finally Pro when earlier stages cannot safely clear a file; these are implementation stages, not three additional user-facing presets.
- The caller defaults to Flash both without arguments and in BrewTotal engine mode. Choose `-a` explicitly for the recommended balanced scan.

### BrewTotal engine protocol

The caller runs as a persistent BrewTotal engine process with no arguments — launch it the way the platform does:

```powershell
Xdows-Model-Caller.exe
```

Engine mode activates automatically when both stdin and stdout are redirected; `--engine` forces it and is only needed for manual console testing. In this mode stdout contains only BrewTotal NDJSON frames and nothing is written to stderr: startup failures are reported as `ERR_INITIALIZATION` frames with a non-zero exit code. The process emits an `engine_status.code=SUCCESS` ready frame, then accepts one JSON request per stdin line and writes one JSON response per line. Supported request fields are `task_info`, `target` (`LOCAL_PATH`), and `scan_options`; `target_info` is always returned in responses. Send `{"command":"EXIT"}` to stop the engine cleanly.

The protocol follows the local BrewTotal specification saved in `BrewTotal 扫描矩阵开放平台 - 恶意文件分析、多引擎扫描、社区讨论与 AI 深度分析.mhtml`. The page does not define an HTTP API, authentication scheme, multipart upload endpoint, or polling endpoint, so this integration intentionally uses the documented stdin/stdout process contract.

Model files live in a dedicated `Models` directory — source: `Xdows-Model-Invoker\Models\`, build output: `Models\` next to `Xdows-Model-Invoker.dll`. The invoker looks there first and falls back to the assembly directory for pre-existing deployments. Models are copied to the output directory (`PreserveNewest`); they are no longer embedded in the assembly, so the dll stays small and the model set is shipped alongside it.

- Standard: `Models\Xdows-Model.onnx`
- Flash: `Models\Xdows-Model-Flash.onnx`
- Pro: `Models\Xdows-Model-Pro.onnx`, the five branch models `Models\Xdows-Model-Pro-{Standard,Flash,RawStat,Structural,ImportBehavior}.onnx`, and `Models\Xdows-Model-Pro.manifest.json`
- Recommended-threshold manifests: `Models\*.threshold.json`

Pro is a five-branch stacking ensemble (Standard / Flash / RawStat / Structural / ImportBehavior). The mixed feature vector is 5143 dims (`299 + 68 + 120 + 32 + 4624`) and the fusion model takes 5 inputs. The manifest records the feature layout hash, each branch's file name / offset / dimension, the ImportBehavior hash algorithm (`Fnv1a32`), seed and bucket sizes, and the fixed / recommended thresholds. The invoker validates it on load and fails loudly on any mismatch. Legacy four-branch models (519-dim hybrid input, 4-input fusion, no manifest) keep loading through the compatibility path.

Training artifacts are copied back into `Xdows-Model-Invoker\Models\` by the maker's "复制产物到调用器" menu action.

Build:

```powershell
& 'D:\Visual-Studio\MSBuild\Current\Bin\amd64\MSBuild.exe' `
  'D:\Code\Xdows-Model\Xdows-Model.slnx' `
  /p:Configuration=Debug `
  /p:Platform=x64 `
  /m
```

Expected native output:

```text
D:\Code\Xdows-Model\x64\Debug\Xdows-Model-Native.dll
D:\Code\Xdows-Model\x64\Debug\onnxruntime.dll
D:\Code\Xdows-Model\x64\Debug\onnxruntime_providers_shared.dll
```

Consistency test:

```powershell
& 'D:\Code\Xdows-Model\tests\Invoke-NativeConsistency.ps1' -SkipBuild
```

The test scans the same safe PE sample through the managed caller and the native DLL for Standard, Flash, Pro, and Adaptive modes. Verdicts (Clean / Suspicious / Malware) and threat decisions must match, and probability delta must stay within the configured tolerance. Three-tier verdicts map `probability >= fixed threshold` to Malware, `fixed threshold > probability >= recommended threshold` to Suspicious (recommended thresholds come from `<model>.threshold.json` manifests), and lower probabilities to Clean.

Do not commit live malware samples. Safe sample guidance lives in `tests\samples\README.md`.
