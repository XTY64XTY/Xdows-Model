# Xdows-Model v2

此版本基于 LightGBM

## Native ONNX Runtime

`Xdows-Model-Native` exposes a C ABI for Xdows Security driver protection. The main app loads `Xdows-Model-Native.dll` directly through P/Invoke; it does not start `Xdows-Model-Caller.exe` in the protection path.

The managed `ModelMode`, native `XDOWS_MODEL_NATIVE_MODE` and caller share these modes:

| Value | Mode | Caller | Behavior |
| ---: | --- | --- | --- |
| 0 | Flash | `-f` (default) | Reads bounded regions and scores 128 features. |
| 1 | Pro | `-p` | Runs all five branches and the fusion model. |
| 2 | Adaptive | `-a` | Starts with Flash, clears high-confidence benign files, and escalates the rest to Pro. |

**Breaking change:** standalone Standard has been removed. Rebuild external callers and update persisted mode IDs. `XdowsModelNativeConfigureThresholds` takes two percentages in Flash, Pro order. `XDOWS_MODEL_NATIVE_SESSION_INFO` now has `FixedFlash`, `FixedPro`, `RecommendedFlash`, `RecommendedPro` followed by `ModelPath`. Use the new structure size. The old numeric IDs and `-s` are unsupported.

### BrewTotal engine protocol

The caller runs as a persistent BrewTotal engine process with no arguments — launch it the way the platform does:

```powershell
Xdows-Model-Caller.exe
```

Engine mode activates automatically when both stdin and stdout are redirected; `--engine` forces it and is only needed for manual console testing. In this mode stdout contains only BrewTotal NDJSON frames and nothing is written to stderr: startup failures are reported as `ERR_INITIALIZATION` frames with a non-zero exit code. The process emits an `engine_status.code=SUCCESS` ready frame, then accepts one JSON request per stdin line and writes one JSON response per line. Supported request fields are `task_info`, `target` (`LOCAL_PATH`), and `scan_options`; `target_info` is always returned in responses. Send `{"command":"EXIT"}` to stop the engine cleanly.

- Flash: `Models\Xdows-Model-Flash.onnx`
- Pro: `Models\Xdows-Model-Pro.onnx`, the five branch models `Models\Xdows-Model-Pro-{Standard,Flash,RawStat,Structural,ImportBehavior}.onnx`, and `Models\Xdows-Model-Pro.manifest.json`
- Recommended-threshold manifests: `Models\*.threshold.json`

Pro is a five-branch stacking ensemble (Standard / Flash / RawStat / Structural / ImportBehavior). The mixed feature vector is 5203 dims (`299 + 128 + 120 + 32 + 4624`) and the fusion model takes 5 inputs. The manifest records the feature layout hash, each branch's file name / offset / dimension, the ImportBehavior hash algorithm (`Fnv1a32`), seed and bucket sizes, and the fixed / recommended thresholds. The invoker validates it on load and fails loudly on any mismatch. The 299-feature Standard branch is internal to Pro.

Use `Xdows-Model-Maker --train flash`, `--train pro`, or `--train-all` (Flash and Pro). Add `--no-copy` to keep the results in the training output directory. `Xdows-Model-Evaluator --mode all` evaluates Flash, Pro and Adaptive.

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

The test scans the same safe PE sample through the managed caller and the native DLL for Flash, Pro, and Adaptive modes. Verdicts (Clean / Suspicious / Malware) and threat decisions must match, and probability delta must stay within the configured tolerance. Three-tier verdicts map `probability >= fixed threshold` to Malware, `fixed threshold > probability >= recommended threshold` to Suspicious (recommended thresholds come from `<model>.threshold.json` manifests), and lower probabilities to Clean.

Do not commit live malware samples. Safe sample guidance lives in `tests\samples\README.md`.
