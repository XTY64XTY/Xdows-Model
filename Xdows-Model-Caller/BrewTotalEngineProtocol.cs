using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Xdows_Model_Invoker;

namespace Xdows_Model_Caller;

/// <summary>
/// BrewTotal 扫描矩阵引擎协议处理器。协议来自《BrewTotal 引擎与平台交互规范》：
/// stdin 接收单行 JSON 请求，stdout 返回单行 JSON 响应。
/// </summary>
public sealed class BrewTotalEngineProtocol
{
    private readonly Func<string, (ScanVerdict Verdict, float Probability)> _scan;
    private readonly string _engineName;
    private readonly string _engineVersion;
    private readonly string _signatureVersion;

    public BrewTotalEngineProtocol(
        Func<string, (ScanVerdict Verdict, float Probability)> scan,
        string? engineName = null,
        string? engineVersion = null,
        string? signatureVersion = null)
    {
        _scan = scan ?? throw new ArgumentNullException(nameof(scan));
        _engineName = string.IsNullOrWhiteSpace(engineName) ? "Xdows-Model-Core" : engineName;
        _engineVersion = string.IsNullOrWhiteSpace(engineVersion) ? "V2.4-0102" : engineVersion;
        _signatureVersion = string.IsNullOrWhiteSpace(signatureVersion) ? "model-schema-v3" : signatureVersion;
    }

    public string CreateReadyResponse() => Serialize(new BrewTotalEngineResponse
    {
        TargetInfo = new BrewTotalTargetInfo(),
        EngineStatus = new BrewTotalEngineStatus
        {
            Code = "SUCCESS",
            Message = "Engine initialized and ready."
        }
    });

    public string CreateShutdownResponse() => Serialize(new BrewTotalEngineResponse
    {
        TargetInfo = new BrewTotalTargetInfo(),
        EngineStatus = new BrewTotalEngineStatus
        {
            Code = "SUCCESS",
            Message = "Engine is shutting down."
        }
    });

    /// <summary>处理一行请求。返回 true 表示平台请求引擎退出。</summary>
    public bool HandleRequest(string requestLine, out string responseJson)
    {
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(requestLine);
        }
        catch (JsonException ex)
        {
            responseJson = CreateError(null, null, null, null, "ERR_INTERNAL",
                $"Malformed JSON request received: {ex.Message}");
            return false;
        }

        using (document)
        {
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                responseJson = CreateError(null, null, null, null, "ERR_INTERNAL",
                    "Malformed JSON request received or essential fields missing.");
                return false;
            }

            if (root.TryGetProperty("command", out JsonElement commandElement) &&
                commandElement.ValueKind == JsonValueKind.String)
            {
                string command = commandElement.GetString() ?? string.Empty;
                if (command.Equals("EXIT", StringComparison.OrdinalIgnoreCase))
                {
                    responseJson = CreateShutdownResponse();
                    return true;
                }

                responseJson = CreateError(null, null, null, null, "ERR_INTERNAL",
                    $"Unsupported command: {command}");
                return false;
            }

            if (!TryReadRequest(root, out BrewTotalRequest request, out string? validationError))
            {
                responseJson = CreateError(
                    request?.TaskId,
                    request?.FilePath,
                    request?.FileName,
                    request?.Sha256,
                    "ERR_INTERNAL",
                    validationError ?? "Malformed JSON request received or essential fields missing.");
                return false;
            }

            responseJson = Scan(request);
            return false;
        }
    }

    private string Scan(BrewTotalRequest request)
    {
        string? filePath = request.FilePath;
        try
        {
            string scanPath = request.ScanPath ??
                throw new InvalidDataException("target.file_path was not normalized.");
            if (!File.Exists(scanPath))
            {
                return CreateError(request.TaskId, request.FilePath, request.FileName, request.Sha256,
                    "ERR_FILE_ACCESS", $"File not found: {filePath}");
            }

            FileInfo info = new(scanPath);
            if (request.MaxFileSizeMb is { } maxFileSizeMb && maxFileSizeMb > 0 &&
                info.Length > maxFileSizeMb * 1024L * 1024L)
            {
                return CreateError(request.TaskId, request.FilePath, request.FileName, request.Sha256,
                    "ERR_RESOURCE", $"File exceeds max_file_size_mb ({maxFileSizeMb}).");
            }

            if (!string.IsNullOrWhiteSpace(request.Sha256))
            {
                string actualHash = ComputeSha256(scanPath);
                if (!actualHash.Equals(request.Sha256, StringComparison.OrdinalIgnoreCase))
                {
                    return CreateError(request.TaskId, request.FilePath, request.FileName, request.Sha256,
                        "ERR_FILE_ACCESS", "File SHA256 does not match target.sha256.");
                }
            }

            Stopwatch stopwatch = Stopwatch.StartNew();
            (ScanVerdict verdict, float probability) = _scan(scanPath);
            stopwatch.Stop();

            float confidence = Math.Clamp(probability, 0f, 100f);
            return Serialize(new BrewTotalEngineResponse
            {
                TargetInfo = new BrewTotalTargetInfo
                {
                    TaskId = request.TaskId,
                    FilePath = request.FilePath,
                    FileName = request.FileName,
                    Sha256 = request.Sha256
                },
                EngineStatus = new BrewTotalEngineStatus
                {
                    Code = "SUCCESS",
                    SubCode = 0,
                    Message = "Scan completed successfully."
                },
                ScanResult = new BrewTotalScanResult
                {
                    Verdict = verdict switch
                    {
                        ScanVerdict.Malware => "Malware",
                        ScanVerdict.Suspicious => "Suspicious",
                        _ => "Benign"
                    },
                    Confidence = confidence,
                    ThreatName = null,
                    ThreatCategory = null,
                    MatchedRules = Array.Empty<string>(),
                    Details = Array.Empty<BrewTotalScanDetail>()
                },
                EngineMetadata = new BrewTotalEngineMetadata
                {
                    EngineName = _engineName,
                    EngineVersion = _engineVersion,
                    SignatureVersion = _signatureVersion,
                    ScanTimeMs = stopwatch.ElapsedMilliseconds,
                    ScanTimestamp = DateTimeOffset.UtcNow.ToString("O")
                }
            });
        }
        catch (NotSupportedException ex)
        {
            return CreateError(request.TaskId, request.FilePath, request.FileName, request.Sha256,
                "ERR_UNSUPPORTED", ex.Message);
        }
        catch (FileNotFoundException ex)
        {
            return CreateError(request.TaskId, request.FilePath, request.FileName, request.Sha256,
                "ERR_FILE_ACCESS", ex.Message);
        }
        catch (UnauthorizedAccessException ex)
        {
            return CreateError(request.TaskId, request.FilePath, request.FileName, request.Sha256,
                "ERR_FILE_ACCESS", ex.Message);
        }
        catch (TimeoutException ex)
        {
            return CreateError(request.TaskId, request.FilePath, request.FileName, request.Sha256,
                "ERR_TIMEOUT", ex.Message);
        }
        catch (Exception ex)
        {
            return CreateError(request.TaskId, request.FilePath, request.FileName, request.Sha256,
                "ERR_INTERNAL", ex.Message);
        }
    }

    private static bool TryReadRequest(
        JsonElement root,
        out BrewTotalRequest request,
        out string? error)
    {
        request = new BrewTotalRequest();
        error = null;

        if (!root.TryGetProperty("task_info", out JsonElement taskInfo) ||
            taskInfo.ValueKind != JsonValueKind.Object)
        {
            error = "Missing task_info object.";
            return false;
        }

        if (taskInfo.TryGetProperty("task_id", out JsonElement taskIdElement) &&
            taskIdElement.ValueKind == JsonValueKind.String)
        {
            request.TaskId = taskIdElement.GetString();
        }

        if (string.IsNullOrWhiteSpace(request.TaskId))
        {
            error = "Missing task_info.task_id.";
            return false;
        }

        if (!taskInfo.TryGetProperty("timeout_ms", out JsonElement timeoutElement) ||
            timeoutElement.ValueKind != JsonValueKind.Number ||
            !timeoutElement.TryGetInt32(out _))
        {
            error = "Missing or invalid task_info.timeout_ms.";
            return false;
        }

        if (!root.TryGetProperty("target", out JsonElement target) ||
            target.ValueKind != JsonValueKind.Object)
        {
            error = "Missing target object.";
            return false;
        }

        if (target.TryGetProperty("type", out JsonElement typeElement) &&
            typeElement.ValueKind == JsonValueKind.String)
        {
            request.TargetType = typeElement.GetString();
        }

        if (!string.Equals(request.TargetType, "LOCAL_PATH", StringComparison.Ordinal))
        {
            error = $"Unsupported target.type: {request.TargetType ?? "<missing>"}.";
            return false;
        }

        if (target.TryGetProperty("file_path", out JsonElement filePathElement) &&
            filePathElement.ValueKind == JsonValueKind.String)
        {
            request.FilePath = filePathElement.GetString();
        }

        if (string.IsNullOrWhiteSpace(request.FilePath))
        {
            error = "Missing target.file_path.";
            return false;
        }

        request.ScanPath = request.FilePath.Replace('/', Path.DirectorySeparatorChar);
        if (!Path.IsPathFullyQualified(request.ScanPath))
        {
            error = "target.file_path must be an absolute path.";
            return false;
        }

        if (target.TryGetProperty("file_name", out JsonElement fileNameElement) &&
            fileNameElement.ValueKind == JsonValueKind.String)
        {
            request.FileName = fileNameElement.GetString();
        }
        request.FileName ??= Path.GetFileName(request.ScanPath);

        if (target.TryGetProperty("sha256", out JsonElement sha256Element) &&
            sha256Element.ValueKind == JsonValueKind.String)
        {
            request.Sha256 = sha256Element.GetString();
        }

        if (root.TryGetProperty("scan_options", out JsonElement scanOptions) &&
            scanOptions.ValueKind == JsonValueKind.Object)
        {
            if (scanOptions.TryGetProperty("max_file_size_mb", out JsonElement maxSizeElement) &&
                maxSizeElement.ValueKind == JsonValueKind.Number &&
                maxSizeElement.TryGetInt32(out int maxSize))
            {
                request.MaxFileSizeMb = maxSize;
            }
        }

        return true;
    }

    private static string ComputeSha256(string path)
    {
        using FileStream stream = new(path, FileMode.Open, FileAccess.Read, FileShare.Read, 64 * 1024);
        return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
    }

    /// <summary>构造不带目标信息的错误帧，供启动参数/初始化失败时使用。</summary>
    public static string CreateErrorResponse(string code, string message) =>
        CreateError(null, null, null, null, code, message);

    private static string CreateError(
        string? taskId,
        string? filePath,
        string? fileName,
        string? sha256,
        string code,
        string message) => Serialize(new BrewTotalEngineResponse
    {
        TargetInfo = new BrewTotalTargetInfo
        {
            TaskId = taskId,
            FilePath = filePath,
            FileName = fileName,
            Sha256 = sha256
        },
        EngineStatus = new BrewTotalEngineStatus
        {
            Code = code,
            Message = message
        }
    });

    private static string Serialize(BrewTotalEngineResponse response) =>
        JsonSerializer.Serialize(response, BrewTotalEngineJsonContext.Default.BrewTotalEngineResponse);
}

internal sealed class BrewTotalRequest
{
    public string? TaskId { get; set; }
    public string? TargetType { get; set; }
    public string? FilePath { get; set; }
    public string? ScanPath { get; set; }
    public string? FileName { get; set; }
    public string? Sha256 { get; set; }
    public int? MaxFileSizeMb { get; set; }
}

public sealed class BrewTotalEngineResponse
{
    [JsonPropertyName("target_info")]
    public BrewTotalTargetInfo TargetInfo { get; set; } = new();

    [JsonPropertyName("engine_status")]
    public BrewTotalEngineStatus EngineStatus { get; set; } = new();

    [JsonPropertyName("scan_result")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public BrewTotalScanResult? ScanResult { get; set; }

    [JsonPropertyName("engine_metadata")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public BrewTotalEngineMetadata? EngineMetadata { get; set; }
}

public sealed class BrewTotalTargetInfo
{
    [JsonPropertyName("task_id")]
    public string? TaskId { get; set; }

    [JsonPropertyName("file_path")]
    public string? FilePath { get; set; }

    [JsonPropertyName("file_name")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? FileName { get; set; }

    [JsonPropertyName("sha256")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Sha256 { get; set; }
}

public sealed class BrewTotalEngineStatus
{
    [JsonPropertyName("code")]
    public string Code { get; set; } = string.Empty;

    [JsonPropertyName("sub_code")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? SubCode { get; set; }

    [JsonPropertyName("message")]
    public string Message { get; set; } = string.Empty;
}

public sealed class BrewTotalScanResult
{
    [JsonPropertyName("verdict")]
    public string Verdict { get; set; } = string.Empty;

    [JsonPropertyName("confidence")]
    public float Confidence { get; set; }

    [JsonPropertyName("threat_name")]
    public string? ThreatName { get; set; }

    [JsonPropertyName("threat_category")]
    public string? ThreatCategory { get; set; }

    [JsonPropertyName("matched_rules")]
    public string[] MatchedRules { get; set; } = Array.Empty<string>();

    [JsonPropertyName("details")]
    public BrewTotalScanDetail[] Details { get; set; } = Array.Empty<BrewTotalScanDetail>();
}

public sealed class BrewTotalScanDetail
{
    [JsonPropertyName("file_path")]
    public string FilePath { get; set; } = string.Empty;

    [JsonPropertyName("threat_name")]
    public string? ThreatName { get; set; }

    [JsonPropertyName("verdict")]
    public string Verdict { get; set; } = string.Empty;
}

public sealed class BrewTotalEngineMetadata
{
    [JsonPropertyName("engine_name")]
    public string EngineName { get; set; } = string.Empty;

    [JsonPropertyName("engine_version")]
    public string EngineVersion { get; set; } = string.Empty;

    [JsonPropertyName("signature_version")]
    public string SignatureVersion { get; set; } = string.Empty;

    [JsonPropertyName("scan_time_ms")]
    public long ScanTimeMs { get; set; }

    [JsonPropertyName("scan_timestamp")]
    public string ScanTimestamp { get; set; } = string.Empty;
}

[JsonSourceGenerationOptions(DefaultIgnoreCondition = JsonIgnoreCondition.Never)]
[JsonSerializable(typeof(BrewTotalEngineResponse))]
public sealed partial class BrewTotalEngineJsonContext : JsonSerializerContext;
