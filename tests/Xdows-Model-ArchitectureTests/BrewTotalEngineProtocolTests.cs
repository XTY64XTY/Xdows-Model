using System.Security.Cryptography;
using System.Text.Json;
using Xdows_Model_Caller;
using Xdows_Model_Invoker;

namespace Xdows_Model_ArchitectureTests;

internal static class BrewTotalEngineProtocolTests
{
    public static void Run(string samplePath)
    {
        var protocol = new BrewTotalEngineProtocol(_ => (ScanVerdict.Suspicious, 42.5f));

        using JsonDocument ready = JsonDocument.Parse(protocol.CreateReadyResponse());
        AssertStatus(ready.RootElement, "SUCCESS", "Engine initialized and ready.");
        AssertTargetInfoPresent(ready.RootElement);

        string hash = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(samplePath))).ToLowerInvariant();
        string request = JsonSerializer.Serialize(new
        {
            task_info = new { task_id = "req_test", priority = "HIGH", timeout_ms = 30000 },
            target = new
            {
                type = "LOCAL_PATH",
                file_path = samplePath.Replace('\\', '/'),
                file_name = Path.GetFileName(samplePath),
                sha256 = hash
            },
            scan_options = new { enable_heuristics = true, max_archive_depth = 3, max_file_size_mb = 50 }
        });

        bool exit = protocol.HandleRequest(request, out string responseJson);
        if (exit)
            throw new InvalidOperationException("普通扫描请求不应触发引擎退出。");
        using JsonDocument response = JsonDocument.Parse(responseJson);
        AssertStatus(response.RootElement, "SUCCESS", "Scan completed successfully.");
        if (response.RootElement.GetProperty("scan_result").GetProperty("verdict").GetString() != "Suspicious")
            throw new InvalidOperationException("BrewTotal verdict 映射错误。");
        if (Math.Abs(response.RootElement.GetProperty("scan_result").GetProperty("confidence").GetSingle() - 42.5f) > 0.001f)
            throw new InvalidOperationException("BrewTotal confidence 映射错误。");
        if (!response.RootElement.TryGetProperty("engine_metadata", out _))
            throw new InvalidOperationException("BrewTotal 正常响应缺少 engine_metadata。");

        protocol.HandleRequest("{not-json", out string malformedJson);
        using JsonDocument malformed = JsonDocument.Parse(malformedJson);
        AssertStatus(malformed.RootElement, "ERR_INTERNAL", null);
        AssertTargetInfoPresent(malformed.RootElement);

        string missingRequest = JsonSerializer.Serialize(new
        {
            task_info = new { task_id = "req_missing" },
            target = new { type = "LOCAL_PATH", file_path = "relative/path" }
        });
        protocol.HandleRequest(missingRequest, out string missingJson);
        using JsonDocument missing = JsonDocument.Parse(missingJson);
        AssertStatus(missing.RootElement, "ERR_INTERNAL", null);

        string hashMismatch = JsonSerializer.Serialize(new
        {
            task_info = new { task_id = "req_hash", timeout_ms = 30000 },
            target = new
            {
                type = "LOCAL_PATH",
                file_path = samplePath.Replace('\\', '/'),
                sha256 = new string('0', 64)
            }
        });
        protocol.HandleRequest(hashMismatch, out string hashJson);
        using JsonDocument hashResponse = JsonDocument.Parse(hashJson);
        AssertStatus(hashResponse.RootElement, "ERR_FILE_ACCESS", null);

        bool shouldExit = protocol.HandleRequest("{\"command\":\"EXIT\"}", out string exitJson);
        if (!shouldExit)
            throw new InvalidOperationException("EXIT 命令必须触发引擎退出。");
        using JsonDocument exitResponse = JsonDocument.Parse(exitJson);
        AssertStatus(exitResponse.RootElement, "SUCCESS", "Engine is shutting down.");

        Console.WriteLine("PASS: BrewTotal NDJSON 协议覆盖握手、扫描、错误、哈希校验与退出流程。");
    }

    private static void AssertStatus(JsonElement root, string code, string? message)
    {
        if (!root.TryGetProperty("engine_status", out JsonElement status))
            throw new InvalidOperationException("BrewTotal 响应缺少 engine_status。");
        if (status.GetProperty("code").GetString() != code)
            throw new InvalidOperationException($"BrewTotal engine_status.code 错误，期望 {code}。");
        if (message != null && status.GetProperty("message").GetString() != message)
            throw new InvalidOperationException($"BrewTotal engine_status.message 错误，期望 {message}。");
    }

    private static void AssertTargetInfoPresent(JsonElement root)
    {
        if (!root.TryGetProperty("target_info", out JsonElement targetInfo) ||
            targetInfo.ValueKind != JsonValueKind.Object ||
            !targetInfo.TryGetProperty("task_id", out _) ||
            !targetInfo.TryGetProperty("file_path", out _))
        {
            throw new InvalidOperationException("BrewTotal target_info 必须始终包含 task_id 与 file_path。");
        }
    }
}
