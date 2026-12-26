using System.Buffers.Binary;

namespace Xdows_Model_Invoker;

/// <summary>Flash 的 PE 结构特征。只看 Flash 已读的头部窗口；缺失字段保持 0。</summary>
internal static class FlashPeFeatures
{
    private static ushort U16(ReadOnlySpan<byte> bytes, int offset) => BinaryPrimitives.ReadUInt16LittleEndian(bytes[offset..]);
    private static uint U32(ReadOnlySpan<byte> bytes, int offset) => BinaryPrimitives.ReadUInt32LittleEndian(bytes[offset..]);
    private static float Log(double value) => (float)Math.Log(1 + value);
    private static float Ratio(long value, long size) => (float)((double)value / size);

    internal static void Write(ReadOnlySpan<byte> h, long size, Span<float> f)
    {
        if (h.Length < 64 || size <= 0) return;
        uint pe = U32(h, 60);
        if (pe > h.Length - 24 || U32(h, (int)pe) != 0x4550) return;
        int opt = (int)pe + 24, optSize = U16(h, opt - 4);
        if (optSize < 96 || optSize > h.Length - opt) return;
        var o = h.Slice(opt, optSize);
        int dirs = U16(o, 0) switch { 0x10b => 96, 0x20b => 112, _ => 0 };
        if (dirs == 0 || o.Length < dirs) return;
        int sections = opt + optSize;
        int n = Math.Min(96, Math.Min((int)U16(h, opt - 18), (h.Length - sections) / 40));
        uint headers = U32(o, 60), entry = U32(o, 16);
        f[0] = (U16(h, opt - 2) >> 13) & 1; // DLL
        f[1] = U32(o, 64) != 0 ? 1 : 0;
        f[2] = U16(o, 68);
        f[3] = (U16(o, 70) >> 14) & 1; // Guard CF
        f[4] = o[2] * 256 + o[3];
        f[5] = U16(o, 40) * 256 + U16(o, 42);
        f[6] = U16(o, 48) * 256 + U16(o, 50);
        f[7] = Log(dirs == 96 ? U32(o, 72) : BinaryPrimitives.ReadUInt64LittleEndian(o[72..]));
        f[8] = Log(dirs == 96 ? U32(o, 80) : BinaryPrimitives.ReadUInt64LittleEndian(o[88..]));
        f[9] = Log(U32(o, 4));
        f[10] = Log(U32(o, 8));
        f[11] = Ratio(U32(o, 4), size);
        f[12] = Ratio(U32(o, 8), size);
        f[13] = Ratio(U32(o, 56), size);
        f[14] = Ratio(headers, size);
        f[15] = (long)headers - (sections + 40 * n);

        // 数据目录：保留各项大小与相对文件大小，不将证书目录存在视为已验签。
        int count = (int)Math.Min(U32(o, dirs - 4), (uint)Math.Min(16, (o.Length - dirs) / 8));
        Span<uint> addresses = stackalloc uint[16], lengths = stackalloc uint[16];
        addresses.Clear();
        lengths.Clear();
        for (int i = 0; i < count; i++)
        {
            addresses[i] = U32(o, dirs + i * 8);
            lengths[i] = U32(o, dirs + i * 8 + 4);
            f[16 + i] = Log(lengths[i]);
            if (addresses[i] != 0 && lengths[i] != 0) f[32]++;
        }
        f[33] = Ratio(lengths[1], size);
        f[34] = Ratio(lengths[4], size);
        f[35] = Ratio(lengths[5], size);
        f[36] = Ratio(lengths[12], size);

        long rawEnd = Math.Min(headers, size), writable = 0;
        int debug = -1, resource = -1;
        double maxExpansion = 0, minExpansion = double.MaxValue;
        for (int i = 0; i < n; i++)
        {
            var s = h.Slice(sections + 40 * i, 40);
            uint virtualSize = U32(s, 8), rva = U32(s, 12), rawSize = U32(s, 16), raw = U32(s, 20), flags = U32(s, 36);
            if ((flags & 0x80000000) != 0) { f[37]++; writable += rawSize; }
            if ((flags & 0x20000000) != 0) f[38]++;
            if (virtualSize > rawSize) f[39]++;
            if (rawSize == 0) continue;
            if ((long)raw + rawSize <= size) rawEnd = Math.Max(rawEnd, (long)raw + rawSize);
            double expansion = (double)virtualSize / rawSize;
            maxExpansion = Math.Max(maxExpansion, expansion);
            minExpansion = Math.Min(minExpansion, expansion);
            if (entry >= rva && entry - rva < Math.Max(virtualSize, rawSize)) f[40] = Ratio(rawSize, size);
            if (debug < 0) debug = Map(addresses[6], rva, raw, rawSize, h.Length);
            if (resource < 0) resource = Map(addresses[2], rva, raw, rawSize, h.Length);
        }
        f[41] = Ratio(writable, size);
        f[42] = Log(maxExpansion);
        f[43] = minExpansion < double.MaxValue ? Log(minExpansion) : 0;
        long overlay = size - rawEnd;
        bool hasCertificate = addresses[4] >= rawEnd && lengths[4] >= 8 && (long)addresses[4] + lengths[4] <= size;
        f[44] = Log(overlay);
        f[45] = Ratio(overlay - (hasCertificate ? lengths[4] : 0), size);
        f[46] = hasCertificate && (long)addresses[4] + lengths[4] == size ? 1 : 0;
        ReadDebug(h, debug, lengths[6], f);
        ReadResources(h, resource, lengths[2], f);
        f[57] = Entropy(h[..Math.Min(h.Length, 4096)]);
        f[58] = Entropy(h[..(int)Math.Min(headers, (uint)Math.Min(h.Length, 16384))]);
        f[59] = Entropy(h[..Math.Min((int)pe, 4096)]);
        f[60] = (U16(h, opt - 2) >> 9) & 1;
        f[61] = Log(dirs == 96 ? U32(o, 28) : BinaryPrimitives.ReadUInt64LittleEndian(o[24..]));
    }

    private static int Map(uint target, uint rva, uint raw, uint rawSize, int length)
    {
        if (target == 0 || target < rva || target - rva >= rawSize) return -1;
        long offset = (long)raw + target - rva;
        return offset < length ? (int)offset : -1;
    }

    private static float Entropy(ReadOnlySpan<byte> region)
    {
        Span<long> counts = stackalloc long[256];
        counts.Clear();
        foreach (byte value in region) counts[value]++;
        return (float)ByteAnalysisHelper.ComputeEntropy(counts, region.Length);
    }

    private static void ReadDebug(ReadOnlySpan<byte> h, int debug, uint length, Span<float> f)
    {
        if (debug < 0) return;
        int count = Math.Min(32, Math.Min((h.Length - debug) / 28, (int)(length / 28)));
        f[47] = count;
        int types = 0;
        for (int i = 0; i < count; i++)
        {
            var d = h.Slice(debug + 28 * i, 28);
            uint type = U32(d, 12), size = U32(d, 16), offset = U32(d, 24);
            if (type < 24) types |= 1 << (int)type;
            if (type == 16) f[49] = 1;
            if (type != 2 || size < 25 || offset > h.Length - 25) continue;
            int start = (int)offset + 24;
            if (!h[(int)offset..].StartsWith("RSDS"u8)) continue;
            var path = h.Slice(start, Math.Min((int)Math.Min(size - 24, 1024u), h.Length - start));
            int end = path.IndexOf((byte)0);
            if (end >= 0) path = path[..end];
            f[50] = 1;
            f[51] = path.Length;
            f[52] = path.IndexOf("\\Users\\"u8) >= 0 ? 1 : 0;
        }
        f[48] = types;
    }

    private static void ReadResources(ReadOnlySpan<byte> h, int resource, uint length, Span<float> f)
    {
        if (resource < 0 || length < 16 || resource > h.Length - 16) return;
        var r = h.Slice(resource, (int)Math.Min(length, (uint)(h.Length - resource)));
        int count = Math.Min(128, Math.Min(U16(r, 12) + U16(r, 14), (r.Length - 16) / 8));
        f[53] = count;
        for (int i = 0; i < count; i++)
        {
            uint type = U32(r, 16 + 8 * i);
            if (type == 24) f[54] = 1;
            if (type == 16) f[55] = 1;
        }
        if (f[55] == 0) return;
        // 限定资源扫描范围；只统计字段是否出现，不收集具体字符串。
        r = r[..Math.Min(r.Length, 128 * 1024)];
        if (r.IndexOf("C\0o\0m\0p\0a\0n\0y\0N\0a\0m\0e\0"u8) >= 0) f[56]++;
        if (r.IndexOf("P\0r\0o\0d\0u\0c\0t\0N\0a\0m\0e\0"u8) >= 0) f[56]++;
        if (r.IndexOf("F\0i\0l\0e\0D\0e\0s\0c\0r\0i\0p\0t\0i\0o\0n\0"u8) >= 0) f[56]++;
        if (r.IndexOf("L\0e\0g\0a\0l\0C\0o\0p\0y\0r\0i\0g\0h\0t\0"u8) >= 0) f[56]++;
        if (r.IndexOf("O\0r\0i\0g\0i\0n\0a\0l\0F\0i\0l\0e\0n\0a\0m\0e\0"u8) >= 0) f[56]++;
    }
}
