using System.Buffers.Binary;
using Xdows_Model_Config;

namespace Xdows_Model_Invoker;

/// <summary>Adaptive v1: reuse the Flash head window; the same view is used during training.</summary>
public static class AdaptiveReviewFeatures
{
    public const int WindowSize = FlashFeatureExtractor.FlashRegionSize;
    public const int ContextCount = FeatureSchema.ProStructuralCount + FeatureSchema.ProImportStatsCount + 64 + 256 + 256;
    public const int TokenCount = 1024;
    public const int FeatureCount = FeatureSchema.FlashFeatureCount + ContextCount + TokenCount + 1;
    private const int TokenBuckets = 1 << 20;

    internal static float[] Compose(byte[] head, float[] flash, float probability)
    {
        if (flash.Length != FeatureSchema.FlashFeatureCount) throw new ArgumentException("Invalid Flash feature count.");
        var result = new float[FeatureCount];
        flash.CopyTo(result, 0);
        WriteContext(head, result.AsSpan(flash.Length, ContextCount));
        WriteTokens(head, result.AsSpan(flash.Length + ContextCount, TokenCount));
        result[^1] = probability / 100f;
        return result;
    }

    // One representative per slot bounds both CPU and memory. Zero denotes an empty slot.
    public static void WriteTokens(ReadOnlySpan<byte> head, Span<float> tokens)
    {
        if (tokens.Length != TokenCount || head.Length > WindowSize) throw new ArgumentException("Invalid token window or output length.");
        tokens.Clear();
        for (int i = 0; i < head.Length;)
        {
            if (!Word(head[i])) { i++; continue; }
            bool wide = i + 3 < head.Length && head[i + 1] == 0 && Word(head[i + 2]) && head[i + 3] == 0;
            int length = 0;
            uint hash = 2166136261;
            while (i < head.Length && Word(head[i]) && (!wide || (i + 1 < head.Length && head[i + 1] == 0)))
            {
                hash = unchecked((hash ^ (uint)(head[i] | 32)) * 16777619);
                i += wide ? 2 : 1;
                length++;
            }
            if (length is < 5 or > 80) continue;
            hash ^= hash >> 16;
            int slot = (int)(hash % TokenCount);
            int token = (int)(hash % TokenBuckets) + 1;
            if (tokens[slot] == 0 || token < tokens[slot]) tokens[slot] = token;
        }
    }

    private static bool Word(byte b) => (b | 32) is >= 'a' and <= 'z' || b is >= (byte)'0' and <= (byte)'9';

    public static void WriteContext(byte[] head, Span<float> context)
    {
        if (context.Length != ContextCount || head.Length is 0 or > WindowSize)
            throw new ArgumentException("Invalid Adaptive review window or output length.");
        context.Clear();
        ProHybridFeatureExtractor.ExtractStructuralFeatures(head).CopyTo(context);
        var imports = ImportFeatureExtractor.ExtractFromBytes(head);
        imports.Stats.CopyTo(context[32..]);
        // Malformed lengths in legacy structure/import statistics can produce log(0).
        for (int i = 0; i < 48; i++)
            if (!float.IsFinite(context[i])) context[i] = 0;
        WriteHeader(head, context.Slice(48, 64));
        // Separate DLL and API spaces. Count the occupied original buckets per group.
        Fold(imports.DllBuckets, context.Slice(112, 64));
        Fold(imports.ApiBuckets, context.Slice(176, 192));
        var histogram = context[368..];
        foreach (byte b in head) histogram[b]++;
        for (int i = 0; i < histogram.Length; i++) histogram[i] /= head.Length;
    }

    private static void Fold(ReadOnlySpan<float> source, Span<float> groups)
    {
        for (int i = 0; i < source.Length; i++)
            if (source[i] != 0) groups[i % groups.Length]++;
    }

    private static void WriteHeader(ReadOnlySpan<byte> h, Span<float> f)
    {
        if (h.Length < 64) return;
        uint pe = U32(h, 60);
        if (pe > h.Length - 24 || U32(h, (int)pe) != 0x4550) return;
        int opt = (int)pe + 24, size = U16(h, opt - 4);
        if (size < 96 || size > h.Length - opt) return;
        var o = h.Slice(opt, size);
        int dirs = U16(o, 0) switch { 0x10b => 96, 0x20b => 112, _ => 0 };
        if (dirs == 0 || size < dirs) return;
        f[0] = pe;
        f[1] = U16(h, opt - 20);
        f[2] = U32(h, opt - 16) / (30 * 86400); // coarse COFF time, never a sample identifier
        f[3] = U32(h, opt - 8);
        f[4] = size;
        f[5] = U16(h, opt - 2);
        f[6] = U16(o, 70);
        f[7] = U16(o, 44) * 65536u + U16(o, 46);
        f[8] = U32(o, 16);
        f[9] = U32(o, 20);
        f[10] = U32(o, 32);
        f[11] = U32(o, 36);
        f[12] = U32(o, 60);
        f[13] = U32(o, dirs - 4);
        f[14] = U32(o, dirs == 96 ? 76 : 80);
        f[15] = U32(o, dirs == 96 ? 84 : 96);
        for (int i = 0; i < 16 && dirs + i * 8 + 8 <= size && i < U32(o, dirs - 4); i++)
            f[16 + i] = U32(o, dirs + i * 8);

        int sections = opt + size;
        int count = Math.Min(96, Math.Min((int)U16(h, opt - 18), (h.Length - sections) / 40));
        for (int i = 0; i < count; i++)
        {
            var section = h.Slice(sections + i * 40, 40);
            uint length = U32(section, 8), address = U32(section, 12);
            uint raw = U32(section, 16), start = U32(section, 20), flags = U32(section, 36);
            if (i < 4)
            {
                f[32 + i * 4] = length;
                f[33 + i * 4] = raw;
                f[34 + i * 4] = start;
                f[35 + i * 4] = flags;
            }
            if (section[0] == '.') f[48]++;
            if (section[0] == 0) f[49]++;
            if (section.StartsWith(".text\0"u8)) f[50]++;
            if (section.StartsWith(".rdata\0"u8)) f[51]++;
            if (section.StartsWith(".data\0"u8)) f[52]++;
            if (section.StartsWith(".rsrc\0"u8)) f[53]++;
            if (section.StartsWith(".reloc\0"u8)) f[54]++;
            if ((flags & 0x02000000) != 0) f[55]++;
            uint entry = U32(o, 16);
            if (entry >= address && entry - address < Math.Max(length, raw))
            {
                f[56] = flags;
                f[57] = entry - address;
                f[58] = (float)(entry - address) / Math.Max(length, raw);
                f[59] = (float)((long)raw - length);
            }
        }
        f[60] = h[..(int)pe].IndexOf("Rich"u8);
        f[61] = h.IndexOf("VS_VERSION_INFO"u8) >= 0 || h.IndexOf("V\0S\0_\0V\0E\0R\0S\0I\0O\0N\0_\0I\0N\0F\0O\0"u8) >= 0 ? 1 : 0;
        f[62] = h.IndexOf("C\0o\0m\0p\0a\0n\0y\0N\0a\0m\0e\0"u8) >= 0 ? 1 : 0;
        f[63] = h.IndexOf("O\0r\0i\0g\0i\0n\0a\0l\0F\0i\0l\0e\0n\0a\0m\0e\0"u8) >= 0 ? 1 : 0;
    }

    private static ushort U16(ReadOnlySpan<byte> bytes, int offset) => BinaryPrimitives.ReadUInt16LittleEndian(bytes[offset..]);
    private static uint U32(ReadOnlySpan<byte> bytes, int offset) => BinaryPrimitives.ReadUInt32LittleEndian(bytes[offset..]);
}
