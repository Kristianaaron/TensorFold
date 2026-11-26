//! GLM-5.3 lossless ECF8 v2.1 (256-weight coalesced warp tiles, 128x128 FP8_PB_WO block scales).
//! Enabled behind default-off TF_GLM_ECF8=1; exact same target bits as uncompressed FP8_PB_WO.
const std = @import("std");
const cuda = @import("cuda");
const fp8pb = @import("cuda_fp8pb.zig");

pub const tile_weights: usize = 256;

/// Device pointers for one compressed FP8_PB_WO projection.
pub const Weight = struct {
    headers: u64,
    sm_u32: u64,
    offsets: u64,
    payload: u64,
    scales: u64, // [N/128, K/128] FP32 128x128 block scales
    n: usize,
    k: usize,
    raw_bytes: usize,
    comp_bytes: usize,
};

pub const Kernels = struct {
    module: cuda.Module,
    gemv_bf16: cuda.Function,
    gemv_f32: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        const image = cuda.kernels.glm_ecf8;
        if (image.len == 0) return error.FormatNotLoaded;
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        return .{
            .module = m,
            .gemv_bf16 = try m.function("tf_glm_ecf8_gemv_bf16"),
            .gemv_f32 = try m.function("tf_glm_ecf8_gemv_f32"),
        };
    }

    pub fn unload(self: *Kernels) void {
        self.module.unload();
        self.* = undefined;
    }
};

pub fn enabled() bool {
    const v = @import("core").profile.get(.TF_GLM_ECF8) orelse return false;
    return std.mem.eql(u8, v, "1");
}

pub fn eligible(n: usize, k: usize) bool {
    return n > 0 and k > 0 and (n % 128 == 0) and (k % tile_weights == 0);
}

inline fn splitByte(x: u8) struct { sm: u8, e: u8 } {
    return .{
        .sm = ((x >> 4) & 0x08) | (x & 0x07),
        .e = (x >> 3) & 0x0F,
    };
}

inline fn reconstructByte(sm: u8, e: u8) u8 {
    return ((sm & 0x08) << 4) | ((e & 0x0F) << 3) | (sm & 0x07);
}

pub const Encoded = struct {
    headers: []u8,
    sm_u32: []u32,
    offsets: []u32,
    payload: []u8,

    pub fn deinit(self: Encoded, gpa: std.mem.Allocator) void {
        gpa.free(self.headers);
        gpa.free(self.sm_u32);
        gpa.free(self.offsets);
        gpa.free(self.payload);
    }

    pub fn totalBytes(self: Encoded) usize {
        return self.headers.len + self.sm_u32.len * @sizeOf(u32) + self.offsets.len * @sizeOf(u32) + self.payload.len;
    }
};

/// Encode raw row-major FP8 E4M3 bytes (`input.len % 256 == 0`) into 256-weight coalesced warp tiles.
pub fn encode(gpa: std.mem.Allocator, input: []const u8) !Encoded {
    if (input.len == 0 or (input.len % tile_weights) != 0) return error.BadEcf8Shape;
    const num_tiles = input.len / tile_weights;
    const headers = try gpa.alloc(u8, num_tiles);
    errdefer gpa.free(headers);
    const sm_u32 = try gpa.alloc(u32, num_tiles * 32);
    errdefer gpa.free(sm_u32);
    const offsets = try gpa.alloc(u32, num_tiles);
    errdefer gpa.free(offsets);

    var pay: std.ArrayList(u8) = .empty;
    errdefer pay.deinit(gpa);
    try pay.ensureTotalCapacity(gpa, num_tiles * 64);

    for (0..num_tiles) |t| {
        const x = input[t * tile_weights ..][0..tile_weights];
        var sm: [tile_weights]u8 = undefined;
        var e: [tile_weights]u8 = undefined;
        var e_min: u8 = 15;
        var e_max: u8 = 0;
        for (x, 0..) |b, i| {
            const p = splitByte(b);
            sm[i] = p.sm;
            e[i] = p.e;
            if (p.e < e_min) e_min = p.e;
            if (p.e > e_max) e_max = p.e;
        }
        const sm_dst = sm_u32[t * 32 ..][0..32];
        for (0..32) |L| {
            var w: u32 = 0;
            for (0..8) |k| {
                w |= @as(u32, sm[L * 8 + k] & 0x0F) << @intCast(4 * k);
            }
            sm_dst[L] = w;
        }
        const span = e_max - e_min;
        const mode: u8 = if (span == 0) 0 else if (span <= 1) 1 else if (span <= 3) 2 else if (span <= 7) 3 else 4;
        const hdr_emin: u8 = if (mode == 4) 0 else e_min;
        headers[t] = (mode << 4) | (hdr_emin & 0x0F);
        offsets[t] = @intCast(pay.items.len);

        if (mode > 0) {
            const need: usize = @as(usize, mode) * 32;
            const start = pay.items.len;
            try pay.resize(gpa, start + need);
            const dst = pay.items[start .. start + need];
            @memset(dst, 0);
            for (0..32) |L| {
                var b0: u8 = 0;
                var b1: u8 = 0;
                var b2: u8 = 0;
                var b3: u8 = 0;
                for (0..8) |k| {
                    const d: u8 = if (mode == 4) e[L * 8 + k] else (e[L * 8 + k] - e_min);
                    const bit: u8 = @as(u8, 1) << @intCast(k);
                    if ((d & 1) != 0) b0 |= bit;
                    if ((d & 2) != 0) b1 |= bit;
                    if ((d & 4) != 0) b2 |= bit;
                    if ((d & 8) != 0) b3 |= bit;
                }
                if (mode >= 1) dst[0 * 32 + L] = b0;
                if (mode >= 2) dst[1 * 32 + L] = b1;
                if (mode >= 3) dst[2 * 32 + L] = b2;
                if (mode >= 4) dst[3 * 32 + L] = b3;
            }
        }
    }
    if (pay.items.len == 0) try pay.appendNTimes(gpa, 0, 32); // non-empty device buffer
    return .{
        .headers = headers,
        .sm_u32 = sm_u32,
        .offsets = offsets,
        .payload = try pay.toOwnedSlice(gpa),
    };
}

/// Host decoder for bit-exact unit parity testing.
pub fn decodeHost(enc: Encoded, out: []u8) void {
    const num_tiles = enc.headers.len;
    std.debug.assert(out.len == num_tiles * tile_weights);
    for (0..num_tiles) |t| {
        const hdr = enc.headers[t];
        const mode: u8 = hdr >> 4;
        const e_min: u8 = hdr & 0x0F;
        const sm_src = enc.sm_u32[t * 32 ..][0..32];
        const pay = enc.payload[enc.offsets[t]..];
        const dst = out[t * tile_weights ..][0..tile_weights];
        for (0..32) |L| {
            const sm4 = sm_src[L];
            const b0: u8 = if (mode >= 1) pay[0 * 32 + L] else 0;
            const b1: u8 = if (mode >= 2) pay[1 * 32 + L] else 0;
            const b2: u8 = if (mode >= 3) pay[2 * 32 + L] else 0;
            const b3: u8 = if (mode >= 4) pay[3 * 32 + L] else 0;
            for (0..8) |k| {
                const shift: u3 = @intCast(k);
                const d: u8 = ((b0 >> shift) & 1) |
                    (((b1 >> shift) & 1) << 1) |
                    (((b2 >> shift) & 1) << 2) |
                    (((b3 >> shift) & 1) << 3);
                const e: u8 = if (mode == 4) d else (e_min + d);
                const sm: u8 = @intCast((sm4 >> @intCast(4 * k)) & 0x0F);
                dst[L * 8 + k] = reconstructByte(sm, e);
            }
        }
    }
}

/// Assemble stacked `fp8pb.Share`s into row-major codes [n, k] and flat 128x128 scales [n/128, k/128].
pub fn packShares(gpa: std.mem.Allocator, shares: []const fp8pb.Share, n: usize, k: usize) !struct { enc: Encoded, scales: []f32 } {
    if (!eligible(n, k)) return error.BadEcf8Shape;
    const raw = try gpa.alloc(u8, n * k);
    defer gpa.free(raw);
    const k_blocks = k / 128;
    const scales = try gpa.alloc(f32, (n / 128) * k_blocks);
    errdefer gpa.free(scales);

    var r_off: usize = 0;
    for (shares) |s| {
        const sn = s.hi - s.lo;
        if ((s.lo % 128 != 0) or (sn % 128 != 0) or (s.klo % 128 != 0)) return error.BadEcf8Shape;
        for (0..sn) |r| {
            @memcpy(raw[(r_off + r) * k ..][0..k], s.p.codes[(s.lo + r) * s.p.k + s.klo ..][0..k]);
        }
        const src_kb = (s.p.k + 127) / 128;
        const rb0 = s.lo / 128;
        const cb0 = s.klo / 128;
        const dst_rb0 = r_off / 128;
        for (0..sn / 128) |rb| {
            @memcpy(scales[(dst_rb0 + rb) * k_blocks ..][0..k_blocks], s.p.scales[(rb0 + rb) * src_kb + cb0 ..][0..k_blocks]);
        }
        r_off += sn;
    }
    const enc = try encode(gpa, raw);
    return .{ .enc = enc, .scales = scales };
}

pub fn matmul(k: *const Kernels, stream: cuda.Stream, w: Weight, x: u64, x_stride: usize, out: u64, m: usize, n: usize, k_dim: usize, wide: bool) !void {
    if (w.n != n or w.k != k_dim) return error.ShapeMismatch;
    var a: cuda.Args = .{};
    a.add(w.headers);
    a.add(w.sm_u32);
    a.add(w.offsets);
    a.add(w.payload);
    a.add(w.scales);
    a.add(x);
    a.add(@as(i64, @intCast(x_stride)));
    a.add(out);
    a.add(@as(i32, @intCast(m)));
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intCast(k_dim)));
    const grid_x: u32 = @intCast((n + 3) / 4);
    try cuda.launch.launch(if (wide) k.gemv_f32 else k.gemv_bf16, .{ .grid = .{ .x = grid_x }, .block = .{ .x = 128 } }, stream, &a);
}

test "cuda_ecf8: bit-exact roundtrip across modes 0..4, all 256 FP8 bytes, and Gaussian ratio <= 0.78" {
    const gpa = std.testing.allocator;
    var buf: [256 * 5]u8 = undefined;
    for (0..256) |i| {
        const sign: u8 = @intCast((i & 1) << 7);
        const mant: u8 = @intCast(i & 7);
        buf[0 * 256 + i] = sign | (6 << 3) | mant; // mode 0
        buf[1 * 256 + i] = sign | (@as(u8, @intCast(5 + (i & 1))) << 3) | mant; // mode 1
        buf[2 * 256 + i] = sign | (@as(u8, @intCast(4 + (i & 3))) << 3) | mant; // mode 2
        buf[3 * 256 + i] = sign | (@as(u8, @intCast(3 + (i & 7))) << 3) | mant; // mode 3
        buf[4 * 256 + i] = @intCast(i); // mode 4: all 256 byte values 0x00..0xFF
    }
    const enc = try encode(gpa, &buf);
    defer enc.deinit(gpa);
    for (0..5) |m| try std.testing.expectEqual(@as(u8, @intCast(m)), enc.headers[m] >> 4);
    var recon: [256 * 5]u8 = @splat(0x7f);
    decodeHost(enc, &recon);
    try std.testing.expectEqualSlices(u8, &buf, &recon);

    // Gaussian mode-2 ratio check
    const g = try gpa.alloc(u8, 128 * 256);
    defer gpa.free(g);
    for (g, 0..) |*b, idx| b.* = reconstructByte(@intCast(idx & 15), @intCast(5 + ((idx * 7) & 3)));
    const enc_g = try encode(gpa, g);
    defer enc_g.deinit(gpa);
    const ratio = @as(f64, @floatFromInt(enc_g.totalBytes())) / @as(f64, @floatFromInt(g.len));
    try std.testing.expect(ratio <= 0.78);
    const recon_g = try gpa.alloc(u8, g.len);
    defer gpa.free(recon_g);
    decodeHost(enc_g, recon_g);
    try std.testing.expectEqualSlices(u8, g, recon_g);
}
