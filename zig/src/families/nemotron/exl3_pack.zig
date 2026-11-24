const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;

const pack_format = "tensorfold-nemotron-exl3-experts/1";
const experts_count = 130;
const test_binding = "0000000000000000000000000000000000000000000000000000000000000000";
const required_fields = ",\"binding\":{\"router_sha256\":\"" ++ test_binding ++ "\"},\"shared\":[128,129],\"files\":[]";

pub const Meta = struct {
    width: usize,
    real_width: usize,
    experts: usize,
    mtp_layers: []const usize,
    manifest: std.json.ObjectMap,
    binding: [32]u8,
    shared: [2]usize,
    files: std.json.Array,
};
pub const Summary = struct { matrices: usize = 0, mtp_matrices: usize = 0, widths: [17]usize = @splat(0), mtp_experts: bool = false };

pub fn parseMeta(gpa: std.mem.Allocator, root: std.json.Value, expert_width: usize, layers: []const usize) !Meta {
    if (root != .object) return error.BadPack;
    const format = stringField(root.object, "format") catch return error.BadPack;
    if (!std.mem.eql(u8, format, pack_format)) return error.BadPack;
    if (!std.mem.eql(u8, try stringField(root.object, "codebook"), "mul1")) return error.BadPack;
    const width = try usizeField(root.object, "width");
    const real_width = usizeField(root.object, "real_width") catch {
        std.log.warn("EXL3 pack real_width missing or invalid: config {d}", .{expert_width});
        return error.BadPack;
    };
    const count = try usizeField(root.object, "experts");
    if (real_width != expert_width) {
        std.log.warn("EXL3 pack real_width mismatch: config {d}, pack {d}", .{ expert_width, real_width });
        return error.BadPack;
    }
    const pack_layers = usizeArrayField(gpa, root.object, "layers") catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            std.log.warn("EXL3 pack layers missing or invalid: config {any}", .{layers});
            return error.BadPack;
        },
    };
    defer gpa.free(pack_layers);
    if (!std.mem.eql(usize, pack_layers, layers)) {
        std.log.warn("EXL3 pack layers mismatch: config {any}, pack {any}", .{ layers, pack_layers });
        return error.BadPack;
    }
    const mtp_layers = usizeArrayField(gpa, root.object, "mtp_layers") catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            std.log.warn("EXL3 pack mtp_layers missing or invalid: config [] or [1]", .{});
            return error.BadPack;
        },
    };
    errdefer gpa.free(mtp_layers);
    if (mtp_layers.len != 0 and !(mtp_layers.len == 1 and mtp_layers[0] == 1)) {
        std.log.warn("EXL3 pack mtp_layers mismatch: config [] or [1], pack {any}", .{mtp_layers});
        return error.BadPack;
    }
    const manifest_v = root.object.get("manifest") orelse return error.BadPack;
    if (manifest_v != .object or width == 0 or count != experts_count) return error.BadPack;
    const bound = try bindingField(root.object);
    const shared = try sharedField(root.object);
    const files = try filesField(root.object);
    return .{ .width = width, .real_width = real_width, .experts = count, .mtp_layers = mtp_layers, .manifest = manifest_v.object, .binding = bound, .shared = shared, .files = files };
}

/// The backbone router digest the writer stored: 64 lowercase hex characters.
fn bindingField(obj: std.json.ObjectMap) ![32]u8 {
    const value = obj.get("binding") orelse {
        std.log.warn("EXL3 pack binding is missing", .{});
        return error.BadPack;
    };
    if (value != .object) {
        std.log.warn("EXL3 pack binding.router_sha256 is missing or invalid", .{});
        return error.BadPack;
    }
    const sha = value.object.get("router_sha256") orelse {
        std.log.warn("EXL3 pack binding.router_sha256 is missing", .{});
        return error.BadPack;
    };
    if (sha != .string or sha.string.len != 64) {
        std.log.warn("EXL3 pack binding.router_sha256 must be 64 lowercase hex characters", .{});
        return error.BadPack;
    }
    for (sha.string) |ch| {
        if (!((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'))) {
            std.log.warn("EXL3 pack binding.router_sha256 must be 64 lowercase hex characters", .{});
            return error.BadPack;
        }
    }
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, sha.string) catch return error.BadPack;
    return out;
}

/// The two shared halves are always the last two expert indices.
fn sharedField(obj: std.json.ObjectMap) ![2]usize {
    const value = obj.get("shared") orelse {
        std.log.warn("EXL3 pack shared is missing", .{});
        return error.BadPack;
    };
    if (value != .array or value.array.items.len != 2) {
        std.log.warn("EXL3 pack shared must be [128, 129]", .{});
        return error.BadPack;
    }
    var out: [2]usize = undefined;
    for (value.array.items, 0..) |item, i| {
        if (item != .integer or item.integer < 0) {
            std.log.warn("EXL3 pack shared must be [128, 129]", .{});
            return error.BadPack;
        }
        out[i] = @intCast(item.integer);
    }
    if (out[0] != experts_count - 2 or out[1] != experts_count - 1) {
        std.log.warn("EXL3 pack shared must be [128, 129]", .{});
        return error.BadPack;
    }
    return out;
}

/// The pack's shard file names, checked against experts.safetensors.index.json in `load`.
fn filesField(obj: std.json.ObjectMap) !std.json.Array {
    const value = obj.get("files") orelse {
        std.log.warn("EXL3 pack files is missing", .{});
        return error.BadPack;
    };
    if (value != .array) {
        std.log.warn("EXL3 pack files must be an array of strings", .{});
        return error.BadPack;
    }
    for (value.array.items) |item| {
        if (item != .string) {
            std.log.warn("EXL3 pack files must be an array of strings", .{});
            return error.BadPack;
        }
    }
    return value.array;
}

/// The pack's `files` and the index's weight map name the same shards.
pub fn checkFiles(gpa: std.mem.Allocator, files: std.json.Array, weight_map: std.json.ObjectMap) !void {
    var declared: std.StringHashMapUnmanaged(void) = .empty;
    defer declared.deinit(gpa);
    for (files.items) |item| {
        if (item != .string) return error.BadPack;
        const gop = try declared.getOrPut(gpa, item.string);
        if (gop.found_existing) {
            std.log.warn("EXL3 pack files names {s} twice", .{item.string});
            return error.BadPack;
        }
    }
    var actual: std.StringHashMapUnmanaged(void) = .empty;
    defer actual.deinit(gpa);
    var it = weight_map.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* != .string) return error.BadPack;
        try actual.put(gpa, entry.value_ptr.string, {});
    }
    if (declared.count() != actual.count()) {
        std.log.warn("EXL3 pack files do not match experts.safetensors.index.json", .{});
        return error.BadPack;
    }
    var found = actual.iterator();
    while (found.next()) |entry| {
        if (!declared.contains(entry.key_ptr.*)) {
            std.log.warn("EXL3 pack files do not match experts.safetensors.index.json", .{});
            return error.BadPack;
        }
    }
}

/// The pack's `files` against its index, before any tensor is read or uploaded.
pub fn checkPackFiles(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, expert_width: usize, layers: []const usize) !void {
    const parsed = try parseMetaFile(gpa, io, dir, expert_width, layers);
    defer gpa.free(parsed.text);
    defer parsed.json.deinit();
    defer gpa.free(parsed.meta.mtp_layers);
    const index_text = parseJson(gpa, io, dir, "experts.safetensors.index.json") catch return error.BadPack;
    defer gpa.free(index_text);
    const index_json = std.json.parseFromSlice(std.json.Value, gpa, index_text, .{}) catch return error.BadPack;
    defer index_json.deinit();
    if (index_json.value != .object) return error.BadPack;
    const map_value = index_json.value.object.get("weight_map") orelse return error.BadPack;
    if (map_value != .object) return error.BadPack;
    try checkFiles(gpa, parsed.meta.files, map_value.object);
}

fn usizeArrayField(gpa: std.mem.Allocator, obj: std.json.ObjectMap, name: []const u8) ![]usize {
    const value = obj.get(name) orelse return error.BadPack;
    if (value != .array) return error.BadPack;
    const out = try gpa.alloc(usize, value.array.items.len);
    errdefer gpa.free(out);
    for (value.array.items, 0..) |item, i| {
        switch (item) {
            .integer => |n| {
                if (n < 0 or @as(u64, @intCast(n)) > @as(u64, std.math.maxInt(usize))) return error.BadPack;
                out[i] = @intCast(n);
            },
            .float => |n| {
                if (!std.math.isFinite(n) or n < 0 or n >= @as(f64, @floatFromInt(std.math.maxInt(usize))) or @floor(n) != n) return error.BadPack;
                out[i] = @intFromFloat(n);
            },
            else => return error.BadPack,
        }
    }
    return out;
}

fn stringField(obj: std.json.ObjectMap, name: []const u8) ![]const u8 {
    const value = obj.get(name) orelse return error.BadPack;
    if (value != .string) return error.BadPack;
    return value.string;
}

fn numberField(obj: std.json.ObjectMap, name: []const u8) !f64 {
    const value = obj.get(name) orelse return error.BadPack;
    return switch (value) {
        .integer => |n| @floatFromInt(n),
        .float => |n| n,
        else => error.BadPack,
    };
}

fn usizeField(obj: std.json.ObjectMap, name: []const u8) !usize {
    const n = try numberField(obj, name);
    if (!std.math.isFinite(n) or n < 0 or n >= @as(f64, @floatFromInt(std.math.maxInt(usize))) or @floor(n) != n) return error.BadPack;
    return @intFromFloat(n);
}

fn halfBits(value: f64) !u32 {
    const k2 = value * 2.0;
    if (!std.math.isFinite(k2) or @floor(k2) != k2 or k2 < 2 or k2 > 16) return error.BadPack;
    return @intFromFloat(k2);
}

fn parseJson(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]u8 {
    const path = try std.fs.path.join(gpa, &.{ dir, name });
    defer gpa.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 28));
}

fn parseMetaFile(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, expert_width: usize, layers: []const usize) !struct { text: []u8, json: std.json.Parsed(std.json.Value), meta: Meta } {
    const meta_text = parseJson(gpa, io, dir, "exl3_experts.json") catch return error.BadPack;
    errdefer gpa.free(meta_text);
    const meta_json = std.json.parseFromSlice(std.json.Value, gpa, meta_text, .{}) catch return error.BadPack;
    errdefer meta_json.deinit();
    const meta = try parseMeta(gpa, meta_json.value, expert_width, layers);
    return .{ .text = meta_text, .json = meta_json, .meta = meta };
}

pub fn summary(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, expert_width: usize, layers: []const usize, mtp_loaded: bool) !Summary {
    const parsed = try parseMetaFile(gpa, io, dir, expert_width, layers);
    defer gpa.free(parsed.text);
    defer parsed.json.deinit();
    const meta = parsed.meta;
    defer gpa.free(meta.mtp_layers);
    var out: Summary = .{ .mtp_experts = mtp_loaded and meta.mtp_layers.len == 1 and meta.mtp_layers[0] == 1 };
    var it = meta.manifest.iterator();
    while (it.next()) |entry| {
        const fc1 = std.mem.endsWith(u8, entry.key_ptr.*, ".fc1");
        const fc2 = std.mem.endsWith(u8, entry.key_ptr.*, ".fc2");
        if (!fc1 and !fc2) continue;
        const mtp = std.mem.startsWith(u8, entry.key_ptr.*, "mtp.");
        if (mtp and !mtp_loaded) continue;
        const bits = try halfBits(switch (entry.value_ptr.*) { .integer => |v| @as(f64, @floatFromInt(v)), .float => |v| v, else => return error.BadPack });
        if (mtp) {
            out.mtp_matrices += 1;
            continue;
        }
        out.matrices += 1;
        out.widths[@intCast(bits)] += 1;
    }
    return out;
}

pub fn hasMtpExperts(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, expert_width: usize, layers: []const usize) !bool {
    const parsed = try parseMetaFile(gpa, io, dir, expert_width, layers);
    defer gpa.free(parsed.text);
    defer parsed.json.deinit();
    defer gpa.free(parsed.meta.mtp_layers);
    return parsed.meta.mtp_layers.len == 1 and parsed.meta.mtp_layers[0] == 1;
}

/// The pack's recorded backbone router digest.
pub fn binding(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, expert_width: usize, layers: []const usize) ![32]u8 {
    const parsed = try parseMetaFile(gpa, io, dir, expert_width, layers);
    defer gpa.free(parsed.text);
    defer parsed.json.deinit();
    defer gpa.free(parsed.meta.mtp_layers);
    return parsed.meta.binding;
}

/// The backbone's router digest: every MoE layer's gate bytes, in layer order, read past the mapping.
pub fn routerSha256(src: anytype, ck: *core.Checkpoint, pre: []const u8, c: Config) ![32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [160]u8 = undefined;
    for (c.kinds[0..c.layers], 0..) |kind, i| {
        if (kind != .moe) continue;
        const t = try ck.expect(try std.fmt.bufPrint(&buf, "{s}backbone.layers.{d}.mixer.gate.weight", .{ pre, i }), .bf16, &.{ c.experts, c.hidden });
        const host = try ck.gpa.alloc(u8, t.bytes.len);
        defer ck.gpa.free(host);
        try src.read(host, t.bytes);
        h.update(host);
    }
    return h.finalResult();
}

/// Refuses a pack the loaded backbone's router digest did not produce.
pub fn requireBinding(pack: [32]u8, here: [32]u8) !void {
    if (std.mem.eql(u8, &pack, &here)) return;
    const pack_hex = std.fmt.bytesToHex(pack, .lower);
    const here_hex = std.fmt.bytesToHex(here, .lower);
    std.log.warn("EXL3 pack is bound to another backbone: router sha256 {s} in the pack, {s} here", .{ pack_hex[0..12], here_hex[0..12] });
    return error.Exl3PackBinding;
}

pub fn load(L: anytype, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, prefix: []const u8, alloc_prefix: []const u8, dims: usize, width: usize, expert_width: usize, layers: []const usize) !cuda.exl3_experts.Layer {
    const parsed = try parseMetaFile(gpa, io, dir, expert_width, layers);
    defer gpa.free(parsed.text);
    defer parsed.json.deinit();
    const meta = parsed.meta;
    defer gpa.free(meta.mtp_layers);
    if (meta.width != width or meta.experts != experts_count) return error.BadPack;

    const index_text = parseJson(gpa, io, dir, "experts.safetensors.index.json") catch return error.BadPack;
    defer gpa.free(index_text);
    const index_json = std.json.parseFromSlice(std.json.Value, gpa, index_text, .{}) catch return error.BadPack;
    defer index_json.deinit();
    if (index_json.value != .object) return error.BadPack;
    const map_value = index_json.value.object.get("weight_map") orelse return error.BadPack;
    if (map_value != .object) return error.BadPack;
    const weight_map = map_value.object;
    try checkFiles(gpa, meta.files, weight_map);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(gpa);
    var ck: core.Checkpoint = .{ .gpa = gpa, .io = io };
    defer ck.close();
    var it = weight_map.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* != .string) return error.BadPack;
        const file_name = entry.value_ptr.string;
        if ((try seen.getOrPut(gpa, file_name)).found_existing) continue;
        ck.add(dir, file_name) catch return error.BadPack;
    }
    const e = meta.experts;
    const gate = try projection(L, gpa, &ck, meta.manifest, prefix, alloc_prefix, "fc1", dims, width, e);
    const down = try projection(L, gpa, &ck, meta.manifest, prefix, alloc_prefix, "fc2", width, dims, e);
    return .{
        .gate = gate.ptrs,
        .up = gate.ptrs,
        .down = down.ptrs,
        .gate_k2 = gate.k2,
        .up_k2 = gate.k2,
        .down_k2 = down.k2,
        .suh_g = gate.suh,
        .suh_u = gate.suh,
        .svh_g = gate.svh,
        .svh_u = gate.svh,
        .suh_d = down.suh,
        .svh_d = down.svh,
        .experts = e,
        .dims = dims,
        .width = width,
        .codebook = .mul1,
        .act_mode = 3,
    };
}

const Projection = struct { ptrs: u64, k2: u64, suh: u64, svh: u64 };

fn projection(L: anytype, gpa: std.mem.Allocator, ck: *core.Checkpoint, manifest: std.json.ObjectMap, prefix: []const u8, alloc_prefix: []const u8, matrix: []const u8, k: usize, n: usize, e: usize) !Projection {
    var stem_buf: [128]u8 = undefined;
    var suffix_buf: [160]u8 = undefined;
    var bits = try gpa.alloc(u32, e);
    defer gpa.free(bits);
    var trellis_offsets = try gpa.alloc(usize, e);
    defer gpa.free(trellis_offsets);
    var trellis_bytes: usize = 0;
    for (0..e) |expert| {
        const stem = try expertStem(&stem_buf, prefix, expert, matrix);
        const rate = manifest.get(stem) orelse return error.BadPack;
        bits[expert] = try halfBits(switch (rate) { .integer => |v| @as(f64, @floatFromInt(v)), .float => |v| v, else => return error.BadPack });
        const trellis = try ck.get(try std.fmt.bufPrint(&suffix_buf, "{s}.trellis", .{stem}));
        const trellis_width = bits[expert] * 8;
        if (trellis.dtype != .i16 or trellis.rank != 3 or trellis.dim(0) != k / 16 or trellis.dim(1) != n / 16 or trellis.dim(2) != trellis_width) return error.BadPack;
        const expected = std.math.mul(usize, std.math.mul(usize, k / 16, n / 16) catch return error.BadPack, trellis_width) catch return error.BadPack;
        if (trellis.bytes.len != expected * 2) return error.BadPack;
        trellis_offsets[expert] = trellis_bytes;
        trellis_bytes = std.math.add(usize, trellis_bytes, trellis.bytes.len) catch return error.BadPack;
        const suh = try ck.get(try std.fmt.bufPrint(&suffix_buf, "{s}.suh", .{stem}));
        const svh = try ck.get(try std.fmt.bufPrint(&suffix_buf, "{s}.svh", .{stem}));
        if (suh.dtype != .f16 or suh.rank != 1 or suh.dim(0) != k or suh.bytes.len != k * 2 or svh.dtype != .f16 or svh.rank != 1 or svh.dim(0) != n or svh.bytes.len != n * 2) return error.BadPack;
    }
    var name_buf: [64]u8 = undefined;
    var trellis_dev: u64 = undefined;
    var suh_dev: u64 = undefined;
    var svh_dev: u64 = undefined;
    if (!L.ops.k.discrete) {
        trellis_dev = try L.alloc(try std.fmt.bufPrint(&name_buf, "{s}trellis", .{alloc_prefix}), trellis_bytes);
        suh_dev = try L.alloc(try std.fmt.bufPrint(&name_buf, "{s}suh", .{alloc_prefix}), e * k * 2);
        svh_dev = try L.alloc(try std.fmt.bufPrint(&name_buf, "{s}svh", .{alloc_prefix}), e * n * 2);
        for (0..e) |expert| {
            const stem = try expertStem(&stem_buf, prefix, expert, matrix);
            const trellis = try ck.get(try std.fmt.bufPrint(&suffix_buf, "{s}.trellis", .{stem}));
            const suh = try ck.get(try std.fmt.bufPrint(&suffix_buf, "{s}.suh", .{stem}));
            const svh = try ck.get(try std.fmt.bufPrint(&suffix_buf, "{s}.svh", .{stem}));
            try L.src.upload(trellis_dev + @as(u64, @intCast(trellis_offsets[expert])), trellis.bytes);
            try L.src.upload(suh_dev + @as(u64, @intCast(expert * k * 2)), suh.bytes);
            try L.src.upload(svh_dev + @as(u64, @intCast(expert * n * 2)), svh.bytes);
        }
    } else {
        const trellis_host = try gpa.alloc(u8, trellis_bytes);
        defer gpa.free(trellis_host);
        const suh_host = try gpa.alloc(u8, e * k * 2);
        defer gpa.free(suh_host);
        const svh_host = try gpa.alloc(u8, e * n * 2);
        defer gpa.free(svh_host);
        for (0..e) |expert| {
            const stem = try expertStem(&stem_buf, prefix, expert, matrix);
            const trellis = try ck.get(try std.fmt.bufPrint(&suffix_buf, "{s}.trellis", .{stem}));
            const suh = try ck.get(try std.fmt.bufPrint(&suffix_buf, "{s}.suh", .{stem}));
            const svh = try ck.get(try std.fmt.bufPrint(&suffix_buf, "{s}.svh", .{stem}));
            @memcpy(trellis_host[trellis_offsets[expert]..][0..trellis.bytes.len], trellis.bytes);
            @memcpy(suh_host[expert * k * 2 ..][0 .. k * 2], suh.bytes);
            @memcpy(svh_host[expert * n * 2 ..][0 .. n * 2], svh.bytes);
        }
        trellis_dev = try L.alloc(try std.fmt.bufPrint(&name_buf, "{s}trellis", .{alloc_prefix}), trellis_host.len);
        try L.ops.upload(trellis_dev, trellis_host);
        suh_dev = try L.alloc(try std.fmt.bufPrint(&name_buf, "{s}suh", .{alloc_prefix}), suh_host.len);
        try L.ops.upload(suh_dev, suh_host);
        svh_dev = try L.alloc(try std.fmt.bufPrint(&name_buf, "{s}svh", .{alloc_prefix}), svh_host.len);
        try L.ops.upload(svh_dev, svh_host);
    }
    const ptr_host = try gpa.alloc(u64, e);
    defer gpa.free(ptr_host);
    const k2_host = try gpa.alloc(i32, e);
    defer gpa.free(k2_host);
    for (0..e) |expert| {
        ptr_host[expert] = trellis_dev + @as(u64, @intCast(trellis_offsets[expert]));
        k2_host[expert] = @intCast(bits[expert]);
    }
    const ptrs = try L.alloc(try std.fmt.bufPrint(&name_buf, "{s}trellis_ptrs", .{alloc_prefix}), e * @sizeOf(u64));
    try L.ops.upload(ptrs, std.mem.sliceAsBytes(ptr_host));
    const k2 = try L.alloc(try std.fmt.bufPrint(&name_buf, "{s}k2", .{alloc_prefix}), e * @sizeOf(i32));
    try L.ops.upload(k2, std.mem.sliceAsBytes(k2_host));
    return .{ .ptrs = ptrs, .k2 = k2, .suh = suh_dev, .svh = svh_dev };
}

fn expertStem(buffer: *[128]u8, prefix: []const u8, expert: usize, matrix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buffer, "{s}.mixer.experts.{d}.{s}", .{ prefix, expert, matrix });
}

test "EXL3 pack metadata accepts only the supported one-projection format" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"format\":\"tensorfold-nemotron-exl3-experts/1\",\"codebook\":\"mul1\",\"width\":1920,\"real_width\":1856,\"experts\":130,\"layers\":[0],\"mtp_layers\":[],\"manifest\":{}" ++ required_fields ++ "}", .{});
    defer parsed.deinit();
    const meta = try parseMeta(std.testing.allocator, parsed.value, 1856, &.{0});
    defer std.testing.allocator.free(meta.mtp_layers);
    try std.testing.expectEqual(@as(usize, 1920), meta.width);
    try std.testing.expectEqual(@as(u32, 5), try halfBits(2.5));
    try std.testing.expectError(error.BadPack, halfBits(2.25));
    const bad = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"format\":\"other\",\"codebook\":\"mul1\",\"width\":1920,\"real_width\":1856,\"experts\":130,\"layers\":[0],\"mtp_layers\":[],\"manifest\":{}" ++ required_fields ++ "}", .{});
    defer bad.deinit();
    try std.testing.expectError(error.BadPack, parseMeta(std.testing.allocator, bad.value, 1856, &.{0}));
}

test "EXL3 metadata checks real width, MoE layers and MTP layer indices" {
    const a = std.testing.allocator;
    const raw = "{\"format\":\"tensorfold-nemotron-exl3-experts/1\",\"codebook\":\"mul1\",\"width\":1920,\"real_width\":1856,\"experts\":130,\"layers\":[0,2],\"mtp_layers\":[1],\"manifest\":{}" ++ required_fields ++ "}";
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const meta = try parseMeta(a, parsed.value, 1856, &.{ 0, 2 });
    defer a.free(meta.mtp_layers);
    try std.testing.expectEqualSlices(usize, &.{1}, meta.mtp_layers);
    try std.testing.expectError(error.BadPack, parseMeta(a, parsed.value, 1857, &.{ 0, 2 }));
    try std.testing.expectError(error.BadPack, parseMeta(a, parsed.value, 1856, &.{0}));
    try std.testing.expectError(error.BadPack, parseMeta(a, parsed.value, 1856, &.{ 0, 1, 2 }));
    const bad_mtp = try std.json.parseFromSlice(std.json.Value, a, "{\"format\":\"tensorfold-nemotron-exl3-experts/1\",\"codebook\":\"mul1\",\"width\":1920,\"real_width\":1856,\"experts\":130,\"layers\":[0,2],\"mtp_layers\":[2],\"manifest\":{}" ++ required_fields ++ "}", .{});
    defer bad_mtp.deinit();
    try std.testing.expectError(error.BadPack, parseMeta(a, bad_mtp.value, 1856, &.{ 0, 2 }));
    const negative_layer = try std.json.parseFromSlice(std.json.Value, a, "{\"format\":\"tensorfold-nemotron-exl3-experts/1\",\"codebook\":\"mul1\",\"width\":1920,\"real_width\":1856,\"experts\":130,\"layers\":[-1.0],\"mtp_layers\":[],\"manifest\":{}" ++ required_fields ++ "}", .{});
    defer negative_layer.deinit();
    try std.testing.expectError(error.BadPack, parseMeta(a, negative_layer.value, 1856, &.{0}));
}

test "EXL3 projection stems use the requested backbone or MTP prefix" {
    var buffer: [128]u8 = undefined;
    try std.testing.expectEqualStrings("backbone.layers.17.mixer.experts.4.fc1", try expertStem(&buffer, "backbone.layers.17", 4, "fc1"));
    try std.testing.expectEqualStrings("mtp.layers.1.mixer.experts.4.fc2", try expertStem(&buffer, "mtp.layers.1", 4, "fc2"));
}

test "EXL3 projection refuses a trellis whose shape cannot cover its declared rate" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const header = "{\"backbone.layers.0.mixer.experts.0.fc1.trellis\":{\"dtype\":\"I16\",\"shape\":[1,1,7],\"data_offsets\":[0,14]}}";
    const file = try tmp.dir.createFile(io, "experts.safetensors", .{});
    defer file.close(io);
    var prefix: [8]u8 = undefined;
    std.mem.writeInt(u64, &prefix, header.len, .little);
    try file.writePositionalAll(io, &prefix, 0);
    try file.writePositionalAll(io, header, 8);
    try file.setLength(io, 8 + header.len + 14);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var ck: core.Checkpoint = .{ .gpa = a, .io = io };
    defer ck.close();
    try ck.add(dir, "experts.safetensors");
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"backbone.layers.0.mixer.experts.0.fc1\":4}", .{});
    defer parsed.deinit();
    const NoLoader = struct {
        ops: Ops = .{},
        src: Src = .{},
        const Src = struct {
            fn upload(_: Src, _: u64, _: []const u8) !void {
                return error.UnexpectedUpload;
            }
        };
        const Ops = struct {
            k: struct { discrete: bool = false } = .{},
            fn upload(_: Ops, _: u64, _: []const u8) !void {
                return error.UnexpectedUpload;
            }
        };
        fn alloc(_: @This(), _: []const u8, _: usize) !u64 {
            return error.UnexpectedAlloc; // the projection must refuse before it allocates
        }
    };
    const fake_loader: NoLoader = .{};
    try std.testing.expectError(error.BadPack, projection(fake_loader, a, &ck, parsed.value.object, "backbone.layers.0", "exl3.", "fc1", 16, 16, 1));
    try std.testing.expectError(error.BadPack, projection(fake_loader, a, &ck, parsed.value.object, "mtp.layers.1", "mtp.exl3.", "fc1", 16, 16, 1));
}

test "EXL3 projection is numerically identical on unified and discrete cards" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // halfBits doubles the manifest rate: 2 is k2 4, so each expert's trellis is [1,1,32] I16.
    const header =
        "{\"backbone.layers.0.mixer.experts.0.fc1.trellis\":{\"dtype\":\"I16\",\"shape\":[1,1,32],\"data_offsets\":[0,64]}," ++
        "\"backbone.layers.0.mixer.experts.0.fc1.suh\":{\"dtype\":\"F16\",\"shape\":[16],\"data_offsets\":[64,96]}," ++
        "\"backbone.layers.0.mixer.experts.0.fc1.svh\":{\"dtype\":\"F16\",\"shape\":[16],\"data_offsets\":[96,128]}," ++
        "\"backbone.layers.0.mixer.experts.1.fc1.trellis\":{\"dtype\":\"I16\",\"shape\":[1,1,32],\"data_offsets\":[128,192]}," ++
        "\"backbone.layers.0.mixer.experts.1.fc1.suh\":{\"dtype\":\"F16\",\"shape\":[16],\"data_offsets\":[192,224]}," ++
        "\"backbone.layers.0.mixer.experts.1.fc1.svh\":{\"dtype\":\"F16\",\"shape\":[16],\"data_offsets\":[224,256]}}";
    var image: std.ArrayList(u8) = .empty;
    defer image.deinit(a);
    try image.appendNTimes(a, 0, 8);
    try image.appendSlice(a, header);
    for (0..256) |i| try image.append(a, @intCast(i % 251));
    std.mem.writeInt(u64, image.items[0..8], header.len, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "experts.safetensors", .data = image.items });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var ck: core.Checkpoint = .{ .gpa = a, .io = io };
    defer ck.close();
    try ck.add(dir, "experts.safetensors");
    const manifest = try std.json.parseFromSlice(std.json.Value, a, "{\"backbone.layers.0.mixer.experts.0.fc1\":2,\"backbone.layers.0.mixer.experts.1.fc1\":2}", .{});
    defer manifest.deinit();

    const State = struct {
        gpa: std.mem.Allocator,
        bytes: []u8,
        next: u64 = 0,
        names: std.ArrayList([]const u8) = .empty,
        sizes: std.ArrayList(usize) = .empty,

        fn deinit(self: *@This()) void {
            for (self.names.items) |name| self.gpa.free(name);
            self.names.deinit(self.gpa);
            self.sizes.deinit(self.gpa);
        }
    };
    const Loader = struct {
        state: *State,
        ops: Ops,
        src: Src,

        const Ops = struct {
            k: struct { discrete: bool },
            state: *State,

            fn upload(self: @This(), offset: u64, data: []const u8) !void {
                const at: usize = @intCast(offset);
                @memcpy(self.state.bytes[at..][0..data.len], data);
            }
        };

        const Src = struct {
            state: *State,

            fn upload(self: @This(), offset: u64, data: []const u8) !void {
                const at: usize = @intCast(offset);
                @memcpy(self.state.bytes[at..][0..data.len], data);
            }
        };

        fn alloc(self: @This(), name: []const u8, size: usize) !u64 {
            const copy = try self.state.gpa.dupe(u8, name);
            try self.state.names.append(self.state.gpa, copy);
            try self.state.sizes.append(self.state.gpa, size);
            const at = self.state.next;
            self.state.next = std.math.add(u64, at, @intCast(size)) catch return error.OutOfMemory;
            return at;
        }
    };

    var unified_space: [1024]u8 = @splat(0);
    var discrete_space: [1024]u8 = @splat(0);
    var unified_state: State = .{ .gpa = a, .bytes = &unified_space };
    defer unified_state.deinit();
    var discrete_state: State = .{ .gpa = a, .bytes = &discrete_space };
    defer discrete_state.deinit();
    const unified_loader: Loader = .{
        .state = &unified_state,
        .ops = .{ .k = .{ .discrete = false }, .state = &unified_state },
        .src = .{ .state = &unified_state },
    };
    const discrete_loader: Loader = .{
        .state = &discrete_state,
        .ops = .{ .k = .{ .discrete = true }, .state = &discrete_state },
        .src = .{ .state = &discrete_state },
    };

    const on_unified = try projection(unified_loader, a, &ck, manifest.value.object, "backbone.layers.0", "exl3.", "fc1", 16, 16, 2);
    const on_discrete = try projection(discrete_loader, a, &ck, manifest.value.object, "backbone.layers.0", "exl3.", "fc1", 16, 16, 2);

    try std.testing.expectEqual(on_unified.ptrs, on_discrete.ptrs);
    try std.testing.expectEqual(on_unified.k2, on_discrete.k2);
    try std.testing.expectEqual(on_unified.suh, on_discrete.suh);
    try std.testing.expectEqual(on_unified.svh, on_discrete.svh);
    try std.testing.expectEqualSlices(u8, &unified_space, &discrete_space);
    try std.testing.expectEqualSlices(usize, unified_state.sizes.items, discrete_state.sizes.items);
    try std.testing.expectEqual(unified_state.names.items.len, discrete_state.names.items.len);
    for (unified_state.names.items, discrete_state.names.items) |u, d| try std.testing.expectEqualStrings(u, d);

    const ptrs_at: usize = @intCast(on_unified.ptrs);
    const k2_at: usize = @intCast(on_unified.k2);
    const ptr_bytes = unified_space[ptrs_at..][0 .. 2 * @sizeOf(u64)];
    const k2_bytes = unified_space[k2_at..][0 .. 2 * @sizeOf(i32)];
    try std.testing.expectEqualSlices(u8, ptr_bytes, discrete_space[ptrs_at..][0 .. 2 * @sizeOf(u64)]);
    try std.testing.expectEqualSlices(u8, k2_bytes, discrete_space[k2_at..][0 .. 2 * @sizeOf(i32)]);
    var ptrs: [2]u64 = undefined;
    @memcpy(std.mem.sliceAsBytes(&ptrs), ptr_bytes);
    const expected_ptrs = [_]u64{ 0, 64 };
    try std.testing.expectEqualSlices(u64, &expected_ptrs, &ptrs);
    var k2: [2]i32 = undefined;
    @memcpy(std.mem.sliceAsBytes(&k2), k2_bytes);
    const expected_k2 = [_]i32{ 4, 4 };
    try std.testing.expectEqualSlices(i32, &expected_k2, &k2);
}
