//! EXL3 pack metadata, binding and summary: the fields an older pack lacks are refused before any upload.
const std = @import("std");
const core = @import("core");
const Config = @import("config.zig").Config;
const pack = @import("exl3_pack.zig");

const binding_zero = "0000000000000000000000000000000000000000000000000000000000000000";

fn metaText(a: std.mem.Allocator, extra: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{{\"format\":\"tensorfold-nemotron-exl3-experts/1\",\"codebook\":\"mul1\",\"width\":1920,\"real_width\":1856,\"experts\":130,\"layers\":[0],\"mtp_layers\":[],\"manifest\":{{}}{s}}}", .{extra});
}

fn parse(a: std.mem.Allocator, text: []const u8) !pack.Meta {
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
    return pack.parseMeta(a, root, 1856, &.{0});
}

test "EXL3 pack metadata: each new field missing or mistyped, files mismatch, binding mismatch" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const valid = ",\"binding\":{\"router_sha256\":\"" ++ binding_zero ++ "\"},\"shared\":[128,129],\"files\":[\"experts.safetensors\"]";
    const meta = try parse(a, try metaText(a, valid));
    try std.testing.expectEqual(@as(usize, 128), meta.shared[0]);
    try std.testing.expectEqual(@as(usize, 129), meta.shared[1]);
    try std.testing.expect(std.mem.allEqual(u8, &meta.binding, 0));
    try std.testing.expectEqual(@as(usize, 1), meta.files.items.len);

    const bad = [_][]const u8{
        ",\"shared\":[128,129],\"files\":[]",
        ",\"binding\":[],\"shared\":[128,129],\"files\":[]",
        ",\"binding\":{},\"shared\":[128,129],\"files\":[]",
        ",\"binding\":{\"router_sha256\":7},\"shared\":[128,129],\"files\":[]",
        ",\"binding\":{\"router_sha256\":\"abc\"},\"shared\":[128,129],\"files\":[]",
        ",\"binding\":{\"router_sha256\":\"" ++ binding_zero ++ "\"},\"files\":[]",
        ",\"binding\":{\"router_sha256\":\"" ++ binding_zero ++ "\"},\"shared\":[128],\"files\":[]",
        ",\"binding\":{\"router_sha256\":\"" ++ binding_zero ++ "\"},\"shared\":\"128\",\"files\":[]",
        ",\"binding\":{\"router_sha256\":\"" ++ binding_zero ++ "\"},\"shared\":[127,129],\"files\":[]",
        ",\"binding\":{\"router_sha256\":\"" ++ binding_zero ++ "\"},\"shared\":[128,129]",
        ",\"binding\":{\"router_sha256\":\"" ++ binding_zero ++ "\"},\"shared\":[128,129],\"files\":{}",
        ",\"binding\":{\"router_sha256\":\"" ++ binding_zero ++ "\"},\"shared\":[128,129],\"files\":[1]",
    };
    for (bad) |extra| try std.testing.expectError(error.BadPack, parse(a, try metaText(a, extra)));

    const other = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"weight_map\":{\"a\":\"other.safetensors\"}}", .{});
    try std.testing.expectError(error.BadPack, pack.checkFiles(a, meta.files, other.object.get("weight_map").?.object));
    const same = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"weight_map\":{\"b\":\"experts.safetensors\"}}", .{});
    try pack.checkFiles(a, meta.files, same.object.get("weight_map").?.object);
    const duplicate = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"weight_map\":{\"a\":\"experts.safetensors\"}}", .{});
    const doubled = try parse(a, try metaText(a, ",\"binding\":{\"router_sha256\":\"" ++ binding_zero ++ "\"},\"shared\":[128,129],\"files\":[\"experts.safetensors\",\"experts.safetensors\"]"));
    try std.testing.expectError(error.BadPack, pack.checkFiles(a, doubled.files, duplicate.object.get("weight_map").?.object));

    var wrong: [32]u8 = @splat(0);
    wrong[0] = 1;
    try std.testing.expectError(error.Exl3PackBinding, pack.requireBinding(meta.binding, wrong));
    try pack.requireBinding(meta.binding, meta.binding);
}

test "EXL3 pack summary text: widths, MTP loaded and not" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const fields = ",\"binding\":{\"router_sha256\":\"" ++ binding_zero ++ "\"},\"shared\":[128,129],\"files\":[\"experts.safetensors\"]";
    const text = try std.fmt.allocPrint(a, "{{\"format\":\"tensorfold-nemotron-exl3-experts/1\",\"codebook\":\"mul1\",\"width\":1920,\"real_width\":1856,\"experts\":130,\"layers\":[0],\"mtp_layers\":[1],\"manifest\":{{\"backbone.layers.0.mixer.experts.0.fc1\":4,\"backbone.layers.0.mixer.experts.0.fc2\":4,\"mtp.layers.1.mixer.experts.0.fc1\":2.5}}{s}}}", .{fields});
    try tmp.dir.writeFile(io, .{ .sub_path = "exl3_experts.json", .data = text });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);

    const without = try pack.summary(a, io, dir, 1856, &.{0}, false);
    try std.testing.expectEqual(@as(usize, 2), without.matrices);
    try std.testing.expectEqual(@as(usize, 0), without.mtp_matrices);
    try std.testing.expectEqual(@as(usize, 2), without.widths[8]);
    try std.testing.expectEqual(@as(usize, 0), without.widths[5]);
    try std.testing.expect(!without.mtp_experts);

    const with = try pack.summary(a, io, dir, 1856, &.{0}, true);
    try std.testing.expectEqual(@as(usize, 2), with.matrices);
    try std.testing.expectEqual(@as(usize, 1), with.mtp_matrices);
    try std.testing.expectEqual(@as(usize, 2), with.widths[8]);
    try std.testing.expectEqual(@as(usize, 0), with.widths[5]); // the backbone widths the build line's GiB describes
    try std.testing.expect(with.mtp_experts);
}

test "EXL3 router sha256 hashes two MoE gate tensors in layer order" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const header = "{\"backbone.layers.0.mixer.gate.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]},\"backbone.layers.2.mixer.gate.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[16,32]}}";
    var bytes: [8 + header.len + 32]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    for (0..32) |i| bytes[8 + header.len + i] = @truncate(i *% 7 + 3);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &bytes });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var ck: core.Checkpoint = .{ .gpa = a, .io = io };
    defer ck.close();
    try ck.add(dir, "model.safetensors");
    var c: Config = undefined;
    c.layers = 3;
    c.kinds[0] = .moe;
    c.kinds[1] = .attention;
    c.kinds[2] = .moe;
    c.experts = 2;
    c.hidden = 4;
    const TestSource = struct {
        reads: usize = 0,
        pub fn read(s: *@This(), out: []u8, from: []const u8) !void {
            s.reads += 1;
            @memcpy(out, from);
        }
    };
    var source: TestSource = .{};
    const got = try pack.routerSha256(&source, &ck, "", c);
    try std.testing.expectEqual(@as(usize, 2), source.reads);
    var want = std.crypto.hash.sha2.Sha256.init(.{});
    want.update(bytes[8 + header.len ..][0..16]);
    want.update(bytes[8 + header.len + 16 ..][0..16]);
    try std.testing.expectEqual(want.finalResult(), got);
}
