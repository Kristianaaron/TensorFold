const std = @import("std");
const native = @import("cuda_native.zig");
const core = @import("core");

test "Nemotron memory floor parses defaults, opt-out and decimal GiB values" {
    try std.testing.expectEqual(native.Floor{ .avail = 3 << 30, .free = 2 << 30 }, (try native.floorSetting(null)).?);
    try std.testing.expect((try native.floorSetting("0")) == null);
    try std.testing.expectEqual(native.Floor{ .avail = 3 << 30, .free = 2 << 30 }, (try native.floorSetting("3,2")).?);
    try std.testing.expectEqual(native.Floor{ .avail = (5 << 29), .free = 1 << 30 }, (try native.floorSetting("2.5,1")).?);
    for ([_][]const u8{ "3", "-1,2", "a,b", "1e2,2" }) |value|
        try std.testing.expectError(error.InvalidMemFloor, native.floorSetting(value));
}

test "Nemotron /proc memory parser needs both kB values" {
    const parsed = native.parseMemReading("MemTotal: 9000000 kB\nMemAvailable: 3145728 kB\nMemFree: 2097152 kB\n").?;
    try std.testing.expectEqual(@as(u64, 3145728 * 1024), parsed.avail);
    try std.testing.expectEqual(@as(u64, 2097152 * 1024), parsed.free);
    try std.testing.expect(native.parseMemReading("MemAvailable: 10 kB\n") == null);
    try std.testing.expect(native.parseMemReading("MemAvailable: 10\nMemFree: 8 kB\n") == null);
}

test "Nemotron EXL3 admission counts indexed tensor headers but excludes mul1 metadata" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "experts.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"experts-00001.safetensors\",\"b\":\"experts-00001.safetensors\",\"c.mul1\":\"experts-00001.safetensors\"}}" });
    try writeTensorFile(a, io, tmp.dir, "experts-00001.safetensors", "{\"a\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]},\"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[3,7]},\"c.mul1\":{\"dtype\":\"U8\",\"shape\":[5],\"data_offsets\":[7,12]}}", 12);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try std.testing.expectEqual(@as(u64, 7), try native.packBytes(a, io, dir));
}

test "Nemotron skipped backbone admission includes shared and switch experts" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeTensorFile(a, io, tmp.dir, "model.safetensors", "{\"layers.0.mixer.shared_experts.gate.weight\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\"layers.1.mixer.switch_mlp.gate.weight\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[2,5]},\"plain.weight\":{\"dtype\":\"U8\",\"shape\":[7],\"data_offsets\":[5,12]}}", 12);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try std.testing.expectEqual(@as(u64, 5), try native.skippedBytes(a, io, dir));
}

test "Nemotron admission is a no-op without an auto-detected expert pack" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeTensorFile(a, io, tmp.dir, "model.safetensors", "{\"plain.weight\":{\"dtype\":\"U8\",\"shape\":[7],\"data_offsets\":[0,7]}}", 7);
    try writeTensorFile(a, io, tmp.dir, "mtp-4bit.safetensors", "{\"layers.0.head.weight\":{\"dtype\":\"U8\",\"shape\":[5],\"data_offsets\":[0,5]}}", 5);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const expected = try core.checkpoint_weights.count(a, io, dir, false);
    try std.testing.expectEqual(expected, try native.weightBytesWith(a, io, dir, false, null));
    try std.testing.expectEqual(expected, try native.weightBytesWith(a, io, dir, false, "0"));
}

test "Nemotron admission adds EXL3 and MTP bytes and removes skipped tensors" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "experts");
    try writeTensorFile(a, io, tmp.dir, "model.safetensors", "{\"layers.0.mixer.shared_experts.gate.weight\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\"plain.weight\":{\"dtype\":\"U8\",\"shape\":[10],\"data_offsets\":[2,12]}}", 12);
    try writeTensorFile(a, io, tmp.dir, "mtp-4bit.safetensors", "{\"layers.0.head.weight\":{\"dtype\":\"U8\",\"shape\":[5],\"data_offsets\":[0,5]},\"layers.1.mixer.switch_mlp.gate.weight\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[5,9]}}", 9);
    var pack = try tmp.dir.openDir(io, "experts", .{ .iterate = true });
    defer pack.close(io);
    try pack.writeFile(io, .{ .sub_path = "exl3_experts.json", .data = "{\"mtp_layers\":[1]}" });
    try pack.writeFile(io, .{ .sub_path = "experts.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"experts-00001.safetensors\",\"b\":\"experts-00001.safetensors\",\"c.mul1\":\"experts-00001.safetensors\"}}" });
    try writeTensorFile(a, io, pack, "experts-00001.safetensors", "{\"a\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]},\"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[3,7]},\"c.mul1\":{\"dtype\":\"U8\",\"shape\":[5],\"data_offsets\":[7,12]}}", 12);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const pack_dir = try std.fs.path.join(a, &.{ dir, "experts" });
    defer a.free(pack_dir);
    try std.testing.expectEqual(@as(u64, 22), try native.weightBytesWith(a, io, dir, false, pack_dir));
}

test "Nemotron memory floor fails closed when /proc/meminfo is unreadable or low" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const Unreadable = struct {
        pub fn procText(_: std.mem.Allocator, _: std.Io, _: []const u8) ?[]u8 {
            return null;
        }
    };
    const Low = struct {
        pub fn procText(alloc: std.mem.Allocator, _: std.Io, _: []const u8) ?[]u8 {
            return alloc.dupe(u8, "MemAvailable: 1 kB\nMemFree: 1 kB\n") catch null;
        }
    };
    try std.testing.expectError(error.MemoryFloor, native.checkFloorFor(Unreadable, a, io, native.Floor{ .avail = 1, .free = 1 }));
    try std.testing.expectError(error.MemoryFloor, native.checkFloorFor(Low, a, io, native.Floor{ .avail = 1 << 30, .free = 1 << 30 }));
}

fn writeTensorFile(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, header: []const u8, payload_len: usize) !void {
    const bytes = try a.alloc(u8, 8 + header.len + payload_len);
    defer a.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    @memset(bytes[8 + header.len ..], 0);
    try dir.writeFile(io, .{ .sub_path = name, .data = bytes });
}
