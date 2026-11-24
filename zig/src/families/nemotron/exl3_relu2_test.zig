const std = @import("std");
const engine = @import("cuda_engine.zig");
const state = @import("cuda_state.zig");
const Config = @import("config.zig").Config;

test "identity_control: detection decides the flag that turns EXL3 scratch on" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "experts", .default_dir);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var config: Config = std.mem.zeroes(Config);
    const absent = try engine.resolveExl3Pack(a, io, dir, null, null);
    const none = engine.packChoice(null, null, absent);
    config.exl3_pack = none.path != null; // what Engine.init sets from the resolution
    try std.testing.expect(!config.exl3_pack);
    try std.testing.expect(none.owned == null);
    try std.testing.expectEqual(@as(usize, 0), try state.exl3ScratchBytes(config));

    const metadata = try tmp.dir.createFile(io, "experts/exl3_experts.json", .{});
    metadata.close(io);
    const found = (try engine.resolveExl3Pack(a, io, dir, null, null)).?;
    defer a.free(found);
    const choice = engine.packChoice(null, null, found);
    config.exl3_pack = choice.path != null;
    try std.testing.expect(config.exl3_pack);
    try std.testing.expect(choice.owned != null); // the detected path is the engine's to free
}
