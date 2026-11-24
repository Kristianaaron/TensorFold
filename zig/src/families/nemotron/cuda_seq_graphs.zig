//! Graphs a sequence other than the engine's own captures on its own buffers, once each, and replays after.

const std = @import("std");
const platform = @import("sys");
const cuda = @import("cuda");

pub const shared_max_parts = 16;
const shared_slots = 8;

pub const SharedPartKey = struct {
    seq: usize = 0,
    rows: usize = 0,
    sampled: bool = false,
    slot: u32 = 0,
    untaught: bool = false,
};

pub const SharedKey = struct {
    parts: [shared_max_parts]SharedPartKey = @splat(.{}),
    len: usize = 0,
    epoch: u32 = 0,
    generation: u64 = 0,

    pub fn eql(a: SharedKey, b: SharedKey) bool {
        if (a.len != b.len or a.epoch != b.epoch or a.generation != b.generation) return false;
        for (a.parts[0..a.len], b.parts[0..b.len]) |ap, bp| {
            if (ap.seq != bp.seq or ap.rows != bp.rows or ap.sampled != bp.sampled or ap.slot != bp.slot or ap.untaught != bp.untaught) return false;
        }
        return true;
    }
};

const SharedEntry = struct {
    key: SharedKey = .{},
    exec: ?cuda.graph.Exec = null,
    age: u64 = 0,
};

/// Eight shared-window graphs with least-recently-used eviction.
pub const SharedCache = struct {
    entries: [shared_slots]SharedEntry = @splat(.{}),
    clock: u64 = 0,

    const Self = @This();

    pub fn find(self: *Self, key: SharedKey) ?*cuda.graph.Exec {
        for (&self.entries) |*entry| {
            if (entry.exec == null or !entry.key.eql(key)) continue;
            self.clock +%= 1;
            entry.age = self.clock;
            if (entry.exec) |*exec| return exec;
        }
        return null;
    }

    pub fn insert(self: *Self, key: SharedKey, exec: cuda.graph.Exec) void {
        var target: ?*SharedEntry = null;
        for (&self.entries) |*entry| {
            if (entry.exec == null) {
                target = entry;
                break;
            }
            if (target == null or entry.age < target.?.age) target = entry;
        }
        const entry = target.?;
        if (entry.exec) |*old| old.deinit();
        self.clock +%= 1;
        entry.* = .{ .key = key, .exec = exec, .age = self.clock };
    }

    pub fn clear(self: *Self) void {
        for (&self.entries) |*entry| {
            if (entry.exec) |*exec| exec.deinit();
            entry.* = .{};
        }
        self.clock = 0;
    }
};

/// One sequence's captured graphs, by the step they run (a window's or a head level's id).
pub const Graphs = std.AutoHashMapUnmanaged(u32, cuda.graph.Exec);

pub fn free(gpa: std.mem.Allocator, m: *Graphs) void {
    var it = m.valueIterator();
    while (it.next()) |x| x.deinit();
    m.deinit(gpa);
    m.* = .{};
}

/// Captures and launches since load, for TF_GRAPH_LOG's line a request.
pub const Stats = struct {
    captures: u64 = 0,
    capture_ns: u64 = 0,
    replays: u64 = 0,
    shared_hits: u64 = 0,
    shared_captures: u64 = 0,
    eager: u64 = 0,

    pub fn since(now: Stats, then: Stats) Stats {
        return .{ .captures = now.captures - then.captures, .capture_ns = now.capture_ns - then.capture_ns, .replays = now.replays - then.replays, .shared_hits = now.shared_hits - then.shared_hits, .shared_captures = now.shared_captures - then.shared_captures, .eager = now.eager - then.eager };
    }
};

/// Whether TF_GRAPH_LOG=1 asks for a line a request: its captures, their time, its replays and eager windows.
pub fn logFromEnv() bool {
    const v = platform.c.getenv("TF_GRAPH_LOG") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}
