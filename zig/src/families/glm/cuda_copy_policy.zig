//! GLM's opt-in copy facts; acceptance estimates and cost allocation stay in the shared lane core.
const std = @import("std");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const fw = @import("cuda_forward.zig");

/// With DFlash2: a window's ms by rows on two GB10s (EXL3, TF_GLM_PROF: 86 to 107 ms at 5 to 8), shared as glm_cuda's.
pub const window_costs = costTable(fw.window_rows, 52.0, 6.8);
pub const shared_costs = costTable(engine.shared_rows, 76.0, 4.1);

/// 1-Spark K1 EVICT cost table (glm53-1spark.md: 94.0 ms base, 12.3 ms marginal row; tunable via TF_GLM_COST_BASE_MS / ROW_MS).
pub const window_costs_1spark = costTable(fw.window_rows, 94.0, 12.3);
pub const shared_costs_1spark = costTable(engine.shared_rows, 110.0, 9.5);

pub const RuntimeCosts = struct {
    window: [fw.window_rows]lanes.config.Cost = window_costs_1spark,
    shared: [engine.shared_rows]lanes.config.Cost = shared_costs_1spark,

    pub fn fill(self: *RuntimeCosts, base_ms: f64, row_ms: f64, shared_base_ms: f64, shared_row_ms: f64) void {
        for (&self.window, 0..) |*x, i| x.* = .{ .width = @intCast(i + 1), .ms = base_ms + row_ms * @as(f64, @floatFromInt(i)) };
        for (&self.shared, 0..) |*x, i| x.* = .{ .width = @intCast(i + 1), .ms = shared_base_ms + shared_row_ms * @as(f64, @floatFromInt(i)) };
    }

    pub fn fromEnv() RuntimeCosts {
        var out: RuntimeCosts = .{};
        const base = parseEnvF64("TF_GLM_COST_BASE_MS") orelse 94.0;
        const row = parseEnvF64("TF_GLM_COST_ROW_MS") orelse 12.3;
        const sbase = parseEnvF64("TF_GLM_COST_SHARED_BASE_MS") orelse (base + 16.0);
        const srow = parseEnvF64("TF_GLM_COST_SHARED_ROW_MS") orelse (row * 0.77);
        out.fill(base, row, sbase, srow);
        return out;
    }
};

fn parseEnvF64(name: [*:0]const u8) ?f64 {
    const raw = std.c.getenv(name) orelse return null;
    const v = std.fmt.parseFloat(f64, std.mem.span(raw)) catch return null;
    return if (v > 0 and std.math.isFinite(v)) v else null;
}

fn costTable(comptime n: usize, comptime one: f64, comptime row: f64) [n]lanes.config.Cost {
    var c: [n]lanes.config.Cost = undefined;
    for (&c, 0..) |*x, i| x.* = .{ .width = i + 1, .ms = one + row * @as(f64, @floatFromInt(i)) };
    return c;
}

test "RuntimeCosts: 1-Spark EVICT linear cost table matches base + row*(width-1)" {
    var rc: RuntimeCosts = .{};
    rc.fill(65.8, 11.1, 82.0, 8.5);
    try std.testing.expectEqual(@as(u32, 1), rc.window[0].width);
    try std.testing.expect(@abs(rc.window[0].ms - 65.8) < 1e-9);
    try std.testing.expectEqual(@as(u32, 4), rc.window[3].width);
    try std.testing.expect(@abs(rc.window[3].ms - (65.8 + 3.0 * 11.1)) < 1e-9);
}

/// The serving drafts switch wins; unset keeps the literal family facts, including their existing cost tables.
pub fn apply(base: lanes.Model, enabled: bool) lanes.Model {
    if (!enabled or !base.mtp) return base;
    var m = base;
    m.root_copies = true;
    m.context_copies = true;
    m.copy_match = 4;
    m.own_copy_rates = true;
    m.plain_guard = true;
    m.window_costs = &window_costs;
    m.shared_costs = &shared_costs;
    // Keep head confidence in the backend's probabilities so every copy still pays its target-window cost.
    m.draft_confidence = null;
    return m;
}

/// The same shared confidence prefix, encoded as zero tail probabilities for the ordinary cost allocator.
pub fn confidence(floor: ?f64, chances: []f64) void {
    if (floor == null) return;
    const kept = (lanes.mtp_policy.Controls{ .floor = floor }).prefix(chances);
    @memset(chances[kept..], 0);
}

/// Publish the explicit head prefix as the held count, so even a cheaper wider tile cannot cross the cap.
pub fn held(ptr: *anyopaque, s: *lanes.Stream, _: @import("std").mem.Allocator) !?lanes.stream.Held {
    const self: *@import("cuda_lanes.zig").Lanes = @ptrCast(@alignCast(ptr));
    if (self.mtp_confidence == null or !self.copy_confidence or self.x.e.drafter != null) return null;
    const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
    if (l.held_n > engine.max_drafts) return error.NoHeldDrafts;
    var chances: [engine.max_drafts]f64 = undefined;
    const out = chances[0..l.held_n];
    const b = self.backend();
    if (!try b.vtable.probabilities.?(ptr, s, out)) return error.NoDraftProbabilities;
    return .{ .count = @intCast((lanes.mtp_policy.Controls{ .floor = self.mtp_confidence }).prefix(out)) };
}
