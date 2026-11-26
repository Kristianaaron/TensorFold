//! Shared-window CUDA graphs against eager windows from identical fresh prefills.
const std = @import("std");
const cuda = @import("cuda");
const nemotron = @import("nemotron");
const check = @import("../check.zig");

const max_streams = nemotron.engine.max_streams;
const prompt_len = 256;

const Snapshot = struct {
    ids: [max_streams]u32 = @splat(0),
    logits: []u8,
    states: [max_streams][]u8 = undefined,
    state_count: usize = 0,

    const Self = @This();

    fn deinit(self: *Self, gpa: std.mem.Allocator) void {
        gpa.free(self.logits);
        for (self.states[0..self.state_count]) |state_bytes| gpa.free(state_bytes);
    }
};

fn readIds(gpu: check.Gpu, path: []const u8) ![]u32 {
    const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, gpu.gpa, .limited(64 << 20));
    defer gpu.gpa.free(text);
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(gpu.gpa);
    var tokens = std.mem.tokenizeAny(u8, text, ", \n");
    while (tokens.next()) |token| try ids.append(gpu.gpa, try std.fmt.parseInt(u32, token, 10));
    return ids.toOwnedSlice(gpu.gpa);
}

fn prepareLane(e: *nemotron.Engine, pages: *nemotron.pages.Pages, seq: **nemotron.state.Seq, prompt: []const u32, index: usize) !void {
    seq.* = try pages.open(prompt.len, 128, false);
    const arena = pages.arena orelse return error.MissingPageArena;
    const page_bytes = e.pageBytes();
    for (seq.*.pages) |page| try e.ops().fill32(arena.ptr + @as(u64, page) * page_bytes, 0, page_bytes / 4);
    e.bind(seq.*);
    const sampling: ?@import("lanes").Sampling = if (index % 2 == 0) null else .{ .seed = @intCast(index + 71), .temperature = 0.8, .top_k = 40, .top_p = 0.95 };
    try e.setSampling(sampling);
    _ = try e.prefill(prompt, null, null);
}

fn prepare(e: *nemotron.Engine, pages: *nemotron.pages.Pages, seqs: []*nemotron.state.Seq, n: usize, prompts: []const []const u32) !void {
    for (seqs[0..n], 0..) |*seq, index| try prepareLane(e, pages, seq, prompts[index], index);
}

fn readState(e: *nemotron.Engine, gpa: std.mem.Allocator, pool: *nemotron.pages.Pages, seq: *nemotron.state.Seq) ![]u8 {
    const state_sizes = e.b.state_bytes;
    const hidden_bytes = e.c.hidden * 2;
    const page_bytes = e.pageBytes();
    const arena = pool.arena orelse return error.MissingPageArena;
    const total = state_sizes[2] + state_sizes[3] + state_sizes[4] + state_sizes[5] + state_sizes[6] + hidden_bytes + seq.pages.len * page_bytes;
    const out = try gpa.alloc(u8, total);
    errdefer gpa.free(out);
    try e.stream.synchronize();
    var at: usize = 0;
    for ([_]usize{ 2, 3, 4, 5, 6, 9 }, [_]usize{ state_sizes[2], state_sizes[3], state_sizes[4], state_sizes[5], state_sizes[6], hidden_bytes }) |index, len| {
        const plane: cuda.DeviceBuffer = .{ .d = e.ctx.d, .ptr = seq.ptr[index], .len = len, .borrowed = true };
        try plane.download(0, out[at..][0..len]);
        at += len;
    }
    // the sequence's KV pages in seq.pages order (both arenas are zero-filled at open, prepareLane)
    for (seq.pages) |page| {
        const kv: cuda.DeviceBuffer = .{ .d = e.ctx.d, .ptr = arena.ptr + @as(u64, page) * page_bytes, .len = page_bytes, .borrowed = true };
        try kv.download(0, out[at..][0..page_bytes]);
        at += page_bytes;
    }
    return out;
}

fn logits(e: *nemotron.Engine, gpa: std.mem.Allocator, n: usize) ![]u8 {
    const size = n * e.c.vocab * 2;
    const out = try gpa.alloc(u8, size);
    errdefer gpa.free(out);
    try e.stream.synchronize();
    const borrowed: cuda.DeviceBuffer = .{ .d = e.ctx.d, .ptr = e.b.logits, .len = size, .borrowed = true };
    try borrowed.download(0, out);
    return out;
}

fn compareLogits(got: []const u8, want: []const u8, n: usize, vocab: usize, round: usize) !void {
    if (got.len != n * vocab * 2) return error.BadLogitsBytes;
    if (std.mem.eql(u8, got, want)) return;
    const offset = std.mem.indexOfDiff(u8, got, want).?;
    const row_bytes = vocab * 2;
    const stream = offset / row_bytes;
    const row = 0;
    std.debug.print("FAIL shared-graphs round={d} stream={d} row={d} logits_offset={d}\n", .{ round, stream, row, offset % row_bytes });
    return error.TestFailed;
}

fn runRound(e: *nemotron.Engine, pool: *nemotron.pages.Pages, seqs: []*nemotron.state.Seq, active: []const usize, tokens: []const u32) !Snapshot {
    var parts: [max_streams]nemotron.engine.Shared = undefined;
    for (active, 0..) |index, part| parts[part] = .{ .seq = seqs[index], .ids = tokens[index .. index + 1], .rows = 1 };
    try e.verifyShared(parts[0..active.len]);
    var snap: Snapshot = .{ .logits = try logits(e, e.gpa, active.len) };
    errdefer snap.deinit(e.gpa);
    for (active, 0..) |_, part| snap.ids[part] = (try e.sharedTokens(part, 1))[0];
    for (active, 0..) |index, part| {
        snap.states[part] = try readState(e, e.gpa, pool, seqs[index]);
        snap.state_count += 1;
    }
    for (active) |index| {
        e.bind(seqs[index]);
        try e.commit(1);
    }
    return snap;
}

fn compareSnapshots(got: *const Snapshot, want: *const Snapshot, active: []const usize, round: usize, vocab: usize) !void {
    for (0..active.len) |part| {
        if (got.ids[part] == want.ids[part]) continue;
        std.debug.print("FAIL shared-graphs round={d} stream={d} sampled={d} expected={d}\n", .{ round, active[part], got.ids[part], want.ids[part] });
        return error.TestFailed;
    }
    try compareLogits(got.logits, want.logits, active.len, vocab, round);
    for (0..active.len) |part| {
        if (std.mem.eql(u8, got.states[part], want.states[part])) continue;
        const offset = std.mem.indexOfDiff(u8, got.states[part], want.states[part]).?;
        std.debug.print("FAIL shared-graphs round={d} stream={d} state_offset={d}\n", .{ round, active[part], offset });
        return error.TestFailed;
    }
}

fn pairedRound(e: *nemotron.Engine, pool_eager: *nemotron.pages.Pages, pool_graph: *nemotron.pages.Pages, eager: []*nemotron.state.Seq, graph: []*nemotron.state.Seq, active: []const usize, tokens: *[max_streams]u32, graph_active: *bool, round: usize) !void {
    e.shared_graphs_enabled = false;
    var expected = try runRound(e, pool_eager, eager, active, tokens);
    defer expected.deinit(e.gpa);
    e.shared_graphs_enabled = graph_active.*;
    var got = try runRound(e, pool_graph, graph, active, tokens);
    defer got.deinit(e.gpa);
    try compareSnapshots(&got, &expected, active, round, e.c.vocab);
    graph_active.* = e.shared_graphs_enabled;
    for (active, 0..) |index, part| tokens[index] = expected.ids[part];
}

fn pairedRounds(e: *nemotron.Engine, pool_eager: *nemotron.pages.Pages, pool_graph: *nemotron.pages.Pages, eager: []*nemotron.state.Seq, graph: []*nemotron.state.Seq, active: []const usize, tokens: *[max_streams]u32, graph_active: *bool, rounds_count: usize, round: *usize) !void {
    for (0..rounds_count) |_| {
        try pairedRound(e, pool_eager, pool_graph, eager, graph, active, tokens, graph_active, round.*);
        round.* += 1;
    }
}

// `tf-cuda-test shared-graphs MODEL IDS_FILE` checks shared windows at 2, 4, 8 and 16 streams.
pub fn run(gpu: check.Gpu, model: []const u8, ids_path: []const u8) !void {
    const gpa = gpu.gpa;
    const ids = try readIds(gpu, ids_path);
    defer gpa.free(ids);
    const e = try nemotron.Engine.init(gpa, gpu.io, gpu.ctx, model, null, .{ .context = 16384, .mtp = false, .graphs = true, .sampling = null, .segments = 1 });
    defer e.deinit();
    for ([_]usize{ 2, 4, 8, 16 }) |n| {
        const lane_count: usize = @min(n + 1, max_streams); // @min narrows to u5 against the comptime 16
        if (ids.len < lane_count * prompt_len + lane_count) return error.PromptTooShort;
        const pages_needed = nemotron.pages.need(nemotron.pages.layout(e), prompt_len, 128);
        const pages_eager = try nemotron.pages.Pages.init(gpa, e, n + 1, (n + 1) * pages_needed + 2);
        defer pages_eager.deinit();
        const pages_graph = try nemotron.pages.Pages.init(gpa, e, n + 1, (n + 1) * pages_needed + 2);
        defer pages_graph.deinit();
        var eager: [max_streams + 1]*nemotron.state.Seq = undefined;
        var graph: [max_streams + 1]*nemotron.state.Seq = undefined;
        var prompts: [max_streams + 1][]const u32 = undefined;
        var tokens: [max_streams]u32 = undefined;
        for (0..lane_count) |index| {
            const prompt = ids[index * prompt_len ..][0..prompt_len];
            prompts[index] = prompt;
            tokens[index] = ids[lane_count * prompt_len + index];
        }
        e.invalidateSharedGraphs();
        try prepare(e, pages_eager, eager[0..n], n, prompts[0..n]);
        try prepare(e, pages_graph, graph[0..n], n, prompts[0..n]);
        if (n + 1 <= max_streams) {
            try prepareLane(e, pages_eager, &eager[n], prompts[n], n);
            try prepareLane(e, pages_graph, &graph[n], prompts[n], n);
        }
        const stats_before = e.stats;
        var graph_active = true;
        var round: usize = 0;
        var active: [max_streams]usize = undefined;
        for (0..n) |index| active[index] = index;
        try pairedRounds(e, pages_eager, pages_graph, eager[0..lane_count], graph[0..lane_count], active[0..n], &tokens, &graph_active, 8, &round);
        const after8 = e.stats.since(stats_before); // the 8 continuous rounds alone: 1 capture, then 7 hits
        try pairedRound(e, pages_eager, pages_graph, eager[0..lane_count], graph[0..lane_count], active[1..n], &tokens, &graph_active, round);
        round += 1;
        try pairedRound(e, pages_eager, pages_graph, eager[0..lane_count], graph[0..lane_count], active[0..n], &tokens, &graph_active, round);
        round += 1;
        if (n + 1 <= max_streams) {
            for (0..n + 1) |index| active[index] = index;
            try pairedRound(e, pages_eager, pages_graph, eager[0..lane_count], graph[0..lane_count], active[0 .. n + 1], &tokens, &graph_active, round);
            round += 1;
        }
        if (n == 16) {
            for (0..9) |dropped| {
                var count: usize = 0;
                for (0..n) |index| {
                    if (index == dropped) continue;
                    active[count] = index;
                    count += 1;
                }
                try pairedRound(e, pages_eager, pages_graph, eager[0..lane_count], graph[0..lane_count], active[0..count], &tokens, &graph_active, round);
                round += 1;
            }
            const capture_before = e.stats.shared_captures;
            var count: usize = 0;
            for (0..n) |index| {
                if (index == 0) continue;
                active[count] = index;
                count += 1;
            }
            try pairedRound(e, pages_eager, pages_graph, eager[0..lane_count], graph[0..lane_count], active[0..count], &tokens, &graph_active, round);
            round += 1;
            if (e.stats.shared_captures == capture_before) return error.NoSharedGraphEviction;
        }
        const delta = e.stats.since(stats_before);
        if (after8.shared_hits < 7) return error.NoSharedGraphReplay; // expected totals: N<16 hits 8 captures 3; N=16 hits 9 captures 11
        check.pass("shared-graphs N={d} rounds={d} hits={d} captures={d}", .{ n, round, delta.shared_hits, delta.shared_captures });

        // Verify batched H2D/D2H staging (TF_NEMOTRON_SHARED_STAGE) is byte-identical against unbatched rounds.
        e.invalidateSharedGraphs();
        const prev_stage = e.shared_stage_enabled;
        defer e.shared_stage_enabled = prev_stage;
        for (0..n) |index| active[index] = index;
        for (0..6) |s_round| {
            e.shared_graphs_enabled = false;
            e.shared_stage_enabled = false;
            var want_stage = try runRound(e, pages_eager, eager[0..lane_count], active[0..n], &tokens);
            defer want_stage.deinit(e.gpa);
            e.shared_graphs_enabled = true;
            e.shared_stage_enabled = true;
            var got_stage = try runRound(e, pages_graph, graph[0..lane_count], active[0..n], &tokens);
            defer got_stage.deinit(e.gpa);
            try compareSnapshots(&got_stage, &want_stage, active[0..n], round + s_round, e.c.vocab);
            for (active[0..n], 0..) |index, part| tokens[index] = want_stage.ids[part];
        }
        check.pass("shared-stage N={d} rounds=6", .{n});

        e.invalidateSharedGraphs();
        e.bind(&e.own);
        for (eager[0..lane_count]) |seq| _ = pages_eager.close(seq);
        for (graph[0..lane_count]) |seq| _ = pages_graph.close(seq);
    }
}
