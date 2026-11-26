//! The Nemotron CUDA engine's prompt pass: a prompt's chunks, serial or in staggered segments, and its first token.

const std = @import("std");
const engine = @import("cuda_engine.zig");
const Engine = engine.Engine;
const Cancel = engine.Cancel;
const Keep = engine.Keep;
const Mask = engine.Mask;
const Dump = @import("cuda_dump.zig").Dump;
const Head = @import("cuda_mtp.zig").Head;
const state = @import("cuda_state.zig");
const segs = @import("cuda_segments.zig");
const marks = @import("cuda_marks.zig");
const cuts = @import("cuda_prompt_cuts.zig");
const prompt_rows = @import("cuda_prompt_rows.zig");
const reuse = @import("cuda_reuse.zig");
const lesson_route = @import("living").lesson_route;
const heat = @import("heat");
const pin_sampled = engine.pin_sampled;
const pin_prompt = engine.pin_prompt;

/// decode.prefill: a fresh state, the prompt in passes of up to 4,096 rows or in segments (the head too); the token.
pub fn prefill(e: *Engine, prompt: []const u32, dump: ?*Dump, head: ?*Head) !u32 {
    return e.prefillWith(prompt, dump, head, null);
}

/// prefill, stopping with error.Cancelled at the next chunk boundary once `cancel` says so.
pub fn prefillWith(e: *Engine, prompt: []const u32, dump: ?*Dump, head: ?*Head, cancel: ?Cancel) !u32 {
    return e.prefillFrom(prompt, 0, dump, head, cancel, null);
}

/// prefill from `from` (0 resets; else a state restored at that row), in passes of up to 4,096 rows from there.
pub fn prefillFrom(e: *Engine, prompt: []const u32, from: usize, dump: ?*Dump, head: ?*Head, cancel: ?Cancel, keep: ?Keep) !u32 {
    if (prompt.len == 0) return error.EmptyPrompt;
    if (from >= prompt.len) return error.BadReuse;
    if (prompt.len + state.max_rows > e.cap()) return error.ContextFull;
    if (from == 0) {
        try e.reset();
        if (head) |h| try h.reset();
    } else if (e.pos != from) return error.BadReuse;
    const waited = e.heat_gate.waited_s;
    if (from == 0 and keep == null and e.vision == null and e.segments > 1 and dump == null and e.prompt_rows == null and e.taps == null and prompt.len > state.prefill_rows and e.decide == lesson_route.none and !Cancel.background(cancel)) {
        try segs.prefill(e, try e.segmentSet(), prompt, head, e.segments, cancel);
    } else {
        var cursor = Cursor.init(e, prompt, from, dump, cancel);
        while (!try cursor.step(e, head, cancel, keep)) {}
    }
    return finishPass(e, waited);
}

/// The prompt's next token at `position` drawn again under a grammar's bits (structured output's first token).
pub fn redrawFirst(e: *Engine, position: u64, mask: Mask) !u32 {
    const o = e.ops();
    try o.grammarMask(e.b.p_logits, e.c.vocab, mask.bits, mask.words, 1);
    try o.fill32(e.b.p_meta, @intCast(position - 1), 4); // the prompt's last row: the draw keys position meta + 1
    try e.forward(null).sample(e.b.p_logits, 1, e.b.p_meta, e.b.p_sampled, e.sampling != null, e.b.rule);
    const host = e.pinned.slice(u32)[pin_sampled..][0..1];
    try o.download(std.mem.sliceAsBytes(host), e.b.p_sampled);
    try e.stream.synchronize();
    return host[0];
}

/// Heat bands, if set, before the chunk; a cancel ends the wait. Unset bands return without reading a zone.
pub fn beforeChunk(e: *Engine, cancel: ?Cancel) !void {
    try e.heat_gate.beforePromptChunk(e.io, if (cancel) |c| .{ .ptr = c.ptr, .check = c.check } else null);
}

/// The final prompt sample and bookkeeping shared by whole and stepped calls.
pub fn finishPass(e: *Engine, waited_s: f64) !u32 {
    if (e.heat_gate.waited_s > waited_s) heat.note(e.heat_gate.waited_s - waited_s);
    const host = e.pinned.slice(u32)[pin_sampled..][0..1];
    try e.ops().download(std.mem.sliceAsBytes(host), e.b.p_sampled);
    try e.stream.synchronize();
    if (e.trace) e.traceLessons();
    return host[0];
}

/// Cursor shared by whole prompt passes and lane-host stepped fills.
pub const Cursor = struct {
    prompt: []const u32,
    from: usize,
    next: usize,
    waited_s: f64,
    background: bool,
    wide: bool,
    started: bool = false,
    forward: engine.Forward,

    pub fn init(e: *Engine, prompt: []const u32, from: usize, dump: ?*Dump, cancel: ?Cancel) Cursor {
        const shared = e.lessons();
        return .{
            .prompt = prompt,
            .from = from,
            .next = from,
            .waited_s = e.heat_gate.waited_s,
            .background = Cancel.background(cancel),
            .wide = dump == null and shared == null and e.decide == lesson_route.none,
            .forward = e.forward(dump),
        };
    }

    /// Run one engine cut and advance to its end; true means no prompt rows remain.
    pub fn step(cursor: *Cursor, e: *Engine, head: ?*Head, cancel: ?Cancel, keep: ?Keep) !bool {
        if (cursor.next >= cursor.prompt.len) return true;
        if (!cursor.started) {
            if (e.lessons()) |ad| try e.trainOps().latch(ad.score, ad.need, ad.latch, e.slot, false);
            cursor.started = true;
        }
        const s = cursor.next;
        if (cursor.background) try e.stream.synchronize();
        if (Cancel.now(cancel)) {
            if (cursor.background and s > cursor.from) if (keep) |k| k.call(k.ctx, @intCast(s));
            return error.Cancelled;
        }
        try e.beforeChunk(cancel);
        const step_rows: usize = if (cursor.wide and cursor.background) state.yield_rows else if (cursor.wide and inside(keep, s, s + state.pass_rows) < marks.max) state.pass_rows else state.prefill_rows;
        var end = cuts.end(s, cursor.prompt.len, step_rows, if (keep) |k| (if (k.cut) k.at else &.{}) else &.{});
        if (e.decide != lesson_route.none and e.decide >= s and e.decide + 1 < end) end = @intCast(e.decide + 1);
        const chunk = cursor.prompt[s..end];
        e.last_chunk = s;
        if (keep) |k| arm(e, k, s, end);
        defer e.armed.n = 0;
        cursor.forward.captures = e.armed.marks();
        cursor.forward.route = .{};
        cursor.forward.route.add(0, chunk.len, e.pos, e.decide, e.slot);
        try e.copied.synchronize();
        const host = e.promptHost(chunk.len);
        @memcpy(host, chunk);
        try e.ops().upload(e.b.p_ids, std.mem.sliceAsBytes(host));
        try e.copied.record(e.stream);
        try cursor.forward.chunk(@intCast(chunk.len), e.pos);
        if (e.lessons()) |ad| if (cursor.forward.route.decision(0) != null) try e.trainOps().latch(ad.score, ad.need, ad.latch, e.slot, true);
        e.pos += @intCast(chunk.len);
        const known = @min(chunk.len, cursor.prompt.len - 1 - s);
        if (e.prompt_rows) |p| try prompt_rows.run(e, p, cursor.prompt[s + 1 ..][0..known]);
        if (head) |h| if (known > 0) try h.absorb(e.b.p_hidden, cursor.prompt[s + 1 ..][0..known]);
        if (e.taps) |t| try t.call(t.ctx, e.b.p_hidden, s, chunk.len);
        try reuse.finish(.{ .e = e, .head = head });
        cursor.next = end;
        if (keep) |k| if (end <= std.math.maxInt(u32) and std.mem.indexOfScalar(u32, k.at, @intCast(end)) != null) k.call(k.ctx, @intCast(end));
        return cursor.next == cursor.prompt.len;
    }

    pub fn finish(cursor: *const Cursor, e: *Engine) !u32 {
        if (cursor.next != cursor.prompt.len) return error.PromptIncomplete;
        return finishPass(e, cursor.waited_s);
    }
};

/// The prompt's chunks one after another on the engine's stream, starting at `from`.
pub fn serialChunks(e: *Engine, prompt: []const u32, from: usize, dump: ?*Dump, head: ?*Head, cancel: ?Cancel, keep: ?Keep) !void {
    var cursor = Cursor.init(e, prompt, from, dump, cancel);
    while (!try cursor.step(e, head, cancel, keep)) {}
}

/// The keep marks strictly inside rows [s, end).
fn inside(keep: ?Keep, s: usize, end: usize) usize {
    const k = keep orelse return 0;
    var n: usize = 0;
    for (k.at) |m| n += @intFromBool(m > s and m < end);
    return n;
}

/// The keeps of rows strictly inside the chunk [s, end), made before it runs: the chunk writes their Mamba states.
fn arm(e: *Engine, k: Keep, s: usize, end: usize) void {
    e.armed.open = .{ s, end };
    defer e.armed.open = null;
    for (k.at) |m| if (m > s and m < end) k.call(k.ctx, m);
}

/// Whole chunks a prompt call runs as staggered segments from here on; their streams and scratch are made now.
pub fn setSegments(e: *Engine, n: usize) !void {
    if (n < 1 or n > segs.MAX) return error.BadSegments;
    e.segments = n;
    if (n > 1) _ = try e.segmentSet();
}

/// Pinned words for `n` prompt ids on their way up (free once `copied` has completed).
pub fn promptHost(e: *Engine, n: usize) []u32 {
    return e.pinned.slice(u32)[pin_prompt..][0..n];
}

/// The segments' streams and scratch for calls of e.segments, remade when a call needs more of them.
pub fn segmentSet(e: *Engine) !*segs.Segments {
    if (e.seg) |*s| {
        if (s.n >= e.segments) return s;
        try e.stream.synchronize();
        s.deinit();
        e.seg = null;
    }
    e.seg = try segs.Segments.init(e, e.segments);
    return &e.seg.?;
}
