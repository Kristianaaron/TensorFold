//! Profile eager Nemotron shared rounds at one row per stream.
const std = @import("std");
const cuda = @import("cuda");
const nemotron = @import("nemotron");
const check = @import("../check.zig");

const reps = 5;
const marks_max = 1024;
const classes = @typeInfo(nemotron.Class).@"enum".field_names.len;
const Seq = nemotron.state.Seq;

const Saved = struct {
    state: cuda.DeviceBuffer,
    pos: usize,
    parity: usize,
    prev_keep: usize,
};

fn median(xs: []f64) f64 {
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    return if (xs.len % 2 == 1) xs[xs.len / 2] else (xs[xs.len / 2 - 1] + xs[xs.len / 2]) / 2;
}

/// MODEL at 32k context, drafts off, one 256-token prompt per sequence from IDS_FILE.
pub fn run(gpu: check.Gpu, model: []const u8, n_text: []const u8, ids_path: []const u8) !void {
    const n = try std.fmt.parseInt(usize, n_text, 10);
    if (n < 1 or n > 16) return error.BadStreamCount;
    const gpa = gpu.gpa;
    const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, ids_path, gpa, .limited(64 << 20));
    defer gpa.free(text);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, text, ", \n");
    while (it.next()) |token| try ids.append(gpa, try std.fmt.parseInt(u32, token, 10));
    if (ids.items.len < (n - 1) * 97 + 257) return error.PromptTooShort;

    const e = try nemotron.Engine.init(gpa, gpu.io, gpu.ctx, model, null, .{ .context = 32768, .mtp = false, .graphs = false, .sampling = null, .segments = 1 });
    defer e.deinit();
    var pages: ?*nemotron.pages.Pages = null;
    defer if (pages) |pool| pool.deinit();
    if (n > 1) {
        const per_seq = nemotron.pages.need(nemotron.pages.layout(e), 256, 1);
        pages = try nemotron.pages.Pages.init(gpa, e, n - 1, (n - 1) * per_seq);
    }

    var seqs: [16]*Seq = undefined;
    var owned: [16]bool = @splat(false);
    seqs[0] = &e.own;
    for (1..n) |i| {
        seqs[i] = try pages.?.open(256, 1, false);
        owned[i] = true;
    }
    defer for (1..n) |i| if (owned[i]) {
        if (pages) |pool| _ = pool.close(seqs[i]);
    };

    var saved: [16]?Saved = @splat(null);
    defer for (&saved) |*item| if (item.*) |*snapshot| snapshot.state.free();
    var token: [16]u32 = undefined;
    for (0..n) |i| {
        const start = i * 97;
        e.bind(seqs[i]);
        _ = try e.prefill(ids.items[start..][0..256], null, null);
        token[i] = ids.items[start + 256];
        if (i == 0) {
            saved[i] = .{ .state = try e.b.snapshot(e.ops()), .pos = e.pos, .parity = e.parity, .prev_keep = e.prev_keep };
            try e.stream.synchronize();
        }
    }

    var events: [marks_max + 1]cuda.Event = undefined;
    var made: usize = 0;
    defer for (events[0..made]) |*event| event.deinit();
    while (made < events.len) : (made += 1) events[made] = try cuda.Event.init(e.ctx.d, true);
    const mark_class = try gpa.alloc(nemotron.Class, marks_max);
    defer gpa.free(mark_class);
    var bare_times: [reps]f64 = undefined;
    for (&bare_times) |*elapsed| {
        if (pages) |pool| try preparePaged(e, pool, seqs[0..n], ids.items);
        try round(e, seqs[0..n], token[0..n], saved[0..n], null, events[0], events[1]);
        try events[1].synchronize();
        elapsed.* = try cuda.Event.elapsedMs(events[0], events[1]);
    }
    const bare = median(&bare_times);
    std.debug.print("SHARED N={d}: eager {d:.3} ms (median of 5)\n", .{ n, bare });

    var class_times: [classes][reps]f64 = undefined;
    var calls: [classes]usize = @splat(0);
    var totals: [reps]f64 = undefined;
    for (0..reps) |rep| {
        if (pages) |pool| try preparePaged(e, pool, seqs[0..n], ids.items);
        var marks: nemotron.Marks = .{ .ev = events[1..], .class = mark_class };
        try round(e, seqs[0..n], token[0..n], saved[0..n], &marks, events[0], events[0]);
        try events[marks.n].synchronize();
        var sums: [classes]f64 = @splat(0);
        for (0..marks.n) |index| {
            const class_index = @intFromEnum(mark_class[index]);
            sums[class_index] += try cuda.Event.elapsedMs(events[index], events[index + 1]);
            if (rep == 0) calls[class_index] += 1;
        }
        for (0..classes) |class_index| class_times[class_index][rep] = sums[class_index];
        totals[rep] = try cuda.Event.elapsedMs(events[0], events[marks.n]);
    }
    const marked_total = median(&totals);
    for (0..classes) |class_index| {
        if (calls[class_index] == 0) continue;
        const ms = median(&class_times[class_index]);
        const class: nemotron.Class = @enumFromInt(class_index);
        std.debug.print("  {s:13} {d:4} calls {d:8.3} ms {d:5.1}%\n", .{ @tagName(class), calls[class_index], ms, 100 * ms / marked_total });
    }
}

fn preparePaged(e: *nemotron.Engine, pages: *nemotron.pages.Pages, seqs: []*Seq, ids: []const u32) !void {
    e.bind(&e.own);
    e.invalidateSharedGraphs();
    for (seqs[1..]) |seq| _ = pages.close(seq);
    for (1..seqs.len) |index| {
        const prompt = ids[index * 97 ..][0..256];
        seqs[index] = try pages.open(prompt.len, 1, false);
        const arena = pages.arena orelse return error.MissingPageArena;
        const page_bytes = e.pageBytes();
        for (seqs[index].pages) |page| try e.ops().fill32(arena.ptr + @as(u64, page) * page_bytes, 0, page_bytes / 4);
        e.bind(seqs[index]);
        _ = try e.prefill(prompt, null, null);
    }
}

fn round(e: *nemotron.Engine, seqs: []*Seq, tokens: []const u32, saved: []const ?Saved, marks: ?*nemotron.Marks, start: cuda.Event, stop: cuda.Event) !void {
    var views: [16]nemotron.state.Buffers = undefined;
    var parts: [16]nemotron.Seg = undefined;
    for (seqs, 0..) |seq, index| {
        var snapshot: ?Saved = null;
        if (index == 0) snapshot = saved[index] orelse return error.MissingSnapshot;
        if (snapshot) |state| {
            seq.pos = state.pos;
            seq.parity = state.parity;
            seq.prev_keep = state.prev_keep;
        }
        e.bind(seq);
        if (snapshot) |state| try e.b.restore(e.ops(), state.state);
        const metadata = [_]u32{ @intCast(e.pos), @intCast(e.parity), @intCast(e.prev_keep), 0 };
        try e.ops().upload(e.b.ids, std.mem.sliceAsBytes(tokens[index .. index + 1]));
        try e.ops().upload(e.b.meta, std.mem.sliceAsBytes(&metadata));
        views[index] = e.b;
        parts[index] = .{ .b = &views[index], .row0 = index, .rows = 1, .sampled = false, .slot = seq.slot, .untaught = seq.untaught };
    }
    try e.stream.synchronize();
    try start.record(e.stream);
    var forward = e.forward(null);
    forward.marks = marks;
    try forward.windowSegs(parts[0..seqs.len]);
    if (marks == null) try stop.record(e.stream);
}
