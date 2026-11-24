//! The EXL3 routed experts: the f64 checks, row and chunk invariance, and the Python engine's recorded bytes.
const std = @import("std");
const check = @import("check.zig");
const quant_ref_tests = @import("quant_ref_tests.zig");
const cuda = @import("cuda");
const exl3fmt = @import("core").exl3_format;
const exl3 = cuda.exl3;
const exl3e = cuda.exl3_experts;
const exl3t = @import("exl3_tests.zig");
const ref = @import("exl3_experts_f64_tests.zig");
const Rig = quant_ref_tests.RigT;
const Run = exl3t.Run;
const relu_e = 9;
const relu_d = 512;
const relu_i = 256;
const relu_slots = 4;
const relu_rows = 600;

const ReluBuilt = struct {
    layer: exl3e.Layer,
    gate: [relu_e][]i16,
    down: [relu_e][]i16,
    suh_g: []u16,
    svh_g: []u16,
    suh_d: []u16,
    svh_d: []u16,
    x: []u16,
    pick: []i32,
    wts: []f32,
    dx: u64,
    dpick: u64,
    dwts: u64,
};

pub fn run(r: *Rig, state: *Run, dir: []const u8) !void {
    var exp = try exl3e.Experts.load(r.gpu.d);
    defer exp.unload();

    // every expert one width: 4, 5 and 6 bits (the mixed run folds into .6)
    ref.checks(r, &exp, state);
    {
        var ok = true;
        rowsInvariant(r, &exp) catch |e| {
            state.fail(e, "exl3.experts.rows");
            ok = false;
        };
        if (ok) check.pass("exl3.experts.rows", .{});
    }
    {
        var ok = true;
        ref.prompt(r, &exp) catch |e| {
            state.fail(e, "exl3.prompt.experts.f64");
            ok = false;
        };
        if (ok) check.pass("exl3.prompt.experts.f64", .{});
    }
    {
        var ok = true;
        chunks(r, &exp) catch |e| {
            state.fail(e, "exl3.prompt.experts.chunks");
            ok = false;
        };
        if (ok) check.pass("exl3.prompt.experts.chunks", .{});
    }
    {
        var ok = true;
        python(r, &exp, dir, state) catch |e| {
            state.fail(e, "exl3.experts.python");
            ok = false;
        };
        if (ok) check.pass("exl3.experts.python", .{});
    }
    {
        var ok = true;
        relu2Reference(r, &exp) catch |e| {
            state.fail(e, "exl3.experts.relu2.reference");
            ok = false;
        };
        if (ok) check.pass("exl3.experts.relu2.reference", .{});
    }
    {
        var ok = true;
        relu2RowsIndependent(r, &exp) catch |e| {
            state.fail(e, "exl3.experts.relu2.rows");
            ok = false;
        };
        if (ok) check.pass("exl3.experts.relu2.rows", .{});
    }
    {
        var ok = true;
        relu2SlabCut(r, &exp) catch |e| {
            state.fail(e, "exl3.experts.relu2.slab_cut");
            ok = false;
        };
        if (ok) check.pass("exl3.experts.relu2.slab_cut", .{});
    }
    {
        var ok = true;
        relu2UpAlias(r, &exp) catch |e| {
            state.fail(e, "exl3.experts.relu2.up_alias");
            ok = false;
        };
        if (ok) check.pass("exl3.experts.relu2.up_alias", .{});
    }
}

fn buildRelu(r: *Rig, rows_n: usize) !ReluBuilt {
    const bits: exl3fmt.Width = .{ .halves = 8 };
    var b: ReluBuilt = .{
        .layer = undefined,
        .gate = undefined,
        .down = undefined,
        .suh_g = try r.a.alloc(u16, relu_e * relu_d),
        .svh_g = try r.a.alloc(u16, relu_e * relu_i),
        .suh_d = try r.a.alloc(u16, relu_e * relu_i),
        .svh_d = try r.a.alloc(u16, relu_e * relu_d),
        .x = try r.bfs(rows_n * relu_d, 1),
        .pick = try r.a.alloc(i32, rows_n * relu_slots),
        .wts = try r.a.alloc(f32, rows_n * relu_slots),
        .dx = 0,
        .dpick = 0,
        .dwts = 0,
    };
    var gate_p: [relu_e]u64 = undefined;
    var down_p: [relu_e]u64 = undefined;
    const gate_k2: [relu_e]i32 = @splat(8);
    const down_k2: [relu_e]i32 = @splat(8);
    const scale_in = 1.0 / @sqrt(@as(f32, @floatFromInt(relu_d)));
    const scale_mid = 1.0 / @sqrt(@as(f32, @floatFromInt(relu_i)));
    for (0..relu_e) |ex| {
        b.gate[ex] = try randReluWords(r, (relu_d / 16) * (relu_i / 16) * bits.tileWords());
        b.down[ex] = try randReluWords(r, (relu_i / 16) * (relu_d / 16) * bits.tileWords());
        gate_p[ex] = try r.dev(std.mem.sliceAsBytes(b.gate[ex]));
        down_p[ex] = try r.dev(std.mem.sliceAsBytes(b.down[ex]));
        for (0..relu_d) |d| {
            b.suh_g[ex * relu_d + d] = @bitCast(@as(f16, @floatCast(scale_in)));
            b.svh_d[ex * relu_d + d] = @bitCast(@as(f16, 0.25));
        }
        for (0..relu_i) |i| {
            b.svh_g[ex * relu_i + i] = @bitCast(@as(f16, 1));
            b.suh_d[ex * relu_i + i] = @bitCast(@as(f16, @floatCast(scale_mid)));
        }
    }
    for (0..rows_n) |row| {
        var idx: [relu_e]i32 = undefined;
        for (&idx, 0..) |*v, i| v.* = @intCast(i);
        for (0..relu_slots) |slot| {
            const chosen = r.rng.uintLessThan(usize, relu_e - slot);
            b.pick[row * relu_slots + slot] = idx[chosen];
            idx[chosen] = idx[relu_e - slot - 1];
            b.wts[row * relu_slots + slot] = 0.1 + 0.9 * r.rng.float(f32);
        }
    }
    b.layer = .{
        .gate = try r.dev(std.mem.sliceAsBytes(gate_p[0..])),
        .up = try r.dev(std.mem.sliceAsBytes(gate_p[0..])),
        .down = try r.dev(std.mem.sliceAsBytes(down_p[0..])),
        .gate_k2 = try r.dev(std.mem.sliceAsBytes(gate_k2[0..])),
        .up_k2 = try r.dev(std.mem.sliceAsBytes(down_k2[0..])),
        .down_k2 = try r.dev(std.mem.sliceAsBytes(down_k2[0..])),
        .suh_g = try r.dev(std.mem.sliceAsBytes(b.suh_g)),
        .suh_u = 0,
        .svh_g = try r.dev(std.mem.sliceAsBytes(b.svh_g)),
        .svh_u = 0,
        .suh_d = try r.dev(std.mem.sliceAsBytes(b.suh_d)),
        .svh_d = try r.dev(std.mem.sliceAsBytes(b.svh_d)),
        .experts = relu_e,
        .dims = relu_d,
        .width = relu_i,
        .codebook = .mul1,
        .limit = 0,
        .act_mode = 3,
    };
    b.dx = try r.dev(std.mem.sliceAsBytes(b.x));
    b.dpick = try r.dev(std.mem.sliceAsBytes(b.pick));
    b.dwts = try r.dev(std.mem.sliceAsBytes(b.wts));
    return b;
}

fn randReluWords(r: *Rig, count: usize) ![]i16 {
    const data = try r.a.alloc(i16, count);
    for (data) |*word| word.* = r.rng.int(i16);
    return data;
}

fn relu2Reference(r: *Rig, exp: *const exl3e.Experts) !void {
    const b = try buildRelu(r, 16);
    const want = try relu2Want(r, &b, 16);
    for ([_]usize{ 1, 2, 16 }) |row_count| {
        const scratch_bytes = try exl3e.scratchBytes(b.layer, row_count, relu_slots);
        const scratch_mem = try r.zeros(scratch_bytes);
        const sc = try exl3e.scratch(scratch_mem, b.layer, row_count, relu_slots);
        const out = try r.zeros(row_count * relu_d * 4);
        try exp.run(r.s, b.layer, b.dx, relu_d, .bf16, b.dpick, b.dwts, row_count, out, sc);
        try relu2Close(r, out, row_count, want);
    }
}

fn relu2RowsIndependent(r: *Rig, exp: *const exl3e.Experts) !void {
    const b = try buildRelu(r, 16);
    const solo_bytes = try exl3e.scratchBytes(b.layer, 1, relu_slots);
    const solo_sc = try exl3e.scratch(try r.zeros(solo_bytes), b.layer, 1, relu_slots);
    const solo_out = try r.zeros(relu_d * 4);
    try exp.run(r.s, b.layer, b.dx, relu_d, .bf16, b.dpick, b.dwts, 1, solo_out, solo_sc);
    const window_bytes = try exl3e.scratchBytes(b.layer, 16, relu_slots);
    const window_sc = try exl3e.scratch(try r.zeros(window_bytes), b.layer, 16, relu_slots);
    const window_out = try r.zeros(16 * relu_d * 4);
    try exp.run(r.s, b.layer, b.dx, relu_d, .bf16, b.dpick, b.dwts, 16, window_out, window_sc);
    try check.sameBytes("exl3.experts.relu2.rows", try r.back(window_out, relu_d * 4), try r.back(solo_out, relu_d * 4));
}

fn relu2SlabCut(r: *Rig, exp: *const exl3e.Experts) !void {
    const b = try buildRelu(r, relu_rows);
    const standard = try runReluSlotsCuts(r, exp, &b, 512);
    const alternate = try runReluSlotsCuts(r, exp, &b, 256);
    try check.sameBytes("exl3.experts.relu2.slab_cut", standard, alternate);
}

fn runReluSlotsCuts(r: *Rig, exp: *const exl3e.Experts, b: *const ReluBuilt, cut: usize) ![]u8 {
    const out = try r.zeros(relu_rows * relu_slots * relu_d * 4);
    var row0: usize = 0;
    while (row0 < relu_rows) {
        const row_n = if (row0 == 0) @as(usize, 1) else @min(cut, relu_rows - row0);
        const part = @import("nemotron").state.slab(row0, row_n, relu_slots, relu_d);
        const scratch_mem = try r.zeros(try exl3e.scratchBytes(b.layer, row_n, relu_slots));
        var sc = try exl3e.scratch(scratch_mem, b.layer, row_n, relu_slots);
        sc.y = out + part.y;
        try exp.runSlots(r.s, b.layer, b.dx + part.x, relu_d, .bf16, b.dpick + part.picks, part.rows, sc);
        row0 += part.rows;
    }
    return r.back(out, relu_rows * relu_slots * relu_d * 4);
}

fn relu2UpAlias(r: *Rig, exp: *const exl3e.Experts) !void {
    const b = try buildRelu(r, 16);
    var alternate = b.layer;
    alternate.up = b.layer.down;
    const base_scratch = try exl3e.scratch(try r.zeros(try exl3e.scratchBytes(b.layer, 16, relu_slots)), b.layer, 16, relu_slots);
    const alt_scratch = try exl3e.scratch(try r.zeros(try exl3e.scratchBytes(alternate, 16, relu_slots)), alternate, 16, relu_slots);
    const base_out = try r.zeros(16 * relu_d * 4);
    const alt_out = try r.zeros(16 * relu_d * 4);
    try exp.run(r.s, b.layer, b.dx, relu_d, .bf16, b.dpick, b.dwts, 16, base_out, base_scratch);
    try exp.run(r.s, alternate, b.dx, relu_d, .bf16, b.dpick, b.dwts, 16, alt_out, alt_scratch);
    try check.sameBytes("exl3.experts.relu2.up_alias", try r.back(base_out, 16 * relu_d * 4), try r.back(alt_out, 16 * relu_d * 4));
}

fn relu2Close(r: *Rig, out: u64, rows_n: usize, want: []const f64) !void {
    const got = try r.back(out, rows_n * relu_d * 4);
    var max_error: f64 = 0;
    var max_reference: f64 = 0;
    for (0..rows_n * relu_d) |i| {
        const value: f64 = @floatCast(std.mem.bytesToValue(f32, got[4 * i ..][0..4]));
        max_error = @max(max_error, @abs(value - want[i]));
        max_reference = @max(max_reference, @abs(want[i]));
    }
    if (max_error / max_reference >= 1e-2) return error.TestFailed;
}

fn relu2Want(r: *Rig, b: *const ReluBuilt, rows_n: usize) ![]f64 {
    const pairs = rows_n * relu_slots;
    const xrot = try r.a.alloc(f64, pairs * relu_d);
    for (0..pairs) |pair| for (0..relu_d) |d| {
        const input: f32 = @bitCast(@as(u32, b.x[(pair / relu_slots) * relu_d + d]) << 16);
        const expert: usize = @intCast(b.pick[pair]);
        xrot[pair * relu_d + d] = @as(f64, @floatCast(input)) * ref.f16v(b.suh_g[expert * relu_d + d]);
    };
    exl3fmt.rotate(xrot, pairs, relu_d, 1);
    const first = try r.a.alloc(f64, relu_i * pairs);
    @memset(first, 0);
    const weight = try r.a.alloc(f16, relu_d * relu_i);
    for (0..relu_e) |expert| {
        exl3fmt.unpack(.{ .halves = 8 }, .mul1, b.gate[expert], relu_d / 16, relu_i / 16, weight);
        for (0..pairs) |pair| {
            if (b.pick[pair] != @as(i32, @intCast(expert))) continue;
            for (0..relu_d) |ki| for (0..relu_i) |i| {
                first[i * pairs + pair] += xrot[pair * relu_d + ki] * @as(f64, @floatCast(weight[ki * relu_i + i]));
            };
        }
    }
    exl3fmt.rotate(first, relu_i, pairs, 0);
    const down_in = try r.a.alloc(f64, pairs * relu_i);
    for (0..pairs) |pair| for (0..relu_i) |i| {
        const expert: usize = @intCast(b.pick[pair]);
        const h = first[i * pairs + pair] * ref.f16v(b.svh_g[expert * relu_i + i]);
        const relu = @max(h, 0);
        down_in[pair * relu_i + i] = relu * relu * ref.f16v(b.suh_d[expert * relu_i + i]);
    };
    exl3fmt.rotate(down_in, pairs, relu_i, 1);
    const down = try r.a.alloc(f64, relu_d * pairs);
    @memset(down, 0);
    for (0..relu_e) |expert| {
        exl3fmt.unpack(.{ .halves = 8 }, .mul1, b.down[expert], relu_i / 16, relu_d / 16, weight);
        for (0..pairs) |pair| {
            if (b.pick[pair] != @as(i32, @intCast(expert))) continue;
            for (0..relu_i) |ki| for (0..relu_d) |d| {
                down[d * pairs + pair] += down_in[pair * relu_i + ki] * @as(f64, @floatCast(weight[ki * relu_d + d]));
            };
        }
    }
    exl3fmt.rotate(down, relu_d, pairs, 0);
    const want = try r.a.alloc(f64, rows_n * relu_d);
    for (0..rows_n) |row| for (0..relu_d) |d| {
        var sum: f64 = 0;
        for (0..relu_slots) |slot| {
            const pair = row * relu_slots + slot;
            const expert: usize = @intCast(b.pick[pair]);
            sum += @as(f64, @floatCast(b.wts[pair])) * down[d * pairs + pair] * ref.f16v(b.svh_d[expert * relu_d + d]);
        }
        want[row * relu_d + d] = sum;
    };
    return want;
}

/// A row's output bytes are its own: solo, with 3 rows, in 64-row batches, shared or not.
fn rowsInvariant(r: *Rig, exp: *const exl3e.Experts) !void {
    var bits: [ref.E]u32 = .{ 6, 4, 5, 6, 4, 5, 6, 4, 5 };
    const b = try ref.buildLayer(r, &bits);
    const solo = try r.back(try ref.runRows(r, exp, &b, 1), ref.D * 4);
    // 3 rows: two more rows on the same picks as row 0
    const p3 = try r.a.alloc(i32, 3 * ref.SLOTS);
    @memcpy(p3[0 .. 2 * ref.SLOTS], b.pick[0 .. 2 * ref.SLOTS]);
    @memcpy(p3[2 * ref.SLOTS ..], b.pick[0..ref.SLOTS]);
    const w3 = try r.a.alloc(f32, 3 * ref.SLOTS);
    @memcpy(w3, b.wts[0 .. 3 * ref.SLOTS]);
    const got3 = try r.back((try ref.runSlice(r, exp, b.layer, b.dx, try r.dev(std.mem.sliceAsBytes(p3)), try r.dev(std.mem.sliceAsBytes(w3)), 3)).out, ref.D * 4);
    try check.sameBytes("exl3.experts.rows 3 rows", got3, solo);
    // 64 rows: the others share row 0's experts (the same picks), or run their own
    const p64 = try r.a.alloc(i32, 64 * ref.SLOTS);
    const w64 = try r.a.alloc(f32, 64 * ref.SLOTS);
    @memcpy(p64[0..ref.SLOTS], b.pick[0..ref.SLOTS]);
    @memcpy(w64[0..ref.SLOTS], b.wts[0..ref.SLOTS]);
    for (1..64) |row| {
        @memcpy(p64[row * ref.SLOTS ..][0..ref.SLOTS], b.pick[0..ref.SLOTS]);
        @memcpy(w64[row * ref.SLOTS ..][0..ref.SLOTS], b.wts[0..ref.SLOTS]);
    }
    const shared = try r.back((try ref.runSlice(r, exp, b.layer, b.dx, try r.dev(std.mem.sliceAsBytes(p64)), try r.dev(std.mem.sliceAsBytes(w64)), 64)).out, ref.D * 4);
    try check.sameBytes("exl3.experts.rows 64 rows shared", shared[0 .. ref.D * 4], solo);
    const own = try r.back((try ref.runSlice(r, exp, b.layer, b.dx, b.dpick, b.dwts, 64)).out, ref.D * 4);
    try check.sameBytes("exl3.experts.rows 64 rows own", own[0 .. ref.D * 4], solo);
    // and a 64-row batch whose other rows interleave with row 0's experts in both orders
    const p64b = try r.a.alloc(i32, 64 * ref.SLOTS);
    const w64b = try r.a.alloc(f32, 64 * ref.SLOTS);
    @memcpy(p64b[0..ref.SLOTS], b.pick[0..ref.SLOTS]);
    @memcpy(w64b[0..ref.SLOTS], b.wts[0..ref.SLOTS]);
    for (1..64) |row| {
        const src = if (row % 2 == 0) @as(usize, 0) else row % ref.SLOTS;
        @memcpy(p64b[row * ref.SLOTS ..][0..ref.SLOTS], b.pick[src * ref.SLOTS ..][0..ref.SLOTS]);
        @memcpy(w64b[row * ref.SLOTS ..][0..ref.SLOTS], b.wts[src * ref.SLOTS ..][0..ref.SLOTS]);
    }
    const mixed = try r.back((try ref.runSlice(r, exp, b.layer, b.dx, try r.dev(std.mem.sliceAsBytes(p64b)), try r.dev(std.mem.sliceAsBytes(w64b)), 64)).out, ref.D * 4);
    try check.sameBytes("exl3.experts.rows 64 rows mixed", mixed[0 .. ref.D * 4], solo);
}

/// The same 300 rows as one call, split at 128 and at 37: a row's bytes never move.
fn chunks(r: *Rig, exp: *const exl3e.Experts) !void {
    var bits: [ref.E]u32 = .{ 4, 5, 6, 4, 5, 6, 4, 5, 6 };
    const b = try ref.buildLayer(r, &bits);
    const whole = try r.back(try ref.runRows(r, exp, &b, 300), 300 * ref.D * 4);
    var at: usize = 0;
    while (at < 300) : (at += 128) {
        const n: usize = @min(300 - at, 128);
        const res = try ref.runSlice(r, exp, b.layer, b.dx + @as(u64, at) * ref.D * 2, b.dpick + @as(u64, at) * ref.SLOTS * 4, b.dwts + @as(u64, at) * ref.SLOTS * 4, n);
        const got = try r.back(res.out, n * ref.D * 4);
        try check.sameBytes("exl3.prompt.experts.chunks 128", got, whole[at * ref.D * 4 ..][0 .. n * ref.D * 4]);
    }
    at = 0;
    while (at < 300) : (at += 37) {
        const n: usize = @min(300 - at, 37);
        const res = try ref.runSlice(r, exp, b.layer, b.dx + @as(u64, at) * ref.D * 2, b.dpick + @as(u64, at) * ref.SLOTS * 4, b.dwts + @as(u64, at) * ref.SLOTS * 4, n);
        const got = try r.back(res.out, n * ref.D * 4);
        try check.sameBytes("exl3.prompt.experts.chunks 37", got, whole[at * ref.D * 4 ..][0 .. n * ref.D * 4]);
    }
}

/// The Python engine's recorded y and out, bit for bit (exl3_oracle_experts.py's manifest and raw files).
fn python(r: *Rig, exp: *const exl3e.Experts, dir: []const u8, state: *Run) !void {
    if (std.mem.eql(u8, dir, "none")) {
        std.debug.print("SKIP exl3.experts.python\n", .{});
        return;
    }
    const manifest_path = try std.fs.path.join(r.a, &.{ dir, "manifest.json" });
    const text = std.Io.Dir.cwd().readFileAlloc(r.gpu.io, manifest_path, r.a, .limited(1 << 24)) catch |e| {
        std.debug.print("FAIL exl3.experts.python: {t}\n", .{e});
        state.failed = true;
        return;
    };
    var parsed = try std.json.parseFromSlice(std.json.Value, r.a, text, .{});
    const o = parsed.value.object.get("experts").?.object;
    const e_count: usize = @intCast(o.get("count").?.integer);
    const dims: usize = @intCast(o.get("dims").?.integer);
    const width: usize = @intCast(o.get("width").?.integer);
    const slots: usize = @intCast(o.get("slots").?.integer);
    const cb: exl3.Codebook = if (std.mem.eql(u8, o.get("codebook").?.string, "mcg"))
        .mcg
    else if (std.mem.eql(u8, o.get("codebook").?.string, "inst3"))
        .inst3
    else
        .mul1;
    const trellis = o.get("trellis").?.object;
    var gate_p = try r.a.alloc(u64, e_count);
    var up_p = try r.a.alloc(u64, e_count);
    var down_p = try r.a.alloc(u64, e_count);
    var gk2 = try r.a.alloc(i32, e_count);
    var uk2 = try r.a.alloc(i32, e_count);
    var dk2 = try r.a.alloc(i32, e_count);
    for (o.get("gate_k2").?.array.items, 0..) |v, i| gk2[i] = @intCast(v.integer);
    for (o.get("up_k2").?.array.items, 0..) |v, i| uk2[i] = @intCast(v.integer);
    for (o.get("down_k2").?.array.items, 0..) |v, i| dk2[i] = @intCast(v.integer);
    for (0..e_count) |i| {
        gate_p[i] = try r.dev(try readFile(r, dir, trellis.get("gate").?.array.items[i].string));
        up_p[i] = try r.dev(try readFile(r, dir, trellis.get("up").?.array.items[i].string));
        down_p[i] = try r.dev(try readFile(r, dir, trellis.get("down").?.array.items[i].string));
    }
    const layer: exl3e.Layer = .{
        .gate = try r.dev(std.mem.sliceAsBytes(gate_p)),
        .up = try r.dev(std.mem.sliceAsBytes(up_p)),
        .down = try r.dev(std.mem.sliceAsBytes(down_p)),
        .gate_k2 = try r.dev(std.mem.sliceAsBytes(gk2)),
        .up_k2 = try r.dev(std.mem.sliceAsBytes(uk2)),
        .down_k2 = try r.dev(std.mem.sliceAsBytes(dk2)),
        .suh_g = try r.dev(try readFile(r, dir, o.get("suh_g").?.string)),
        .suh_u = try r.dev(try readFile(r, dir, o.get("suh_u").?.string)),
        .svh_g = try r.dev(try readFile(r, dir, o.get("svh_g").?.string)),
        .svh_u = try r.dev(try readFile(r, dir, o.get("svh_u").?.string)),
        .suh_d = try r.dev(try readFile(r, dir, o.get("suh_d").?.string)),
        .svh_d = try r.dev(try readFile(r, dir, o.get("svh_d").?.string)),
        .experts = e_count,
        .dims = dims,
        .width = width,
        .codebook = cb,
        .limit = @floatCast(o.get("limit").?.float),
        .act_mode = @intCast(o.get("act_mode").?.integer),
    };
    const xmap = o.get("x").?.object;
    const pickmap = o.get("pick").?.object;
    const wtsmap = o.get("wts").?.object;
    const ymap = o.get("y").?.object;
    const outmap = o.get("out").?.object;
    for (o.get("rows").?.array.items) |rv| {
        const m: usize = @intCast(rv.integer);
        const key = try std.fmt.allocPrint(r.a, "{d}", .{m});
        const dx = try r.dev(try readFile(r, dir, xmap.get(key).?.string));
        const dpick = try r.dev(try readFile(r, dir, pickmap.get(key).?.string));
        const dwts = try r.dev(try readFile(r, dir, wtsmap.get(key).?.string));
        const sb = try r.zeros(try exl3e.scratchBytes(layer, m, slots));
        const sc = try exl3e.scratch(sb, layer, m, slots);
        const out = try r.zeros(m * dims * 4);
        try exp.run(r.s, layer, dx, dims, .bf16, dpick, dwts, m, out, sc);
        const got_y = try r.back(sc.y, m * slots * dims * 4);
        try check.sameBytes("exl3.experts.python y", got_y, try readFile(r, dir, ymap.get(key).?.string));
        const got_out = try r.back(out, m * dims * 4);
        try check.sameBytes("exl3.experts.python out", got_out, try readFile(r, dir, outmap.get(key).?.string));
    }
}

fn readFile(r: *Rig, dir: []const u8, name: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(r.gpu.io, try std.fs.path.join(r.a, &.{ dir, name }), r.a, .limited(1 << 32));
}
