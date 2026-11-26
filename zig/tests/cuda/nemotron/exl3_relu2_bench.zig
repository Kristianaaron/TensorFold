//! Time one layer's EXL3 squared-ReLU routed experts with synthetic rows and picks.
const std = @import("std");
const cuda = @import("cuda");
const nemotron = @import("nemotron");
const check = @import("../check.zig");

const warmups = 3;
const reps = 20;
const row_cases = [_]usize{ 1, 16, 32 };
const expert_cases = [_]usize{ 6, 16, 32, 48, 64, 96, 128 };

fn median(xs: []f64) f64 {
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    return (xs[xs.len / 2 - 1] + xs[xs.len / 2]) / 2;
}

/// MODEL's LAYER EXL3 block, timing routed expert slots and an equal-byte device copy.
pub fn run(gpu: check.Gpu, model: []const u8, layer_text: []const u8) !void {
    const layer_index = try std.fmt.parseInt(usize, layer_text, 10);
    const e = try nemotron.Engine.init(gpu.gpa, gpu.io, gpu.ctx, model, null, .{ .context = 32768, .mtp = false, .graphs = false, .sampling = null, .segments = 1 });
    defer e.deinit();
    if (layer_index >= e.w.blocks.len or e.w.blocks[layer_index].kind != .moe) return error.NotMoeLayer;
    const layer = e.w.blocks[layer_index].moe.exl3 orelse return error.LayerHasNoExl3;
    if (layer.act_mode != 3 or layer.dims % 16 != 0 or layer.width % 16 != 0) return error.NotRelu2Layer;
    const k2_up = try gpu.gpa.alloc(i32, layer.experts);
    defer gpu.gpa.free(k2_up);
    const k2_down = try gpu.gpa.alloc(i32, layer.experts);
    defer gpu.gpa.free(k2_down);
    try e.ops().download(std.mem.sliceAsBytes(k2_up), layer.up_k2);
    try e.ops().download(std.mem.sliceAsBytes(k2_down), layer.down_k2);
    try e.stream.synchronize();

    var events: [2]cuda.Event = undefined;
    events[0] = try cuda.Event.init(e.ctx.d, true);
    defer events[0].deinit();
    events[1] = try cuda.Event.init(e.ctx.d, true);
    defer events[1].deinit();
    var rng = std.Random.DefaultPrng.init(19);
    const random = rng.random();
    var linear = e.k.exl3 orelse return error.FormatNotLoaded;
    for (row_cases) |rows| for (expert_cases) |touched| {
        if (touched > rows * 6 or touched > layer.experts) continue;
        const picks_host = try gpu.gpa.alloc(i32, rows * 6);
        defer gpu.gpa.free(picks_host);
        for (picks_host, 0..) |*pick, index| pick.* = @intCast(index % touched);
        const input_host = try gpu.gpa.alloc(u16, rows * layer.dims);
        defer gpu.gpa.free(input_host);
        for (input_host) |*value| value.* = random.int(u16);
        var picks = try cuda.DeviceBuffer.alloc(e.ctx.d, picks_host.len * @sizeOf(i32));
        defer picks.free();
        var input = try cuda.DeviceBuffer.alloc(e.ctx.d, input_host.len * @sizeOf(u16));
        defer input.free();
        const scratch_bytes = try cuda.exl3_experts.scratchBytes(layer, rows, 6);
        var scratch_buffer = try cuda.DeviceBuffer.alloc(e.ctx.d, scratch_bytes);
        defer scratch_buffer.free();
        const scratch = try cuda.exl3_experts.scratch(scratch_buffer.ptr, layer, rows, 6);
        try e.ops().upload(picks.ptr, std.mem.sliceAsBytes(picks_host));
        try e.ops().upload(input.ptr, std.mem.sliceAsBytes(input_host));
        var byte_count: u64 = 0;
        for (0..touched) |expert| {
            const up = @as(u64, @intCast(layer.dims / 16 * (layer.width / 16))) * @as(u64, @intCast(k2_up[expert])) * 16;
            const down = @as(u64, @intCast(layer.width / 16 * (layer.dims / 16))) * @as(u64, @intCast(k2_down[expert])) * 16;
            byte_count += up + down;
        }
        var copy_in = try cuda.DeviceBuffer.alloc(e.ctx.d, @intCast(byte_count));
        defer copy_in.free();
        var copy_out = try cuda.DeviceBuffer.alloc(e.ctx.d, @intCast(byte_count));
        defer copy_out.free();
        const y_bytes = rows * 6 * layer.dims * @sizeOf(f32);
        const ref_y = try gpu.gpa.alloc(u8, y_bytes);
        defer gpu.gpa.free(ref_y);
        const got_y = try gpu.gpa.alloc(u8, y_bytes);
        defer gpu.gpa.free(got_y);

        // Byte-exact parity: release NT=8 vs NT=4 compact-epilogue, with sentinel 0x7f prefill on e.stream.
        linear.nt4 = false;
        try e.ctx.d.check(e.ctx.d.api.cuMemsetD8Async(scratch.y, 0x7f, y_bytes, e.stream.handle), "cuMemsetD8Async");
        try linear.runSlots(e.stream, layer, input.ptr, layer.dims, .bf16, picks.ptr, rows, scratch);
        try e.ops().download(ref_y, scratch.y);
        try e.stream.synchronize();

        linear.nt4 = true;
        try e.ctx.d.check(e.ctx.d.api.cuMemsetD8Async(scratch.y, 0x7f, y_bytes, e.stream.handle), "cuMemsetD8Async");
        try linear.runSlots(e.stream, layer, input.ptr, layer.dims, .bf16, picks.ptr, rows, scratch);
        try e.ops().download(got_y, scratch.y);
        try e.stream.synchronize();
        if (!std.mem.eql(u8, ref_y, got_y)) {
            const diff_at = std.mem.indexOfDiff(u8, ref_y, got_y).?;
            std.debug.print("FAIL exl3-nt4 parity R={d} K={d} first_diff_byte={d}\n", .{ rows, touched, diff_at });
            return error.TestFailed;
        }

        // Time release NT=8
        linear.nt4 = false;
        for (0..warmups) |_| try linear.runSlots(e.stream, layer, input.ptr, layer.dims, .bf16, picks.ptr, rows, scratch);
        var times: [reps]f64 = undefined;
        for (&times) |*elapsed| {
            try events[0].record(e.stream);
            try linear.runSlots(e.stream, layer, input.ptr, layer.dims, .bf16, picks.ptr, rows, scratch);
            try events[1].record(e.stream);
            try events[1].synchronize();
            elapsed.* = try cuda.Event.elapsedMs(events[0], events[1]);
        }
        const ms = median(&times);

        // Time NT=4 compact-epilogue
        linear.nt4 = true;
        for (0..warmups) |_| try linear.runSlots(e.stream, layer, input.ptr, layer.dims, .bf16, picks.ptr, rows, scratch);
        for (&times) |*elapsed| {
            try events[0].record(e.stream);
            try linear.runSlots(e.stream, layer, input.ptr, layer.dims, .bf16, picks.ptr, rows, scratch);
            try events[1].record(e.stream);
            try events[1].synchronize();
            elapsed.* = try cuda.Event.elapsedMs(events[0], events[1]);
        }
        const nt4_ms = median(&times);
        linear.nt4 = false;

        for (0..warmups) |_| try e.ops().copy(copy_out.ptr, copy_in.ptr, @intCast(byte_count));
        for (&times) |*elapsed| {
            try events[0].record(e.stream);
            try e.ops().copy(copy_out.ptr, copy_in.ptr, @intCast(byte_count));
            try events[1].record(e.stream);
            try events[1].synchronize();
            elapsed.* = try cuda.Event.elapsedMs(events[0], events[1]);
        }
        const copy_ms = median(&times);
        const gb = @as(f64, @floatFromInt(byte_count)) / 1_000_000;
        std.debug.print("EXL3 R={d} K={d}: bytes={d} | NT8 {d:.4} ms ({d:.1} GB/s) | NT4 {d:.4} ms ({d:.1} GB/s, {d:.2}x) | D2D {d:.4} ms ({d:.1} GB/s) | PARITY PASS\n", .{ rows, touched, byte_count, ms, gb / ms, nt4_ms, gb / nt4_ms, ms / nt4_ms, copy_ms, gb / copy_ms });
    };
}
