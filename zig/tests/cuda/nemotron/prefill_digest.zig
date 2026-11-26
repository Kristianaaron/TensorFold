//! Prefill state and decode digests at representative prompt lengths.

const std = @import("std");
const nemotron = @import("nemotron");
const check = @import("../check.zig");
const prompt_cuts = @import("../prompt_cuts.zig");

const Digest = prompt_cuts.Digest;
const prompt_lengths = [_]usize{ 1, 2, 300, 512, 513, 4095, 4096, 4097, 8192, 8193, 9000, 12289, 14600 };
const decode_count = 20;
const digest_piece = 64 << 20;

/// Compare fresh Nemotron prefills and 20-token greedy or sampled continuations.
pub fn run(gpu: check.Gpu, model: []const u8, ids_path: []const u8, out_path: []const u8) !void {
    const gpa = gpu.gpa;
    const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, ids_path, gpa, .limited(64 << 20));
    defer gpa.free(text);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var id_tokens = std.mem.tokenizeAny(u8, text, ", \n");
    while (id_tokens.next()) |id_token| try ids.append(gpa, try std.fmt.parseInt(u32, id_token, 10));

    var ids_hash = std.crypto.hash.sha2.Sha256.init(.{});
    ids_hash.update(text);
    const ids_digest = ids_hash.finalResult();
    const e = try nemotron.Engine.init(gpa, gpu.io, gpu.ctx, model, null, .{ .context = 16384, .mtp = true, .graphs = true, .sampling = null, .segments = 1 });
    defer e.deinit();
    const maybe_head: ?*nemotron.Head = nemotron.Head.init(e) catch |err| if (err == error.NoMtpHead) null else return err;
    defer if (maybe_head) |head| head.deinit();
    if (maybe_head) |head| try head.capture();

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try out.writer.writeAll("{\"format\":\"prefill-digest/1\",\"model\":");
    try std.json.Stringify.value(model, .{}, &out.writer);
    try out.writer.writeAll(",\"ids_sha256\":\"");
    try writeHex(&out.writer, &ids_digest);
    try out.writer.writeAll("\",\"n_values\":[");

    var first_length = true;
    for (prompt_lengths) |n| {
        if (n + 40 > ids.items.len) {
            std.debug.print("SKIP prefill-digest n={d}: ids length {d}, need at least {d}\n", .{ n, ids.items.len, n + 40 });
            continue;
        }
        try out.writer.print("{s}{d}", .{ if (first_length) "" else ",", n });
        first_length = false;
    }
    try out.writer.writeAll("]}\n");

    var rows: usize = 0;
    for (prompt_lengths) |n| {
        if (n + 40 > ids.items.len) continue;
        const prompt = ids.items[0..n];
        const first = try e.prefill(prompt, null, maybe_head);
        const last = n - 1 - e.last_chunk;
        const state = try promptDigest(gpa, e, maybe_head, first, last);
        var greedy: [decode_count]u32 = undefined;
        var greedy_token = first;
        for (&greedy) |*decoded| {
            greedy_token = try e.step(greedy_token, null);
            decoded.* = greedy_token;
        }

        try e.setSampling(null);
        try e.setSampling(.{ .seed = 1234, .temperature = 1.0, .top_k = 0, .top_p = 1.0 });
        const sampled_prefill = try e.prefill(prompt, null, maybe_head);
        var sampled: [decode_count]u32 = undefined;
        var sampled_token = sampled_prefill;
        for (&sampled) |*decoded| {
            sampled_token = try e.step(sampled_token, null);
            decoded.* = sampled_token;
        }
        try e.setSampling(null);

        if (rows > 0) try out.writer.writeByte('\n');
        try out.writer.print("{{\"n\":{d},\"state\":\"", .{n});
        try writeHex(&out.writer, &state.state);
        try out.writer.writeAll("\",\"head\":\"");
        try writeHex(&out.writer, &state.head);
        try out.writer.writeAll("\",\"logits\":\"");
        try writeHex(&out.writer, &state.logits);
        try out.writer.writeAll("\",\"hidden\":\"");
        try writeHex(&out.writer, &state.hidden);
        try out.writer.print("\",\"token\":{d},\"decode\":", .{state.token});
        try std.json.Stringify.value(greedy, .{}, &out.writer);
        try out.writer.writeAll(",\"decode_t1\":");
        try std.json.Stringify.value(sampled, .{}, &out.writer);
        try out.writer.writeByte('}');
        rows += 1;
    }
    try out.writer.writeByte('\n');
    try std.Io.Dir.cwd().writeFile(gpu.io, .{ .sub_path = out_path, .data = out.written() });
    std.debug.print("PASS prefill-digest wrote {d} lines\n", .{rows + 1});
}

fn promptDigest(gpa: std.mem.Allocator, e: *nemotron.Engine, head: ?*nemotron.Head, token: u32, last: usize) !Digest {
    if (head) |mtp| return prompt_cuts.digest(gpa, e, mtp, token, last);
    const Sha = std.crypto.hash.sha2.Sha256;
    var state_hash = Sha.init(.{});
    const layers = e.c.count(.attention);
    const row = nemotron.state.kvRowBytes(e.c);
    for (e.b.planes(), e.b.state_bytes, 0..) |plane, len, index| {
        if (index >= 2) {
            try hashDevice(&state_hash, gpa, e, plane, len);
            continue;
        }
        for (0..layers) |layer| try hashDevice(&state_hash, gpa, e, plane + layer * e.max_len * row, e.pos * row);
    }
    var head_hash = Sha.init(.{});
    var logits_hash = Sha.init(.{});
    try hashDevice(&logits_hash, gpa, e, e.b.p_logits, e.c.vocab * 2);
    var hidden_hash = Sha.init(.{});
    try hashDevice(&hidden_hash, gpa, e, e.b.p_hidden + last * @as(u64, e.c.hidden) * 2, e.c.hidden * 2);
    return .{ .state = state_hash.finalResult(), .head = head_hash.finalResult(), .logits = logits_hash.finalResult(), .hidden = hidden_hash.finalResult(), .token = token };
}

fn hashDevice(hash: *std.crypto.hash.sha2.Sha256, gpa: std.mem.Allocator, e: *nemotron.Engine, ptr: u64, len: usize) !void {
    const host_len: usize = @min(len, digest_piece);
    const host = try gpa.alloc(u8, host_len);
    defer gpa.free(host);
    var at: usize = 0;
    while (at < len) : (at += digest_piece) {
        const amount: usize = @min(digest_piece, len - at);
        try e.ops().download(host[0..amount], ptr + at);
        try e.stream.synchronize();
        hash.update(host[0..amount]);
    }
}

fn writeHex(out: *std.Io.Writer, bytes: []const u8) !void {
    const digits = "0123456789abcdef";
    for (bytes) |byte| {
        try out.writeByte(digits[byte >> 4]);
        try out.writeByte(digits[byte & 15]);
    }
}
