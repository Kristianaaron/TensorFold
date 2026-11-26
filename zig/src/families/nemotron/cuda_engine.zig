//! The Nemotron CUDA engine (engine.py): weights, kernels and one sequence's buffers; windows and commits.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const kern = @import("cuda_kernels.zig");
const weights = @import("cuda_weights.zig");
const state = @import("cuda_state.zig");
pub const Forward = @import("cuda_forward.zig").Forward;
const Seg = @import("cuda_forward.zig").Seg;
pub const Mask = @import("cuda_forward.zig").Mask;
const Dump = @import("cuda_dump.zig").Dump;
const Head = @import("cuda_mtp.zig").Head;
const head_fields = @import("cuda_mtp.zig").seq_fields;
const sampler = @import("cuda_sampler.zig");
const segs = @import("cuda_segments.zig");
const train_ops = @import("cuda_train_ops.zig");
const lesson_route = @import("living").lesson_route;
const heat = @import("heat");
const seq_graphs = @import("cuda_seq_graphs.zig");
const prompt_rows = @import("cuda_prompt_rows.zig");
const prompt_pass = @import("cuda_prompt.zig");
const marks = @import("cuda_marks.zig");
const latent = @import("cuda_latent.zig");
const identity = @import("core").checkpoint_identity;
pub const PromptRows = prompt_rows.PromptRows;

/// nemotron_h.cuda.CONTEXT: prompt plus reply tokens when --context is not given, as `tensorfold serve` sizes it.
pub const default_context = 16384;

pub const Options = struct {
    context: ?usize = null,
    mtp: bool = true,
    graphs: bool = true,
    sampling: ?sampler.Sampling = null, // the rule the graphs compile in; null or temperature 0 decodes greedily
    segments: usize = 1, // whole prompt chunks a call runs as staggered segments (1: one chunk at a time)
    carveout: ?*cuda.Carveout = null, // KV planes go to the display carveout first while it holds them
    slide: bool = false, // Sliding Weights asked for: refused for a checkpoint the learner cannot read
    vision: ?@import("cuda_vision.zig").Limits = null, // --vision: the checkpoint's image tower (an omni checkpoint's)
    precision: ?@import("config.zig").Precision = null, // --precision; null: the checkpoint's math where it is built
    /// An explicit pack path; it must outlive the engine (the engine borrows it, only a detected path is owned).
    exl3_pack: ?[]const u8 = null,
};

const prompt_hooks = @import("cuda_prompt_hooks.zig");
pub const Cancel = prompt_hooks.Cancel;
pub const Keep = prompt_hooks.Keep;
pub const Taps = prompt_hooks.Taps;

/// Serial rounds a host keeps queued ahead of the one it reads.
pub const lookahead = 4;

/// Streams a shared window holds at most (their rows together at most state.windowRows).
pub const max_streams = 16;
comptime {
    std.debug.assert(seq_graphs.shared_max_parts >= max_streams);
}

fn wideWindow(c: Config, major: c_int, minor: c_int, override: ?[:0]const u8) bool {
    return major == 12 and minor == 0 and c.format == .mlx and c.latent == 0 and !c.bolt and
        !(override != null and std.mem.eql(u8, override.?, "0"));
}

fn logExl3Build(gpa: std.mem.Allocator, io: std.Io, pack: []const u8, c: Config, expert_bytes: u64, mtp_loaded: bool) void {
    exl3BuildLine(gpa, io, pack, c, expert_bytes, mtp_loaded) catch |err| {
        if (!builtin.is_test) std.log.err("Nemotron EXL3 build line: {s}", .{@errorName(err)});
    };
}

fn exl3BuildLine(gpa: std.mem.Allocator, io: std.Io, pack: []const u8, c: Config, expert_bytes: u64, mtp_loaded: bool) !void {
    var layers: [@import("config.zig").max_layers]usize = undefined;
    var count: usize = 0;
    for (c.kinds[0..c.layers], 0..) |kind, i| if (kind == .moe) {
        layers[count] = i;
        count += 1;
    };
    const summary = try @import("exl3_pack.zig").summary(gpa, io, pack, c.expert_width, layers[0..count], mtp_loaded);
    var widths: std.Io.Writer.Allocating = .init(gpa);
    defer widths.deinit();
    var first = true;
    for (summary.widths, 0..) |matrix_count, bits_twice| {
        if (matrix_count == 0) continue;
        if (bits_twice % 2 == 0) {
            try widths.writer.print("{s}{d}:{d}", .{ if (first) "" else ",", bits_twice / 2, matrix_count });
        } else {
            try widths.writer.print("{s}{d}.5:{d}", .{ if (first) "" else ",", bits_twice / 2, matrix_count });
        }
        first = false;
    }
    const widths_text = try widths.toOwnedSlice();
    defer gpa.free(widths_text);
    std.log.info("Nemotron EXL3 build: experts {d:.2} GiB in {d} matrices (widths {s}), MTP experts {s} ({d} matrices)", .{ @as(f64, @floatFromInt(expert_bytes)) / (1 << 30), summary.matrices, widths_text, if (summary.mtp_experts) "pack" else "affine", summary.mtp_matrices });
}

fn wideVerify(c: Config, major: c_int, minor: c_int) bool {
    return major == 12 and minor == 0 and (c.wide_window or (c.latent > 0 and !c.bolt));
}

pub const PackSetting = union(enum) { detect, off, path: []const u8 };

/// What `Engine.init` takes from a resolution: the path it loads and the one it owns (freed by deinit).
pub const PackChoice = struct { path: ?[]const u8, owned: ?[]const u8 };

/// Only a detected pack is the engine's to free; an option or environment path is the caller's.
pub fn packChoice(option: ?[]const u8, env_raw: ?[]const u8, detected: ?[]const u8) PackChoice {
    if (option != null) return .{ .path = detected, .owned = null };
    return switch (packSetting(env_raw)) {
        .detect => .{ .path = detected, .owned = detected },
        else => .{ .path = detected, .owned = null },
    };
}

/// `auto` or unset detects `<model>/experts`; `0`, `off` and `""` disable; anything else is a path.
pub fn packSetting(raw: ?[]const u8) PackSetting {
    const value = raw orelse return .detect;
    if (std.mem.eql(u8, value, "auto")) return .detect;
    if (value.len == 0 or std.mem.eql(u8, value, "0") or std.mem.eql(u8, value, "off")) return .off;
    return .{ .path = value };
}

pub fn resolveExl3Pack(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, configured_option: ?[]const u8, env_raw: ?[]const u8) !?[]const u8 {
    if (configured_option) |path| return path;
    switch (packSetting(env_raw)) {
        .off => return null,
        .path => |path| return path,
        .detect => {},
    }
    const pack_dir = try std.fs.path.join(gpa, &.{ model_dir, "experts" });
    errdefer gpa.free(pack_dir);
    const meta_path = try std.fs.path.join(gpa, &.{ pack_dir, "exl3_experts.json" });
    defer gpa.free(meta_path);
    const stat = std.Io.Dir.cwd().statFile(io, meta_path, .{ .follow_symlinks = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => {
            gpa.free(pack_dir);
            return null;
        },
        else => return err,
    };
    if (stat.kind != .file) {
        gpa.free(pack_dir);
        return null;
    }
    std.log.info("profile: TF_NEMOTRON_EXL3_PACK=detected (arithmetic, model dir)", .{});
    return pack_dir;
}

/// Device bytes free now; a failed reading is a warning, never a failed startup.
pub fn freeBytes(e: *const Engine, when: []const u8) u64 {
    const info = e.ctx.memInfo() catch |err| {
        std.log.warn("free device memory {s}: {s}", .{ when, @errorName(err) });
        return 0;
    };
    return @intCast(info.free);
}

test "wide windows require sm_120 and honor the explicit off override" {
    var c: Config = undefined;
    c.latent = 0;
    c.bolt = false;
    c.format = .mlx;
    try std.testing.expect(wideWindow(c, 12, 0, null));
    try std.testing.expect(!wideWindow(c, 12, 1, null));
    try std.testing.expect(!wideWindow(c, 12, 0, "0"));
    c.format = .modelopt;
    try std.testing.expect(!wideWindow(c, 12, 0, null));
    c.format = .mlx;
    c.latent = 1;
    try std.testing.expect(!wideWindow(c, 12, 0, null));
    try std.testing.expect(wideVerify(c, 12, 0));
    c.latent = 0;
    c.bolt = true;
    try std.testing.expect(!wideWindow(c, 12, 0, null));
    try std.testing.expect(!wideVerify(c, 12, 0));
}

// pinned words: the window's meta row, its ids, its sampled ids, a prompt chunk's ids, then a shared window's streams
const pin_meta = 0;
const pin_ids = 4;
pub const pin_sampled = pin_ids + state.max_rows;
const window_words = pin_sampled + state.max_rows; // a window's words, as a shared window's stream lays its own out
pub const pin_prompt = window_words;
const pin_shared = pin_prompt + @max(segs.MAX * state.prefill_rows, state.pass_rows);
const pin_stage_hdr = (pin_shared + max_streams * window_words + 1) & ~@as(usize, 1);
// staged header words (u32): meta_ptrs[16] (u64), id_ptrs[16] (u64), sampled_ptrs[16] (u64), id_lens[16] (u32), row_counts[16] (u32)
const stage_meta_off = 0;
const stage_id_off = max_streams * 2;
const stage_sampled_off = max_streams * 4;
const stage_lens_off = max_streams * 6;
const stage_rows_off = max_streams * 7;
const stage_hdr_words = max_streams * 8;
const stage_total_words = (pin_stage_hdr - pin_shared) + stage_hdr_words;
/// Graph ids of masked verify windows (launchGraph's ids: windows from 1, head levels from 1000).
const masked_ids = 4000;

/// One stream's part of a shared window: its sequence, the ids its first rows take from the host, and its rows.
pub const Shared = struct { seq: *state.Seq, ids: []const u32, rows: usize, mask: Mask = .{} };

pub const load_owner = @import("cuda_load_owner.zig");

pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    stream: cuda.Stream,
    side: @import("cuda_forward.zig").Side = undefined, // the decode MoE's shared expert runs here
    k: kern.Kernels,
    w: weights.Weights,
    b: state.Buffers,
    c: Config,
    context: usize = default_context,
    max_len: usize,
    nch: usize = 0, // attention chunk programs a row: a captured _chunk variant's NCH covering max_len (bits ignore it)
    pinned: cuda.HostBuffer,
    history: cuda.HostBuffer, // mapped: a serial round's kernel writes its token here, by position
    history_dev: u64 = 0,
    serial: ?cuda.graph.Exec = null,
    windows: [2][state.max_rows + 1]?cuda.graph.Exec = @splat(@splat(null)), // [greedy, sampled]: argmax or sample.cu
    stats: seq_graphs.Stats = .{},
    shared_graphs_enabled: bool = false,
    shared_stage_enabled: bool = false,
    shared_stage: cuda.DeviceBuffer = undefined,
    shared_gen: u64 = 0,
    shared_epoch: u32 = 0,
    shared_cache: seq_graphs.SharedCache = .{},
    shared_capture_warned: bool = false,
    epoch: u32 = 0, // cuda_slide's recapture moves it on: other sequences capture their graphs again
    mask_bits: u64 = 0, // the grammar bits a masked window's graphs read (one place for every single-stream window)
    done: [lookahead]cuda.Event = undefined,
    copied: cuda.Event = undefined, // the last window's uploads have read the pinned words
    sampled_ready: cuda.Event = undefined,
    pos: usize = 0,
    parity: usize = 0,
    prev_keep: usize = 0,
    rows: usize = 0,
    sampling: ?sampler.Sampling = null,
    own: state.Seq = undefined, // the engine's own buffers, which the graphs were captured on
    slots: u64 = 1 | (@as(u64, 1) << lesson_route.trainer_slot), // lesson latch slots in use: the own sequence's, the trainer's
    slot: u32 = 0, // the bound sequence's lesson latch slot
    decide: i64 = lesson_route.none, // the bound sequence's decision row
    trace: bool = false, // TF_SLIDE_TRACE: each reply's lesson scores logged (dev)
    bound: *state.Seq = undefined, // the sequence the calls act on
    head: ?*Head = null,
    load_seconds: f64 = 0,
    device_total: u64 = 0,
    free_before_load: u64 = 0,
    free_after_load: u64 = 0,
    free_after_open: u64 = 0,
    free_after_attach: u64 = 0,
    segments: usize = 1, // Options.segments
    seg: ?segs.Segments = null, // their streams and scratch, made at load (or when setSegments asks for more)
    carve: ?*cuda.Carveout = null, // Options.carveout; it outlives the engine
    heat_gate: heat.Gate = .{}, // off unless TF_HEAT_HIGH and TF_HEAT_LOW are set
    prompt_rows: ?PromptRows = null, // a prompt pass's rows for prompt_logprobs (serial chunks, from 0)
    taps: ?Taps = null, // a prompt pass's hidden rows for a recorder (serial chunks)
    armed: marks.Armed = .{}, // the marks inside the prompt chunk about to run (cuda_marks.zig)
    spares: marks.Spares = .{},
    snaps_configured: bool = false,
    snaps: marks.Slots = .{}, // the prompt cache's snapshot slots, made at load (cuda_reuse.slots)
    last_chunk: usize = 0, // where the last prompt pass's last chunk started (the prompt's last row: len - 1 - this)
    benchmark_group: ?[]const u8 = null,
    tp: ?cuda.tp_group.Group = null, // a latent MoE over ranks (TF_NEMOTRON_RANK of TF_NEMOTRON_WORLD)
    vision: ?*@import("cuda_vision.zig").Vision = null, // --vision: the tower and a prompt pass's image rows
    snap_host: bool = false, // kept prompt states in pinned host memory (cuda_reuse.zig), set when the host opens the engine
    load_pending: ?*weights.PendingLoad = null,
    load_has_weights: bool = false,
    load_next: ?*Engine = null,
    exl3_pack_owned: ?[]const u8 = null,
    exl3_pack_path: ?[]const u8 = null, // the pack the engine loads, borrowed or owned by exl3_pack_owned

    /// Loads the checkpoint into the Python engine's layouts and sizes the caches; `triton_dir` null: our own glue.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, model_dir: []const u8, triton_dir: ?[]const u8, opts: Options) !*Engine {
        var keep_owner = false;
        const t0 = std.Io.Clock.awake.now(io);
        const e = try gpa.create(Engine);
        errdefer if (!keep_owner) gpa.destroy(e);
        e.* = .{ .gpa = gpa, .io = io, .ctx = ctx, .stream = undefined, .k = undefined, .w = undefined, .b = undefined, .c = undefined, .max_len = 0, .pinned = undefined, .history = undefined };
        const shared_graphs = @import("core").profile.get(.TF_NEMOTRON_SHARED_GRAPHS);
        e.shared_graphs_enabled = shared_graphs != null and std.mem.eql(u8, shared_graphs.?, "1");
        const shared_stage = @import("core").profile.get(.TF_NEMOTRON_SHARED_STAGE);
        e.shared_stage_enabled = shared_stage != null and std.mem.eql(u8, shared_stage.?, "1");
        if (e.shared_stage_enabled) std.log.info("profile: TF_NEMOTRON_SHARED_STAGE=1 (batched shared-window H2D/D2H)", .{});
        e.trace = platform.c.getenv("TF_SLIDE_TRACE") != null;
        e.c = try Config.read(gpa, io, model_dir);
        const env_pack = @import("core").profile.get(.TF_NEMOTRON_EXL3_PACK);
        const detected = try resolveExl3Pack(gpa, io, model_dir, opts.exl3_pack, env_pack);
        const choice = packChoice(opts.exl3_pack, env_pack, detected);
        const exl3_pack = choice.path;
        e.exl3_pack_owned = choice.owned;
        e.exl3_pack_path = exl3_pack;
        errdefer if (!keep_owner) if (e.exl3_pack_owned) |path| gpa.free(path);
        e.c.exl3_pack = exl3_pack != null;
        if (exl3_pack != null and opts.slide) {
            std.log.err("TF_NEMOTRON_EXL3_PACK is unsupported with --slide", .{});
            return error.Exl3PackUnsupported;
        }
        if (exl3_pack != null and e.c.latent > 0) {
            std.log.err("TF_NEMOTRON_EXL3_PACK is unsupported for latent Nemotron models", .{});
            return error.Exl3PackUnsupported;
        }
        try latent.place(&e.c);
        if (exl3_pack != null and e.c.world != 1) {
            std.log.err("TF_NEMOTRON_EXL3_PACK is unsupported when tp != 1", .{});
            return error.Exl3PackUnsupported;
        }
        var load_cache = @import("core").checkpoint.cache.Load.begin(io, e.c.world > 1);
        defer load_cache.deinit();
        if (e.c.rank > 0) return error.RankServesExperts; // ranks past 0 run cuda_worker.serve, not an engine
        e.c.ck = try @import("cuda_latent_ck.zig").wanted(ctx, e.c, opts.precision);
        if (e.c.world > 1 and opts.segments > 1) return error.SegmentsNeedOneRank; // one stream keeps the jobs in order
        if (opts.segments < 1 or opts.segments > segs.MAX) return error.BadSegments;
        e.segments = opts.segments;
        e.carve = opts.carveout;
        const major = try ctx.attribute(.compute_capability_major);
        const minor = try ctx.attribute(.compute_capability_minor);
        const wide_window_override = @import("core").profile.get(.TF_NEMOTRON_WIDE_WINDOW);
        e.c.wide_window = wideWindow(e.c, major, minor, wide_window_override);
        e.context = opts.context orelse default_context;
        const slots = e.context + state.max_rows;
        e.max_len = (slots + state.chunk_keys - 1) / state.chunk_keys * state.chunk_keys;
        e.stream = try cuda.Stream.init(ctx.d, true);
        errdefer if (!keep_owner) e.stream.deinit();
        e.side = .{ .s = try cuda.Stream.init(ctx.d, true), .fork = try cuda.Event.init(ctx.d, false), .join = try cuda.Event.init(ctx.d, false) };
        errdefer if (!keep_owner) {
            e.side.s.deinit();
            e.side.fork.deinit();
            e.side.join.deinit();
        };
        e.k = try kern.Kernels.load(gpa, io, ctx, triton_dir);
        errdefer if (!keep_owner) e.k.deinit();
        if (exl3_pack != null) {
            try e.k.loadExl3();
            const exl3_nt4 = @import("core").profile.get(.TF_NEMOTRON_EXL3_NT4);
            if (exl3_nt4 != null and std.mem.eql(u8, exl3_nt4.?, "1")) {
                e.k.exl3.?.nt4 = true;
                std.log.info("profile: TF_NEMOTRON_EXL3_NT4=1 (tf_exl3_grouped_nt4 compact-epilogue kernel)", .{});
            }
        }
        e.k.affine.wide_verify = wideVerify(e.c, major, minor);
        if (e.c.format == .modelopt) {
            if (opts.slide) return error.SlideNeedsMlx; // the learner reads MLX 4-bit projections
            try e.k.loadModelopt(ctx);
        }
        if (e.c.latent > 0) try e.k.loadLatent();
        if (e.c.ck) try e.k.loadCk(ctx);
        // the ranks' lines first: a rank that never comes, refuses, fails or dies is named, not waited on
        if (e.c.world > 1) try cuda.tp_watch.start(io, e.c.rank, e.c.world); // the caller tells the others a failure
        if (e.c.world > 1) e.tp = try cuda.tp_group.Group.open(ctx.d, e.c.rank, e.c.world);
        errdefer if (!keep_owner) if (e.tp) |*g| g.close();
        if (e.tp) |*g| try latent.agree(gpa, io, e.c, g, ctx.d, e.stream, model_dir);
        e.benchmark_group = if (e.tp) |*g| try @import("core").benchmark_group.cuda(gpa, io, ctx, g, e.stream) else null;
        errdefer if (!keep_owner) if (e.benchmark_group) |b| gpa.free(b);
        // every byte this rank holds, hashed while the weights load; the ranks compare the digests at ready
        var content: ?*identity.Content = if (e.tp != null) try identity.Content.start(gpa, io, model_dir, e.c.held != null) else null;
        errdefer if (content) |x| x.abandon();
        // Bolt (LatentMoE, ggml blocks): no MTP head in the checkpoint; our own glue (captured sets are Lightning's)
        const mtp = opts.mtp and !e.c.bolt;
        if (e.c.bolt) {
            if (e.k.triton != null) return error.CapturedGlueIsLightnings;
            try e.k.loadGgml(ctx);
        }
        const chunks = e.max_len / state.chunk_keys;
        e.nch = if (e.k.triton) |*t| @intCast(t.smallestConst("_chunk", "NCH", @intCast(chunks)) orelse {
            std.log.err("no captured attention kernel covers {d} chunks of 512 keys; capture one for this context", .{chunks});
            return error.ContextUnsupported;
        }) else chunks;
        // ops() reads e.b, made below; the loader uploads and packs and runs no lane matmul
        const load_ops = e.loadOps();
        const memory_before_load = ctx.memInfo() catch |err| blk: {
            std.log.warn("device memory before load: {s}", .{@errorName(err)});
            break :blk cuda.Context.MemInfo{ .free = 0, .total = 0 };
        };
        e.device_total = @intCast(memory_before_load.total);
        e.free_before_load = @intCast(memory_before_load.free);
        e.w = weights.load(gpa, io, load_ops, model_dir, e.c, mtp, exl3_pack, &e.load_pending) catch |err| {
            if (e.load_pending != null) {
                keep_owner = true;
                e.carve = null;
                load_owner.keep(e);
            }
            return err;
        };
        e.load_has_weights = true;
        errdefer if (!keep_owner) e.w.deinit();
        e.free_after_load = freeBytes(e, "after load");
        if (exl3_pack) |pack| logExl3Build(gpa, io, pack, e.c, e.w.experts_bytes, mtp);
        if (opts.vision) |limits| {
            var problem: []const u8 = "";
            e.vision = (@import("cuda_vision.zig").Vision.init(gpa, io, ctx.d, model_dir, limits, &problem) catch |err| {
                if (err == error.LoadRetained) {
                    keep_owner = true;
                    e.carve = null;
                    load_owner.keep(e);
                }
                return err;
            }) orelse return error.VisionRefused;
        }
        errdefer if (!keep_owner) if (e.vision) |v| v.deinit();
        e.b = try state.Buffers.init(ctx.d, e.c, e.max_len, e.nch, e.carve);
        errdefer if (!keep_owner) e.b.deinit();
        try e.b.initShared(e.ops(), e.c);
        if (e.segments > 1) e.seg = try segs.Segments.init(e, e.segments);
        errdefer if (!keep_owner) if (e.seg) |*s| s.deinit();
        e.own = state.Seq.view(&e.b);
        e.bound = &e.own;
        e.pinned = try cuda.HostBuffer.alloc(ctx.d, (pin_stage_hdr + stage_hdr_words) * 4);
        errdefer if (!keep_owner) e.pinned.free();
        e.shared_stage = try cuda.DeviceBuffer.alloc(ctx.d, stage_total_words * 4);
        errdefer if (!keep_owner) e.shared_stage.free();
        e.history = try cuda.HostBuffer.allocMapped(ctx.d, (@as(usize, e.max_len) + state.max_rows) * 4);
        errdefer if (!keep_owner) e.history.free();
        e.history_dev = try e.history.device();
        for (&e.done) |*ev| ev.* = try cuda.Event.init(ctx.d, false);
        e.copied = try cuda.Event.init(ctx.d, false);
        e.sampled_ready = try cuda.Event.init(ctx.d, false);
        try e.copied.record(e.stream);
        try e.setSampling(opts.sampling);
        if (content) |x| { // every rank loaded, with the same bytes, before the first job
            content = null;
            try load_cache.finishAfter(.{ io, try x.finish() }, cuda.tp_watch.ready);
        } else load_cache.finish();
        if (opts.graphs) try e.capture(mtp);
        e.heat_gate = heat.Gate.fromEnv() catch |err| {
            std.log.err("TF_HEAT_HIGH and TF_HEAT_LOW: both or neither, in degrees, with low at or under high", .{});
            return err;
        };
        e.load_seconds = seconds(io, t0);
        return e;
    }

    /// The serial round (window plus feed) and, for drafted rounds, a verify window of each row count, each one graph.
    fn capture(e: *Engine, windows: bool) !void {
        try e.reset();
        try e.stream.synchronize();
        e.serial = try e.record(.{ .window = .{ .rows = 1, .feed = true } });
        if (windows) try e.captureWindows();
    }

    /// The verify windows of the bound sequence's draw mode (greedy or sampled), each one graph.
    pub fn captureWindows(e: *Engine) !void {
        const set = &e.windows[@intFromBool(e.sampling != null)];
        for (1..state.windowRows(e.c) + 1) |r| set[r] = try e.record(.{ .window = .{ .rows = r, .feed = false } });
    }

    /// What a graph runs: a verify window (with the serial feed or the sampled download), or one MTP head level.
    pub const Body = union(enum) {
        window: struct { rows: usize, feed: bool, mask: Mask = .{} },
        head: struct { h: *Head, rows: usize, j: usize, vocab: @import("cuda_mtp.zig").Vocab },
    };

    /// One graph of `body` on the bound sequence's buffers, instantiated and uploaded.
    pub fn record(e: *Engine, body: Body) !cuda.graph.Exec {
        const t0 = std.Io.Clock.awake.now(e.io);
        try cuda.graph.beginCapture(e.stream, .thread_local);
        e.recordBody(body) catch |err| {
            if (cuda.graph.endCapture(e.stream)) |g| {
                var x = g;
                x.deinit();
            } else |_| {}
            return err;
        };
        var g = try cuda.graph.endCapture(e.stream);
        defer g.deinit();
        const exec = try g.instantiate();
        try exec.upload(e.stream);
        try e.stream.synchronize();
        e.stats.captures += 1;
        e.stats.capture_ns += @intCast(std.Io.Clock.awake.now(e.io).toNanoseconds() - t0.toNanoseconds());
        return exec;
    }

    fn recordBody(e: *Engine, body: Body) !void {
        switch (body) {
            .window => |w| {
                const f = e.forward(null);
                try f.windowSegs(&.{.{ .b = f.b, .row0 = 0, .rows = w.rows, .sampled = f.sampled, .mask = w.mask, .slot = f.slot, .untaught = f.untaught }});
                if (w.feed) return e.ops().serialFeed(e.b.sampled, e.b.ids, e.b.meta, e.history_dev);
                try e.ops().download(std.mem.sliceAsBytes(e.pinned.slice(u32)[pin_sampled..][0..w.rows]), e.b.sampled);
            },
            .head => |x| try x.h.level(x.rows, x.j, x.vocab),
        }
    }

    /// Step `id`: the own sequence launches `own`; another launches its own capture of `body`, made the first time.
    pub fn launchGraph(e: *Engine, own: cuda.graph.Exec, id: u32, body: Body) !void {
        if (e.bound == &e.own) return own.launchOn(e.stream);
        return e.launchCaptured(id, body);
    }

    /// Step `id` from the bound sequence's own capture of `body`, made the first time (and again after a recapture).
    fn launchCaptured(e: *Engine, id: u32, body: Body) !void {
        if (e.bound.epoch != e.epoch) {
            seq_graphs.free(e.gpa, &e.bound.graphs);
            e.bound.epoch = e.epoch;
        }
        const gop = try e.bound.graphs.getOrPut(e.gpa, id);
        if (!gop.found_existing) gop.value_ptr.* = e.record(body) catch |err| {
            _ = e.bound.graphs.remove(id);
            return err;
        };
        e.stats.replays += 1;
        return gop.value_ptr.launchOn(e.stream);
    }

    pub fn deinit(e: *Engine) void {
        load_owner.closeEntry(e.ctx) catch {}; // this engine's context current first, whichever one the caller had
        if (e.tp != null) @import("cuda_worker.zig").end(e) catch {}; // the other ranks leave their job loops
        e.stream.synchronize() catch {};
        e.invalidateSharedGraphs();
        e.snaps.deinit();
        e.spares.deinit();
        if (e.serial) |*g| g.deinit();
        seq_graphs.free(e.gpa, &e.own.graphs); // masked windows'
        for (&e.windows) |*set| for (set) |*g| if (g.*) |*x| x.deinit();
        if (e.seg) |*s| s.deinit();
        for (&e.done) |*ev| ev.deinit();
        e.copied.deinit();
        e.sampled_ready.deinit();
        e.history.free();
        e.shared_stage.free();
        e.pinned.free();
        e.b.deinit();
        e.w.deinit();
        e.k.deinit();
        e.side.s.deinit();
        e.side.fork.deinit();
        e.side.join.deinit();
        if (e.tp) |*g| g.close();
        if (e.vision) |v| v.deinit();
        e.stream.deinit();
        if (e.benchmark_group) |b| e.gpa.free(b);
        if (e.exl3_pack_owned) |path| e.gpa.free(path);
        e.gpa.destroy(e);
    }

    /// The bound sequence's sampling: its rule on the device, which the target and the head draw by (null: greedy).
    pub fn setSampling(e: *Engine, s: ?sampler.Sampling) !void {
        e.invalidateSharedGraphs();
        e.sampling = sampler.check(s);
        const x = e.sampling orelse return;
        const r = sampler.rule(x);
        try e.ops().upload(e.b.rule, std.mem.asBytes(&r));
    }

    /// A zeroed sequence for another stream (its own caches, state, head caches and settings).
    pub fn newSeq(e: *Engine) !*state.Seq {
        const s = try e.gpa.create(state.Seq);
        errdefer e.gpa.destroy(s);
        var head: [head_fields.len]usize = undefined;
        if (e.head) |h| head = h.seqSizes();
        s.* = try state.Seq.init(e.ctx.d, e.c, e.max_len, if (e.head != null) &head else &.{}, e.stream, e.carve);
        const free = @ctz(~e.slots);
        if (free >= lesson_route.max_slots) return error.TooManySequences;
        e.slots |= @as(u64, 1) << @intCast(free);
        s.slot = @intCast(free);
        return s;
    }

    /// The device bytes newSeq allocates.
    pub fn seqBytes(e: *const Engine) usize {
        var head: [head_fields.len]usize = undefined;
        if (e.head) |h| head = h.seqSizes();
        return state.Seq.bytes(e.c, e.max_len, if (e.head != null) &head else &.{});
    }

    pub fn freeSeq(e: *Engine, s: *state.Seq) void {
        if (e.shared_graphs_enabled) {
            e.stream.synchronize() catch {};
        }
        e.invalidateSharedGraphs();
        if (e.bound == s) e.bind(&e.own);
        seq_graphs.free(e.gpa, &s.graphs);
        e.slots &= ~(@as(u64, 1) << @intCast(s.slot));
        s.deinit();
        e.gpa.destroy(s);
    }

    /// Act on sequence `s` from here on: its buffers replace the bound one's, which keeps where it stands.
    pub fn bind(e: *Engine, s: *state.Seq) void {
        const old = e.bound;
        old.* = .{ .arena = old.arena, .carved = old.carved, .ptr = old.ptr, .table = old.table, .pages = old.pages, .cap = old.cap, .head = old.head, .graphs = old.graphs, .epoch = old.epoch, .pos = e.pos, .parity = e.parity, .prev_keep = e.prev_keep, .rows = e.rows, .head_pos = if (e.head) |h| h.pos else 0, .sampling = e.sampling, .slot = old.slot, .decide = e.decide, .untaught = old.untaught };
        inline for (state.seq_fields, s.ptr) |name, p| @field(e.b, name) = p;
        e.b.table = s.table;
        e.pos = s.pos;
        e.parity = s.parity;
        e.prev_keep = s.prev_keep;
        e.rows = s.rows;
        e.sampling = s.sampling;
        e.slot = s.slot;
        e.decide = s.decide;
        if (e.head) |h| h.bindSeq(s);
        e.bound = s;
    }

    /// Retire shared graphs before sequence lifecycle or sampling arguments change.
    pub fn invalidateSharedGraphs(e: *Engine) void {
        e.shared_cache.clear();
        e.shared_gen +%= 1;
    }

    fn sharedKey(e: *const Engine, parts: []const Shared, parts_f: []const Seg) seq_graphs.SharedKey {
        var key: seq_graphs.SharedKey = .{ .len = parts.len, .epoch = e.epoch, .generation = e.shared_gen };
        for (parts, parts_f, 0..) |part, seg, index| {
            key.parts[index] = .{ .seq = @intFromPtr(part.seq), .rows = seg.rows, .sampled = seg.sampled, .slot = seg.slot, .untaught = seg.untaught };
        }
        return key;
    }

    fn recordShared(e: *Engine, parts_f: []const Seg) !cuda.graph.Exec {
        const t0 = std.Io.Clock.awake.now(e.io);
        try cuda.graph.beginCapture(e.stream, .thread_local);
        e.forward(null).windowSegs(parts_f) catch |err| {
            if (cuda.graph.endCapture(e.stream)) |captured| {
                var captured_graph = captured;
                captured_graph.deinit();
            } else |_| {}
            return err;
        };
        var graph = try cuda.graph.endCapture(e.stream);
        defer graph.deinit();
        var exec = try graph.instantiate();
        errdefer exec.deinit();
        try exec.upload(e.stream);
        try e.stream.synchronize();
        e.stats.captures += 1;
        e.stats.capture_ns += @intCast(std.Io.Clock.awake.now(e.io).toNanoseconds() - t0.toNanoseconds());
        return exec;
    }

    /// Rows the bound sequence's caches hold: the window, or a paged sequence's pages.
    pub fn cap(e: *const Engine) usize {
        return if (e.bound.cap > 0) e.bound.cap else e.max_len;
    }

    /// Bytes of one KV page: every attention layer's K and V rows of an attention chunk, and the head's.
    pub fn pageBytes(e: *const Engine) u64 {
        return (e.c.count(.attention) + @intFromBool(e.head != null)) * 2 * state.chunk_keys * state.kvRowBytes(e.c);
    }

    pub fn loadOps(e: *const Engine) kern.Ops {
        return .{ .k = &e.k, .s = e.stream };
    }

    pub fn ops(e: *const Engine) kern.Ops {
        return .{ .k = &e.k, .s = e.stream, .part = e.b.lane_part };
    }

    pub fn forward(e: *const Engine, dump: ?*Dump) Forward {
        var f = Forward.init(e.c, &e.w, &e.b, e.ops(), e.max_len, e.nch, e.sampling != null);
        f.page_elems = e.pageBytes() / 2;
        f.dump = dump;
        f.slot = e.slot;
        f.untaught = e.bound.untaught;
        f.tp = if (e.tp) |*g| g else null;
        f.vision = e.vision;
        if (dump == null and (e.c.latent > 0 or (e.c.experts <= 128 and e.c.slots() <= 8))) f.side = e.side; // tf_plan_routed's bounds; a latent MoE plans without it
        return f;
    }

    /// Engine.reset: zeroed caches and state, position 0.
    pub fn reset(e: *Engine) !void {
        try e.b.reset(e.ops());
        e.pos = 0;
        e.parity = 0;
        e.prev_keep = 0;
    }

    // the prompt pass, in cuda_prompt.zig
    pub const prefill = prompt_pass.prefill;
    pub const prefillWith = prompt_pass.prefillWith;
    pub const prefillFrom = prompt_pass.prefillFrom;
    pub const redrawFirst = prompt_pass.redrawFirst;
    pub const beforeChunk = prompt_pass.beforeChunk;
    pub const serialChunks = prompt_pass.serialChunks;
    pub const setSegments = prompt_pass.setSegments;
    pub const promptHost = prompt_pass.promptHost;
    pub const segmentSet = prompt_pass.segmentSet;

    pub const lessons = @import("cuda_lesson_trace.zig").lessons;
    pub const traceLessons = @import("cuda_lesson_trace.zig").traceLessons;

    pub fn trainOps(e: *const Engine) train_ops.Ops {
        return .{ .k = &e.k.train, .s = e.stream };
    }

    /// Engine.forward: a window of `rows` rows at pos, its first `ids.len` inputs from the host (drafts on the device).
    pub fn verify(e: *Engine, ids: []const u32, rows: usize, dump: ?*Dump) !void {
        return e.verifyMasked(ids, rows, dump, .{});
    }

    /// verify with a grammar's bits for each row: its logits masked before its draws, a graph each row count once made.
    pub fn verifyMasked(e: *Engine, ids: []const u32, rows: usize, dump: ?*Dump, mask: Mask) !void {
        if (rows < 1 or rows > state.windowRows(e.c) or ids.len > rows) return error.BadWindow;
        if (e.pos + rows > e.cap()) return error.ContextFull;
        try e.copied.synchronize();
        const host = e.pinned.slice(u32);
        host[pin_meta..][0..4].* = e.metaRow();
        @memcpy(host[pin_ids..][0..ids.len], ids);
        try e.ops().upload(e.b.ids, std.mem.sliceAsBytes(host[pin_ids..][0..ids.len]));
        try e.ops().upload(e.b.meta, std.mem.sliceAsBytes(host[pin_meta..][0..4]));
        try e.copied.record(e.stream);
        const m: usize = @intFromBool(e.sampling != null);
        if (dump == null and mask.bits == 0 and e.windows[m][rows] != null) {
            try e.launchGraph(e.windows[m][rows].?, @intCast(1 + m * (state.max_rows + 1) + rows), .{ .window = .{ .rows = rows, .feed = false } });
        } else if (dump == null and e.windows[m][rows] != null and e.maskGraphs(mask)) {
            try e.launchCaptured(@intCast(masked_ids + m * (state.max_rows + 1) + rows), .{ .window = .{ .rows = rows, .feed = false, .mask = mask } });
        } else {
            e.stats.eager += 1;
            const f = e.forward(dump);
            try f.windowSegs(&.{.{ .b = f.b, .row0 = 0, .rows = rows, .sampled = f.sampled, .mask = mask, .slot = f.slot, .untaught = f.untaught }});
            try e.ops().download(std.mem.sliceAsBytes(host[pin_sampled..][0..rows]), e.b.sampled);
        }
        try e.sampled_ready.record(e.stream);
        e.parity ^= 1;
        e.rows = rows;
    }

    /// Whether masked windows replay graphs: their bits stay where the first one read them (the host rewrites them).
    fn maskGraphs(e: *Engine, mask: Mask) bool {
        if (e.mask_bits == 0) e.mask_bits = mask.bits;
        return mask.bits == e.mask_bits;
    }

    /// Several streams' windows in one forward (eager): each stream's rows read its own caches, state and rule.
    pub fn verifyShared(e: *Engine, parts: []const Shared) !void {
        if (parts.len < 1 or parts.len > max_streams) return error.BadWindow;
        var total: usize = 0;
        for (parts) |p| {
            if (p.rows < 1 or p.ids.len < 1 or p.ids.len > p.rows) return error.BadWindow;
            total += p.rows;
        }
        if (total > state.windowRows(e.c)) return error.WindowTooWide;
        try e.copied.synchronize();
        const pinned_all = e.pinned.slice(u32);
        const host = pinned_all[pin_shared..][0 .. max_streams * window_words];
        var views: [max_streams]state.Buffers = undefined;
        var parts_f: [max_streams]Seg = undefined;
        var row0: usize = 0;
        const hdr_words = pinned_all[pin_stage_hdr..][0..stage_hdr_words];
        const hdr_id_lens = hdr_words[stage_lens_off..][0..max_streams];
        const hdr_row_counts = hdr_words[stage_rows_off..][0..max_streams];
        for (parts, 0..) |p, k| {
            e.bind(p.seq);
            if (e.pos + p.rows > e.cap()) return error.ContextFull;
            const slot = host[k * window_words ..][0..window_words];
            slot[pin_meta..][0..4].* = e.metaRow();
            @memcpy(slot[pin_ids..][0..p.ids.len], p.ids);
            if (e.shared_stage_enabled) {
                hdr_words[stage_meta_off + 2 * k] = @truncate(e.b.meta);
                hdr_words[stage_meta_off + 2 * k + 1] = @truncate(e.b.meta >> 32);
                hdr_words[stage_id_off + 2 * k] = @truncate(e.b.ids);
                hdr_words[stage_id_off + 2 * k + 1] = @truncate(e.b.ids >> 32);
                hdr_words[stage_sampled_off + 2 * k] = @truncate(e.b.sampled);
                hdr_words[stage_sampled_off + 2 * k + 1] = @truncate(e.b.sampled >> 32);
                hdr_id_lens[k] = @intCast(p.ids.len);
                hdr_row_counts[k] = @intCast(p.rows);
            } else {
                try e.ops().upload(e.b.ids, std.mem.sliceAsBytes(slot[pin_ids..][0..p.ids.len]));
                try e.ops().upload(e.b.meta, std.mem.sliceAsBytes(slot[pin_meta..][0..4]));
            }
            views[k] = e.b; // the bound sequence's own fields beside the shared scratch
            parts_f[k] = .{ .b = &views[k], .row0 = row0, .rows = p.rows, .sampled = e.sampling != null, .mask = p.mask, .slot = p.seq.slot, .untaught = p.seq.untaught };
            row0 += p.rows;
        }
        const stage_hdr_dev = e.shared_stage.ptr + @as(u64, @intCast((pin_stage_hdr - pin_shared) * 4));
        if (e.shared_stage_enabled) {
            try e.ops().upload(e.shared_stage.ptr, std.mem.sliceAsBytes(pinned_all[pin_shared..][0..stage_total_words]));
            try e.ops().sharedScatter(
                e.shared_stage.ptr,
                stage_hdr_dev + @as(u64, stage_meta_off * 4),
                stage_hdr_dev + @as(u64, stage_id_off * 4),
                stage_hdr_dev + @as(u64, stage_lens_off * 4),
                parts.len,
                window_words,
                pin_meta,
                pin_ids,
            );
        }
        try e.copied.record(e.stream);
        if (e.shared_graphs_enabled) {
            if (e.shared_epoch != e.epoch) {
                e.invalidateSharedGraphs();
                e.shared_epoch = e.epoch;
            }
            const f = e.forward(null);
            const eligible = f.dump == null and !f.hasLessons() and e.vision == null and e.tp == null and blk: {
                for (parts_f[0..parts.len]) |seg| if (seg.mask.bits != 0) break :blk false;
                break :blk true;
            };
            if (eligible) {
                const key = e.sharedKey(parts, parts_f[0..parts.len]);
                if (e.shared_cache.find(key)) |exec| {
                    e.stats.shared_hits += 1;
                    e.stats.replays += 1;
                    try exec.launchOn(e.stream);
                } else if (e.recordShared(parts_f[0..parts.len])) |exec| {
                    e.shared_cache.insert(key, exec);
                    const cached = e.shared_cache.find(key).?;
                    e.stats.shared_captures += 1;
                    try cached.launchOn(e.stream);
                } else |err| {
                    if (!e.shared_capture_warned) {
                        std.log.warn("Nemotron shared graph capture failed: {s}; shared-window graphs disabled for this engine (eager windows from now on)", .{@errorName(err)});
                        e.shared_capture_warned = true;
                    }
                    e.shared_graphs_enabled = false;
                    try e.forward(null).windowSegs(parts_f[0..parts.len]);
                }
            } else {
                try e.forward(null).windowSegs(parts_f[0..parts.len]);
            }
        } else {
            try e.forward(null).windowSegs(parts_f[0..parts.len]);
        }
        if (e.shared_stage_enabled) {
            try e.ops().sharedGather(
                e.shared_stage.ptr,
                stage_hdr_dev + @as(u64, stage_sampled_off * 4),
                stage_hdr_dev + @as(u64, stage_rows_off * 4),
                parts.len,
                window_words,
                pin_sampled,
            );
            try e.ops().download(std.mem.sliceAsBytes(host[0 .. parts.len * window_words]), e.shared_stage.ptr);
        } else {
            for (parts, 0..) |p, k| try e.ops().download(std.mem.sliceAsBytes(host[k * window_words + pin_sampled ..][0..p.rows]), views[k].sampled);
        }
        try e.sampled_ready.record(e.stream);
        for (parts) |p| {
            e.bind(p.seq);
            e.parity ^= 1;
            e.rows = p.rows;
        }
    }

    /// Part k's drawn ids from the last shared window (row r: the token at its position + r + 1).
    pub fn sharedTokens(e: *Engine, k: usize, rows: usize) ![]const u32 {
        try e.sampled_ready.synchronize();
        return e.pinned.slice(u32)[pin_shared + k * window_words + pin_sampled ..][0..rows];
    }

    /// The window's meta row as the kernels read it: position, buffer parity, previous keep, a spare word.
    fn metaRow(e: *const Engine) [4]u32 {
        return .{ @intCast(e.pos), @intCast(e.parity), @intCast(e.prev_keep), 0 };
    }

    /// Engine.tokens: the last window's sampled ids (row r: the token at position pos + r + 1).
    pub fn tokens(e: *Engine) ![]const u32 {
        try e.sampled_ready.synchronize();
        return e.pinned.slice(u32)[pin_sampled..][0..e.rows];
    }

    /// Engine.commit: keep the first `keep` rows of the last window.
    pub fn commit(e: *Engine, keep: usize) !void {
        if (keep < 1 or keep > e.rows) return error.BadKeep;
        e.pos += keep;
        e.prev_keep = keep;
    }

    /// The first serial window's inputs for the device-fed rounds: meta row and token.
    pub fn upload(e: *Engine, token: u32) !void {
        try e.copied.synchronize();
        const host = e.pinned.slice(u32);
        host[pin_meta..][0..4].* = e.metaRow();
        host[pin_ids] = token;
        try e.ops().upload(e.b.meta, std.mem.sliceAsBytes(host[pin_meta..][0..4]));
        try e.ops().upload(e.b.ids, std.mem.sliceAsBytes(host[pin_ids..][0..1]));
        try e.copied.record(e.stream);
    }

    /// The token a serial round wrote for `position` (visible once that round's event has completed).
    pub fn written(e: *const Engine, position: usize) u32 {
        const p: *volatile u32 = &e.history.slice(u32)[position];
        return p.*;
    }

    /// One serial window of `token` at the current position; returns its sampled token and commits it.
    pub fn step(e: *Engine, token: u32, dump: ?*Dump) !u32 {
        try e.verify(&.{token}, 1, dump);
        const tok = (try e.tokens())[0];
        try e.commit(1);
        return tok;
    }
};

pub fn seconds(io: std.Io, since: std.Io.Timestamp) f64 {
    const now = std.Io.Clock.awake.now(io);
    return @as(f64, @floatFromInt(now.toNanoseconds() - since.toNanoseconds())) / 1e9;
}

test "EXL3 pack setting: detect, auto, off values and a file named experts" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "experts", .default_dir);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try std.testing.expect((try resolveExl3Pack(a, io, dir, null, null)) == null);
    try std.testing.expectEqualStrings("environment-pack", (try resolveExl3Pack(a, io, dir, "environment-pack", "off")).?);

    const metadata = try tmp.dir.createFile(io, "experts/exl3_experts.json", .{});
    metadata.close(io);
    const expected = try std.fs.path.join(a, &.{ dir, "experts" });
    defer a.free(expected);
    const auto = (try resolveExl3Pack(a, io, dir, null, null)).?;
    defer a.free(auto);
    try std.testing.expectEqualStrings(expected, auto);
    const auto_setting = (try resolveExl3Pack(a, io, dir, null, "auto")).?;
    defer a.free(auto_setting);
    try std.testing.expectEqualStrings(expected, auto_setting);

    // an explicit option path wins over an off or path environment value
    try std.testing.expectEqualStrings("explicit", (try resolveExl3Pack(a, io, dir, "explicit", "off")).?);
    try std.testing.expectEqualStrings("explicit", (try resolveExl3Pack(a, io, dir, "explicit", "/some/pack")).?);

    // the identity control: detection supplies the path and the ownership, and that is the flag init sets
    var c: Config = undefined;
    const auto_choice = packChoice(null, null, auto);
    c.exl3_pack = auto_choice.path != null;
    try std.testing.expect(auto_choice.path != null);
    try std.testing.expect(auto_choice.owned != null); // an auto-detected path is the engine's to free
    try std.testing.expect(c.exl3_pack);
    const env_only = try resolveExl3Pack(a, io, dir, null, "environment-pack");
    try std.testing.expectEqualStrings("environment-pack", env_only.?);
    const env_choice = packChoice(null, "environment-pack", env_only);
    try std.testing.expect(env_choice.path != null);
    try std.testing.expect(env_choice.owned == null); // an environment path belongs to the caller
    for ([_][]const u8{ "0", "off", "" }) |raw| {
        const chosen = try resolveExl3Pack(a, io, dir, null, raw);
        const off = packChoice(null, raw, chosen);
        c.exl3_pack = off.path != null;
        try std.testing.expect(chosen == null);
        try std.testing.expect(off.owned == null);
        try std.testing.expect(!c.exl3_pack);
    }

    // a regular file named experts does not make a pack, and neither does a directory named exl3_experts.json
    try tmp.dir.createDir(io, "plain", .default_dir);
    const plain = try tmp.dir.realPathFileAlloc(io, "plain", a);
    defer a.free(plain);
    const plain_file = try tmp.dir.createFile(io, "plain/experts", .{});
    plain_file.close(io);
    try std.testing.expect((try resolveExl3Pack(a, io, plain, null, null)) == null);
    try tmp.dir.createDirPath(io, "odd/experts/exl3_experts.json");
    const odd = try tmp.dir.realPathFileAlloc(io, "odd", a);
    defer a.free(odd);
    try std.testing.expect((try resolveExl3Pack(a, io, odd, null, null)) == null);

    // a symlink to a regular file is the pack file too
    try tmp.dir.createDirPath(io, "linked/experts");
    const real = try tmp.dir.createFile(io, "linked/experts/real.json", .{});
    real.close(io);
    tmp.dir.symLink(io, "real.json", "linked/experts/exl3_experts.json", .{}) catch |err| {
        if (err == error.PermissionDenied and builtin.os.tag == .windows) return error.SkipZigTest;
        return err;
    };
    const linked = try tmp.dir.realPathFileAlloc(io, "linked", a);
    defer a.free(linked);
    const linked_expected = try std.fs.path.join(a, &.{ linked, "experts" });
    defer a.free(linked_expected);
    const linked_pack = (try resolveExl3Pack(a, io, linked, null, null)).?;
    defer a.free(linked_pack);
    try std.testing.expectEqualStrings(linked_expected, linked_pack);
}
