//! Nemotron's CUDA engine, MTP head and lane backend behind the native family interface.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const state = @import("cuda_state.zig");
const Head = @import("cuda_mtp.zig").Head;
const Lanes = @import("cuda_lanes.zig").Cuda;
const lone = @import("cuda_lone.zig");
const reuse = @import("cuda_reuse.zig");
const pages_mod = @import("cuda_pages.zig");
const kv = @import("core").kv_pool;
const ck = core.checkpoint;
const st = core.safetensors;

pub const snap_bytes = reuse.bytes;
pub const snap_save = reuse.save;
pub const snap_restore = reuse.restore;
pub const snap_drop = reuse.drop;
pub const snap_slots = reuse.slots; // the snapshot slots it makes come out of the cache's budget
pub const snap_place = reuse.place; // device or host states, as the native host finds the cache fits on the card
pub const kept_states = reuse; // their shape, a blank one and copies out and in, for the disk (--learn-conversations)
const core = @import("core");

/// Sliding Weights' learner (--slide): lessons change the weights this engine's lanes decode with.
pub const slide = @import("cuda_slide.zig");

pub const model_type = "nemotron_h";
pub const explains_open = true; // explain() words open refusals too (--vision on a checkpoint without a tower)
/// Nemotron 3.5 Bolt's config: the language model under llm_config, beside its vision tower's.
pub const also_model_types: []const []const u8 = &.{"nemotron_h_omni"};
pub const formats: []const []const u8 = &.{ "mlx-q4g64", "modelopt-nvfp4", "modelopt-ggml" };
pub const default_context: i64 = engine.default_context;
pub const max_segments: u32 = @import("cuda_segments.zig").MAX;
pub const prompt_rows: u32 = state.pass_rows;
pub const window_rows: u32 = state.max_rows; // a request's last verify window: its pages hold that many rows past it
pub const max_drafts: u32 = @import("cuda_mtp.zig").max_chain; // Super's; open refuses more than a checkpoint's window holds

pub const Options = struct { context: usize, drafts: bool, segments: usize = 1, slide: bool = false, vision: ?vision.Limits = null, precision: ?@import("config.zig").Precision = null, mtp_drafts: ?u32 = null, mtp_confidence: ?f64 = null };
pub const vision = @import("cuda_vision.zig");

/// Thinking budgets the lone driver takes (cuda_lone.zig): above it, the stream goes to the lane core before its cut.
pub const lone_min_budget = @import("cuda_lone.zig").min_budget;

/// Nanoseconds a reply's background pass waits for the next request first: its first chunk holds the GPU.
pub const warm_quiet: u64 = 150 * std.time.ns_per_ms;

/// A lone drafted stream's own driver: decodes it until it finishes (false) or `yield` hands it over (true).
pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;

/// What the native server drives: the lane backend, the facts its round loop reads, and how to free it.
pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    /// Device bytes each admitted stream allocates for its own sequence (caches, state, head caches).
    stream_bytes: usize,
    /// Streams that allocate nothing: the first takes the engine's own sequence, whose buffers the graphs hold.
    free_streams: u32 = 1,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    lone: ?LoneRun = null, // called with `ctx`; null: every stream in the lane core
    target: *reuse.Target, // the prompt cache copies this engine (cuda_reuse.zig)
    learns: ?*engine.Engine = null, // --slide: the engine its learner trains, whose sites it attached at load
    learn_bytes: usize = 0, // --slide: what its trainer allocates at the first lesson, kept out of the streams' room
    vision: ?*vision.Vision = null, // --vision: the tower the server's image requests reach
    taps: []const u32 = &.{}, // the rows a recorder may ask `backend` for (empty: none)
    host_snaps: bool = false, // a discrete card: prompt states go to pinned host memory when the cache does not fit
    /// The other streams' memory as one pool of KV pages (null: each allocates a window at its prefill).
    layout: ?kv.Layout = null,
    /// One kept snapshot's slot (its Mamba states).
    snap_bytes: usize,
};

pub fn benchmark(p: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
    const own: *Owned = @ptrCast(@alignCast(p));
    return .{ .ranks = if (own.e.tp) |g| @intCast(g.world) else 1, .group = own.e.benchmark_group };
}

/// The pool behind the engine's own sequence: `streams` paged sequences and `pages` KV pages, made now.
pub fn attach(p: *anyopaque, streams: u32, pages: usize) !void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.pages = try pages_mod.Pages.init(own.gpa, own.e, streams, pages);
    own.e.free_after_attach = engine.freeBytes(own.e, "after attach");
    own.lanes.pages = own.pages;
    own.lanes.paged_only = paging() == .all and streams > 0; // --parallel 1 has no paged stream: its own serves
    memoryParts(own, streams, pages);
    try checkFloor(own);
}

const MemoryParts = struct {
    device_total: u64,
    free_before_load: u64,
    free_after_load: u64,
    free_after_open: u64,
    free_after_attach: u64,
    backbone: u64,
    experts: u64,
    mtp: u64,
    draft_head: u64,
    exl3_scratch: u64,
    kv_pool: u64,
    kv_pages: usize,
    page_bytes: u64,
    page_tokens: u32,
    streams: u32,
    stream_fixed: u64,
    engine_own_window: u64,
    context: usize,
};

pub const Floor = struct { avail: u64, free: u64 };
pub const MemReading = struct { avail: u64, free: u64 };

pub fn floorSetting(raw: ?[]const u8) !?Floor {
    const value = raw orelse return .{ .avail = 3 << 30, .free = 2 << 30 };
    if (std.mem.eql(u8, value, "0")) return null;
    var parts = std.mem.splitScalar(u8, value, ',');
    const avail_text = parts.next() orelse return invalidMemFloor(value);
    const free_text = parts.next() orelse return invalidMemFloor(value);
    if (parts.next() != null) return invalidMemFloor(value);
    if (!decimalGiB(avail_text) or !decimalGiB(free_text)) return invalidMemFloor(value);
    const avail_gib = std.fmt.parseFloat(f64, avail_text) catch return invalidMemFloor(value);
    const free_gib = std.fmt.parseFloat(f64, free_text) catch return invalidMemFloor(value);
    const max_gib = @as(f64, @floatFromInt(std.math.maxInt(u64))) / @as(f64, 1 << 30);
    if (!std.math.isFinite(avail_gib) or !std.math.isFinite(free_gib) or avail_gib < 0 or free_gib < 0 or avail_gib >= max_gib or free_gib >= max_gib) return invalidMemFloor(value);
    return .{ .avail = @intFromFloat(avail_gib * @as(f64, 1 << 30)), .free = @intFromFloat(free_gib * @as(f64, 1 << 30)) };
}

fn decimalGiB(text: []const u8) bool {
    if (text.len == 0) return false;
    var dot = false;
    var digit = false;
    for (text) |byte| {
        if (byte >= '0' and byte <= '9') {
            digit = true;
        } else if (byte == '.' and !dot) {
            dot = true;
        } else return false;
    }
    return digit and text[0] != '.' and text[text.len - 1] != '.';
}

fn invalidMemFloor(value: []const u8) error{InvalidMemFloor} {
    var buf: [264]u8 = undefined;
    if (!builtin.is_test) std.log.err("TF_NEMOTRON_MEM_FLOOR must be 0 or non-negative GiB values A,F, got {s}", .{shown(&buf, value)});
    return error.InvalidMemFloor;
}

pub fn parseMemReading(text: []const u8) ?MemReading {
    var avail: ?u64 = null;
    var free: ?u64 = null;
    var rows = std.mem.tokenizeScalar(u8, text, '\n');
    while (rows.next()) |row| {
        var words = std.mem.tokenizeAny(u8, row, ": \t");
        const key = words.next() orelse continue;
        const is_avail = std.mem.eql(u8, key, "MemAvailable");
        if (!is_avail and !std.mem.eql(u8, key, "MemFree")) continue;
        const kib = std.fmt.parseInt(u64, words.next() orelse return null, 10) catch return null;
        if (!std.mem.eql(u8, words.next() orelse return null, "kB") or words.next() != null) return null;
        const bytes = std.math.mul(u64, kib, 1024) catch return null;
        if (is_avail) {
            if (avail != null) return null;
            avail = bytes;
        } else {
            if (free != null) return null;
            free = bytes;
        }
    }
    return .{ .avail = avail orelse return null, .free = free orelse return null };
}

/// A /proc file's text, streamed: procfs reports size 0.
fn procText(a: std.mem.Allocator, io: std.Io, path: []const u8) ?[]u8 {
    var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var r = file.readerStreaming(io, &buf);
    return r.interface.allocRemaining(a, .limited(1 << 20)) catch null;
}

const default_proc_text = procText;
/// The OS's /proc reader, as the floor checks take it; a fixture supplies its own.
const FloorHost = struct {
    pub const procText = default_proc_text;
};

fn readMemFor(comptime Host: type, a: std.mem.Allocator, io: std.Io) ?MemReading {
    const text = Host.procText(a, io, "/proc/meminfo") orelse return null;
    defer a.free(text);
    return parseMemReading(text);
}

fn readMem(a: std.mem.Allocator, io: std.Io) ?MemReading {
    return readMemFor(FloorHost, a, io);
}

const meminfo_unreadable = "nemotron memory floor: cannot read /proc/meminfo; refusing (TF_NEMOTRON_MEM_FLOOR=0 turns it off)";

/// The runtime floor: fail-closed at start-up, then checked before admitting a request. While
/// other streams run, a request below the floor is deferred. An idle engine admits the head
/// request: the pool is preallocated, so that request adds no large allocation.
fn checkFloor(own: *Owned) !void {
    return checkFloorFor(FloorHost, own.gpa, own.io, own.floor);
}

/// The floor check with its /proc reader supplied by a fixture.
pub fn checkFloorFor(comptime Host: type, a: std.mem.Allocator, io: std.Io, floor: ?Floor) !void {
    const need = floor orelse return;
    const reading = readMemFor(Host, a, io) orelse {
        if (!builtin.is_test) std.log.err(meminfo_unreadable, .{});
        return error.MemoryFloor;
    };
    if (reading.avail < need.avail or reading.free < need.free) {
        logStartupFloor(reading, need);
        return error.MemoryFloor;
    }
}

fn logStartupFloor(reading: MemReading, floor: Floor) void {
    if (!builtin.is_test) std.log.err("nemotron memory floor: MemAvailable {d:.2} GiB, MemFree {d:.2} GiB; the floor is {d:.2} / {d:.2} GiB", .{ @as(f64, @floatFromInt(reading.avail)) / @as(f64, 1 << 30), @as(f64, @floatFromInt(reading.free)) / @as(f64, 1 << 30), @as(f64, @floatFromInt(floor.avail)) / @as(f64, 1 << 30), @as(f64, @floatFromInt(floor.free)) / @as(f64, 1 << 30) });
}

fn logFloorBlocked(own: *Owned, floor: Floor, reading: ?MemReading) void {
    const now: i128 = @intCast(std.Io.Clock.awake.now(own.io).toNanoseconds());
    if (own.mem_warned_at) |last| if (now - last < 10 * std.time.ns_per_s) return;
    own.mem_warned_at = now;
    const r = reading orelse {
        std.log.warn(meminfo_unreadable, .{});
        return;
    };
    std.log.warn("nemotron memory floor: MemAvailable {d:.2} GiB, MemFree {d:.2} GiB; the floor is {d:.2} / {d:.2} GiB", .{ @as(f64, @floatFromInt(r.avail)) / @as(f64, 1 << 30), @as(f64, @floatFromInt(r.free)) / @as(f64, 1 << 30), @as(f64, @floatFromInt(floor.avail)) / @as(f64, 1 << 30), @as(f64, @floatFromInt(floor.free)) / @as(f64, 1 << 30) });
}

fn memoryPartsJson(gpa: std.mem.Allocator, report: MemoryParts) ![]u8 {
    return std.json.Stringify.valueAlloc(gpa, report, .{});
}

fn memoryParts(own: *Owned, streams: u32, pages: usize) void {
    memoryPartsInner(own, streams, pages) catch |err| {
        if (!builtin.is_test) std.log.err("nemotron memory parts: {s}", .{@errorName(err)});
    };
}

fn memoryPartsInner(own: *Owned, streams: u32, pages: usize) !void {
    const e = own.e;
    const page_bytes = e.pageBytes();
    const page_layout = pages_mod.layout(e);
    const scratch = try state.exl3ScratchBytes(e.c);
    const report: MemoryParts = .{
        .device_total = e.device_total,
        .free_before_load = e.free_before_load,
        .free_after_load = e.free_after_load,
        .free_after_open = e.free_after_open,
        .free_after_attach = e.free_after_attach,
        .backbone = e.w.backbone_bytes,
        .experts = e.w.experts_bytes,
        .mtp = e.w.mtp_bytes,
        .draft_head = e.w.draft_head_bytes,
        .exl3_scratch = @intCast(scratch),
        .kv_pool = @as(u64, @intCast(pages)) * page_bytes,
        .kv_pages = pages,
        .page_bytes = page_bytes,
        .page_tokens = @as(u32, state.chunk_keys),
        .streams = streams + 1,
        .stream_fixed = @as(u64, @intCast(page_layout.fixed_bytes)) * @as(u64, streams),
        .engine_own_window = if (own.lanes.paged_only) 0 else @as(u64, @intCast(e.seqBytes())),
        .context = e.context,
    };
    const json = try memoryPartsJson(own.gpa, report);
    defer own.gpa.free(json);
    std.log.info("nemotron memory parts {s}", .{json});
}

/// Whether a request's caches fit now (the lane host's admission, on its engine thread).
pub fn fits(p: *anyopaque, prompt: u32, max_tokens: u32) bool {
    const own: *Owned = @ptrCast(@alignCast(p));
    if (own.floor) |floor| {
        const now: i128 = @intCast(std.Io.Clock.awake.now(own.io).toNanoseconds());
        if (own.mem_checked_at == null or now - own.mem_checked_at.? >= 500 * std.time.ns_per_ms) {
            own.mem_checked_at = now;
            own.mem_reading = readMem(own.gpa, own.io);
        }
        const reading = own.mem_reading orelse {
            logFloorBlocked(own, floor, null);
            return false;
        };
        if (reading.avail < floor.avail or reading.free < floor.free) {
            logFloorBlocked(own, floor, reading);
            return false;
        }
    }
    return own.lanes.fits(prompt, max_tokens);
}

/// The pool the lane host's ledger admits this family's promises by (#1943).
pub fn ledgerPool(p: *anyopaque) ?*kv.Pool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return if (own.pages) |pg| &pg.pool else null;
}

/// The first shard, index or config.json in `dir` that a write in place would reach through a link, or null.
pub fn linked(arena: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]const u8 {
    return core.shard_edit.linked(arena, io, dir);
}

/// A shared expert's projection config.json keeps unquantized, as an earlier release's lessons left it, or null.
pub fn plainShared(arena: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]const u8 {
    return core.shard_edit.plainShared(arena, io, dir);
}

const Owned = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    e: *engine.Engine,
    head: ?*Head,
    lanes: Lanes,
    target: reuse.Target,
    carve: ?*cuda.Carveout,
    living: ?@import("cuda_sites.zig").Sites = null,
    taps: [1]u32 = undefined,
    pages: ?*pages_mod.Pages = null,
    pool_tokens: usize = 0,
    floor: ?Floor = null,
    mem_checked_at: ?i128 = null,
    mem_reading: ?MemReading = null,
    mem_warned_at: ?i128 = null,
};

/// Own-sequence graphs support both draw modes; drafting also captures the head.
pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (std.c.getenv("TF_NEMOTRON_RANK")) |r| if (!std.mem.eql(u8, std.mem.span(r), "0")) { // expert ranks never serve
        @import("cuda_worker.zig").serve(gpa, io, ctx, dir, o.precision) catch |err| {
            cuda.tp_watch.fail(@errorName(err)); // rank 0 stops with this rank's error
            std.log.err("expert rank stopped: {s}", .{@errorName(err)});
            std.c._exit(1); // a stream may still wait on rank 0: a normal exit would join it
        };
        std.process.exit(0);
    };
    const pool_tokens = try parsePoolTokens(core.profile.get(.TF_NEMOTRON_KV_POOL_TOKENS));
    const mem_floor = core.profile.get(.TF_NEMOTRON_MEM_FLOOR);
    const integrated = (try ctx.attribute(.integrated)) != 0;
    const floor = if (builtin.os.tag != .linux) nonlinux: {
        std.log.info("TF_NEMOTRON_MEM_FLOOR reads /proc/meminfo, so it is Linux-only; the floor is off", .{});
        break :nonlinux null;
    } else if (!integrated) discrete: {
        if (mem_floor != null) std.log.info("TF_NEMOTRON_MEM_FLOOR applies to unified memory only", .{});
        break :discrete null;
    } else try floorSetting(mem_floor);
    if (poolCapRefusal(pool_tokens, o.slide, kernels != null, paging())) |why| {
        std.log.err("TF_NEMOTRON_KV_POOL_TOKENS is unsupported with {s}", .{why});
        return error.KvPoolUnsupported;
    }
    const carve = try openCarveout(gpa, ctx);
    errdefer if (carve) |c| closeCarveout(gpa, c);
    const e = try engine.Engine.init(gpa, io, ctx, dir, kernels, .{ .context = o.context, .mtp = o.drafts, .graphs = true, .sampling = null, .segments = o.segments, .carveout = carve, .slide = o.slide, .vision = o.vision, .precision = o.precision });
    errdefer e.deinit();
    if (o.mtp_drafts) |n| if (n >= state.windowRows(e.c)) return error.DraftsPastWindow;
    // Bolt has no MTP weights; copy drafts use the lane core and the target's ordinary verify windows.
    const head_enabled = o.drafts and !e.c.bolt;
    const head: ?*Head = if (head_enabled) try Head.init(e) else null;
    errdefer if (head) |h| h.deinit();
    if (head) |h| try h.capture();
    if (!head_enabled) try e.captureWindows(); // the one-row window: Engine.init captures windows only when drafting
    // the sampled mode's sets: a placeholder rule now, each stream's own uploaded at its prefill
    try e.setSampling(.{ .seed = 0, .temperature = 1.0 });
    try e.captureWindows();
    if (head) |h| try h.capture();
    try e.setSampling(null);
    e.snap_host = false; // states on the device until the native host places them (snap_place)
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .io = io, .e = e, .head = head, .lanes = try Lanes.init(gpa, e, head), .target = .{ .e = e, .head = head }, .carve = carve, .pool_tokens = pool_tokens, .floor = floor };
    errdefer own.lanes.deinit();
    own.lanes.copy_drafts = o.drafts;
    own.lanes.mtp_drafts = o.mtp_drafts;
    own.lanes.mtp_confidence = o.mtp_confidence;
    own.living = try slide.loadLiving(gpa, io, e, dir); // before the lanes' costs are measured: they decode through it
    errdefer if (own.living) |*s| s.deinit();
    try own.lanes.measure(io, dir);
    own.taps = .{@import("cuda_lanes.zig").finalTap(e.c)};
    e.free_after_open = engine.freeBytes(e, "after open");
    try checkFloor(own);
    const layout = if (o.slide or e.k.triton != null or (paging() == .off and pool_tokens == 0)) null else pages_mod.layout(e);
    if (layout == null) {
        e.free_after_attach = e.free_after_open; // no pool attached
        memoryParts(own, 0, 0);
    }
    return .{
        .backend = own.lanes.backend(),
        .facts = own.lanes.facts(),
        .rows = own.lanes.facts().exact_width,
        .stream_bytes = e.seqBytes(),
        .ctx = own,
        .deinit = release,
        .target = &own.target,
        .lone = if (head != null) loneRun else null,
        .learns = if (o.slide) e else null,
        .learn_bytes = if (o.slide) @import("cuda_train.zig").Trainer.memory(e.c) else 0,
        .vision = e.vision,
        .taps = &own.taps,
        .host_snaps = e.k.discrete, // a card with its own memory may keep prompt states in the host's (GB10 shares one)
        .layout = layout,
        .snap_bytes = reuse.mambaBytes(e.c),
    };
}

/// What a learner over the loaded engine `p` learns into; `dir` must outlive it.
pub fn learnModel(p: *anyopaque, dir: []const u8) slide.Model {
    const own: *Owned = @ptrCast(@alignCast(p));
    return .{ .e = own.e, .dir = dir, .living = &own.living };
}

fn loneRun(p: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return lone.run(own.gpa, &own.lanes, s, .{ .ctx = hooks, .committed = committed, .yield = yield, .resumed = resumed });
}

/// A request this engine refuses, in words; null: none of its own.
pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    const narrow = cuda.qlinear.Affine4Kernels.max_rows; // the one window narrower than max_drafts + 1 rows
    return switch (err) {
        error.PromptTooLong => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.OutOfDeviceMemory => "the GPU had no memory left for this request's caches: retry once another request ends",
        error.VisionRefused => "--vision: this checkpoint has no image tower the CUDA engine reads (Nemotron Omni's RADIO); serve it without --vision",
        error.NoVision => "this server reads no images: start it with --vision",
        error.NemotronServedWithoutVision => "image inputs need the server started with --vision",
        error.PrecisionNotBuilt => "--precision checkpoint: NVIDIA's FP4 and FP8 math is built for Nemotron 3.5 Super VL's NVFP4 checkpoint so far; serve this one with --precision full",
        error.DraftsPastWindow => std.fmt.comptimePrint("--mtp-drafts: this checkpoint verifies windows of {d} rows, so a round drafts {d} at most; serve it with --mtp-drafts {d} or fewer", .{ narrow, narrow - 1, narrow - 1 }),
        error.CheckpointMathNeedsBlackwell => "--precision checkpoint: NVIDIA's FP4 math runs on Blackwell (compute capability 12.x); serve with --precision full",
        error.Exl3PackBinding => "TF_NEMOTRON_EXL3_PACK: this pack was written for another backbone's routers; use the pack written for this checkpoint",
        error.BadPack => "TF_NEMOTRON_EXL3_PACK: the pack's exl3_experts.json, index or tensors do not match this checkpoint's EXL3 format",
        error.KvPoolUnsupported => "TF_NEMOTRON_KV_POOL_TOKENS cannot be set with --slide, captured glue kernels or TF_KV_PAGES=0",
        error.InvalidKvPoolTokens => "TF_NEMOTRON_KV_POOL_TOKENS must be a non-negative integer of at most 12 digits",
        error.InvalidMemFloor => "TF_NEMOTRON_MEM_FLOOR must be 0 or non-negative GiB values A,F",
        error.MemoryFloor => "the host's MemAvailable or MemFree is below TF_NEMOTRON_MEM_FLOOR",
        else => null,
    };
}

fn release(p: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.lanes.deinit();
    if (own.pages) |x| x.deinit();
    if (own.living) |*s| s.deinit();
    if (own.head) |h| h.deinit();
    own.e.deinit();
    if (own.carve) |c| closeCarveout(own.gpa, c);
    own.gpa.destroy(own);
}

/// TF_CUDA_CARVEOUT=1: the display carveout KV planes go to first (cuda/carveout.zig); null when it is off.
fn openCarveout(gpa: std.mem.Allocator, ctx: *const cuda.Context) !?*cuda.Carveout {
    const bytes = (try cuda.carveout.requested(false, env("TF_CUDA_CARVEOUT"), env("TF_CUDA_CARVEOUT_MIB"))) orelse return null;
    const card: [*:0]const u8 = platform.c.getenv("TF_DRM_CARD") orelse cuda.carveout.default_card;
    const c = try gpa.create(cuda.Carveout);
    errdefer gpa.destroy(c);
    c.* = cuda.Carveout.open(ctx.d, card, bytes) catch |err| {
        std.log.err("display carveout of {d} MiB from {s}: {t} (needs nvidia_drm modeset=1, the card's device node and no display in use)", .{ bytes >> 20, card, err });
        return err;
    };
    std.log.info("display carveout: {d} MiB from {s}; KV planes go there first", .{ bytes >> 20, card });
    return c;
}

fn closeCarveout(gpa: std.mem.Allocator, c: *cuda.Carveout) void {
    c.close();
    gpa.destroy(c);
}

const Paging = enum { off, on, all };

/// TF_KV_PAGES: 0 gives every stream a window at its prefill, as before the pool; all puts every stream on pages.
fn paging() Paging {
    return pagingOf(core.profile.get(.TF_KV_PAGES));
}

fn pagingOf(raw: ?[]const u8) Paging {
    const v = raw orelse return .on;
    return if (std.mem.eql(u8, v, "0")) .off else if (std.mem.eql(u8, v, "all")) .all else .on;
}

/// Accepts only ASCII digits, at most 12: unset and `0` mean no pool cap, and N asks the planner for ceil(N / 512) pages.
fn parsePoolTokens(raw: ?[]const u8) !usize {
    const text = raw orelse return 0;
    if (text.len == 0 or text.len > 12) return invalidPoolTokens(text);
    for (text) |byte| {
        if (byte < '0' or byte > '9') return invalidPoolTokens(text);
    }
    return std.fmt.parseInt(usize, text, 10) catch return invalidPoolTokens(text);
}

fn invalidPoolTokens(text: []const u8) error{InvalidKvPoolTokens} {
    var buf: [264]u8 = undefined;
    std.log.warn("TF_NEMOTRON_KV_POOL_TOKENS must be a non-negative integer of at most 12 digits, got {s}", .{shown(&buf, text)});
    return error.InvalidKvPoolTokens;
}

/// The same bounded escaping the profile line uses: 64 bytes at most, controls as \xNN, then "...".
fn shown(buf: []u8, raw: []const u8) []const u8 {
    const limit = @min(raw.len, 64);
    var n: usize = 0;
    for (raw[0..limit]) |byte| {
        if (byte < 0x20 or byte > 0x7e) {
            if (n + 4 > buf.len) break;
            const hex = "0123456789abcdef";
            buf[n] = '\\';
            buf[n + 1] = 'x';
            buf[n + 2] = hex[byte >> 4];
            buf[n + 3] = hex[byte & 0xf];
            n += 4;
        } else {
            if (n + 1 > buf.len) break;
            buf[n] = byte;
            n += 1;
        }
    }
    if (raw.len > limit and n + 3 <= buf.len) {
        @memcpy(buf[n..][0..3], "...");
        n += 3;
    }
    return buf[0..n];
}

fn pageCount(tokens: usize) usize {
    return tokens / state.chunk_keys + @intFromBool(tokens % state.chunk_keys != 0);
}

/// The pool's page cap from the tokens `open` parsed once: unset or 0 gives 0 (no cap), N gives ceil(N / 512) pages.
pub fn poolPageCap(p: *anyopaque) !u64 {
    const own: *Owned = @ptrCast(@alignCast(p));
    return @intCast(pageCount(own.pool_tokens));
}

/// The profile override this engine detected without the environment (null: none).
pub fn detectedProfile(p: *anyopaque) ?core.profile.Detected {
    const own: *Owned = @ptrCast(@alignCast(p));
    if (own.e.exl3_pack_owned == null) return null;
    return .{ .name = "TF_NEMOTRON_EXL3_PACK", .value = "detected", .class = .arithmetic, .source = "model dir" };
}

/// Why the cap cannot work with this open (null: it can): sliding weights, captured glue or no pages at all.
fn poolCapRefusal(tokens: usize, slide_on: bool, captured: bool, mode: Paging) ?[]const u8 {
    if (tokens == 0) return null;
    if (slide_on) return "--slide";
    if (captured) return "captured glue kernels";
    if (mode == .off) return "TF_KV_PAGES=0";
    return null;
}

test "Nemotron pool tokens: empty, -1, overflow, 1_000, +5, 0 and 524288" {
    try std.testing.expectEqual(@as(usize, 0), try parsePoolTokens(null));
    for ([_][]const u8{ "", "-1", "9999999999999", "1_000", "+5" }) |raw|
        try std.testing.expectError(error.InvalidKvPoolTokens, parsePoolTokens(raw));
    try std.testing.expectEqual(@as(usize, 0), try parsePoolTokens("0"));
    try std.testing.expectEqual(@as(usize, 524288), try parsePoolTokens("524288"));
}

test "Nemotron pool cap refuses slide, captured glue and TF_KV_PAGES=0" {
    try std.testing.expect(poolCapRefusal(0, true, true, .off) == null);
    try std.testing.expectEqualStrings("--slide", poolCapRefusal(1, true, false, .on).?);
    try std.testing.expectEqualStrings("captured glue kernels", poolCapRefusal(1, false, true, .on).?);
    try std.testing.expectEqualStrings("TF_KV_PAGES=0", poolCapRefusal(1, false, false, .off).?);
    try std.testing.expect(poolCapRefusal(1, false, false, .all) == null);
}

test "Nemotron memory parts JSON shape" {
    const report: MemoryParts = .{
        .device_total = 1,
        .free_before_load = 2,
        .free_after_load = 3,
        .free_after_open = 4,
        .free_after_attach = 5,
        .backbone = 5,
        .experts = 6,
        .mtp = 7,
        .draft_head = 8,
        .exl3_scratch = 9,
        .kv_pool = 10,
        .kv_pages = 11,
        .page_bytes = 12,
        .page_tokens = 13,
        .streams = 14,
        .stream_fixed = 15,
        .engine_own_window = 16,
        .context = 17,
    };
    const json = try memoryPartsJson(std.testing.allocator, report);
    defer std.testing.allocator.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    const keys = [_][]const u8{
        "device_total",   "free_before_load", "free_after_load", "free_after_open", "free_after_attach", "backbone", "experts",
        "mtp",            "draft_head",       "exl3_scratch",    "kv_pool",            "kv_pages",   "page_bytes",
        "page_tokens",    "streams",          "stream_fixed",    "engine_own_window",  "context",
    };
    for (keys) |key| {
        const value = obj.get(key) orelse return error.MissingMemoryPart;
        try std.testing.expect(value == .integer);
    }
}

test "Nemotron paging: raw values preserve the original default-on expression" {
    const values = [_]?[]const u8{ null, "", "0", "all", "on", "off", "auto", "1", "00", "+0", "false", "ALL", " all ", "0\n", "-1", "256" };
    for (values) |raw| {
        const expected: Paging = if (raw) |v|
            (if (std.mem.eql(u8, v, "0")) .off else if (std.mem.eql(u8, v, "all")) .all else .on)
        else
            .on;
        try std.testing.expectEqual(expected, pagingOf(raw));
    }
}

test "Nemotron paging: registered lookup preserves the native reader's live environment policy" {
    const raw = env("TF_KV_PAGES");
    const expected: @TypeOf(paging()) = if (raw) |v|
        (if (std.mem.eql(u8, v, "0")) .off else if (std.mem.eql(u8, v, "all")) .all else .on)
    else
        .on;
    try std.testing.expectEqual(expected, paging());
}

fn env(name: [:0]const u8) ?[]const u8 {
    return std.mem.span(platform.c.getenv(name) orelse return null);
}

/// The tensors this family loads; the early check uses the same vision switch as open().
pub fn tensorWeightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, vision_on: bool) !u64 {
    return weightBytesWith(a, io, dir, vision_on, core.profile.get(.TF_NEMOTRON_EXL3_PACK));
}

/// The weight bytes a profile value selects; a test passes it in so the environment cannot change the answer.
pub fn weightBytesWith(a: std.mem.Allocator, io: std.Io, dir: []const u8, vision_on: bool, raw: ?[]const u8) !u64 {
    const total = try core.checkpoint_weights.count(a, io, dir, vision_on);
    var bytes = total;
    switch (engine.packSetting(raw)) {
        .off => bytes = total,
        .path => |pack_dir| {
            bytes = try packBytesWith(a, io, dir, pack_dir, total);
        },
        .detect => {
            const detected = try detectedPackDir(a, io, dir);
            defer if (detected) |pack_dir| a.free(pack_dir);
            if (detected) |pack_dir| {
                bytes = try packBytesWith(a, io, dir, pack_dir, total);
            } else {
                bytes = total;
            }
        },
    }
    return bytes;
}

/// The detected pack directory, without the profile log `resolveExl3Pack` writes; owned by the caller.
fn detectedPackDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]u8 {
    const pack_dir = try std.fs.path.join(a, &.{ dir, "experts" });
    errdefer a.free(pack_dir);
    const meta_path = try std.fs.path.join(a, &.{ pack_dir, "exl3_experts.json" });
    defer a.free(meta_path);
    const stat = std.Io.Dir.cwd().statFile(io, meta_path, .{ .follow_symlinks = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => {
            a.free(pack_dir);
            return null;
        },
        else => return err,
    };
    if (stat.kind != .file) {
        a.free(pack_dir);
        return null;
    }
    return pack_dir;
}

fn packBytesWith(a: std.mem.Allocator, io: std.Io, dir: []const u8, pack_dir: []const u8, total: u64) !u64 {
    var bytes = total;
    bytes = std.math.sub(u64, bytes, try skippedBytes(a, io, dir)) catch return error.InvalidWeightMap;
    bytes = try std.math.add(u64, bytes, try packBytes(a, io, pack_dir));
    bytes = try std.math.add(u64, bytes, try mtpBytes(a, io, dir, pack_dir));
    return bytes;
}

fn addHeaderBytes(total: *u64, header: st.Metadata, predicate: *const fn ([]const u8) bool) !void {
    for (header.names.keys(), header.names.values()) |name, entry| {
        if (!predicate(name)) continue;
        total.* = try std.math.add(u64, total.*, entry.end - entry.begin);
    }
}

fn skipPackTensor(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mixer.shared_experts.") != null or std.mem.indexOf(u8, name, ".mixer.switch_mlp.") != null;
}

fn notMul1(name: []const u8) bool {
    return !std.mem.endsWith(u8, name, ".mul1");
}

pub fn skippedBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const paths = try ck.shardFiles(a, io, dir);
    defer ck.freeShardFiles(a, paths);
    var total: u64 = 0;
    for (paths) |path| {
        var header = try st.Metadata.read(a, io, path);
        defer header.deinit();
        try addHeaderBytes(&total, header, skipPackTensor);
    }
    return total;
}

pub fn packBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const index_path = try std.fs.path.join(a, &.{ dir, "experts.safetensors.index.json" });
    defer a.free(index_path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, index_path, a, .limited(1 << 26));
    defer a.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidWeightMap;
    const map_value = parsed.value.object.get("weight_map") orelse return error.InvalidWeightMap;
    if (map_value != .object) return error.InvalidWeightMap;
    var files: std.StringHashMapUnmanaged(void) = .empty;
    defer files.deinit(a);
    var iter = map_value.object.iterator();
    while (iter.next()) |entry| {
        if (entry.value_ptr.* != .string) return error.InvalidWeightMap;
        try files.put(a, entry.value_ptr.string, {});
    }
    var total: u64 = 0;
    var file_iter = files.iterator();
    while (file_iter.next()) |file| {
        const path = try std.fs.path.join(a, &.{ dir, file.key_ptr.* });
        defer a.free(path);
        var header = try st.Metadata.read(a, io, path);
        defer header.deinit();
        try addHeaderBytes(&total, header, notMul1);
    }
    return total;
}

fn mtpBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, pack_dir: []const u8) !u64 {
    const path = try std.fs.path.join(a, &.{ dir, "mtp-4bit.safetensors" });
    defer a.free(path);
    _ = std.Io.Dir.cwd().statFile(io, path, .{ .follow_symlinks = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return 0,
        else => return err,
    };
    var skip_switch = false;
    const meta_path = try std.fs.path.join(a, &.{ pack_dir, "exl3_experts.json" });
    defer a.free(meta_path);
    const meta_text = try std.Io.Dir.cwd().readFileAlloc(io, meta_path, a, .limited(1 << 26));
    defer a.free(meta_text);
    const meta_json = try std.json.parseFromSlice(std.json.Value, a, meta_text, .{});
    defer meta_json.deinit();
    const layers = if (meta_json.value == .object) meta_json.value.object.get("mtp_layers") else null;
    skip_switch = layers != null and layers.? == .array and layers.?.array.items.len == 1 and layers.?.array.items[0] == .integer and layers.?.array.items[0].integer == 1;
    var header = try st.Metadata.read(a, io, path);
    defer header.deinit();
    var total: u64 = 0;
    for (header.names.keys(), header.names.values()) |name, entry| {
        if (skip_switch and std.mem.indexOf(u8, name, "layers.1.mixer.switch_mlp.") != null) continue;
        if (skip_switch and std.mem.startsWith(u8, name, "layers.1.mixer.") and skipPackTensor(name)) continue;
        total = try std.math.add(u64, total, entry.end - entry.begin);
    }
    return total;
}
