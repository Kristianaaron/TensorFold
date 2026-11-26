//! Reviewed switch metadata and environment-first lookup; stable leaves every existing family default intact.
const std = @import("std");

pub const Profile = enum { stable };
pub const Class = enum { identical, arithmetic, experimental, debug };
/// A value a family detected at load, not one an environment variable supplied.
pub const Detected = struct {
    name: [:0]const u8,
    value: []const u8,
    class: Class,
    /// Where the family found it, e.g. the model's pack directory.
    source: []const u8,
};
pub const Switch = enum {
    TF_QWEN_KV_PAGES,
    TF_QWEN_KV_PAGES_ALL,
    TF_QWEN_KV_SHARE,
    TF_GLM_KV_SHARE,
    TF_KV_SHARE,
    TF_FLASHNEXT_KV_PAGES,
    TF_FLASHNEXT_KV_PAGES_ALL,
    TF_KV_PAGES,
    TF_NEMOTRON_WIDE_WINDOW,
    TF_NEMOTRON_SHARED_GRAPHS,
    TF_NEMOTRON_SHARED_STAGE,
    TF_NEMOTRON_PREFILL_STEP,
    TF_NEMOTRON_EXL3_NT4,
    TF_GLM_KV_HOST,
    TF_GLM_KV_HOST_SHARED,
    TF_GLM_COPYRO,
    TF_GLM_COPYRO_STORE,
    TF_GLM_1SPARK_COSTS,
    TF_GLM_ECF8,
    TF_NEMOTRON_EXL3_PACK,
    TF_NEMOTRON_KV_POOL_TOKENS,
    TF_NEMOTRON_MEM_FLOOR,
};
pub const Syntax = enum { count, one, auto };
pub const Entry = struct {
    id: Switch,
    /// When present, these exact values alone differ from the family default; otherwise use syntax.
    report_values: ?[]const []const u8 = null,
    families: []const []const u8,
    backend: []const u8 = "cuda",
    class: Class,
    effect: []const u8,
    evidence: []const u8,
    syntax: Syntax = .count,
    stable: ?[:0]const u8 = null,
    /// An absent environment value can still differ from the default: a family hook detects this switch at load.
    detected_from: ?[]const u8 = null,

    pub fn name(e: Entry) [:0]const u8 {
        return @tagName(e.id);
    }

    pub fn applies(e: Entry, family: []const u8, backend: []const u8) bool {
        if (!std.mem.eql(u8, e.backend, backend)) return false;
        for (e.families) |f| if (std.mem.eql(u8, f, family)) return true;
        return false;
    }

    pub fn differs(e: Entry, raw: []const u8) bool {
        if (e.report_values) |values| {
            for (values) |v| if (std.mem.eql(u8, raw, v)) return true;
            return false;
        }
        return switch (e.syntax) {
            .one => std.mem.eql(u8, raw, "1"),
            .count => (std.fmt.parseInt(usize, raw, 10) catch return true) != 0,
            .auto => !std.mem.eql(u8, raw, "auto"),
        };
    }
};

const qwen: []const []const u8 = &.{ "qwen3_5", "qwen3_5_moe" };
const flash: []const []const u8 = &.{"qwen4_exp"};

pub const entries = [_]Entry{
    .{ .id = .TF_QWEN_KV_PAGES, .families = qwen, .class = .identical, .effect = "KV pool page size; memory and workload tradeoffs", .evidence = "#1357" },
    .{ .id = .TF_QWEN_KV_PAGES_ALL, .families = qwen, .class = .debug, .syntax = .one, .effect = "Put the engine's own stream on pages too", .evidence = "#1357" },
    .{ .id = .TF_QWEN_KV_SHARE, .families = qwen, .class = .identical, .effect = "Keep prompt pages and bounded recurrent snapshots", .evidence = "#1357" },
    .{ .id = .TF_GLM_KV_SHARE, .families = &.{"glm5_next"}, .class = .identical, .effect = "Keep prompt states on pool pages; requires TF_KV_PAGES", .evidence = "#1510" },
    .{ .id = .TF_KV_SHARE, .families = &.{ "gemma4", "gemma4_unified", "kolibri1", "spark2_5" }, .class = .identical, .effect = "Keep prompt states over the core KV pool", .evidence = "#1657" },
    .{ .id = .TF_FLASHNEXT_KV_PAGES, .families = flash, .class = .experimental, .effect = "KV pool page size; fast-profile qualification pending", .evidence = "#1660" },
    .{ .id = .TF_FLASHNEXT_KV_PAGES_ALL, .families = flash, .class = .debug, .syntax = .one, .effect = "Put every stream on pool pages for checks", .evidence = "#1660" },
    .{ .id = .TF_KV_PAGES, .families = &.{"glm5_next"}, .class = .identical, .syntax = .auto, .effect = "GLM KV pool pages; auto from two ranks with BF16, windows with FP8", .evidence = "#1322" },
    .{ .id = .TF_KV_PAGES, .families = &.{ "nemotron_h", "nemotron_h_omni" }, .class = .identical, .report_values = &.{ "0", "all" }, .effect = "Nemotron KV pool pages by default; exact 0 disables, exact all pages every stream", .evidence = "#781" },
    .{ .id = .TF_NEMOTRON_WIDE_WINDOW, .families = &.{"nemotron_h"}, .class = .identical, .report_values = &.{"0"}, .effect = "Disable non-latent 32-row windows; replies are unchanged", .evidence = "local package z-rows" },
    .{ .id = .TF_NEMOTRON_SHARED_GRAPHS, .families = &.{ "nemotron_h", "nemotron_h_omni" }, .class = .identical, .report_values = &.{"1"}, .effect = "Nemotron shared verify windows replay CUDA graphs; replies are unchanged", .evidence = "infer-kj-e16-graphs" },
    .{ .id = .TF_NEMOTRON_SHARED_STAGE, .families = &.{ "nemotron_h", "nemotron_h_omni" }, .class = .identical, .report_values = &.{"1"}, .effect = "Nemotron shared verify windows batch H2D/D2H into one staged upload and one download; replies are unchanged", .evidence = "infer-kj-e16-hostgap" },
    .{ .id = .TF_NEMOTRON_PREFILL_STEP, .families = &.{ "nemotron_h", "nemotron_h_omni" }, .class = .identical, .report_values = &.{"1"}, .effect = "Nemotron CUDA prompts fill a chunk a call between decode rounds; replies are unchanged", .evidence = "infer-kj-e16-prefill-step" },
    .{ .id = .TF_NEMOTRON_EXL3_NT4, .families = &.{ "nemotron_h", "nemotron_h_omni" }, .class = .identical, .report_values = &.{"1"}, .effect = "Nemotron EXL3 grouped decode uses 4-tile compact-epilogue kernel for higher SM occupancy; bits are identical", .evidence = "infer-kj-e16-exl3-nt4" },
    .{ .id = .TF_GLM_KV_HOST, .families = &.{"glm5_next"}, .class = .identical, .syntax = .one, .effect = "Keep the DSA layers' latent rows on pinned host pages", .evidence = "#1795" },
    .{ .id = .TF_GLM_KV_HOST_SHARED, .families = &.{"glm5_next"}, .class = .identical, .syntax = .one, .effect = "One copy of those host pages across the ranks on one host", .evidence = "#1795" },
    .{ .id = .TF_GLM_COPYRO, .families = &.{"glm5_next"}, .class = .identical, .syntax = .one, .effect = "DFlash2 selector reranks top-16 candidates and overrides high-agreement spans with a host suffix store; target bits are identical", .evidence = "glm53-1spark-s5-copyro" },
    .{ .id = .TF_GLM_COPYRO_STORE, .families = &.{"glm5_next"}, .class = .identical, .syntax = .auto, .effect = "Persist cross-turn global CoPyro suffix store at PATH (checkpoint-digest guarded); target bits are identical", .evidence = "glm53-1spark-s5-store" },
    .{ .id = .TF_GLM_1SPARK_COSTS, .families = &.{"glm5_next"}, .class = .identical, .syntax = .one, .effect = "Use 1-Spark K1 EVICT verify cost table (94 ms base, 12.3 ms/row, or TF_GLM_COST_BASE_MS / TF_GLM_COST_ROW_MS); target bits are identical", .evidence = "glm53-1spark-s1-evict" },
    .{ .id = .TF_GLM_ECF8, .families = &.{"glm5_next"}, .class = .identical, .syntax = .one, .effect = "Losslessly compress eligible FP8_PB_WO backbone weights with 256-weight ECF8 warp tiles and unpack in registers during GEMV; bits are identical", .evidence = "glm53-1spark-s3-ecf8" },
    .{ .id = .TF_NEMOTRON_EXL3_PACK, .families = &.{ "nemotron_h", "nemotron_h_omni" }, .class = .arithmetic, .syntax = .auto, .effect = "EXL3 expert pack path changes Nemotron expert numerics", .evidence = "TensorFold local quant pack", .detected_from = "a pack in the model's experts/ directory when the option and environment are unset" },
    .{ .id = .TF_NEMOTRON_KV_POOL_TOKENS, .families = &.{ "nemotron_h", "nemotron_h_omni" }, .class = .identical, .effect = "Nemotron KV pool held at N tokens; start-up refuses if the budget cannot hold them", .evidence = "TensorFold local KV pool preset" },
    .{ .id = .TF_NEMOTRON_MEM_FLOOR, .families = &.{ "nemotron_h", "nemotron_h_omni" }, .class = .identical, .syntax = .auto, .effect = "GB10 serve guard: checked at start-up and fail-closed; defers new requests while other streams run, while an idle engine admits the head request because its pool is preallocated; 0 turns it off", .evidence = "TensorFold GB10 unified-memory serve guard" },
};

comptime {
    for (std.enums.values(Switch)) |id| {
        var found = false;
        for (entries) |e| if (e.id == id) {
            found = true;
        };
        if (!found) @compileError("Every profile switch needs a registry entry");
    }
    for (entries, 0..) |e, i| {
        if (e.stable != null) @compileError("The stable foundation must not supply new switch defaults");
        for (entries[0..i]) |previous| {
            if (previous.id != e.id) continue;
            for (e.families) |family| if (previous.applies(family, e.backend))
                @compileError("Profile switch rows must have disjoint family/backend scopes");
        }
    }
}

/// Rows for one variable share its lookup and stable default; reporting uses each row's family/backend scope.
pub fn entry(id: Switch) Entry {
    for (entries) |e| if (e.id == id) return e;
    unreachable;
}

/// A present environment value wins byte for byte, even empty, zero, or invalid for the family's parser.
pub fn resolve(profile: Profile, id: Switch, environment: ?[:0]const u8) ?[:0]const u8 {
    if (environment) |v| return v;
    return switch (profile) {
        .stable => entry(id).stable,
    };
}

/// The only served profile is stable; no global setting or environment mutation is needed to select it.
pub inline fn get(comptime id: Switch) ?[:0]const u8 {
    return value(.stable, id);
}

/// One switch's value for a profile chosen at runtime: the same environment-first rule as `get`.
pub fn value(profile: Profile, id: Switch) ?[:0]const u8 {
    const raw = std.c.getenv(entry(id).name());
    return resolve(profile, id, if (raw) |v| std.mem.span(v) else null);
}

/// The registry row a switch's environment name belongs to; null for a name the table does not cover.
pub fn registered(name: []const u8) ?Switch {
    inline for (@typeInfo(Switch).@"enum".field_names, @typeInfo(Switch).@"enum".field_values) |n, v| {
        if (std.mem.eql(u8, name, n)) return @fromBackingInt(@intCast(v));
    }
    return null;
}

/// A runtime name lookup: a registered switch resolves through the profile, any other name through libc as before.
pub fn lookup(name: [:0]const u8) ?[:0]const u8 {
    if (registered(name)) |id| return value(.stable, id);
    const raw = std.c.getenv(name) orelse return null;
    return std.mem.span(raw);
}

test {
    _ = @import("profile_test.zig");
}
