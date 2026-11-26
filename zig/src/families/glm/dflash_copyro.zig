//! Zero-weight CoPyro-Lite suffix store & candidate reranker for GLM DFlash2 (TF_GLM_COPYRO=1).
//! Target-model bits are 100% identical: drafts are always verified by the exact target model.
const std = @import("std");

pub const min_match: usize = 2;
pub const max_match: usize = 16;
pub const max_cands: usize = 4;

/// Default CoPyro-Lite thresholds (neutral on non-repeating prose, high gain on repeated code/JSON).
pub const rerank_min_len: u16 = 3;
pub const rerank_min_agreement: f32 = 0.65;
pub const rerank_logit_bonus: f32 = 2.5;
pub const override_min_len: u16 = 4;
pub const override_min_agreement: f32 = 0.85;
pub const override_min_support: u32 = 2;

pub const Tier = enum(u8) { none = 0, global = 1, request = 2 };

pub const Proposal = struct {
    token_id: u32,
    match_len: u16,
    agreement: f32,
    support: u32,
    tier: Tier,
};

const Entry = struct {
    hash: u64 = 0,
    gen: u32 = 0,
    len: u16 = 0,
    n_cands: u16 = 0,
    sig: [4]u32 = .{ 0, 0, 0, 0 },
    cand_tok: [max_cands]u32 = .{ 0, 0, 0, 0 },
    cand_cnt: [max_cands]u32 = .{ 0, 0, 0, 0 },
    total_cnt: u32 = 0,
};

fn splitmix64(x_in: u64) u64 {
    var x = x_in +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn hashSuffix(tokens: []const u32, sig: *[4]u32) u64 {
    var h: u64 = 14695981039346656037 ^ (@as(u64, tokens.len) *% 0x9E3779B97F4A7C15);
    for (tokens) |tok| {
        h ^= @as(u64, tok);
        h *%= 1099511628211;
    }
    const n = tokens.len;
    sig[0] = if (n >= 1) tokens[n - 1] else 0;
    sig[1] = if (n >= 2) tokens[n - 2] else 0;
    sig[2] = if (n >= 3) tokens[n - 3] else 0;
    sig[3] = if (n >= 4) tokens[n - 4] else 0;
    return splitmix64(h);
}

fn sigEq(e: *const Entry, h: u64, len: usize, sig: [4]u32) bool {
    return e.hash == h and e.len == len and
        e.sig[0] == sig[0] and e.sig[1] == sig[1] and
        e.sig[2] == sig[2] and e.sig[3] == sig[3];
}

pub const TierTable = struct {
    entries: []Entry = &.{},
    mask: usize = 0,
    gen: u32 = 1,

    pub fn init(gpa: std.mem.Allocator, cap_pow2: usize) !TierTable {
        std.debug.assert(cap_pow2 >= 64 and (cap_pow2 & (cap_pow2 - 1)) == 0);
        const buf = try gpa.alloc(Entry, cap_pow2);
        @memset(buf, .{});
        return .{ .entries = buf, .mask = cap_pow2 - 1, .gen = 1 };
    }

    pub fn deinit(self: *TierTable, gpa: std.mem.Allocator) void {
        if (self.entries.len > 0) gpa.free(self.entries);
        self.* = .{};
    }

    pub fn reset(self: *TierTable) void {
        if (self.entries.len == 0) return;
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(self.entries, .{});
            self.gen = 1;
        }
    }

    pub fn insert(self: *TierTable, suffix: []const u32, next_tok: u32) void {
        if (self.entries.len == 0 or suffix.len < min_match or suffix.len > max_match) return;
        var sig: [4]u32 = undefined;
        const h = hashSuffix(suffix, &sig);
        const base: usize = @intCast(h & self.mask);

        for (0..16) |step| {
            const e = &self.entries[(base + step) & self.mask];
            if (e.gen != self.gen) {
                e.* = .{
                    .hash = h,
                    .gen = self.gen,
                    .len = @intCast(suffix.len),
                    .n_cands = 1,
                    .sig = sig,
                    .cand_tok = .{ next_tok, 0, 0, 0 },
                    .cand_cnt = .{ 1, 0, 0, 0 },
                    .total_cnt = 1,
                };
                return;
            }
            if (sigEq(e, h, suffix.len, sig)) {
                e.total_cnt +|= 1;
                for (0..e.n_cands) |c| {
                    if (e.cand_tok[c] == next_tok) {
                        e.cand_cnt[c] +|= 1;
                        return;
                    }
                }
                if (e.n_cands < max_cands) {
                    e.cand_tok[e.n_cands] = next_tok;
                    e.cand_cnt[e.n_cands] = 1;
                    e.n_cands += 1;
                } else {
                    var min_i: usize = 0;
                    for (1..max_cands) |c| {
                        if (e.cand_cnt[c] < e.cand_cnt[min_i]) min_i = c;
                    }
                    if (e.cand_cnt[min_i] <= 1) {
                        e.cand_tok[min_i] = next_tok;
                        e.cand_cnt[min_i] = 1;
                    }
                }
                return;
            }
        }
        // Bounded RAM: evict primary slot when probe window is saturated
        self.entries[base] = .{
            .hash = h,
            .gen = self.gen,
            .len = @intCast(suffix.len),
            .n_cands = 1,
            .sig = sig,
            .cand_tok = .{ next_tok, 0, 0, 0 },
            .cand_cnt = .{ 1, 0, 0, 0 },
            .total_cnt = 1,
        };
    }

    pub fn lookup(self: *const TierTable, suffix: []const u32, tier: Tier) ?Proposal {
        if (self.entries.len == 0 or suffix.len < min_match or suffix.len > max_match) return null;
        var sig: [4]u32 = undefined;
        const h = hashSuffix(suffix, &sig);
        const base: usize = @intCast(h & self.mask);

        for (0..16) |step| {
            const e = &self.entries[(base + step) & self.mask];
            if (e.gen != self.gen) return null;
            if (sigEq(e, h, suffix.len, sig) and e.n_cands > 0 and e.total_cnt > 0) {
                var best: usize = 0;
                for (1..e.n_cands) |c| {
                    if (e.cand_cnt[c] > e.cand_cnt[best] or
                        (e.cand_cnt[c] == e.cand_cnt[best] and e.cand_tok[c] < e.cand_tok[best]))
                    {
                        best = c;
                    }
                }
                return .{
                    .token_id = e.cand_tok[best],
                    .match_len = e.len,
                    .agreement = @as(f32, @floatFromInt(e.cand_cnt[best])) / @as(f32, @floatFromInt(e.total_cnt)),
                    .support = e.total_cnt,
                    .tier = tier,
                };
            }
        }
        return null;
    }
};

/// Two-tier CoPyro suffix store + per-slot rolling context tail (last 16 tokens).
/// `shared_global` may point to a cross-stream persistent TierTable owned by Lanes (else falls back to local `global`).
pub const Store = struct {
    request: TierTable = .{},
    global: TierTable = .{},
    shared_global: ?*TierTable = null,
    tail: [max_match]u32 = @splat(0),
    tail_len: usize = 0,

    pub fn init(gpa: std.mem.Allocator) !Store {
        var req = try TierTable.init(gpa, 1 << 14);
        errdefer req.deinit(gpa);
        const glb = try TierTable.init(gpa, 1 << 16);
        return .{ .request = req, .global = glb };
    }

    pub fn initWithSharedGlobal(gpa: std.mem.Allocator, shared: *TierTable) !Store {
        const req = try TierTable.init(gpa, 1 << 14);
        return .{ .request = req, .shared_global = shared };
    }

    pub fn deinit(self: *Store, gpa: std.mem.Allocator) void {
        self.request.deinit(gpa);
        self.global.deinit(gpa);
    }

    pub fn resetRequest(self: *Store) void {
        self.request.reset();
        self.tail_len = 0;
    }

    pub fn ingestRequest(self: *Store, tokens: []const u32) void {
        self.ingestInto(&self.request, tokens, true);
    }

    pub fn ingestGlobal(self: *Store, tokens: []const u32) void {
        const dst = self.shared_global orelse &self.global;
        self.ingestInto(dst, tokens, false);
    }

    /// Ingest tokens into request tier AND (if shared_global is wired) into the cross-turn global tier.
    pub fn ingestBoth(self: *Store, tokens: []const u32) void {
        const shared = self.shared_global;
        for (tokens) |tok| {
            if (self.tail_len >= min_match) {
                const max_l = @min(max_match, self.tail_len);
                for (min_match..max_l + 1) |L| {
                    const suf = self.tail[self.tail_len - L .. self.tail_len];
                    self.request.insert(suf, tok);
                    if (shared) |g| g.insert(suf, tok);
                }
            }
            if (self.tail_len < max_match) {
                self.tail[self.tail_len] = tok;
                self.tail_len += 1;
            } else {
                std.mem.copyForwards(u32, self.tail[0 .. max_match - 1], self.tail[1..max_match]);
                self.tail[max_match - 1] = tok;
            }
        }
    }

    fn ingestInto(self: *Store, table: *TierTable, tokens: []const u32, update_tail: bool) void {
        for (tokens) |tok| {
            if (update_tail) {
                if (self.tail_len >= min_match) {
                    const max_l = @min(max_match, self.tail_len);
                    for (min_match..max_l + 1) |L| {
                        table.insert(self.tail[self.tail_len - L .. self.tail_len], tok);
                    }
                }
                if (self.tail_len < max_match) {
                    self.tail[self.tail_len] = tok;
                    self.tail_len += 1;
                } else {
                    std.mem.copyForwards(u32, self.tail[0 .. max_match - 1], self.tail[1..max_match]);
                    self.tail[max_match - 1] = tok;
                }
            }
        }
        if (!update_tail and tokens.len > min_match) {
            for (min_match..tokens.len) |i| {
                const max_l = @min(max_match, i);
                for (min_match..max_l + 1) |L| {
                    table.insert(tokens[i - L .. i], tokens[i]);
                }
            }
        }
    }

    /// Query the longest matching suffix ending with `context`; request tier beats global on ties.
    pub fn queryOne(self: *const Store, context: []const u32) ?Proposal {
        if (context.len < min_match) return null;
        const glb = self.shared_global orelse &self.global;
        var L: usize = @min(max_match, context.len);
        while (L >= min_match) : (L -= 1) {
            const suf = context[context.len - L .. context.len];
            if (self.request.lookup(suf, .request)) |p| return p;
            if (glb.lookup(suf, .global)) |p| return p;
            if (L == min_match) break;
        }
        return null;
    }

    /// Build a rolling 16-token query window by appending `anchor` if not already the tail's last token.
    pub fn seedRolling(self: *const Store, anchor: u32, buf: *[max_match]u32) usize {
        var n = self.tail_len;
        if (n > 0) @memcpy(buf[0..n], self.tail[0..n]);
        if (n == 0 or buf[n - 1] != anchor) {
            if (n < max_match) {
                buf[n] = anchor;
                n += 1;
            } else {
                std.mem.copyForwards(u32, buf[0 .. max_match - 1], buf[1..max_match]);
                buf[max_match - 1] = anchor;
            }
        }
        return n;
    }
};

/// Apply CoPyro-Lite rerank/override to a single DFlash2 draft slot's top-k candidate scores.
/// Returns the chosen token id and whether a high-reliability copy override fired.
pub fn pickWithCopyro(
    cand_ids: []const u32,
    scores: []f32,
    proposal: ?Proposal,
) struct { token_id: u32, best_idx: usize, overridden: bool, override_prob: f64 } {
    var best: usize = 0;
    for (1..scores.len) |m| if (scores[m] > scores[best]) {
        best = m;
    };

    const prop = proposal orelse return .{
        .token_id = cand_ids[best],
        .best_idx = best,
        .overridden = false,
        .override_prob = 0,
    };

    // Policy 1: Rerank inside DFlash2's top-16 candidate pool (never injects outside candidates)
    if (prop.match_len >= rerank_min_len and prop.agreement >= rerank_min_agreement) {
        for (cand_ids, 0..) |cid, m| {
            if (cid == prop.token_id) {
                scores[m] += rerank_logit_bonus * prop.agreement;
                if (scores[m] > scores[best]) best = m;
                break;
            }
        }
    }

    // Policy 2: High-reliability copy override for repeated code/JSON spans
    if (prop.match_len >= override_min_len and
        prop.agreement >= override_min_agreement and
        prop.support >= override_min_support)
    {
        return .{
            .token_id = prop.token_id,
            .best_idx = best,
            .overridden = true,
            .override_prob = @floatCast(prop.agreement),
        };
    }

    return .{
        .token_id = cand_ids[best],
        .best_idx = best,
        .overridden = false,
        .override_prob = 0,
    };
}

const FileHeader = extern struct {
    magic: [4]u8 = .{ 'C', 'P', 'R', '1' },
    gen: u32 = 1,
    cap: u32 = 0,
    entry_size: u32 = @sizeOf(Entry),
    digest: [32]u8 = @splat(0),
};

/// Atomically persist a global TierTable with its 32-byte checkpoint_digest guard.
pub fn saveGlobal(io: std.Io, table: *const TierTable, path: []const u8, digest: [32]u8) !void {
    if (table.entries.len == 0) return;
    var tmp_buf: [512]u8 = undefined;
    const tmp_path = try std.fmt.bufPrint(&tmp_buf, "{s}.tmp", .{path});
    const file = try std.Io.Dir.cwd().createFile(io, tmp_path, .{});
    defer file.close(io);
    const hdr: FileHeader = .{ .gen = table.gen, .cap = @intCast(table.entries.len), .digest = digest };
    var wbuf: [4096]u8 = undefined;
    var w = file.writer(io, &wbuf);
    try w.interface.writeAll(std.mem.asBytes(&hdr));
    try w.interface.writeAll(std.mem.sliceAsBytes(table.entries));
    try w.interface.flush();
    try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io);
}

/// Load a persisted global TierTable, failing closed with error.DigestMismatch if digest differs.
pub fn loadGlobal(gpa: std.mem.Allocator, io: std.Io, path: []const u8, expected_digest: [32]u8) !TierTable {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(raw);
    if (raw.len < @sizeOf(FileHeader)) return error.InvalidStoreFile;
    const hdr = std.mem.bytesToValue(FileHeader, raw[0..@sizeOf(FileHeader)]);
    if (!std.mem.eql(u8, &hdr.magic, "CPR1") or hdr.entry_size != @sizeOf(Entry)) return error.InvalidStoreFile;
    if (!std.mem.eql(u8, &hdr.digest, &expected_digest)) return error.DigestMismatch;
    if (hdr.cap < 64 or (hdr.cap & (hdr.cap - 1)) != 0) return error.InvalidStoreFile;
    const body = raw[@sizeOf(FileHeader)..];
    if (body.len != @as(usize, hdr.cap) * @sizeOf(Entry)) return error.InvalidStoreFile;
    var tbl = try TierTable.init(gpa, hdr.cap);
    tbl.gen = hdr.gen;
    @memcpy(std.mem.sliceAsBytes(tbl.entries), body);
    return tbl;
}

test "copyro store: longest suffix, request>global tie, agreement 3/4, rerank & override" {
    const gpa = std.testing.allocator;
    var s = try Store.init(gpa);
    defer s.deinit(gpa);

    s.ingestGlobal(&.{ 1, 2, 3, 999 });
    s.ingestRequest(&.{ 1, 2, 3, 777 });
    const p1 = s.queryOne(&.{ 1, 2, 3 }).?;
    try std.testing.expectEqual(@as(u32, 777), p1.token_id);
    try std.testing.expectEqual(Tier.request, p1.tier);
    try std.testing.expectEqual(@as(u16, 3), p1.match_len);

    // 3/4 agreement on suffix [5, 6, 7, 8] -> 100
    s.resetRequest();
    for (0..3) |_| {
        s.tail_len = 0;
        s.ingestRequest(&.{ 5, 6, 7, 8, 100 });
    }
    s.tail_len = 0;
    s.ingestRequest(&.{ 5, 6, 7, 8, 200 });
    const p2 = s.queryOne(&.{ 5, 6, 7, 8 }).?;
    try std.testing.expectEqual(@as(u32, 100), p2.token_id);
    try std.testing.expectEqual(@as(u32, 4), p2.support);
    try std.testing.expect(@abs(p2.agreement - 0.75) < 1e-5);

    // Rerank boosts candidate 100 inside top-k pool without overriding (0.75 < 0.85)
    const ids = [_]u32{ 42, 100, 200 };
    var scores = [_]f32{ 5.0, 4.0, 1.0 };
    const picked = pickWithCopyro(&ids, &scores, p2);
    try std.testing.expectEqual(@as(u32, 100), picked.token_id);
    try std.testing.expect(!picked.overridden);

    // High-agreement span (4/4 = 1.0, len=4, support>=2) triggers copy override
    s.resetRequest();
    for (0..2) |_| {
        s.tail_len = 0;
        s.ingestRequest(&.{ 10, 11, 12, 13, 555 });
    }
    const p3 = s.queryOne(&.{ 10, 11, 12, 13 }).?;
    var scores2 = [_]f32{ 5.0, 4.0, 1.0 };
    const picked2 = pickWithCopyro(&ids, &scores2, p3);
    try std.testing.expectEqual(@as(u32, 555), picked2.token_id);
    try std.testing.expect(picked2.overridden);

    // Atomic saveGlobal / loadGlobal round-trip + fail-closed DigestMismatch
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [128]u8 = undefined;
    const store_path = try std.fmt.bufPrint(&path_buf, ".zig-cache/tmp/{s}/copyro.bin", .{tmp.sub_path});
    const digest_a: [32]u8 = @splat(0xAA);
    const digest_b: [32]u8 = @splat(0xBB);
    try saveGlobal(std.testing.io, &s.global, store_path, digest_a);
    try std.testing.expectError(error.DigestMismatch, loadGlobal(gpa, std.testing.io, store_path, digest_b));
    var loaded = try loadGlobal(gpa, std.testing.io, store_path, digest_a);
    defer loaded.deinit(gpa);
    const lp = loaded.lookup(&.{ 1, 2, 3 }, .global).?;
    try std.testing.expectEqual(@as(u32, 999), lp.token_id);
}
