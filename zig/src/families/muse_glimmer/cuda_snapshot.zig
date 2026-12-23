//! Host-RAM prompt-cache KV snapshot save/restore for Muse-Glimmer-1.5-30B CUDA (pinned async staging).
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const kv_mod = @import("cuda_kv.zig");
const df2_mod = @import("cuda_dflash2.zig");
const fwd = @import("cuda_forward.zig");

const Config = cfg_mod.Config;
const KvCache = kv_mod.KvCache;
const Drafter = df2_mod.Drafter;

pub const RingSpans = struct {
    start_slot: usize,
    first_rows: usize,
    second_rows: usize,
};

/// Compute 1 or 2 contiguous ring-buffer spans holding the `kept` live rows `[at - kept, at)`.
pub fn ringSpans(at: u32, window: usize, ring_slots: usize) RingSpans {
    const kept: usize = @min(@as(usize, at), window);
    if (kept == 0 or ring_slots == 0) return .{ .start_slot = 0, .first_rows = 0, .second_rows = 0 };
    const lo: usize = @as(usize, at) - kept;
    const start_slot: usize = lo % ring_slots;
    const first_rows: usize = @min(kept, ring_slots - start_slot);
    return .{
        .start_slot = start_slot,
        .first_rows = first_rows,
        .second_rows = kept - first_rows,
    };
}

var demote_sync_io: std.Io.Threaded = .init_single_threaded;

const SyncMutex = struct {
    inner: std.Io.Mutex = .init,
    fn lock(m: *SyncMutex) void {
        m.inner.lockUncancelable(demote_sync_io.io());
    }
    fn unlock(m: *SyncMutex) void {
        m.inner.unlock(demote_sync_io.io());
    }
};

const SyncCond = struct {
    inner: std.Io.Condition = .init,
    fn wait(c: *SyncCond, m: *SyncMutex) void {
        c.inner.waitUncancelable(demote_sync_io.io(), &m.inner);
    }
    fn broadcast(c: *SyncCond) void {
        c.inner.broadcast(demote_sync_io.io());
    }
};

pub const Snap = struct {
    id: u64 = 0,
    at: u32,
    has_drafter: bool,
    has_logits: bool = false,
    is_endpoint: bool = false,
    total_bytes: u64 = 0,
    kv_bytes: []u8 = &.{},
    dev_kv: ?cuda.DeviceBuffer = null,
    dev_logits: ?cuda.DeviceBuffer = null,
    last_logits: ?[]f32 = null,
    last_pick: fwd.Pick = .{ .token = 0, .nonfinite = false },

    pub fn hasLogits(s: *const Snap) bool {
        return s.has_logits;
    }

    pub fn vramBytes(s: *const Snap) u64 {
        var b: u64 = 0;
        if (s.dev_kv) |d| b += d.len;
        if (s.dev_logits) |d| b += d.len;
        return b;
    }

    pub fn charge(s: *const Snap) u64 {
        if (s.total_bytes > 0) return s.total_bytes;
        const kv_len: u64 = if (s.dev_kv) |d| d.len else s.kv_bytes.len;
        const lbytes: u64 = if (s.dev_logits) |d| d.len else if (s.last_logits) |lg| @as(u64, lg.len) * @sizeOf(f32) else 0;
        return kv_len + lbytes;
    }

    pub fn deinit(s: *Snap, gpa: std.mem.Allocator) void {
        if (s.dev_kv) |*d| d.free();
        if (s.dev_logits) |*d| d.free();
        if (s.kv_bytes.len > 0) gpa.free(s.kv_bytes);
        if (s.last_logits) |lg| gpa.free(lg);
        gpa.destroy(s);
    }
};

/// Background LRU tier manager that keeps hot snapshots in GPU HBM2e and asynchronously
/// demotes the oldest VRAM snapshots to host RAM on a dedicated non-blocking CUDA stream.
pub const VramDemoter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ctx: cuda.abi.Context,
    budget: u64,
    high_water: u64,
    low_water: u64,
    mu: SyncMutex = .{},
    cv: SyncCond = .{},
    vram_used: u64 = 0,
    lru: std.ArrayListUnmanaged(*Snap) = .empty,
    busy: ?*Snap = null,
    restore_pin: ?*Snap = null,
    need_drain: bool = false,
    stop: bool = false,
    thread: ?std.Thread = null,

    pub fn start(gpa: std.mem.Allocator, d: *const cuda.Driver, budget: u64) !*VramDemoter {
        var ctx: cuda.abi.Context = null;
        if (d.api.cuCtxGetCurrent(&ctx) != cuda.abi.success or ctx == null) return error.NoCudaContext;
        const self = try gpa.create(VramDemoter);
        errdefer gpa.destroy(self);
        const hi: u64 = if (budget > (4096 << 20)) budget - (3072 << 20) else (budget * 2) / 3;
        const lo: u64 = if (budget > (5120 << 20)) budget - (4608 << 20) else budget / 2;
        self.* = .{
            .gpa = gpa,
            .d = d,
            .ctx = ctx,
            .budget = budget,
            .high_water = hi,
            .low_water = lo,
        };
        self.thread = try std.Thread.spawn(.{}, workerMain, .{self});
        return self;
    }

    pub fn deinit(self: *VramDemoter) void {
        self.mu.lock();
        self.stop = true;
        self.cv.broadcast();
        self.mu.unlock();
        if (self.thread) |t| t.join();
        self.lru.deinit(self.gpa);
        self.gpa.destroy(self);
    }

    pub fn tryReserve(self: *VramDemoter, bytes: u64, is_endpoint: bool) bool {
        self.mu.lock();
        defer self.mu.unlock();
        // Reserve top 2 GiB exclusively for completed turn endpoints (prompt-end & reply-end) so mid-prefill ladder checkpoints never crowd them out.
        const cap: u64 = if (!is_endpoint and self.budget > (3072 << 20)) self.budget - (2048 << 20) else self.budget;
        if (self.vram_used +| bytes <= cap) {
            self.vram_used += bytes;
            if (self.vram_used > self.high_water) self.cv.broadcast();
            return true;
        }
        self.need_drain = true;
        self.cv.broadcast();
        return false;
    }

    pub fn cancelReserve(self: *VramDemoter, bytes: u64) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.vram_used -|= bytes;
    }

    pub fn register(self: *VramDemoter, k: *Snap) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.lru.append(self.gpa, k) catch {};
        if (self.vram_used > self.high_water) self.cv.broadcast();
    }

    pub fn beginRestore(self: *VramDemoter, k: *const Snap) void {
        self.mu.lock();
        defer self.mu.unlock();
        while (self.busy == k) self.cv.wait(&self.mu);
        for (self.lru.items, 0..) |item, i| {
            if (item == k) {
                const moved = self.lru.orderedRemove(i);
                self.lru.append(self.gpa, moved) catch {};
                break;
            }
        }
        self.restore_pin = @constCast(k);
    }

    pub fn endRestore(self: *VramDemoter) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.restore_pin = null;
        self.cv.broadcast();
    }

    pub fn beforeDrop(self: *VramDemoter, k: *Snap) void {
        self.mu.lock();
        defer self.mu.unlock();
        while (self.busy == k) self.cv.wait(&self.mu);
        for (self.lru.items, 0..) |item, i| {
            if (item == k) {
                _ = self.lru.orderedRemove(i);
                self.vram_used -|= k.vramBytes();
                break;
            }
        }
    }

    fn pickOldestLocked(self: *VramDemoter) ?usize {
        // Demote oldest intermediate (non-endpoint) ladder snapshots before touching completed turn endpoints.
        for (self.lru.items, 0..) |item, i| {
            if (item != self.restore_pin and item.dev_kv != null and !item.is_endpoint) return i;
        }
        for (self.lru.items, 0..) |item, i| {
            if (item != self.restore_pin and item.dev_kv != null) return i;
        }
        return null;
    }

    fn copyDevToHost(d: *const cuda.Driver, s: cuda.Stream, dev_ptr: u64, dst: []u8, stage_opt: ?[]u8) !void {
        if (dst.len == 0) return;
        if (stage_opt) |stage| {
            var off: usize = 0;
            while (off < dst.len) {
                const n = @min(stage.len, dst.len - off);
                try d.check(d.api.cuMemcpyDtoHAsync_v2(stage.ptr, dev_ptr + off, n, s.handle), "cuMemcpyDtoHAsync");
                try s.synchronize();
                @memcpy(dst[off .. off + n], stage[0..n]);
                off += n;
            }
        } else {
            try d.check(d.api.cuMemcpyDtoHAsync_v2(dst.ptr, dev_ptr, dst.len, s.handle), "cuMemcpyDtoHAsync");
            try s.synchronize();
        }
    }

    fn workerMain(self: *VramDemoter) void {
        if (self.d.api.cuCtxSetCurrent(self.ctx) != cuda.abi.success) return;
        var s = cuda.Stream.init(self.d, true) catch return;
        defer s.deinit();
        var stage = cuda.HostBuffer.alloc(self.d, 4 << 20) catch null;
        defer if (stage) |*b| b.free();
        const stage_slice: ?[]u8 = if (stage) |b| b.slice(u8) else null;

        while (true) {
            self.mu.lock();
            while (!self.stop and ((!self.need_drain and self.vram_used <= self.high_water) or self.pickOldestLocked() == null)) {
                self.cv.wait(&self.mu);
            }
            if (self.stop) {
                self.mu.unlock();
                return;
            }
            self.need_drain = false;

            while (!self.stop and (self.vram_used > self.low_water or self.need_drain)) {
                if (self.vram_used <= self.low_water) {
                    self.need_drain = false;
                    break;
                }
                const idx = self.pickOldestLocked() orelse break;
                const k = self.lru.orderedRemove(idx);
                self.busy = k;
                const dev_kv = k.dev_kv.?;
                const dev_logits = k.dev_logits;
                self.mu.unlock();

                var ok = true;
                const host_kv: []u8 = self.gpa.alloc(u8, dev_kv.len) catch blk: {
                    ok = false;
                    break :blk &.{};
                };
                var host_logits: ?[]f32 = null;
                if (ok) {
                    copyDevToHost(self.d, s, dev_kv.ptr, host_kv, stage_slice) catch {
                        ok = false;
                    };
                }
                if (ok) {
                    if (dev_logits) |dl| {
                        const n_f32 = dl.len / @sizeOf(f32);
                        host_logits = self.gpa.alloc(f32, n_f32) catch blk: {
                            ok = false;
                            break :blk null;
                        };
                        if (ok) {
                            copyDevToHost(self.d, s, dl.ptr, std.mem.sliceAsBytes(host_logits.?), stage_slice) catch {
                                ok = false;
                            };
                        }
                    }
                }
                if (!ok) {
                    if (host_logits) |hl| self.gpa.free(hl);
                    if (host_kv.len > 0) self.gpa.free(host_kv);
                }

                self.mu.lock();
                if (ok) {
                    const freed_bytes = k.vramBytes();
                    var old_kv = k.dev_kv;
                    var old_logits = k.dev_logits;
                    k.dev_kv = null;
                    k.dev_logits = null;
                    k.kv_bytes = host_kv;
                    k.last_logits = host_logits;
                    self.busy = null;
                    self.cv.broadcast();
                    self.mu.unlock();

                    if (old_kv) |*dk| dk.free();
                    if (old_logits) |*dl| dl.free();

                    self.mu.lock();
                    self.vram_used -|= freed_bytes;
                } else {
                    self.lru.insert(self.gpa, 0, k) catch {};
                    self.busy = null;
                    self.cv.broadcast();
                    break;
                }
            }
            self.mu.unlock();
        }
    }
};

/// Exact byte bound for a host-RAM snapshot at position `at` (target KV, DFlash-2 KV, and logits).
pub fn bound(cfg: *const Config, dr_opt: ?*const Drafter, at: u32) u64 {
    const kv_row: u64 = @as(u64, cfg.kv_heads) * @as(u64, cfg.head_dim) * cfg.dtype.byteSize();
    const slide_kept: u64 = @min(@as(u64, at), @as(u64, cfg.sliding_window));
    var full_layers: u64 = 0;
    var slide_layers: u64 = 0;
    for (0..cfg.layers) |li| {
        if (cfg.isFull(li)) full_layers += 1 else slide_layers += 1;
    }
    var total: u64 = (full_layers * @as(u64, at) + slide_layers * slide_kept) * kv_row * 2;
    if (dr_opt) |dr| {
        const df_row: u64 = @as(u64, dr.c.kvDim()) * 2;
        const df_kept: u64 = @min(@as(u64, at), @as(u64, dr.c.sliding_window));
        total += @as(u64, dr.c.layers) * df_kept * df_row * 2;
    }
    return total + @as(u64, cfg.vocab) * @sizeOf(f32);
}

fn uploadBytes(d: *const cuda.Driver, dst: u64, bytes: []const u8) !void {
    if (bytes.len == 0) return;
    try d.check(d.api.cuMemcpyHtoD_v2(dst, bytes.ptr, bytes.len), "cuMemcpyHtoD");
}

const PinnedSave = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    stage: ?[]u8,
    pending_dst: [256][]u8 = undefined,
    pending_off: [256]usize = undefined,
    pending_n: usize = 0,
    used: usize = 0,

    fn flush(p: *PinnedSave) !void {
        if (p.pending_n == 0) return;
        const st = p.stage.?;
        try p.s.synchronize();
        for (0..p.pending_n) |i| {
            const dst = p.pending_dst[i];
            @memcpy(dst, st[p.pending_off[i]..][0..dst.len]);
        }
        p.pending_n = 0;
        p.used = 0;
    }

    fn copy(p: *PinnedSave, dev_src: u64, dst: []u8) !void {
        if (dst.len == 0) return;
        const st = p.stage orelse {
            try cuda.memory.download(p.d, dev_src, dst);
            return;
        };
        var at: usize = 0;
        while (at < dst.len) {
            if (p.used == st.len or p.pending_n == p.pending_dst.len) try p.flush();
            const take = @min(dst.len - at, st.len - p.used);
            const off = p.used;
            try p.d.check(
                p.d.api.cuMemcpyDtoHAsync_v2(st.ptr + off, dev_src + @as(u64, at), take, p.s.handle),
                "cuMemcpyDtoHAsync",
            );
            p.pending_dst[p.pending_n] = dst[at..][0..take];
            p.pending_off[p.pending_n] = off;
            p.pending_n += 1;
            p.used += take;
            at += take;
        }
    }
};

const PinnedRestore = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    stage: ?[]u8,
    used: usize = 0,

    fn flush(p: *PinnedRestore) !void {
        if (p.used == 0) return;
        try p.s.synchronize();
        p.used = 0;
    }

    fn copy(p: *PinnedRestore, dev_dst: u64, src: []const u8) !void {
        if (src.len == 0) return;
        const st = p.stage orelse {
            try uploadBytes(p.d, dev_dst, src);
            return;
        };
        var at: usize = 0;
        while (at < src.len) {
            if (p.used == st.len) try p.flush();
            const take = @min(src.len - at, st.len - p.used);
            const off = p.used;
            @memcpy(st[off..][0..take], src[at..][0..take]);
            try p.d.check(
                p.d.api.cuMemcpyHtoDAsync_v2(dev_dst + @as(u64, at), st.ptr + off, take, p.s.handle),
                "cuMemcpyHtoDAsync",
            );
            p.used += take;
            at += take;
        }
    }
};

fn copyRingSave(p: *PinnedSave, dev_base: u64, host_buf: []u8, off: *usize, spans: RingSpans, row_bytes: usize) !void {
    const b1 = spans.first_rows * row_bytes;
    if (b1 > 0) {
        try p.copy(dev_base + @as(u64, spans.start_slot) * @as(u64, row_bytes), host_buf[off.*..][0..b1]);
        off.* += b1;
    }
    const b2 = spans.second_rows * row_bytes;
    if (b2 > 0) {
        try p.copy(dev_base, host_buf[off.*..][0..b2]);
        off.* += b2;
    }
}

fn copyRingRestore(p: *PinnedRestore, dev_base: u64, host_buf: []const u8, off: *usize, spans: RingSpans, row_bytes: usize) !void {
    const b1 = spans.first_rows * row_bytes;
    if (b1 > 0) {
        try p.copy(dev_base + @as(u64, spans.start_slot) * @as(u64, row_bytes), host_buf[off.*..][0..b1]);
        off.* += b1;
    }
    const b2 = spans.second_rows * row_bytes;
    if (b2 > 0) {
        try p.copy(dev_base, host_buf[off.*..][0..b2]);
        off.* += b2;
    }
}

fn copyRingDtoD(d: *const cuda.Driver, s: cuda.Stream, dst_base: u64, src_base: u64, off: *usize, spans: RingSpans, row_bytes: usize, to_snap: bool) !void {
    const b1 = spans.first_rows * row_bytes;
    if (b1 > 0) {
        const ring_ptr = (if (to_snap) src_base else dst_base) + @as(u64, spans.start_slot) * @as(u64, row_bytes);
        const snap_ptr = (if (to_snap) dst_base else src_base) + @as(u64, off.*);
        const dst = if (to_snap) snap_ptr else ring_ptr;
        const src = if (to_snap) ring_ptr else snap_ptr;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, b1, s.handle), "cuMemcpyDtoDAsync");
        off.* += b1;
    }
    const b2 = spans.second_rows * row_bytes;
    if (b2 > 0) {
        const ring_ptr = if (to_snap) src_base else dst_base;
        const snap_ptr = (if (to_snap) dst_base else src_base) + @as(u64, off.*);
        const dst = if (to_snap) snap_ptr else ring_ptr;
        const src = if (to_snap) ring_ptr else snap_ptr;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, b2, s.handle), "cuMemcpyDtoDAsync");
        off.* += b2;
    }
}

/// Download live target KV (and optional DFlash-2 ring KV + logits) for `slot` at position `at`.
pub fn save(
    gpa: std.mem.Allocator,
    kv: *const KvCache,
    dr_opt: ?*const Drafter,
    s: cuda.Stream,
    slot: usize,
    at: u32,
    last_logits_dev: u64,
    last_pick: fwd.Pick,
    save_logits: bool,
    stage_opt: ?[]u8,
) !*Snap {
    return saveEx(gpa, kv, dr_opt, s, slot, at, last_logits_dev, last_pick, save_logits, save_logits, stage_opt, null);
}

/// Save live target KV into GPU HBM2e via `demoter_opt` when within budget, else spill to host RAM.
pub fn saveEx(
    gpa: std.mem.Allocator,
    kv: *const KvCache,
    dr_opt: ?*const Drafter,
    s: cuda.Stream,
    slot: usize,
    at: u32,
    last_logits_dev: u64,
    last_pick: fwd.Pick,
    save_logits: bool,
    is_endpoint: bool,
    stage_opt: ?[]u8,
    demoter_opt: ?*VramDemoter,
) !*Snap {
    const cfg = &kv.config;
    if (at == 0 or at > kv.plan.context) return error.NotAtMark;

    const kv_row_pre: usize = cfg.kv_heads * cfg.head_dim * @as(usize, @intCast(cfg.dtype.byteSize()));
    const slide_kept_pre: usize = @min(@as(usize, at), cfg.sliding_window);
    var total_kv_pre: usize = 0;
    for (0..cfg.layers) |li| {
        const rows: usize = if (cfg.isFull(li)) @as(usize, at) else slide_kept_pre;
        total_kv_pre += rows * kv_row_pre * 2;
    }
    if (dr_opt) |dr| {
        const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
        const df_kept: usize = @min(@as(usize, at), @as(usize, dr.c.sliding_window));
        total_kv_pre += @as(usize, dr.c.layers) * df_kept * df_row * 2;
    }
    const logits_bytes_pre: usize = if (save_logits and last_logits_dev != 0) cfg.vocab * @sizeOf(f32) else 0;
    const total_need_pre: u64 = @as(u64, total_kv_pre) + @as(u64, logits_bytes_pre);

    // Fast path: keep snapshot in GPU HBM2e via D2D async copies (sub-ms, zero PCIe traffic).
    if (demoter_opt) |dm| {
        if (dm.tryReserve(total_need_pre, is_endpoint)) {
            var keep_reserve = false;
            defer if (!keep_reserve) dm.cancelReserve(total_need_pre);
            if (cuda.DeviceBuffer.alloc(kv.d, total_kv_pre)) |dev_kv_ok| {
                var dev_kv = dev_kv_ok;
                errdefer dev_kv.free();
                var dev_logits: ?cuda.DeviceBuffer = null;
                if (logits_bytes_pre > 0) {
                    dev_logits = cuda.DeviceBuffer.alloc(kv.d, logits_bytes_pre) catch null;
                }
                if (logits_bytes_pre == 0 or dev_logits != null) {
                    errdefer if (dev_logits) |*dl| dl.free();
                    const snap = try gpa.create(Snap);
                    errdefer gpa.destroy(snap);
                    var off: usize = 0;
                    const full_bytes: usize = @as(usize, at) * kv_row_pre;
                    for (0..cfg.layers) |li| {
                        if (cfg.isFull(li)) {
                            try kv.d.check(kv.d.api.cuMemcpyDtoDAsync_v2(dev_kv.ptr + off, kv.kPtr(slot, li), full_bytes, s.handle), "cuMemcpyDtoDAsync");
                            off += full_bytes;
                            try kv.d.check(kv.d.api.cuMemcpyDtoDAsync_v2(dev_kv.ptr + off, kv.vPtr(slot, li), full_bytes, s.handle), "cuMemcpyDtoDAsync");
                            off += full_bytes;
                        } else {
                            const spans = ringSpans(at, cfg.sliding_window, @intCast(kv.slotsForLayer(li)));
                            try copyRingDtoD(kv.d, s, dev_kv.ptr, kv.kPtr(slot, li), &off, spans, kv_row_pre, true);
                            try copyRingDtoD(kv.d, s, dev_kv.ptr, kv.vPtr(slot, li), &off, spans, kv_row_pre, true);
                        }
                    }
                    if (dr_opt) |dr| {
                        const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
                        const slot_bytes: u64 = @as(u64, dr.ring_size) * @as(u64, df_row);
                        const spans = ringSpans(at, dr.c.sliding_window, dr.ring_size);
                        for (0..dr.c.layers) |li| {
                            const k_base = dr.kc[li] + @as(u64, slot) * slot_bytes;
                            const v_base = dr.vc[li] + @as(u64, slot) * slot_bytes;
                            try copyRingDtoD(kv.d, s, dev_kv.ptr, k_base, &off, spans, df_row, true);
                            try copyRingDtoD(kv.d, s, dev_kv.ptr, v_base, &off, spans, df_row, true);
                        }
                    }
                    if (dev_logits) |dl| {
                        try kv.d.check(kv.d.api.cuMemcpyDtoDAsync_v2(dl.ptr, last_logits_dev, logits_bytes_pre, s.handle), "cuMemcpyDtoDAsync");
                    }
                    try s.synchronize();
                    snap.* = .{
                        .at = at,
                        .has_drafter = dr_opt != null,
                        .has_logits = dev_logits != null,
                        .is_endpoint = is_endpoint,
                        .total_bytes = total_need_pre,
                        .dev_kv = dev_kv,
                        .dev_logits = dev_logits,
                        .last_pick = last_pick,
                    };
                    keep_reserve = true;
                    dm.register(snap);
                    return snap;
                } else {
                    dev_kv.free();
                }
            } else |_| {}
        }
    }

    try s.synchronize();

    const kv_row: usize = cfg.kv_heads * cfg.head_dim * @as(usize, @intCast(cfg.dtype.byteSize()));
    const slide_kept: usize = @min(@as(usize, at), cfg.sliding_window);
    var total_kv: usize = 0;
    for (0..cfg.layers) |li| {
        const rows: usize = if (cfg.isFull(li)) @as(usize, at) else slide_kept;
        total_kv += rows * kv_row * 2;
    }
    if (dr_opt) |dr| {
        const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
        const df_kept: usize = @min(@as(usize, at), @as(usize, dr.c.sliding_window));
        total_kv += @as(usize, dr.c.layers) * df_kept * df_row * 2;
    }

    const snap = try gpa.create(Snap);
    errdefer gpa.destroy(snap);
    const kv_buf = try gpa.alloc(u8, total_kv);
    errdefer gpa.free(kv_buf);
    const logits_opt: ?[]f32 = if (save_logits and last_logits_dev != 0) try gpa.alloc(f32, cfg.vocab) else null;
    errdefer if (logits_opt) |lg| gpa.free(lg);

    var ps: PinnedSave = .{ .d = kv.d, .s = s, .stage = stage_opt };
    var off: usize = 0;
    const full_bytes: usize = @as(usize, at) * kv_row;
    for (0..cfg.layers) |li| {
        if (cfg.isFull(li)) {
            try ps.copy(kv.kPtr(slot, li), kv_buf[off..][0..full_bytes]);
            off += full_bytes;
            try ps.copy(kv.vPtr(slot, li), kv_buf[off..][0..full_bytes]);
            off += full_bytes;
        } else {
            const spans = ringSpans(at, cfg.sliding_window, @intCast(kv.slotsForLayer(li)));
            try copyRingSave(&ps, kv.kPtr(slot, li), kv_buf, &off, spans, kv_row);
            try copyRingSave(&ps, kv.vPtr(slot, li), kv_buf, &off, spans, kv_row);
        }
    }

    if (dr_opt) |dr| {
        const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
        const slot_bytes: u64 = @as(u64, dr.ring_size) * @as(u64, df_row);
        const spans = ringSpans(at, dr.c.sliding_window, dr.ring_size);
        for (0..dr.c.layers) |li| {
            const k_base = dr.kc[li] + @as(u64, slot) * slot_bytes;
            const v_base = dr.vc[li] + @as(u64, slot) * slot_bytes;
            try copyRingSave(&ps, k_base, kv_buf, &off, spans, df_row);
            try copyRingSave(&ps, v_base, kv_buf, &off, spans, df_row);
        }
    }

    if (logits_opt) |lg| {
        try ps.copy(last_logits_dev, std.mem.sliceAsBytes(lg));
    }
    try ps.flush();

    snap.* = .{
        .at = at,
        .has_drafter = dr_opt != null,
        .has_logits = logits_opt != null,
        .total_bytes = @as(u64, kv_buf.len) + (if (logits_opt) |lg| @as(u64, lg.len) * @sizeOf(f32) else 0),
        .kv_bytes = kv_buf,
        .last_logits = logits_opt,
        .last_pick = last_pick,
    };
    return snap;
}

/// Upload only `last_logits` for a resident VRAM slot hit (0 bytes of KV uploaded).
pub fn restoreLogitsOnly(d: *const cuda.Driver, s: cuda.Stream, snap: *const Snap, last_logits_dev: u64, stage_opt: ?[]u8) !void {
    if (last_logits_dev == 0) return;
    if (snap.dev_logits) |dl| {
        try d.check(d.api.cuMemcpyDtoDAsync_v2(last_logits_dev, dl.ptr, dl.len, s.handle), "cuMemcpyDtoDAsync");
        try s.synchronize();
        return;
    }
    const lg = snap.last_logits orelse return;
    var pr: PinnedRestore = .{ .d = d, .s = s, .stage = stage_opt };
    try pr.copy(last_logits_dev, std.mem.sliceAsBytes(lg));
    try pr.flush();
}

/// Upload a host-RAM snapshot back into `slot`'s target KV (and optional DFlash-2 ring KV + logits).
pub fn restore(
    kv: *const KvCache,
    dr_opt: ?*const Drafter,
    s: cuda.Stream,
    slot: usize,
    snap: *const Snap,
    last_logits_dev: u64,
    stage_opt: ?[]u8,
) !void {
    const cfg = &kv.config;
    if (snap.at == 0 or snap.at > kv.plan.context) return error.NotAtMark;
    if (dr_opt != null and !snap.has_drafter) return error.NoDrafterState;

    const kv_row: usize = cfg.kv_heads * cfg.head_dim * @as(usize, @intCast(cfg.dtype.byteSize()));
    const full_bytes: usize = @as(usize, snap.at) * kv_row;

    if (snap.dev_kv) |dev_kv| {
        var off: usize = 0;
        for (0..cfg.layers) |li| {
            if (cfg.isFull(li)) {
                try kv.d.check(kv.d.api.cuMemcpyDtoDAsync_v2(kv.kPtr(slot, li), dev_kv.ptr + off, full_bytes, s.handle), "cuMemcpyDtoDAsync");
                off += full_bytes;
                try kv.d.check(kv.d.api.cuMemcpyDtoDAsync_v2(kv.vPtr(slot, li), dev_kv.ptr + off, full_bytes, s.handle), "cuMemcpyDtoDAsync");
                off += full_bytes;
            } else {
                const spans = ringSpans(snap.at, cfg.sliding_window, @intCast(kv.slotsForLayer(li)));
                try copyRingDtoD(kv.d, s, kv.kPtr(slot, li), dev_kv.ptr, &off, spans, kv_row, false);
                try copyRingDtoD(kv.d, s, kv.vPtr(slot, li), dev_kv.ptr, &off, spans, kv_row, false);
            }
        }
        if (dr_opt) |dr| {
            const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
            const slot_bytes: u64 = @as(u64, dr.ring_size) * @as(u64, df_row);
            const spans = ringSpans(snap.at, dr.c.sliding_window, dr.ring_size);
            for (0..dr.c.layers) |li| {
                const k_base = dr.kc[li] + @as(u64, slot) * slot_bytes;
                const v_base = dr.vc[li] + @as(u64, slot) * slot_bytes;
                try copyRingDtoD(kv.d, s, k_base, dev_kv.ptr, &off, spans, df_row, false);
                try copyRingDtoD(kv.d, s, v_base, dev_kv.ptr, &off, spans, df_row, false);
            }
        }
        if (snap.dev_logits) |dl| if (last_logits_dev != 0) {
            try kv.d.check(kv.d.api.cuMemcpyDtoDAsync_v2(last_logits_dev, dl.ptr, dl.len, s.handle), "cuMemcpyDtoDAsync");
        };
        try s.synchronize();
        return;
    }

    try s.synchronize();
    var pr: PinnedRestore = .{ .d = kv.d, .s = s, .stage = stage_opt };
    var off: usize = 0;

    for (0..cfg.layers) |li| {
        if (cfg.isFull(li)) {
            try pr.copy(kv.kPtr(slot, li), snap.kv_bytes[off..][0..full_bytes]);
            off += full_bytes;
            try pr.copy(kv.vPtr(slot, li), snap.kv_bytes[off..][0..full_bytes]);
            off += full_bytes;
        } else {
            const spans = ringSpans(snap.at, cfg.sliding_window, @intCast(kv.slotsForLayer(li)));
            try copyRingRestore(&pr, kv.kPtr(slot, li), snap.kv_bytes, &off, spans, kv_row);
            try copyRingRestore(&pr, kv.vPtr(slot, li), snap.kv_bytes, &off, spans, kv_row);
        }
    }

    if (dr_opt) |dr| {
        const df_row: usize = @as(usize, dr.c.kvDim()) * 2;
        const slot_bytes: u64 = @as(u64, dr.ring_size) * @as(u64, df_row);
        const spans = ringSpans(snap.at, dr.c.sliding_window, dr.ring_size);
        for (0..dr.c.layers) |li| {
            const k_base = dr.kc[li] + @as(u64, slot) * slot_bytes;
            const v_base = dr.vc[li] + @as(u64, slot) * slot_bytes;
            try copyRingRestore(&pr, k_base, snap.kv_bytes, &off, spans, df_row);
            try copyRingRestore(&pr, v_base, snap.kv_bytes, &off, spans, df_row);
        }
    }

    if (snap.last_logits) |lg| if (last_logits_dev != 0) {
        try pr.copy(last_logits_dev, std.mem.sliceAsBytes(lg));
    };
    try pr.flush();
}
