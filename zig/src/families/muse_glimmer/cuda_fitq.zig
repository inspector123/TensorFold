//! Muse-Glimmer-1.5-30B CUDA FITQ 1.0 loader: packed layer projections on cuda.fitq's dense kit,
//! int8row embedding / plain8 lm_head decoded once to BF16, exact norms kept verbatim (bf16/f32).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg_mod = @import("cuda_config.zig");
const storage = @import("cuda_fitq_storage.zig");

const fq = cuda.fitq;
const fdense = fq.dense;
const Record = core.fitq.Record;
const Config = cfg_mod.Config;
const DeviceBuffer = cuda.DeviceBuffer;

fn alignUp(n: usize, a: usize) usize {
    return (n + a - 1) & ~(a - 1);
}

pub const Weight = struct { t: *const fdense.Table, n: usize, k: usize };

pub const Layer = struct {
    qkvg: *const fdense.Table,
    o: Weight,
    mlp_gu: *const fdense.Table,
    mlp_down: Weight,
    q_dim: u32,
    kv_dim: u32,
    h: u32,
    inter: u32,
};

pub const Norms = struct {
    input: u64,
    post_attn: u64,
    pre_ff: u64,
    post_ff: u64,
};

pub const FitqWeights = struct {
    gpa: std.mem.Allocator,
    kit: *Kit,
    layers: []Layer,
    norms: []Norms,
    embed: u64,
    final_norm: u64,
    lm_head: u64,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    device_bytes: u64 = 0,

    pub fn deinit(self: *FitqWeights) void {
        self.kit.deinit(self.gpa);
        for (self.buffers.items) |*b| b.free();
        self.buffers.deinit(self.gpa);
        if (self.layers.len > 0) self.gpa.free(self.layers);
        if (self.norms.len > 0) self.gpa.free(self.norms);
        self.* = undefined;
    }

    pub fn runProjection(self: *const FitqWeights, s: cuda.Stream, w: Weight, x: u64, out: u64, rows: usize) !void {
        try self.kit.run(s, w, x, out, rows);
    }

    pub fn runQkvg(self: *const FitqWeights, s: cuda.Stream, li: usize, x: u64, q: u64, k_out: u64, v: u64, gate: u64, rows: usize) !void {
        const ly = self.layers[li];
        var done: usize = 0;
        while (done < rows) {
            const n: usize = @min(rows - done, self.kit.cap);
            const outs = [4]u64{
                q + done * @as(usize, ly.q_dim) * 2,
                k_out + done * @as(usize, ly.kv_dim) * 2,
                v + done * @as(usize, ly.kv_dim) * 2,
                gate + done * @as(usize, ly.q_dim) * 2,
            };
            const ldos = [4]u32{ ly.q_dim, ly.kv_dim, ly.kv_dim, ly.q_dim };
            try self.kit.dense.runInto(s, &self.kit.kernels, ly.qkvg, x + done * @as(usize, ly.h) * 2, &outs, &ldos, @intCast(n));
            done += n;
        }
    }

    pub fn runMlpGu(self: *const FitqWeights, s: cuda.Stream, li: usize, x: u64, mg: u64, mu: u64, rows: usize) !void {
        const ly = self.layers[li];
        var done: usize = 0;
        while (done < rows) {
            const n: usize = @min(rows - done, self.kit.cap);
            const outs = [2]u64{
                mg + done * @as(usize, ly.inter) * 2,
                mu + done * @as(usize, ly.inter) * 2,
            };
            const ldos = [2]u32{ ly.inter, ly.inter };
            try self.kit.dense.runInto(s, &self.kit.kernels, ly.mlp_gu, x + done * @as(usize, ly.h) * 2, &outs, &ldos, @intCast(n));
            done += n;
        }
    }
};

pub const Kit = struct {
    kernels: fq.Kernels,
    dense: fdense.Kit,
    buf: DeviceBuffer,
    names: std.StringHashMapUnmanaged(usize) = .empty,
    cap: u32,
    work_bytes: usize = 0,

    fn needMat(mats: *const std.StringHashMapUnmanaged(fdense.Mat), full: []const u8, n: usize, kk: usize) !fdense.Mat {
        const mat = mats.get(full) orelse {
            std.log.err("FITQ: no packed projection {s}", .{full});
            return error.MissingTensor;
        };
        if (mat.m.n != n or mat.m.k != kk) {
            std.log.err("FITQ {s}: [{d}, {d}], expected [{d}, {d}]", .{ full, mat.m.n, mat.m.k, n, kk });
            return error.UnexpectedTensor;
        }
        return mat;
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, cfg: *const Config, ck: *core.Checkpoint, rows: usize) !*Kit {
        const index = ck.fitq orelse return error.MissingFitq;
        const k = try gpa.create(Kit);
        errdefer gpa.destroy(k);
        k.* = .{ .kernels = undefined, .dense = undefined, .buf = undefined, .cap = storage.cap(rows) };
        k.kernels = try fq.Kernels.load(d);
        errdefer k.kernels.unload();

        const plan = try storage.Plan.of(index, rows, k.kernels.sms);
        const count = plan.count;
        k.buf = try DeviceBuffer.alloc(d, plan.buf);
        errdefer k.buf.free();

        var staging = try DeviceBuffer.alloc(d, plan.staging);
        defer staging.free();
        var ones = try DeviceBuffer.alloc(d, plan.ones);
        defer ones.free();
        try ones.fill8(1, s.handle);

        var signs: std.StringHashMapUnmanaged(u64) = .empty;
        defer signs.deinit(gpa);
        var mats: std.StringHashMapUnmanaged(fdense.Mat) = .empty;
        defer mats.deinit(gpa);
        try mats.ensureTotalCapacity(gpa, @intCast(count));

        var at: usize = 0;
        var i: usize = 0;
        for (index.records) |*r| {
            if (!storage.served(r)) continue;
            var m = pack(&k.kernels, s, r, &k.buf, &at, &staging) catch |e| {
                std.log.err("muse_glimmer FITQ pack failed on {s} (i={d} at={d} buf={d}): {s}", .{ r.name, i, at, k.buf.len, @errorName(e) });
                return e;
            };
            if (m.code.hasVsum()) {
                const v_at = alignUp(at, 16);
                at = v_at + @as(usize, fq.host.rows128(m.n)) * 4;
                const v = try k.buf.at(v_at);
                try fdense.rowSumsInto(s, &k.kernels, ones.ptr, m, v);
                m.vsum = v;
            }
            var isign: u64 = 0;
            if (r.sign_in) |sn| {
                if (signs.get(sn)) |ptr| {
                    isign = ptr;
                } else {
                    const sr = index.find(sn) orelse return error.FitqMissingPart;
                    const bits = sr.parts.bits;
                    if (bits.len == 0) return error.FitqMissingPart;
                    const s_at = alignUp(at, 16);
                    at = s_at + bits.len;
                    try k.buf.upload(s_at, bits);
                    isign = try k.buf.at(s_at);
                    try signs.put(gpa, sn, isign);
                }
            }
            mats.putAssumeCapacity(r.name, .{ .m = m, .isign = isign });
            i += 1;
            try s.synchronize();
        }

        // Build 4 coalesced calls per layer: [q, k, v, gate], [o], [mlp_gate, mlp_up], [mlp_down].
        const calls = try gpa.alloc(fdense.Call, cfg.layers * 4);
        defer gpa.free(calls);
        const prefix = cfg.tensorPrefix();
        const h = cfg.hidden;
        const q_dim = cfg.heads * cfg.head_dim;
        const kv_dim = cfg.kv_heads * cfg.head_dim;
        const inter = cfg.intermediate;
        var nbuf: [256]u8 = undefined;
        for (0..cfg.layers) |li| {
            var qkvg: fdense.Call = .{};
            try qkvg.add(try needMat(&mats, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, li }), q_dim, h), 16, @intCast(q_dim));
            try qkvg.add(try needMat(&mats, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, li }), kv_dim, h), 16, @intCast(kv_dim));
            try qkvg.add(try needMat(&mats, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, li }), kv_dim, h), 16, @intCast(kv_dim));
            try qkvg.add(try needMat(&mats, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.self_attn.gate_proj.weight", .{ prefix, li }), q_dim, h), 16, @intCast(q_dim));
            calls[li * 4 + 0] = qkvg;

            calls[li * 4 + 1] = try fdense.Call.of(try needMat(&mats, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, li }), h, q_dim), 16, @intCast(h));

            var mlp_gu: fdense.Call = .{};
            try mlp_gu.add(try needMat(&mats, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, li }), inter, h), 16, @intCast(inter));
            try mlp_gu.add(try needMat(&mats, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, li }), inter, h), 16, @intCast(inter));
            calls[li * 4 + 2] = mlp_gu;

            calls[li * 4 + 3] = try fdense.Call.of(try needMat(&mats, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, li }), h, inter), 16, @intCast(h));
        }
        std.log.info("muse_glimmer FITQ: packed {d} projections into {d} coalesced calls, initializing dense kit", .{ i, calls.len });
        k.dense = try fdense.Kit.init(gpa, d, &k.kernels, k.cap, calls);
        errdefer k.dense.deinit();
        k.work_bytes = (if (k.dense.work) |w| w.len else 0) + (if (k.dense.once) |w| w.len else 0);
        std.log.info("muse_glimmer FITQ: dense kit initialized (work={d} plan={d})", .{ k.work_bytes, plan.work });
        if (k.work_bytes > plan.work) return error.FitqStoragePlanShort;
        return k;
    }

    pub fn deinit(k: *Kit, gpa: std.mem.Allocator) void {
        k.dense.deinit();
        k.names.deinit(gpa);
        k.buf.free();
        k.kernels.unload();
        gpa.destroy(k);
    }

    pub fn lookup(k: *const Kit, full: []const u8, n: usize, kk: usize) !Weight {
        const i = k.names.get(full) orelse {
            std.log.err("FITQ: no packed projection {s}", .{full});
            return error.MissingTensor;
        };
        const t = k.dense.at(i);
        const mat = t.call.ms[0].m;
        if (mat.n != n or mat.k != kk) {
            std.log.err("FITQ {s}: [{d}, {d}], expected [{d}, {d}]", .{ full, mat.n, mat.k, n, kk });
            return error.UnexpectedTensor;
        }
        return .{ .t = t, .n = n, .k = kk };
    }

    pub fn run(k: *const Kit, s: cuda.Stream, w: Weight, x: u64, out: u64, rows: usize) !void {
        var done: usize = 0;
        while (done < rows) {
            const n: usize = @min(rows - done, k.cap);
            try k.dense.runInto(s, &k.kernels, w.t, x + done * w.k * 2, &.{out + done * w.n * 2}, &.{@intCast(w.n)}, @intCast(n));
            done += n;
        }
    }
};

fn pack(k: *const fq.Kernels, s: cuda.Stream, r: *const Record, dst: *cuda.DeviceBuffer, at: *usize, staging: *cuda.DeviceBuffer) !fq.Matrix {
    const code = try storage.recordCode(r);
    const n: u32 = @intCast(r.shape[0]);
    const kk: u32 = @intCast(r.shape[1]);
    const raw = try storage.rawBytes(r);
    const srow = r.parts.s_row;
    if (srow.len == 0) return error.FitqMissingPart;
    const w_at = alignUp(at.*, 256);
    at.* = w_at + try fq.layout(code, n, kk);
    const s_at = alignUp(at.*, 16);
    at.* = s_at + srow.len;
    try dst.upload(s_at, srow);
    var osign: u64 = 0;
    if (r.rot_out > 1) {
        const os = r.parts.out_signs;
        if (os.len == 0) return error.FitqMissingPart;
        const o_at = alignUp(at.*, 16);
        at.* = o_at + os.len;
        try dst.upload(o_at, os);
        osign = try dst.at(o_at);
    }
    try staging.upload(0, raw);
    const w = try dst.at(w_at);
    try k.repack(s, code, staging.ptr, n, kk, w);
    return .{
        .code = code,
        .w = w,
        .n = n,
        .k = kk,
        .srow = try dst.at(s_at),
        .osign = osign,
        .rot_in = @intCast(r.rot_in),
        .rot_out = @intCast(r.rot_out),
        .unit = if (r.kind == .plain8) 1.0 else r.unit,
        .vsum = 0,
    };
}

fn bf16f(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn elemF32(t: anytype, i: usize) f32 {
    if (t.dtype == .f32) return @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little));
    return bf16f(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little));
}

fn uploadNorm(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    name: []const u8,
    n: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    device_bytes: *u64,
) !u64 {
    const t = try ck.get(name);
    if (t.rank != 1 or t.shape[0] != n or (!t.is(.bf16, &.{n}) and !t.is(.f32, &.{n}))) {
        std.log.err("FITQ norm {s}: unexpected tensor", .{name});
        return error.UnexpectedTensor;
    }
    if (t.is(.bf16, &.{n})) {
        var b = try DeviceBuffer.fromHost(d, t.bytes);
        errdefer b.free();
        const ptr = b.ptr;
        try buffers.append(gpa, b);
        device_bytes.* += t.bytes.len;
        return ptr;
    }
    const out = try gpa.alloc(u16, n);
    defer gpa.free(out);
    for (out, 0..) |*o, i| o.* = core.bf16_round.bits(elemF32(t, i));
    const bytes = std.mem.sliceAsBytes(out);
    var b = try DeviceBuffer.fromHost(d, bytes);
    errdefer b.free();
    const ptr = b.ptr;
    try buffers.append(gpa, b);
    device_bytes.* += bytes.len;
    return ptr;
}

fn decodeRange(
    r: *const Record,
    sign_in: []const u8,
    rotated: bool,
    step: usize,
    row_lo: usize,
    row_hi: usize,
    q: []u8,
    w: []f32,
    orig: ?[]f32,
    scratch: ?[]f64,
    out: []u16,
) void {
    const cols = r.shape[1];
    var lo = row_lo;
    while (lo < row_hi) : (lo += step) {
        const hi = @min(lo + step, row_hi);
        core.fitq.decode.rows(r, lo, hi, q, w);
        const src: []const f32 = if (rotated) blk: {
            core.fitq.decode.original(r, sign_in, lo, hi, w, orig.?, scratch.?);
            break :blk orig.?;
        } else w;
        for (src[0 .. (hi - lo) * cols], out[lo * cols ..][0 .. (hi - lo) * cols]) |v, *o| o.* = core.bf16_round.bits(v);
    }
}

fn decodeRows(gpa: std.mem.Allocator, index: core.fitq.Index, r: *const Record, out: []u16) !void {
    const cols = r.shape[1];
    const align_m: usize = if (r.kind == .@"packed" or r.kind == .plain8) @max(16, r.rot_out) else 1;
    const step = @max(align_m, (@min(core.fitq.decode.rowStep(r), 128) / align_m) * align_m);
    const rotated = r.rot_in > 1 or r.rot_out > 1;
    const sign_in: []const u8 = if (rotated) blk: {
        if (r.sign_in) |sn| {
            const sr = index.find(sn) orelse return error.FitqMissingPart;
            break :blk sr.parts.bits;
        }
        break :blk &.{};
    } else &.{};
    const tiles = r.shape[0] / align_m;
    const max_threads: usize = 16;
    const n_threads: usize = if (tiles >= 32) @min(max_threads, tiles / 2) else 1;
    const per = step * cols;
    const q_all = try gpa.alloc(u8, n_threads * per);
    defer gpa.free(q_all);
    const w_all = try gpa.alloc(f32, n_threads * per);
    defer gpa.free(w_all);
    const orig_all: ?[]f32 = if (rotated) try gpa.alloc(f32, n_threads * per) else null;
    defer if (orig_all) |b| gpa.free(b);
    const scratch_all: ?[]f64 = if (rotated) try gpa.alloc(f64, n_threads * per) else null;
    defer if (scratch_all) |b| gpa.free(b);
    if (n_threads == 1) {
        decodeRange(r, sign_in, rotated, step, 0, r.shape[0], q_all, w_all, orig_all, scratch_all, out);
        return;
    }
    var threads: [max_threads]?std.Thread = @splat(null);
    defer for (threads[0..n_threads]) |th| if (th) |t| t.join();
    for (0..n_threads) |tid| {
        const lo = (tiles * tid / n_threads) * align_m;
        const hi = if (tid + 1 == n_threads) r.shape[0] else (tiles * (tid + 1) / n_threads) * align_m;
        const o_sl: ?[]f32 = if (orig_all) |b| b[tid * per ..][0..per] else null;
        const s_sl: ?[]f64 = if (scratch_all) |b| b[tid * per ..][0..per] else null;
        threads[tid] = try std.Thread.spawn(.{}, decodeRange, .{
            r,
            sign_in,
            rotated,
            step,
            lo,
            hi,
            q_all[tid * per ..][0..per],
            w_all[tid * per ..][0..per],
            o_sl,
            s_sl,
            out,
        });
    }
}

fn decodeToDevice(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    index: core.fitq.Index,
    r: *const Record,
    rows_n: usize,
    cols: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    device_bytes: *u64,
) !u64 {
    if (r.rank != 2 or r.shape[0] != rows_n or r.shape[1] != cols) {
        std.log.err("FITQ {s}: shape [{d},{d}] expected [{d},{d}]", .{ r.name, r.shape[0], r.dim(1), rows_n, cols });
        return error.UnexpectedTensor;
    }
    const out = try gpa.alloc(u16, rows_n * cols);
    defer gpa.free(out);
    try decodeRows(gpa, index, r, out);
    const bytes = std.mem.sliceAsBytes(out);
    var b = try DeviceBuffer.fromHost(d, bytes);
    errdefer b.free();
    const ptr = b.ptr;
    try buffers.append(gpa, b);
    device_bytes.* += bytes.len;
    return ptr;
}

pub fn load(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    cfg: *const Config,
    ck: *core.Checkpoint,
    pass_rows: usize,
) !FitqWeights {
    if (cfg.dtype != .bf16) return error.UnsupportedDtype;
    const index = ck.fitq orelse return error.MissingFitq;
    const prefix = cfg.tensorPrefix();
    var fw: FitqWeights = .{
        .gpa = gpa,
        .kit = undefined,
        .layers = &.{},
        .norms = &.{},
        .embed = 0,
        .final_norm = 0,
        .lm_head = 0,
    };
    fw.kit = Kit.init(gpa, d, s, cfg, ck, pass_rows) catch |e| {
        std.log.err("muse_glimmer FITQ Kit.init failed: {s}", .{@errorName(e)});
        return e;
    };
    errdefer fw.deinit();

    const h = cfg.hidden;
    const q_dim = cfg.heads * cfg.head_dim;
    const kv_dim = cfg.kv_heads * cfg.head_dim;
    const inter = cfg.intermediate;
    var nbuf: [256]u8 = undefined;
    const layer = try gpa.alloc(Layer, cfg.layers);
    errdefer gpa.free(layer);
    fw.layers = layer;
    const norms = try gpa.alloc(Norms, cfg.layers);
    errdefer gpa.free(norms);
    fw.norms = norms;
    for (fw.layers, fw.norms, 0..) |*ly, *nm, i| {
        ly.qkvg = fw.kit.dense.at(i * 4 + 0);
        ly.o = .{ .t = fw.kit.dense.at(i * 4 + 1), .n = h, .k = q_dim };
        ly.mlp_gu = fw.kit.dense.at(i * 4 + 2);
        ly.mlp_down = .{ .t = fw.kit.dense.at(i * 4 + 3), .n = h, .k = inter };
        ly.q_dim = @intCast(q_dim);
        ly.kv_dim = @intCast(kv_dim);
        ly.h = @intCast(h);
        ly.inter = @intCast(inter);
        nm.input = try uploadNorm(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.input_layernorm.weight", .{ prefix, i }), h, &fw.buffers, &fw.device_bytes);
        nm.post_attn = try uploadNorm(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, i }), h, &fw.buffers, &fw.device_bytes);
        nm.pre_ff = try uploadNorm(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.pre_feedforward_layernorm.weight", .{ prefix, i }), h, &fw.buffers, &fw.device_bytes);
        nm.post_ff = try uploadNorm(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}layers.{d}.post_feedforward_layernorm.weight", .{ prefix, i }), h, &fw.buffers, &fw.device_bytes);
    }
    fw.final_norm = try uploadNorm(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}norm.weight", .{prefix}), h, &fw.buffers, &fw.device_bytes);

    const embed_name = try std.fmt.bufPrint(&nbuf, "{s}embed_tokens.weight", .{prefix});
    const er = index.find(embed_name) orelse return error.MissingTensor;
    std.log.info("muse_glimmer FITQ: decoding embed_tokens", .{});
    fw.embed = try decodeToDevice(gpa, d, index, er, cfg.vocab, h, &fw.buffers, &fw.device_bytes);
    const hr = index.find("lm_head.weight") orelse return error.MissingTensor;
    std.log.info("muse_glimmer FITQ: decoding lm_head (rot_in={d}, rot_out={d})", .{ hr.rot_in, hr.rot_out });
    fw.lm_head = try decodeToDevice(gpa, d, index, hr, cfg.vocab, h, &fw.buffers, &fw.device_bytes);
    std.log.info("muse_glimmer FITQ: weights loaded", .{});
    fw.device_bytes += @as(u64, fw.kit.buf.len) + fw.kit.work_bytes;
    return fw;
}

/// Estimated GPU bytes the FITQ model needs: repacked kit + embed/lm_head BF16 copies + norms.
pub fn isFitqDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(gpa, &.{ dir, core.checkpoint.fitq_model.format.folder.model_filename }) catch return false;
    defer gpa.free(path);
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

pub fn openCheckpoint(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !core.Checkpoint {
    if (isFitqDir(gpa, io, dir)) return core.checkpoint.fitq_model.open(gpa, io, dir);
    return core.Checkpoint.openModel(gpa, io, dir);
}

pub fn textWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const cfg = try Config.read(gpa, io, dir);
    var ck = try openCheckpoint(gpa, io, dir);
    defer ck.close();
    const index = ck.fitq orelse return error.MissingFitq;
    const rows = @min(@import("cuda_backend.zig").prompt_rows, cfg.max_position);
    const plan = try storage.Plan.of(index, rows, 148);
    var total: u64 = 0;
    total = try std.math.add(u64, total, try std.math.add(u64, try std.math.add(u64, try std.math.add(u64, plan.buf, plan.work), plan.staging), plan.ones));
    total = try std.math.add(u64, total, 2 * @as(u64, cfg.vocab) * cfg.hidden * 2);
    total = try std.math.add(u64, total, @as(u64, 4 * cfg.layers + 1) * cfg.hidden * 2);
    return total;
}
