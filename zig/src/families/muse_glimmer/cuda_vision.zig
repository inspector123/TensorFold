//! Native CUDA Vision Tower, Projector, and Media Processor for Muse Glimmer 1.5 (images + video).
//! Loads vision weights from either BF16/FP16 safetensors or FITQ 1.0 (exact / int8row) checkpoints.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg_mod = @import("cuda_config.zig");
const kern = @import("cuda_kernels.zig");
const linear = @import("cuda_linear.zig");
const layout = @import("cuda_layout.zig");
const fitq_mod = @import("cuda_fitq.zig");
const VisionConfig = @import("vision_config.zig").VisionConfig;
pub const media = @import("media.zig");

const Allocator = std.mem.Allocator;
const DeviceBuffer = cuda.DeviceBuffer;
const Dtype = cfg_mod.Dtype;
const Record = core.fitq.Record;

pub const Limits = struct {
    image_tokens: u32 = 4096,
    max_images: u32 = 32,
    video_tokens: u32 = 16384,
    max_videos: u32 = 8,
    max_frames: u32 = 600,
};

pub const VisSpan = struct {
    pos: u32,
    count: u32,
    src_row: u32,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub const VisionOps = struct {
    mod: cuda.Module,
    patch_embed: cuda.Function,
    layer_norm: cuda.Function,
    rms_norm_weightless: cuda.Function,
    add_bias: cuda.Function,
    bias_gelu: cuda.Function,
    gelu: cuda.Function,
    bias_res_add: cuda.Function,
    permute: cuda.Function,
    rope2d: cuda.Function,
    attn: cuda.Function,
    video_pool: cuda.Function,
    pixel_shuffle: cuda.Function,
    embed_override: cuda.Function,

    pub fn load(d: *const cuda.Driver) !VisionOps {
        if (!kern.available) return error.BuiltWithoutKernels;
        return loadImage(d, kern.images.vision);
    }

    pub fn loadImage(d: *const cuda.Driver, img: []const u8) !VisionOps {
        var mod = try cuda.Module.load(d, img);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .patch_embed = try mod.function("tf_mg_vis_patch_embed"),
            .layer_norm = try mod.function("tf_mg_vis_layer_norm"),
            .rms_norm_weightless = try mod.function("tf_mg_vis_rms_norm_weightless"),
            .add_bias = try mod.function("tf_mg_vis_add_bias"),
            .bias_gelu = try mod.function("tf_mg_vis_bias_gelu"),
            .gelu = try mod.function("tf_mg_vis_gelu"),
            .bias_res_add = try mod.function("tf_mg_vis_bias_res_add"),
            .permute = try mod.function("tf_mg_vis_permute"),
            .rope2d = try mod.function("tf_mg_vis_rope2d"),
            .attn = try mod.function("tf_mg_vis_attn"),
            .video_pool = try mod.function("tf_mg_vis_video_pool"),
            .pixel_shuffle = try mod.function("tf_mg_vis_pixel_shuffle"),
            .embed_override = try mod.function("tf_mg_vis_embed_override"),
        };
    }

    pub fn unload(o: *VisionOps) void {
        o.mod.unload();
    }

    pub fn launchPatchEmbed(
        o: *const VisionOps,
        s: cuda.Stream,
        pixels: u64,
        w: u64,
        pos_emb: u64,
        out: u64,
        n: u32,
        k: u32,
        d_dim: u32,
        gh: u32,
        gw: u32,
        pos_h: u32,
        pos_w: u32,
        use_ij: u32,
    ) !void {
        var a: cuda.Args = .{};
        a.add(pixels);
        a.add(w);
        a.add(pos_emb);
        a.add(out);
        a.add(n);
        a.add(k);
        a.add(d_dim);
        a.add(gh);
        a.add(gw);
        a.add(pos_h);
        a.add(pos_w);
        a.add(use_ij);
        try cuda.launch.launch(o.patch_embed, .{ .grid = .{ .x = ceilDiv(d_dim, 4), .y = n }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn launchLayerNorm(o: *const VisionOps, s: cuda.Stream, x: u64, w: u64, b: u64, y: u64, rows: u32, d_dim: u32, eps: f32) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(w);
        a.add(b);
        a.add(y);
        a.add(rows);
        a.add(d_dim);
        a.add(eps);
        try cuda.launch.launch(o.layer_norm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn launchRmsNormWeightless(o: *const VisionOps, s: cuda.Stream, x: u64, y: u64, rows: u32, d_dim: u32, eps: f32) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(y);
        a.add(rows);
        a.add(d_dim);
        a.add(eps);
        try cuda.launch.launch(o.rms_norm_weightless, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn launchAddBias(o: *const VisionOps, s: cuda.Stream, y: u64, b: u64, rows: u32, d_dim: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(b);
        a.add(rows);
        a.add(d_dim);
        try cuda.launch.launch(o.add_bias, .{ .grid = .{ .x = ceilDiv(d_dim, 32), .y = ceilDiv(rows, 8) }, .block = .{ .x = 32, .y = 8 } }, s, &a);
    }

    pub fn launchBiasGelu(o: *const VisionOps, s: cuda.Stream, y: u64, b: u64, rows: u32, d_dim: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(b);
        a.add(rows);
        a.add(d_dim);
        try cuda.launch.launch(o.bias_gelu, .{ .grid = .{ .x = ceilDiv(d_dim, 32), .y = ceilDiv(rows, 8) }, .block = .{ .x = 32, .y = 8 } }, s, &a);
    }

    pub fn launchGelu(o: *const VisionOps, s: cuda.Stream, y: u64, rows: u32, d_dim: u32) !void {
        var a: cuda.Args = .{};
        a.add(y);
        a.add(rows);
        a.add(d_dim);
        try cuda.launch.launch(o.gelu, .{ .grid = .{ .x = ceilDiv(d_dim, 32), .y = ceilDiv(rows, 8) }, .block = .{ .x = 32, .y = 8 } }, s, &a);
    }

    pub fn launchBiasResAdd(o: *const VisionOps, s: cuda.Stream, res: u64, upd: u64, b: u64, rows: u32, d_dim: u32) !void {
        var a: cuda.Args = .{};
        a.add(res);
        a.add(upd);
        a.add(b);
        a.add(rows);
        a.add(d_dim);
        try cuda.launch.launch(o.bias_res_add, .{ .grid = .{ .x = ceilDiv(d_dim, 32), .y = ceilDiv(rows, 8) }, .block = .{ .x = 32, .y = 8 } }, s, &a);
    }

    pub fn launchPermute(o: *const VisionOps, s: cuda.Stream, src: u64, dst: u64, perm: u64, rows: u32, d_dim: u32) !void {
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(perm);
        a.add(rows);
        a.add(d_dim);
        try cuda.launch.launch(o.permute, .{ .grid = .{ .x = ceilDiv(d_dim / 4, 32), .y = ceilDiv(rows, 8) }, .block = .{ .x = 32, .y = 8 } }, s, &a);
    }

    pub fn launchRope2d(o: *const VisionOps, s: cuda.Stream, q: u64, k: u64, cos_tbl: u64, sin_tbl: u64, rows: u32, n_heads: u32, head_dim: u32, half_dim: u32) !void {
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k);
        a.add(cos_tbl);
        a.add(sin_tbl);
        a.add(rows);
        a.add(n_heads);
        a.add(head_dim);
        a.add(half_dim);
        try cuda.launch.launch(o.rope2d, .{ .grid = .{ .x = ceilDiv(n_heads * half_dim, 32), .y = ceilDiv(rows, 8) }, .block = .{ .x = 32, .y = 8 } }, s, &a);
    }

    pub fn launchAttn(o: *const VisionOps, s: cuda.Stream, q: u64, k: u64, v: u64, out: u64, seg_bounds: u64, rows: u32, n_heads: u32, head_dim: u32, full_attn: u32, sm_scale: f32) !void {
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k);
        a.add(v);
        a.add(out);
        a.add(seg_bounds);
        a.add(rows);
        a.add(n_heads);
        a.add(head_dim);
        a.add(full_attn);
        a.add(sm_scale);
        try cuda.launch.launch(o.attn, .{ .grid = .{ .x = n_heads, .y = ceilDiv(rows, 4) }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn launchVideoPool(o: *const VisionOps, s: cuda.Stream, src: u64, dst: u64, gh: u32, gw: u32, d_dim: u32) !void {
        const n_out = (gh / 2) * (gw / 2);
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(gh);
        a.add(gw);
        a.add(d_dim);
        try cuda.launch.launch(o.video_pool, .{ .grid = .{ .x = ceilDiv(d_dim, 32), .y = ceilDiv(n_out, 8) }, .block = .{ .x = 32, .y = 8 } }, s, &a);
    }

    pub fn launchPixelShuffle(o: *const VisionOps, s: cuda.Stream, src: u64, dst: u64, gh: u32, gw: u32, d_dim: u32) !void {
        const n_out = (gh / 2) * (gw / 2);
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(gh);
        a.add(gw);
        a.add(d_dim);
        try cuda.launch.launch(o.pixel_shuffle, .{ .grid = .{ .x = ceilDiv(d_dim, 32), .y = ceilDiv(n_out, 8) }, .block = .{ .x = 32, .y = 8 } }, s, &a);
    }

    pub fn launchEmbedOverride(
        o: *const VisionOps,
        s: cuda.Stream,
        src: u64,
        dst: u64,
        count: u32,
        d_dim: u32,
        src_row: u32,
        dst_row: u32,
        dtype: Dtype,
    ) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(count);
        a.add(d_dim);
        a.add(src_row);
        a.add(dst_row);
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.embed_override, .{ .grid = .{ .x = ceilDiv(d_dim, 32), .y = ceilDiv(count, 8) }, .block = .{ .x = 32, .y = 8 } }, s, &a);
    }
};

const LayerWeights = struct {
    norm1_w: u64,
    norm1_b: u64,
    q_w: u64,
    q_b: u64,
    k_w: u64,
    k_b: u64,
    v_w: u64,
    v_b: u64,
    proj_w: u64,
    proj_b: u64,
    norm2_w: u64,
    norm2_b: u64,
    fc1_w: u64,
    fc1_b: u64,
    fc2_w: u64,
    fc2_b: u64,
};

const VisionWeights = struct {
    patch_w: u64,
    pos_emb: u64,
    ln_pre_w: u64,
    ln_pre_b: u64,
    ln_post_w: u64,
    ln_post_b: u64,
    layers: []LayerWeights,
    adapter_fc1_w: u64,
    adapter_fc2_w: u64,
    proj_w: u64,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    device_bytes: u64 = 0,

    fn deinit(self: *VisionWeights, gpa: Allocator) void {
        for (self.buffers.items) |*b| b.free();
        self.buffers.deinit(gpa);
        if (self.layers.len > 0) gpa.free(self.layers);
        self.* = undefined;
    }
};

fn decodeRecordToBf16(gpa: Allocator, r: *const Record, expected_numel: usize) ![]u16 {
    if (r.rank != 2 or r.shape[0] * r.shape[1] != expected_numel) return error.UnexpectedTensor;
    const rows = r.shape[0];
    const cols = r.shape[1];
    const out = try gpa.alloc(u16, expected_numel);
    errdefer gpa.free(out);
    const step = core.fitq.decode.rowStep(r);
    const q = try gpa.alloc(u8, step * cols);
    defer gpa.free(q);
    const w = try gpa.alloc(f32, step * cols);
    defer gpa.free(w);
    var lo: usize = 0;
    while (lo < rows) : (lo += step) {
        const hi = @min(lo + step, rows);
        core.fitq.decode.rows(r, lo, hi, q, w);
        for (w[0 .. (hi - lo) * cols], out[lo * cols ..][0 .. (hi - lo) * cols]) |v, *o| {
            o.* = core.bf16_round.bits(v);
        }
    }
    return out;
}

fn loadTensorBf16(
    gpa: Allocator,
    d: *const cuda.Driver,
    ck: *core.Checkpoint,
    name: []const u8,
    expected_numel: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    device_bytes: *u64,
) !u64 {
    if (ck.fitq) |*index| {
        if (index.find(name)) |r| {
            if (r.kind != .exact) {
                const out = try decodeRecordToBf16(gpa, r, expected_numel);
                defer gpa.free(out);
                const bytes = std.mem.sliceAsBytes(out);
                var b = try DeviceBuffer.fromHost(d, bytes);
                errdefer b.free();
                const ptr = b.ptr;
                try buffers.append(gpa, b);
                device_bytes.* += bytes.len;
                return ptr;
            }
        }
    }
    const t = try ck.get(name);
    if (t.numel() != expected_numel) {
        std.log.err("Muse vision {s}: numel {d}, expected {d}", .{ name, t.numel(), expected_numel });
        return error.UnexpectedTensor;
    }
    if (t.dtype == .bf16) {
        var b = try DeviceBuffer.fromHost(d, t.bytes);
        errdefer b.free();
        const ptr = b.ptr;
        try buffers.append(gpa, b);
        device_bytes.* += t.bytes.len;
        return ptr;
    }
    const out = try gpa.alloc(u16, expected_numel);
    defer gpa.free(out);
    switch (t.dtype) {
        .f32 => {
            for (out, 0..) |*o, i| {
                const v: f32 = @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little));
                o.* = core.bf16_round.bits(v);
            }
        },
        .f16 => {
            for (out, 0..) |*o, i| {
                const h: f16 = @bitCast(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little));
                o.* = core.bf16_round.bits(@floatCast(h));
            }
        },
        else => return error.UnsupportedDtype,
    }
    const bytes = std.mem.sliceAsBytes(out);
    var b = try DeviceBuffer.fromHost(d, bytes);
    errdefer b.free();
    const ptr = b.ptr;
    try buffers.append(gpa, b);
    device_bytes.* += bytes.len;
    return ptr;
}

fn loadWeights(gpa: Allocator, d: *const cuda.Driver, ck: *core.Checkpoint, cfg: VisionConfig) !VisionWeights {
    const D: usize = cfg.hidden_size;
    const F: usize = cfg.intermediate_size;
    const P: usize = cfg.projector_hidden_size;
    const out_h: usize = cfg.out_hidden_size;
    const H_txt: usize = cfg.text_hidden_size;
    const K_patch: usize = cfg.patchInputDim();
    const n_pos: usize = @as(usize, cfg.pos_emb_height) * cfg.pos_emb_width;

    var buffers: std.ArrayList(DeviceBuffer) = .empty;
    errdefer {
        for (buffers.items) |*b| b.free();
        buffers.deinit(gpa);
    }
    var device_bytes: u64 = 0;

    const layers = try gpa.alloc(LayerWeights, cfg.num_hidden_layers);
    errdefer gpa.free(layers);

    var pbuf: [160]u8 = undefined;
    var nbuf: [192]u8 = undefined;
    for (layers, 0..) |*l, i| {
        const p = try std.fmt.bufPrint(&pbuf, "model.vision_tower.layers.{d}", .{i});
        l.* = .{
            .norm1_w = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.norm1.weight", .{p}), D, &buffers, &device_bytes),
            .norm1_b = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.norm1.bias", .{p}), D, &buffers, &device_bytes),
            .q_w = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.q_proj.weight", .{p}), D * D, &buffers, &device_bytes),
            .q_b = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.q_proj.bias", .{p}), D, &buffers, &device_bytes),
            .k_w = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.k_proj.weight", .{p}), D * D, &buffers, &device_bytes),
            .k_b = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.k_proj.bias", .{p}), D, &buffers, &device_bytes),
            .v_w = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.v_proj.weight", .{p}), D * D, &buffers, &device_bytes),
            .v_b = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.v_proj.bias", .{p}), D, &buffers, &device_bytes),
            .proj_w = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.proj.weight", .{p}), D * D, &buffers, &device_bytes),
            .proj_b = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.attn.proj.bias", .{p}), D, &buffers, &device_bytes),
            .norm2_w = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.norm2.weight", .{p}), D, &buffers, &device_bytes),
            .norm2_b = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.norm2.bias", .{p}), D, &buffers, &device_bytes),
            .fc1_w = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.mlp.fc1.weight", .{p}), F * D, &buffers, &device_bytes),
            .fc1_b = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.mlp.fc1.bias", .{p}), F, &buffers, &device_bytes),
            .fc2_w = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.mlp.fc2.weight", .{p}), D * F, &buffers, &device_bytes),
            .fc2_b = try loadTensorBf16(gpa, d, ck, try std.fmt.bufPrint(&nbuf, "{s}.mlp.fc2.bias", .{p}), D, &buffers, &device_bytes),
        };
    }

    return .{
        .patch_w = try loadTensorBf16(gpa, d, ck, "model.vision_tower.patch_embedder.patch_embedding.weight", D * K_patch, &buffers, &device_bytes),
        .pos_emb = try loadTensorBf16(gpa, d, ck, "model.vision_tower.patch_embedder.position_embedding_table.weight", n_pos * D, &buffers, &device_bytes),
        .ln_pre_w = try loadTensorBf16(gpa, d, ck, "model.vision_tower.ln_pre.weight", D, &buffers, &device_bytes),
        .ln_pre_b = try loadTensorBf16(gpa, d, ck, "model.vision_tower.ln_pre.bias", D, &buffers, &device_bytes),
        .ln_post_w = try loadTensorBf16(gpa, d, ck, "model.vision_tower.ln_post.weight", D, &buffers, &device_bytes),
        .ln_post_b = try loadTensorBf16(gpa, d, ck, "model.vision_tower.ln_post.bias", D, &buffers, &device_bytes),
        .layers = layers,
        .adapter_fc1_w = try loadTensorBf16(gpa, d, ck, "model.vision_adapter.fc1.weight", P * out_h, &buffers, &device_bytes),
        .adapter_fc2_w = try loadTensorBf16(gpa, d, ck, "model.vision_adapter.fc2.weight", P * P, &buffers, &device_bytes),
        .proj_w = try loadTensorBf16(gpa, d, ck, "model.vision_projection.weight", H_txt * P, &buffers, &device_bytes),
        .buffers = buffers,
        .device_bytes = device_bytes,
    };
}

pub fn weightBytes(gpa: Allocator, io: std.Io, dir: []const u8) !u64 {
    const cfg = (try VisionConfig.loadFromDir(gpa, io, dir)) orelse return error.VisionNotEnabled;
    const D: u64 = cfg.hidden_size;
    const F: u64 = cfg.intermediate_size;
    const P: u64 = cfg.projector_hidden_size;
    const out_h: u64 = cfg.out_hidden_size;
    const H_txt: u64 = cfg.text_hidden_size;
    const K_patch: u64 = cfg.patchInputDim();
    const n_pos: u64 = @as(u64, cfg.pos_emb_height) * cfg.pos_emb_width;
    const per_layer: u64 = 4 * D * D + 2 * D * F + 9 * D + F;
    const total_params: u64 =
        @as(u64, cfg.num_hidden_layers) * per_layer +
        D * K_patch + n_pos * D + 4 * D +
        P * out_h + P * P + H_txt * P;
    // BF16 weights + ~256 MiB for scratch/workspace.
    return total_params * 2 + (256 << 20);
}

pub const Vision = struct {
    pub const video = struct {
        pub const Source = media.VideoSource;
        pub const Sink = media.FrameSink;
    };
    pub const video_time_first = true;

    gpa: Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    cfg: VisionConfig,
    limits: Limits,
    marks: struct { open: u32, image: u32, close: u32 },
    mark_ids: [3]u32,
    video_ids: ?[4]u32,
    video_group_open: u32 = 200082,
    video_group_close: u32 = 200083,
    video_group_separator: u32 = 200087,
    ops: VisionOps,
    weights: VisionWeights,
    lin: linear.LinearRunner,

    // Lazily grown reusable device scratch buffers.
    cap_patches: u32 = 0,
    pixels_buf: ?DeviceBuffer = null,
    x_a: ?DeviceBuffer = null,
    x_b: ?DeviceBuffer = null,
    q_buf: ?DeviceBuffer = null,
    k_buf: ?DeviceBuffer = null,
    v_buf: ?DeviceBuffer = null,
    mlp_buf: ?DeviceBuffer = null,
    ad1_buf: ?DeviceBuffer = null,
    ad2_buf: ?DeviceBuffer = null,
    perm_buf: ?DeviceBuffer = null,
    inv_perm_buf: ?DeviceBuffer = null,
    seg_bounds_buf: ?DeviceBuffer = null,
    cos_buf: ?DeviceBuffer = null,
    sin_buf: ?DeviceBuffer = null,

    pub fn open(gpa: Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, limits: Limits) !*Vision {
        const cfg = (try VisionConfig.loadFromDir(gpa, io, dir)) orelse return error.VisionNotEnabled;
        if (cfg.headDim() != 96) return error.InvalidVisionGrid;

        var ck = try fitq_mod.openCheckpoint(gpa, io, dir);
        defer ck.close();

        var ops = try VisionOps.load(d);
        errdefer ops.unload();
        var weights = try loadWeights(gpa, d, &ck, cfg);
        errdefer weights.deinit(gpa);
        var lin = try linear.LinearRunner.open(gpa, d, .bf16, layout.default_workspace_bytes);
        errdefer lin.deinit();

        const v = try gpa.create(Vision);
        v.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .cfg = cfg,
            .limits = limits,
            .marks = .{ .open = 200080, .image = cfg.image_token_id, .close = 200081 },
            .mark_ids = .{ 200080, cfg.image_token_id, 200081 },
            .video_ids = .{ 200082, cfg.video_token_id, 200087, 200083 },
            .ops = ops,
            .weights = weights,
            .lin = lin,
        };
        return v;
    }

    fn freeScratch(self: *Vision) void {
        if (self.pixels_buf) |*b| b.free();
        if (self.x_a) |*b| b.free();
        if (self.x_b) |*b| b.free();
        if (self.q_buf) |*b| b.free();
        if (self.k_buf) |*b| b.free();
        if (self.v_buf) |*b| b.free();
        if (self.mlp_buf) |*b| b.free();
        if (self.ad1_buf) |*b| b.free();
        if (self.ad2_buf) |*b| b.free();
        if (self.perm_buf) |*b| b.free();
        if (self.inv_perm_buf) |*b| b.free();
        if (self.seg_bounds_buf) |*b| b.free();
        if (self.cos_buf) |*b| b.free();
        if (self.sin_buf) |*b| b.free();
        self.pixels_buf = null;
        self.x_a = null;
        self.x_b = null;
        self.q_buf = null;
        self.k_buf = null;
        self.v_buf = null;
        self.mlp_buf = null;
        self.ad1_buf = null;
        self.ad2_buf = null;
        self.perm_buf = null;
        self.inv_perm_buf = null;
        self.seg_bounds_buf = null;
        self.cos_buf = null;
        self.sin_buf = null;
        self.cap_patches = 0;
    }

    pub fn deinit(self: *Vision) void {
        self.freeScratch();
        self.lin.deinit();
        self.weights.deinit(self.gpa);
        self.ops.unload();
        self.gpa.destroy(self);
    }

    fn ensureScratch(self: *Vision, n_patches: u32) !void {
        if (n_patches <= self.cap_patches) return;
        self.freeScratch();
        const cap: u32 = @max(n_patches, 1024);
        const cap_tok: usize = @max(@as(usize, 1), @as(usize, cap) / 4);
        const D: usize = self.cfg.hidden_size;
        const F: usize = self.cfg.intermediate_size;
        const K_p: usize = self.cfg.patchInputDim();
        const half_d: usize = self.cfg.headDim() / 2;
        const mlp_elems: usize = @max(@as(usize, cap) * F, cap_tok * @max(@as(usize, self.cfg.out_hidden_size), @as(usize, self.cfg.text_hidden_size)));

        errdefer self.freeScratch();
        self.pixels_buf = try DeviceBuffer.alloc(self.d, @as(usize, cap) * K_p * @sizeOf(f32));
        self.x_a = try DeviceBuffer.alloc(self.d, @as(usize, cap) * D * 2);
        self.x_b = try DeviceBuffer.alloc(self.d, @as(usize, cap) * D * 2);
        self.q_buf = try DeviceBuffer.alloc(self.d, @as(usize, cap) * D * 2);
        self.k_buf = try DeviceBuffer.alloc(self.d, @as(usize, cap) * D * 2);
        self.v_buf = try DeviceBuffer.alloc(self.d, @as(usize, cap) * D * 2);
        self.mlp_buf = try DeviceBuffer.alloc(self.d, mlp_elems * 2);
        self.ad1_buf = try DeviceBuffer.alloc(self.d, cap_tok * @as(usize, self.cfg.projector_hidden_size) * 2);
        self.ad2_buf = try DeviceBuffer.alloc(self.d, cap_tok * @as(usize, self.cfg.projector_hidden_size) * 2);
        self.perm_buf = try DeviceBuffer.alloc(self.d, @as(usize, cap) * @sizeOf(u32));
        self.inv_perm_buf = try DeviceBuffer.alloc(self.d, @as(usize, cap) * @sizeOf(u32));
        self.seg_bounds_buf = try DeviceBuffer.alloc(self.d, @as(usize, cap) * 2 * @sizeOf(u32));
        self.cos_buf = try DeviceBuffer.alloc(self.d, @as(usize, cap) * half_d * @sizeOf(f32));
        self.sin_buf = try DeviceBuffer.alloc(self.d, @as(usize, cap) * half_d * @sizeOf(f32));
        self.cap_patches = cap;
    }

    pub fn prepare(self: *Vision, a: Allocator, bytes: []const u8, max_tokens: u32) !media.PreparedImage {
        return media.prepareImage(self.io, a, &self.cfg, bytes, max_tokens);
    }

    pub fn prepareVideo(self: *Vision, a: Allocator, src: media.VideoSource, max_tokens: u32, max_frames: u32) !media.PreparedVideo {
        return media.prepareVideo(a, &self.cfg, src, max_tokens, max_frames);
    }

    /// Encodes one image (pool_factor=1) or video frame pair (pool_factor=2) into `dst` (BF16 [out_tokens, text_hidden]).
    pub fn encode(
        self: *Vision,
        s: cuda.Stream,
        pixels: []const f32,
        gh: u32,
        gw: u32,
        pool_factor: u32,
        dst: u64,
    ) !u32 {
        if (gh == 0 or gw == 0 or (pool_factor != 1 and pool_factor != 2)) return error.InvalidVisionGrid;
        const denom = self.cfg.merge_size * pool_factor;
        if (gh % denom != 0 or gw % denom != 0) return error.InvalidVisionGrid;

        const n_patches: u32 = gh * gw;
        const K_p = self.cfg.patchInputDim();
        if (pixels.len != @as(usize, n_patches) * @as(usize, K_p)) return error.InvalidVisionPixels;

        try self.ensureScratch(n_patches);

        // 1. Build 32x32 sparse window permutation, inverse permutation, and per-row window bounds on host.
        const perm = try self.gpa.alloc(u32, n_patches);
        defer self.gpa.free(perm);
        const inv_perm = try self.gpa.alloc(u32, n_patches);
        defer self.gpa.free(inv_perm);
        const bounds = try self.gpa.alloc(u32, @as(usize, n_patches) * 2);
        defer self.gpa.free(bounds);

        const win_h = self.cfg.pos_emb_height;
        const win_w = self.cfg.pos_emb_width;
        var idx: u32 = 0;
        var wr: u32 = 0;
        while (wr < gh) : (wr += win_h) {
            const r_end = @min(wr + win_h, gh);
            var wc: u32 = 0;
            while (wc < gw) : (wc += win_w) {
                const c_end = @min(wc + win_w, gw);
                const seg_start = idx;
                for (wr..r_end) |r| {
                    for (wc..c_end) |c| {
                        const orig: u32 = @intCast(r * gw + c);
                        perm[idx] = orig;
                        inv_perm[orig] = idx;
                        idx += 1;
                    }
                }
                const seg_end = idx;
                for (seg_start..seg_end) |k| {
                    bounds[k * 2] = seg_start;
                    bounds[k * 2 + 1] = seg_end;
                }
            }
        }

        // 2. Build 2D RoPE cos/sin tables in window-permuted order.
        const half_d: usize = self.cfg.headDim() / 2; // 48
        const quarter_d: usize = half_d / 2; // 24
        var inv_freq: [24]f64 = undefined;
        const theta: f64 = @floatCast(self.cfg.rope_theta);
        for (0..quarter_d) |j| {
            const exp = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(half_d));
            inv_freq[j] = 1.0 / std.math.pow(f64, theta, exp);
        }
        const cos_host = try self.gpa.alloc(f32, @as(usize, n_patches) * half_d);
        defer self.gpa.free(cos_host);
        const sin_host = try self.gpa.alloc(f32, @as(usize, n_patches) * half_d);
        defer self.gpa.free(sin_host);
        for (0..n_patches) |p| {
            const orig = perm[p];
            const h_id: f64 = @floatFromInt((orig / gw) + 1);
            const w_id: f64 = @floatFromInt((orig % gw) + 1);
            const base = p * half_d;
            for (0..quarter_d) |j| {
                const aw = w_id * inv_freq[j];
                cos_host[base + j] = @floatCast(@cos(aw));
                sin_host[base + j] = @floatCast(@sin(aw));
                const ah = h_id * inv_freq[j];
                cos_host[base + quarter_d + j] = @floatCast(@cos(ah));
                sin_host[base + quarter_d + j] = @floatCast(@sin(ah));
            }
        }

        // 3. Upload inputs and tables (sync stream first so previous scratch uses complete).
        try s.synchronize();
        try self.pixels_buf.?.upload(0, std.mem.sliceAsBytes(pixels));
        try self.perm_buf.?.upload(0, std.mem.sliceAsBytes(perm));
        try self.inv_perm_buf.?.upload(0, std.mem.sliceAsBytes(inv_perm));
        try self.seg_bounds_buf.?.upload(0, std.mem.sliceAsBytes(bounds));
        try self.cos_buf.?.upload(0, std.mem.sliceAsBytes(cos_host));
        try self.sin_buf.?.upload(0, std.mem.sliceAsBytes(sin_host));

        const D = self.cfg.hidden_size;
        const F = self.cfg.intermediate_size;
        const P = self.cfg.projector_hidden_size;
        const H_txt = self.cfg.text_hidden_size;
        const eps = self.cfg.layer_norm_eps;

        const xa = self.x_a.?.ptr;
        const xb = self.x_b.?.ptr;
        const q = self.q_buf.?.ptr;
        const k = self.k_buf.?.ptr;
        const v = self.v_buf.?.ptr;
        const mlp = self.mlp_buf.?.ptr;
        const ad1 = self.ad1_buf.?.ptr;
        const ad2 = self.ad2_buf.?.ptr;

        // 4. Patch embedding + bilinear interpolated 2D pos embedding -> x_a.
        try self.ops.launchPatchEmbed(
            s,
            self.pixels_buf.?.ptr,
            self.weights.patch_w,
            self.weights.pos_emb,
            xa,
            n_patches,
            K_p,
            D,
            gh,
            gw,
            self.cfg.pos_emb_height,
            self.cfg.pos_emb_width,
            if (self.cfg.use_ij_pos_encoding) 1 else 0,
        );

        // ln_pre: x_a -> x_b.
        try self.ops.launchLayerNorm(s, xa, self.weights.ln_pre_w, self.weights.ln_pre_b, xb, n_patches, D, eps);

        // Permute into window order: x_b -> x_a.
        try self.ops.launchPermute(s, xb, xa, self.perm_buf.?.ptr, n_patches, D);

        // 50 ViT blocks.
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.headDim())));
        for (self.weights.layers, 0..) |lw, li| {
            try self.ops.launchLayerNorm(s, xa, lw.norm1_w, lw.norm1_b, xb, n_patches, D, eps);

            try self.lin.project(s, n_patches, xb, lw.q_w, q, D, D, false);
            try self.ops.launchAddBias(s, q, lw.q_b, n_patches, D);
            try self.lin.project(s, n_patches, xb, lw.k_w, k, D, D, false);
            try self.ops.launchAddBias(s, k, lw.k_b, n_patches, D);
            try self.lin.project(s, n_patches, xb, lw.v_w, v, D, D, false);
            try self.ops.launchAddBias(s, v, lw.v_b, n_patches, D);

            try self.ops.launchRope2d(
                s,
                q,
                k,
                self.cos_buf.?.ptr,
                self.sin_buf.?.ptr,
                n_patches,
                self.cfg.num_attention_heads,
                self.cfg.headDim(),
                @intCast(half_d),
            );

            try self.ops.launchAttn(
                s,
                q,
                k,
                v,
                xb,
                self.seg_bounds_buf.?.ptr,
                n_patches,
                self.cfg.num_attention_heads,
                self.cfg.headDim(),
                if (self.cfg.is_full_layer[li]) 1 else 0,
                sm_scale,
            );

            try self.lin.project(s, n_patches, xb, lw.proj_w, q, D, D, false);
            try self.ops.launchBiasResAdd(s, xa, q, lw.proj_b, n_patches, D);

            try self.ops.launchLayerNorm(s, xa, lw.norm2_w, lw.norm2_b, xb, n_patches, D, eps);
            try self.lin.project(s, n_patches, xb, lw.fc1_w, mlp, F, D, false);
            try self.ops.launchBiasGelu(s, mlp, lw.fc1_b, n_patches, F);
            try self.lin.project(s, n_patches, mlp, lw.fc2_w, q, D, F, false);
            try self.ops.launchBiasResAdd(s, xa, q, lw.fc2_b, n_patches, D);
        }

        // Unpermute back to raster (gh, gw): x_a -> x_b.
        try self.ops.launchPermute(s, xa, xb, self.inv_perm_buf.?.ptr, n_patches, D);

        // ln_post: x_b -> x_a.
        try self.ops.launchLayerNorm(s, xb, self.weights.ln_post_w, self.weights.ln_post_b, xa, n_patches, D, eps);

        // Optional video 2x2 spatial average pooling: x_a -> x_b.
        var cur_ptr = xa;
        var cur_gh = gh;
        var cur_gw = gw;
        if (pool_factor == 2) {
            try self.ops.launchVideoPool(s, xa, xb, gh, gw, D);
            cur_ptr = xb;
            cur_gh = gh / 2;
            cur_gw = gw / 2;
        }

        // 2x2 channel-major pixel shuffle -> mlp_buf [out_tokens, 6144].
        const out_tokens: u32 = (cur_gh / 2) * (cur_gw / 2);
        try self.ops.launchPixelShuffle(s, cur_ptr, mlp, cur_gh, cur_gw, D);

        // vision_adapter.fc1 [6144 -> 4096] + exact erf GELU.
        try self.lin.project(s, out_tokens, mlp, self.weights.adapter_fc1_w, ad1, P, self.cfg.out_hidden_size, false);
        try self.ops.launchGelu(s, ad1, out_tokens, P);

        // vision_adapter.fc2 [4096 -> 4096] + exact erf GELU.
        try self.lin.project(s, out_tokens, ad1, self.weights.adapter_fc2_w, ad2, P, P, false);
        try self.ops.launchGelu(s, ad2, out_tokens, P);

        // vision_projection [4096 -> 6656] -> mlp_buf.
        try self.lin.project(s, out_tokens, ad2, self.weights.proj_w, mlp, H_txt, P, false);

        // perception_emb_norm (weightless RMSNorm eps=1e-5) -> dst [out_tokens, 6656].
        try self.ops.launchRmsNormWeightless(s, mlp, dst, out_tokens, H_txt, self.cfg.perception_norm_eps);
        try s.synchronize();
        return out_tokens;
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.InvalidVisionGrid => "Muse Glimmer vision: image/video grid dimensions do not match merge and pool factors",
            error.InvalidVisionPixels => "Muse Glimmer vision: prepared pixel buffer length does not match grid patches",
            error.VisionNotEnabled => "Muse Glimmer vision: checkpoint has no vision_config or --vision was not passed",
            error.VisionNotLoaded => "Muse Glimmer vision: vision tower was not loaded",
            else => null,
        };
    }
};
