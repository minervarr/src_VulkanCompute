// SPDX-License-Identifier: AGPL-3.0-only
// Raster2D: recording into one host data block, then one compiled graph per flush.
#include "vkc/raster.hh"

#include <algorithm>
#include <cstring>
#include <vector>

#include "vkc/embedded.hh"

namespace vkc::blocks {
namespace {

struct AccumPush { std::uint32_t edgeOff, count, w, h; };
struct PaintPush {
    std::uint32_t dstOff, stride, w, h;
    std::int32_t originX, originY;
    std::uint32_t kind, spread, solidOrAlpha, table, tableW, tableH, fold;
    float inv[6], prm[6];
};
struct BlendPush { std::uint32_t count, srcW, dstW, dstOff, opacity, planeOff, hasPlane, gx; };
static_assert(sizeof(PaintPush) <= 128, "push constants beyond the guaranteed minimum");

constexpr std::uint32_t kMaxGroups = 65535;

struct Op {
    enum class Kind { Clear, Fill, Blend } kind;
    int dst = 0, src = -1;
    std::uint32_t colour = 0;
    AccumPush accum{};
    PaintPush paint{};
    BlendPush blend{};
};

struct SurfaceRec {
    std::unique_ptr<Buffer> buffer;
    std::uint32_t w = 0, h = 0;
};

}  // namespace

struct Raster2D::Impl {
    Device* dev = nullptr;
    std::unique_ptr<Kernel> accum, paint, blend;
    std::unique_ptr<Buffer> data, acc, staging;
    std::unique_ptr<Stream> stream;
    std::vector<std::uint32_t> host;          // edges, tables and planes of the recorded ops
    std::vector<Op> ops;
    std::vector<SurfaceRec> surfaces;
    std::vector<std::unique_ptr<Buffer>> spare;  // surface buffers kept between resets
    std::size_t acc_ints = 0;                  // largest accumulator among the recorded fills

    Status ensure(std::unique_ptr<Buffer>& b, std::size_t bytes, MemoryKind mem) {
        if (b && b->size() >= bytes) return {};
        BufferDesc d;
        d.size = std::max<std::size_t>(bytes + bytes / 2, 4096);
        d.memory = mem;
        d.debug_name = "vkc.raster2d";
        b.reset();
        auto r = dev->create_buffer(d);
        if (!r.ok()) return r.status();
        b = std::move(r.value());
        return {};
    }

    std::uint32_t push_words(const void* src, std::size_t bytes) {
        const std::size_t at = host.size();
        host.resize(at + (bytes + 3) / 4, 0);
        if (bytes) std::memcpy(host.data() + at, src, bytes);
        return static_cast<std::uint32_t>(at);
    }

    bool valid(int s) const { return s >= 0 && s < static_cast<int>(surfaces.size()); }

    Status run() {
        if (ops.empty()) return {};
        const std::uint64_t data_bytes = std::max<std::size_t>(host.size(), 4) * 4ull;
        if (data_bytes > dev->capabilities().max_storage_buffer_range)
            return Status{Code::Unsupported, "raster batch is larger than the largest storage buffer"};
        Status st;
        if (!(st = ensure(data, data_bytes, MemoryKind::Upload)).ok()) return st;
        if (!(st = ensure(acc, std::max<std::size_t>(acc_ints, 4) * 4, MemoryKind::DeviceLocal)).ok()) return st;
        if (!host.empty()) std::memcpy(data->mapped(), host.data(), host.size() * 4);
        Graph g;
        for (const Op& op : ops) {
            SurfaceRec& d = surfaces[op.dst];
            const std::size_t dst_bytes = std::size_t{d.w} * d.h * 4;
            if (op.kind == Op::Kind::Clear) {
                g.fill(*d.buffer, 0, dst_bytes, op.colour);
            } else if (op.kind == Op::Kind::Fill) {
                const std::size_t ab = std::size_t{op.accum.w + 1} * op.accum.h * 4;
                g.fill(*acc, 0, ab, 0);
                g.dispatch(*accum, {(op.accum.count + 255) / 256, 1, 1}, {{data.get(), Access::Read}, {acc.get(), Access::ReadWrite, 0, ab}},
                           &op.accum, sizeof op.accum);
                g.dispatch(*paint, {(op.paint.h + 63) / 64, 1, 1},
                           {{data.get(), Access::Read}, {acc.get(), Access::Read, 0, ab}, {d.buffer.get(), Access::ReadWrite, 0, dst_bytes}},
                           &op.paint, sizeof op.paint);
            } else {
                SurfaceRec& s = surfaces[op.src];
                const std::uint32_t groups = (op.blend.count + 255) / 256, gx = op.blend.gx;
                g.dispatch(*blend, {std::min(groups, gx), (groups + gx - 1) / gx, 1},
                           {{data.get(), Access::Read}, {s.buffer.get(), Access::Read}, {d.buffer.get(), Access::ReadWrite, 0, dst_bytes}},
                           &op.blend, sizeof op.blend);
            }
        }
        auto cg = dev->compile(g);
        if (!cg.ok()) return cg.status();
        auto t = stream->submit(*cg.value());
        if (!t.ok()) return t.status();
        return stream->wait(t.value());
    }
};

Raster2D::Raster2D() : impl_(std::make_unique<Impl>()) {}
Raster2D::~Raster2D() = default;

Result<std::unique_ptr<Raster2D>> Raster2D::create(Device& dev) {
    std::unique_ptr<Raster2D> r(new Raster2D());
    Impl& im = *r->impl_;
    im.dev = &dev;
    auto make = [&](const char* name, Spirv code, std::uint32_t local, std::uint32_t buffers, std::uint32_t push,
                    std::unique_ptr<Kernel>& out) -> Status {
        if (!code.count) return Status{Code::ShaderError, "vk_compute was built without its kernels (glslc missing)"};
        KernelSet set{name, {}};
        KernelVariant v;
        v.name = "v";
        v.code = code;
        v.storage_buffers = buffers;
        v.push_constant_bytes = push;
        v.local_size[0] = local;
        set.variants.push_back(v);
        auto k = dev.create_kernel(set);
        if (!k.ok()) return k.status();
        out = std::move(k.value());
        return {};
    };
    Status st;
    if (!(st = make("raster_accum", embedded::raster_accum(), 256, 2, sizeof(AccumPush), im.accum)).ok()) return st;
    if (!(st = make("raster_paint", embedded::raster_paint(), 64, 3, sizeof(PaintPush), im.paint)).ok()) return st;
    if (!(st = make("raster_blend", embedded::raster_blend(), 256, 3, sizeof(BlendPush), im.blend)).ok()) return st;
    auto s = dev.create_stream();
    if (!s.ok()) return s.status();
    im.stream = std::move(s.value());
    return r;
}

Result<int> Raster2D::surface(std::uint32_t width, std::uint32_t height, std::uint32_t colour) {
    Impl& im = *impl_;
    if (!width || !height || std::uint64_t{width} * height > (1u << 28)) return Status{Code::InvalidArgument, "bad surface size"};
    const std::size_t bytes = std::size_t{width} * height * 4;
    SurfaceRec rec;
    rec.w = width;
    rec.h = height;
    for (std::size_t i = 0; i < im.spare.size(); ++i)
        if (im.spare[i]->size() >= bytes && im.spare[i]->size() <= bytes * 2) {
            rec.buffer = std::move(im.spare[i]);
            im.spare.erase(im.spare.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    if (!rec.buffer) {
        BufferDesc d;
        d.size = bytes;
        if (im.dev->capabilities().buffer_device_address) d.usage |= kDeviceAddress;
        d.debug_name = "vkc.raster2d.surface";
        auto b = im.dev->create_buffer(d);
        if (!b.ok()) return b.status();
        rec.buffer = std::move(b.value());
    }
    const int id = static_cast<int>(im.surfaces.size());
    im.surfaces.push_back(std::move(rec));
    Op op{Op::Kind::Clear};
    op.dst = id;
    op.colour = colour;
    im.ops.push_back(op);
    return id;
}

Status Raster2D::fill(int s, std::uint32_t x, std::uint32_t y, std::uint32_t w, std::uint32_t h, const RasterEdge* edges,
                      std::size_t count, const RasterPaint& pt, int paint_x, int paint_y) {
    Impl& im = *impl_;
    if (!im.valid(s) || !w || !h) return Status{Code::InvalidArgument, "bad surface or empty rectangle"};
    const SurfaceRec& d = im.surfaces[s];
    if (std::uint64_t{x} + w > d.w || std::uint64_t{y} + h > d.h) return Status{Code::InvalidArgument, "rectangle outside the surface"};
    if (!count) return {};
    if (count > std::size_t{kMaxGroups} * 256 || (h + 63) / 64 > kMaxGroups) return Status{Code::Unsupported, "too much work for one fill"};
    const bool gradient = pt.kind == RasterPaint::Kind::Linear || pt.kind == RasterPaint::Kind::Radial;
    if (gradient && (!pt.lut || pt.lut_size < 2)) return Status{Code::InvalidArgument, "gradient without a lookup table"};
    if (pt.kind == RasterPaint::Kind::Tile && (!pt.tile || !pt.tile_width || !pt.tile_height))
        return Status{Code::InvalidArgument, "tile paint without a tile"};
    Op op{Op::Kind::Fill};
    op.dst = s;
    op.accum = {im.push_words(edges, count * sizeof(RasterEdge)), static_cast<std::uint32_t>(count), w, h};
    PaintPush& p = op.paint;
    p.dstOff = y * d.w + x;
    p.stride = d.w;
    p.w = w;
    p.h = h;
    p.originX = paint_x;
    p.originY = paint_y;
    p.kind = static_cast<std::uint32_t>(pt.kind);
    p.spread = static_cast<std::uint32_t>(pt.spread);
    p.solidOrAlpha = pt.kind == RasterPaint::Kind::Tile ? pt.alpha : pt.solid;
    if (gradient) {
        p.table = im.push_words(pt.lut, pt.lut_size * 4ull);
        p.tableW = pt.lut_size;
        p.tableH = 1;
    } else if (pt.kind == RasterPaint::Kind::Tile) {
        p.table = im.push_words(pt.tile, std::size_t{pt.tile_width} * pt.tile_height * 4);
        p.tableW = pt.tile_width;
        p.tableH = pt.tile_height;
    }
    p.fold = pt.fold_even_odd ? 1u : 0u;
    std::memcpy(p.inv, pt.inverse, sizeof p.inv);
    std::memcpy(p.prm, pt.params, sizeof p.prm);
    im.acc_ints = std::max(im.acc_ints, std::size_t{w + 1} * h);
    im.ops.push_back(op);
    // Keep a batch from growing without bound.
    if (im.host.size() > (16u << 20) || im.ops.size() > 4096) return flush();
    return {};
}

Status Raster2D::blend(int src, int dst, std::uint32_t dx, std::uint32_t dy, std::uint32_t opacity, const std::uint8_t* plane) {
    Impl& im = *impl_;
    if (!im.valid(src) || !im.valid(dst) || src == dst) return Status{Code::InvalidArgument, "bad surfaces"};
    const SurfaceRec &s = im.surfaces[src], &d = im.surfaces[dst];
    if (std::uint64_t{dx} + s.w > d.w || std::uint64_t{dy} + s.h > d.h) return Status{Code::InvalidArgument, "source outside the destination"};
    Op op{Op::Kind::Blend};
    op.src = src;
    op.dst = dst;
    const std::uint32_t count = s.w * s.h;
    op.blend = {count, s.w, d.w, dy * d.w + dx, std::min(opacity, 255u), 0, plane ? 1u : 0u,
                std::min((count + 255) / 256, 32768u)};
    if (plane) op.blend.planeOff = im.push_words(plane, count);
    im.ops.push_back(op);
    return {};
}

Status Raster2D::flush() {
    Impl& im = *impl_;
    const Status st = im.run();
    im.ops.clear();
    im.host.clear();
    im.acc_ints = 0;
    return st;
}

Status Raster2D::read(int s, std::uint32_t* out) {
    Impl& im = *impl_;
    if (!im.valid(s) || !out) return Status{Code::InvalidArgument, "bad surface"};
    Status st = flush();
    if (!st.ok()) return st;
    const SurfaceRec& r = im.surfaces[s];
    return im.dev->download(*r.buffer, out, std::size_t{r.w} * r.h * 4);
}

const Buffer* Raster2D::buffer(int s) const { return impl_->valid(s) ? impl_->surfaces[s].buffer.get() : nullptr; }

void Raster2D::reset() {
    Impl& im = *impl_;
    im.ops.clear();
    im.host.clear();
    im.acc_ints = 0;
    for (SurfaceRec& s : im.surfaces)
        if (s.buffer && im.spare.size() < 24) im.spare.push_back(std::move(s.buffer));
    im.surfaces.clear();
}

}  // namespace vkc::blocks
