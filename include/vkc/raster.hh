// SPDX-License-Identifier: AGPL-3.0-only
// L2 block: a 2-D vector rasterizer. Edges in, painted pixels out: exact signed-area coverage (int32 fixed
// point, atomic adds), a paint (solid, linear or radial gradient, repeating tile) and source-over onto a
// surface in device memory. Pixels are premultiplied RGBA8 packed in a uint32 (red in the low byte) and every
// colour product is round(a*b/255), so a host implementation can produce the same bytes.
//
// Work is RECORDED by surface()/fill()/blend() and runs in one submission at flush() or read().
// Not thread-safe: one Raster2D per thread. The Device must outlive it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

#include "vkc/device.hh"

namespace vkc::blocks {

// One directed edge in the coordinates of the filled rectangle (x right, y down). x must be within [0, w].
struct RasterEdge {
    float x0, y0, x1, y1;
};

struct RasterPaint {
    enum class Kind : std::uint32_t { Solid = 0, Linear = 1, Radial = 2, Tile = 3 };
    enum class Spread : std::uint32_t { Pad = 0, Reflect = 1, Repeat = 2 };
    Kind kind = Kind::Solid;
    Spread spread = Spread::Pad;
    std::uint32_t solid = 0;              // Solid: premultiplied colour
    std::uint32_t alpha = 255;            // Tile: extra opacity
    float inverse[6] = {1, 0, 0, 1, 0, 0};  // pixel -> paint space: x' = a x + c y + tx, y' = b x + d y + ty (a b c d tx ty)
    float params[6] = {};                 // Linear: x1 y1 x2 y2. Radial: centre x y, focal x y, radius, focal radius
    const std::uint32_t* lut = nullptr;   // gradients: lut_size colours
    std::uint32_t lut_size = 0;
    const std::uint32_t* tile = nullptr;  // Tile: tile_width * tile_height colours, sampled bilinearly, wrapping
    std::uint32_t tile_width = 0, tile_height = 0;
    bool fold_even_odd = false;           // coverage from the winding sum folded to even-odd
};

class Raster2D {
public:
    ~Raster2D();
    static Result<std::unique_ptr<Raster2D>> create(Device& dev);

    // A new surface of width x height pixels, all `colour`. Returns its index.
    Result<int> surface(std::uint32_t width, std::uint32_t height, std::uint32_t colour);
    // Paints the edges inside the rectangle (x, y, w, h) of `surface`. Paint coordinates are taken at the
    // pixel centres of (paint_x + column, paint_y + row).
    Status fill(int surface, std::uint32_t x, std::uint32_t y, std::uint32_t w, std::uint32_t h, const RasterEdge* edges,
                std::size_t count, const RasterPaint& paint, int paint_x, int paint_y);
    // src over dst at (dx, dy), times opacity (0..255) and the optional coverage plane (one byte per source pixel).
    Status blend(int src, int dst, std::uint32_t dx, std::uint32_t dy, std::uint32_t opacity, const std::uint8_t* plane);
    Status flush();                                  // runs what was recorded and waits
    Status read(int surface, std::uint32_t* out);    // flush() and copy width*height pixels
    // The device buffer of a surface (has a device address when the device supports it). Valid until reset().
    const Buffer* buffer(int surface) const;
    void reset();                                    // drops the surfaces and anything not flushed; memory is kept

private:
    Raster2D();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vkc::blocks
