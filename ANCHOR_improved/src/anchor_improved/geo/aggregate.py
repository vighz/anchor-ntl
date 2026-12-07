"""anchor_improved/geo/aggregate.py — exact aggregation of vector / raster sources to the NTL grid.

Grid: EPSG:4326, 15 arc-second cells, north-up (row 0 = northernmost), from the VNP46A2 GeoTIFF
transform (reports/repo_contract.md). Cells are lat/lon rectangles, so

  * areas / lengths: geometries and cell polygons are projected to a local Lambert azimuthal
    equal-area CRS centred on the tile (exact areas; length scale error < 1e-4 within 60 km);
    cell edges are densified so curved projected edges are respected;
  * class area fraction f_k(x) = area(C_x  intersect  union_k) / area(C_x), union taken WITHIN a class
    (no double counting of overlapping polygons of one class; classes may overlap: multi-label);
  * road length density = sum clipped length / cell area (km / km^2);
  * point density = count / cell area (count / km^2);
  * raster counts (population) = separable exact overlap weights between two lat/lon grids:
    the fraction of a source cell inside a target cell is (dlon overlap / dlon) x
    (sin(lat overlap) difference / sin difference) — exact on the sphere, count-conserving.

Pure numpy for the raster path; shapely >= 2 and pyproj for the vector path (geo venv).
"""
from __future__ import annotations

import numpy as np

RES = 1.0 / 240.0


class Grid:
    def __init__(self, left, top, res, height, width):
        self.left, self.top, self.res, self.H, self.W = float(left), float(top), float(res), int(height), int(width)

    @property
    def lon_edges(self):
        return self.left + np.arange(self.W + 1) * self.res

    @property
    def lat_edges(self):                                  # north -> south
        return self.top - np.arange(self.H + 1) * self.res

    def center(self, r, c):
        return self.left + (c + 0.5) * self.res, self.top - (r + 0.5) * self.res

    def laea(self) -> str:
        lon0 = self.left + self.W * self.res / 2
        lat0 = self.top - self.H * self.res / 2
        return f"+proj=laea +lat_0={lat0:.6f} +lon_0={lon0:.6f} +datum=WGS84 +units=m +no_defs"

    def cell_polygons(self, transformer=None, densify=4):
        """(H*W,) shapely polygons, row-major, in the projected CRS (or lon/lat if None)."""
        import shapely
        lo, la = self.lon_edges, self.lat_edges
        t = np.linspace(0, 1, densify + 1)[:-1]
        polys = []
        for r in range(self.H):
            for c in range(self.W):
                x0, x1, y0, y1 = lo[c], lo[c + 1], la[r + 1], la[r]
                xs = np.concatenate([x0 + (x1 - x0) * t, np.full(t.size, x1), x1 - (x1 - x0) * t, np.full(t.size, x0)])
                ys = np.concatenate([np.full(t.size, y0), y0 + (y1 - y0) * t, np.full(t.size, y1), y1 - (y1 - y0) * t])
                if transformer is not None:
                    xs, ys = transformer.transform(xs, ys)
                polys.append(np.stack([xs, ys], 1))
        return shapely.polygons(polys)

    def cell_area_km2(self):
        """(H, W) exact spherical-ellipsoid-free area (sphere R = 6371.0088 km)."""
        R = 6371.0088
        la = np.deg2rad(self.lat_edges)
        band = np.abs(np.sin(la[:-1]) - np.sin(la[1:]))
        return (R * R * np.deg2rad(self.res) * band)[:, None] * np.ones((1, self.W))


def area_fraction(cells, cell_area, geoms, tree_cells=None):
    """Union-within-class area fraction per cell. cells (N,) polygons, cell_area (N,) in the
    same units, geoms (M,) polygons (projected). Returns (N,) float64."""
    import shapely
    out = np.zeros(len(cells))
    if len(geoms) == 0:
        return out
    geoms = shapely.make_valid(np.asarray(geoms))
    tree = shapely.STRtree(geoms)
    ci, gi = tree.query(cells, predicate="intersects")
    if ci.size == 0:
        return out
    pieces = shapely.intersection(cells[ci], geoms[gi])
    order = np.argsort(ci, kind="stable")
    ci, pieces = ci[order], pieces[order]
    starts = np.flatnonzero(np.r_[True, ci[1:] != ci[:-1]])
    ends = np.r_[starts[1:], ci.size]
    for s, e in zip(starts, ends):
        c = ci[s]
        if e - s == 1:
            a = shapely.area(pieces[s])
        else:
            a = shapely.area(shapely.union_all(pieces[s:e]))
        out[c] = a / cell_area[c]
    return np.clip(out, 0.0, 1.0)


def line_length(cells, lines):
    """Clipped line length per cell (projected units). lines (M,) linestrings."""
    import shapely
    out = np.zeros(len(cells))
    if len(lines) == 0:
        return out
    tree = shapely.STRtree(np.asarray(lines))
    ci, gi = tree.query(cells, predicate="intersects")
    if ci.size:
        L = shapely.length(shapely.intersection(cells[ci], np.asarray(lines)[gi]))
        np.add.at(out, ci, L)
    return out


def point_count(grid: Grid, lon, lat):
    """Points per cell from lon/lat (cells are lat/lon rectangles: exact by index)."""
    lon, lat = np.asarray(lon), np.asarray(lat)
    c = np.floor((lon - grid.left) / grid.res).astype(int)
    r = np.floor((grid.top - lat) / grid.res).astype(int)
    ok = (r >= 0) & (r < grid.H) & (c >= 0) & (c < grid.W)
    out = np.zeros((grid.H, grid.W))
    np.add.at(out, (r[ok], c[ok]), 1)
    return out


def overlap_matrix_lon(src_edges, dst_edges):
    """(n_dst, n_src) fraction of each source interval (increasing edges) inside each target."""
    s0, s1 = src_edges[:-1], src_edges[1:]
    d0, d1 = dst_edges[:-1], dst_edges[1:]
    ov = np.clip(np.minimum(d1[:, None], s1[None]) - np.maximum(d0[:, None], s0[None]), 0, None)
    return ov / (s1 - s0)[None]


def overlap_matrix_lat(src_edges_desc, dst_edges_desc):
    """Same for latitude bands (north -> south edges), weighted by sin(lat) (spherical area)."""
    sN, sS = src_edges_desc[:-1], src_edges_desc[1:]
    dN, dS = dst_edges_desc[:-1], dst_edges_desc[1:]
    top = np.minimum(dN[:, None], sN[None])
    bot = np.maximum(dS[:, None], sS[None])
    ok = top > bot
    num = np.where(ok, np.sin(np.deg2rad(top)) - np.sin(np.deg2rad(bot)), 0.0)
    return num / (np.sin(np.deg2rad(sN)) - np.sin(np.deg2rad(sS)))[None]


def aggregate_counts(src, src_left, src_top, src_res, grid: Grid):
    """Count-conserving aggregation of a north-up lat/lon count raster to ``grid``.
    Negative / non-finite source values are treated as 0 (GHSL: no-data = 0 / negative)."""
    src = np.where(np.isfinite(src) & (src > 0), src, 0.0)
    ny, nx = src.shape
    lon_e = src_left + np.arange(nx + 1) * src_res
    lat_e = src_top - np.arange(ny + 1) * src_res
    Wx = overlap_matrix_lon(lon_e, grid.lon_edges)          # (W, nx)
    Wy = overlap_matrix_lat(lat_e, grid.lat_edges)          # (H, ny)
    return Wy @ src @ Wx.T


def disc_mean(field, km_dy, km_dx_row, radius_km):
    """Mean of ``field`` over a disc of radius_km around each cell (edge-normalised)."""
    from scipy.ndimage import convolve
    H, W = field.shape
    dx = float(np.mean(km_dx_row))
    ry, rx = int(np.ceil(radius_km / km_dy)), int(np.ceil(radius_km / dx))
    yy, xx = np.mgrid[-ry:ry + 1, -rx:rx + 1]
    k = ((yy * km_dy) ** 2 + (xx * dx) ** 2 <= radius_km ** 2).astype(np.float64)
    num = convolve(field.astype(np.float64), k, mode="constant", cval=0.0)
    den = convolve(np.ones_like(field, np.float64), k, mode="constant", cval=0.0)
    return num / den
