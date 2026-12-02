"""Cluster region R = (x0, y0, Rx, Ry) and the kernel legality filters of the region-aware opt functions.

Design: docs/designs/stage1-submesh-mapping.md §2 (region), §4 (constraints C1-C11), §6 (owner decisions D1-D7).

* A region is the block of clusters x0 <= x < x0 + Rx, y0 <= y < y0 + Ry an operator may use. `FULL` is the whole
  chip mesh, taken from constants.yaml arch.<arch>.clusters_x / clusters_y (kernel_model.arch), not hard-coded.
* D2: sides are powers of two (checked when a Region is made). D6: origin (0, 0); other origins can be expressed
  (the type accepts them) but are flagged unsupported (`supported`, `require_supported`), since neither the kernels
  nor the model handle an offset yet.
* Every candidate generator takes the region with default `FULL`; at `FULL` it returns exactly the candidates it
  returned before regions existed (tests/test_region.py), and `region_cfg_fields(FULL)` writes nothing, so existing
  kernel configs stay byte-identical.

Legality filters are named, cite their constraint, and each has an on/off switch in `SWITCH`. A filter that is ON
removes candidates the current kernels are known to get wrong; switch it off once the kernel fix lands (the kernel
fixes of plan step S1). `DEFAULT_FILTERS` (every switch that is on) is what the region plan uses;
`BASELINE_FILTERS` is the set the existing plans applied (C6 only) and is passed explicitly by their drivers so
h1_plan and h1_psweep keep their candidate lists.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import kernel_model as KM


def _is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


_A = KM.arch()
CHIP_X, CHIP_Y = _A.clusters_x, _A.clusters_y


@dataclass(frozen=True)
class Region:
    x0: int
    y0: int
    rx: int
    ry: int

    def __post_init__(self):
        for k in ("x0", "y0", "rx", "ry"):
            if not isinstance(getattr(self, k), int):
                raise TypeError(f"Region.{k} must be an int")
        if not (_is_pow2(self.rx) and _is_pow2(self.ry)):
            raise ValueError(f"region sides must be powers of two (D2): {self.rx} x {self.ry}")
        if self.x0 < 0 or self.y0 < 0 or self.x0 + self.rx > CHIP_X or self.y0 + self.ry > CHIP_Y:
            raise ValueError(f"region {self} does not fit the {CHIP_X} x {CHIP_Y} chip mesh")

    @property
    def n_clusters(self) -> int:
        return self.rx * self.ry

    @property
    def is_full(self) -> bool:
        return self == FULL

    @property
    def supported(self) -> bool:
        """D6: only regions at origin (0, 0) are supported by the kernels and the opt functions for now."""
        return (self.x0, self.y0) == (0, 0)

    def require_supported(self) -> None:
        if not self.supported:
            raise NotImplementedError(f"region {self}: origin other than (0, 0) is not supported yet (D6)")

    def sides_x(self) -> tuple[int, ...]:
        """Power-of-two group widths that fit the region: 1, 2, ..., Rx."""
        return tuple(1 << i for i in range(self.rx.bit_length()))

    def sides_y(self) -> tuple[int, ...]:
        return tuple(1 << i for i in range(self.ry.bit_length()))

    def fits_group(self, sx: int, sy: int, g: int = 1) -> bool:
        """g groups of sx x sy clusters tile the region: power-of-two sides (C2) that fit, on coordinates aligned to
        the group size (C3: multicast masks are bit masks on cluster coordinates), and no more groups than the
        region holds (groups numbered row-major over the region's group grid, C1 as fixed in S1)."""
        return (_is_pow2(sx) and _is_pow2(sy) and sx <= self.rx and sy <= self.ry
                and self.x0 % sx == 0 and self.y0 % sy == 0 and 1 <= g and g * sx * sy <= self.n_clusters)

    def cluster_xy(self) -> list[tuple[int, int]]:
        return [(x, y) for y in range(self.y0, self.y0 + self.ry) for x in range(self.x0, self.x0 + self.rx)]

    def __str__(self) -> str:
        return f"{self.rx}x{self.ry}" + ("" if self.supported else f"@{self.x0},{self.y0}")

    @classmethod
    def parse(cls, s: str) -> "Region":
        """'8x4' (origin (0, 0)) or '4x2@2,4'."""
        size, _, at = s.partition("@")
        rx, ry = (int(v) for v in size.lower().split("x"))
        x0, y0 = (int(v) for v in at.split(",")) if at else (0, 0)
        return cls(x0, y0, rx, ry)


FULL = Region(0, 0, CHIP_X, CHIP_Y)


def region_set(include_full: bool = False) -> list[Region]:
    """D2 / D6: every power-of-two shape at origin (0, 0); the full chip only if asked (it is measured already)."""
    out = [Region(0, 0, rx, ry) for rx in FULL.sides_x() for ry in FULL.sides_y()]
    out.sort(key=lambda r: (-r.n_clusters, -r.rx))
    return [r for r in out if include_full or not r.is_full]


# ------------------------------------------------------------------------------------------- kernel config
def region_cfg_fields(region: Region) -> dict:
    """The region attributes of a generated kernel config; nothing at FULL (existing configs stay byte-identical).
    The one place the attribute names live: the kernel branch (S1) reads them as REGION_X0 ... REGION_RY."""
    if region.is_full:
        return {}
    return dict(region_x0=region.x0, region_y0=region.y0, region_rx=region.rx, region_ry=region.ry)


def apply_region_cfg(text: str, region: Region) -> str:
    """Kernel config source with region_cfg_fields(region) set as attributes (before `self.dtype`, as m_valid)."""
    fields = region_cfg_fields(region)
    if not fields:
        return text
    anchor = "        self.dtype"
    assert anchor in text, "kernel config template has no self.dtype line"
    lines = "".join(f"        self.{k} = {v}\n" for k, v in fields.items())
    return text.replace(anchor, lines + anchor, 1)


def with_region(c: dict, region: Region) -> dict:
    """Attach the region to a candidate; at FULL the candidate is returned as is (same keys as before regions)."""
    return c if region.is_full else dict(c, region=region)


# ------------------------------------------------------------------------------------------- GEMM legality
def gemm_shape(c: dict) -> tuple[int, int, int, str]:
    """(scale_x, scale_y, groups, strategy) of a SummaGEMM candidate in either form (gemm_sweep: `scale`)."""
    sx = int(c["scale_x"] if "scale_x" in c else c["scale"])
    sy = int(c["scale_y"] if "scale_y" in c else c["scale"])
    return sx, sy, int(c["groups"]), c["strategy"]


def gemm_iters(c: dict) -> tuple[int, int, int]:
    sx, sy, g, st = gemm_shape(c)
    return KM.iterations(int(c["m_size"]), int(c["n_size"]), int(c["k_size"]), int(c["m_tile"]), int(c["n_tile"]),
                         int(c["k_tile"]), sx, sy, g, st)


def gemm_fits(c: dict, region: Region) -> bool:
    """Region constraint (not a kernel bug): the candidate's groups tile the region (Region.fits_group)."""
    sx, sy, g, _ = gemm_shape(c)
    return region.fits_group(sx, sy, g)


@dataclass(frozen=True)
class Filter:
    name: str
    constraint: str                       # design §4 id
    doc: str
    bad: Callable[[dict, Region], bool]   # True: the current kernels get this candidate wrong, drop it


def _c6(c, region):
    sx, sy, _, _ = gemm_shape(c)
    m_iter = c["m_iter"] if "m_iter" in c else gemm_iters(c)[0]
    return sx != sy and m_iter > 1


def _c4(c, region):
    sx, sy, g, st = gemm_shape(c)
    return st == "splitK" and g * sx * sy != FULL.n_clusters


def _c5(c, region):
    _, _, _, st = gemm_shape(c)
    return st == "splitK" and gemm_iters(c)[1] >= 3


C6_NONSQUARE_M_ITER = Filter(
    "C6_nonsquare_m_iter", "C6",
    "non-square group (scale_x != scale_y) with M_iter > 1: SummaGEMM.h:165 steps X along M by summa_group_x "
    "instead of summa_group_y, so the output is wrong", _c6)
C4_SPLITK_FULL_CHIP = Filter(
    "C4_splitk_full_chip", "C4",
    "splitK with fewer active clusters than the whole chip: the reduction mask (~wakeup_row/col_mask, "
    "SummaGEMM.h:390-400) spans the same in-group position in every group of the chip, so clusters outside the "
    "active groups are reduced in (wrong_runs.py rule, measured on H1). Compared with the chip, not the region: "
    "with the current kernels no region smaller than the chip gets a splitK candidate", _c4)
C5_SPLITK_N_ITER = Filter(
    "C5_splitk_n_iter", "C5",
    "splitK with N_iter >= 3: only group 0 stores and clears its Z buffer after the reduction, the third N step "
    "adds onto stale partial sums (wrong_runs.py rule, measured on H1: every wrong run is splitK; 0 of 366 "
    "splitN / Nosplit runs wrong, so the filter is splitK only)", _c5)

FILTERS = {f.name: f for f in (C6_NONSQUARE_M_ITER, C4_SPLITK_FULL_CHIP, C5_SPLITK_N_ITER)}

# The switches: set one to False once its kernel fix has landed and passed the output check.
SWITCH = {
    C6_NONSQUARE_M_ITER.name: True,
    C4_SPLITK_FULL_CHIP.name: True,
    C5_SPLITK_N_ITER.name: True,
}
DEFAULT_FILTERS = frozenset(n for n, on in SWITCH.items() if on)
BASELINE_FILTERS = frozenset({C6_NONSQUARE_M_ITER.name})   # what h1_plan / h1_psweep applied


def gemm_violations(c: dict, region: Region, filters=DEFAULT_FILTERS) -> list[str]:
    """Names of the filters in `filters` that drop candidate c on region (empty: legal)."""
    return [n for n in FILTERS if n in filters and FILTERS[n].bad(c, region)]


def gemm_legal(c: dict, region: Region, filters=DEFAULT_FILTERS) -> bool:
    return gemm_fits(c, region) and not gemm_violations(c, region, filters)


# ------------------------------------------------------------------------------------------- attention legality
ATTN_ROW_TILE = 64      # C9: Br / sy = 96 fails the output check, every passing run had a multiple of 64


def attn_groups(sx: int, sy: int, region: Region) -> int:
    """FlatAttention groups on the region: G = Rx * Ry / (sx * sy)."""
    return region.n_clusters // (sx * sy)


def attn_heads_covered(hkv: int, sx: int, sy: int, region: Region) -> bool:
    """C9 head coverage: every KV head processed, hkv <= G or hkv % G == 0."""
    g = attn_groups(sx, sy, region)
    return hkv <= g or hkv % g == 0


def attn_legal(c: dict, hkv: int, region: Region) -> bool:
    """FlatAttention setting legal on the region: group fits (C2, C3), heads covered and row tile (C9)."""
    sx, sy = int(c["sx"]), int(c["sy"])
    return (region.fits_group(sx, sy) and attn_heads_covered(hkv, sx, sy, region)
            and int(c["Br"]) % sy == 0 and (int(c["Br"]) // sy) % ATTN_ROW_TILE == 0 and int(c["Bc"]) % sx == 0)
