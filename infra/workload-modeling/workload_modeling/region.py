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
removes candidates the current kernels are known to get wrong; switch it off once the kernel fix lands. C4, C5 and
C6 are off since step S4b: the kernel branch fixed them in S1 (R-C4, R-C5, R-C5b, R-C6), the 8 x 8 regression (S2)
and the region smoke (S3) passed the output check. The filters stay defined so they can be switched back on.
`DEFAULT_FILTERS` (every switch that is on) is what the region plan uses; `BASELINE_FILTERS` is the set the existing
plans applied (C6 only) with the stage-1 kernels, and is passed explicitly by their drivers so h1_plan and h1_psweep
keep their candidate lists.

FlatAttention legality depends on the kernel build (`ATTN_KERNELS`): "stage1" is the kernel the baseline plans were
measured with (floor head split, Br / sy a multiple of 64), "region" is the kernel branch after S1 (ceil head split
R-C9b, row remainder R-C9a: limits L4, L5). The default is "stage1" on the full chip (the baseline plans, and the
8 x 8 reference h1_psweep, D6) and "region" on every smaller region.

Config writers and drivers (S4c): `apply_region_cfg` inserts the region fields (and drops a template's later
`self.region_* = None` override, `drop_region_overrides`, until the kernel fix S1b lands); after the build,
`header_region_ok` checks that the generated kernel header defines REGION_X0 / Y0 / RX / RY as R, and the drivers
(region_smoke.py, region_sweep.py) mark a run whose header disagrees `region mismatch`.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import kernel_model as KM


def _is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


_A = KM.arch()
CHIP_X, CHIP_Y = _A.clusters_x, _A.clusters_y

# Hardware variant the legality rules follow, from $SHVLA_HW (default h1): "h1" (stage-1 H1, 4 Spatz units per
# cluster) or "h1b" (H1b step, owner 2026-12-03: 8 Spatz units, simulator without patch 0010; arch_h1b.py). Only the
# rules that depend on the Spatz count change (ATTN_ROW_TILE) and, on h1b, the full chip follows the region-kernel
# rules (every h1b run uses the region kernels); with SHVLA_HW unset everything is as before.
HW = os.environ.get("SHVLA_HW", "h1")
SPATZ_CORES = {"h1": 4, "h1b": 8}[HW]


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
    return drop_region_overrides(text.replace(anchor, lines + anchor, 1))


_NONE_LINE = re.compile(r"(?m)^[ \t]*self\.(region_(?:x0|y0|rx|ry))[ \t]*=[ \t]*None[ \t]*\n")


def drop_region_overrides(text: str) -> str:
    """Workaround (S6, plan step S1b pending): the region kernel branch's config templates end with
    `self.region_* = None`, which overrides the fields apply_region_cfg inserts before `self.dtype` when KREPO points
    at that branch. Drop such a None line only where it comes after an assignment of the same field (so it would
    override it); a template without those lines, or with a None default before the inserted fields, is unchanged."""
    def keep(m):
        first = re.search(rf"(?m)^[ \t]*self\.{m.group(1)}[ \t]*=", text)
        return "" if first and first.start() < m.start() else m.group(0)
    return _NONE_LINE.sub(keep, text)


def region_cfg_written(text: str, region: Region) -> bool:
    """A written kernel config sets region_cfg_fields(region) with no later override; at FULL no region field has a
    value (a template's `self.region_* = None` default is allowed)."""
    fields = region_cfg_fields(region)
    for k in ("region_x0", "region_y0", "region_rx", "region_ry"):
        vals = re.findall(rf"(?m)^[ \t]*self\.{k}[ \t]*=[ \t]*(\S+)", text)
        if k in fields and (not vals or vals[-1] != str(fields[k])):
            return False
        if k not in fields and any(v != "None" for v in vals):
            return False
    return True


# ------------------------------------------------------------------------------------------- built kernel header
KERNEL_HEADER = {"gemm": "gemm.h", "attn": "attn.h", "elt": "elt.h", "acti": "acti.h", "lnorm": "lnorm.h",
                 "norm": "norm.h", "rope": "rope.h"}     # run_kernel.sh <kernel>: the header the config generates


def header_region(text: str) -> Region | None:
    """The region a generated kernel header was built for: its REGION_X0 / Y0 / RX / RY defines; None if it defines
    none of them (a stage-1 kernel header: the whole chip). A header with only some of them raises ValueError."""
    got = {k: re.search(rf"(?m)^#define REGION_{k}\s+(\d+)\b", text) for k in ("X0", "Y0", "RX", "RY")}
    if not any(got.values()):
        return None
    if not all(got.values()):
        raise ValueError(f"kernel header defines only {sorted(k for k, m in got.items() if m)} of REGION_X0/Y0/RX/RY")
    x0, y0, rx, ry = (int(got[k].group(1)) for k in ("X0", "Y0", "RX", "RY"))
    return Region(x0, y0, rx, ry)


def header_region_ok(run_dir, kernel: str, region: Region) -> bool | None:
    """Check after build that the generated kernel header in run_dir was built for `region` (REGION_X0 / Y0 / RX / RY
    equal to R). None: nothing to check (no header, e.g. the build failed, or an unknown kernel). A header without
    region defines counts as the whole chip (ok only for R = FULL); a partial or invalid set is a mismatch."""
    h = Path(run_dir) / KERNEL_HEADER.get(kernel, "")
    if kernel not in KERNEL_HEADER or not h.is_file():
        return None
    try:
        got = header_region(h.read_text(errors="replace"))
    except ValueError:
        return False
    return (got or FULL) == region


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

# The switches: set one to False once its kernel fix has landed and passed the output check. S4b: all three off
# (kernel fixes R-C4 / R-C4b, R-C5 / R-C5b, R-C6 in S1; S2 regression and S3 region smoke pass the output check).
SWITCH = {
    C6_NONSQUARE_M_ITER.name: False,
    C4_SPLITK_FULL_CHIP.name: False,
    C5_SPLITK_N_ITER.name: False,
}
DEFAULT_FILTERS = frozenset(n for n, on in SWITCH.items() if on)
BASELINE_FILTERS = frozenset({C6_NONSQUARE_M_ITER.name})   # what h1_plan / h1_psweep applied (stage-1 kernels)
ALL_FILTERS = frozenset(FILTERS)                            # every filter on: the stage-1 kernels' known bugs


def gemm_violations(c: dict, region: Region, filters=DEFAULT_FILTERS) -> list[str]:
    """Names of the filters in `filters` that drop candidate c on region (empty: legal)."""
    return [n for n in FILTERS if n in filters and FILTERS[n].bad(c, region)]


def gemm_legal(c: dict, region: Region, filters=DEFAULT_FILTERS) -> bool:
    return gemm_fits(c, region) and not gemm_violations(c, region, filters)


# ------------------------------------------------------------------------------------------- attention legality
ATTN_KERNELS = ("stage1", "region")
# Row tile Br / sy must be a multiple of this.
# region (L5): whole rows per Spatz core, Br / sy = SPATZ_CORES * rows (FlatAttention.h: Br_s / ARCH_SPATZ_ATTACED_CORES
#   rows per core; 4 on H1, 8 on H1b); the row helpers handle rows % 16 since R-C9a
#   (FlatAttentionUtil.h ATTN_SPATZ_ROWS_REM; kernel commit 3eb5bb0), RedMulE handles M / N / K remainders.
# stage1 (C9): Br / sy = 96 failed the output check (rows % 16 skipped), every passing run had a multiple of 64.
ATTN_ROW_TILE = SPATZ_CORES
ATTN_ROW_TILE_STAGE1 = 64


def attn_kernels(region: Region, kernels: str | None = None) -> str:
    """The FlatAttention build the rules follow: `kernels` if given, else "stage1" on the full chip (the baseline
    plans were measured with it) and "region" on a smaller region (the kernel branch of S1); on H1b (HW) "region"
    everywhere."""
    k = kernels or ("stage1" if region.is_full and HW == "h1" else "region")
    if k not in ATTN_KERNELS:
        raise ValueError(f"unknown FlatAttention kernels {k!r}")
    return k


def attn_groups(sx: int, sy: int, region: Region) -> int:
    """FlatAttention groups on the region: G = Rx * Ry / (sx * sy)."""
    return region.n_clusters // (sx * sy)


def attn_group_heads(heads: int, groups: int) -> list[int]:
    """Heads of each enabled group, as FlatAttentionUtil.h flat_attention_analyze splits B * H heads over G groups
    (B = 1 here): n = ceil(T / G) heads per group in group order, the last enabled group the remainder, the groups
    after it disabled (ATTN_HEADS_UNEVEN, R-C9b). The kernel's other branches are the same rule: T % G == 0 gives
    T / G each, T < G gives 1 head to groups 0 .. T-1. (The stage-1 kernel used floor(T / G) for T > G, which
    drops heads unless G divides T; attn_heads_covered.)"""
    n = -(-heads // groups)
    return [min(n, heads - i * n) for i in range(groups) if i * n < heads]


def attn_heads_covered(hkv: int, sx: int, sy: int, region: Region, kernels: str | None = None) -> bool:
    """Every KV head processed. region kernels: always (ceil split, R-C9b). stage1 kernels: hkv <= G or
    hkv % G == 0 (C9; the floor split drops the last hkv % G heads otherwise)."""
    if attn_kernels(region, kernels) == "region":
        return True
    g = attn_groups(sx, sy, region)
    return hkv <= g or hkv % g == 0


def attn_async_ok(hkv: int, sx: int, sy: int, region: Region) -> bool:
    """L4: async mode handles heads in pairs (FlatAttention.h flatasync_run: hn = work_group_head_num / 2), so every
    enabled group's head count must be even, the last group's included. Same rule for both builds (the stage-1 split
    is the same as the ceil split wherever it covers the heads). Uneven or disabled groups are fine: flatasync_run
    syncs with group barriers only, and disabled groups skip it (FlatAttention.h: `if (info.work_group_enable)`)."""
    return all(n % 2 == 0 for n in attn_group_heads(hkv, attn_groups(sx, sy, region)))


def attn_row_tile(region: Region, kernels: str | None = None) -> int:
    return ATTN_ROW_TILE if attn_kernels(region, kernels) == "region" else ATTN_ROW_TILE_STAGE1


# ------------------------------------------------------------------------------------------- row-kernel legality
# Row kernels that split a row's elements over the Spatz cores (slice = N / ARCH_SPATZ_ATTACED_CORES, no remainder
# handling): Activation.h (vlen = token_embedded_length / cores), RoPE.h, Eltwise.h's RoPE slice. The row length must be
# a multiple of the Spatz count (4 on H1, 8 on H1b, SPATZ_CORES); every W1 row shape is (N in 32 ... 12288).
# LayerNorm and RMSNorm give whole rows to cores (LayerNorm blocks of SPATZ_CORES rows, any row count).
ROW_SPLIT_KERNELS = ("acti", "rope", "elt")


def row_legal(kernel: str, n: int, region: Region = None) -> bool:
    """Row kernel with default parameters legal for rows of n elements (region-independent)."""
    return kernel not in ROW_SPLIT_KERNELS or n % SPATZ_CORES == 0


def attn_legal(c: dict, hkv: int, region: Region, kernels: str | None = None) -> bool:
    """FlatAttention setting legal on the region: group fits (C2, C3), heads covered (C9 / R-C9b), row tile
    (C9 / L5), async only with even head counts per group (L4)."""
    sx, sy, Br = int(c["sx"]), int(c["sy"]), int(c["Br"])
    return (region.fits_group(sx, sy) and attn_heads_covered(hkv, sx, sy, region, kernels)
            and Br % sy == 0 and (Br // sy) % attn_row_tile(region, kernels) == 0 and int(c["Bc"]) % sx == 0
            and (not int(c.get("async_", 0)) or attn_async_ok(hkv, sx, sy, region))
            and (HW != "h1b" or (Br // sy) * (int(c["Bc"]) // sx) > ATTN_MIN_TILE_H1B))


# H1b (8 Spatz): collective FlatAttention with a per-cluster score tile Br/sy x Bc/sx of at most 4096 elements (64 x 64,
# 64 x 32, 128 x 32) failed the output check in 28 of 50 pilot reruns (measured, 2026-12-04, runs_h1b_pilot.csv;
# larger tiles: 0 of 110); cause not found yet (kernel at 8 rows per Spatz core), so the sweep leaves them out, async
# settings too (not tested at these tiles).
ATTN_MIN_TILE_H1B = 4096
