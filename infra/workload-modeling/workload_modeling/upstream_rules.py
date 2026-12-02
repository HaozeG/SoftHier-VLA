"""Upstream's kernel-selection rules (gvsoc soft_hier_je 4610405), ported for the stage-1 baseline.

The stage-1 baseline selects each kernel setting by upstream's rule (stage1-spec §4.3 item 3). Where the rule
gives no valid run on H1, the smallest change to it is made and recorded in the returned `fix` field.

attn_opt: implementation/scripts/kernels/auto_config/attn_auto.py opt() (:40-98).

`attn_opt` takes an optional cluster region (workload_modeling.region), used only when it serves as a seed of the
region plan (docs/designs/stage1-submesh-mapping.md §3.4): the mesh becomes the region. Without one it is the
baseline rule on the whole chip, unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import region as RG
from .region import FULL, Region

TILE = 128          # 4 * redmule_ce_height (H1: RedMulE 32 high)
MESH = (FULL.rx, FULL.ry)   # chip clusters (x, y), from constants.yaml arch (H1: 8 x 8)


def _opt_axis(n: int, cap: int = MESH[0]) -> tuple[int, int] | None:
    """attn_auto opt() along one axis, as written: tile = min(128, n), assert n % tile == 0; scale = n / tile,
    rounded up to a power of two with tile = n / scale (assert n % scale == 0); scale capped at the mesh side
    (`cap`: the region side of that axis when a region is given). None where one of opt()'s asserts would fail."""
    tile = min(TILE, n)
    if n % tile:
        return None
    s = n // tile
    if s & (s - 1):
        s = 1 << (s - 1).bit_length()
        if n % s:
            return None
        tile = n // s
    return min(s, cap), tile


@dataclass(frozen=True)
class AttnSetting:
    sx: int
    sy: int
    Br: int
    Bc: int
    q_pad: int          # query rows per head after padding (the head-block row count of Q and O)
    kv_pad: int         # key rows per head after padding (the head-block row count of K and V)
    async_: int
    fix: str            # "" or the recorded changes to upstream's rule


def attn_opt(hq: int, hkv: int, q: int, kv: int, region: Region | None = None) -> AttnSetting:
    """Rows Y = q * hq / hkv (the query heads of one KV head stacked), columns X = kv; block Br = sy * tile_y,
    Bc = sx * tile_x; async only when the batch (1 here) exceeds the free groups, so collective mode.

    Fixes (stage-1), each recorded in `fix`:
    - padding: upstream's callers pass lengths its asserts accept; SmolVLA's (50, 241, 291) are not. Each length
      is padded to the smallest value for which opt() runs as written (q per head, so Y stays q_pad * hq / hkv).
    - head coverage: upstream does not check it. With G = 64 / (sx * sy) groups, a KV-head count above G and not
      a multiple of it leaves heads unprocessed (seen: 15x241x241x64 fails the output check), so the larger scale
      is halved until the heads fit (hkv <= G or hkv % G == 0). If no scale down to 1 x 1 covers them, ValueError:
      the fix exists so that every head is processed, so a setting that drops heads is not returned. On the whole
      chip 1 x 1 gives G = 64 groups, more than any KV-head count here, so the baseline never raises.

    region (seed use only): sy capped at the region height Ry (rows axis), sx at its width Rx (KV axis), and
    G = Rx * Ry / (sx * sy). The head and row-tile fixes then follow the region kernels (region.attn_kernels):
    every head is covered (ceil split, R-C9b), so the scale is never halved, and the row tile need only be a
    multiple of 4 (L5) instead of 64. None = the whole chip (the baseline rule with the stage-1 kernels; the padding
    search then uses the chip's caps, as before)."""
    cx, cy = (region.rx, region.ry) if region is not None else MESH
    if region is not None:
        region.require_supported()
    R = region if region is not None else FULL
    row_tile = RG.attn_row_tile(R)
    r = hq // hkv
    fix = []
    qp = q
    while _opt_axis(qp * r, cy) is None:
        qp += 1
    kvp = kv
    while _opt_axis(kvp, cx) is None:
        kvp += 1
    if (qp, kvp) != (q, kv):
        fix.append(f"padded q {q}->{qp}, kv {kv}->{kvp} so opt() runs as written")
    sy, ty = _opt_axis(qp * r, cy)
    sx, tx = _opt_axis(kvp, cx)
    while not RG.attn_heads_covered(hkv, sx, sy, R):
        if sx == sy == 1:
            raise ValueError(f"attn_opt: no group scale covers {hkv} KV heads on {cx} x {cy} clusters")
        if sy >= sx:
            sy //= 2
        else:
            sx //= 2
    if (sx, sy) != _scales(qp * r, kvp, cx, cy):
        fix.append(f"scale halved to {sx}x{sy} so all {hkv} KV heads are processed")
    # row tile: every run with Br / sy = 96 failed the output check (prefix 15x241x241, expert 15x50x291 and
    # 15x50x241 under the rules above; cause: R-C9a, the skipped remainder rows), every pass had a multiple of 64 (64..256). Keep the
    # scale and take the largest multiple of 64 <= opt()'s tile that divides the rows; if none, halve sy.
    # On a region (region kernels, R-C9a) the same search with multiples of 4 (L5).
    if ty % row_tile:
        ty0, sy0 = ty, sy
        while True:
            rows = (qp * r) // sy
            fits = [t for t in range(row_tile, rows + 1, row_tile) if rows % t == 0]
            if fits:
                below = [t for t in fits if t <= ty]
                ty = max(below) if below else min(fits)
                break
            if sy == 1:     # not reached on the whole chip; on a small region the rule has no valid row tile
                raise ValueError(f"attn_opt: no row tile that is a multiple of {row_tile} for {qp * r} rows")
            sy //= 2
            ty = min(ty * 2, (qp * r) // sy)
        fix.append(f"row tile {ty0}->{ty}" + (f", sy {sy0}->{sy}" if sy != sy0 else "")
                   + (" (Br / sy = 96 fails the output check; multiples of 64 pass)" if row_tile == 64
                      else f" (Br / sy a multiple of {row_tile}, L5)"))
    # block = scale * tile; the halved axis keeps opt()'s tile, so the block must still divide the padded length
    Br, Bc = sy * ty, sx * tx
    assert (qp * r) % Br == 0 and kvp % Bc == 0, (qp, kvp, Br, Bc)
    return AttnSetting(sx=sx, sy=sy, Br=Br, Bc=Bc, q_pad=qp, kv_pad=kvp, async_=0, fix="; ".join(fix))


def _scales(y: int, x: int, cx: int = MESH[0], cy: int = MESH[1]) -> tuple[int, int]:
    return _opt_axis(x, cx)[0], _opt_axis(y, cy)[0]
