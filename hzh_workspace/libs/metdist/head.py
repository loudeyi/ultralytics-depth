"""Detect heads with per-level distance regression (DetectDistV2 and DetectDistV3 DistFPN).

Both heads output log-depth logits in [log(0.2), log(15.0)] on the one-to-many
branch (`out["dist"]`, anchor order P3 -> P5) so downstream evaluators and 12-way
split RK3576/RK3588 ONNX/RKNN deployment keep the exact same interface:
  * DetectDistV2: legacy independent per-level 3x3+3x3 towers (for loading v3.1.2..v5);
  * DetectDistV3: DistFPN -- lateral 1x1 projection with (x, y, r) fisheye coords and
    clamped box geometry (l, t, r, b), P5 SPPF-Lite global context, top-down FPN fusion,
    and per-level residual refinement heads (+~190K params at mid=64).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect

LOG_MIN = math.log(0.2)
LOG_MAX = math.log(15.0)
_COORD_CACHE: dict = {}


def logits_to_m(logits: torch.Tensor) -> torch.Tensor:
    """Decode log-depth logits to metres, clamped to the label range."""
    return torch.exp(logits.clamp(LOG_MIN, LOG_MAX))


class DetectDistV2(Detect):
    """``Detect`` + one deep distance tower per level on the one-to-many branch."""

    def add_distance_branch(
        self, chs: list[int] | tuple[int, ...], mid: int = 32, dropout: float = 0.0, use_coord: bool = False
    ) -> None:
        self.dist_dropout = float(dropout)
        self.dist_coord = bool(use_coord)
        in_add = 3 if self.dist_coord else 0
        self.dist = nn.ModuleList(
            [nn.Sequential(Conv(int(c) + in_add, mid, 3), nn.Conv2d(mid, 1, 3, padding=1)) for c in chs]
        )
        for tower in self.dist:
            nn.init.normal_(tower[-1].weight, mean=0.0, std=0.001)
            nn.init.constant_(tower[-1].bias, math.log(5.0))

    def _get_coord_map(self, xi: torch.Tensor) -> torch.Tensor:
        b, _, h, w = xi.shape
        key = (int(h), int(w), str(xi.device), xi.dtype)
        tracing = torch.jit.is_tracing()
        coord = None if tracing else _COORD_CACHE.get(key)
        if coord is None or coord.device != xi.device or coord.dtype != xi.dtype:
            ys = torch.linspace(-1.0, 1.0, int(h), device=xi.device, dtype=xi.dtype)
            xs = torch.linspace(-1.0, 1.0, int(w), device=xi.device, dtype=xi.dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            rr = torch.sqrt(xx * xx + yy * yy)
            coord = torch.stack((xx, yy, rr), dim=0).unsqueeze(0).contiguous()
            if not tracing:
                _COORD_CACHE[key] = coord
        if b != 1:
            coord = coord.expand(b, -1, -1, -1)
        return coord

    def _append_coord(self, xi: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "dist_coord", False):
            return xi
        return torch.cat((xi, self._get_coord_map(xi)), dim=1)

    def forward_head(
        self, x: list[torch.Tensor], box_head: nn.Module | None = None, cls_head: nn.Module | None = None
    ) -> dict[str, torch.Tensor]:
        out = super().forward_head(x, box_head, cls_head)
        if not out:
            return out
        dist = getattr(self, "dist", None)
        if dist is not None and box_head is self.one2many["box_head"]:
            bs = x[0].shape[0]
            p = getattr(self, "dist_dropout", 0.0)
            maps = []
            for xi, tower in zip(x, dist):
                inp = self._append_coord(xi)
                h = tower[0](inp)
                if self.training and p > 0:
                    h = torch.nn.functional.dropout2d(h, p, True)
                maps.append(tower[-1](h).view(bs, 1, -1))
            out["dist"] = torch.cat(maps, dim=2)
        return out

    def bias_init(self) -> None:  # pragma: no cover
        super().bias_init()
        for tower in getattr(self, "dist", None) or []:
            nn.init.constant_(tower[-1].bias, math.log(5.0))


class DetectDistV3(DetectDistV2):
    """``Detect`` + DistFPN cross-scale distance branch with global P5 context & box geometry."""

    def add_distance_branch(
        self,
        chs: list[int] | tuple[int, ...],
        mid: int = 64,
        dropout: float = 0.0,
        use_coord: bool = True,
        use_box_geom: bool = True,
    ) -> None:
        if len(chs) != 3:
            raise ValueError(f"DetectDistV3 expects 3 FPN levels, got {len(chs)}")
        self.dist_dropout = float(dropout)
        self.dist_coord = bool(use_coord)
        self.dist_box_geom = bool(use_box_geom)
        in_add = (3 if self.dist_coord else 0) + (4 if self.dist_box_geom else 0)

        # Keep all distance weights under `self.dist` so `.dist.` optimizer/freeze rules apply uniformly.
        self.dist = nn.ModuleDict(
            {
                "lat": nn.ModuleList([Conv(int(c) + in_add, mid, 1) for c in chs]),
                "p5_pool": nn.MaxPool2d(kernel_size=5, stride=1, padding=2),
                "p5_ctx": nn.Sequential(Conv(mid * 3, mid, 1), Conv(mid, mid, 3)),
                "td4": Conv(mid, mid, 3),
                "td3": Conv(mid, mid, 3),
                "up": nn.Upsample(scale_factor=2.0, mode="nearest"),
                "refine": nn.ModuleList([Conv(mid, mid, 3) for _ in chs]),
                "out": nn.ModuleList([nn.Conv2d(mid, 1, 1) for _ in chs]),
            }
        )
        for head_conv in self.dist["out"]:
            nn.init.normal_(head_conv.weight, mean=0.0, std=0.001)
            nn.init.constant_(head_conv.bias, math.log(5.0))

    def _dist_forward_maps(
        self,
        x: list[torch.Tensor],
        box_maps: list[torch.Tensor] | None = None,
        coord_bufs: list[torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        d = self.dist
        lats = []
        for i, xi in enumerate(x):
            parts = [xi]
            if getattr(self, "dist_coord", False):
                parts.append(coord_bufs[i] if coord_bufs is not None else self._get_coord_map(xi))
            if getattr(self, "dist_box_geom", False):
                if box_maps is None:
                    raise RuntimeError("DetectDistV3 requires box_maps when dist_box_geom=True")
                # Scale pixel-stride (l, t, r, b) logits into an INT8-friendly [0, 2] range.
                parts.append(box_maps[i].clamp(0.0, 40.0) * 0.05)
            inp = torch.cat(parts, dim=1) if len(parts) > 1 else xi
            lats.append(d["lat"][i](inp))

        p5_lat = lats[2]
        y1 = d["p5_pool"](p5_lat)
        y2 = d["p5_pool"](y1)
        f5 = d["p5_ctx"](torch.cat((p5_lat, y1, y2), dim=1))
        f4 = d["td4"](lats[1] + d["up"](f5))
        f3 = d["td3"](lats[0] + d["up"](f4))

        drop_p = getattr(self, "dist_dropout", 0.0)
        outs = []
        for i, feat in enumerate((f3, f4, f5)):
            h = feat + d["refine"][i](feat)
            if self.training and drop_p > 0.0:
                h = torch.nn.functional.dropout2d(h, drop_p, True)
            outs.append(d["out"][i](h))
        return outs

    def forward_head(
        self, x: list[torch.Tensor], box_head: nn.Module | None = None, cls_head: nn.Module | None = None
    ) -> dict[str, torch.Tensor]:
        out = Detect.forward_head(self, x, box_head, cls_head)
        if not out:
            return out
        dist = getattr(self, "dist", None)
        if dist is not None and box_head is self.one2many["box_head"]:
            bs = x[0].shape[0]
            box_maps = None
            if getattr(self, "dist_box_geom", False):
                boxes_det = out["boxes"].detach()
                box_maps = []
                off = 0
                for xi in x:
                    h_i, w_i = int(xi.shape[-2]), int(xi.shape[-1])
                    n_i = h_i * w_i
                    box_maps.append(boxes_det[:, :, off : off + n_i].view(bs, 4 * self.reg_max, h_i, w_i))
                    off += n_i
            maps = self._dist_forward_maps(x, box_maps=box_maps)
            out["dist"] = torch.cat([m.view(bs, 1, -1) for m in maps], dim=2)
        return out

    def bias_init(self) -> None:  # pragma: no cover
        Detect.bias_init(self)
        dist = getattr(self, "dist", None)
        if isinstance(dist, nn.ModuleDict) and "out" in dist:
            for head_conv in dist["out"]:
                nn.init.constant_(head_conv.bias, math.log(5.0))
