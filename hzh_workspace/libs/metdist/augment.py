"""Training-only domain & illumination augmentations for metdist.

* BackgroundSwap: lighting-consistent background replacement with feathered crop
edges (day donors for day scenes, night donors for n_video scenes), breaking
scene-identity memorization without harsh rectangular paste artifacts.
* NightLowLightAug: nonlinear gamma darkening + sensor noise + light motion blur
so the distance branch learns nighttime-robust cues across all anchors.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np


class BackgroundSwap:
    def __init__(self, dataset, p: float = 0.5, max_persons: int = 3):
        self.ds = dataset
        self.p = float(p)
        self.max_persons = int(max_persons)
        unique_files = list(dict.fromkeys(getattr(dataset, "im_files", [])))
        self.night_files = [f for f in unique_files if Path(f).stem.startswith("n_video")]
        self.day_files = [f for f in unique_files if not Path(f).stem.startswith("n_video")]

    def __call__(self, labels):
        if self.p <= 0 or random.random() > self.p:
            return labels
        img = labels["img"]
        H, W = img.shape[:2]
        inst = labels["instances"]
        cls = labels["cls"]
        dist = labels.get("dist")
        dist_w = labels.get("dist_w")
        if len(inst) == 0 or dist is None:
            return labels

        bb = inst.bboxes
        if hasattr(bb, "numpy"):
            bb = bb.numpy()
        bb = np.asarray(bb, dtype=np.float32)
        fmt = getattr(getattr(inst, "_bboxes", None), "format", "xywh")
        if fmt == "xywh":
            x1 = bb[:, 0] - bb[:, 2] * 0.5
            y1 = bb[:, 1] - bb[:, 3] * 0.5
            x2 = bb[:, 0] + bb[:, 2] * 0.5
            y2 = bb[:, 1] + bb[:, 3] * 0.5
        else:
            x1, y1, x2, y2 = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]

        if getattr(inst, "normalized", True):
            px = np.stack([x1 * W, y1 * H, x2 * W, y2 * H], axis=1)
        else:
            px = np.stack([x1, y1, x2, y2], axis=1)

        cls_flat = np.asarray(cls).reshape(-1)
        dist_flat = np.asarray(dist).reshape(-1)
        cand = [
            i
            for i in range(len(inst))
            if int(cls_flat[i]) == 0
            and float(dist_flat[i]) >= 0
            and (px[i, 2] - px[i, 0]) > 8
            and (px[i, 3] - px[i, 1]) > 8
        ]
        if not cand:
            return labels
        random.shuffle(cand)
        cand = cand[: self.max_persons]

        cur_file = str(labels.get("im_file", ""))
        is_night = Path(cur_file).stem.startswith("n_video")
        pool = (
            self.night_files
            if (is_night and len(self.night_files) > 1)
            else (self.day_files if self.day_files else list(self.ds.im_files))
        )
        if not pool:
            return labels

        donor = None
        for _ in range(8):
            fn = pool[random.randrange(len(pool))]
            if fn != cur_file:
                donor = cv2.imread(fn)
                if donor is not None:
                    break
        if donor is None:
            return labels

        new_img = cv2.resize(donor, (W, H), interpolation=cv2.INTER_LINEAR)
        for i in cand:
            bx1, by1, bx2, by2 = [round(v) for v in px[i]]
            bx1, by1 = max(0, bx1), max(0, by1)
            bx2, by2 = min(W, bx2), min(H, by2)
            bw_p, bh_p = bx2 - bx1, by2 - by1
            if bw_p < 4 or bh_p < 4:
                continue
            m = max(1, min(6, bw_p // 6, bh_p // 6))
            wx = np.ones(bw_p, dtype=np.float32)
            wy = np.ones(bh_p, dtype=np.float32)
            if m > 0:
                ramp = np.linspace(0.15, 1.0, m, dtype=np.float32)
                wx[:m] = np.minimum(wx[:m], ramp)
                wx[-m:] = np.minimum(wx[-m:], ramp[::-1])
                wy[:m] = np.minimum(wy[:m], ramp)
                wy[-m:] = np.minimum(wy[-m:], ramp[::-1])
            alpha = (wy[:, None] * wx[None, :])[:, :, None]
            fg = img[by1:by2, bx1:bx2].astype(np.float32)
            bg = new_img[by1:by2, bx1:bx2].astype(np.float32)
            new_img[by1:by2, bx1:bx2] = np.clip(alpha * fg + (1.0 - alpha) * bg, 0, 255).astype(np.uint8)

        labels["img"] = new_img
        labels["instances"] = inst[cand]
        labels["cls"] = cls[cand]
        labels["dist"] = dist[cand]
        if dist_w is not None:
            labels["dist_w"] = dist_w[cand]
        return labels


class NightLowLightAug:
    """Simulate nighttime low-illumination camera response (gamma + sensor noise + light blur)."""

    def __init__(self, p: float = 0.25):
        self.p = float(p)

    def __call__(self, labels):
        if self.p <= 0 or random.random() > self.p:
            return labels
        img = labels.get("img")
        if img is None:
            return labels
        out = img
        if float(out.mean()) > 38.0:
            gamma = random.uniform(1.25, 2.05)
            gain = random.uniform(0.65, 0.95)
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * (255.0 * gain), 0, 255).astype(
                np.uint8
            )
            out = cv2.LUT(out, lut)

        sigma = random.uniform(2.5, 8.5)
        noise = np.random.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        if random.random() < 0.30:
            if random.random() < 0.5:
                k = random.choice((3, 5))
                ker = np.zeros((k, k), dtype=np.float32)
                if random.random() < 0.5:
                    ker[k // 2, :] = 1.0 / k
                else:
                    ker[:, k // 2] = 1.0 / k
                out = cv2.filter2D(out, -1, ker)
            else:
                out = cv2.GaussianBlur(out, (3, 3), 0.7)

        labels["img"] = out
        return labels


class MildGlareLightAug:
    """Moderate sunlight/glare/exposure augmentation for lighting-induced FP suppression."""

    def __init__(self, p: float = 0.25):
        self.p = float(p)

    def __call__(self, labels):
        if self.p <= 0 or random.random() > self.p:
            return labels
        img = labels.get("img")
        if img is None:
            return labels
        h, w = img.shape[:2]
        if random.random() < 0.5:
            # Mild global exposure / gamma / contrast shift
            gamma = random.uniform(0.75, 1.30)
            alpha = random.uniform(0.88, 1.15)
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * (255.0 * alpha), 0, 255).astype(
                np.uint8
            )
            labels["img"] = cv2.LUT(img, lut)
        else:
            out = img.astype(np.float32)
            if random.random() < 0.6:
                # Mild localized radial sunlight glare (warm-white BGR tint)
                cx = random.uniform(0.05 * w, 0.95 * w)
                cy = random.uniform(0.02 * h, 0.65 * h)
                sigma = random.uniform(0.18, 0.42) * min(h, w)
                peak = random.uniform(30.0, 75.0)
                yy, xx = np.ogrid[:h, :w]
                glow = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
                tint = np.array([0.92, 0.98, 1.0], dtype=np.float32).reshape(1, 1, 3)
                out += glow[:, :, None] * peak * tint
            else:
                # Mild directional backlight gradient
                peak = random.uniform(25.0, 60.0)
                mode = random.randrange(4)
                if mode == 0:
                    g = np.linspace(peak, 0.0, h, dtype=np.float32)[:, None, None]
                elif mode == 1:
                    g = np.linspace(0.0, peak, h, dtype=np.float32)[:, None, None]
                elif mode == 2:
                    g = np.linspace(peak, 0.0, w, dtype=np.float32)[None, :, None]
                else:
                    g = np.linspace(0.0, peak, w, dtype=np.float32)[None, :, None]
                out += g
            labels["img"] = np.clip(out, 0, 255).astype(np.uint8)
        return labels


class BgPillarGlareAug:
    """Background-only aggressive angle/position + afternoon strong sunlight/glare aug.

    Triggers ONLY on empty-label surround background frames (`surround_bg_*.png`) so positive person boxes and metric
    distance labels are never corrupted.
    """

    def __init__(self, p: float = 0.90):
        self.p = float(p)

    def __call__(self, labels):
        if self.p <= 0 or random.random() > self.p:
            return labels
        inst = labels.get("instances")
        if inst is not None and len(inst) != 0:
            return labels
        im_file = str(labels.get("im_file", ""))
        if not Path(im_file).stem.startswith("surround_bg_"):
            return labels
        img = labels.get("img")
        if img is None:
            return labels

        h, w = img.shape[:2]
        out = img

        # 1. Flip so pillar covers both far-left and far-right edges
        if random.random() < 0.5:
            out = np.ascontiguousarray(out[:, ::-1])

        # 2. Geometric angle / scale / translation / optional shear (keeps pillar near edges)
        angle = random.uniform(-28.0, 28.0)
        scale = random.uniform(0.65, 1.35)
        tx = random.uniform(-0.26 * w, 0.26 * w)
        ty = random.uniform(-0.15 * h, 0.15 * h)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        if random.random() < 0.4:
            shx = random.uniform(-0.15, 0.15)
            S = np.array([[1.0, shx, -shx * h * 0.5], [0.0, 1.0, 0.0]], dtype=np.float64)
            M3 = np.vstack([M, [0.0, 0.0, 1.0]])
            S3 = np.vstack([S, [0.0, 0.0, 1.0]])
            M = (S3 @ M3)[:2, :]
        M[0, 2] += tx
        M[1, 2] += ty
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        # 3. Afternoon strong directional sunlight / glare
        if random.random() < 0.88:
            f = out.astype(np.float32)
            yy, xx = np.ogrid[:h, :w]

            # 3a. Strong warm-white radial flare on left or right edge
            if random.random() < 0.65:
                if random.random() < 0.5:
                    cx = random.uniform(0.05 * w, 0.35 * w)
                else:
                    cx = random.uniform(0.65 * w, 0.95 * w)
                cy = random.uniform(0.05 * h, 0.75 * h)
                sigma = random.uniform(0.14, 0.36) * min(h, w)
                peak = random.uniform(85.0, 195.0)
                glow = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
                tint = np.array(
                    [random.uniform(0.75, 0.94), random.uniform(0.90, 1.0), 1.0],
                    dtype=np.float32,
                ).reshape(1, 1, 3)
                f += glow[:, :, None] * peak * tint

            # 3b. Vertical specular streak OR strong directional sunlight/shadow gradient
            if random.random() < 0.55:
                if random.random() < 0.5:
                    if random.random() < 0.5:
                        cx = random.uniform(0.04 * w, 0.36 * w)
                    else:
                        cx = random.uniform(0.64 * w, 0.96 * w)
                    cy = random.uniform(0.10 * h, 0.75 * h)
                    sx = random.uniform(0.03, 0.10) * w
                    sy = random.uniform(0.25, 0.55) * h
                    peak = random.uniform(90.0, 175.0)
                    streak = np.exp(-((xx - cx) ** 2) / (2.0 * sx * sx) - ((yy - cy) ** 2) / (2.0 * sy * sy)).astype(
                        np.float32
                    )
                    tint = np.array(
                        [random.uniform(0.78, 0.95), random.uniform(0.91, 1.0), 1.0],
                        dtype=np.float32,
                    ).reshape(1, 1, 3)
                    f += streak[:, :, None] * peak * tint
                else:
                    sun_add = random.uniform(60.0, 145.0)
                    shade_mul = random.uniform(0.55, 0.85)
                    t = np.linspace(0.0, 1.0, w, dtype=np.float32)
                    if random.random() < 0.5:
                        t = 1.0 - t
                    mul = (shade_mul + (1.0 - shade_mul) * t)[None, :, None]
                    add = (sun_add * (t**1.4))[None, :, None]
                    tint = np.array(
                        [random.uniform(0.80, 0.95), random.uniform(0.92, 1.0), 1.0],
                        dtype=np.float32,
                    ).reshape(1, 1, 3)
                    f = f * mul + add * tint

            # 3c. Harsh sunlight gamma / washout / optional desaturation
            if random.random() < 0.50:
                gamma = random.uniform(0.55, 1.48)
                alpha = random.uniform(0.78, 1.32)
                f = np.clip(f / 255.0, 0.0, 1.0)
                f = (f**gamma) * (255.0 * alpha)
                if random.random() < 0.40:
                    desat = random.uniform(0.15, 0.35)
                    gray = (0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2])[:, :, None]
                    f = f * (1.0 - desat) + gray * desat

            out = np.clip(f, 0, 255).astype(np.uint8)

        labels["img"] = out
        return labels


class PillarCutPasteAug:
    """Cross-background blue-pillar Cut-Paste augmentation with shell-remount drift.

    Pastes train-only RGBA blue-pillar cutouts onto non-`surround_bg_` images at randomized
    position/angle/scale/lighting/glare while strictly enforcing a GT collision guard (max IoA_gt <= 0.08) so person/bag
    labels & distances are never corrupted.
    """

    def __init__(self, p: float = 0.25, template_dir: str = "", max_ioa_gt: float = 0.08):
        self.p = float(p)
        self.max_ioa_gt = float(max_ioa_gt)
        default_dir = Path(
            "/home/kang/workspace/projects/yolo-depth/ultralytics-depth/hzh_workspace/datasets/pillar_templates_v8"
        )
        self.template_dir = Path(template_dir) if template_dir else default_dir
        self._templates = None  # lazy load per DataLoader worker

    def _load_templates(self):
        if self._templates is not None:
            return self._templates
        tpls = []
        if self.template_dir.is_dir():
            for p in sorted(self.template_dir.glob("tpl_*.png")):
                bgra = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if bgra is not None and bgra.ndim == 3 and bgra.shape[2] == 4:
                    kind = "edge" if "_edge_" in p.name else "mast"
                    orig_side = "left" if ("_cam2_" in p.name or "_cam3_" in p.name) else "right"
                    tpls.append((p.name, kind, orig_side, bgra))
        self._templates = tpls
        return tpls

    @staticmethod
    def _gt_boxes_xyxy(labels, h: int, w: int) -> np.ndarray:
        inst = labels.get("instances")
        if inst is None or len(inst) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        binst = getattr(inst, "_bboxes", None)
        if binst is None or binst.bboxes is None or len(binst.bboxes) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        b = np.asarray(binst.bboxes, dtype=np.float32).copy()
        fmt = getattr(binst, "format", "xywh")
        if fmt == "xywh":
            x1 = b[:, 0] - b[:, 2] * 0.5
            y1 = b[:, 1] - b[:, 3] * 0.5
            x2 = b[:, 0] + b[:, 2] * 0.5
            y2 = b[:, 1] + b[:, 3] * 0.5
            xyxy = np.stack([x1, y1, x2, y2], axis=1)
        else:
            xyxy = b[:, :4].copy()
        if getattr(inst, "normalized", False) or (xyxy.max() <= 1.5 and min(h, w) > 8):
            xyxy[:, [0, 2]] *= float(w)
            xyxy[:, [1, 3]] *= float(h)
        return xyxy

    @staticmethod
    def _max_ioa_gt(px0: float, py0: float, px1: float, py1: float, gt_xyxy: np.ndarray) -> float:
        if len(gt_xyxy) == 0:
            return 0.0
        il = np.maximum(px0, gt_xyxy[:, 0])
        it = np.maximum(py0, gt_xyxy[:, 1])
        ir = np.minimum(px1, gt_xyxy[:, 2])
        ib = np.minimum(py1, gt_xyxy[:, 3])
        inter = np.maximum(0.0, ir - il) * np.maximum(0.0, ib - it)
        area = np.maximum(1e-6, (gt_xyxy[:, 2] - gt_xyxy[:, 0]) * (gt_xyxy[:, 3] - gt_xyxy[:, 1]))
        return float((inter / area).max())

    def _paste_one(
        self, canvas: np.ndarray, gt_xyxy: np.ndarray, kind: str, orig_side: str, bgra: np.ndarray, force_side=None
    ) -> bool:
        h, w = canvas.shape[:2]
        # Templates were extracted at 720p (height=720)
        rel_h = bgra.shape[0] / 720.0
        rel_w = bgra.shape[1] / 720.0
        for _ in range(6):
            side = force_side if force_side is not None else random.choice(("left", "right"))
            t = bgra
            # Flip so template naturally aligns with target side (plus occasional flip for mast symmetry)
            need_flip = (side != orig_side) if kind == "edge" else (random.random() < 0.5)
            if need_flip:
                t = np.ascontiguousarray(t[:, ::-1])

            # Shell-remount scale drift: 0.65..1.35x relative to native frame height
            sc = random.uniform(0.65, 1.35)
            tw = max(8, round(rel_w * h * sc))
            th = max(12, round(rel_h * h * sc))
            # Keep aspect cleanly and prevent absurdly large canvas allocation
            if th > int(h * 1.45):
                fit = (h * 1.45) / th
                tw, th = max(8, round(tw * fit)), round(th * fit)
            rz = cv2.resize(t, (tw, th), interpolation=cv2.INTER_LINEAR)

            # Shell-remount rotation drift: +-25 deg with transparent border
            angle = random.uniform(-25.0, 25.0)
            M = cv2.getRotationMatrix2D((tw * 0.5, th * 0.5), angle, 1.0)
            rot = cv2.warpAffine(
                rz, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
            )

            # Placement with shell-remount translation drift
            if kind == "edge":
                # Keep flush near outer border with +-0.08*w drift
                if side == "left":
                    x0 = round(random.uniform(-0.08 * w, 0.08 * w))
                else:
                    x0 = round(w - tw + random.uniform(-0.08 * w, 0.08 * w))
                y0 = round((h - th) * 0.5 + random.uniform(-0.15 * h, 0.15 * h))
            else:
                # Inner mast: allow broad lateral drift (0.02..0.32*w or 0.68..0.98*w center)
                if side == "left":
                    cx = random.uniform(0.02 * w, 0.32 * w)
                else:
                    cx = random.uniform(0.68 * w, 0.98 * w)
                x0 = round(cx - tw * 0.5)
                y0 = round(h * 0.52 - th * 0.5 + random.uniform(-0.15 * h, 0.15 * h))

            # Compute clipped intersection with canvas
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(w, x0 + tw), min(h, y0 + th)
            if cx1 <= cx0 + 4 or cy1 <= cy0 + 4:
                continue
            tx0, ty0 = cx0 - x0, cy0 - y0
            tx1, ty1 = tx0 + (cx1 - cx0), ty0 + (cy1 - cy0)
            patch = rot[ty0:ty1, tx0:tx1]
            alpha_u8 = patch[:, :, 3]
            ays, axs = np.nonzero(alpha_u8 > 24)
            if ays.size < 20:
                continue
            # Tight alpha bbox in canvas coords for GT collision check
            bx0, by0 = cx0 + int(axs.min()), cy0 + int(ays.min())
            bx1, by1 = cx0 + int(axs.max()), cy0 + int(ays.max())
            if self._max_ioa_gt(bx0, by0, bx1, by1, gt_xyxy) > self.max_ioa_gt:
                continue

            # Photometric adaptation on the pasted pillar only (exposure, backlit silhouette, glare washout)
            rgb = patch[:, :, :3].astype(np.float32)
            # 1) brightness/gamma/color tint
            gamma = random.uniform(0.60, 1.55)
            gain = random.uniform(0.55, 1.35)
            rgb = np.clip((rgb / 255.0) ** gamma * (255.0 * gain), 0.0, 255.0)
            tint = np.array(
                [random.uniform(0.85, 1.12), random.uniform(0.88, 1.10), random.uniform(0.85, 1.15)], dtype=np.float32
            )
            rgb *= tint.reshape(1, 1, 3)
            # 2) 50% chance localized strong sunlight glare/washout OR backlit darkening
            if random.random() < 0.50:
                if random.random() < 0.65:
                    ph, pw = rgb.shape[:2]
                    yy, xx = np.ogrid[:ph, :pw]
                    gx = random.uniform(0.1 * pw, 0.9 * pw)
                    gy = random.uniform(0.05 * ph, 0.65 * ph)
                    sig = random.uniform(0.22, 0.55) * max(ph, pw)
                    peak = random.uniform(70.0, 165.0)
                    flare = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sig * sig)).astype(np.float32)
                    gtint = np.array([0.82, 0.94, 1.0], dtype=np.float32).reshape(1, 1, 3)
                    rgb += flare[:, :, None] * peak * gtint
                else:
                    # backlit dark silhouette with slight desaturation
                    rgb *= random.uniform(0.32, 0.62)
                    gray = (0.114 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.299 * rgb[:, :, 2])[:, :, None]
                    rgb = rgb * 0.65 + gray * 0.35
            rgb = np.clip(rgb, 0.0, 255.0)

            alpha = (alpha_u8.astype(np.float32) / 255.0)[:, :, None]
            dst = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
            canvas[cy0:cy1, cx0:cx1] = np.clip(rgb * alpha + dst * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
            return True
        return False

    def __call__(self, labels):
        if self.p <= 0 or random.random() > self.p:
            return labels
        im_file = str(labels.get("im_file", ""))
        if Path(im_file).stem.startswith("surround_bg_"):
            return labels
        tpls = self._load_templates()
        if not tpls:
            return labels
        img = labels.get("img")
        if img is None:
            return labels
        h, w = img.shape[:2]
        gt_xyxy = self._gt_boxes_xyxy(labels, h, w)
        canvas = img.copy()

        _, kind1, side1, bgra1 = random.choice(tpls)
        pasted_side = random.choice(("left", "right"))
        ok1 = self._paste_one(canvas, gt_xyxy, kind1, side1, bgra1, force_side=pasted_side)
        if ok1 and random.random() < 0.20:
            opp_side = "right" if pasted_side == "left" else "left"
            _, kind2, side2, bgra2 = random.choice(tpls)
            self._paste_one(canvas, gt_xyxy, kind2, side2, bgra2, force_side=opp_side)
        if ok1:
            labels["img"] = canvas
        return labels
