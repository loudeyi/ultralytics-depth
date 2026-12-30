"""metdist data layer: 6- or 7-column labels ``cls cx cy w h d_norm [conf_w]`` from labels_root."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ultralytics.data.augment import Compose, Format, LetterBox, RandomFlip, RandomHSV, RandomPerspective
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER
from ultralytics.utils.instance import Instances

DIST_MAX = 15.0
_SEG_RESAMPLES = 1000
_BAL_PREFIXES = ("plant1", "hook", "n_video44", "n_video53", "n_video62")


def _read_dist_label(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Parse one 6- or 7-column label file -> (cls, xywh, dist, dist_w, counters)."""
    stats = {"boxes": 0, "ignore": 0, "degenerate": 0, "clipped": 0}
    if not path.is_file():
        stats["missing_file"] = 1
        return (
            np.zeros((0, 1), np.float32),
            np.zeros((0, 4), np.float32),
            np.zeros((0, 1), np.float32),
            np.zeros((0, 1), np.float32),
            stats,
        )
    cls, boxes, dist, dist_w = [], [], [], []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            t = s.split()
            if len(t) not in (6, 7):
                raise ValueError(
                    f"{path}:{ln}: expected 6 or 7 columns 'cls cx cy w h d_norm [conf_w]', got {len(t)} columns."
                )
            c = int(float(t[0]))
            x, y, w, h = (float(v) for v in t[1:5])
            d = float(t[5])
            if not np.isfinite(d) or (d != -1.0 and not (0.0 <= d <= 1.0)):
                raise ValueError(f"{path}:{ln}: d_norm={d} outside {{-1}} U [0,1]")
            if len(t) == 7:
                cw = float(t[6])
                if not np.isfinite(cw) or not (0.0 <= cw <= 5.0):
                    raise ValueError(f"{path}:{ln}: conf_w={cw} outside [0,5]")
            else:
                cw = 1.0 if d >= 0 else 0.0
            if w <= 0 or h <= 0:
                stats["degenerate"] += 1
                continue
            x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
            x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)
            if x2 <= x1 or y2 <= y1:
                stats["degenerate"] += 1
                continue
            if (x1, y1, x2, y2) != (x - w / 2, y - h / 2, x + w / 2, y + h / 2):
                stats["clipped"] += 1
            cls.append(c)
            boxes.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
            dist.append(d)
            dist_w.append(cw)
            stats["boxes"] += 1
            if d < 0:
                stats["ignore"] += 1
    return (
        np.asarray(cls, np.float32).reshape(-1, 1),
        np.asarray(boxes, np.float32).reshape(-1, 4),
        np.asarray(dist, np.float32).reshape(-1, 1),
        np.asarray(dist_w, np.float32).reshape(-1, 1),
        stats,
    )


class DistFormat(Format):
    """``Format`` that also emits ``dist`` (n, 1) and ``dist_w`` (n, 1) tensors."""

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        dist = labels.pop("dist", None)
        dist_w = labels.pop("dist_w", None)
        params = super().get_params(labels)
        params["dist"] = dist
        params["dist_w"] = dist_w
        return params

    def apply_instances(self, labels: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        labels = super().apply_instances(labels, params)
        n = int(labels["bboxes"].shape[0])
        p = params or {}
        dist = p.get("dist")
        if dist is None:
            dist = np.full((n, 1), -1.0, np.float32)
        dist = np.asarray(dist, dtype=np.float32).reshape(-1, 1)
        if dist.shape[0] != n:
            raise RuntimeError(f"dist/label desync after augmentation: {dist.shape[0]} distances vs {n} boxes")
        dist_w = p.get("dist_w")
        if dist_w is None:
            dist_w = np.where(dist >= 0, 1.0, 0.0).astype(np.float32)
        dist_w = np.asarray(dist_w, dtype=np.float32).reshape(-1, 1)
        if dist_w.shape[0] != n:
            raise RuntimeError(f"dist_w/label desync after augmentation: {dist_w.shape[0]} weights vs {n} boxes")
        labels["dist"] = torch.from_numpy(dist)
        labels["dist_w"] = torch.from_numpy(dist_w)
        return labels


class DistRandomPerspective(RandomPerspective):
    """RandomPerspective that keeps ``labels["dist"]`` & ``labels["dist_w"]`` aligned with surviving boxes."""

    def __init__(self, *args: Any, scale_sync: bool = False, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.scale_sync = bool(scale_sync)

    def apply_instances(self, labels: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        cls = labels["cls"]
        dist = labels.pop("dist", None)
        dist_w = labels.pop("dist_w", None)
        instances = labels.pop("instances")
        instances.convert_bbox(format="xyxy")
        instances.denormalize(*params["orig_shape"][::-1])

        M = params["M"]
        scale = params["scale"]
        bboxes = self.apply_bboxes(instances.bboxes, M)

        segments = instances.segments
        keypoints = instances.keypoints
        if len(segments):
            bboxes, segments = self.apply_segments(segments, M, params["size"])
        if keypoints is not None:
            keypoints = self.apply_keypoints(keypoints, M, params["size"])
        new_instances = Instances(bboxes, segments, keypoints, bbox_format="xyxy", normalized=False)
        new_instances.clip(*params["size"], preserve_obb=self.preserve_obb)

        instances.scale(scale_w=scale, scale_h=scale, bbox_only=True)
        i = self.box_candidates(
            box1=instances.bboxes.T, box2=new_instances.bboxes.T, area_thr=0.01 if len(segments) else 0.10
        )
        labels["instances"] = new_instances[i]
        labels["cls"] = cls[i]
        if dist is not None:
            dist = np.asarray(dist, dtype=np.float32).reshape(-1, 1)
            if dist.shape[0] != len(i):
                raise RuntimeError(f"dist/label desync before filter: {dist.shape[0]} vs {len(i)}")
            dist = dist[i].copy()
            if self.scale_sync and scale > 0:
                valid = dist >= 0
                if valid.any():
                    dist[valid] = np.clip(dist[valid] / float(scale), 0.2 / DIST_MAX, 1.0)
            labels["dist"] = dist
        if dist_w is not None:
            dist_w = np.asarray(dist_w, dtype=np.float32).reshape(-1, 1)
            if dist_w.shape[0] != len(i):
                raise RuntimeError(f"dist_w/label desync before filter: {dist_w.shape[0]} vs {len(i)}")
            labels["dist_w"] = dist_w[i].copy()
        return labels


class DistDataset(YOLODataset):
    """YOLODataset reading 6- or 7-column distance labels from ``labels_root``."""

    format_class = DistFormat

    def __init__(self, *args: Any, labels_root: str | Path | None = None, **kwargs: Any):
        if labels_root is None:
            raise ValueError("DistDataset requires labels_root (…/PF_11.9/labels_dist)")
        self.labels_root = Path(labels_root)
        self.dist_stats = {
            "images": 0,
            "boxes": 0,
            "ignore": 0,
            "empty": 0,
            "degenerate": 0,
            "clipped": 0,
            "missing": 0,
        }
        if not self.labels_root.is_dir():
            raise FileNotFoundError(f"labels_root not found: {self.labels_root}")
        super().__init__(*args, **kwargs)

    def _label_path_for(self, im_file: str) -> Path:
        parts = list(Path(im_file).parts)
        if "images" not in parts:
            raise ValueError(f"image path has no 'images' component: {im_file}")
        idx = len(parts) - 1 - parts[::-1].index("images")
        rel = Path(*parts[idx + 1 :]).with_suffix(".txt")
        return self.labels_root / rel

    @staticmethod
    def _image_shape(im_file: str) -> tuple[int, int]:
        with Image.open(im_file) as im:
            w, h = im.size
        return int(h), int(w)

    def get_labels(self) -> list[dict]:  # noqa: D102
        labels: list[dict] = []
        for im_file in self.im_files:
            lp = self._label_path_for(im_file)
            try:
                cls, bboxes, dist, dist_w, st = _read_dist_label(lp)
            except ValueError as e:
                raise ValueError(f"bad distance label: {e}") from e
            h, w = self._image_shape(im_file)
            self.dist_stats["images"] += 1
            self.dist_stats["boxes"] += st["boxes"]
            self.dist_stats["ignore"] += st["ignore"]
            self.dist_stats["degenerate"] += st["degenerate"]
            self.dist_stats["clipped"] += st["clipped"]
            self.dist_stats["missing"] += st.get("missing_file", 0)
            n = len(cls)
            if n == 0:
                self.dist_stats["empty"] += 1
            labels.append(
                {
                    "im_file": im_file,
                    "shape": (h, w),
                    "cls": cls,
                    "bboxes": bboxes,
                    "segments": np.zeros((0, _SEG_RESAMPLES, 2), np.float32),
                    "keypoints": None,
                    "normalized": True,
                    "bbox_format": "xywh",
                    "dist": dist,
                    "dist_w": dist_w,
                }
            )
        LOGGER.info(
            f"{self.prefix}distant labels: root={self.labels_root} images={self.dist_stats['images']} "
            f"boxes={self.dist_stats['boxes']} ignore={self.dist_stats['ignore']} "
            f"empty={self.dist_stats['empty']} degenerate={self.dist_stats['degenerate']} "
            f"clipped={self.dist_stats['clipped']} missing={self.dist_stats['missing']}"
        )
        return labels

    def update_labels_info(self, label: dict) -> dict:  # noqa: D102
        dist = label.pop("dist", None)
        dist_w = label.pop("dist_w", None)
        out = super().update_labels_info(label)
        n = len(out["instances"])
        if dist is None:
            dist = np.full((n, 1), -1.0, np.float32)
        dist = np.asarray(dist, dtype=np.float32).reshape(-1, 1)
        if dist.shape[0] != n:
            raise RuntimeError(f"dist/instances desync: {dist.shape[0]} vs {n}")
        if dist_w is None:
            dist_w = np.where(dist >= 0, 1.0, 0.0).astype(np.float32)
        dist_w = np.asarray(dist_w, dtype=np.float32).reshape(-1, 1)
        if dist_w.shape[0] != n:
            raise RuntimeError(f"dist_w/instances desync: {dist_w.shape[0]} vs {n}")
        out["dist"] = dist
        out["dist_w"] = dist_w
        return out

    def build_transforms(self, hyp):  # noqa: D102
        imgsz = self.imgsz
        if isinstance(imgsz, (tuple, list)):
            h, w = int(imgsz[0]), int(imgsz[-1])
        else:
            h = w = int(imgsz)
        if self.augment:
            hyp.mosaic = hyp.mixup = hyp.cutmix = hyp.copy_paste = 0.0
            hyp.degrees = hyp.shear = hyp.perspective = 0.0
            t_list = []
            p_bg_pillar = float(os.environ.get("DETDIST_V2_BG_PILLAR_AUG", "0"))
            if p_bg_pillar > 0:
                from metdist.augment import BgPillarGlareAug

                t_list.append(BgPillarGlareAug(p=p_bg_pillar))
            p_cutpaste = float(os.environ.get("DETDIST_V2_PILLAR_CUTPASTE", "0"))
            if p_cutpaste > 0:
                from metdist.augment import PillarCutPasteAug

                tpl_dir = os.environ.get("DETDIST_V2_PILLAR_TEMPLATES", "")
                t_list.append(PillarCutPasteAug(p=p_cutpaste, template_dir=tpl_dir))
            t_list.append(
                DistRandomPerspective(
                    degrees=0.0,
                    translate=hyp.translate,
                    scale=(
                        (float(os.environ.get("DETDIST_V2_SHRINK_MIN", "0")), 1.0)
                        if 0.0 < float(os.environ.get("DETDIST_V2_SHRINK_MIN", "0") or 0.0) < 1.0
                        else hyp.scale
                    ),
                    shear=0.0,
                    perspective=0.0,
                    size=(w, h),
                    preserve_obb=getattr(self, "use_obb", False),
                    scale_sync=os.environ.get("DETDIST_V2_SCALE_SYNC", "0") == "1",
                )
            )
            p_night = float(os.environ.get("DETDIST_V2_NIGHT_AUG", "0"))
            if p_night > 0:
                from metdist.augment import NightLowLightAug

                t_list.append(NightLowLightAug(p=p_night))
            p_light = float(os.environ.get("DETDIST_V2_LIGHT_AUG", "0"))
            if p_light > 0:
                from metdist.augment import MildGlareLightAug

                t_list.append(MildGlareLightAug(p=p_light))
            t_list.extend(
                [
                    RandomHSV(hgain=hyp.hsv_h, sgain=hyp.hsv_s, vgain=hyp.hsv_v),
                    RandomFlip(direction="vertical", p=hyp.flipud),
                    RandomFlip(direction="horizontal", p=hyp.fliplr),
                ]
            )
            transforms = Compose(t_list)
        else:
            transforms = Compose([LetterBox(new_shape=(h, w), scaleup=False)])
        transforms.append(
            self.format_class(
                bbox_format="xywh",
                normalize=True,
                return_mask=False,
                return_keypoint=False,
                return_obb=False,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask,
                bgr=hyp.bgr if self.augment else 0.0,
            )
        )
        return transforms

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:  # noqa: D102
        new_batch = YOLODataset.collate_fn(batch)
        if "dist" in new_batch:
            new_batch["dist"] = torch.cat(list(new_batch["dist"]), 0)
        if "dist_w" in new_batch:
            new_batch["dist_w"] = torch.cat(list(new_batch["dist_w"]), 0)
        return new_batch


class GenDataset(DistDataset):
    """DistDataset + BackgroundSwap + optional camera-balanced oversampling (train only)."""

    def get_img_files(self, img_path):  # noqa: D102
        files = super().get_img_files(img_path)
        if self.augment and os.environ.get("DETDIST_V2_BAL_SAMPLING", "0") == "1":
            balanced = []
            extra = 0
            for f in files:
                balanced.append(f)
                if Path(f).stem.startswith(_BAL_PREFIXES):
                    balanced.append(f)
                    extra += 1
            LOGGER.info(
                f"{self.prefix}camera-balanced oversampling: +{extra} samples ({len(files)} -> {len(balanced)})"
            )
            return balanced
        return files

    def build_transforms(self, hyp):
        transforms = super().build_transforms(hyp)
        p = float(os.environ.get("DETDIST_V2_BGSWAP", "0"))
        if self.augment and p > 0:
            from metdist.augment import BackgroundSwap

            transforms.transforms.insert(0, BackgroundSwap(self, p=p))
        return transforms
