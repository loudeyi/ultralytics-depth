"""detdist_v2 trainer: v1 data path + two-source warm start.

* dataset: detdist.data.DistDataset (unchanged), labels_root defaults to
<dataset_root>/labels_dist_own (coco/fpv distance masked to -1, detection
supervision intact);
* warm start: backbone (model.0..model.10) from a metric-depth checkpoint
(model_common/yolo26n-depth.pt), remaining matching weights from a
detection checkpoint (runs/detdist_pf_cal/weights/best.pt); the new
distance towers always start fresh. Both sources are optional.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from metdist.data import GenDataset
from metdist.model import DistV2Model
from ultralytics.engine.trainer import RANK
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER, colorstr
from ultralytics.utils.torch_utils import unwrap_model

DEFAULT_LABELS_ROOT = "/mnt/data2/hzh/PF_11.9/labels_dist_own"
BACKBONE_IDS = range(11)  # yaml layers 0..10


def _is_backbone(key: str) -> bool:
    if not key.startswith("model."):
        return False
    part = key.split(".", 2)[1]
    return part.isdigit() and int(part) in BACKBONE_IDS


def _ckpt_state(weights) -> dict:
    if isinstance(weights, dict):
        m = weights.get("ema") or weights.get("model")
    else:
        m = weights
    return m.float().state_dict()


class DistV2Trainer(DetectionTrainer):
    labels_root: str = os.environ.get("DETDIST_LABELS_ROOT", DEFAULT_LABELS_ROOT)
    depth_weights: str = ""  # set by tools/train/train_detdist_v2.py
    det_weights: str = ""

    def build_dataset(self, img_path, mode="train", batch=None):  # noqa: D102
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        if os.environ.get("DETDIST_V2_DET_ONLY", "0") == "1":
            # detection-only stage: stock dataset keeps mosaic/small-object augs;
            # batch carries no dist column, distance loss stays zero
            from ultralytics.data.dataset import YOLODataset

            return YOLODataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=mode == "train",
                hyp=self.args,
                rect=mode == "val",
                cache=self.args.cache or None,
                single_cls=self.args.single_cls or False,
                stride=gs,
                pad=0.0 if mode == "train" else 0.5,
                prefix=colorstr(f"{mode}: "),
                task=self.args.task,
                classes=self.args.classes,
                data=self.data,
                fraction=self.args.fraction,
            )
        if not Path(self.labels_root).is_dir():
            raise FileNotFoundError(
                f"labels_root not found: {self.labels_root} "
                f"(run tools/data/make_own_dist_labels.py, or pass --labels_root)"
            )
        return GenDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=gs,
            pad=0.0 if mode == "train" else 0.5,
            prefix=colorstr(f"{mode}: "),
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction,
            labels_root=self.labels_root,
        )

    def _warm_start(self, model: DistV2Model) -> None:
        msd = model.state_dict()
        depth_loaded = 0
        if self.depth_weights:
            csd = _ckpt_state(torch.load(self.depth_weights, map_location="cpu", weights_only=False))
            take = {k: v for k, v in csd.items() if _is_backbone(k) and k in msd and msd[k].shape == v.shape}
            msd.update(take)
            depth_loaded = len(take)
            LOGGER.info(f"[detdist_v2] backbone <- {self.depth_weights}: {depth_loaded} tensors")
        if self.det_weights:
            keep_dist = os.environ.get("DETDIST_V2_KEEP_DIST", "0") == "1"
            csd = _ckpt_state(torch.load(self.det_weights, map_location="cpu", weights_only=False))
            take = {
                k: v
                for k, v in csd.items()
                if k in msd
                and msd[k].shape == v.shape
                and (keep_dist or ".dist." not in k)
                and not (depth_loaded and _is_backbone(k))
            }
            msd.update(take)
            LOGGER.info(f"[detdist_v2] neck/detect <- {self.det_weights}: {len(take)} tensors")
        model.load_state_dict(msd)

    def validate(self):
        """Distance-aware fitness: mAP50-95 - 2 * val/dist_loss.

        The stock fitness is detection mAP only; with a detection warm start it
        peaks at epoch ~2 and early-stops while the distance head is still
        improving (observed: best=ep2, val/dist kept dropping until ep32).
        """
        if self.ema and self.world_size > 1:
            from ultralytics.utils import dist

            dist.broadcast(self.ema.ema.buffers(), src=0)
        metrics = self.validator(self)
        if metrics is None:
            return None, None
        metrics.pop("fitness", None)
        if (
            os.environ.get("DETDIST_V2_DET_HEAD_ONLY", "0") == "1"
            or os.environ.get("DETDIST_V2_CLS_HEAD_ONLY", "0") == "1"
            or float(os.environ.get("DETDIST_V2_LAMBDA", "3.0")) <= 0.0
        ):
            fitness = float(metrics.get("metrics/mAP50-95(B)", 0.0))
        else:
            fitness = float(metrics.get("metrics/mAP50-95(B)", 0.0)) - 2.0 * float(metrics.get("val/dist_loss", 0.0))
        if self.best_fitness is None or self.best_fitness < fitness:
            self.best_fitness = fitness
        return metrics, fitness

    def get_model(self, cfg=None, weights=None, verbose=True):  # noqa: D102
        model = DistV2Model(
            cfg,
            ch=self.data.get("channels", 3),
            nc=self.data["nc"],
            verbose=verbose and RANK == -1,
        )
        model = self.set_model_names_for_load(model)
        if self.depth_weights or self.det_weights:
            self._warm_start(model)
        elif weights:
            model.load(weights)
        return model

    def _model_train(self):
        super()._model_train()
        cls_head_only = os.environ.get("DETDIST_V2_CLS_HEAD_ONLY", "0") == "1"
        det_head_only = os.environ.get("DETDIST_V2_DET_HEAD_ONLY", "0") == "1"
        bb_scale = float(os.environ.get("DETDIST_V2_BACKBONE_LR_SCALE", "1.0"))
        freeze_bn = os.environ.get("DETDIST_V2_FREEZE_BN", "0") == "1"
        if cls_head_only or det_head_only:
            tgt = unwrap_model(self.model)
            head_prefix = f"model.{len(tgt.model) - 1}."
            for n, m in tgt.named_modules():
                if not isinstance(m, torch.nn.BatchNorm2d):
                    continue
                if cls_head_only:
                    keep = n.startswith(head_prefix) and ((".cv3." in n) or (".one2one_cv3." in n))
                else:
                    keep = n.startswith(head_prefix) and (".dist." not in n)
                if not keep:
                    m.eval()
        elif freeze_bn or bb_scale <= 0.0:
            for n, m in unwrap_model(self.model).named_modules():
                if isinstance(m, torch.nn.BatchNorm2d) and ".dist." not in n:
                    m.eval()

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        cls_head_only = os.environ.get("DETDIST_V2_CLS_HEAD_ONLY", "0") == "1"
        det_head_only = os.environ.get("DETDIST_V2_DET_HEAD_ONLY", "0") == "1"
        if cls_head_only or det_head_only:
            target = unwrap_model(model)
            head_idx = len(target.model) - 1
            head_prefix = f"model.{head_idx}."

            def _is_trainable(name: str) -> bool:
                if cls_head_only:
                    return name.startswith(head_prefix) and ((".cv3." in name) or (".one2one_cv3." in name))
                return name.startswith(head_prefix) and (".dist." not in name)

            trainable_names = []
            for k, p in target.named_parameters():
                keep = _is_trainable(k)
                p.requires_grad = keep
                if keep:
                    trainable_names.append(k)
            frozen_bn = [
                m for n, m in target.named_modules() if isinstance(m, torch.nn.BatchNorm2d) and not _is_trainable(n)
            ]
            for m in frozen_bn:
                m.eval()

            bn = tuple(v for k, v in torch.nn.__dict__.items() if "Norm" in k)
            optimizers = {"Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSprop", "SGD"}
            name = {x.lower(): x for x in optimizers}.get(str(name).lower(), "SGD")
            w_g, bn_g, b_g = [], [], []
            for module_name, module in target.named_modules():
                for param_name, param in module.named_parameters(recurse=False):
                    if not param.requires_grad:
                        continue
                    fullname = f"{module_name}.{param_name}" if module_name else param_name
                    if "bias" in fullname:
                        b_g.append(param)
                    elif isinstance(module, bn) or "logit_scale" in fullname:
                        bn_g.append(param)
                    else:
                        w_g.append(param)
            groups = []
            if w_g:
                groups.append({"params": w_g, "lr": lr, "weight_decay": decay, "param_group": "weight"})
            if bn_g:
                groups.append({"params": bn_g, "lr": lr, "weight_decay": 0.0, "param_group": "bn"})
            if b_g:
                groups.append({"params": b_g, "lr": lr, "weight_decay": 0.0, "param_group": "bias"})
            if not groups:
                raise RuntimeError("DistV2Trainer DET_HEAD_ONLY found no trainable parameters")
            if name in {"Adam", "Adamax", "AdamW", "NAdam", "RAdam"}:
                optim_cls = getattr(torch.optim, name)
                fused = {"fused": True} if name in {"Adam", "AdamW"} and next(target.parameters()).is_cuda else {}
                optimizer = optim_cls(params=groups, lr=lr, betas=(momentum, 0.999), weight_decay=0.0, **fused)
            elif name == "RMSprop":
                optimizer = torch.optim.RMSprop(params=groups, lr=lr, momentum=momentum)
            else:
                optimizer = torch.optim.SGD(params=groups, lr=lr, momentum=momentum, nesterov=True)
            LOGGER.info(
                f"[detdist_v2] DET_HEAD_ONLY optimizer={type(optimizer).__name__} lr={lr} "
                f"trainable={len(trainable_names)} frozen_bn={len(frozen_bn)} "
                f"groups=(w:{len(w_g)}, bn:{len(bn_g)}, b:{len(b_g)})"
            )
            return optimizer
        bb_scale = float(os.environ.get("DETDIST_V2_BACKBONE_LR_SCALE", "1.0"))
        if os.environ.get("DETDIST_V2_DIST_ONLY_FT", "0") == "1":
            bb_scale = 0.0
        if bb_scale >= 1.0:
            return super().build_optimizer(
                model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations
            )

        target = unwrap_model(model)
        if bb_scale <= 0.0:
            for k, p in target.named_parameters():
                if ".dist." not in k:
                    p.requires_grad = False

        bn = tuple(v for k, v in torch.nn.__dict__.items() if "Norm" in k)
        optimizers = {"Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSprop", "SGD"}
        name = {x.lower(): x for x in optimizers}.get(str(name).lower(), "SGD")

        dist_w, dist_bn, dist_b = [], [], []
        bb_w, bb_bn, bb_b = [], [], []
        for module_name, module in target.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                if not param.requires_grad:
                    continue
                fullname = f"{module_name}.{param_name}" if module_name else param_name
                is_dist = ".dist." in fullname
                if "bias" in fullname:
                    (dist_b if is_dist else bb_b).append(param)
                elif isinstance(module, bn) or "logit_scale" in fullname:
                    (dist_bn if is_dist else bb_bn).append(param)
                else:
                    (dist_w if is_dist else bb_w).append(param)

        groups = []
        if dist_w:
            groups.append({"params": dist_w, "lr": lr, "weight_decay": decay, "param_group": "weight"})
        if dist_bn:
            groups.append({"params": dist_bn, "lr": lr, "weight_decay": 0.0, "param_group": "bn"})
        if dist_b:
            groups.append({"params": dist_b, "lr": lr, "weight_decay": 0.0, "param_group": "dist_bias"})
        if bb_scale > 0.0:
            bb_lr = lr * bb_scale
            if bb_w:
                groups.append({"params": bb_w, "lr": bb_lr, "weight_decay": decay, "param_group": "bb_weight"})
            if bb_bn:
                groups.append({"params": bb_bn, "lr": bb_lr, "weight_decay": 0.0, "param_group": "bb_bn"})
            if bb_b:
                groups.append({"params": bb_b, "lr": bb_lr, "weight_decay": 0.0, "param_group": "bb_bias"})

        if not groups:
            raise RuntimeError("DistV2Trainer.build_optimizer found no trainable parameters")

        if name in {"Adam", "Adamax", "AdamW", "NAdam", "RAdam"}:
            optim_cls = getattr(torch.optim, name)
            fused = {"fused": True} if name in {"Adam", "AdamW"} and next(target.parameters()).is_cuda else {}
            optimizer = optim_cls(params=groups, lr=lr, betas=(momentum, 0.999), weight_decay=0.0, **fused)
        elif name == "RMSprop":
            optimizer = torch.optim.RMSprop(params=groups, lr=lr, momentum=momentum)
        else:
            optimizer = torch.optim.SGD(params=groups, lr=lr, momentum=momentum, nesterov=True)

        LOGGER.info(
            f"[detdist_v2] optimizer={type(optimizer).__name__} lr={lr} bb_scale={bb_scale} "
            f"dist=(w:{len(dist_w)}, bn:{len(dist_bn)}, b:{len(dist_b)}) "
            f"bb=(w:{len(bb_w)}, bn:{len(bb_bn)}, b:{len(bb_b)})"
        )
        return optimizer

    def _freeze_all_but_dist(self, model) -> None:
        """Freeze every parameter except the per-level distance towers.

        Used for distance-only fine-tunes on top of a finished joint checkpoint:
        detection (backbone/neck/heads) stays bit-identical, only the distance
        towers keep learning. BatchNorm running stats of frozen layers are kept
        frozen too, so the detection branch really is untouched.
        """
        trainable = []
        for name, p in model.named_parameters():
            keep = ".dist." in name
            p.requires_grad = keep
            if keep:
                trainable.append(name)
        frozen_bn = [
            m for name, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d) and ".dist." not in name
        ]
        for m in frozen_bn:
            m.eval()
        # ultralytics calls model.train() every epoch, which would flip the
        # frozen BN layers back to training mode and let their running stats
        # drift; re-freeze them after every train() call so the detection
        # branch stays bit-identical to the warm-start checkpoint.
        orig_train = model.train

        def _train_frozen_bn(mode: bool = True):
            res = orig_train(mode)
            if mode:
                for m in frozen_bn:
                    m.eval()
            return res

        model.train = _train_frozen_bn
        LOGGER.info(
            f"[detdist_v2] distance-only fine-tune: {len(trainable)} trainable tensors, "
            f"{len(frozen_bn)} frozen BN layers"
        )
