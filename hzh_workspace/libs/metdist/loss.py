"""metdist loss: detection losses + box/interior-level log-depth & ranking losses."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from metdist.head import LOG_MAX, LOG_MIN
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss

OWN_RX = re.compile(r"^(?:[mn]_)?(video\d+(_\d+min)?_frame_\d+|camera\d+-\d+_frame_\d+)$")


class DistDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss + one distance term over all positive anchors of the one-to-many head."""

    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.dist_lambda = float(os.environ.get("DETDIST_LAMBDA", os.environ.get("DIST_LAMBDA", "0.5")))
        self.dist_delta = float(os.environ.get("DETDIST_HUBER_DELTA", os.environ.get("DIST_HUBER_DELTA", "0.1")))
        self._stat_calls = 0
        self._stat_valid = 0.0
        self._stat_all = 0.0

    def _pad_field(self, batch: dict[str, Any], key: str, default: float, bs: int, nmax: int) -> torch.Tensor:
        out = torch.full((bs, nmax), float(default), device=self.device, dtype=torch.float32)
        if nmax == 0 or key not in batch:
            return out
        d = batch[key].to(self.device, dtype=torch.float32).view(-1)
        bidx = batch["batch_idx"].to(self.device).long().view(-1)
        if d.numel() != bidx.numel():
            raise RuntimeError(f"{key}/batch_idx mismatch: {d.numel()} vs {bidx.numel()}")
        counts = torch.bincount(bidx, minlength=bs)
        offsets = torch.zeros(bs + 1, dtype=torch.long, device=self.device)
        offsets[1:] = counts.cumsum(0)
        within = torch.arange(d.numel(), device=self.device) - offsets[bidx]
        out[bidx, within] = d
        return out

    def _pad_dist(self, batch: dict[str, Any], bs: int, nmax: int) -> torch.Tensor:
        return self._pad_field(batch, "dist", -1.0, bs, nmax)

    def _pad_dist_w(self, batch: dict[str, Any], bs: int, nmax: int) -> torch.Tensor:
        return self._pad_field(batch, "dist_w", 1.0, bs, nmax)

    def _dist_loss(self, preds, batch, fg_mask, target_gt_idx) -> torch.Tensor:
        if "dist" not in preds:
            return preds["boxes"].sum() * 0.0
        nmax = target_gt_idx.shape[1]
        if nmax == 0:
            return preds["dist"].sum() * 0.0
        padded = self._pad_dist(batch, preds["dist"].shape[0], nmax)
        tgt = padded.gather(1, target_gt_idx.long().clamp(min=0))
        valid = fg_mask.bool() & (tgt >= 0)
        n = valid.sum()
        if int(n) == 0:
            return preds["dist"].sum() * 0.0
        pred = torch.sigmoid(preds["dist"][:, 0, :])
        return F.huber_loss(pred[valid], tgt[valid], delta=self.dist_delta, reduction="sum") / n.clamp(min=1)

    def loss_raw(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]):
        _, loss, items = self.get_assigned_targets_and_loss(preds, batch)
        return loss, items

    def loss_with_dist(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]):
        (fg_mask, target_gt_idx, _tb, _ap, _st), loss, items = self.get_assigned_targets_and_loss(preds, batch)
        dist_term = self.dist_lambda * self._dist_loss(preds, batch, fg_mask, target_gt_idx)
        loss = torch.cat([loss, dist_term.view(1)])
        items = {**items, "dist_loss": dist_term.detach()}
        return loss, items

    def __call__(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]):
        preds = self.parse_output(preds)
        loss, items = self.loss_with_dist(preds, batch)
        return loss * preds["boxes"].shape[0], items


class DistE2ELoss(E2ELoss):
    """E2ELoss with the distance term carried by the one-to-many branch."""

    def __init__(self, model: torch.nn.Module):
        super().__init__(model, loss_fn=DistDetectionLoss)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]):
        preds = self.one2many.parse_output(preds)
        one2many, one2one = preds["one2many"], preds["one2one"]
        loss_m4, items_m = self.one2many.loss_with_dist(one2many, batch)
        loss_o3, items_o = self.one2one.loss_raw(one2one, batch)
        total = torch.zeros_like(loss_m4)
        total[:3] = loss_m4[:3] * self.o2m + loss_o3 * self.o2o
        total[3] = loss_m4[3]
        bs = one2many["boxes"].shape[0]
        items = {**items_o, "dist_loss": items_m["dist_loss"]}
        return total * bs, items


class DistV2DetectionLoss(DistDetectionLoss):
    """Log-space asymmetric Huber + interior/box-normalized supervision + variance & rank losses."""

    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.dist_lambda = float(os.environ.get("DETDIST_V2_LAMBDA", "3.0"))
        self.dist_delta = float(os.environ.get("DETDIST_V2_HUBER_DELTA", "0.2"))
        self.dist_tau = float(os.environ.get("DETDIST_V2_TAU", "0.5"))
        self.dist_near_weight = float(os.environ.get("DETDIST_V2_NEAR_WEIGHT", "1.0"))
        self.dist_near_max = float(os.environ.get("DETDIST_V2_NEAR_MAX", "5.0"))
        self.dist_far_w = tuple(float(x) for x in os.environ.get("DETDIST_V2_FAR_W", "1,1,1").split(","))
        self.dist_rank = float(os.environ.get("DETDIST_V2_RANK", "0"))
        self.dist_metric_w = float(os.environ.get("DETDIST_V2_METRIC_W", "0"))
        self.dist_metric_delta = float(os.environ.get("DETDIST_V2_METRIC_DELTA", "0.3"))
        self.dist_metric_over = float(os.environ.get("DETDIST_V2_METRIC_OVER", "2.0"))
        self.dist_metric_under = float(os.environ.get("DETDIST_V2_METRIC_UNDER", "0.5"))
        self.metric_own = os.environ.get("DETDIST_V2_METRIC_OWN", "0") == "1"
        self.person_only = os.environ.get("DETDIST_V2_PERSON_ONLY", "0") == "1"
        self.box_norm = os.environ.get("DETDIST_V2_BOX_NORM", "0") == "1"
        self.interior_sup = os.environ.get("DETDIST_V2_INTERIOR_SUP", "0") == "1"
        self.dist_var_w = float(os.environ.get("DETDIST_V2_VAR_W", "0.0"))
        self.fp_neg_weight = float(os.environ.get("DETDIST_V2_FP_NEG_WEIGHT", "1.0"))
        self.fp_hard_weight = float(os.environ.get("DETDIST_V2_FP_HARD_WEIGHT", "0.0"))
        self.fp_hard_gamma = float(os.environ.get("DETDIST_V2_FP_HARD_GAMMA", "2.0"))
        self.fp_person_bg_mult = float(os.environ.get("DETDIST_V2_FP_PERSON_BG_MULT", "1.0"))

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any], **assign_kwargs):
        if self.fp_neg_weight == 1.0 and self.fp_hard_weight <= 0.0 and self.fp_person_bg_mult == 1.0:
            return super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)

        from ultralytics.utils.tal import make_anchors

        loss = torch.zeros(3, device=self.device)
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
            **assign_kwargs,
        )

        target_scores_sum = target_scores.sum().clamp_(min=1)

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce_loss = bce_loss * self.class_weights

        # exp9 GT-masked hard-negative BCE weighting (pure background outside all GT boxes)
        if gt_bboxes.shape[1] > 0:
            anchor_xy = (anchor_points * stride_tensor).view(1, -1, 1, 2)
            gt_xyxy = gt_bboxes.unsqueeze(1)
            in_box = (
                (anchor_xy[..., 0] >= gt_xyxy[..., 0])
                & (anchor_xy[..., 0] <= gt_xyxy[..., 2])
                & (anchor_xy[..., 1] >= gt_xyxy[..., 1])
                & (anchor_xy[..., 1] <= gt_xyxy[..., 3])
                & mask_gt.bool().squeeze(-1).unsqueeze(1)
            )
            in_any_gt = in_box.any(dim=2, keepdim=True)
        else:
            in_any_gt = torch.zeros((batch_size, pred_scores.shape[1], 1), dtype=torch.bool, device=self.device)
        pure_bg_mask = target_scores.eq(0) & (~in_any_gt)
        pred_prob = pred_scores.detach().sigmoid()
        neg_w = self.fp_neg_weight + self.fp_hard_weight * pred_prob.pow(self.fp_hard_gamma)
        if self.fp_person_bg_mult != 1.0:
            neg_w = neg_w.clone()
            neg_w[..., 0] = neg_w[..., 0] * self.fp_person_bg_mult
        cls_weight = torch.where(pure_bg_mask, neg_w.to(dtype), torch.ones_like(bce_loss))
        bce_loss = bce_loss * cls_weight
        loss[1] = bce_loss.sum() / target_scores_sum

        loss[0], loss[2] = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )

    def _masked_padded(self, batch: dict[str, Any], bs: int, nmax: int) -> tuple[torch.Tensor, torch.Tensor]:
        if getattr(self, "person_only", False) and "cls" in batch:
            cls_flat = batch["cls"].to(self.device).view(-1).long()
            d_flat = batch["dist"].to(self.device, dtype=torch.float32).view(-1)
            dw_flat = (
                batch["dist_w"].to(self.device, dtype=torch.float32).view(-1)
                if "dist_w" in batch
                else torch.where(d_flat >= 0, 1.0, 0.0)
            )
            b_clean = dict(batch)
            b_clean["dist"] = torch.where(cls_flat == 0, d_flat, torch.full_like(d_flat, -1.0))
            b_clean["dist_w"] = torch.where(cls_flat == 0, dw_flat, torch.zeros_like(dw_flat))
            padded = self._pad_dist(b_clean, bs, nmax)
            padded_w = self._pad_dist_w(b_clean, bs, nmax)
        else:
            padded = self._pad_dist(batch, bs, nmax)
            padded_w = self._pad_dist_w(batch, bs, nmax)
        if self.metric_own and "im_file" in batch:
            own = torch.tensor([bool(OWN_RX.match(Path(f).stem)) for f in batch["im_file"]], device=padded.device)[
                :, None
            ]
            padded = torch.where(own, padded, torch.full_like(padded, -1.0))
            padded_w = torch.where(own, padded_w, torch.zeros_like(padded_w))
        return padded, padded_w

    def _compute_dist_and_boxes(
        self, preds, batch, fg_mask, target_gt_idx, anchor_points=None, stride_tensor=None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        zero = preds["dist"].sum() * 0.0 if "dist" in preds else preds["boxes"].sum() * 0.0
        if "dist" not in preds:
            return zero, None, None, None
        bs = preds["dist"].shape[0]
        if "batch_idx" not in batch or batch["batch_idx"].numel() == 0:
            return zero, None, None, None
        nmax = int(torch.bincount(batch["batch_idx"].to(self.device).long().view(-1), minlength=bs).max())
        if nmax == 0:
            return zero, None, None, None

        padded, padded_w = self._masked_padded(batch, bs, nmax)
        valid_gt = (padded >= 0) & (padded_w > 0)
        if not valid_gt.any():
            return zero, None, None, None

        pred_raw = preds["dist"][:, 0, :]
        pred = pred_raw.clamp(LOG_MIN, LOG_MAX)

        if not self.interior_sup or anchor_points is None or stride_tensor is None:
            tgt = padded.gather(1, target_gt_idx.long().clamp(min=0))
            cw = padded_w.gather(1, target_gt_idx.long().clamp(min=0))
            valid = fg_mask.bool() & (tgt >= 0) & (cw > 0)
            n = valid.sum()
            if int(n) == 0:
                return zero, None, None, None
            tgt_log = torch.log(tgt.clamp(min=1e-3) * 15.0)
            p, t, cwa = pred[valid], tgt_log[valid], cw[valid]
            base = F.huber_loss(p, t, delta=self.dist_delta, reduction="none")
            w = cwa.clone()
            tm = tgt[valid] * 15.0
            if self.dist_tau != 0.5 or self.dist_near_weight != 1.0:
                near = tm < self.dist_near_max
                if self.dist_tau != 0.5:
                    wa = torch.where(p - t > 0, (1.0 - self.dist_tau) * 2.0, self.dist_tau * 2.0)
                    w = torch.where(near, w * wa, w)
                if self.dist_near_weight != 1.0:
                    w = torch.where(near, w * self.dist_near_weight, w)
            if self.dist_far_w != (1.0, 1.0, 1.0):
                bw = torch.where(
                    tm < 5.0, self.dist_far_w[0], torch.where(tm < 10.0, self.dist_far_w[1], self.dist_far_w[2])
                )
                w = w * bw
            log_term = (base * w).sum() / cwa.sum().clamp(min=1e-6)
            if self.dist_metric_w <= 0:
                return log_term, None, None, None
            near_m = tm < self.dist_near_max
            if not near_m.any():
                return log_term, None, None, None
            pred_m = torch.exp(p[near_m])
            tgt_m = tm[near_m]
            err = pred_m - tgt_m
            mw = torch.where(err > 0, self.dist_metric_over, self.dist_metric_under) * cwa[near_m]
            mb = F.huber_loss(pred_m, tgt_m, delta=self.dist_metric_delta, reduction="none")
            metric_term = (mb * mw).sum() / cwa[near_m].sum().clamp(min=1e-6)
            return log_term + self.dist_metric_w * metric_term, None, None, None

        # Interior + scale-matched supervision aligned with inference hyb decoding
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=torch.float32) * self.stride[0]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), bs, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_bboxes = targets[..., 1:5]  # (bs, nmax, 4) pixel xyxy

        x1, y1, x2, y2 = gt_bboxes[..., 0], gt_bboxes[..., 1], gt_bboxes[..., 2], gt_bboxes[..., 3]
        bw = (x2 - x1).clamp(min=0.0)
        bh = (y2 - y1).clamp(min=0.0)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        valid_gt = valid_gt & (bw > 1.0) & (bh > 1.0)
        if not valid_gt.any():
            return zero, None, None, None

        anc_xy = anchor_points * stride_tensor  # (A, 2)
        anc_st = stride_tensor[:, 0]  # (A,)
        st_b = anc_st[None, :, None]
        bh_b = bh[:, None, :]

        # Overlapping scale bands so P4 sees 6-10m boxes (bh 45..80) and cross-boundary consistency holds
        w_p3 = torch.where(bh_b < 80.0, 1.0, torch.where(bh_b < 120.0, 0.65, 0.0))
        w_p4 = torch.where(
            (bh_b >= 80.0) & (bh_b < 150.0),
            1.0,
            torch.where(((bh_b >= 45.0) & (bh_b < 80.0)) | ((bh_b >= 150.0) & (bh_b < 210.0)), 0.75, 0.0),
        )
        w_p5 = torch.where(bh_b >= 150.0, 1.0, torch.where(bh_b >= 110.0, 0.65, 0.0))
        w_lvl_all = torch.where(st_b == 8.0, w_p3, torch.where(st_b == 16.0, w_p4, w_p5))

        in_geom = (
            valid_gt[:, None, :]
            & (anc_xy[None, :, 0:1] >= x1[:, None, :])
            & (anc_xy[None, :, 0:1] <= x2[:, None, :])
            & (anc_xy[None, :, 1:2] >= y1[:, None, :])
            & (anc_xy[None, :, 1:2] <= y2[:, None, :])
        )
        in_box = in_geom & (w_lvl_all > 0.0)
        gt_idx_grid = torch.arange(nmax, device=self.device)[None, None, :]
        tal_match = (
            fg_mask[:, :, None].bool() & (target_gt_idx[:, :, None].long() == gt_idx_grid) & valid_gt[:, None, :]
        )
        no_interior = valid_gt & (in_box.sum(dim=1) == 0)
        sup_mask = in_box | (no_interior[:, None, :] & tal_match)

        area = torch.where(sup_mask, (bw * bh).clamp(min=1.0)[:, None, :], 1e12)
        best_g = area.argmin(dim=2)
        has_sup = sup_mask.any(dim=2)
        if not has_sup.any():
            return zero, None, None, None

        w_lvl_chosen = w_lvl_all.gather(2, best_g[:, :, None]).squeeze(2)
        w_lvl_chosen = torch.where((w_lvl_chosen <= 0.0) & has_sup, 0.5, w_lvl_chosen)

        cx_a = cx.gather(1, best_g)
        cy_a = cy.gather(1, best_g)
        bw_a = bw.gather(1, best_g)
        bh_a = bh.gather(1, best_g)
        in_core = ((anc_xy[None, :, 0] - cx_a).abs() <= 0.30 * bw_a) & (
            (anc_xy[None, :, 1] - cy_a).abs() <= 0.30 * bh_a
        )
        w_spatial = torch.where(in_core, 1.0, 0.35) * w_lvl_chosen
        w_sp = torch.where(has_sup, w_spatial, 0.0).reshape(-1)

        A = pred.shape[1]
        b_offs = (torch.arange(bs, device=self.device)[:, None] * nmax).expand(bs, A)
        flat_g = (b_offs + best_g).reshape(-1)
        box_sp_sum = torch.zeros(bs * nmax, device=self.device).scatter_add_(0, flat_g, w_sp)

        if self.box_norm:
            w_sp_norm = w_sp / box_sp_sum[flat_g].clamp(min=1e-6)
        else:
            w_sp_norm = w_sp

        pred_flat = pred.reshape(-1)
        tgt_anc = padded.gather(1, best_g).reshape(-1)
        tgt_log_anc = torch.log(tgt_anc.clamp(min=1e-3) * 15.0)
        huber_anc = F.huber_loss(pred_flat, tgt_log_anc, delta=self.dist_delta, reduction="none")

        tm_anc = tgt_anc * 15.0
        asym_near = torch.ones_like(pred_flat)
        if self.dist_tau != 0.5 or self.dist_near_weight != 1.0:
            near_a = tm_anc < self.dist_near_max
            if self.dist_tau != 0.5:
                wa = torch.where(pred_flat - tgt_log_anc > 0, (1.0 - self.dist_tau) * 2.0, self.dist_tau * 2.0)
                asym_near = torch.where(near_a, wa, asym_near)
            if self.dist_near_weight != 1.0:
                asym_near = torch.where(near_a, asym_near * self.dist_near_weight, asym_near)

        has_box_anc = box_sp_sum > 0
        valid_box_flat = valid_gt.view(-1) & has_box_anc
        tgt_box = padded.view(-1)
        cw_box = padded_w.view(-1)
        tm_box = tgt_box * 15.0

        box_log_err = torch.zeros(bs * nmax, device=self.device).scatter_add_(
            0, flat_g, w_sp_norm * asym_near * huber_anc
        )
        if self.box_norm:
            w_box = torch.where(valid_box_flat, cw_box, 0.0)
            if self.dist_far_w != (1.0, 1.0, 1.0):
                fbw = torch.where(
                    tm_box < 5.0, self.dist_far_w[0], torch.where(tm_box < 10.0, self.dist_far_w[1], self.dist_far_w[2])
                )
                w_loss = w_box * fbw
            else:
                w_loss = w_box
            log_term = (box_log_err * w_loss).sum() / w_box.sum().clamp(min=1e-6)
        else:
            cw_anc = padded_w.gather(1, best_g).reshape(-1)
            fbw_a = torch.where(
                tm_anc < 5.0, self.dist_far_w[0], torch.where(tm_anc < 10.0, self.dist_far_w[1], self.dist_far_w[2])
            )
            w_anc = w_sp * cw_anc
            log_term = (huber_anc * asym_near * fbw_a * w_anc).sum() / w_anc.sum().clamp(min=1e-6)

        w_mean_norm = w_sp / box_sp_sum[flat_g].clamp(min=1e-6)
        mu_box = torch.zeros(bs * nmax, device=self.device).scatter_add_(0, flat_g, w_mean_norm * pred_flat)
        w_conf = torch.where(valid_box_flat, cw_box, 0.0)

        var_term = zero
        if self.dist_var_w > 0.0:
            mu_anc = mu_box[flat_g]
            var_box = torch.zeros(bs * nmax, device=self.device).scatter_add_(
                0, flat_g, w_mean_norm * (pred_flat - mu_anc) ** 2
            )
            var_term = self.dist_var_w * (var_box * w_conf).sum() / w_conf.sum().clamp(min=1e-6)

        metric_term = zero
        if self.dist_metric_w > 0.0:
            near_b = valid_box_flat & (tm_box < self.dist_near_max)
            if near_b.any():
                pred_m = torch.exp(mu_box[near_b])
                tgt_m = tm_box[near_b]
                err = pred_m - tgt_m
                mw = torch.where(err > 0, self.dist_metric_over, self.dist_metric_under) * cw_box[near_b]
                mb = F.huber_loss(pred_m, tgt_m, delta=self.dist_metric_delta, reduction="none")
                metric_term = self.dist_metric_w * (mb * mw).sum() / cw_box[near_b].sum().clamp(min=1e-6)

        return (
            log_term + var_term + metric_term,
            mu_box.view(bs, nmax),
            valid_box_flat.view(bs, nmax),
            padded_w,
        )

    def _rank_loss(self, preds, batch, fg_mask, target_gt_idx, pred_gt=None, valid_gt=None, padded_w=None):
        bs = preds["dist"].shape[0]
        if self.dist_rank <= 0 or "batch_idx" not in batch:
            return preds["dist"].sum() * 0.0
        counts = torch.bincount(batch["batch_idx"].long(), minlength=bs)
        ngt = int(counts.max()) if counts.numel() else 0
        if ngt < 2:
            return preds["dist"].sum() * 0.0
        dev = preds["dist"].device
        padded, cw = self._masked_padded(batch, bs, ngt)
        if pred_gt is None or valid_gt is None:
            pred = preds["dist"][:, 0, :].clamp(LOG_MIN, LOG_MAX)
            flat = (torch.arange(bs, device=dev)[:, None] * ngt + target_gt_idx.long().clamp(min=0)).reshape(-1)
            w = fg_mask.bool().float().reshape(-1)
            sums = torch.zeros(bs * ngt, device=dev).scatter_add_(0, flat, pred.reshape(-1) * w)
            cnts = torch.zeros(bs * ngt, device=dev).scatter_add_(0, flat, w)
            pred_gt = (sums / cnts.clamp(min=1)).view(bs, ngt)
            valid_gt = (cnts.view(bs, ngt) > 0) & (padded >= 0) & (cw > 0)
        else:
            cw = padded_w if padded_w is not None else cw

        tl = torch.log(padded.clamp(min=1e-3) * 15.0)
        dt = tl[:, :, None] - tl[:, None, :]
        dp = pred_gt[:, :, None] - pred_gt[:, None, :]
        pair = valid_gt[:, :, None] & valid_gt[:, None, :] & (dt > math.log(1.35))
        if not pair.any():
            return preds["dist"].sum() * 0.0
        pw = torch.minimum(cw[:, :, None], cw[:, None, :])[pair]
        return (torch.relu(0.1 - dp)[pair] * pw).sum() / pw.sum().clamp(min=1e-6)

    def loss_with_dist(self, preds, batch):
        (fg_mask, target_gt_idx, _tb, ap, st), loss, items = self.get_assigned_targets_and_loss(preds, batch)
        if self.dist_lambda <= 0.0 and self.dist_rank <= 0.0:
            zero = preds["boxes"].sum() * 0.0
            loss = torch.cat([loss, zero.view(1), zero.view(1)])
            items = {**items, "dist_loss": zero.detach(), "rank_loss": zero.detach()}
            return loss, items
        dist_val, mu_gt, valid_gt, padded_w = self._compute_dist_and_boxes(preds, batch, fg_mask, target_gt_idx, ap, st)
        dist_term = self.dist_lambda * dist_val
        rank_term = self.dist_rank * self._rank_loss(preds, batch, fg_mask, target_gt_idx, mu_gt, valid_gt, padded_w)
        loss = torch.cat([loss, dist_term.view(1), rank_term.view(1)])
        items = {**items, "dist_loss": dist_term.detach(), "rank_loss": rank_term.detach()}
        return loss, items


class DistV2E2ELoss(DistE2ELoss):
    """E2ELoss wrapper: distance + order terms carried by one-to-many, weight-stable."""

    def __init__(self, model: torch.nn.Module):
        E2ELoss.__init__(self, model, loss_fn=DistV2DetectionLoss)

    def __call__(self, preds, batch):
        preds = self.one2many.parse_output(preds)
        one2many, one2one = preds["one2many"], preds["one2one"]
        loss_m5, items_m = self.one2many.loss_with_dist(one2many, batch)
        loss_o3, items_o = self.one2one.loss_raw(one2one, batch)
        total = torch.zeros_like(loss_m5)
        total[:3] = loss_m5[:3] * self.o2m + loss_o3 * self.o2o
        total[3] = loss_m5[3]
        total[4] = loss_m5[4]
        bs = one2many["boxes"].shape[0]
        items = {**items_o, "dist_loss": items_m["dist_loss"], "rank_loss": items_m["rank_loss"]}
        return total * bs, items
