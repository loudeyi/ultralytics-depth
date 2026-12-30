#!/home/kang/miniforge3/envs/yolo/bin/python
"""Full-frame 3-model comparison video & drift/flicker/false-positive benchmark
for surround-view fisheye .h265 streams (v3.1.2 vs v3.1.4 vs DA3M latest).
"""

import argparse
import csv
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = "/home/kang/workspace/projects/yolo-depth/ultralytics-depth"
sys.path[:0] = [REPO + "/hzh_workspace/libs", REPO]

CANVAS = 640
NAMES = {0: "person", 1: "bag"}
EVAL_CONFS = [0.25, 0.45, 0.55]

MODELS_SPEC = [
    ("v3.1.2", REPO + "/hzh_workspace/runs/metdist_joint_metric_ft/weights/best.pt"),
    ("v3.1.4", REPO + "/hzh_workspace/runs/metdist_clean_p2sp/weights/best.pt"),
    ("da3m_bal", REPO + "/hzh_workspace/runs/metdist_da3m_coord_bal_ft/weights/best.pt"),
]


def letterbox(im, size=CANVAS):
    h, w = im.shape[:2]
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (size - nw) // 2, (size - nh) // 2
    out = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = cv2.copyMakeBorder(out, dh, size - nh - dh, dw, size - nw - dw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, dw, dh


def class_aware_nms(boxes, scores, cls_arr, thr):
    if len(scores) == 0:
        return np.zeros((0,), dtype=np.int64)
    off = cls_arr[:, None].astype(np.float32) * 4096.0
    b_off = boxes + off
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        x1 = np.maximum(b_off[i, 0], b_off[rest, 0])
        y1 = np.maximum(b_off[i, 1], b_off[rest, 1])
        x2 = np.minimum(b_off[i, 2], b_off[rest, 2])
        y2 = np.minimum(b_off[i, 3], b_off[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        a = (b_off[i, 2] - b_off[i, 0]) * (b_off[i, 3] - b_off[i, 1])
        b = (b_off[rest, 2] - b_off[rest, 0]) * (b_off[rest, 3] - b_off[rest, 1])
        iou = inter / np.maximum(a + b - inter, 1e-9)
        order = rest[iou <= thr]
    return np.asarray(keep, dtype=np.int64)


def head_dist(dist_b, feats, bx, pct=50.0, near_pct=20.0, level_sel="hyb", hyb_tall=170.0, hyb_mid=80.0, near_max=5.0):
    per, off = [], 0
    for k, f in enumerate(feats):
        hh, ww = f.shape[2:]
        st = 8 * (2**k)
        ys, xs = np.meshgrid((np.arange(hh) + 0.5) * st, (np.arange(ww) + 0.5) * st, indexing="ij")
        v = dist_b[off : off + hh * ww][((xs >= bx[0]) & (xs <= bx[2]) & (ys >= bx[1]) & (ys <= bx[3])).ravel()]
        per.append(v[np.isfinite(v) & (v > 0)])
        off += hh * ww
    if level_sel == "hyb":
        h = bx[3] - bx[1]
        order = [2, 1, 0] if h >= hyb_tall else ([1, 0, 2] if h >= hyb_mid else [0, 1, 2])
        for k in order:
            if per[k].size:
                v = per[k]
                break
        else:
            v = np.concatenate(per)
    else:
        v = np.concatenate(per)
    if not v.size:
        return float("nan")
    if near_pct > 0 and float(np.median(v)) < near_max:
        return float(np.percentile(v, near_pct))
    return float(np.percentile(v, pct))


def iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def draw_panel(panel_bgr, cls_arr, conf_arr, xyxy_vis, dist_arr, tag, frame_idx, alert_thr=4.5):
    vis = panel_bgr.copy()
    p_cnt = 0
    b_cnt = 0
    min_d = None
    has_alert = False

    for c, cf, box, dm in zip(cls_arr, conf_arr, xyxy_vis, dist_arr):
        c = int(c)
        x1, y1, x2, y2 = [round(v) for v in box]
        if c == 0:
            p_cnt += 1
            if np.isfinite(dm) and (min_d is None or dm < min_d):
                min_d = float(dm)
            is_alert = np.isfinite(dm) and (dm < alert_thr)
            if is_alert:
                has_alert = True
                col = (0, 0, 255)
                lbl = f"person {cf:.2f} {dm:.1f}m [ALERT]"
            else:
                col = (0, 200, 0)
                lbl = f"person {cf:.2f} {dm:.1f}m" if np.isfinite(dm) else f"person {cf:.2f}"
        else:
            b_cnt += 1
            col = (0, 165, 255)
            lbl = f"bag {cf:.2f}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        ty = max(44, y1 - 4)
        cv2.putText(vis, lbl, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, lbl, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    bar_col = (0, 0, 140) if has_alert else (0, 0, 0)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), bar_col, -1)
    min_s = f"{min_d:.1f}m" if min_d is not None else "-"
    hdr = f"{tag} | f={frame_idx} | P={p_cnt} B={b_cnt} | min={min_s}"
    cv2.putText(vis, hdr, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
    return vis, p_cnt, b_cnt


def filter_frame(det_tuple, conf_th):
    c, cf, bx, dm = det_tuple
    if len(cf) == 0:
        return c, cf, bx, dm
    keep = cf >= conf_th
    return c[keep], cf[keep], bx[keep], dm[keep]


def compute_metrics(frames_by_model, conf_th, models_spec, alert_thr=4.5):
    n_frames = len(frames_by_model[models_spec[0][0]])
    filt = {tag: [filter_frame(t, conf_th) for t in frames_by_model[tag]] for tag, _ in models_spec}

    ref_tag = models_spec[0][0]
    p_has_312 = [bool(np.any(c == 0)) for c, _, _, _ in filt[ref_tag]]
    out = {}

    for tag, _ in models_spec:
        fl = filt[tag]
        p_det_frames = 0
        b_det_frames = 0
        p_boxes = 0
        b_boxes = 0
        p_flicker_boxes = 0
        b_flicker_boxes = 0
        p_alert_frames = 0
        p_alert_flicker = 0
        extra_vs_312 = 0
        missed_vs_312 = 0
        drifts = []
        djumps = []

        p_masks = [bool(np.any(c == 0)) if len(c) else False for c, _, _, _ in fl]
        b_masks = [bool(np.any(c == 1)) if len(c) else False for c, _, _, _ in fl]
        alert_masks = []
        for c, _, _, dm in fl:
            pm = c == 0
            if np.any(pm) and np.any(np.isfinite(dm[pm]) & (dm[pm] < alert_thr)):
                alert_masks.append(True)
            else:
                alert_masks.append(False)

        for i in range(n_frames):
            c, _cf, bx, dm = fl[i]
            pm = c == 0
            bm = c == 1
            np_i = int(pm.sum())
            nb_i = int(bm.sum())
            p_boxes += np_i
            b_boxes += nb_i
            if np_i > 0:
                p_det_frames += 1
            if nb_i > 0:
                b_det_frames += 1
            if alert_masks[i]:
                p_alert_frames += 1

            if (np_i > 0) and (not p_has_312[i]):
                extra_vs_312 += 1
            if (np_i == 0) and p_has_312[i]:
                missed_vs_312 += 1

            prev_p = p_masks[i - 1] if i > 0 else False
            next_p = p_masks[i + 1] if i + 1 < n_frames else False
            if np_i > 0 and (not prev_p) and (not next_p):
                p_flicker_boxes += np_i

            prev_b = b_masks[i - 1] if i > 0 else False
            next_b = b_masks[i + 1] if i + 1 < n_frames else False
            if nb_i > 0 and (not prev_b) and (not next_b):
                b_flicker_boxes += nb_i

            prev_al = alert_masks[i - 1] if i > 0 else False
            next_al = alert_masks[i + 1] if i + 1 < n_frames else False
            if alert_masks[i] and (not prev_al) and (not next_al):
                p_alert_flicker += 1

            if i > 0 and np_i > 0:
                pc, _, pbx, pdm = fl[i - 1]
                ppm = pc == 0
                if np.any(ppm):
                    cur_bx = bx[pm]
                    cur_dm = dm[pm]
                    pre_bx = pbx[ppm]
                    pre_dm = pdm[ppm]
                    used = set()
                    for k1 in range(len(cur_bx)):
                        best_j, best_u = -1, 0.30
                        for k2 in range(len(pre_bx)):
                            if k2 in used:
                                continue
                            u = iou_xyxy(cur_bx[k1], pre_bx[k2])
                            if u >= best_u:
                                best_u, best_j = u, k2
                        if best_j >= 0:
                            used.add(best_j)
                            cx1 = 0.5 * (cur_bx[k1, 0] + cur_bx[k1, 2])
                            cy1 = 0.5 * (cur_bx[k1, 1] + cur_bx[k1, 3])
                            cx2 = 0.5 * (pre_bx[best_j, 0] + pre_bx[best_j, 2])
                            cy2 = 0.5 * (pre_bx[best_j, 1] + pre_bx[best_j, 3])
                            drifts.append(float(np.hypot(cx1 - cx2, cy1 - cy2)))
                            if np.isfinite(cur_dm[k1]) and np.isfinite(pre_dm[best_j]):
                                djumps.append(float(abs(cur_dm[k1] - pre_dm[best_j])))

        out[tag] = {
            "n_frames": n_frames,
            "person_det_frames": p_det_frames,
            "person_boxes": p_boxes,
            "person_flicker_boxes": p_flicker_boxes,
            "person_flicker_rate": round(p_flicker_boxes / max(1, p_boxes), 4),
            "person_alert_frames": p_alert_frames,
            "person_alert_flicker_frames": p_alert_flicker,
            "person_matched_pairs": len(drifts),
            "person_drift_mean_px640": round(float(np.mean(drifts)), 3) if drifts else 0.0,
            "person_drift_p95_px640": round(float(np.percentile(drifts, 95)), 3) if drifts else 0.0,
            "person_dist_jump_mean_m": round(float(np.mean(djumps)), 3) if djumps else 0.0,
            "person_dist_jump_p95_m": round(float(np.percentile(djumps, 95)), 3) if djumps else 0.0,
            "extra_person_frames_vs_312": extra_vs_312,
            "missed_person_frames_vs_312": missed_vs_312,
            "bag_det_frames": b_det_frames,
            "bag_boxes": b_boxes,
            "bag_flicker_boxes": b_flicker_boxes,
        }
    return out


def rel_tag_from_path(raw_root: Path, vp: Path) -> str:
    rel = vp.relative_to(raw_root)
    parts = [p for p in rel.parts if p not in ("rk3576_video", "video")]
    stem = Path(parts[-1]).stem
    prefix = "_".join(parts[:-1])
    return f"{prefix}_{stem}" if prefix else stem


def process_video(
    vp: Path,
    raw_root: Path,
    out_root: Path,
    models: dict,
    models_spec: list,
    dev: str,
    batch_size: int,
    stride: int,
    render_conf: float,
    nms_iou: float,
    min_conf: float,
    limit_frames: int,
):
    t0 = time.time()
    rel_tag = rel_tag_from_path(raw_root, vp)
    session = vp.relative_to(raw_root).parts[0]
    out_mp4 = out_root / "videos" / f"compare_{rel_tag}.mp4"
    diff_dir = out_root / "diff_frames" / rel_tag
    stats_json = out_root / "stats" / f"{rel_tag}.json"

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {vp}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 1.0 or fps > 120.0:
        fps = 25.0
    out_fps = fps / max(1, stride)

    writer = None
    panel_w, panel_h = 640, 360
    H0 = W0 = 0
    r0 = dw0 = dh0 = 0.0

    frames_by_model = {tag: [] for tag, _ in models_spec}
    last_snap_idx = -999
    n_snaps = 0
    raw_idx = 0
    proc_idx = 0

    buf_x = []
    buf_vis = []
    buf_fidx = []

    def flush_batch():
        nonlocal n_snaps, last_snap_idx, proc_idx
        if not buf_x:
            return
        x = torch.from_numpy(np.stack(buf_x)).float().to(dev) / 255.0
        batch_dets = {}
        sx = panel_w / float(W0)
        sy = panel_h / float(H0)

        with torch.no_grad():
            for tag, _ in models_spec:
                m = models[tag]
                y, preds = m(x)
                o2m = preds.get("one2many", preds) if isinstance(preds, dict) else preds
                dist = torch.exp(o2m["dist"][:, 0, :].clamp(float(np.log(0.2)), float(np.log(15.0)))).cpu().numpy()
                det = y.float().cpu().numpy()
                feats = o2m["feats"]

                res_list = []
                for b in range(len(buf_x)):
                    d = det[b]
                    boxes = np.stack([d[0] - d[2] / 2, d[1] - d[3] / 2, d[0] + d[2] / 2, d[1] + d[3] / 2], 1)
                    scores = d[4:]
                    cls = scores.argmax(0)
                    sc = scores.max(0)
                    mask = sc >= min_conf
                    boxes, sc, cls = boxes[mask], sc[mask], cls[mask]
                    if sc.size:
                        keep = class_aware_nms(boxes, sc, cls, nms_iou)
                        boxes, sc, cls = boxes[keep], sc[keep], cls[keep]

                    dm_arr = np.empty((len(sc),), dtype=np.float32)
                    vis_bx = np.empty((len(sc), 4), dtype=np.float32)
                    for k in range(len(sc)):
                        bx = boxes[k]
                        dm_arr[k] = head_dist(
                            dist[b],
                            feats,
                            bx,
                            pct=50.0,
                            near_pct=20.0,
                            level_sel="hyb",
                            hyb_tall=170.0,
                            hyb_mid=80.0,
                            near_max=5.0,
                        )
                        x1 = np.clip((bx[0] - dw0) / r0 * sx, 0.0, panel_w)
                        y1 = np.clip((bx[1] - dh0) / r0 * sy, 0.0, panel_h)
                        x2 = np.clip((bx[2] - dw0) / r0 * sx, 0.0, panel_w)
                        y2 = np.clip((bx[3] - dh0) / r0 * sy, 0.0, panel_h)
                        vis_bx[k] = [x1, y1, x2, y2]

                    tup = (cls.astype(np.int32), sc.astype(np.float32), vis_bx, dm_arr)
                    res_list.append(tup)
                    frames_by_model[tag].append(tup)
                batch_dets[tag] = res_list

        for b in range(len(buf_vis)):
            fidx = buf_fidx[b]
            base_vis = buf_vis[b]
            panels = []
            p_counts = {}
            for tag, _ in models_spec:
                c, cf, bx, dm = filter_frame(batch_dets[tag][b], render_conf)
                pnl, pc, _ = draw_panel(base_vis, c, cf, bx, dm, tag, fidx)
                panels.append(pnl)
                p_counts[tag] = pc
            canvas = np.hstack(panels)
            writer.write(canvas)

            p0, p1, p2 = [p_counts[t] for t, _ in models_spec]
            is_diff = (p0 == 0 and (p1 > 0 or p2 > 0)) or (max(abs(p1 - p0), abs(p2 - p0)) >= 2)
            if is_diff and (fidx - last_snap_idx >= 50) and (n_snaps < 8):
                diff_dir.mkdir(parents=True, exist_ok=True)
                snap_path = diff_dir / f"frame_{fidx:05d}.jpg"
                cv2.imwrite(str(snap_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
                last_snap_idx = fidx
                n_snaps += 1

            proc_idx += 1

        buf_x.clear()
        buf_vis.clear()
        buf_fidx.clear()

    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if (raw_idx % stride) != 0:
            raw_idx += 1
            continue
        if writer is None:
            H0, W0 = fr.shape[:2]
            panel_h = round(H0 * (panel_w / float(W0)))
            if panel_h % 2 == 1:
                panel_h += 1
            writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (panel_w * 3, panel_h))
            assert writer.isOpened(), f"VideoWriter open failed: {out_mp4}"

        im_lb, r0, dw0, dh0 = letterbox(fr, CANVAS)
        buf_x.append(np.ascontiguousarray(im_lb[:, :, ::-1]).transpose(2, 0, 1))
        buf_vis.append(cv2.resize(fr, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR))
        buf_fidx.append(raw_idx)

        raw_idx += 1
        if len(buf_x) >= batch_size:
            flush_batch()
        if limit_frames > 0 and (proc_idx + len(buf_x)) >= limit_frames:
            break

    flush_batch()
    cap.release()
    if writer is not None:
        writer.release()

    by_conf = {}
    for cth in EVAL_CONFS:
        by_conf[f"{cth:.2f}"] = compute_metrics(frames_by_model, cth, models_spec)

    elapsed = time.time() - t0
    rec = {
        "video": rel_tag,
        "session": session,
        "source": str(vp),
        "out_mp4": str(out_mp4),
        "src_shape": [W0, H0],
        "fps": out_fps,
        "n_frames": proc_idx,
        "diff_snaps": n_snaps,
        "elapsed_s": round(elapsed, 2),
        "metrics_by_conf": by_conf,
    }
    stats_json.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    c45 = by_conf["0.45"]
    t0n, t1n, t2n = [t for t, _ in models_spec]
    dstr = "/".join(str(c45[t]["person_det_frames"]) for t, _ in models_spec)
    astr = "/".join(str(c45[t]["person_alert_frames"]) for t, _ in models_spec)
    print(
        f"[DONE] {rel_tag:30s} frames={proc_idx:4d} snaps={n_snaps} time={elapsed:5.1f}s | "
        f"@0.45 P_det({t0n}/{t1n}/{t2n})={dstr} alert={astr}",
        flush=True,
    )


def summarize_outputs(out_root: Path, models_spec: list):
    stat_files = sorted((out_root / "stats").glob("*.json"))
    if not stat_files:
        raise RuntimeError("No stats json files found")
    records = [json.loads(p.read_text()) for p in stat_files]

    csv_path = out_root / "summary.csv"
    fieldnames = [
        "video",
        "session",
        "conf",
        "model",
        "n_frames",
        "person_det_frames",
        "person_boxes",
        "person_flicker_boxes",
        "person_flicker_rate",
        "person_alert_frames",
        "person_alert_flicker_frames",
        "person_drift_mean_px640",
        "person_drift_p95_px640",
        "person_dist_jump_mean_m",
        "person_dist_jump_p95_m",
        "extra_person_frames_vs_312",
        "missed_person_frames_vs_312",
        "bag_det_frames",
        "bag_boxes",
        "bag_flicker_boxes",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec in records:
            for ckey, mdict in rec["metrics_by_conf"].items():
                for tag, _ in models_spec:
                    m = mdict[tag]
                    row = {"video": rec["video"], "session": rec["session"], "conf": ckey, "model": tag}
                    for k in fieldnames[4:]:
                        row[k] = m[k]
                    w.writerow(row)

    md_lines = ["# 环视模型对比评测汇总报告 (`v3.1.2` vs `v3.1.4` vs `da3m_bal`)\n"]
    tot_all_frames = sum(r["n_frames"] for r in records)
    md_lines.append(f"- 视频总数：**{len(records)}**，总帧数：**{tot_all_frames}**\n")

    for ckey in ["0.45", "0.25", "0.55"]:
        md_lines.append(f"\n## 阈值 `conf >= {ckey}` 全局汇总（全部 {len(records)} 段视频）\n")
        md_lines.append(
            "| 模型 | 检出人帧数 | 人框总数 | 闪烁人框(占比) | `<4.5m` 告警帧(单帧闪报) | 中心漂移 mean/p95 (px@640) | 距离跳变 mean/p95 (m) | 相对3.1.2多检帧 | 相对3.1.2漏检帧 | 肥料袋框数(闪烁) |"
        )
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tag, _ in models_spec:
            tot_f = sum(r["metrics_by_conf"][ckey][tag]["n_frames"] for r in records)
            pdf = sum(r["metrics_by_conf"][ckey][tag]["person_det_frames"] for r in records)
            pb = sum(r["metrics_by_conf"][ckey][tag]["person_boxes"] for r in records)
            pfb = sum(r["metrics_by_conf"][ckey][tag]["person_flicker_boxes"] for r in records)
            paf = sum(r["metrics_by_conf"][ckey][tag]["person_alert_frames"] for r in records)
            palf = sum(r["metrics_by_conf"][ckey][tag]["person_alert_flicker_frames"] for r in records)
            ex = sum(r["metrics_by_conf"][ckey][tag]["extra_person_frames_vs_312"] for r in records)
            ms = sum(r["metrics_by_conf"][ckey][tag]["missed_person_frames_vs_312"] for r in records)
            bb = sum(r["metrics_by_conf"][ckey][tag]["bag_boxes"] for r in records)
            bfb = sum(r["metrics_by_conf"][ckey][tag]["bag_flicker_boxes"] for r in records)
            pairs = sum(r["metrics_by_conf"][ckey][tag]["person_matched_pairs"] for r in records)
            w_drift = sum(
                r["metrics_by_conf"][ckey][tag]["person_drift_mean_px640"]
                * r["metrics_by_conf"][ckey][tag]["person_matched_pairs"]
                for r in records
            ) / max(1, pairs)
            p95_drift = max((r["metrics_by_conf"][ckey][tag]["person_drift_p95_px640"] for r in records), default=0.0)
            w_djump = sum(
                r["metrics_by_conf"][ckey][tag]["person_dist_jump_mean_m"]
                * r["metrics_by_conf"][ckey][tag]["person_matched_pairs"]
                for r in records
            ) / max(1, pairs)
            p95_djump = max((r["metrics_by_conf"][ckey][tag]["person_dist_jump_p95_m"] for r in records), default=0.0)
            md_lines.append(
                f"| `{tag}` | {pdf}/{tot_f} ({pdf / max(1, tot_f) * 100:.1f}%) | {pb} | {pfb} ({pfb / max(1, pb) * 100:.2f}%) | "
                f"{paf} ({palf}) | {w_drift:.2f} / {p95_drift:.2f} | {w_djump:.3f} / {p95_djump:.3f} | "
                f"{ex} | {ms} | {bb} ({bfb}) |"
            )

    md_lines.append("\n## 分视频明细 (`conf >= 0.45`)\n")
    md_lines.append(
        "| 视频 | 帧数 | 人检出帧 `312/314/da3` | 闪烁人框 `312/314/da3` | `<4.5m`告警帧 `312/314/da3` | 相对3.1.2多检帧 `314/da3` | 距离跳变mean(m) `312/314/da3` |"
    )
    md_lines.append("|---|---:|---|---|---|---|---|")
    for r in records:
        c = r["metrics_by_conf"]["0.45"]
        t0n, t1n, t2n = [t for t, _ in models_spec]
        a, b, d = c[t0n], c[t1n], c[t2n]
        vn = r["video"]
        nf = r["n_frames"]
        md_lines.append(
            f"| `{vn}` | {nf} | {a['person_det_frames']}/{b['person_det_frames']}/{d['person_det_frames']} | "
            f"{a['person_flicker_boxes']}/{b['person_flicker_boxes']}/{d['person_flicker_boxes']} | "
            f"{a['person_alert_frames']}/{b['person_alert_frames']}/{d['person_alert_frames']} | "
            f"{b['extra_person_frames_vs_312']}/{d['extra_person_frames_vs_312']} | "
            f"{a['person_dist_jump_mean_m']:.3f}/{b['person_dist_jump_mean_m']:.3f}/{d['person_dist_jump_mean_m']:.3f} |"
        )

    md_path = out_root / "summary.md"
    md_path.write_text("\n".join(md_lines) + "\n")
    print(f"Wrote {csv_path} and {md_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="/mnt/data2/hzh/surround_video_compare/raw_videos")
    ap.add_argument("--out", default="/mnt/data2/hzh/surround_video_compare/outputs")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--render-conf", type=float, default=0.45)
    ap.add_argument("--nms-iou", type=float, default=0.45)
    ap.add_argument("--min-conf", type=float, default=0.25)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit-frames", type=int, default=0)
    ap.add_argument("--limit-videos", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--models", default="", help="comma-separated tag=path (3 models)")
    ap.add_argument("--video-match", default="", help="comma-separated substrings to filter rel_tag")
    args = ap.parse_args()

    out_root = Path(args.out)
    for sub in ("videos", "diff_frames", "stats"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    models_spec = MODELS_SPEC
    if args.models:
        models_spec = []
        for item in args.models.split(","):
            t, wp = item.split("=", 1)
            models_spec.append((t.strip(), wp.strip()))
    if args.summarize_only:
        summarize_outputs(out_root, models_spec)
        return

    raw_root = Path(args.raw_root)
    videos = sorted(Path(p) for p in glob.glob(str(raw_root / "**" / "*.h265"), recursive=True))
    if args.video_match:
        keys = [k.strip() for k in args.video_match.split(",") if k.strip()]
        videos = [v for v in videos if any(k in rel_tag_from_path(raw_root, v) for k in keys)]
    if args.limit_videos > 0:
        videos = videos[: args.limit_videos]
    my_videos = [v for i, v in enumerate(videos) if (i % args.num_shards) == args.shard_idx]
    print(f"Shard {args.shard_idx}/{args.num_shards}: {len(my_videos)}/{len(videos)} videos on {args.device}")

    models = {}
    for tag, wpath in models_spec:
        ck = torch.load(wpath, map_location="cpu", weights_only=False)
        models[tag] = (ck.get("ema") or ck["model"]).float().to(args.device).eval()

    for vp in my_videos:
        process_video(
            vp,
            raw_root,
            out_root,
            models,
            models_spec,
            args.device,
            args.batch,
            args.stride,
            args.render_conf,
            args.nms_iou,
            args.min_conf,
            args.limit_frames,
        )

    if args.num_shards == 1:
        summarize_outputs(out_root, models_spec)


if __name__ == "__main__":
    main()
