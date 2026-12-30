# metdist — 检测 + 米制距离回归（正式流程）

原 `detdist` / `detdist_v2` 系列实验收编后的正式名。自包含包 `libs/metdist`
（合并 v1 数据/损失基类 + v2 深距离塔），旧 checkpoint 的 `detdist_v2.*` pickle
路径通过包内别名自动兼容。`detdepth`（稠密深度路线）独立保留，互不影响。

## 模型与输出
- YOLO26n + 每级 Conv3x3(ch,32)+Conv3x3(32,1) 距离塔（+130k 参数，总 2.63M）
- 头输出 log 深度；导出图内 `exp(clamp(logit, log0.2, log15))` → 12 输出，
  dist_p3/p4/p5 直接是米；板端聚合：框内 anchor 中位数，<5 m 取 20 分位
- 推理预算：3588 int8 NPU ~40.7 ms / 端到端 ~43.6 ms（实测）

## 当前权重谱系（2026-11-19）
- `runs/metdist_det/weights/best.pt` — 步1 检测-only：YOLO26n 检测头（coco 预训练
  `yolo26n.pt` 热启动），距离塔随机初始化不学（`det_only`）。120 epoch / 0.42 h，
  GPU1，数据 `datasets/PF_view_11.18_fast`（1280 长边 JPEG 镜像，mosaic 关）。
  new-val: mAP50 0.9912 / mAP50-95 0.7921 / R 0.981，FP person 88，
  检测分桶 person h20-30 91.8% / h30-50 96.1% / h50+ 98.7%
- `runs/metdist_joint-2/weights/best.pt` — 步2 联合距离微调（从步1 best 出发，
  `configs/metdist_joint.yaml`，60 epoch / 13.7 min, GPU0）。P/R 0.9754/0.9768，
  mAP50 0.9907（ep33 best fitness）/ 0.7968；新 val 距离（**level-sel hyb**）
  MAE 0.346 / bias −0.117 / rho 0.980 / recall 0.981
- `runs/metdist_joint_near` — 近场加权重训对照（near_weight 3、far_w 1,1,1，
  40 epoch），**未修复近场**且远场略退，仅作实验记录，不推荐
- `runs/detdist_pf_v2_asym3/weights/last.pt` — 旧最优（own 域标签训练），
  仍是当前板上部署权重；同 val MAE 0.55 / rho 0.904 / R 0.768 / FP 260
- 线上配置仍在 `configs/metdist_best.yaml`（tau 0.25 / near_weight 3 / lr 0.002 /
  patience 0 / save_period 10）

## 距离解码：按层选择（level-sel hyb，2026-11-19）
- 现象：joint-2 近场框按旧解码（框内全部 anchor 取 p20）系统性过读 ~1.2 m，
  逐层拆开发现**近场响应只在 P5**（P5 近场 p20 0.17 级），P3 把近场高读
  （near 1.12）；旧解码被 anchor 数占 ~80% 的 P3 主导。asym3 无此现象。
- 修正：宽度 640 画布上按框高选层（h≥150→P5，80≤h<150→P4，h<80→P3），
  只取该层 p20（`--level-sel hyb --hyb-tall 150 --hyb-mid 80`）。
  joint-2 上 val MAE 0.587→0.346、近场桶 0.75→0.17、s15 1.656→1.320、
  夜景5 0.755→1.033（均在各门限内）；阈值 150~300 稳定。
- **该规则与权重强相关**：asym3 用 hyb 反而变差（val 0.55→0.584、
  夜景5 1.158→1.779），部署时勿套用到旧权重。
- 板端 C++（`tools/split_pipeline_metdist` 输出 12 头的 `dist_p3/p4/p5`）
  目前实现的是旧的"框内中位数 / <5 m 取 p20"，换 joint-2 权重需同步改为按层选择。

## 2026-11-19 步2 验收（joint-2，hyb 解码）
| 门 | 要求 | 实测 | 判 |
| --- | --- | --- | --- |
| 新 val 距离 MAE | ≤0.55 | 0.346 | 过 |
| 新 val rho | ≥0.90 | 0.980 | 过 |
| 单张15 MAE | 明显优于 1.70 | 1.320 | 过 |
| 单张15 近场(0-2.5) | ≤0.5 | 0.329 | 过 |
| 夜景5 距离 | 不回归(≤1.16) | 1.033 | 过 |
| 检测 mAP50 | ≥0.9912−0.005 | 0.9907 | 过 |
| 检测 mAP50-95 | ≥0.7912 | 0.7968 | 过 |
| FP person | 不劣于步1(88) | 80 | 过 |
| person h20-30 召回 | 保持 | 0.929（asym3 0.059） | 过 |
- 已知短板：单张留出 5–10 m 仍差（hyb 下 5-10 mae 2.33、10 m 读 5.60），
  与教师本身饱和（10 m 教师读 6.63）同源；夜景5 用 hyb 比旧解码退 0.28（仍过门）。
- 复现：
  - `tools/eval/eval_metdist.py --weights runs/metdist_joint-2/weights/best.pt
    --images /mnt/data2/hzh/PF_view_11.18/images/val
    --labels /mnt/data2/hzh/PF_view_11.18/labels_dist/val
    --logdepth --near-pct 20 --level-sel hyb --out stats/metdist_joint2/hyb/newval`
  - `tools/eval/eval_gt_boxes.py --weights ... --images <holdout>/images
    --labels <holdout>/labels_dist --out stats/metdist_joint2/hyb/s15_hyb.csv --level-sel hyb`
  - `tools/eval/eval_det_buckets.py --weights ... --device cuda:1`

## 命令
    ./train_metdist.sh start --config configs/metdist_best.yaml   # 训练
    ./train_metdist.sh tail|status|stop
    tools/train/train_metdist.py --dry-run                        # 只看参数
    tools/eval/eval_metdist.py --logdepth --near-pct 20           # own val 评估
    tools/eval/eval_metdist.py ... --level-sel hyb                # joint-2 距离解码
    tools/eval/eval_gt_boxes.py --weights W --images I --labels L --out O.csv
        [--level-sel hyb]                                         # 单张/夜景 GT 框距离门控
    tools/eval/eval_det_buckets.py --weights W --device cuda:1    # 检测高分桶/FP
    tools/split_pipeline_metdist/run_rknn_pipeline.sh             # 3576
    tools/split_pipeline_metdist/run_rknn_pipeline.sh --platform rk3588 \
        --out models/split_pf_11_17_3588                          # 3588
    tools/data/make_data_yaml.py [--smoke]                        # 数据 yaml

## 命名映射（旧 → 新）
    libs/detdist + libs/detdist_v2 → libs/metdist
    train_detdist*.sh / tools/train/train_detdist*.py → train_metdist.sh /
        tools/train/train_metdist.py
    configs/detdist_* → configs/metdist_*（最优配方 metdist_best.yaml）
    tools/eval/eval_detdist.py / val_ownvideo_infer.py → tools/eval/eval_metdist.py
    tools/split_pipeline_detdist → tools/split_pipeline_metdist
    docs/detdist.md → docs/metdist.md

## 已删除（2026-11-18 清理）
libs/detdist、libs/dist_plan、libs/detdist_v2、全部 configs/detdist*、
旧训练入口/启动器、旧 eval 脚本（eval_detdist/eval_onnx/dist_both/
dist_from_onnx/demo_distance_cd/detdist_subset_report/val_ownvideo_infer）、
make_gen_data.py、split_pipeline_detdist、datasets/detdist_{gen,smoke}、
旧模型产物 models/split_pf_{11_10_3588,11_11_3576,11_2,11_2_3588,v2,v2_rk3576}；
da3（Depth Anything 3 源码/venv/6.7G 权重, 共 6.9G, 2026-11-18 应要求删除）。
保留: runs/*（含权重）、logs/*、models/split_pf_11_17_*、detdepth 全链路、
depth_gen、tools/eval/acc_analysis.py。
