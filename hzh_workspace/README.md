# hzh_workspace：米制距离检测（metdist）训练 / 评估 / 导出工作区

从标签构建、训练微调、离线/实拍视频对比到 RK3576 / RK3588 INT8 RKNN 导出的完整链路（工程源码在板端仓库 `surround_view_camera`，本工作区负责训练与模型产物）：

```
自采环视数据 + 三教师深度推理 (DA3METRIC-LARGE / UniDepth v2 / MoGe-2)
   → 三教师一致性融合 (labels_dist_t3cons)
   → 3.1.2 近场锚定 + 4.5~7.0m 远场渐进融合 (labels_dist_v312_farft_v3)
   → train_metdist.sh 复用微调 (冻结检测头 + keep_dist 热启动距离塔)
   → 离线评估 & 实拍环视对比 → ONNX 12路拆头 → RKNN INT8/FP16 → 板端部署 (当前 v5 / 板端 3.1.7)
```

边界（重要）：

- **只允许改本目录**：`/home/kang/workspace/projects/yolo-depth/ultralytics-depth/hzh_workspace`。
- **仓库源码 `ultralytics/` 只读**：所有改动通过 `PYTHONPATH="$W/libs:$REPO"` 注入，不改主仓库。
- **数据集 `/mnt/data2/**` 只读**：仅允许在工作区数据集下新增 `labels_dist*` 距离标签目录。
- **固定环境与 GPU 规范**：
  - 训练 / 评估 Python：`/home/kang/miniforge3/envs/yolo/bin/python` + `PYTHONPATH=<repo>/hzh_workspace/libs:<repo>` + `YOLO_CONFIG_DIR=<repo>/hzh_workspace/env/cfg`
  - RKNN 转换 / 模拟器校验 Python：`/home/eav-nanjin/miniforge3/envs/rknn/bin/python`
  - 机器有双卡，训练时统一绑定主卡：`CUDA_VISIBLE_DEVICES=1` 并传 `--device 0`（`train_metdist.sh` 依然是唯一主力训练入口）。

---

## 1. 当前主力训练流程（v5 / `metdist_v312_farft_v3`，完整 5 步）

> `train_metdist.sh`（`tools/train/train_metdist.py` + `configs/*.yaml`）可继续直接复用，核心变化只在**前置标签构造方法**（近场锚定 + 远场渐进融合）与**冻结检测头热启动微调参数**。

### Step 1（可选，新增自采数据时）：三教师深度推理与一致性融合

若仅调整超参或使用现有干净数据集 `datasets/PF_view_11.18_clean_p1h/`，可跳过本步。

1. **三教师离线推理**（`depth_teachers_bench/scripts/infer_pf_3t_single.py`）：
   - 同时调用 **DA3METRIC-LARGE** / **UniDepth v2** / **MoGe-2**，按线性标定系数校正尺度：
     - `A_DA3M = 1.7443`、`A_UNIR = 0.7124`、`A_MOGER = 0.6727`、`A_MOGEZ = 0.6944`
   - 输出分片结果至 `/mnt/data2/hzh/depth_teachers_bench/outputs/pseudo_labels_t3cons/`。
2. **三教师一致性融合**（`depth_teachers_bench/scripts/fuse_t3cons_labels.py`）：
   - 相对误差阈值 `REL_THR = 0.30`（30%），并过滤天空比例过高的异常框（`sky_frac > 0.50` 剔除 DA3M）。
   - 输出 6 列标签至 `datasets/PF_view_11.18_clean_p1h/labels_dist_t3cons/`。

### Step 2：构造近场锚定 + 远场渐进融合标签（v5 核心）

脚本：`depth_teachers_bench/scripts/build_v312_farft_v3_labels.py`（依赖同目录 `eval_stage2_t3cons.py`）

```bash
REPO=/home/kang/workspace/projects/yolo-depth/ultralytics-depth
W=$REPO/hzh_workspace
PYTHONPATH="$W/depth_teachers_bench/scripts:$W/tools/eval:$W/libs:$REPO" \
  YOLO_CONFIG_DIR="$W/env/cfg" \
  CUDA_VISIBLE_DEVICES=1 /home/kang/miniforge3/envs/yolo/bin/python \
  "$W/depth_teachers_bench/scripts/build_v312_farft_v3_labels.py"
```

策略（以 `runs/metdist_joint_metric_ft/weights/best.pt` 即原 3.1.2 基线预测 `d_312` 作为近场锚点，结合三教师融合 `d_t3`）：

- **近场保持（`d_t3 <= 4.5m`）**：保留 3.1.2 基线 `d_312`，防止近距离出现负向漂移或过保守/过激进突变。
- **远场渐进融合（`4.5m < d_t3 <= 7.0m`）**：按 `ramp = clip((d_t3 - 4.5) / 2.5, 0, 1)` 线性增大融合权重（`plant1` 最大权重 `alpha_max = 0.90`、抬升上限 `3.5m`；其余场景 `alpha_max = 0.85`、抬升上限 `3.2m`，总体封顶 `9.5m`）。
- **特殊子集约束**：`m_video` / `n_video` 在 `d_t3 > 5.0m` 且 `d_312 < 6.0m` 时仅保守上拉（`min(0.7*d_312 + 0.3*d_t3, d_312 + 0.5)`）；`hook`（人工标定目标）直接使用 `d_t3`。
- **产物**：`datasets/PF_view_11.18_clean_p1h/labels_dist_v312_farft_v3/`。

### Step 3：冻结检测头 + 距离塔热启动微调（复用 `train_metdist.sh`）

配方：`configs/metdist_v312_farft_v3.yaml`

- 热启动底模：`det_weights: runs/metdist_joint_metric_ft/weights/best.pt`、`keep_dist: 1`（保留并热启动原有距离塔）
- 纯距离微调：`dist_only_ft: 1`、`backbone_lr_scale: 0.0`、`freeze_bn: 1`、`dist_person_only: 1`
- 关闭易引发近场分布漂移的增强：`dist_coord: 0`、`scale_sync: 0`、`bgswap: 0.0`、`scale: 0.0`、`translate: 0.0`
- 损失与学习率：`dist_lambda: 3.0`、`dist_tau: 0.5`、`dist_near_weight: 1.5`、`far_w: "1,2.5,2.0"`、`dist_metric_w: 0.5`、`epochs: 20`、`lr0: 0.0015`

常用命令：

```bash
W=/home/kang/workspace/projects/yolo-depth/ultralytics-depth/hzh_workspace

# 1) 参数生效校验（不加载模型、不训练）
CUDA_VISIBLE_DEVICES=1 bash "$W/train_metdist.sh" foreground --dry-run \
  --config "$W/configs/metdist_v312_farft_v3.yaml" --device 0

# 2) 后台正式训练（PID → logs/metdist.pid）
CUDA_VISIBLE_DEVICES=1 bash "$W/train_metdist.sh" start \
  --config "$W/configs/metdist_v312_farft_v3.yaml" --device 0

# 3) 多实验并行（自定义日志/PID 前缀与输出名）
DETDIST_TAG=exp1 CUDA_VISIBLE_DEVICES=1 bash "$W/train_metdist.sh" start \
  --config "$W/configs/metdist_v312_farft_v3.yaml" --name exp1 --device 0

# 4) 运行监控与停止
bash "$W/train_metdist.sh" status
bash "$W/train_metdist.sh" tail
bash "$W/train_metdist.sh" stop
```

其他保留配置说明：

- `configs/metdist_joint_metric_ft.yaml`：3.1.2 检测 + 距离联合训练基线配方（当前 v5 的 `det_weights` 来源）。
- `configs/metdist_v312frozen_t3cons_unbiased_bg.yaml`：3.1.8 三教师一致性标签 + `keep_dist: 0` 从零重训距离塔（含 `dist_coord/scale_sync/bgswap`）对照配方。
- `configs/metdist_v312frozen_da3m_bal_bg.yaml`：DA3M 单教师冻结检测头对照配方。

### Step 4：离线精度评估与环视视频对比

- **阶段指标评测**：`depth_teachers_bench/scripts/eval_v312_farft_v3.py`（依赖 `eval_stage2_t3cons.py` 与 `eval_v312_farft.py`），分距离桶评测偏置、MAE、相对误差等指标。
- **解码方式对比**：`depth_teachers_bench/scripts/compare_hard_vs_smooth_decode.py`，对比 5m 硬分位切换与 `4~6m` 平滑过渡解码在环视视频上的逐帧距离稳定性。
- **多模型实拍视频并排对比**：`tools/eval/eval_surround_video_compare.py`（结合 `tools/eval/eval_metdist.py` 进行图像/CSV/summary 输出）。

### Step 5：ONNX 拆头导出 + RKNN 量化 + 模拟器校验

```bash
W=/home/kang/workspace/projects/yolo-depth/ultralytics-depth/hzh_workspace

# 预览导出参数
bash "$W/tools/split_pipeline_metdist/run_rknn_pipeline.sh" \
  --pt runs/metdist_v312_farft_v3/weights/best.pt \
  --platform rk3576 --batch 1 --out models/metdist_v5_12_02 --print

# 执行 12 路拆头 ONNX 导出 + RKNN FP16/INT8 量化 + 预览校验
bash "$W/tools/split_pipeline_metdist/run_rknn_pipeline.sh" \
  --pt runs/metdist_v312_farft_v3/weights/best.pt \
  --platform rk3576 --batch 1 --out models/metdist_v5_12_02
```

- **INT8 模拟器精度校对**：`depth_teachers_bench/scripts/verify_rknn_v312_farft_v3.py`（需使用 `/home/eav-nanjin/miniforge3/envs/rknn/bin/python` 运行，用于验证 RKNN INT8 输出与 ONNX 输出对齐）。
  - 注意：`models/metdist_v312_farft_v3_12_02` 已按 v5 交付归档为 `models/metdist_v5_12_02/`，重跑该校验脚本时需同步调整脚本内的 `MODEL_DIR` / `ONNX_PATH` / `INT8_PATH` / `CALIB_TXT` 路径。

---

## 2. 清理后的目录结构

```
hzh_workspace/
├── train_metdist.sh                 # ★ 主力训练入口（start/foreground/status/tail/stop）
├── README.md
│
├── configs/                         # 精简保留 4 个核心配置
│   ├── metdist_model.yaml           # YOLO26n + Detect(P3,P4,P5), nc=2
│   ├── metdist_data_clean_p1h.yaml  # ★ 主力干净数据集（PF_view_11.18_clean_p1h）
│   ├── metdist_distfpn.yaml         # ★ v6 DetectDistV3 (DistFPN C=64) 主力训练配置
│   └── metdist_v312_farft_v3.yaml   # v5 近场锚定保留参考配置
│
├── depth_teachers_bench -> /mnt/data2/hzh/depth_teachers_bench
│   └── scripts/                     # 教师推理、标签融合与离线评测脚本
│
├── libs/metdist/                    # head.py (V2/V3) | model.py | loss.py | data.py | augment.py | trainer.py
│
├── tools/
│   ├── train/train_metdist.py       # ★ 唯一训练入口
│   ├── eval/                        # eval_metdist.py, eval_surround_video_compare.py
│   └── split_pipeline_metdist/      # ★ 12路拆头 ONNX 导出与 RKNN FP16/INT8 量化流水线
│
├── models/                          # 保留各版本交付/对照模型目录（含 metdist_v6_distfpn）
├── runs/                            # 保留各版本权重产物（含 metdist_v6_distfpn）
├── datasets/                        # PF_view_11.18_clean_p1h 及校准子集
├── docs/                            # metdist.md, detdist_board_handover.md, 教师调研对比报告
└── env/                             # YOLO_CONFIG_DIR / MPLCONFIGDIR / TORCH_HOME
```

---

## 3. 保留模型与实验产物对照表

| 板端 / 版本角色                          | `models/` 交付目录                                                                  | `runs/` 训练目录                              | `logs/` 日志                                | 说明                                                                                                          |
| ---------------------------------------- | ----------------------------------------------------------------------------------- | --------------------------------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| **v6 (`DistFPN`, 推荐)**                 | `models/metdist_v6_distfpn/`（`metdist_v6_distfpn_split_b1_3576_{int8,fp16}.rknn`） | `runs/metdist_v6_distfpn/`                    | —                                           | 冻结 v3.1.2 检测底模 + `DetectDistV3 (C=64)` + `labels_dist_t3soft` + 跨层重叠尺度监督（`plant2 MAE=0.457m`） |
| **v5（当前板端 3.1.7 / 原 3.1.9 候选）** | `models/metdist_v5_12_02/`（`metdist_v5_split_b1_3576_{int8,fp16}.rknn`）           | `runs/metdist_v312_farft_v3/`                 | `logs/v312_farft_v3_run.log`                | 3.1.2 近场锚定 + 4.5~7.0m 远场渐进融合 + `keep_dist: 1` 热启动微调（当前最优交付）                            |
| **3.1.8 对照**                           | `models/metdist_v312frozen_t3cons_unbiased_bg_12_01/`                               | `runs/metdist_v312frozen_t3cons_unbiased_bg/` | `logs/v312frozen_t3cons_unbiased_bg_fg.log` | 三教师全量标签 + `keep_dist: 0` 距离塔从零重训                                                                |
| **DA3M 单教师对照**                      | `models/metdist_v312frozen_da3m_bal_bg_11_26/`                                      | `runs/metdist_v312frozen_da3m_bal_bg/`        | `logs/v312frozen_da3m_bal_bg.log`           | DA3M 单教师冻结检测头对照                                                                                     |
| **3.1.2 基线锚点**                       | `models/metdist_ft_11_19/`                                                          | `runs/metdist_joint_metric_ft/`               | `logs/ft_20261119-103347.log`               | 检测 + 距离联合微调基线（v5 热启动底模与近场锚点）                                                            |
| **早期联合参考**                         | —                                                                                   | `runs/detdist_pf_v2_asym3/`                   | `logs/asym3_20261117-093939.log`            | 早期非对称训练历史参考                                                                                        |

---

## 4. 数据集与标签约定

- 主力数据集：`datasets/PF_view_11.18_clean_p1h/`（配置 `configs/metdist_data_clean_p1h.yaml`，类别 `0: person`, `1: Fertilizer bag`，`cls != 0` 距离置 `-1`，`plant1` + `hook` 人工真值增强，`ZERO plant2`）。
- 关键标签目录：
  - `labels_dist_t3soft/`：7 列软置信度融合标签（`cls cx cy bw bh d_norm conf_w`），含夜间 `UniDepth` 离群救援。
  - `labels_dist_t3cons/`：6 列三教师一致性融合标签。
  - `labels_dist_v312_farft_v3/`：v5 专用（近场锚定 3.1.2 + 远场渐进融合三教师）标签。
- 6 列标签格式：`cls cx cy w h d_norm`，其中 `d_norm = clip(d_m, 0, 15) / 15`；`-1` 仅跳过距离回归损失，检测损失照常计算；`DistDataset` 读 6 列且不写入 `.cache`。

---

## 5. metdist 实现与解码要点

- **不改仓库**：YAML 保持原生 `Detect`；`libs/metdist/model.py` 按 `arch` 替换为 `DetectDistV2` 或 `DetectDistV3`（`DistFPN C=64`：拼接 `(x,y,r)` 坐标与限幅检测框几何 `(l,t,r,b)`，经 P5 SPPF-Lite 与 Top-Down 跨尺度融合 + 残差细化输出 `dist_p{3,4,5}`，融合后全网 `2.640M` 参数，仍保持 12 路拆头兼容）。
- **输出与值域**：`preds["one2many"]["dist"]` 输出 log 深度（P3→P5）；12 路拆头 ONNX 导出时执行 `exp(clamp(., log(0.2), log(15)))` 转回米制距离。
- **损失设计**：log 空间 Huber 损失 + 非对称分位权重 `dist_tau` + 近场加权 `dist_near_weight` + 远场分桶权重 `far_w` + 米制损失 `dist_metric_w`。
- **框内锚点解码（板端当前口径）**：
  - 框内有效 anchor 中位数 `<= 4.0m` 取 **p20**（近场保守策略）；
  - `4.0m ~ 6.0m` 区间线性平滑过渡（从 p20 过渡到 p50），消除 5m 硬切换跳变；
  - `>= 6.0m` 取 **p50**（中位数）。
  - 板端环视安全报警阈值已同步调整为 **4m**。

细节与历史设计演变见 [`docs/metdist.md`](docs/metdist.md)。

---

## 6. 导出 / 量化 / 基准 & 环境与维护约定

- **12 路拆头导出**：`tools/split_pipeline_metdist/export_onnx_split.py`（每级 `box / cls / score_sum` ×3 + `dist_p3 / p4 / p5`），转换脚本 `tools/split_pipeline_metdist/convert_rknn.py`，一键入口 `tools/split_pipeline_metdist/run_rknn_pipeline.sh`。
- **INT8 反量化注意**：`dist_p3 / dist_p4 / dist_p5` 为整型量化输出时，读取前必须按对应 `zp / scale` 反量化再解码。
- **历史板端实测耗时参考（RK3588，640×640，p50）**：
  - metdist INT8（12 输出）：NPU 40.7 ms / 端到端 43.6 ms
  - metdist FP16（12 输出）：NPU 128.9 ms / 端到端 131.3 ms
- **环境配置**：
  ```bash
  PY=/home/kang/miniforge3/envs/yolo/bin/python
  export PYTHONPATH=/home/kang/workspace/projects/yolo-depth/ultralytics-depth/hzh_workspace/libs:/home/kang/workspace/projects/yolo-depth/ultralytics-depth
  export YOLO_CONFIG_DIR=/home/kang/workspace/projects/yolo-depth/ultralytics-depth/hzh_workspace/env/cfg
  ```
- **维护约定**：
  1. 复用现有入口（`train_metdist.sh` + `configs/` + `run_rknn_pipeline.sh`），新实验通过新增 config YAML + `--name` 区分，不修改 `ultralytics/` 源码。
  2. 清理脚本前先全仓确认无 `import` 引用；清理模型前确认无板端交付引用。
  3. 更改默认参数改 `tools/train/train_metdist.py` 的 `DEFAULTS`；调整目录结构时同步更新本 `README.md`。
