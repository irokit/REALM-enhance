# 三场景统一基准：REALM 原方法与逐高斯监督

> 整理日期：2026-12-16  
> 代码库：`/data/jqg/REALM-Code`  
> 用途：为后续距离感知监督、模型级连通分量清理及其他训练/后处理实验提供统一对比基准。  
> 数据范围：`figurines`、`teatime`、`ramen` 三个 LERF-Mask 场景；方法范围：`orig`（REALM 原方法）、`voteonly`（当前逐高斯监督），以及 §10 的 C/D/E 统一跑分扩展。

---

## 1. 基准定义

### 1.1 方法定义

| 方法 | 定义 | 训练配置 |
|---|---|---|
| `orig` | REALM 原训练流程，不启用逐高斯投票监督 | `config/gaussian_dataset/train_orig.json`，`lambda_vote=0` |
| `voteonly` | 仅加入当前有效的逐高斯投票标签 + 逐高斯身份特征 CE | `config/gaussian_dataset/train.json`，`lambda_vote=1.0`、`vote_threshold=0.5`、`vote_min_votes=3` |

两种方法共用：

- 30,000 iterations；
- `num_classes=256`；
- `densify_until_iter=2000`；
- `reg3d_interval=5`、`reg3d_k=5`、`reg3d_lambda_val=2`、`reg3d_max_points=200000`、`reg3d_sample_size=1000`；
- `--train_split --eval`；
- 原始 REALM 渲染 CE、RGB L1/DSSIM 和 3D 邻域正则；
- 同一套打分脚本 `tools/eval_3scene.py`。

### 1.2 场景定义

| 场景 | 数据路径 | 图像数 | 训练图像数 | object_mask 数 | 来源说明 |
|---|---|---:|---:|---:|---|
| `figurines` | `data/lerf/figurines` | 303 | 299 | 303 | 已有复现场景；A/B 基线已在统一协议下重新评测，历史分数保留作参照 |
| `teatime` | `data/lerf/teatime` | 180 | 177 | 180 | REALM 论文正文中点名的 LERF 场景 |
| `ramen` | `data/lerf/ramen` | 135 | 131 | 135 | 官方 LERF-Mask 同格式场景 |

`teatime` 和 `ramen` 数据来自 Gaussian-Grouping 官方 Hugging Face 仓库：

```text
mqye/Gaussian-Grouping:
    data/lerf_mask/teatime.zip
    data/lerf_mask/ramen.zip
```

---

## 2. 结果文件与模型路径

### 2.1 模型路径

| 场景-方法 | 输出目录 | checkpoint |
|---|---|---|
| `teatime_orig` | `output/lerf/teatime_orig` | `point_cloud/iteration_30000` |
| `teatime_voteonly` | `output/lerf/teatime_voteonly` | `point_cloud/iteration_30000` |
| `ramen_orig` | `output/lerf/ramen_orig` | `point_cloud/iteration_30000` |
| `ramen_voteonly` | `output/lerf/ramen_voteonly` | `point_cloud/iteration_30000` |
| `figurines_orig` | `output/lerf/figurines` | `point_cloud/iteration_30000` |
| `figurines_voteonly` | `output/lerf/figurines_voteonly` | 已按统一条件重新训练 30k，checkpoint 已生成 |

### 2.2 结果文件

| 文件 | 内容 |
|---|---|
| `logs/3scene/scores_teatime.json` | teatime 的 orig/voteonly 完整指标，含 per-class IoU |
| `logs/3scene/scores_ramen.json` | ramen 的 orig/voteonly 完整指标，含 per-class IoU |
| `logs/3scene/scores_all_3scenes.json` | 三场景早期汇总；figurines 为历史复用数值，现由 `scores_figurines_group_d.json` 中的重跑基线替代 |
| `logs/3scene/eval_teatime.log` | teatime 打分日志 |
| `logs/3scene/eval_ramen.log` | ramen 打分日志 |
| `logs/3scene/teatime_orig.log` | teatime 原方法训练日志 |
| `logs/3scene/teatime_voteonly.log` | teatime voteonly 训练日志 |
| `logs/3scene/ramen_orig.log` | ramen 原方法训练日志 |
| `logs/3scene/ramen_voteonly.log` | ramen voteonly 训练日志 |

---

## 3. 指标定义

`tools/eval_3scene.py` 对所有模型使用同一套指标：

| 指标 | 含义 | 方向 |
|---|---|---|
| `2d_pixel_acc` | 所有训练视角像素分类准确率，渲染身份特征 argmax vs 逐像素 object id | 越高越好 |
| `2d_mIoU_present` | 当前视角中出现的类别 IoU 宏平均 | 越高越好 |
| `2d_bg_fp_rate` | 背景像素被预测为前景类别的比例 | 越低越好 |
| `rgb_psnr` | 渲染 RGB 相对真值图像的 PSNR | 越高越好 |
| `rgb_l1` | 渲染 RGB 相对真值图像的 L1 | 越低越好 |
| `vote_coverage` | 深度缓冲多视角投票为高斯产生有效标签的比例 | 越高越好 |
| `3d_vote_accuracy` | 高斯身份预测与多视角投票参考一致的比例 | 越高越好 |
| `3d_macro_f1` | 3D 投票标签作为参考的逐类宏平均 F1 | 越高越好 |
| `isolated_fraction` | 10-NN 多数邻居类别与自身预测不一致的前景高斯比例 | 越低越好 |

注意：3D 指标以 DEVA/GT object mask 生成的多视角投票为参考，而不是人工逐高斯标注；论文主结论应优先看 2D mIoU、背景误判率和 RGB 指标，3D 指标作为一致性辅助证据。

---

## 4. 三场景完整结果

### 4.1 figurines（历史复用；A/B 重跑结果见 §10）

| 指标 | `orig` | `voteonly` | `voteonly - orig` |
|---|---:|---:|---:|
| `2d_pixel_acc` | 0.944906 | 0.949915 | +0.005009 |
| `2d_mIoU_present` | 0.657585 | 0.676489 | +0.018904 |
| `2d_bg_fp_rate` | 0.090752 | 0.089502 | -0.001251 |
| `rgb_psnr` | 24.362442 | 24.498464 | +0.136022 |
| `rgb_l1` | 0.040540 | 0.039919 | -0.000621 |
| `vote_coverage` | 0.556101 | 0.613175 | +0.057074 |
| `3d_vote_accuracy` | 0.764830 | 0.885027 | +0.120197 |
| `3d_macro_f1` | 0.554168 | 0.638683 | +0.084515 |
| `isolated_fraction` | 0.141818 | 0.105710 | -0.036108 |

### 4.2 teatime（新训练 + 统一评测）

| 指标 | `orig` | `voteonly` | `voteonly - orig` |
|---|---:|---:|---:|
| `2d_pixel_acc` | 0.965736 | 0.965923 | +0.000187 |
| `2d_mIoU_present` | 0.798222 | 0.803649 | +0.005427 |
| `2d_bg_fp_rate` | 0.071680 | 0.077974 | +0.006294 |
| `rgb_psnr` | 26.440428 | 26.591471 | +0.151044 |
| `rgb_l1` | 0.032870 | 0.032579 | -0.000291 |
| `vote_coverage` | 0.783633 | 0.784464 | +0.000831 |
| `3d_vote_accuracy` | 0.779190 | 0.829856 | +0.050667 |
| `3d_macro_f1` | 0.562993 | 0.497075 | -0.065918 |
| `isolated_fraction` | 0.119426 | 0.072659 | -0.046767 |

### 4.3 ramen（新训练 + 统一评测）

| 指标 | `orig` | `voteonly` | `voteonly - orig` |
|---|---:|---:|---:|
| `2d_pixel_acc` | 0.969211 | 0.969429 | +0.000218 |
| `2d_mIoU_present` | 0.843813 | 0.832392 | -0.011421 |
| `2d_bg_fp_rate` | 0.132569 | 0.117808 | -0.014762 |
| `rgb_psnr` | 25.852284 | 25.928856 | +0.076572 |
| `rgb_l1` | 0.030232 | 0.029892 | -0.000340 |
| `vote_coverage` | 0.701662 | 0.711550 | +0.009888 |
| `3d_vote_accuracy` | 0.807888 | 0.842895 | +0.035007 |
| `3d_macro_f1` | 0.611934 | 0.643416 | +0.031481 |
| `isolated_fraction` | 0.105059 | 0.093444 | -0.011615 |

---

## 5. 三场景均值基准

后续实验应优先与下表比较，而不是只看单个场景。

| 指标 | `orig` 三场景均值 | `voteonly` 三场景均值 | 均值变化 |
|---|---:|---:|---:|
| `2d_pixel_acc` | 0.959951 | 0.961756 | +0.001804 |
| `2d_mIoU_present` | 0.766540 | 0.770843 | +0.004304 |
| `2d_bg_fp_rate` | 0.098334 | 0.095095 | -0.003239 |
| `rgb_psnr` | 25.551718 | 25.672930 | +0.121212 |
| `rgb_l1` | 0.034547 | 0.034130 | -0.000417 |
| `vote_coverage` | 0.680465 | 0.703063 | +0.022598 |
| `3d_vote_accuracy` | 0.783969 | 0.852593 | +0.068623 |
| `3d_macro_f1` | 0.576365 | 0.593058 | +0.016693 |
| `isolated_fraction` | 0.122101 | 0.090604 | -0.031497 |

### 基准判断

- `voteonly` 在三场景均值上：2D pixel accuracy、2D mIoU、RGB PSNR/L1、3D 投票准确率、3D macro F1、孤立点比例均优于 `orig`；背景误判率也平均下降。
- 但存在场景差异：
  - `ramen` 的 2D mIoU 下降 0.011421；
  - `teatime` 的 3D macro F1 下降 0.065918，同时背景误判率上升 0.006294。
- 因此后续方法不能只在单个场景上证明收益；应至少报告三场景表格和三场景均值。

---

## 6. 后续实验的统一比较规则

### 6.1 必须固定的训练条件

后续所有新训练方法与本基准对比时，应固定：

1. 场景集合：`figurines`、`teatime`、`ramen`；
2. 训练迭代数：30,000；
3. `num_classes=256`；
4. `densify_until_iter=2000`；
5. reg3d 全部参数与当前 `train.json` / `train_orig.json` 一致；
6. 渲染 CE、RGB 损失、3D 正则保持 REALM 原实现；
7. `--train_split --eval`；
8. 同一评测脚本 `tools/eval_3scene.py`，同一 iteration 30000。

### 6.2 新方法的成功判据

一个新方法只有在满足以下条件时才可判定优于当前基准：

- 三场景平均 2D mIoU 不低于 `voteonly` 基线 0.770843；
- 不允许任一场景出现大幅 2D mIoU 崩塌；
- 背景误判率不应系统性上升；
- isolated_fraction 应继续下降或至少不反弹；
- RGB PSNR/L1 不明显退化；
- 3D 指标只作为辅助，不作为唯一判据。

### 6.3 后处理实验的基准

模型级连通分量清理（`scale`、`adaptive`、`bridge`）应在以下基线之上进行：

- `orig`：REALM 原方法；
- `voteonly`：当前逐高斯监督；

并分别报告：

- 清理前后的 2D/3D/RGB/结构指标；
- 每类最大连通分量高斯占比；
- 被清理高斯数量；
- 清理后是否伤害小物体类。

建议命名：

```text
orig_scale / orig_adaptive / orig_bridge
voteonly_scale / voteonly_adaptive / voteonly_bridge
```

---

## 7. 复现命令

### 7.1 训练

```bash
cd /data/jqg/REALM-Code
PYTHON=/data/conda_envs/gaussian_grouping/bin/python

# orig
$PYTHON -u train.py -s data/lerf/teatime -r -1 \
  -m output/lerf/teatime_orig \
  --config_file config/gaussian_dataset/train_orig.json \
  --train_split --eval

$PYTHON -u train.py -s data/lerf/ramen -r -1 \
  -m output/lerf/ramen_orig \
  --config_file config/gaussian_dataset/train_orig.json \
  --train_split --eval

# voteonly
$PYTHON -u train.py -s data/lerf/teatime -r -1 \
  -m output/lerf/teatime_voteonly \
  --config_file config/gaussian_dataset/train.json \
  --train_split --eval

$PYTHON -u train.py -s data/lerf/ramen -r -1 \
  -m output/lerf/ramen_voteonly \
  --config_file config/gaussian_dataset/train.json \
  --train_split --eval
```

若需要断开本地连接后继续运行，可用：

```bash
setsid -f $PYTHON -u train.py ... > logs/3scene/<name>.log 2>&1 < /dev/null
```

### 7.2 打分

```bash
$PYTHON -u tools/eval_3scene.py \
  --models teatime_orig=output/lerf/teatime_orig:30000 \
          teatime_voteonly=output/lerf/teatime_voteonly:30000 \
  --out logs/3scene/scores_teatime.json

$PYTHON -u tools/eval_3scene.py \
  --models ramen_orig=output/lerf/ramen_orig:30000 \
          ramen_voteonly=output/lerf/ramen_voteonly:30000 \
  --out logs/3scene/scores_ramen.json
```

`tools/eval_3scene.py` 会从每个模型的 `cfg_args` 自动读取 `source_path` 和 `num_classes`，因此不需要在脚本里写死场景路径。

---

## 8. 当前基准的局限

1. 早期 `scores_all_3scenes.json` 中的 `figurines` 分数来自历史结果；现已在统一协议下重跑 A/B 基线，重跑结果见 `scores_figurines_group_d.json`，后续应以 §10 为准。
2. 每个场景目前只有单次训练，尚未做多种子统计。
3. 3D 指标依赖多视角投票参考，存在一定循环论证风险。
4. 本基准只覆盖 LERF-Mask 三个场景，尚未包含 3D-OVS、REALM3D 或 SAGA 使用的 NVOS/SPIn-NeRF 场景。
5. `teatime` 的 3D macro F1 下降、`ramen` 的 2D mIoU 下降需要在论文或后续实验中重点分析，不能只报告均值。

---

## 9. 结论

本文档给出的三场景基准是当前最稳妥的比较锚点：

- `orig` 三场景 2D mIoU 均值：0.766540；
- `voteonly` 三场景 2D mIoU 均值：0.770843；
- `voteonly` 三场景 isolated_fraction 均值：0.090604，相比 `orig` 的 0.122101 明显下降。

后续任何训练阶段或后处理阶段改进，都应在本基准的同一评测协议下报告三场景结果和均值变化。

---

## 10. figurines 场景 C/D/E 组扩展跑分（进行中）

本节记录在原始 `figurines` 场景上按 `IMPROVEMENTS_AND_FUTURE_WORK.md` §10.4 统一方案执行 C/D/E 三组跑分。所有结果使用同一 `tools/eval_3scene.py`；C/D 组为模型级连通分量清理，E 组为距离感知监督训练。

### 10.1 方法定义与状态

| 组别 | 方法 | 定义 | 状态 |
|---|---|---|---|
| A | `orig` | REALM 原方法基线 | 原始 checkpoint 可用；历史分数保留作参照 |
| B | `voteonly` | 当前逐高斯投票监督基线 | 30k checkpoint 已生成 |
| C | `orig_scale` / `orig_adaptive` / `orig_bridge` | `orig` + 模型级三种连通分量清理 | 模型已生成，打分完成 |
| D | `voteonly_scale` / `voteonly_adaptive` / `voteonly_bridge` | `voteonly` + 模型级三种连通分量清理 | 模型已生成，打分完成 |
| E | `VS` / `D2` / `DG` / `VSDG` | 投票 kNN 平滑 / 中强度距离一致性 / 门控距离一致性 / 组合 | 训练完成，打分完成 |

C/D 清理配置：逐类清理，`radius=0.03`、`keep_ratio=0.05`、碎片身份特征按硬置零策略中和；RGB 与几何不变。清理统计保存在各模型的 `cleanup_stats.json`。E 组配置见 `config/gaussian_dataset/train_{vs,d2,dg,vsdg}.json`。为了避免连接断开导致任务中止，所有训练/评测由 `setsid -f` 启动的 `/tmp/realm_figurines_cde_supervisor_v2.sh` 在服务端脱离终端执行；进度日志在 `logs/3scene/cde_supervisor.log`。

### 10.2 已得结果

#### Group C（REALM + 模型级清理）

结果文件：`logs/3scene/scores_figurines_group_c.json`。对照历史基线：orig 2D mIoU `0.6576`、背景误判率 `0.0908`、孤立点比例 `0.1418`、3D 投票准确率 `0.7648`。

| 方法 | 2D acc | 2D mIoU | 背景 FP | RGB PSNR | 3D vote acc | 3D macro F1 | 孤立点比例 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `orig_scale` | 0.9014 | 0.5643 | 0.1304 | 24.362 | 0.7257 | 0.5629 | 0.1415 |
| `orig_adaptive` | 0.6369 | 0.3679 | 0.6241 | 24.362 | 0.5402 | 0.4907 | 0.1104 |
| `orig_bridge` | 0.4371 | 0.4300 | 0.8594 | 24.362 | 0.3780 | 0.4251 | 0.1407 |

初步结论：在“对全部类别逐类清理 + 硬置零中和”的实现下，三种 orig 后处理均显著损害 2D 分割，尤其是 `adaptive`/`bridge` 因大量非目标类像素被压低为默认预测，背景 FP 率大幅上升；`scale` 的损伤最小但仍未达到成功判据。`adaptive` 的孤立点比例有所下降，但 2D mIoU 与背景 FP 明显恶化，因此仍判为失败。RGB PSNR 保持不变，说明几何/RGB 分支确实未被改动。

#### Group D（`voteonly` + 模型级清理）

结果文件：`logs/3scene/scores_figurines_group_d.json`，其中 `orig/voteonly` 为本次统一协议下重跑的基线（orig 2D mIoU `0.6576`、背景误判率 `0.0908`、孤立点比例 `0.1418`、3D 投票准确率 `0.7648`；voteonly 2D mIoU `0.6795`、背景误判率 `0.0849`、孤立点比例 `0.1074`、3D 投票准确率 `0.8870`）。

| 方法 | 2D acc | 2D mIoU | 背景 FP | RGB PSNR | 3D vote acc | 3D macro F1 | 孤立点比例 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `voteonly_scale` | 0.9116 | 0.5736 | 0.1133 | 24.425 | 0.8465 | 0.6017 | 0.1086 |
| `voteonly_adaptive` | 0.6401 | 0.3619 | 0.7267 | 24.425 | 0.5877 | 0.5538 | 0.0816 |
| `voteonly_bridge` | 0.4470 | 0.4365 | 0.8596 | 24.425 | 0.3715 | 0.4783 | 0.1006 |

初步结论：`adaptive` 与 `bridge` 虽然降低孤立点比例，但 2D mIoU 与背景误判率严重恶化，仍判为失败；`scale` 的损伤最小但 2D mIoU 仍比 `voteonly` 低约 10.6pp，未能达到“孤立点下降且分割不退化”的双重目标。三种清理均不改变 RGB PSNR。

#### Group E（距离感知逐高斯监督）

结果文件：`logs/3scene/scores_figurines_group_e.json`，最终 C/D/E 汇总：`logs/3scene/scores_figurines_cde.json`。

| 方法 | 2D acc | 2D mIoU | 背景 FP | RGB PSNR | 3D vote acc | 3D macro F1 | 孤立点比例 | 投票覆盖率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VS` | 0.9477 | 0.6571 | 0.0784 | 24.432 | 0.8941 | 0.6397 | 0.1061 | 0.6155 |
| `D2` | 0.9465 | 0.6443 | 0.0829 | 24.333 | 0.8908 | 0.6064 | 0.1097 | 0.6170 |
| `DG` | 0.9480 | 0.6550 | 0.0814 | 24.572 | 0.8911 | 0.5912 | 0.1095 | 0.6156 |
| `VSDG` | 0.9492 | 0.6749 | 0.0797 | 24.367 | 0.8951 | 0.6183 | 0.1045 | 0.6184 |

E 组结论：与 `voteonly` 相比，距离感知监督**没有带来明确、显著的 2D 分割增益**：`VS/D2/DG/VSDG` 的 2D mIoU 分别变化 `-2.24 / -3.52 / -2.45 / -0.46` 个百分点，全部仍低于 `voteonly` 的 `0.6795`。其中 `VSDG` 只是 E 组内损失最小，2D mIoU `0.6749` 仍略低于基线。部分 3D/结构指标有小幅改善（例如 `VS` 的 3D macro F1、`VSDG` 的孤立点比例和 3D 投票准确率），但幅度很小，且背景误判率、PSNR、L1 并非一致改善。因此不能认为距离感知监督明显优于逐高斯监督；它更接近“未稳定超过基线的小幅调整”。

### 10.3 C/D/E 综合结论

1. **模型级连通分量清理（C/D）在当前全类别实现下失败**：三种方法在 `orig`/`voteonly` 上都造成 2D mIoU 大幅下降、背景误判率上升；`adaptive` 虽降低孤立点但代价不可接受。
2. **距离感知监督（E）没有稳定超过 `voteonly`**：四项 E 方法的 2D mIoU 全部低于基线；`VS` 仅在 3D macro F1 上有较明显提升，`VSDG` 在孤立点比例和 3D vote accuracy 上略优，但不足以构成明确的整体优势。
3. **当前应以 `voteonly` 为基线**：后处理（C/D）明确失败；E 组只能视为未成功的改进尝试。后续若要继续距离感知监督，需要先降低 2D mIoU 损失或证明在多个场景/多种子上稳定优于基线，再讨论与清理组合。
4. **Viewer 有效而模型级清理失败的原因**：Viewer 只对**当前查询实例**的 3D mask 做显示层清理，并且该 mask 已经过 SAM/局部细化；被清理的是“不渲染当前目标”的显示噪声。模型级脚本则对 **256 个类别全部逐类清理**，并把碎片身份特征硬置零；零特征的实际 argmax 并不是背景类 0（该模型 classifier bias 最大的是 class 40），而是另一个前景类。因此大量被清理像素从真实类别被改成错误前景，直接拉低 2D mIoU 并抬高背景 FP。
5. **被 Viewer 视为孤立噪声的点仍可能属于 GT**：`figurines` 的 2D 评测像素级比较，3D 指标使用多视角深度缓冲投票参考；一个高斯即使远离同类主簇，只要在正确位置/深度渲染出目标像素，仍会被 GT/投票判为有效。逐类 IoU 证据显示，清理严重破坏了原本高 IoU 的类别：54 个基线 IoU>0.9 的类别中，`scale` 平均下降约 0.068，`adaptive` 约 0.441，`bridge` 约 0.393。因此“空间孤立”不等于“标注上无关”。

6. **为何“无关孤立点”会被标注为实例 ID**：实例 ID 是从 2D DEVA/GT 标注投影投票得到的，标注依据是像素语义/实例归属，不是“附近是否还有许多同类高斯”。因此以下几类高斯都会合法获得实例 ID：物体表面在 3D 中较薄或低密度的部分；被其他高斯遮挡但仍在深度缓冲容差内成为最前点的点；RGBA 重建用于覆盖边缘/透明区域、空间上偏离主簇但 renders 到正确像素的点；以及注释噪声/投影采样误差。后处理只按 3D 空间连通性判断“碎片”，把这些由 2D 标注和渲染贡献支持的点当成无关点删除。直接核对移除点可见：共 495,161 个高斯、303,700 个有有效投票；`scale/adaptive/bridge` 分别删除 30,673/191,798/282,685 个点，其中 56.9%/58.0%/62.0% 有有效投票，且预测类别与投票标注一致的比例为 70.5%/81.8%/89.4%。这说明多数被删点是有标注支持的实例点，而不是无标注噪声。
7. **根因与解决方向**：问题出在监督/评测真值，而不是单纯的后处理。2D DEVA/GT 只提供像素级实例 ID，`compute_vote_labels()` 把投影命中的高斯直接投票成实例点，没有验证它是否属于该实例的 3D 主体。因此部分用于 RGBA 边缘/透明重建、空间上离主簇较远的高斯会合法获得实例 ID；随后用“3D 空间连通性”去清理它们，必然与现行 2D/3D 真值冲突。正确顺序应是：先定义 3D-consistent reference（2D GT + 深度 + 3D 主簇一致性），再用它同时约束训练标签、接受清理的 eval 子集和后处理目标。具体方案见 `IMPROVEMENTS_AND_FUTURE_WORK.md` §10.10。
8. **后续 F 组（bestE + 清理）尚未运行**：由于 C/D 已证明现有全类别清理会损害分割，直接把三种清理叠加到 `VSDG` 价值有限；如执行需要先调整清理策略。

## 11. Viewer 中查看距离感知监督效果

已给 `viewer.py` 增加 CDE 模型热切换能力。启动方式：

```bash
cd /data/jqg/REALM-Code
CUDA_VISIBLE_DEVICES=1 setsid -f /data/conda_envs/gaussian_grouping/bin/python -u viewer.py \
  -m output/lerf/figurines_voteonly --port 7860 \
  > logs/viewer_distance_supervision.log 2>&1 < /dev/null
```

打开 `http://127.0.0.1:7860`，页面左上“对比模型”下拉框可直接切换：

- `orig`
- `voteonly`
- `VS`
- `D2`
- `DG`
- `VSDG`

模型切换只重载点云身份场和分类器，不重启 viewer；当前默认从 `voteonly` 启动。四个 E 组模型的 2D/3D 打分见 §10，但 viewer 更适合直接观察分割边界、碎片和实例高亮差异。注意：viewer 的 GLSpaG/清理按钮是显示层操作，不应把其与模型级 C/D 打分直接等同。

已修复点击实例 ID 时的 `TypeError: can't convert cuda:0 device type tensor to numpy`：根因在 `utils/component_prune.py` 接收了 CUDA 张量形式的 `xyz/scaling` 后用 `np.asarray()` 直接转换；现统一通过 `.detach().cpu().numpy()` 拷贝回主机。该修复同时惠及 Viewer 与离线模型级清理工具。还补齐了前端缺失的 `setObjBadge()` 定义，修复模型切换清高亮时的 `setObjBadge is not defined`。已验证切换到 `VSDG` 后，当前视角可见实例（如 `#32`）可正常高亮。
