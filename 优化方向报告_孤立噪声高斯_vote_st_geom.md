# 优化方向报告：基于可靠票的空间-几何监督（`st_geom`）抑制实例周围的孤立噪声高斯

> 本报告用于交接：项目将提交到 GitHub 并迁移到另一台服务器继续做。
> 阅读本报告的 agent 应能从中了解：问题是什么、已经验证了什么、当前进度、以及接下来的探索方向。
> 详细的任务背景与实验记录见同目录的 `孤立噪声高斯解决方案.md`。

---

## 0. 一句话摘要

在 REALM / Gaussian-Grouping 这类 3DGS 实例分割方法里，实例物体周围会出现**孤立无关高斯（floaters）**。
我们把它归结为**多视角 ID 漂移 + 逐高斯监督不可靠**问题，并在 `data/lerf/figurines` 上做了一系列"投票监督"消融。
目前最佳方向是 `st`（孤立比例 0.0928），而 `st_geom` 把
**票占比 + top1-top2 margin + 多视角边界距离 + 跨帧一致性 + 3D 距骨架几何距离**
合成逐高斯的可靠度权重，并在**致密化结束后刷新一次**可靠度标签。
`st_geom` 训练与评估已完成：3D 投票一致度升至 0.9771、2D mIoU 0.7221，但
**孤立比例升到 0.1324**，说明只改监督权重不够，下一步要让几何信号作用于不透明度（见 §7）。

---

## 1. 问题背景

- **现象**：实例物体（如 figurines 中的小雕像）周围漂浮着与任何实例都不对应的高斯点。
- **根因分析**（前序工作）：
  1. 2D DEVA 掩码在多视角之间有 **ID 漂移**，同一个 3D 物体在不同视角拿到不同 ID。
  2. 3DGS 的致密化会 **split/clone** 高斯，子点继承父点的投票，导致过时的监督。
  3. 只用 top-1 票会给低置信度的浮点强监督，把噪声"固化"成某个实例。
- **评估原则**：2D GT 掩码本身不可信，因此统一用 `tools/eval_3scene.py`，
  严格对**原始 `object_mask`** 做 **ID 不变的匈牙利匹配**，报告中匹配 mIoU、严格匹配 mIoU、前景召回、背景误检率、RGB PSNR、
  以及 3D 指标（3D 投票一致度、3D macro-F1、10-NN 多数票规则下的 `isolated_fraction`）。

---

## 2. 已有消融结果（`data/lerf/figurines`，对原始 `object_mask`）

| 模型 | matched mIoU | strict mIoU | fg recall | bg FP | 3D vote acc | 3D macro-F1 | isolated fraction | PSNR |
|---|---|---|---|---|---|---|---|---|
| `hard`（基线） | 0.7567 | 0.5039 | 0.9483 | — | 0.8882 | — | 0.1106 | 24.48 |
| `soft` | 0.7280 | — | — | — | 0.9190 | — | 0.1095 | — |
| `confidence` | 0.7235 | — | — | — | 0.9746 | 0.7765 | 0.1132 | — |
| `st_weighted` (`st`) | 0.7043 | 0.4906 | 0.9233 | — | 0.9012 | — | **0.0928** | 24.17 |
| `void`（初版） | 0.7135 | — | — | 0.1194 | — | — | 0.2074（崩坏） | 23.76 |
| `st_geom`（本报告方向） | 0.7221 | 0.4919 | 0.9359 | 0.1092 | **0.9771** | 0.7034 | 0.1324（变差） | 24.32 |

**结论**：
- 纯票置信度（`soft`、`confidence`）**不能**减少孤立高斯：`confidence` 的 3D 投票一致度最高（0.9746），但孤立比例反而略升（0.1132）。说明"投票一致"不等于"空间上不孤立"。
- `st`（share + margin + boundary + temporal）是目前唯一真正降低孤立比例的模式：0.1106 → 0.0928（-16.1%），代价是 mIoU 略降。
- **`st_geom`（本次）**：3D 投票一致度最高（0.9771）、匹配 mIoU 与 PSNR 也回升（0.7221 / 24.32），
  但 **孤立比例反而升到 0.1324**，比 `st`（0.0928）和基线（0.1106）都差。

> **关于 `st_geom` 的关键教训（务必传给下一台机器的 agent）**：
> 投票一致度高 ≠ 空间上不孤立。几何因子 `g` 是乘在"权重"上的，它抑制了浮点的实例损失，
> 但**没有抑制浮点的不透明度**：浮点仍然被渲染、仍在致密化中生长，只是不再被 ID 拉向物体，
> 于是它们自由漂移、在 10-NN 邻域里更"孤立"。这与 `confidence` 模式的结论一致。
> 因此下一步必须把几何信号作用到**不透明度/致密化**（见 §7 第 5 条），而不只是监督权重。

---

## 3. 当前方向：`st_geom`（对 `st` 的改进）

### 3.1 与 void 思路的区别
- **void**：在输出空间里开一个"弃权"洞，硬性把不可信点踢出 256 类 → 造成前景空腔与断裂。
- **`st_geom`**：保持闭合的 256 类空间（2D 渲染/前景掩码没有洞），只把不可信度表达为**软权重**。
  不可信点仍然参与渲染，只是几乎不获得实例监督。

### 3.2 五个可靠度因子
对每个高斯，先做多视角投影投票得到票分布 `dist`（N×256），然后计算：

1. `share`：winning vote 占比。
2. `margin`：top1 − top2 票占比差。
3. `boundary`：**多视角边界距离**（对投影到的多个相机取平均，而不是只用第一个相机）。
4. `temporal`：跨帧一致性（3×3 邻域同 ID 比例）。
5. `geometric`（新增，权重 `w_geometric=2.0`）：3D 距离骨架的软可靠度。对投票类别 C，用该类的**高置信点集**建 `cKDTree`，取最近距离 `d_body`：
   \[
   g = \mathrm{clip}\left(1 - \frac{d_{\text{body}} - d_{\text{thresh}}}{d_{\text{scale}}}, 0, 1\right)
   \]
   关键设计点：**没有高置信骨架的类别给 0.35 而不是 0**（避免 void 式的整体丢弃）。
   最终 `rel = rel * g^(2*w_geom/Σw)`，对浮点是**乘性抑制**，对物体本体几乎无损。

### 3.3 低置信策略
`low_conf_policy = weak`，但 `weak_weight` 由 0.3 降到 **0.15**，并再乘 `0.2 + 0.8*g`，使弥散浮点连"弱票"目标也拿不到。

### 3.4 致密化后刷新（关键）
`reliability_refresh_iter = 2000`（即 `densify_until_iter` 结束时的步数）：
在致密化完成后，对最终 ~48 万个高斯**重新做多视角投票和全部可靠度计算**，
避免 ~44 万 split/clone 子点继承过时的 5 万点投票。

### 3.5 显存优化（训练与共享 GPU 共存所必需）
- 2D 物体 CE 按行分块；3D 投票 CE 按点分块（每块 65536）。
- 3D 平滑正则先随机子采样 `reg3d_max_points` 再送分类器。
- 相机图像与掩码在可靠度计算后**卸载到 CPU**（`CAM_DEVICE=cpu`），每步按需搬运。
- 分配器使用 `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` 缓解碎片。

---

## 4. 断点续训、断连不中断与显存自适应

`tools/queue_train_adaptive.sh` 是后台守护脚本，配合 `tools/launch_detached.sh`（`nohup setsid`）：

- **SSH 断开不中断**：`setsid` + `nohup`，与终端会话完全脱离。
- **自动续训**：每次重启自动寻找最新的 `chkpnt*.pth` 并用 `--start_checkpoint` 恢复。
- **显存自适应**：轮询各 GPU 空闲显存，动态抬高 budget（上限 `--grow-to`），在 GPU 释放后自动换到更空闲的卡 / 更大预算。
- **OOM 自动重试**：失败后 30s 重试，从最近 checkpoint 继续。

启动示例（本次实际使用）：

```bash
tools/launch_detached.sh logs/3scene/launcher_st_geom.log \
  tools/queue_train_adaptive.sh \
  -s data/lerf/figurines -m output/lerf/figurines_vote_st_geom \
  --config_file config/gaussian_dataset/train_vote_st_geom.json \
  --train_split --eval --iterations 30000 \
  --min-free-mib 9000 --grow-to 18000 --ckpt-every 2000 --poll 60
```

---

## 5. 代码改动清单（本次会话）

| 文件 | 改动 |
|---|---|
| `utils/vote_reliability.py` | 新增 `multi_view_boundary_distance`、`body_geom_reliability`；`compute_reliability` 增加 `geometric` / `w_geometric`；weak 策略乘几何因子 |
| `train.py` | `vote_mode` 支持 `st_geom`；抽成 `refresh_vote_reliability()` 闭包；迭代 2000 处刷新；分块 2D/3D CE；3D 正则预采样；相机 CPU 卸载；显存缓存清理 |
| `arguments/__init__.py` | 新增 `w_geometric`、`reliability_refresh_iter`、`boundary_max_cams`、`geom_*`、`vote_temperature`；`data_device` 支持 `CAM_DEVICE` 环境变量 |
| `config/gaussian_dataset/train_vote_st_geom.json` | `st_geom` 训练配置 |
| `tools/queue_train_adaptive.sh` | 显存自适应、断点续训、OOM 重试的守护脚本 |
| `tools/launch_detached.sh` | `nohup setsid` 脱离终端启动 |
| `viewer.py` | 下拉框加入 `vote_st_geom` |

---

## 6. 当前进度

- [x] `st_geom` 实现完成（多视角边界、骨架距离、致密化后刷新、低置信抑制、分块省显存）。
- [x] 断连不中断 + 显存自适应启动脚本完成。
- [x] 训练跑完 30000 步：`output/lerf/figurines_vote_st_geom/`（`chkpnt30000.pth`、`point_cloud/iteration_30000`）。
  - 迭代 2000 刷新日志：285705/482015 高斯被监督（59.3%），平均 winning share 0.76，平均可靠度 0.48，平均几何因子 0.70。
- [x] 对原始 `object_mask` 的统一评估已完成：`output/eval_st_geom_rawgt.json`（日志 `logs/3scene/eval_st_geom_rawgt.log`）：
  - matched mIoU 0.7221 / strict 0.4919 / fg recall 0.9359 / bg FP 0.1092 / PSNR 24.32
  - 3D vote acc 0.9771 / macro-F1 0.7034 / **isolated_fraction 0.1324**
- [x] 结论：`st_geom` 提高了投票一致度和 2D 精度，但**没有降低孤立比例**（见 §2 的教训框）。
  这说明"只改监督权重"已经到瓶颈，下一步应让几何信号直接作用于不透明度/致密化。

---

## 7. 接下来的探索方向（给下一台服务器上的 agent）

1. **几何信号作用于不透明度**（最高优先）：在致密化结束（iter 2000）后用 `g` 对浮点做 opacity 衰减 /
   直接 prune（例如 `g < 0.2` 且 `d_body > thresh` 的点不透明度 ×0.1），把"软抑制"变成"几何清理"，
   再看 `isolated_fraction` 与 mIoU 是否同时改善。
2. **可靠度刷新时机**：对比只在 2000 刷新、在 7000/15000 再刷新一次、以及每 N 步刷新（刷新成本 vs 收益）。
3. **`w_geometric` 调参**：1.0 / 2.0 / 3.0 扫描；`geom_dist_thresh` / `geom_dist_scale` 也需扫描。
4. **无骨架类别的 0.35 兜底**：尝试 0.2 / 0.5，或改成按类内高置信点数量自适应。
5. **与连通性清理对比/组合**：接入已有 prune 逻辑，验证是否与 `st_geom` 互补。
6. **多场景泛化**：`ramen`、`teatime` 上复跑，确认不是 figurines 过拟合。
7. **评估纪律**：每轮评估必须对原始 `object_mask`，并同时报告 mIoU 与 `isolated_fraction`，
   避免"孤立率降了但物体被掏空"或"投票一致但浮点更多"的假优化。
8. **回退参考**：若 `st_geom` 继续不理想，`st`（0.0928）仍是最佳孤立比例基线。

---

## 8. 环境与复现

- 代码：REALM-Code（基于 Gaussian-Grouping）
- Python 环境：`/data/conda_envs/gaussian_grouping`（torch 2.0.1+cu118，GPU RTX 4090）
- 数据：`data/lerf/figurines`（`images/`、`sparse/`、`object_mask/`、`object_mask_canonical*`）
- 依赖子模块：`submodules/diff-gaussian-rasterization`、`submodules/simple-knn`

### 常用命令
```bash
# 训练（断连不中断 + 显存自适应）
tools/launch_detached.sh logs/3scene/launcher.log tools/queue_train_adaptive.sh \
  -s data/lerf/figurines -m output/lerf/figurines_vote_st_geom \
  --config_file config/gaussian_dataset/train_vote_st_geom.json \
  --train_split --eval --iterations 30000 --min-free-mib 9000 --grow-to 18000

# 统一评估
CAM_DEVICE=cpu python tools/eval_3scene.py \
  --models st_geom=output/lerf/figurines_vote_st_geom:30000 \
  --out output/eval_st_geom_rawgt.json --object-path object_mask

# Viewer
python viewer.py -m output/lerf/figurines --port 7860
```

> 注意：`output/` 下的模型权重体积较大，迁移前请确认是否要随仓库一起提交（建议用 git-lfs 或单独传输）。
