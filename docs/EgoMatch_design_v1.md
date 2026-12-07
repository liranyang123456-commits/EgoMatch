# EgoMatch 完整方案与系统架构设计（v1.0）

> **已废弃（2026-12-03）**：本文件描述的是 Swin 版 `EgoDec` 与两阶段分辨率方案，其中的架构、显存数字、延迟目标
> 和部分先导实验表述已过时。现行方案见 [`EgoMatch_design_v2.md`](EgoMatch_design_v2.md)。保留本文件仅供追溯。

- **题目**：*EgoMatch: Decoupling Camera Ego-Motion for Generalizable Feature Extraction and Matching*
- **目标期刊**：**IEEE Transactions on Image Processing (IEEE TIP)**
- **目标算力**：云端单卡 **NVIDIA A100 80GB**（`bf16` + TF32，自动探针吃满 ~92% 显存）
- **代码仓库**：`J:\ego_feature_matching\egomatch`（核心骨架已完成本地 23 项单测、2 套烟雾训练与零重训探针验证）
- **版本日期**：2026-12-03

---

## 1. 论文定位、核心主张与 TIP 审稿防线

### 1.1 问题本质与核心洞察
现代学习型局部特征提取与匹配器（SuperPoint+LightGlue、XFeat、EfficientLoFTR、UFM、RoMa v2）本质上在用**单一视觉骨干同时吸收两类性质截然不同的像素位移**：
1. **全局低自由度刚体相机自运动** $\mathbf{f}_{\text{ego}}(\mathbf{R},\mathbf{t},D)$（由 6-DoF 位姿和场景深度决定，低秩、几何可解析、大跨度/大滚转角下主导外观形变）；
2. **局部视差残差与非刚性/独立目标运动** $\mathbf{f}_{\text{res}}$（由深度不连续、动态前景或软组织形变引起）。

将两者混在一起学习，会导致三个已被实证的系统性失效：
- **大平面内旋转/大基线坍塌**：XFeat / ELoFTR 在 $\ge 60^\circ$ roll 下匹配召回率跌至 $<10\%$；
- **像素域硬 warp 破坏亚像素与稠密匹配器**：直接对 RGB 做 6-DoF warp 会引入双线性重采样模糊、深度空洞与共视裁切，反而使强稠密匹配器 UFM-Base 在 TUM stride-45 上 Pose AUC@20 从 `86.77` 暴跌至 `77.04`；
- **无门控的错误先验有害**：当粗先验误差大或仅用旋转单应性应对环绕平移（旋转-视差抵消）时，盲目引导显著劣于原始匹配（配对符号检验 $p=0.0025$）。

### 1.2 面向 IEEE TIP 的核心主张（Claims）
针对 IEEE TIP 看重**清晰的图像/特征域建模、严格的不确定度与几何推导、跨范式普适性及充分消融**的特点，本文收敛为三条可被严格证伪与验证的核心主张：
1. **解耦即插即用范式（Coordinate/Feature-Space Ego-Decoupling）**：不修改 RGB 像素、不破坏匹配器原始特征锐度，而是由轻量级通用解耦前端 `EgoDec` 预测层级化相机自运动先验 $(\hat{\mathbf{H}}, \hat{\mathbf{R}}, \hat{\mathbf{t}}, \hat{\mathbf{f}}_{\text{ego}}, \hat{\sigma}^2, g)$，并在**特征金字塔域规范化**与**匹配器注意力坐标域偏置**两处注入先验，使匹配器聚焦于低幅度残差 $\Delta\mathbf{p} = \mathbf{p}_1 - \mathcal{W}_{\text{ego}}(\mathbf{p}_0)$。
2. **坐标域不确定度门控偏置显著优于像素域硬 Warp**：在同等先验误差下，高斯坐标域注意力偏置避免重采样失真且容错半径更大；结合由单应性内点率与位姿求解器正规矩阵逆协方差导出的双门控 $g\in[0,1]$，先验可靠时获得显著增益，不可靠时平滑退化为原匹配器（保证最坏情况不退化）。
3. **跨稀疏/半稠密/稠密与刚体/动态/非刚性场景的统一泛化**：同一解耦前端在静态户外（MegaDepth-1500）、室内弱纹理（ScanNet-1500）、大滚转极端视角（HPatches & Roll-Stress）、动态前景（TUM/Bonn Dynamic）及非刚性内镜形变（EgoDeform）上，同时提升关键点匹配（SP+LightGlue / XFeat）、半稠密匹配（ELoFTR）并输出动静态刚体权重。

### 1.3 必须提前筑牢的 5 条 TIP 审稿防线
| 审稿质疑点 | 防线设计与必做实验 |
|---|---|
| “这不是鸡生蛋问题吗？能估计位姿就不需要匹配了。” | 展示**粗先验充分包络（Coarse Tolerance Envelope）**：实测 $\pm 15^\circ$ 粗误差或 3–4 px 噪声先验即可将大旋转召回率从 $<5\%$ 拉升至 $72\text{--}100\%$、将 ELoFTR AUC@5 从 `27.52` 拉至 `42.88`（$p=0.016$）；`EgoDec` 只需低分辨率（1/16 全局关联）粗估计（目标 $<10\text{--}15\text{ ms}$），无需亚像素精匹配。 |
| “与 ASIFT / Steerers / SE2-LoFTR 等旋转等变方法有何本质区别？” | 旋转等变方法只解决 $SO(2)$ 平面内旋转，无法利用 6-DoF 视差几何，也不能区分相机运动与动态物体；`EgoMatch` 在 6-DoF 位姿+深度流与动静态解耦上统一处理，并在 MegaDepth/ScanNet/TUM-Dynamic 与 Steerers / SE2-LoFTR / SIFT→H→Warp 自举直接对比。 |
| “强稠密匹配器（RoMa v2 / UFM）本来就强，增益是否微乎其微？” | 诚实报告常规小视角下对 RoMa v2 / UFM 的边际增益，并将对比维度扩展到：**极端滚转角（60–180°）**、**动态前景刚体过滤**、**延迟-精度帕累托前沿**（轻量级匹配器 + EgoDec 逼近重型基础模型精度但快 3–5×）。 |
| “动态/非刚性场景真值稀缺，如何避免只在合成数据有效？” | 采用真实静态（MegaDepth/ScanNet）+ 真实动态 RGB-D（TUM `freiburg3_walking_*` + Bonn Dynamic）+ 高保真非刚性仿真（EgoDeform）三层评测，并区分主指标（相对位姿 AUC、H-Acc、真实动态静态外点率）与仿真指标（MMA/EPE）。 |
| “之前的 Oracle 对比存在循环性。” | **彻底淘汰 Oracle 上界作为主结论**：仅将 Oracle 作为理论天花板参考，全部主表采用无真值泄漏的端到端预测 `EgoDec`（及对照基线 SIFT→H、MASt3R-pose 先验），且所有核心对比报告**逐对配对符号检验 $p$ 值**。 |

---

## 2. 前期验证实验的真实结论与方法学修正

本节严格区分**已获统计支持的发现**与**前期实验中发现的方法学陷阱**（详细数据存 `J:\ego_feature_matching\results\exp1..4_*.json`）。

### 2.1 Exp1–Exp3（RGB 硬 Warp 探底）关键数据与局限
- **Exp1（TUM `freiburg1_desk`，45 对，stride 15/30/45）**：
  - Stride-45 Pose AUC@5/10/20：XFeat `0.00/7.75/23.74` → 6-DoF GT `25.68/40.61/63.69`；XFeat* `3.96/16.63/29.94` → `31.37/55.20/74.04`；SP+LG（全 stride）`32.54/58.44/75.71` → `42.61/69.20/84.52`；ELoFTR（stride-45）`20.55/42.75/57.74` → `31.45/56.70/78.36`。
  - **反例（关键转折点）**：UFM-Base 在 stride-45 上由 `47.64/73.53/86.77` **跌至** `37.23/60.45/77.04`（RGB 6-DoF warp 破坏了 UFM）。
- **Exp2（HPatches 0–180° Roll 压力测试）**：
  - 90° 滚转下，引入 $\pm 15^\circ$ 噪声的粗解耦仍可将 XFeat 从 `0.2%` 拉至 `71.8%`，SP+LG `3.2% → 98.8%`，ELoFTR `0.4% → 99.7%`，UFM `79.4% → 100.0%`；HPatches `v_*` 相似变换解耦使 XFeat H-Acc@3px 从 `60% → 73%`。
- **Exp3（EgoDeform 非刚性内镜 + 现有 EgoRecon-XL 审计）**：
  - GT 6-DoF 使 XFeat* MMA@3 `51.70% → 64.66%`，SP+LG `5.00% → 21.56%`，ELoFTR 旋转误差 `0.63° → 0.34°`。
  - **EgoRecon-XL 权重不可直接复用**：实测 v2/v3 checkpoint 单步预测旋转仅 `0.0087°`（GT `0.2815°`），平移 `0.0092 mm`（GT `0.1815 mm`），约占真值 3–5%；大基线直接推理同样坍塌（8.45° GT → 0.01–0.04°），且零样本迁移 TUM 等价于无解耦。因此**复用其可微 LM 位姿求解器思想与 EgoDeform 数据，绝不复用其权重或 radius=4 局部相关前端**。

### 2.2 Exp4（ELoFTR 零重训坐标域偏置探针，45 对 TUM）——决定架构走向的核心证据
在不重训 ELoFTR 权重的前提下，将不同精度先验以两种方式注入：（a）RGB 硬 warp；（b）粗匹配相似度矩阵上的高斯坐标域注意力偏置（`egomatch/conditioning/eloftr.py`）。先验在可靠深度区域（5×5 邻域深度极差 $\le 5\%$）的真实误差为：`n3` EPE `3.63 px`（77.3% $\le 5$ px）、`n8` EPE `9.87 px`（18.1% $\le 5$ px）、`rot`（纯旋转无平移）EPE `180 px`（0% $\le 5$ px）。

| 实验臂（ELoFTR 零重训） | 全 stride AUC@5/10/20 | Stride-45 AUC@5/10/20 | MMA@5 | 内点数 | 相对 `raw` 配对符号检验（N=45） |
|---|---|---|---|---|---|
| `raw`（无先验） | 27.52 / 50.52 / 67.35 | 20.55 / 42.75 / 57.74 | 40.5% | 622 | — |
| `warp_gt`（精确 GT RGB warp） | 33.86 / 61.07 / 79.22 | 31.45 / 56.70 / 78.36 | 46.1% | 763 | 28/45 优（**$p=0.135$，未达显著**） |
| **`bias_n3`（3.6 px 噪声 + 坐标域偏置）** | **42.88 / 68.12 / 83.05** | **44.81 / 68.53 / 80.93** | **47.2%** | **740** | **31/45 优（$p=0.016$，中位 R 误差 1.06°）** |
| `warp_n8`（9.9 px 噪声 + RGB warp） | 20.80 / 40.05 / 61.36 | 24.01 / 41.76 / 58.57 | — | 181* | 30/45 劣（**$p=0.036$，显著变差**） |
| `bias_n8`（9.9 px 噪声 + 坐标域偏置） | 30.64 / 56.92 / 76.10 | 33.05 / 61.11 / 77.22 | — | — | 27/45 优（$p=0.23$，显著优于 `warp_n8`） |
| `bias_rot`（纯旋转无门控偏置） | 17.11 / 36.46 / 54.78 | — | — | 439 | 33/45 劣（**$p=0.0025$，显著伤害**） |

*注：`warp_n8` 相对 `raw` 内点数减少 441，总匹配 608。直接两两配对符号检验：`bias_n3 > warp_n3`（33/45, **$p=0.0025$**），`bias_n8 > warp_n8`（34/45, **$p=0.0008$**），甚至有噪声的 `bias_n3 > warp_gt`（31/45, **$p=0.016$**）。

**三条直接决定系统设计的硬结论**：
1. **坐标域偏置全面碾压 RGB 硬 warp**：即使带 3.6 px 噪声的坐标域偏置也显著胜过零噪声 GT RGB warp（$p=0.016$），在 9.9 px 大噪声下 RGB warp 崩溃（$p=0.036$ 变差）而坐标域偏置仍正向提升。
2. **不确定度门控是刚需，不是锦上添花**：无门控的错先验（`bias_rot`）以 $p=0.0025$ 显著破坏匹配，必须由前端输出可靠门控 $g$ 压制错误偏置。
3. **方法学自纠**：Exp1 中看似巨大的“GT RGB warp 提升 ELoFTR”在逐对符号检验中并不显著（$p=0.135$）；且 TUM 存在 Kinect 深度噪声、RGB-深度时间差、深度边界最近邻流离散化以及样本量小（45 对）四大局限，必须在云端 S0 阶段扩容复核并验证**旋转-视差抵消假说**（环绕运动中平移视差部分抵消旋转位移，仅消旋转反而拉大表观光流）与 **UFM warp 掉点归因**。

---

## 3. 问题形式化与统一几何约定

所有代码（`egomatch/geometry.py`、`data/augment.py`、`decoupler.py`、`conditioning/`）严格遵守以下单一约定，杜绝符号翻转：

1. **像素中心坐标系**：像素 $(u,v)$ 中心位于整数格点 $u\in\{0,\dots,W-1\},\,v\in\{0,\dots,H-1\}$。
   - 对步长 $s$ 下采样特征图，第 $(i,j)$ 个网格中心映射回原图像素坐标为：
     $$p_{i,j} = \bigl((j+0.5)s - 0.5,\; (i+0.5)s - 0.5\bigr)$$
   - 在原图尺寸 $(H,W)$ 下用 `F.grid_sample(..., align_corners=False)` 采样任意 $s\times$ 下采样特征图在原图坐标 $q=(u,v)$ 处的值时，归一化采样坐标恒为：
     $$\tilde{u} = \frac{2u + 1}{W} - 1, \qquad \tilde{v} = \frac{2v + 1}{H} - 1$$
2. **相对位姿与投影**：$\mathbf{T}_{0\to 1} = [\mathbf{R}\mid \mathbf{t}]$ 满足 $\mathbf{X}_B = \mathbf{R}\mathbf{X}_A + \mathbf{t}$。
   - MegaDepth 索引存 `world-to-camera`，故 $\mathbf{T}_{0\to 1} = \mathbf{T}_1 \mathbf{T}_0^{-1}$；
   - ScanNet 索引存 `camera-to-world`，故 $\mathbf{T}_{0\to 1} = \mathbf{T}_1^{-1} \mathbf{T}_0$。
3. **三层级相机自运动先验**：
   - 给定图像 $I_A, I_B$ 与内参 $\mathbf{K}_A, \mathbf{K}_B$，观测光流分解为：
     $$\mathbf{f}_{\text{obs}}(\mathbf{p}) = \mathbf{f}_{\text{ego}}(\mathbf{p}; \mathbf{R}, \mathbf{t}, D) + \mathbf{f}_{\text{res}}(\mathbf{p})$$
     其中刚体自运动流由 $\mathbf{f}_{\text{ego}}(\mathbf{p}) = \pi(\mathbf{K}_B(\mathbf{R} D(\mathbf{p}) \mathbf{K}_A^{-1}\tilde{\mathbf{p}} + \mathbf{t})) - \mathbf{p}$ 定义。
   - **L1 级（无深度单应性先验）**：$\hat{\mathbf{H}}\in\mathbb{R}^{3\times 3}$（覆盖大滚转、远景、近平面与纯旋转 $\mathbf{K}_B\mathbf{R}\mathbf{K}_A^{-1}$）；
   - **L2 级（稠密 6-DoF 刚体流 + 逐像素方差）**：$(\hat{\mathbf{f}}_{\text{ego}}, \hat{\sigma}^2(\mathbf{p}))$；
   - **L3 级（全局标量门控 + 静态刚体掩码）**：$(g\in[0,1],\, m_{\text{static}}(\mathbf{p})\in[0,1])$。
4. **OpenCV Warp 约定（已单测锁死）**：`cv2.warpPerspective(src, M, (W, H))` 接受 **源→目标** 矩阵 $\mathbf{M}$（其内部自动求逆采样），即 `dst(p') = src(M^{-1} p')`。因此：
   - 相机绕光轴滚转 $\mathbf{R}_z(\theta)$ 时，图像点由 $\mathbf{p}\mapsto \mathbf{F}\mathbf{p}$（$\mathbf{F}=\mathbf{K}\mathbf{R}_z\mathbf{K}^{-1}$），直接传入 `warpPerspective(img, F)`；
   - 将图像 $B$ 反向规范化对齐到图像 $A$ 坐标系（已知 $\mathbf{H}: A\to B$）时，传入 $\mathbf{H}^{-1}$。

---

## 4. 三模块系统架构设计

系统整体数据流如下：

```text
  (I_A, I_B, K)
       │
       ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 模块一：EgoDec 通用多尺度粗自运动解耦前端 (egomatch/decoupler.py)      │
│  1. Swin-B 多尺度编码 (1/4, 1/8, 1/16, 1/32)                          │
│  2. 1/16 全局余弦双 Softmax 关联 (4 层自/交叉注意力) → coarse flow/match│
│  3. Hartley 归一化可微 LM 单应性拟合 + 协方差 + 坍塌保护 → H, conf, σ²_H │
│  4. 置信度混合初流: flow_init = flow_H + match*(flow_c - flow_H)       │
│  5. 1/8 特征域规范化采样 f8_b(p + flow_init) + 1/4 局部相关残差流 + 深度头│
│  6. 1/8 可微加权 LM 6-DoF 位姿求解器 → (R, t, Σ_pose, flow_ego)        │
│  7. 双门控 g = min(conf/0.5, 1) · σ((10° - std_R)/5°)                 │
└──────────┬─────────────────────────────────────┬─────────────────────┘
           │  EgoPrior(flow_ego, log_var, g)     │  H / flow_ego / static
           ▼                                     ▼
┌─────────────────────────────────┐  ┌─────────────────────────────────┐
│ 模块二：规范化特征提取            │  │ 模块三：残差引导匹配与动静态解耦  │
│  • 路径 A（半稠密/稠密）：零 RGB  │  │  • 坐标域注意力偏置 B_ij(g, σ)   │
│    重采样，特征金字塔 1/8 规范化  │  │  • 预测残差 Δp = p_1 - W_ego(p_0)│
│  • 路径 B（稀疏关键点）：仅当     │  │  • 动静态刚体一致性权重 w_static  │
│    |roll|>25° & g>0.5 时对检测器 │  │  • 即插即用：ELoFTR / LightGlue  │
│    做无损去旋/反投影回原图亚像素  │  │    / UFM-RoMa + 可选 1 轮级联反馈 │
└─────────────────────────────────┘  └─────────────────────────────────┘
```

### 4.1 模块一：通用多尺度粗自运动解耦前端 `EgoDec`（已实现并单测）
实现于 `egomatch/decoupler.py`（96.8M 参数，`arch="swin_b"`，支持 `swin_t/swin_s/swin_b` 消融）：

1. **多尺度特征金字塔 `SwinEncoder`**：
   - 使用 `torchvision.models.swin_b`（默认 ImageNet-1K 预训练，输出 1/4、1/8、1/16、1/32 特征，通道 `(128, 256, 512, 1024)`）；推理/训练均兼容任意 32 整除分辨率（主训 `384×512`，消融 `256×320` 与 `512×640`）。
2. **1/16 粗全局关联 `CoarseGlobalAssociation`（彻底取代 radius=4 局部相关）**：
   - 2D 正弦位置编码 + 4 层交替自注意力/交叉注意力 `AssociationBlock`（$D=256$，8 头）；
   - **关键数值修复**：为避免 LayerNorm 后点积幅度过大导致 Softmax 饱和无梯度，相似度矩阵采用 **L2 归一化余弦相似度 / 温度 $\tau=0.1$**：
     $$S_{ij} = \frac{\langle \hat{\mathbf{f}}_i^A, \hat{\mathbf{f}}_j^B \rangle}{\tau}$$
   - 双 Softmax 匹配置信度 $P = \text{softmax}_{\text{row}}(S) \odot \text{softmax}_{\text{col}}(S)$，以锐化系数 $\gamma=2.0$ 计算 soft-argmax 粗目标坐标 $\hat{\mathbf{p}}_b^{\text{coarse}}$，同时预测 1/16 静态 logit。
3. **Hartley 归一化可微 LM 单应性拟合与协方差（`geometry.py:fit_homography`）**：
   - 选取置信度 Top-$K$（$K\le 2048$）粗匹配，先用无梯度（detached）加权 DLT 初始化，再在 Hartley 归一化坐标系中执行 3 步 Levenberg-Marquardt 高斯-牛顿优化（通过 `torch.func.vmap(jacrev)` 对对称重投影误差求解析雅可比）；
   - 由正规矩阵伪逆直接计算单应性参数协方差与逐像素预测方差 $\sigma_H^2(\mathbf{p})$；
   - **退化与坍塌双保护**：校验 4 角与中心点齐次分母同号、有限且不越界（`homography_is_well_behaved`），并检查内点空间跨度 $> 0.05\min(H,W)$ 防止退化单应性将全部点塌缩至一点获得虚高置信度；退化时平滑回退至单位阵 $\mathbf{I}$。
   - **训练稳定化（同 LoFTR）**：训练期 `detach_geometry=True` 阻断精匹配阶段反向穿过几何拟合的高曲率梯度（实测消除 $3.7\times 10^7$ 梯度尖峰），由显式单应性重投影损失直接监督粗关联与 $\hat{\mathbf{H}}$。
4. **1/8 特征域规范化 + 1/4 局部相关残差流 + 尺度无关深度头**：
   - 以粗匹配置信度融合刚体单应性流与全局粗流：$\mathbf{f}_{\text{init}} = \mathbf{f}_H + m_{\text{match}}\cdot(\mathbf{f}_c - \mathbf{f}_H)$；
   - 在 1/8 尺度将图 $B$ 特征按 $\mathbf{p}+\mathbf{f}_{\text{init}}$ 用精确 FP32 网格 `(2q+1)/W-1` 采样至图 $A$ 规范坐标；
   - `FineFlowDecoder` 在 1/8 规范化特征上计算 radius=4 局部相关（此时大旋转和大平移已被剥离，radius=4 足以覆盖残差视差与非刚性运动），上采样至 1/4 输出零初始化残差流 $\Delta\mathbf{f}_4$、逐像素对数方差 $\log\hat{\sigma}^2$、共视可见性 logit 与静态掩码 logit；
   - `DepthHead` 预测 1/4 尺度几何均值为 1 的尺度无关深度（$\log D \in [-3, 3]$ 截断，防止单像素极端深度污染位姿求解）。
5. **1/8 可微加权 LM 6-DoF 位姿求解器（`pose_solver.py`）**：
   - 继承并强化自 EgoRecon 的可微 LM 求解器：输入 1/8 池化深度、观测流、静态×可见性×精度权重与内参 $\mathbf{K}_8$；当 `H_confidence > 0.2` 时从 $\hat{\mathbf{H}}$ 提取初始旋转种子 $\mathbf{R}_0$（否则单位阵），迭代 3 步输出 $(\hat{\mathbf{R}}, \hat{\mathbf{t}})$、$6\times 6$ 正规矩阵 $\mathbf{J}^T\mathbf{W}\mathbf{J}$ 与残差方差，进而计算旋转不确定度 $\text{std}_R$ 与稠密刚体自运动流 $\hat{\mathbf{f}}_{\text{ego}}$（限幅 $\pm 2\max(H,W)$）。
6. **双因素不确定度门控 `EgoDec.gate`**：
   $$g = \text{clamp}\!\left(\frac{c_H}{0.5},\, 0,\, 1\right) \cdot \sigma\!\left(\frac{10^\circ - \text{std}_R}{5^\circ}\right) \in [0, 1]$$
   当场景无纹理、重叠极低或严重动态导致 $c_H$ 低或位姿协方差 $\text{std}_R$ 发散时，$g\to 0$，下游匹配器自动退化为原始无先验模式。

### 4.2 模块二：特征域自运动规范化提取（双路径设计）
结合 Exp1/Exp4 实证结论（RGB 硬 warp 伤害稠密匹配器但去旋对固定朝向的稀疏关键点检测器极有效），模块二按下游特征提取范式分两条严格区分的路径，**均不损失原图亚像素定位精度**：

- **路径 A（半稠密/稠密特征金字塔——ELoFTR / UFM / RoMa）**：
  - **禁止对 RGB 做硬 warp**；图像 $I_A, I_B$ 均以原始无损像素输入各自骨干网络提取特征金字塔，确保局部纹理锐度、边缘亚像素位置及 DINOv2/Conv 统计分布完全不变；
  - 仅在特征域（如 `EgoDec` 的 1/8 层或 UFM/RoMa 精细相关层）利用 `sample_flow` 按 $\hat{\mathbf{f}}_{\text{ego}}$ 在连续特征网格上做双线性规范化采样，与原特征以置信度门控残差融合：
    $$\tilde{\mathbf{F}}_B(\mathbf{p}) = (1 - \alpha(\mathbf{p}))\,\mathbf{F}_B^{\text{orig}}(\mathbf{p}) + \alpha(\mathbf{p})\,\mathbf{F}_B\bigl(\mathbf{p} + \hat{\mathbf{f}}_{\text{ego}}(\mathbf{p})\bigr)$$
    其中 $\alpha(\mathbf{p}) = g \cdot \sigma(\text{vis}(\mathbf{p})) \cdot \exp(-\hat{\sigma}^2(\mathbf{p})/\tau_\sigma^2)$。
- **路径 B（非旋转不变稀疏关键点检测器——SuperPoint / XFeat）**：
  - 稀疏 CNN 检测器（SuperPoint/XFeat）卷积核对大平面内滚转（$>25^\circ$）高度敏感，单纯坐标域匹配偏置无法救回“根本没检测到或描述子失配”的关键点；
  - 因此设计**条件触发的刚体去旋规范化**：仅当 `EgoDec` 估计的平面内滚转角 $|\hat{\theta}_{\text{roll}}| > 25^\circ$ 且门控 $g > 0.5$ 时，对 $I_B$ 施加**无深度、保角保距的纯旋转相似矩阵** $\hat{\mathbf{H}}_R = \mathbf{K}\hat{\mathbf{R}}_z\mathbf{K}^{-1}$（仅一次双三次重采样，无深度空洞、无视差畸变）提取关键点与描述子，随后通过精确逆映射 $\mathbf{p}_B = \hat{\mathbf{H}}_R^{-1}\mathbf{p}_B'$ 回到原图坐标再送入带坐标域偏置的 LightGlue；当 $|\hat{\theta}_{\text{roll}}| \le 25^\circ$ 或 $g \le 0.5$ 时完全跳过图像旋转，零额外重采样开销。

### 4.3 模块三：残差引导匹配、动静态解耦与即插即用接入
核心通用原语已实现于 `egomatch/conditioning/__init__.py`（`EgoPrior`）：

1. **坐标域不确定度加权注意力偏置**：
   对图 $A$ 中位置 $\mathbf{p}_i^A$（由 $\hat{\mathbf{f}}_{\text{ego}}$ 预测落在图 $B$ 的 $\hat{\mathbf{q}}_i = \mathbf{p}_i^A + \hat{\mathbf{f}}_{\text{ego}}(\mathbf{p}_i^A)$，局部标准差 $\sigma_i = \max(\sigma_{\min}, \exp(\tfrac{1}{2}\log\hat{\sigma}^2(\mathbf{p}_i^A)))$）与图 $B$ 候选点 $\mathbf{p}_j^B$，计算加性 logit 偏置：
   $$B_{ij} = -\text{clamp}\!\left(g \cdot \frac{\|\mathbf{p}_j^B - \hat{\mathbf{q}}_i\|_2^2}{2\sigma_i^2},\; 0,\; B_{\max}\right), \qquad B_{\max}=16.0$$
   - 对任意匹配器，将其叠加到交叉注意力或粗匹配置信矩阵：$S'_{ij} = S_{ij} + \lambda B_{ij}$（零重训时 $\lambda=1$，微调 S3 时 $\lambda$ 为逐层可学习标量，初始为 $1.0$）。
   - 该形式等价于贝叶斯最大后验（MAP）的对数高斯几何先验：方差 $\sigma_i$ 大或门控 $g\to 0$ 时 $B_{ij}\to 0$，自动退化回原匹配器。
2. **动静态刚体解耦权重**：
   对最终输出匹配对 $(\mathbf{p}_i^A, \mathbf{p}_i^B)$，计算其与刚体自运动预测的马氏一致性得分并与前端静态概率融合：
   $$w_i^{\text{static}} = \hat{m}_{\text{static}}(\mathbf{p}_i^A) \cdot \exp\!\left(-g \cdot \frac{\|\mathbf{p}_i^B - \hat{\mathbf{q}}_i\|_2^2}{2(\kappa\sigma_i)^2}\right)$$
   - 在下游位姿估计（MAGSAC / PoseLib）中，以 $w_i^{\text{static}}$ 作为采样权重或软阈值过滤动态前景/器械外点；同时保留低 $w_i^{\text{static}}$ 但高视觉置信度的匹配对作为**动态目标追踪/非刚性形变匹配**（即动静态分离而非盲目丢弃）。
3. **三类主流 SOTA 匹配器的即插即用接口**：
   - **半稠密（ELoFTR，已实现 `conditioning/eloftr.py`）**：通过 `make_ego_conditioned(matcher)` 将 `CoarseMatching` 替换为 `EgoCoarseMatching` 子类，在 1/8 粗匹配矩阵加上 `build_coarse_bias(prior, hw0_c, hw1_c, stride=8)`；精匹配窗口天然聚焦在残差 $\Delta\mathbf{p}$ 上。已验证零重训即可在 TUM 上将 AUC@5 从 `27.52 → 42.88`（$p=0.016$）。（同样机制可直接复用至 **EDM**。）
   - **稀疏关键点（LightGlue，接口定稿、云端 S3 实现）**：
     - 在每层 Cross-Attention 的 `Q K^T / \sqrt{d}` 加上由关键点坐标计算的偏置矩阵 $B_{ij}\in\mathbb{R}^{N_A\times N_B}$（HuggingFace 版可通过注册自定义 `ALL_ATTENTION_FUNCTIONS` 注入；官方 `cvg/LightGlue` 版直接在 `CrossBlock` 注入）；
     - **实现注意**：LightGlue 自带自适应早退（depth confidence）与逐层剪枝（width pruning），注入偏置时需在每层同步按存活关键点索引切片 $B_{ij}$，或在微调期临时关闭剪枝以稳定梯度；同时将预测残差特征 $(\hat{\mathbf{q}}_i - \mathbf{p}_j^B)/\sigma_i$ 作为轻量级 MLP 边特征（可选 S3 消融）。
   - **稠密基础模型（UFM / RoMa v2，接口定稿、云端 S3 实现）**：
     - **首选实例化 UFM（BSD-3 许可，代码与权重已在本地跑通）**，RoMa v2（MIT 许可）作为冻结强基线与附加验证；
     - 在 UFM 的 ViT/Transformer 解码层交叉注意力或粗流相关性上加性注入 $B_{ij}$，并利用 `EgoPrior` 对输出的稠密流做不确定度加权残差精修，彻底规避 Exp1 中 RGB 硬 warp 导致的 UFM 掉点。
4. **可选 1 轮级联几何反馈（S4 消融项）**：
   - 利用匹配器输出的高置信静态匹配对（权重 $w_i^{\text{static}}$）替代粗匹配，重新触发 1 次轻量级可微 LM 求解（$<1\text{ ms}$）更新 $(\hat{\mathbf{R}}, \hat{\mathbf{t}}, \hat{\mathbf{f}}_{\text{ego}})$ 并反哺精匹配与刚体过滤；S4 专门消融 0 轮 vs 1 轮级联的精度-延迟收益。

---

## 5. 损失函数、防梯度爆炸机制与训练课程

### 5.1 统一尺度目标构造（`egomatch/losses.py:make_targets`）
为使 MegaDepth（SfM 任意尺度）、ScanNet/TUM（米）、EgoDeform（毫米）在同一批次内无冲突混训：
- 对每个样本将图 $A$ 有效深度除以均值 $\bar{D}_A$，同步将平移缩放 $\tilde{\mathbf{t}} = \mathbf{t}/\bar{D}_A$，使所有数据集落在均值深度为 1 的统一无量纲尺度；
- 对提供完整观测流的数据源（`has_flow=1`，如 EgoDeform），跳过由刚体深度推导的图 $B$ 深度一致性检查，直接监督 `observed_flow` 并在 `static0` 掩码上监督 `ego_flow`；
- 即使全动态/纯组织形变样本（相机静止、`static` 像素很少），只要有效观测像素 $>200$ 仍监督相机位姿（学习输出单位位姿，避免静态偏置）。

### 5.2 多任务损失与稳定化设计（已本地验证梯度受控）
总损失 $\mathcal{L} = \sum_k w_k \mathcal{L}_k$（具体默认权重见 `losses.py`）：

| 损失项 | 默认权重 $w_k$ | 数学形式与稳定化细节 |
|---|---|---|
| `observed` | `1.0` | Charbonnier 鲁棒流误差 $\sqrt{\|\hat{\mathbf{f}}_{\text{obs}} - \mathbf{f}_{\text{obs}}\|^2 + 0.1^2} - 0.1$（有效共视区） |
| `ego` | `1.0` | Charbonnier 鲁棒流误差（仅静态刚体共视区） |
| `coarse` | `1.0` | LoFTR-style 1/16 双 Softmax 交叉熵，高斯容忍核 $\sigma = 0.8\times 16 = 12.8\text{ px}$ |
| `depth` | `0.5` | 1/4 尺度去均值尺度无关对数深度 L1 误差，$\log D$ 截断于 $[-3, 3]$ |
| `static` | `0.2` | 静态/动态二分类 BCE（仅在批次内同时含静态与动态像素时激活，防止刚体数据淹没） |
| `visibility` | `0.1` | 共视可见性二分类 BCE |
| `rotation` | `0.1` | $\arccos\bigl(\text{clamp}((\text{tr}(\mathbf{R}^T\hat{\mathbf{R}})-1)/2)\bigr)$（度） |
| `translation_mag` | `0.1` | 相对平移幅值 L1：$|\|\hat{\mathbf{t}}\|-\|\mathbf{t}\|| / \max(\|\mathbf{t}\|, 0.02)$，限幅 `10.0`（避免 $\log$-ratio 在 $\|\hat{\mathbf{t}}\|\to 0$ 时梯度无穷） |
| `translation_dir` | `0.05` | 基线 $\|\mathbf{t}\|>0.02$ 样本的余弦角误差（度） |
| `variance` | `0.05` | 高斯 NLL $\tfrac{1}{2}(e^{-\log\hat{\sigma}^2}\cdot \text{clip}(\|\text{detach}(\mathbf{e}_{\text{obs}})\|^2, 200^2) + \log\hat{\sigma}^2)$（**必须 detach 残差并截断 200 px**，实测此举将训练初期 $1.4\times 10^7$ 梯度爆炸压降至可控范围） |
| `homography` | `0.05` | 1/16 静态网格中心经 $\hat{\mathbf{H}}$ 映射的 Charbonnier 误差 |

### 5.3 两阶段退火课程与精确几何相机 Roll 增强
- **教师引导与深度退火（`train_decoupler.py`）**：
  - Step `1–5,000`：向单应性拟合传入真值 1/16 粗目标（`teacher_steps=5000`），避免初期随机粗匹配导致 1/8 规范化全乱；
  - Step `1–20,000`：向 6-DoF LM 求解器传入真值尺度无关深度（`gt_depth_steps=20000`），随后无缝切换为 `DepthHead` 预测深度；
  - 优化器：AdamW（`weight_decay=0.01`，梯度裁剪 `1.0`），Swin 骨干学习率 `0.5×lr`（`5e-5`），其余模块 `lr=1e-4`，2,000 步线性预热 + 余弦退火至 `0.05×lr`。
- **相机 Roll 精确几何增强（`data/augment.py:RollCamera`）**：
  - 真实视频/SfM 数据几乎不含大滚转角，但评测与实际部署常遇极端滚转。训练时以 `prob=0.5` 对图 $A, B$ 独立施加 $[-180^\circ, 180^\circ]$ 随机平面内滚转（否则 $[-5^\circ, 5^\circ]$ 微扰），同步精确更新图像、深度、有效掩码、静态掩码、观测光流与相对位姿 $\mathbf{T}'_{0\to 1} = \mathbf{T}_{R_b}\mathbf{T}_{0\to 1}\mathbf{T}_{R_a}^{-1}$。本地单测已验证增强后 GT 流与位姿一致性 `p99 < 0.1 px`。

---

## 6. 数据集与 IEEE TIP 评测基准方案

### 6.1 混合域训练集配比（Stage S1）
| 数据集 | 领域特性 | 建议采样权重 | 规模与云端准备要点 |
|---|---|---|---|
| **MegaDepth（训练场景）** | 户外大基线、强光照/尺度变化、刚体 | `0.40` | 按 LoFTR 索引；**强烈建议预处理缩放到长边 640 px 存本地 NVMe**，否则 CPU 解码 2K JPEG 会让 A100 80GB 饿死 |
| **ScanNet（训练场景）** | 室内弱纹理、大视角平移、刚体 | `0.30` | 需签署官方 ToS；与 MegaDepth 互补室内外域 |
| **TUM RGB-D Dynamic / Bonn Dynamic** | 真实室内动态行人/物体 + 精准位姿 | `0.15` | 提供真实动态前景掩码（或用光流-刚体流残差生成伪动态标签），教会静态头识别非刚体 |
| **EgoDeform（stride-16）** | 软组织非刚性形变 + 器械 + 精确相机/组织流分解 | `0.15` | 本地已有 191 场景（`H:\ego_motion_re3D_data\training_pairs\expanded_v2_stride16`），同步上云 |
| *TartanAir / PointOdyssey（可选扩展）* | *极端无人机滚转 / 长程动态跟踪* | *可选 0.10* | *若 S2 检查发现极端 pitch/roll 或动态泛化不足再补入* |

### 6.2 IEEE TIP 完整评测基准矩阵
1. **MegaDepth-1500（户外相对位姿，标准协议）**：Pose AUC@5°/10°/20°（MAGSAC/PoseLib 本质矩阵估计），检验常规宽基线不降反升与延迟开销。
2. **ScanNet-1500（室内弱纹理相对位姿，标准协议）**：Pose AUC@5°/10°/20°，检验弱纹理与大平移下门控鲁棒性。
3. **MegaDepth-1500-Roll & ScanNet-1500-Roll（极端滚转位姿压力基准）**：对测试对施加可控滚转分桶 $\{0^\circ, 45^\circ, 90^\circ, 135^\circ, 180^\circ\}$（精确更新 GT 位姿），展示传统与学习型匹配器坍塌而 `EgoMatch` 全角度稳定。
4. **HPatches（官方协议：57 光照 `i_*` + 59 视角 `v_*`）**：Homography Accuracy@1/3/5 px、MMA@1/3/5 px，以及 Roll-Stress 曲线。
5. **TUM RGB-D Dynamic（`freiburg3_walking_xyz/halfsphere/rpy`）+ Bonn RGB-D Dynamic**：动态场景相对位姿 Pose AUC@5°/10°/20°、动态前景外点抑制率（Dynamic Outlier Rejection Rate）、静态刚体分类 F1/AUC。
6. **EgoDeform / StereoMIS（非刚性跨域泛化）**：MMA@3/5 px、相机位姿误差、静态锚点 vs 形变区域分离度。
7. **可选进阶基准（若 TIP 审稿或篇幅允许）**：IMC-PT 2022 或 WxBS（跨天气/昼夜极端外观）。

### 6.3 对比基线与许可合规清单
- **匹配器主干**：SIFT+MNN、SuperPoint+LightGlue、XFeat / XFeat*、EfficientLoFTR、EDM、RDD、OmniGlue、LoMa、UFM-Base、RoMa v2、JamMa。
- **关键审稿必比基线（防“鸡生蛋”和“等变性”质疑）**：
  1. **经典自举基线**：`SIFT → RANSAC-H → Warp → Matcher`（验证 `EgoDec` 优于经典几何预对齐）；
  2. **旋转等变基线**：ASIFT、Steerers（CVPR 2024）、SE2-LoFTR（CVPR 2023）；
  3. **3D 基础模型先验基线**：MASt3R / DUSt3R 粗位姿先验接入同类偏置接口（对比精度与推理耗时，凸显 `EgoDec` 的 $<15\text{ ms}$ 轻量优势）。
- **开源许可注意**：RoMa v2（MIT）、UFM（BSD-3）、XFeat/LightGlue/RDD/EDM（Apache-2.0）、LoMa（MIT）均可安心对比与集成；**ELoFTR** 2026 年协议为 Project Registration License v1.0，**SuperPoint 权重**为 Magic Leap 非商许可——学术论文对比与代码引用合法，但发布 EgoMatch 开源仓库时不要打包其权重文件，改用脚本指引用户自行下载。

### 6.4 必需消融实验清单（支撑 TIP 深度分析）
1. **先验充分包络曲线**：合成控制先验误差（0、2、5、10、20 px / 0°–45°）下 RGB warp vs 坐标域偏置 vs 带门控坐标域偏置的性能曲线；
2. **解耦注入方式对比**：无先验 vs RGB 硬 warp vs 仅特征域规范化 vs 仅坐标域偏置 vs 完整 EgoMatch（特征规范化 + 坐标偏置 + 门控）；
3. **门控机制消融**：无门控 vs 仅 $c_H$ 门控 vs 仅位姿协方差 $\text{std}_R$ 门控 vs 双门控（重点看动态/极端低重叠失败案例的退化保护）；
4. **前端容量与延迟-精度权衡**：`swin_t` vs `swin_s` vs `swin_b`，以及有/无 1/16 全局关联、有/无 6-DoF LM 求解器（仅 $\hat{\mathbf{H}}$ vs 完整 6-DoF 流）；
5. **级联反馈消融**：0 轮 vs 1 轮匹配→位姿反馈；
6. **端到端耗时与显存分解**：分模块 ms 级统计（A100 与消费级 GPU 双表报告）。

---

## 7. A100 80GB 显存吃满策略与分阶段训练计划

### 7.1 实测显存模型与 A100 80GB 预算标定
已在本地 RTX 2080 Ti（11.0 GiB，FP32，无梯度检查点，`EgoDec` swin_b 96.8M 参数）用真实训练步实测：
- `256×320`（`tools/find_max_batch.py` 实测）：`batch=1` 峰值 `2.07 GiB`（5.8 pairs/s），`batch=2` `3.17 GiB`（9.0），`batch=4` `5.23 GiB`（11.4），`batch=8` `9.65 GiB`（**占 88% 显存，13.0 pairs/s**）；
  - 线性回归得：固定常驻（权重 + 梯度 + AdamW 一二阶矩）$\approx 1.0\text{--}1.55\text{ GiB}$，边际激活 $\approx 1.08\text{ GiB/pair}$。
- `384×512`（`test_decoupler.py --measure` 实测）：FP32 边际约 `3.69 GiB/pair`（4.14 pairs/s）。

按 A100 80GB 启用 `bf16` + TF32（激活显存约为 FP32 的 `0.55–0.65×`，预留 `headroom=0.08` 即 **73.6 GiB 可用目标预算，吃满 ~92% 显存**）推算如下，**实际开机由 `tools/find_max_batch.py` 自动实测锁定，不凭估算硬编码**：

| 训练分辨率 | 估算 bf16 单对激活 | 预计 A100 80GB 最大 Batch（92% 预算） | 梯度累积 `accum` | 有效 Batch（pairs/upd） | 预计吞吐（pairs/s） | 100k 步预计时长 | 适用阶段 |
|---|---|---|---|---|---|---|---|
| `256×320` | ~0.70–0.90 GiB | **~72–96** | 1 | 72–96 | ~70–100 | ~8–11 h | 快速消融 / 架构验证 |
| **`384×512`（主训）** | **~2.1–2.3 GiB** | **~30–34** | **2** | **60–68** | **~33–50** | **~18–27 h** | **S1 主模型 EgoDec** |
| `512×640`（高分微调） | ~3.6–3.9 GiB | **~18–20** | 3–4 | 54–80 | ~18–28 | ~8–12 h（20k 步） | S1b 高分辨率精调 |

**防 CPU/I/O 瓶颈措施（吃满显存也必须吃满算力）**：
1. MegaDepth 原图动辄 1600–2400 px，在线解码会把 12 核 CPU 打满导致 GPU 利用率跌破 30%；开机后先一次性离线缩放至长边 `640 px` 存本地 NVMe SSD；
2. `DataLoader` 开启 `num_workers=12`、`pin_memory=True`、`persistent_workers=True`；
3. A100 上强制 `torch.backends.cuda.matmul.allow_tf32 = True` + `bf16`（绝不用 `fp16`，因 FP32 几何层回传半精度 token 易溢出）。

### 7.2 分阶段执行路线（S0 → S5）与硬门禁（Go/No-Go）
| 阶段 | 目标与内容 | 预计 A100 耗时 | Go / No-Go 硬门禁 |
|---|---|---|---|
| **S0：开机诊断与标定** | 跑通 `00_bootstrap.sh`（23 项单测 + bf16 验证）；用 `find_max_batch.py` 实测三档分辨率真实最大 batch；扩大 Exp4 探针至多序列 TUM 动态场景，隔离“旋转-视差抵消”与“UFM warp 掉点原因”。 | 2–4 h | 23/23 单测全过；bf16 无 NaN；确认 S0 两项诊断结论。 |
| **S1：训练通用前端 `EgoDec`** | 在 MegaDepth + ScanNet + TUM/Bonn Dynamic + EgoDeform 混训 `swin_b`（`384×512`，100k 步，自动吃满 80GB 显存）；随后 `512×640` 微调 20k 步。 | ~24–36 h | **G1**：`384×512` bf16 延迟 **$<15\text{ ms}$**（理想 $<10\text{ ms}$）；<br>**G2**：MegaDepth/ScanNet-1500 中位旋转误差 $<5^\circ$、TUM ego-flow EPE $<5\text{ px}$、Roll-90° 旋转误差 $<8^\circ$。 |
| **S2：零重训条件化验证** | 冻结 S1 的 `EgoDec`，零重训接入 ELoFTR（已实现）、LightGlue（先验偏置）、UFM；在 MegaDepth-1500 / ScanNet-1500 / Roll-Stress / TUM Dynamic 全量评测。 | 4–6 h | **G3**：零重训下至少在 Roll-Stress 与 TUM/Wide-Baseline 上对 ELoFTR/LightGlue 取得配对符号检验 **$p<0.05$ 显著提升**，且常规小视角不退化（AUC 降幅 $<0.3$）。若未过门禁，回到 S1 诊断前端精度或门控校准，**绝不盲目进入 S3**。 |
| **S3：条件化匹配器微调** | 冻结（或低学习率微调）`EgoDec`，分别训练轻量适配器 / 逐层可学习偏置权重 $\lambda_\ell$：`ELoFTR-Ego`、`LightGlue-Ego`、`UFM-Ego`（优先 BSD-3 的 UFM；RoMa v2 跑冻结基线+零重训对比）。 | ~24–36 h | 全部 3 类范式在标准基准 + 极端滚转 + 动态场景均优于各自原生版本与经典 `SIFT→H→Warp` 自举基线。 |
| **S4：级联反馈与核心消融** | 跑完第 6.4 节 6 组完整消融（前端 `swin_t/s/b`、注入模式、门控、级联 0 vs 1 轮、先验误差包络曲线）。 | ~20–30 h | 形成完整 TIP 消融表与帕累托前沿图。 |
| **S5：全量最终评测与可视化** | 固定随机种子跑全部最终表（含 MASt3R-pose、Steerers/SE2-LoFTR、RoMa v2、RDD、EDM、OmniGlue、LoMa），导出高质量定性图（光流分解、方差热力图、动静态分离、大滚转对比）。 | ~10–15 h | 全部结果可复现、统计显著性标注完整，进入论文撰写。 |

**总计单卡 A100 80GB 算力预算**：约 **85–125 GPU 小时**（约 4–5 天连续训练，含 1 次架构返工冗余）。

---

## 8. 与已有 EgoRecon-XL 资产的关系与复用边界

| 资产 | 路径 | 处理策略 |
|---|---|---|
| `DifferentiablePoseSolver` 算法思想 | `L:\ego_motion_re3D\scripts\egorecon_model.py` | **已吸收重构**至 `egomatch/pose_solver.py`（补齐尺度无关相对阻尼、$6\times 6$ 正规矩阵与协方差输出） |
| `EgoDeform` 非刚性训练对（191 场景） | `H:\ego_motion_re3D_data\training_pairs\expanded_v2_stride16` | **直接复用**，已实现 `EgoDeformPairDataset` 并完成烟雾训练验证 |
| `EgoRecon-XL` 权重（`BEST_v2/v3`） | `L:\ego_motion_re3D\checkpoints\` | **不复用**：审计确认其单步/宽基线运动预测坍塌至真值 3–5%，零样本不泛化，仅作为内镜领域历史对照基线 |
| `LocalCorrelationVolume (r=4)` 前端 | `L:\ego_motion_re3D\scripts\egorecon_xl_model.py` | **彻底废弃**：已由 1/16 全局余弦双 Softmax 关联 + 1/8 规范化后局域相关替代 |

---

## 9. 主要风险、预案与已规避的工程陷阱

### 9.1 已在本地提前扫清的 5 个高危工程 Bug（避免上云烧卡才发现）
1. **`cv2.warpPerspective` 矩阵方向反了**：Roll 增强曾把图像与位姿朝相反方向旋转，现已统一 `F = K R K^{-1}` 并经单测验证 p99 一致性 `<0.1 px`；
2. **粗匹配 Softmax 饱和死梯度**：LayerNorm 后直接点积导致梯度接近 0，改为 L2 归一化余弦相似度 / 温度 $\tau=0.1$ 后烟雾训练粗匹配损失从 `11.44` 正常下降至 `10.2`；
3. **1e7 级梯度爆炸（双源头）**：（a）反向穿过单应性拟合层 → 训练期 `detach_geometry=True` + Hartley 归一化 + 退化/坍塌保护；（b）未 detach 的方差 NLL 与平移对数比 → detach + 200 px 截断 + 相对 L1，梯度稳定受控；
4. **`EgoPrior` 广播 412 GiB 显存爆掉**：采样对数方差维度 `(B,N,1)` 误广播为 `(B,N,N)`，已修正为 `[..., 0]` 并加单测锁死；
5. **多 batch 投影与特征网格偏移**：修复了 `project()` 仅支持 `batch=1` 的广播错误与 `align_corners=False` 的 `(2q+1)/W-1` 采样公式。

### 9.2 仍存科研/工程风险与缓解预案
- **风险 1：MegaDepth/ScanNet 实际训练 I/O 成为瓶颈** → 预案：离线预缩放到长边 640 px + 本地 NVMe 缓存 + 监控 `pairs_per_s` 与 `nvidia-smi` GPU-Util。
- **风险 2：`swin_b` 1/16 全局注意力在 `512×640`（$32\times 40=1280$ tokens）延迟超 15 ms** → 预案：若 G1 延迟超标，先测 `torch.compile` + FlashAttention（PyTorch SDPA），再评估 `swin_s` 或 `1/16` 线性/窗口混合注意力。
- **风险 3：ScanNet 官网 ToS 审批延迟** → 预案：S1 先用 `MegaDepth (0.55) + TUM/Bonn Dynamic (0.25) + EgoDeform (0.20)` 启动验证，ScanNet 到位后以增量微调方式补入。
- **风险 4：相关性失败（前端与匹配器在同一困难对上同时失败）** → 预案：严格依赖双门控 $g$ 保证退化下界不低于原匹配器，并在论文中专门分析门控校准曲线（ECE / 风险-覆盖率曲线）。

---

## 10. 云端开机执行清单与待确认决策

### 10.1 云端主机开机后的一键执行顺序
1. 上传 `J:\ego_feature_matching\egomatch`（以及可选的 `scripts/exp4_conditioning_probe.py`、`H:\ego_motion_re3D_data\training_pairs\expanded_v2_stride16`）至云端工作区；
2. 执行 `bash cloud/00_bootstrap.sh /data/egomatch_work`（自动建环境、装依赖、拉基线、跑全部 23 项单测与 bf16 自检）；
3. 执行 `bash cloud/01_download_data.sh /data/egomatch_work/datasets`（拉取 MegaDepth-1500、ScanNet-1500、HPatches、TUM 动态序列，并按终端提示配置 MegaDepth/ScanNet 训练集与 Bonn Dynamic）；
4. 执行 `bash cloud/10_s0_analysis.sh /data/egomatch_work`（实测 256×320 / 384×512 / 512×640 在 A100 bf16 下的真实最大 batch 与吞吐）；
5. 执行 `bash cloud/11_train_decoupler.sh /data/egomatch_work`（自动按 92% 显存配置 `batch` 与 `accum`，启动 S1 训练并支持断点自动续训）；
6. 训练完成后执行 `bash cloud/12_eval_and_probe.sh` 检查 G1–G3 门禁，通过后进入 S3 匹配器适配微调。

### 10.2 待你确认的 4 个开放决策（已有默认推荐）
1. **稠密匹配器首选适配对象**：推荐优先适配 **UFM-Base**（BSD-3 开源干净、本地已打通代码与权重），将 **RoMa v2**（MIT）作为冻结强基线与附加零重训验证。
2. **ScanNet 训练集获取状态**：是否已有现成的 ScanNet 训练集（或需要等待 ToS 审批）？若暂无，建议 S1 先用 MegaDepth + TUM/Bonn Dynamic + EgoDeform 跑通第一版。
3. **EgoDeform 内镜数据的论文定位**：推荐在 IEEE TIP 中将其作为“**跨域非刚性形变泛化**”验证节（凸显通用性），同时保留后续单独深化一篇 MedIA / IEEE TMI 医学内镜专篇的空间。
4. **云端开机方式**：主机开机后，你是否希望我直接协助上云部署与启动 S0/S1（届时再由你授权连接方式），还是由你先手工跑完 `00_bootstrap.sh` 与数据下载？
