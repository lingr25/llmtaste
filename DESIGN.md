# LLMTaste 架构设计稿

> **目标**：为多模态聊天机器人 / AI Agent 构建一颗基于真实化学风味空间的 **「双向数字舌头」**——基于原生多模态 `Qwen3.5`（当前生产采用 **本地 M4 MPS 的 `Qwen3.5-2B` `v3_balanced`**，兼容 `4B / 9B` 一键热切），实现：
> 1. **味觉输入（尝）**：将任意化学分子、食材或混合饮品/菜品的连续风味向量投射进 `Qwen3.5` 语义空间，结合图像与对话给出带人设的细腻反馈。
> 2. **味觉输出（吐味）**：从图像、对话或想象（如“想喝草莓啵啵”“抹茶混番茄什么味”）直接输出连续风味向量，用于 **口味偏好打分、风味雷达图绘制、长期味觉记忆**，以及 **化学配方反解**（在 FEMA GRAS 食品级安全分子库中求解可饮用的香精/呈味配比）。

---

## 1. 总体架构

为彻底隔离化学编码器与 `Qwen3.5` 的依赖（避开 `OpenPOM` 所需的 `DGL / DeepChem / torch==2.4` 与新版 `transformers` 冲突），系统采用 **“两层解耦 + 纯 PyTorch 实现”** 架构：

```text
                    ┌───────────────────────────────────────────┐
                    │       Layer 1: 化学风味编码层 (Step 1)     │
                    │     (纯 PyTorch + RDKit，零 DGL/PyG)      │
                    └───────────────────────────────────────────┘
  SMILES / 分子集合 ──► POM-MPNN (256D 香气) ──┐
                   ──► Taste-MPNN (8D 基础味) ──┼──► CheMix Set-Attention ──► UnifiedFlavorVector (270D)
  物理体感标量      ────────────────────────────┘                                 ▲            │
                                                                                  │            │
                                                                 GRAS 稀疏反解    │            │ 注入 (K=8 Soft Tokens)
                                                              (NNLS / 安全配方)   │            ▼
                    ┌───────────────────────────────────────────┐                 │   ┌────────────────────┐
  图片 + 对话文本 ──►│       Layer 2: Qwen3.5 双向味觉层         │◄────────────────┘   │ TasteEncoder (MLP) │
                    │   (Qwen3.5-4B / 9B + LoRA, Step 2–3)      │                     └────────────────────┘
                    │   - 遇到 <|taste_in|>  → 替换为 Soft Tok   │
                    │   - 生成 <|taste_out|> → 取 hidden_state  │──► TasteDecoder (3-Head MLP) ──► v_hat (270D)
                    └───────────────────────────────────────────┘                                        │
                                                                                                         ▼
                                                                                     QQ 机器人：偏好度 / 雷达图 / 记忆 / 配方
```

### 为什么不直接依赖 `OpenPOM` 的 `dgl` 推理？
实测 [BioMachineLearning/openpom](https://github.com/BioMachineLearning/openpom) 绑定 `python==3.10` + `torch==2.4.0` + `dgl` + `deepchem` nightly，而 `Qwen3.5` 需要新版 `transformers` 与现代 PyTorch/CUDA。参考 [chemcognition-lab/pom-mix](https://github.com/chemcognition-lab/pom-mix)（MIT）的思路，我们使用 **纯 PyTorch（基于 `index_add_` 稀疏消息传递）+ `rdkit`** 实现 `POM-MPNN`、`Taste-MPNN` 和 `CheMix`：
* 零 C++ 扩展/wheel 冲突，Python 3.10–3.13、CPU / Apple MPS / CUDA 通用；
* 在 Colab A100/H100 上，用官方 `curated_GS_LF_merged_4983.csv` + `ChemTastesDB v2.1` + `Snitz/Bushdid/Ravia` 混合物数据训完仅需 **2–5 分钟**；
* 仍然保留可选脚本接口：若后续想直接导入 `OpenPOM` 官方 10 模型集成的 256D 离线向量表（`.npy`），只需替换特征表即可，下游 `CheMix` 与 `Qwen3.5` 完全不变。

---

## 2. 统一风味向量 Schema（Unified Flavor Vector, `270D`）

单独的嗅觉模型（POM）存在两个科学盲区：**不挥发的舌头呈味分子**（蔗糖、柠檬酸、食盐、咖啡因、EGCG）和 **物理口感体感**（温度、Q 弹嚼劲、粘稠度）。因此采用三段式连续向量，共 **270 维**（全部标准化，并配套 3 维段落存在掩码 `modality_mask`）：

| 切片范围 | 维度 | 名称 | 来源 / 含义 | 值域与归一化 |
| :--- | :---: | :--- | :--- | :--- |
| `[0 : 256]` | 256 | `aroma_pom` | 挥发性香气连续 Embedding（由 `POM-MPNN` → `CheMix` 生成，监督信号为 GS-LF 138 维香气词，含 `strawberry`, `creamy`, `milky`, `tea`, `floral`, `vanilla`, `lemon`, `cooling` 等） | L2 归一化（单位球面） |
| `[256 : 264]` | 8 | `basic_taste` | 舌头基础味觉 + 化学刺激（`sweet`, `sour`, `bitter`, `salty`, `umami`, `tasteless`, `astringent`, `pungent`） | `[0, 1]` 连续强度/概率 |
| `[264 : 270]` | 6 | `texture_feel` | 物理体感与口感（`temperature` 冷→热、`viscosity` 清爽→浓稠、`chewiness` Q弹/嚼劲、`crispness` 酥脆、`carbonation` 气泡感、`richness` 浓郁/腻感） | `[0, 1]` 连续标量（默认缺失值 `0.5` 配掩码 `0`） |

> **关键设计：缺失段掩码（`segment_mask`）**
> 当一条样本只是单分子（例如 `FlavorDB` 里的草莓酮，没有“嚼劲/温度”）或纯食材时，**绝不把缺失的 `texture_feel` 填成 0 伪装成“极冰/无嚼劲”**。
> `TasteEncoder` 实际接收 `270 + 3 = 273D`（末尾拼接 `[has_aroma, has_taste, has_texture]`，且缺失段在输入端替换为可学习的 `missing_*_emb`）；`TasteDecoder` 的损失函数也会按 `segment_mask` 只对有标注的段计算梯度。

---

## 3. 数据源与核查结论

所有数据源均为公开、可直接通过 HTTP 下载的科研数据集（无需私有爬虫）：

| 数据集 | 获取方式 / 协议 | 规模与内容 | 用途 |
| :--- | :--- | :--- | :--- |
| **OpenPOM GS-LF** | `BioMachineLearning/openpom` raw CSV / MIT | **4,983** 分子 × **138** 香气描述符 | 训练 `POM-MPNN`（256D 香气空间 + 138D 解释头） |
| **ChemTastesDB v2.1** | Zenodo `15051366` (`ChemTastesDB_database.xlsx`, 2025-03) / CC BY 4.0 | **4,078** 行（清洗去重并结合 FlavorDB 弱监督后 **3,597** 呈味分子：含 1,768 苦 / 1,405 甜 / 300 鲜 / 249 无味 / 125 酸 / 83 辣 / 69 咸 / 39 涩） | 训练 `Taste-MPNN`（8D 基础味觉头） |
| **POMMix Mixtures** | `chemcognition-lab/pom-mix` raw CSV / MIT | Snitz / Bushdid / Ravia 人类嗅觉混合物相似度评分 + SMILES 配方 | 训练 `CheMix` 混合物 Attention 融合器 |
| **Pyrfume FlavorDB** | `pyrfume/pyrfume-data` `flavordb/` / MIT | **26,078** 分子（SMILES + `Flavor Profile` + `Taste` + `Odor` 英文文本） | 扩充分子向量库 + Step 2「单分子↔描述」对齐语料 |
| **Pyrfume FEMA GRAS** | `pyrfume/pyrfume-data` `gras/molecules.csv` / MIT | **1,830** 食品级安全香精分子 | **反向化学调配的安全白名单**（过滤天然痕量有毒物如 `Styrene`） |
| **FlavorGraph** | `lamypark/FlavorGraph` `input/nodes_191120.csv`, `edges_191120.csv` / Apache-2.0 | **6,653** 食材（416 `hub`，其中 **400** 个含食品风味分子边且与主表 CID **100%** 命中）、**1,561** 食品风味分子、**35,440** 食材↔分子边、**111,355** 食材共现边 | 食材级分子聚合（如 `strawberry` 257 分子、`milk` 111 分子、`green_tea` 35 分子）；`no_hub` 食材通过共享 `ingr-ingr` 边传播 |

---

## 4. Layer 1：化学编码与“草莓啵啵”反解配方（Step 1）

### 4.1 单分子编码器
* **`MolGraphFeaturizer`**（RDKit）：将 SMILES 转为原子特征（原子序数、度数、形式电荷、杂化、芳香性、总氢数、质量、是否在环）和键特征（单/双/三/芳香键、共轭、在环、立体化学）。
* **`POMEncoder`（Edge-conditioned MPNN）**：
  * 4–5 层带残差与 LayerNorm 的消息传递 + 门控更新；
  * 双向注意力池化（Attention + Mean Readout）→ `256D` L2 归一化隐向量 `z_aroma`；
  * 线性分类头 → `138D` 香气描述符 logits（`BCEWithLogitsLoss`，带 `pos_weight` 处理类别不平衡，评估宏平均 ROC-AUC）。
* **`TasteEncoderChem`（Multi-task MPNN）**：
  * 复用相同 MPNN 骨干（或共享底层权重以提升泛化）；
  * 输出 `8D` 基础味觉概率（前 6 维直接由 `ChemTastesDB` 监督；`astringent` 与 `pungent` 结合 `FlavorDB`/`GoodScents` 文本关键词弱监督 + 核心参考分子如 EGCG、辣椒素、花椒素）。

### 4.2 混合物编码器（`CheMix`）
一杯饮品不是单分子的简单平均（0.01% 的强香分子可盖过 99% 的弱分子）：
* 输入：分子集合 `{z_1, ..., z_m}` 及可选浓度/权重 `{w_1, ..., w_m}`（缺失权重时默认均匀）。
* 架构：2 层 **Set-Attention（无位置编码的 Pre-LN Transformer Encoder）** + **Concentration-weighted PMA（Pooling by Multihead Attention）** → `256D` L2 归一化混合物香气向量。
* 监督：在 `POMMix` 的 `(mixture_A, mixture_B, human_dissimilarity)` 上，最小化 `1 - cos_sim(z_A, z_B)` 与人类感知距离的 MSE + Pearson 相关损失，并叠加 **POM 坐标系锚定正则**（`0.25 * (1 - cos_sim(z_mix, mean_pom))` 且残差输出层零初始化），防止仅监督两两距离导致混合物空间发生正交旋转漂移，从而保证与 `POM` 138D 分类头及单分子 NNLS 反解处于同一坐标系。
* 基础味觉混合：按浓度加权的 Log-compressed / 软上限融合（模拟 Stevens 幂定律，避免 10 种微甜分子叠加出 `甜度=10`）。

### 4.3 反向化学调配器（`InverseFormulator`）
给定目标向量 `v_target`（例如模型刚吐出的“草莓啵啵”向量）：
1. **香气段反解（FEMA GRAS 白名单）**：
   * 在 GRAS 安全库中先用 `aroma_pom` 相似度筛出 Top-`N`（如 60 个）候选分子（同时剔除含明显异味标签如 `fecal`, `fishy`, `gasoline`, `sulfurous`, `garlic` 的分子，除非目标向量本身偏向咸鲜/风味料理）。
   * 用 **非负最小二乘 + L1 稀疏正则（NNLS / Ridge-NNLS / 贪心 OMP）** 求解稀疏配比（Top-`K = 5 ~ 8` 个主香分子），使组合向量逼近 `v_target.aroma_pom`（或 138D 感知目标）。
2. **基础味觉骨架配平**：
   * 映射到食品级标准呈味骨架（如 蔗糖、柠檬酸、苹果酸、氯化钠、咖啡因、L-茶氨酸、EGCG、薄荷醇），按 `basic_taste` 强度解出克/毫克级示意配比（**明确标注为计算感官示意，非直接入口配方**）。
3. **食材级翻译（`FlavorGraph`）**：
   * 同时在 `FlavorGraph` 的 416 个 `hub` 食材中做 NNLS，返回“听得懂的人话配方”（例如 `strawberry + milk + cream_cheese + green_tea + vanilla`）。
4. **可解释输出**：
   * 经由冻结的 138D 分类头输出 Top-12 香气标签，自动渲染风味雷达图与 3 栏配方卡片（分子香精 / 呈味骨架 / 对应食材）。

---

## 5. Layer 2：`Qwen3.5` 双向味觉融合（Step 2–3）

### 5.1 基座配置与演进（v2 → v3-2B）
* **v2（Colab L4）**：`Qwen/Qwen3.5-4B`（`hidden_size = 2560`, `32` 层, `3:1` 交替 `linear_attention` / `full_attention`, `vocab_size = 248320`, `image_token_id = 248056`）。
* **v3（当前生产默认，本地 M4 Mac mini MPS 训练）**：`Qwen/Qwen3.5-2B`（`hidden_size = 2048`），配合 **Slot-Factored 8-token 编码器 + Think-First 输出范式 + 非饱和混合损失**，10 项未见食谱 OOD 评测全面超越 4B v2，且本地冷加载仅 ~11s、显存占用 ~4.5 GB（空闲自动卸载后 ~6 MB）。
* **可选扩容**：`Qwen/Qwen3.5-9B`（`hidden_size = 4096`，同构，可通过 `checkpoints/active.json` 或 `taste_admin reload` 热切换）。
* 加载类：`AutoModelForImageTextToText` + `AutoProcessor`；聊天与味觉生成默认关闭思考块（`enable_thinking=False`），保证响应快且 `<|taste_out|>` 位置稳定。

### 5.2 特殊 Token 与 Slot-Factored 零侵入注入机制
新增 4 个特殊 Token：
* `<|taste_start|>`, `<|taste_in|>`, `<|taste_end|>`（输入侧：展开为 `K = 8` 个连续 `<|taste_in|>` 占位符）
* `<|taste_out|>`（输出侧：单个 Token，**v3 Think-First 范式**下模型先输出感官文字描述，再在末尾吐出 `<|taste_out|>`，使隐藏态充分聚合完整语义后再解码 270D 向量）

**为什么用 `embed_tokens` forward hook 而不是手写整个 `forward`？**
核查 `transformers` 源码 `modeling_qwen3_5.py` 后，`Qwen3_5ForConditionalGeneration` 依赖 `input_ids` 计算 3D MRoPE 位置编码、图像/视频 placeholder mask 以及混合 Gated DeltaNet 状态，且 `_tied_weights_keys` 绑定了 `lm_head.weight` 与 `model.language_model.embed_tokens.weight`。
因此我们在 `QwenTasteModel` 中：
1. 在 `forward` / `generate` 期间，通过上下文管理器在 `model.get_input_embeddings()` 上挂一个轻量 **forward hook**：当 `input_ids` 中出现 `<|taste_in|>` 时，用 **Slot-Factored `TasteEncoder`** 将三段特征分别编码到专用槽位（`4` 个 Aroma 槽 + `2` 个 Basic Taste 槽 + `2` 个 Texture 槽，共 `K = 8` 个 Embedding，经 `RMSNorm` + 可学习缩放因子对齐原生词表 RMS，训练期带轻微高斯抖动防过拟合）做 `masked_scatter` 替换；
2. 图像替换、MRoPE、KV cache 和 DeltaNet recurrent state 全部**原封不动交给 `Qwen3.5` 原生代码处理**；
3. 取最后一层 `hidden_states` 中 `<|taste_out|>` 对应位置，送入 `TasteDecoder`（3 个独立 MLP 头：`aroma_head -> 256D L2-norm`、`taste_head -> 8D logits/sigmoid`、`texture_head -> 6D logits/sigmoid`）。
4. *注意*：因 `lm_head` 与 `embed_tokens` 权重绑定，在调用 `resize_token_embeddings` 后，对新增的 4 个 Token 行使用 `mean_resizing=True` 并启用梯度更新（其余词表行冻结）。

### 5.3 多任务损失函数（v3 升级版）
```text
L_total = L_lm
        + w_aroma   * [1 - cos_sim(z_hat, z_gt)]                                   (w_aroma = 2.0, 按 has_aroma 掩码)
        + w_desc    * BCE(pom_head(z_hat), y_138)                                  (可选：用冻结 138D 头强约束语义)
        + w_taste   * [BCEWithLogits(t_logits, t_gt) + 0.5 * L1(sigmoid, t_gt)]    (w_taste = 2.5, 避免 sigmoid 饱和)
        + w_texture * [BCEWithLogits(x_logits, x_gt) + 0.5 * L1(sigmoid, x_gt)]    (w_texture = 2.5, 避免 sigmoid 饱和)
```
相比 v2 的纯 `SmoothL1`，v3 的 `BCEWithLogits + 0.5*L1` 消除了极值区（接近 0 或 1，如冰镇温度、高气泡、极苦）的梯度饱和，并同步监控 `taste_mae` 与 `texture_mae`。

### 5.4 三层阶梯数据与防过拟合/反坍塌策略（Step 2）
| 阶段 | 数据类型 | 实际规模（v3） | 训练内容 |
| :--- | :--- | :---: | :--- |
| **Stage 1（模态对齐）** | `FlavorDB` + `GS-LF` 单分子 ↔ 风味/味觉描述；`FlavorGraph` 400 `hub` 食材 ↔ 化学特征；随机合成双/三食材混合物 | 7,320 train / 680 val | 冻结 LLM & ViT，**只训 `TasteEncoder` + `TasteDecoder` + 4 个新 Token Embedding** |
| **Stage 2（联合微调）** | 62 道饮品/甜品/中餐食谱（52 train + **10 道零泄露 Held-out OOD**）+ **1,200 条正交单维扫描样本**（单维拉高甜/酸/苦/咸/辣/温度/气泡/嚼劲等）+ 反事实同图异味 + **1,200 条通用对话回放（防遗忘）** | 6,419 train / 398 val | 解冻 Adapter + LLM **LoRA** + 步级 OOD 早停；后接 57 步定向正交口感 Polish（`qwen35_2b_taste_v3_polished`） |

### 5.5 训练版本对比与验收结果
| 模型版本 | 基座与硬件 | Held-out OOD 食谱数 | Stage 2 `aroma_cos` | `taste_mae` | `texture_mae` | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `qwen35_4b_taste_v2` | `Qwen3.5-4B` (Colab L4) | 6 | 0.9376 | — | — | v2 基线，4/4 单维敏感，2/2 通用对话零遗忘 |
| `qwen35_2b_taste_v3` | `Qwen3.5-2B` (M4 MPS) | 10 | **0.9629** | 0.0478 | **0.0643** | Think-First + Slot-Factored 架构升级 |
| **`qwen35_2b_taste_v3_balanced`（当前默认）** | `Qwen3.5-2B` (M4 MPS) | 12 | **0.9596** | **0.0459** | **0.0697** | 在 `v3_polished` 基础上新增 18 道中式清汤/家常菜/米饭与三段嚼劲微调（`v3_savory`），经 WiSE-FT (`α=0.55`) 融合兼顾甜饮与咸鲜汤菜，零通用对话遗忘 |

---

## 6. 仓库目录结构（当前实现）

```text
llmtaste/
├── DESIGN.md                           # 本设计稿与演进文档
├── pyproject.toml                      # 依赖与打包配置（base / qwen / serve / dev）
├── src/llmtaste/
│   ├── __init__.py
│   ├── schema.py                       # 270D 统一风味向量 Schema、切片、掩码与工具函数
│   ├── export_bundle.py                # 导出纯 NumPy Layer-1 轻量包（供云端 Agent 常驻）
│   ├── server.py                       # 生产 Layer-2 推理服务（127.0.0.1:18766，懒加载 + 空闲卸载 + 热切）
│   ├── chemistry/                      # Step 1：纯 PyTorch 化学风味引擎
│   │   ├── download.py                 # 一键拉取 5 大公开数据集
│   │   ├── datasets.py                 # 解析 GS-LF / ChemTastesDB / POMMix / FlavorDB / GRAS / FlavorGraph
│   │   ├── featurizer.py               # RDKit SMILES -> 原子/键图张量
│   │   ├── models.py                   # POMEncoder (256D) / TasteNet (8D) / CheMix (Set-Attention)
│   │   ├── train.py                    # 训练 POM、TasteNet、CheMix + 离线编码全量分子/食材库
│   │   ├── formulator.py               # 混合物合成、GRAS 安全白名单 NNLS 反向调配器
│   │   └── viz.py                      # 风味雷达图与 138D Top-K 描述条形图
│   ├── data/                           # Step 2：三层阶梯 SFT 数据构建
│   │   ├── builder.py                  # v3 Think-First、62 食谱 OOD 划分、正交扫描与反事实样本
│   │   └── general_chat.py             # 通用对话回放（防语言能力遗忘）
│   ├── model/                          # Step 3：Qwen3.5 双向味觉融合与训练
│   │   ├── adapters.py                 # Slot-Factored TasteEncoder / TasteDecoder / v3 混合损失
│   │   ├── qwen_taste.py               # embed_tokens hook 注入、双向生成与 checkpoint 存取
│   │   └── train_qwen.py               # 懒加载字节偏移 Dataset、MPS/CUDA AMP、步级 OOD 早停
│   └── serve/                          # 独立对话+卡片封装（TasteBotEngine / FastAPI 演示端点）
│       ├── engine.py
│       └── app.py
├── scripts/
│   ├── train_local_2b_v3.py            # Mac mini M4 MPS 本地训练 2B v3 脚本
│   ├── polish_2b_v3_texture.py         # 定向正交口感 Polish 脚本
│   ├── tune_2b_v3_savory.py            # 中式清汤/咸鲜均衡微调脚本
│   ├── publish_hf.py                   # 打包并上传轻量权重到 HuggingFace Hub
│   ├── run_taste_server.sh             # 启动 18766 推理服务脚本
│   └── switch_checkpoint.py            # CLI 热切 checkpoint 工具
├── checkpoints/
│   ├── active.json                     # 当前生效模型配置（默认指向 qwen35_2b_taste_v3_balanced/stage2）
│   ├── qwen35_2b_taste_v3_balanced/    # 当前生产推荐权重（WiSE-FT 融合）
│   ├── qwen35_2b_taste_v3_polished/    # 2B v3 口感强化权重
│   ├── qwen35_2b_taste_v3/             # 2B v3 基础权重
│   └── qwen35_4b_taste_v2/             # 4B v2 Colab L4 归档权重
├── tests/
│   ├── test_chemistry_smoke.py
│   ├── test_qwen_taste_smoke.py
│   ├── test_serve_smoke.py
│   └── test_server_and_bundle.py
└── data/                               # 运行时数据目录（.gitignore）
```

---

## 7. 生产部署与 Chatbot / Agent 集成示例（Step 4）

系统在生产环境推荐采用 **云端 Layer-1 常驻 + 本地/GPU 节点 Layer-2 懒加载** 的混合架构：

1. **云端 Agent 服务层**：
   * 加载由 `export_bundle.py` 导出的纯 NumPy Layer-1 化学包（零 `torch`/`rdkit` 依赖），常驻内存毫秒级响应食材合成、GRAS 配方反解、长期味觉记忆与风味雷达图绘制。
   * 可向 Agent 暴露 4 类工具：`taste_imagine`（想味/看图吐味）、`taste_sample`（暗黑料理/分子盲品）、`taste_memory`（长期味觉偏好）、`taste_admin`（状态查询、热切版本、手动卸载）。
2. **远程推理代理与优雅降级**：
   * Agent 调用 `taste_imagine` / `taste_sample` 时，经 HTTP 或反向隧道转发至本机推理节点的 `127.0.0.1:18766`；若推理节点离线或超时，自动优雅降级至云端 Layer-1 化学引擎兜底。
3. **Layer-2 推理服务（`src/llmtaste/server.py`）**：
   * **真懒加载**：进程常驻仅占 ~6 MB 内存，首次收到 `/v1/taste/imagine` 或 `/v1/taste/sample` 时才按 `checkpoints/active.json` 将 `Qwen3.5-2B` 适配器加载到 MPS/CUDA（优先读取本地缓存，冷启动仅数秒，热推理 ~3–4s）。
   * **空闲自动卸载**：内置 watchdog 默认空闲 **600s** 自动卸载模型并释放显存/统一内存；亦支持通过 `POST /v1/admin/unload` 立即释放，或通过 `POST /v1/admin/reload` 免改代码热切模型版本。

---

## 8. 阶段进度总览

| 阶段 | 状态 | 核心产出 |
| :--- | :---: | :--- |
| **Step 1：化学风味引擎** | 已完成 | 5 大数据集入库，`POM-MPNN` + `TasteNet` + `CheMix` 训练完成，支持 GRAS 白名单 NNLS 反解与纯 NumPy Bundle 导出 |
| **Step 2：SFT 数据构造** | 已完成 | v3 Think-First 80 食谱（68 train / 12 OOD，覆盖饮品、甜品、中式清汤与家常菜）+ 1,200 正交扫描 + 1,200 通用回放 + 懒加载字节偏移 Dataset |
| **Step 3：Qwen3.5 双向微调** | 已完成 | 归档 `4B v2`（Colab L4），本地 M4 MPS 训完 `2B v3`、`v3_polished`、`v3_savory` 并经 WiSE-FT 融合出 `v3_balanced`（当前生产默认） |
| **Step 4：服务化与 Agent 集成** | 已完成 | `127.0.0.1:18766` 懒加载/空闲卸载服务 + 多模态 M-RoPE 支持 + `checkpoints/active.json` 热切 + 纯 NumPy Layer-1 导出 |
