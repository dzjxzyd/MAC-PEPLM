# MAC-PepLM 完整技术架构与工程执行方案

> **版本**：v1.0（定型可执行规范）  
> **核心路线**：`MAC-SMILES（主链对齐可拼接化学表示）` + `512 维四层零 OOV 词表` + `动态双重解包（Monomer Unzip + BPE-Dropout）` + `分头局部二维 RoPE（Split-Head (r_idx, l_idx) 2D-RoPE）` + `混合掩码与变长画布离散扩散（Hybrid Span-MLM + <noop>-MDLM）`  
> **设计目标**：用单一 ~155M 纯 FlashAttention-2 Transformer 底座，同时打通**多肽性质预测**、**非天然/大环多肽从头生成与位点改造**，以及未来的**多肽-靶点蛋白复合物联合建模**。

---

## 0. 方案定位与核心设计不变量

对比当前（2025–2026）多肽基础模型的三条主流路线：
1. **整分子 SMILES 路线**（如 PeptideCLM-2）：具备开放化学空间泛化力，但序列冗长、丢失残基生物学槽位对齐，冻结表征（Frozen Probe）在环肽透膜性等任务上线性可分性弱，且无法低成本拼接数百残基的靶点蛋白。
2. **拓扑单体词典路线**（如 HELM-BERT）：显式保留残基槽位与大环连接，冻结表征强，但受限于封闭单体注册表，无法对全新药化合成基团做零样本泛化与原子级生成。
3. **拼接化学特征管线**（如 PepFoundry / CHUCKLES）：证明了残基对齐原子级 SMILES 在 L/D-肽、类肽上的显著优势，但缺乏大规模预训练语言模型底座。

本方案通过以下**三条黄金工程不变量**将三者统一：

1. **拼接无损可逆不变量（Compositional Round-Trip Invariance）**  
   任意合法切分的多肽序列槽位 `slots[0 .. L+1]`，无需任何图缝合规则，直接执行纯字符串拼接 `"".join(slots)`（其中控制符与 `<noop>` 展开为空串 `""`），所得结果的 RDKit **规范立体异构 SMILES（Canonical Isomeric SMILES）** 与原始三维拓扑分子 **100% 严格一致（含全部 `@`/`@@` 四面体手性与 `/`、`\` 双键顺反构型）**。
2. **零未知词数学闭环（Provable 0% `[UNK]` Closure）**  
   对元素集合 $\{ \text{H, B, C, N, O, F, Si, P, S, Cl, Se, Br, I} \}$ 内的任意有机修饰基团，词表在原子与方括号基元层具备完备字符兜底，数学上保证 **0.00% `[UNK]`**。
3. **跨尺度位置严格不变性（Cross-Scale Positional Invariance）**  
   任意两个未展开常规残基 $i, j$ 之间的二维相对旋转位置编码 $(\Delta r, \Delta l) = (r_j - r_i, 0)$，对它们中间任何残基是否动态解包、BPE-Dropout 退化或替换为巨型脂化/PEG 修饰基团 **100% 严格不变**。

---

## 1. 代码仓库目录结构规划

建议按以下模块化结构组织代码库，确保数据清洗、分词器验证、模型训练与生成解码完全解耦：

```text
peptide-language-model/
├── MAC_SMILES_PLM_IMPLEMENTATION_SPEC.md   # 本执行规范文档
├── pyproject.toml                          # 依赖管理 (uv: torch, flash-attn, rdkit, tokenizers, safetensors)
├── configs/
│   ├── vocab_seed.yaml                     # 512 词表静态锚点、端帽与手工预置主链/侧链模板
│   ├── pretrain_stage1.yaml                # Stage 1 天然多肽底座训练配置
│   ├── pretrain_stage2a_synth.yaml         # Stage 2a 百万级虚拟修饰/大环肽配置
│   └── pretrain_stage2b_medchem.yaml       # Stage 2b 真实药化/专利多肽退火配置
├── src/mac_peplm/
│   ├── chem/
│   │   ├── standardize.py                  # 脱盐、去同位素、电中性规范化、元素过滤
│   │   ├── decomposition.py                # 整分子 SMILES -> MAC-SMILES 逆向图切分算法
│   │   ├── chirality.py                    # 成环锚点 %9k 移位奇偶校验与手性保真重标定
│   │   ├── canonical_monomers.py           # 20 天然氨基酸 + 5 标准端帽精确定义表
│   │   └── synth_augment.py                # 反应规则虚拟修饰/大环肽枚举生成器
│   ├── tokenizer/
│   │   ├── vocab.py                        # 512 维四层词表构建与 BPE 训练脚本
│   │   ├── tokenizer.py                    # 编码 (输出 input_ids, r_idx, l_idx, s_idx) 与 "".join 解码
│   │   └── dynamic_unzip.py                # 在线 Monomer Unzip + BPE-Dropout + Ring-ID 随机重排 + <noop> 补齐
│   ├── model/
│   │   ├── rope_2d.py                      # Split-Head (r_idx, l_idx) 二维旋转位置编码
│   │   ├── backbone.py                     # 24L Pre-RMSNorm + SwiGLU + FlashAttention-2 骨干
│   │   ├── pooling.py                      # 残基优先两级池化 (scatter_mean over r_idx -> Gated Attn Pool)
│   │   └── heads.py                        # MLM/MDLM 词表头 + 训练期轻量 RDKit MTR 理化辅助头
│   ├── training/
│   │   ├── masking.py                      # 化学块感知 Span-MLM 与分层采样连续时间 MDLM 掩码器
│   │   ├── losses.py                       # Hybrid MLM + 1/t 加权 MDLM + MTR + 跨尺度对齐损失
│   │   └── trainer.py                      # 分布式混合精度 (BF16) 训练循环
│   └── inference/
│       ├── grammar_mask.py                 # 括号栈 + 局部环 1..6 + 大环 %91..%99 约束解码状态机
│       ├── sampler.py                      # 迭代去噪生成与位点定向改造采样器
│       └── embedder.py                     # 下游性质预测特征提取与微调接口
└── tests/
    ├── test_roundtrip_invariance.py        # 黄金不变量立体化学无损往返测试集
    ├── test_tokenizer_zero_unk.py          # 512 词表对齐与零 OOV 压力测试
    ├── test_rope_invariance.py             # 解包前后天然残基注意力内积不变性测试
    └── test_grammar_constrained_gen.py     # 约束解码语法合法率测试
```

---

## 2. 第 1 步：MAC-SMILES 化学规范与整分子逆向切分算法

### 2.1 序列槽位与遍历铁律

每条多肽被唯一切分为 $L + 2$ 个有序槽位 `slots[0 .. L+1]`（沿 `N 端 -> C 端` 方向）：

* **`pos 0`（N 端帽槽位）**：连接在 `pos 1` 入端原子左侧的酰基/烷基封端（游离氨基时为空串 `""`）。
* **`pos 1 .. L`（主链单体槽位）**：
  * **强制入端起点**：必须以入端主链杂原子开头（酰胺键为 `N`，缩酚酸肽酯键为 `O`，硫酯为 `S`；仅当 `pos 1` 为脱氨基羧酸封端单体时允许以碳原子开头且此时 `pos 0 = ""`）。
  * **侧链括号隔离**：除甘氨酸（`NCC(=O)`）及主链自身成五/六元环的单体（如脯氨酸 `N1CCC[C@H]1C(=O)`）外，所有侧链及 $N$-取代基统一收进圆括号 `(...)` 内做局部规范化。
  * **强制出端终点**：必须以主链羰基 `C(=O)`（若该羰基参与跨残基成环则为 `C(=O)%9k`）结尾。
* **`pos L+1`（C 端帽槽位）**：连接在 `pos L` 出端羰基碳右侧的离去/封端基团（游离羧基为 `"O"`，C 端酰胺化为 `"N"`，C 端羰基已参与首尾/侧链成环脱去羟基时为 `""`）。

### 2.2 20 种天然 L-氨基酸与 5 种标准端帽精确基准表

> **立体化学核验说明**：SMILES 的 `@`/`@@` 仅取决于**字符串词法邻接顺序**而非 CIP 原子序数优先级，因此 L-Cys 与 L-Ala 同为 `[C@@H]`；L-Pro 因环闭合改变了词法邻接奇偶性为 `[C@H]`；L-Ile `(2S,3S)` 侧链为 `[C@@H](C)CC`；L-Thr `(2S,3R)` 侧链为 `[C@H](O)C`。代码初始化时必须用 RDKit CIP 标注做自动化二次断言。

| 宏 Token | 化学含义 | 精确展开 MAC-SMILES 字符串 | 槽位归属 |
| :--- | :--- | :--- | :--- |
| `<N_H>` | 游离 N 端 (`H-`) | `""`（空字符串） | `pos 0` |
| `<N_Ac>` | 乙酰化 N 端 (`Ac-`) | `"CC(=O)"` | `pos 0` |
| `<C_OH>` | 游离羧酸 C 端 (`-OH`) | `"O"` | `pos L+1` |
| `<C_NH2>` | 酰胺化 C 端 (`-NH2`) | `"N"` | `pos L+1` |
| `<C_NONE>` | 成环脱羟基 C 端 | `""`（空字符串，配 `...C(=O)%9k`） | `pos L+1` |
| `<G>` | L-Gly | `"NCC(=O)"` | `pos 1..L` |
| `<A>` | L-Ala | `"N[C@@H](C)C(=O)"` | `pos 1..L` |
| `<V>` | L-Val | `"N[C@@H](C(C)C)C(=O)"` | `pos 1..L` |
| `<L>` | L-Leu | `"N[C@@H](CC(C)C)C(=O)"` | `pos 1..L` |
| `<I>` | L-Ile `(2S,3S)` | `"N[C@@H]([C@@H](C)CC)C(=O)"` | `pos 1..L` |
| `<P>` | L-Pro | `"N1CCC[C@H]1C(=O)"` | `pos 1..L` |
| `<F>` | L-Phe | `"N[C@@H](Cc1ccccc1)C(=O)"` | `pos 1..L` |
| `<Y>` | L-Tyr | `"N[C@@H](Cc1ccc(O)cc1)C(=O)"` | `pos 1..L` |
| `<W>` | L-Trp | `"N[C@@H](Cc1c[nH]c2ccccc12)C(=O)"` | `pos 1..L` |
| `<S>` | L-Ser | `"N[C@@H](CO)C(=O)"` | `pos 1..L` |
| `<T>` | L-Thr `(2S,3R)` | `"N[C@@H]([C@H](O)C)C(=O)"` | `pos 1..L` |
| `<C>` | L-Cys | `"N[C@@H](CS)C(=O)"` | `pos 1..L` |
| `<M>` | L-Met | `"N[C@@H](CCSC)C(=O)"` | `pos 1..L` |
| `<N>` | L-Asn | `"N[C@@H](CC(=O)N)C(=O)"` | `pos 1..L` |
| `<Q>` | L-Gln | `"N[C@@H](CCC(=O)N)C(=O)"` | `pos 1..L` |
| `<D>` | L-Asp（电中性规范态） | `"N[C@@H](CC(=O)O)C(=O)"` | `pos 1..L` |
| `<E>` | L-Glu（电中性规范态） | `"N[C@@H](CCC(=O)O)C(=O)"` | `pos 1..L` |
| `<K>` | L-Lys（电中性规范态） | `"N[C@@H](CCCCN)C(=O)"` | `pos 1..L` |
| `<R>` | L-Arg（电中性规范态） | `"N[C@@H](CCCNC(=N)N)C(=O)"` | `pos 1..L` |
| `<H>` | L-His（$\tau$ 互变异构规范态） | `"N[C@@H](Cc1c[nH]cn1)C(=O)"` | `pos 1..L` |

**缩写铁律**：任一残基只要满足 **(1) 非上述 20 种天然 L-构型**、**(2) 带有任何侧链或 $N$-甲基化等修饰**、或 **(3) 参与跨残基成环（含 `%91..%99`）**，一律禁止使用 `<A>..<Y>` 宏 Token，强制进入 `<m> ... </m>` 化学级编码。

### 2.3 局部环与跨残基大环严格隔离规范

1. **单体内局部环**：严格限制使用单位数字 `1`–`6`（极端多环封端基团兜底支持 `7`–`9`）。每个局部环必须在**同一槽位字符串内部**同时完成开环与闭环，拼接后相邻单体复用 `1` 在 SMILES 语法中合法且零冲突。
2. **跨残基共价交联 / 大环锚点**：严格限制使用双位数字 `%91`–`%99`（单条多肽最多支持 9 个独立跨残基交联桥，覆盖全部单环肽、双环肽、三/四二硫键环肽及订书肽）：
   * **二硫键 / 硫醚键 / 内酰胺侧链交联**：如 2 号与 7 号 Cys 二硫键 $\rightarrow$ 两处均写 `N[C@@H](CS%91)C(=O)`。
   * **首尾大环闭合（Head-to-Tail）**：`pos 0 = <N_H>` (`""`)，`pos 1` 以 `N%91...`（若首残基为 Pro 则写 `N%911CCC[C@H]1C(=O)`）开头，`pos L` 以 `...C(=O)%91` 结尾，`pos L+1 = <C_NONE>` (`""`)。
   * **烯烃复分解碳氢订书肽（跨残基双键交联）**：成环双键按 SMILES 规范在一端（或两端一致）保留双键号 `...C=%91...` 与 `...C%91...`（顺反异构斜杠 `/`、`\` 保留在相邻单键上）。

### 2.4 整分子 SMILES $\rightarrow$ MAC-SMILES 逆向图切分算法（防翻车核心）

针对 ChEMBL / CycPeptMPDB / SureChEMBL 中的整分子 SMILES，严禁用字符串正则切分，必须按以下 **5 步分子图算法**（`src/mac_peplm/chem/decomposition.py`）执行：

1. **化学标准化（`standardize.py`）**：
   * `LargestFragmentChooser` 去盐与溶剂 $\rightarrow$ `Uncharger` / 官能团质子化归一（将羧酸根 `-COO-`、铵根 `-NH3+`、胍基等统一到与 2.2 节一致的电中性价态；保留季铵盐等永久电荷）$\rightarrow$ 清除同位素标记 `atom.SetIsotope(0)` $\rightarrow$ 校验全部原子属于 13 元素白名单。
2. **候选主链键与单体有向图构建**：
   * 用 SMARTS 识别所有候选裂解键：酰胺键 `[C;X3](=[O;X1])-[N;X3]` 与酯/硫酯键 `[C;X3](=[O;X1])-[O,S;X2]`（排除环元数 $\le 6$ 的单体内小环内酰胺，如焦谷氨酸内部酰胺键；排除脲、氨基甲酸酯、磺酰胺及 Asn/Gln 末端伯酰胺 `[C](=O)[NH2]`）。
   * 若某碎片含入端杂原子 $a_{\text{in}} \in \{N, O, S\}$ 与出端羰基碳 $c_{\text{out}}$，且两者间最短路径长度 $d \in [2, 16]$（覆盖 $\alpha/\beta/\gamma$-氨基酸、类肽、PEG 连接子、二肽等排体），记为一个候选有向单体节点，有向边由 $c_{\text{out}} \to a_{\text{in, next}}$。
3. **主链路径锁定（解决司美格鲁肽分支脂肽与首尾环起点歧义）**：
   * **若单体有向图存在长度 $\ge 3$ 的有向环**：判定为主链大环肽。对环上所有可行起点生成候选槽位序列，按**规范字典序（Canonical Monomer Sequence Lexicographical Order）**选定唯一确定性起点 `pos 1`，将 `pos L -> pos 1` 的主链键标记为 `%91` 闭环键（设 `pos 0 = ""`, `pos L+1 = ""`）。
   * **若为有向无环图（DAG）**：求**加权最长有向路径**（$\alpha$-氨基酸节点权重 $= 10$，非标准连接子节点权重 $= 3$）。这保证了像司美格鲁肽（Lys26 侧链通过 $\varepsilon$-酰胺键挂 $\gamma$-Glu-PEG-C18 二酸）一定会选中 31 aa 主肽链作为 `pos 1..31`，而整条脂化侧链完整保留在 `pos 26` 的侧链括号内不被误切！
   * 主链首端 `pos 1` 入端氮上的外接酰基划为 `pos 0`；末端 `pos L` 出端羰基碳上的外接基团划为 `pos L+1`。
4. **跨残基桥键提取与立体保真片段导出（`chirality.py`）**：
   * 除已选定的相邻主链键（`pos r -> pos r+1`）外，统计所有跨槽位共价键 $(u, v)$（$u < v$），按出现顺序分配 `%91 .. %99`（若 $>9$ 个交联桥则丢弃该异常分子）。
   * 用带同位素标签的虚拟原子切开主链键与跨槽位桥键：入端标 `[100*]`，出端标 `[200*]`，跨槽位桥标 `[91*]..[99*]`。
   * 对每个槽位片段，以 `[100*]`（或入端原子）为遍历根导出异构 SMILES，并通过自定义原子排序将 `C(=O)[200*]` 强制排在主干末尾（确保侧链全部落入 `(...)` 括号中）。
   * **手性奇偶修正法则（关键）**：当把桥接虚拟原子分支 `([9k*])` 移除并改写为紧贴手性原子的成环标记 `X%9k` 时，统计 `[9k*]` 在原 SMILES 中跨过的左侧相邻分支数 $m$；**当且仅当 $m$ 为奇数时，将该手性中心的 `@` 与 `@@` 互换**！随后将该片段内部原有的局部环号重映射为 `1..6`。
5. **黄金不变量强制断言（不过则熔断）**：
   ```python
   joined_smiles = "".join(slots)
   mol_rec = Chem.MolFromSmiles(joined_smiles)
   assert mol_rec is not None, "Invalid joined MAC-SMILES syntax"
   assert Chem.MolToSmiles(mol_rec, isomericSmiles=True, canonical=True) == \
          Chem.MolToSmiles(mol_orig, isomericSmiles=True, canonical=True), \
          "Stereochemistry or topology mismatch after MAC-SMILES roundtrip!"
   ```
   > 任何未通过该断言的样本严禁进入训练集（若发生罕见螺环/累积二烯手性翻转，可自动枚举翻转桥接点手性重试，通过则放行，否则记入隔离日志）。

---

## 3. 第 2 步：512 维“四层零 OOV”词表与分词器规范

将总词表大小严格锁定为 **$V = 512$**（完美对齐 GPU Tensor Core 64/128 整数倍），内部精确划分为四个不重叠区间：

| 层级 | ID 范围 | 数量 | 组成明细与职责 |
| :--- | :--- | :--- | :--- |
| **Tier 0：控制与大环锚点** | `0 .. 16` | **17** | `<pad>`(0), `<bos>`(1), `<eos>`(2), `<mask>`(3), `<sep>`(4, 多链分隔), `<noop>`(5, 变长扩散空串占位), `<m>`(6), `</m>`(7), `%91`..`%99`(8..16, 9 个跨残基大环锚点) |
| **Tier 1：常规残基与端帽宏** | `17 .. 41` | **25** | 20 个未修饰天然 L-氨基酸 `<G>..<H>`(17..36) + 5 个标准端帽 `<N_H>`, `<N_Ac>`, `<C_OH>`, `<C_NH2>`, `<C_NONE>`(37..41) |
| **Tier 2：完备原子与语法兜底** | `42 .. 97` | **56** | **高频锁定方括号原子(12)**：`[C@@H]`, `[C@H]`, `[C@@]`, `[C@]`, `[N+]`, `[O-]`, `[nH]`, `[n+]`, `[NH+]`, `[NH2+]`, `[NH3+]`, `[S-]`<br>**13 元素大小写符号(19)**：`B`, `b`, `C`, `c`, `N`, `n`, `O`, `o`, `F`, `Si`, `P`, `p`, `S`, `s`, `Cl`, `Se`, `se`, `Br`, `I`<br>**键与括号(6)**：`(`, `)`, `=`, `#`, `/`, `\`<br>**方括号基元字符兜底(6)**：`[`, `]`, `@`, `+`, `-`, `H`<br>**数字(10)**：`1`..`6`(常规局部环) + `7`, `8`, `9`, `0`(极端多环与氢计数兜底)<br>**额外预留立体硫/磷(3)**：`[S@]`, `[S@@]`, `.` |
| **Tier 3：多肽 Motif BPE** | `98 .. 511` | **414** | **手工预置种子模板(34)** + **数据驱动训练 BPE Motif(380)** |

### 3.1 Tier 3 手工预置的 34 个核心骨架模板（带括号边界）

为了确保常规修饰（D-氨基酸、$N$-甲基化、类肽、缩酚酸肽、首尾成环首残基）在 `<m>...</m>` 内永远切出干净的「左主链 + 侧链 + 右主链」三段式，手工锁定以下 34 个模板不可删除：

1. **主链左/右边界模板（15 个）**：
   * 标准与 D-主链：`N[C@@H](`, `N[C@H](`, `)C(=O)`
   * $N$-甲基化主链：`N(C)[C@@H](`, `N(C)[C@H](`
   * 首尾成环 `%9k` 插入后右半主链（因 `N%91[C@@H](` 被 `%91` 切开）：`[C@@H](`, `[C@H](`
   * 缩酚酸肽酯键主链：`O[C@@H](`, `O[C@H](`
   * $\alpha,\alpha$-双取代与甘氨酸/类肽主链：`NC(C)(C)C(=O)`(Aib), `NCC(=O)`(Gly 骨架), `)CC(=O)`(类肽右主链), `N[C@@](C)(`, `N[C@](C)(`, `)C(=O)%`（或直接拼 `%91`）
2. **天然侧链核心骨架（19 个，除 Gly 无侧链外）**：
   * `C(C)C`, `CC(C)C`, `[C@@H](C)CC`, `CCC`, `Cc1ccccc1`, `Cc1ccc(O)cc1`, `Cc1c[nH]c2ccccc12`, `CO`, `[C@H](O)C`, `CS`, `CCSC`, `CC(=O)N`, `CCC(=O)N`, `CC(=O)O`, `CCC(=O)O`, `CCCCN`, `CCCNC(=N)N`, `Cc1c[nH]cn1`, `CCCC`(Nle/Lys 亚甲基链)

### 3.2 剩余 380 个药化 Motif 的 BPE 训练规程

1. **语料构建**：从 ChEMBL 多肽库 + CycPeptMPDB + DBAASP + SureChEMBL 专利肽中提取全部**去重后的非天然单体与端帽 MAC-SMILES 集合**（按单体频次做对数平滑权重 $w(m) = 1 + \ln(\text{count}(m))$，防止极少数超高频修饰霸占全部词表）。
2. **预分词切分规则（Pre-tokenization Regex）**：
   * 先按 `%9[1-9]` 切开跨残基锚点（`%91..%99` 不参与 BPE 合并，永远保持独立锚点语义）；
   * 将 Tier 2 中锁定的高频方括号原子（如 `[C@@H]`）与双字母元素（`Cl`, `Br`, `Si`, `Se`）保护为最小合并单元（未命中锁定表的罕见方括号原子如 `[SeH]` 自动退化为 `[` + `Se` + `H` + `]` 四个基元 Token，确保 0% OOV）；
   * 允许 BPE 跨括号合并主链模板，直至总词表精确填满 `512`。
3. **解码铁律**：将序列中每个 Token 映射回对应字符串（`<bos>`, `<eos>`, `<pad>`, `<m>`, `</m>`, `<noop>`, `<N_H>`, `<C_NONE>` 均映射为 `""`；`<sep>` 按链切分），直接 `"".join(...)` 即得完整合法 RDKit SMILES。

---

## 4. 第 3 步：模型架构（分头局部 2D-RoPE + 粒度嵌入 + 两级池化）

### 4.1 骨干超参数（~156M 参数 MVP 黄金甜点）

完全采用标准 `Pre-RMSNorm + SwiGLU + FlashAttention-2` 双向 Transformer 架构（零偏置 `bias=False`，原生支持 BF16 与 `torch.compile`）：

* `vocab_size`: `512`
* `num_hidden_layers`: `24`
* `hidden_size` ($D$): `768`
* `num_attention_heads` ($H$): `12`（每个 Head 维度 $d_h = 64$）
* `intermediate_size` ($D_{\text{ff}}$): `1792`（$7 \times 256$，对齐 Tensor Core，总参数量 $\approx 155.8\text{M}$；若算力充裕可升至 `2048` 约 $170\text{M}$）
* `norm_eps`: `1e-5`（RMSNorm）
* `tie_word_embeddings`: `False`（512 词表输出头仅 $0.39\text{M}$ 参数，解绑输入/输出嵌入矩阵更利于区分 `<mask>` 输入与输出概率分布）

### 4.2 四元组输入编码与粒度状态嵌入（Scale Embedding）

分词器对每条序列同步输出 4 条等长一维整数张量 `(input_ids, r_idx, l_idx, s_idx)`，长度均为 $N$：

1. **`r_idx`（残基槽位坐标）**：
   * `<bos>` 与 `pos 0`（N 端帽）槽位：`r_idx = 0`（或 `<bos>` 设 `0`、N 端帽设 `1`、残基 `1..L` 设 `2..L+1`、C 端帽设 `L+2`、`<eos>` 设 `L+3`；推荐使用无冲突单调编号：`0:<bos>, 1:pos_0, 2..L+1:pos_1..L, L+2:pos_{L+1}, L+3:<eos>`）。
   * 同一个 `<m> ... </m>` 内部的所有 Token **严格共享同一个 `r_idx`**。
   * **多链复合物扩展（`<sep>` 跨链偏移规则）**：当输入包含靶点蛋白或多条链（以 `<sep>` 分隔）时，跨过 `<sep>` 后下一条链的起始 `r_idx` 额外加上固定链间间隔 **`+64`**（防止第一条链末尾与第二条链开头产生虚假的 $i \to i+4$ 螺旋近邻信号）。
2. **`l_idx`（残基内局部化学坐标 —— 替代全局 `g_idx` 的关键升级）**：
   * 所有单 Token 槽位（`<bos>`, `<eos>`, `<sep>`, `<A>..<Y>`, 标准端帽宏）恒有 **`l_idx = 0`**；
   * 在 `<m> t_1 t_2 ... t_k </m>` 内部，`l_idx` 从 `<m>` 开始依次取 **`0, 1, 2, ..., k+1`**。
3. **`s_idx`（粒度状态编号）**：
   * `0`：常规天然残基宏 Token（`<G>..<H>`）
   * `1`：主链槽位 `<m>...</m>` 内部的所有 Token（含 `<m>`, `</m>`, `%9k`, `<noop>` 及化学片段）
   * `2`：端帽槽位（`pos 0` 与 `pos L+1`，无论宏 Token 还是 `<m>...</m>` 端帽）
   * `3`：全局控制与**整槽位掩码未知态**（`<bos>`, `<eos>`, `<sep>`, `<pad>`，以及 MDLM 中整槽位被掩码时的占位符，防止泄露被掩码位点是天然残基还是修饰残基！）
4. **输入层合成公式**：
   $$\mathbf{x}_i^{(0)} = \text{RMSNorm}_{\text{in}}\big(\text{TokenEmb}(\text{input\_ids}[i]) + \text{ScaleEmb}(\text{s\_idx}[i])\big)$$

### 4.3 分头局部二维旋转位置编码（Split-Head `(r_idx, l_idx)` 2D-RoPE）

在每一层自注意力送入 `flash_attn_func(q, k, v)` **之前**，对每个注意力头（$d_h = 64$）的 $Q, K$ 向量沿通道维对半切分并独立施加一维 RoPE 旋转：

* **前 32 维（通道 `0..31`，16 对复数频率）**：以残基槽位 `r_idx` 计算旋转角，基频 $\theta_r = 10000.0$（覆盖长多肽及靶点蛋白复合物序列跨度）；
* **后 32 维（通道 `32..63`，16 对复数频率）**：以残基内局部坐标 `l_idx` 计算旋转角，基频 $\theta_l = 1000.0$（针对单体内部 $0..64$ 短跨度提供更高角度分辨率）。

由此，任意两位置 $i, j$ 的注意力打分满足：
$$\langle \mathbf{q}_i^{\text{rot}}, \mathbf{k}_j^{\text{rot}} \rangle = \langle \mathbf{q}_i^{(0:32)},\, \mathbf{R}_{\theta_r}(r_j - r_i)\mathbf{k}_j^{(0:32)} \rangle + \langle \mathbf{q}_i^{(32:64)},\, \mathbf{R}_{\theta_l}(l_j - l_i)\mathbf{k}_j^{(32:64)} \rangle$$
* **零算子侵入**：100% 原生运行在标准 FlashAttention-2 / SDPA 内核上，无任何 $O(N^2)$ 偏置矩阵显存开销。
* **严格跨尺度不变**：任意两个天然残基 $(r_i, 0)$ 与 $(r_j, 0)$ 间的相对位移恒为 $(r_j - r_i, 0)$，彻底免疫中间任何修饰残基的长度膨胀或动态解包。

### 4.4 下游性质预测的「残基优先两级池化」规范（严禁全局直接平均）

提取整条多肽表征用于分类/回归或训练期理化辅助头时，**严禁对全部 $N$ 个 Token 直接做平均池化**（否则一个展开为 10 个 Token 的修饰残基权重会是单字母残基的 10 倍，且解包前后句向量不一致）。必须执行两级池化（`src/mac_peplm/model/pooling.py`）：

1. **第一级（槽位内聚合）**：滤除 `<pad>`, `<bos>`, `<eos>`, `<sep>`, `<noop>` 后，按 `r_idx` 执行 `scatter_mean`，将变长 Token 序列精确还原为 $L + 2$ 个等权槽位级向量 $\mathbf{h}_0, \mathbf{h}_1, \dots, \mathbf{h}_{L+1} \in \mathbb{R}^{768}$。
2. **第二级（序列级门控注意力池化）**：
   $$\alpha_r = \frac{\exp(\mathbf{w}^\top \tanh(\mathbf{W}_p \mathbf{h}_r))}{\sum_{k=0}^{L+1} \exp(\mathbf{w}^\top \tanh(\mathbf{W}_p \mathbf{h}_k))}, \qquad \mathbf{z}_{\text{pep}} = \sum_{r=0}^{L+1} \alpha_r \mathbf{h}_r$$

---

## 5. 第 4 步：训练机制（动态双重解包 + 变长画布混合掩码扩散）

### 5.1 DataLoader 在线四重动态增广（仅训练期开启，推理期关闭）

每次采样一条多肽时，在 CPU Worker 中依次实时执行：

1. **首尾大环循环移位（Cyclic Shift，$p_{\text{cyc}} = 0.50$，仅首尾主链大环肽触发）**：随机在 $1..L$ 中重选环切开起点并重新挂载首尾 `%91`，消除大环起点人为偏置。
2. **大环锚点编号重排（Ring-ID Permutation，$p = 1.0$）**：若分子含 $C$ 个跨残基桥，从 `{%91 .. %99}` 中均匀无放回随机抽取 $C$ 个锚点替换原编号，保证 9 个大环锚点嵌入向量均得到充分对称训练。
3. **第一重解包 —— 单体随机解包（Monomer Unzipping，概率 $p_1$）**：对每个常规单字母 Token `<X>` $\in \{\text{<G>}..\text{<H>}\}$，独立以概率 $p_1$ 在线展开为 `<m> + MAC_SMILES(X) + </m>`。
4. **第二重解包 —— 化学 BPE-Dropout（概率 $p_2 = 0.10$）**：对所有 `<m> ... </m>` 内部的化学字符串执行 `dropout=0.10` 的随机 BPE 分词，使其以一定概率平滑退化为更细粒度的化学基团直至纯原子序列。

### 5.2 混合预训练目标（50% 化学块 Span-MLM + 50% `<noop>` 变长画布 MDLM）

每个训练 Step 将 Global Batch 对半切分为两个子分支（或按样本 50/50 路由）：

#### 分支 A（50% 样本）：化学块感知 Span-MLM（强化局部精细表征与下游预测微调）
* 固定掩码预算 $p_{\text{mask}} = 0.15$，遵循 80% `<mask>` / 10% 同层级随机替换 / 10% 保持不变。
* **化学块粒度约束（Span Masking Rules）**：在 `<m> ... </m>` 内部严禁单独 Mask 孤立括号 `(`、`)` 或键符 `=`；最小掩码单元必须是以下四者之一：
  1. 单个常规残基宏 Token；
  2. 整个 `<m> ... </m>` 修饰单体；
  3. 完整主链模板 Token 或完整括号闭合侧链子串；
  4. 大环锚点 `%9k`（50% 概率只遮蔽配对中的一端以训练拓扑补全，50% 概率两端同时遮蔽）。

#### 分支 B（50% 样本）：带 `<noop>` 弹性画布的连续时间掩码离散扩散（MDLM，赋予变长生成与改造能力）
* **为什么必须引入 `<noop>` 弹性画布**：若训练时始终按每个修饰单体真实的 BPE 长度铺 `<mask>`，模型会通过 `<mask>` 个数窥探目标基团大小，且推理改造时无法在未知目标长度的前提下跨尺度采样长短不一的非天然侧链。
* **弹性画布构造（Canvas Padding）**：
  * 对该分支样本中 50% 的 `<m> ... </m>` 槽位（含已动态解包的天然残基槽位），从桶集合 $\{6, 8, 12, 16\}$ 中随机抽取一个大于等于当前内部长度 $M_r$ 的画布容量 $K$，在 `</m>` 之前（或随机内部块尾）补入 $K - M_r$ 个 `<noop>` Token。
* **分层低方差噪声采样**：对包含 $B_d$ 条样本的扩散子 Batch，采用分层均匀采样避免单步梯度方差爆炸：
  $$u \sim \mathcal{U}(0, 1), \qquad t_b = 0.15 + 0.85 \times \text{frac}\!\left(u + \frac{b}{B_d}\right) \in [0.15, 1.0]$$
* 按掩码率 $t_b$ 以化学块/整槽位为单位将 Token 替换为 `<mask>`；**凡整个槽位（单字母或整个 `<m>...</m>` 内部）被全掩码时，将该槽位的 `s_idx` 统一置为 `3`（未知粒度态）**。
* **Rao-Blackwellized 连续时间扩散损失**（权重按 $1/t_b$ 缩放，截断上界 $1/0.15$ 保证数值稳定）：
  $$\mathcal{L}_{\text{MDLM}} = \frac{1}{B_d} \sum_{b=1}^{B_d} \frac{1}{t_b} \left( \frac{1}{|\mathcal{M}_b|} \sum_{i \in \mathcal{M}_b} -\log p_\theta(x_{0,i}^{(b)} \mid \mathbf{x}_t^{(b)}) \right)$$

### 5.3 训练期零推理开销的物理与跨尺度锚定辅助损失

为彻底解决纯 MLM 模型在冻结表征（Frozen Probe）和小样本微调上的不稳定问题，在训练期额外挂载两项轻量辅助损失（推理时直接丢弃辅助头，零参数开销）：

1. **理化描述符多任务回归头（$\mathcal{L}_{\text{MTR}}$，权重 $\lambda_1 = 0.10$）**：
   * 仅对低噪声样本（Span-MLM 分支及 MDLM 中 $t_b \le 0.25$ 的样本）计算：取 4.4 节两级池化句向量 $\mathbf{z}_{\text{pep}}$，经双层 MLP 预测 **32 个预计算且 Z-score 标准化的 RDKit 全局理化描述符**（分子量、cLogP、TPSA、HBD、HBA、$F_{\text{sp3}}$、可旋转键数、芳香环数、脂环数、大环环元数、形式净电荷、BalabanJ、BertzCT 等），采用 `SmoothL1Loss`。
2. **同肽跨尺度残基对齐损失（$\mathcal{L}_{\text{align}}$，权重 $\lambda_2 = 0.05$）**：
   * 对每个 Batch 随机抽取 15% 的样本构造“压缩视图 A（$p_1 = 0$）”与“重度解包视图 B（$p_1 = 0.5, p_2 = 0.15$）”，经第一级 `scatter_mean` 得到对应的残基槽位向量 $\mathbf{h}_r^{(A)}, \mathbf{h}_r^{(B)}$，最小化被解包槽位的余弦距离：
     $$\mathcal{L}_{\text{align}} = \frac{1}{|\mathcal{U}|} \sum_{r \in \mathcal{U}} \left(1 - \cos\big(\mathbf{h}_r^{(A)}, \mathbf{h}_r^{(B)}\big)\right)$$

**总预训练损失**：
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Span-MLM}} + \mathcal{L}_{\text{MDLM}} + 0.10\,\mathcal{L}_{\text{MTR}} + 0.05\,\mathcal{L}_{\text{align}}$$

---

## 6. 第 5 步：三段式数据配方与算力调度

考虑到公开真实修饰/大环肽经严格去重后体量在十万级，若与数百万虚拟枚举肽一锅混训易被均匀随机合成分布带偏药化先验，建议将两阶段细化为 **Stage 1 $\rightarrow$ Stage 2a $\rightarrow$ Stage 2b** 三段式课程学习：

| 阶段 | 算力预算占比 | 数据源与样本配比 | 动态解包率 $(p_1, p_2)$ | 学习率与核心目标 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1：生物进化底座与跨尺度拉齐** | **55%** | UniRef50 短链蛋白/多肽（长度 $5 \le L \le 128$）+ PeptideAtlas + Propedia 多肽端（约 **1,500 万条**天然序列） | $p_1 = 0.25$<br>$p_2 = 0.10$ | Peak LR `3e-4`（Cosine 衰减至 `1e-4`）<br>掌握天然多肽二级结构进化规律，彻底打通单字母与全原子隐空间 |
| **Stage 2a：虚拟药化修饰与大环拓扑注入** | **30%** | **30%** Stage 1 天然回放 + **70%** 基于药化反应规则合成枚举的虚拟修饰/大环肽库（D-扫描、$N$-甲基化、类肽、二硫键/内酰胺/RCM 订书交联、PEG/脂化封端，约 **300–500 万条**） | $p_1 = 0.15$<br>$p_2 = 0.10$ | LR `1.5e-4` $\rightarrow$ `5e-5`<br>全面掌握非天然立体化学、非酰胺主链以及 `%91..%99` 多环交联语法 |
| **Stage 2b：真实药化与专利多肽退火精调** | **15%** | **20%** 天然肽 + **20%** 虚拟肽 + **60%** 高置信度真实修饰/大环肽（ChEMBL 多肽 + CycPeptMPDB + DBAASP + SureChEMBL 专利多肽，去重约 **15–40 万条**高权重过采样） | $p_1 = 0.10$<br>$p_2 = 0.05$ | LR `5e-5` $\rightarrow$ `5e-6`（线性退火）<br>将生成先验与表征密度收敛到真实成药多肽与临床管线化学分布上 |

**推荐优化器与硬件超参**：
* 优化器：`AdamW`（$\beta_1 = 0.9, \beta_2 = 0.95$, `weight_decay = 0.01`，对 RMSNorm 权重与 Embedding 禁用 weight decay，梯度裁剪 `max_grad_norm = 1.0`）。
* 混合精度：`bfloat16` + FlashAttention-2 + Sequence Packing（多条短肽拼接进同一 `2048` 窗口并传入 `cu_seqlens` 隔离跨样本注意力，吞吐量可再翻 **2.5–3.5 倍**！）。

---

## 7. 第 6 步：推理期约束解码（~99.5%+ 合法生成）与下游任务用法

### 7.1 迭代去噪生成与位点定向改造流程（`sampler.py`）

1. **画布初始化**：
   * **全序列从头设计（如设计 10 元首尾大环肽）**：铺设 `pos 0 = <N_H>`, `pos L+1 = <C_NONE>`；首残基铺 `<m> N %91 <mask>*K </m>`，中间位点按需求铺 `<mask>`（仅限天然）或 `<m> <mask>*K </m>`（开放全部天然+非天然空间，默认 $K=8$），末残基铺 `<m> <mask>*(K-1) )C(=O) %91 </m>`。
   * **热点残基药化改造（Lead Optimization）**：保留已知活性多肽骨架不变，仅将待优化的 1–3 个易酶切位点替换为 `<m> <mask>*8 </m>`，执行局部掩码扩散去噪（Inpainting）。
2. **置信度引导迭代去噪（Confidence-Guided Unmasking，步数 $T = 16 \sim 32$ 步）**：
   * 每步前向预测所有剩余 `<mask>` 位点的概率分布，按余弦调度（Cosine Unmasking Schedule）冻结置信度最高的一批 Token，低置信度位点保持 `<mask>` 进入下一步协同精修。
3. **轻量级有限状态语法掩码（`grammar_mask.py`，零重训成本保合法）**：
   在最后几步去噪或自左向右槽位消歧时，实时维护一个极简语法状态机屏弊非法 Token Logits：
   * **区域隔离**：`<m>...</m>` 外部严禁采样 Tier 2/3 化学片段；`<m>...</m>` 内部严禁采样 Tier 1 单字母宏 Token。
   * **括号平衡栈**：在每个 `<m>...</m>` 内部实时累计左括号净深度 $d_{\text{paren}}$；任何时刻禁止 $d_{\text{paren}} < 0$，且到达 `</m>` 时必须满足 $d_{\text{paren}} = 0$。
   * **局部环闭合**：同一个 `<m>...</m>` 内所有开启的单位数字环 `1..6` 必须在 `</m>` 前出现偶数次完成闭合。
   * **全局大环配对**：整条序列结束前，任何出现过的 `%91..%99` 锚点在全局出现总次数必须恰好为 **2**；且若 `pos L` 末尾含 `C(=O)%9k`，强制锁定 `pos L+1 = <C_NONE>`。
   * **终态 RDKit 校验**：对 `"".join()` 产物执行 `Chem.MolFromSmiles(s, sanitize=True)` 做最终化合价过滤。

### 7.2 下游性质预测微调标准范式

* **单肽性质回归/分类**（CycPeptMPDB PAMPA 透膜性、PepMSND 血浆半衰期、CellPPD 穿膜肽、抗菌肽、聚集倾向）：
  * 推理关闭动态解包（$p_1 = 0, p_2 = 0$）；
  * 取最后一层（或最后 4 层加权平均）隐状态，经 **4.4 节两级残基池化** 得到 $768$ 维向量 $\mathbf{z}_{\text{pep}}$（若含实验环境参数如 `pH`，在送入 MLP 头前与 $\mathbf{z}_{\text{pep}}$ 拼接）；
  * 小数据集（$N < 1,000$）：优先使用 `LoRA (r=16, alpha=32)` + 池化回归头微调，或冻结底座提取特征接 `XGBoost / MLP`；中等以上数据集执行分层学习率全量微调（底座 `2e-5`，预测头 `1e-4`）。
* **多肽-靶点蛋白相互作用建模**（Propedia / BioLiP）：
  * 输入格式：`<bos> [多肽 MAC-SMILES Token 序列] <sep> [靶点蛋白口袋或全长单字母序列 <A>..<Y>] <eos>`（跨 `<sep>` 的 `r_idx` 自动 `+64`）；
  * 一条 20 aa 修饰环肽（~35 tokens）+ 300 aa 靶点蛋白（300 tokens）总长仅 **~340 tokens**，单张 GPU 可轻松跑大 Batch 交叉注意力复合物亲和力与结合位点预测！

---

## 8. 分阶段落地里程碑与验收红线（Milestone Checklist）

严格按以下 5 个里程碑推进，**前一步未通过验收红线前绝不进入下一步**：

### Milestone 1：MAC-SMILES 化学切分器与黄金不变量验证（预计 3–5 天）
* **开发内容**：实现 `standardize.py`, `canonical_monomers.py`, `decomposition.py`, `chirality.py`。
* **强制验收红线**：
  1. 构建涵盖 8 类高难拓扑的单元测试集（20 天然肽、全 D-逆向肽、$N$-甲基化环孢素类、类肽 Peptoid、二硫键双环肽、RCM 烯烃双键订书肽、CycPeptMPDB 首尾大环肽、司美格鲁肽级侧链脂化分支肽）；
  2. 在 CycPeptMPDB 全库（~7,000+ 环肽）上跑批处理切分：**成功切分率 $\ge 98\%$，且切分成功样本的 `CanonIsomericSMILES("".join(slots)) == CanonIsomericSMILES(orig)` 立体化学无损一致率必须达到严格的 `100.00%`（零静默手性翻转）**。

### Milestone 2：512 维分词器与动态解包管线（预计 2–3 天）
* **开发内容**：实现 `vocab.py`（训练 380 个药化 BPE Motif 并封装为 512 词表）、`tokenizer.py`、`dynamic_unzip.py`。
* **强制验收红线**：
  1. 词表总大小严格等于 `512`；
  2. 在 ChEMBL 多肽 + CycPeptMPDB 全集上测试 `encode -> decode`：**`[UNK]` 出现率严格为 `0.000%`**；开启 `p1=0.5, p2=0.2` 随机解包循环 100 次后解码回拼，RDKit 异构 SMILES 一致率严格为 **`100.00%`**；
  3. 30 aa 含 3 处修饰的大环肽平均 Token 总长控制在 **$\le 50$ tokens**。

### Milestone 3：2D-RoPE 模型骨干与单元测试（预计 2–3 天）
* **开发内容**：实现 `rope_2d.py`, `backbone.py`（含 `cu_seqlens` Sequence Packing）、`pooling.py`, `heads.py`。
* **强制验收红线**：
  1. **跨尺度位置不变性测试**：构造一条 20 aa 多肽，固定随机初始化权重，将第 10 位 `<F>` 展开为 15 个原子级 Token，断言第 3 位 `<A>` 与第 17 位 `<L>` 在第 1 层 Attention 中的 $QK^\top$ 原始打分在展开前后误差 **$< 10^{-6}$**；
  2. 单卡 BF16 + FlashAttention-2 + Packing 前反向吞吐与梯度数值稳定性（无 NaN）验证通过。

### Milestone 4：小规模冒烟预训练与基准验证（预计 3–5 天）
* **开发内容**：先用 50 万条天然肽 + 10 万条修饰/环肽跑通混合损失（`Span-MLM + <noop>-MDLM + MTR + Align`）小规模预训练闭环。
* **强制验收红线**：
  1. 验证集上压缩态与全原子解包态的残基级余弦相似度稳步收敛至 **`> 0.85`**；
  2. 在 **CycPeptMPDB PAMPA**（Random Split 与 Murcko Scaffold Split）上跑冻结线性探测（Frozen Probe）与微调，确认显著击败 MorganFP + RDKit 描述符基线；
  3. 用约束解码采样 1,000 条从头生成环肽与位点改造多肽：**RDKit 化学合法率 $\ge 99\%$，大环成环闭合率 $\ge 98\%$**。

### Milestone 5：全量三阶段预训练与全套榜单评测
* **开发内容**：按第 6 节配方跑完 Stage 1 $\rightarrow$ Stage 2a $\rightarrow$ Stage 2b 全量 ~156M 模型。
* **对标评测矩阵**：
  * **性质预测**：CycPeptMPDB（透膜性 $R^2$/AUROC，对标 HELM-BERT 与 PeptideCLM-2）、CellPPD-Mod（修饰穿膜肽 MCC）、AmpHGT（天然训练 $\rightarrow$ 非天然测试 OOD 泛化 MCC）、PepMSND（血浆稳定性）、聚集倾向预测；
  * **复合物交互**：Propedia 多肽-蛋白质相互作用预测；
  * **生成与改造**：固定靶点热点骨架下的非天然位点替换亲和力/透膜性多目标优化与多样性评估。
