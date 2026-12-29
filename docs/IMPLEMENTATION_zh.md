# MAC-PepLM 实现说明

> 这是仓库里的副本。文中 `/scratch/duz`、`/home/people/duz` 是 Sonic 上的路径，`/workspace` 是租用机器上的路径；`/workspace/diag/` 里的脚本在 `checks/`，输出在 `logs/checks/`。

**已跑完（2026-12-29），结果和注意事项见 `REPORT_zh.md`。** 模型、日志、逐条预测和当时的代码在 `/scratch/duz/PepScale/runs/vm1/`。
项目负责人决定这一趟之后不再做新的计算。

方案原文：`SPEC_zh.md`。代码在 `src/mac_peplm/`，目录结构与方案第 1 节一致。
数据、权重、日志在 `/scratch/duz/PepScale/`，结果写到 `results/<campaign>/`。

## 运行

```bash
python3 hpc/submit.py --campaign <名字> --after <数据任务ID> --email <邮箱> --submit
```

提交时会把代码冻结到 `/scratch/duz/PepScale/runs/<名字>/source`，之后改项目代码不影响已提交的任务。

    m1 → m2 →（数据、flash-attn 就绪）→ plan → m3 → smoke → m4 → stage1 → stage2a → stage2b → downstream（3 个种子）→ finalize

所有依赖都是 `afterok`：任何一条红线没过，后面的任务自动取消，并收到 mac_m* 的 FAIL 邮件。
门控结果在 `results/<名字>/gate_m*.json`。`--from-stage1` 可以在 m4 未通过时继续全量训练，**只在项目负责人决定后使用**。

## 数据（`/scratch/duz/PepScale/data/built`）

| 文件 | 内容 | 构建脚本 |
|---|---|---|
| `natural.*` | 1376 万条天然肽：UniRef50 1224 万，PeptideAtlas 150 万（原有 537 万，冗余高，设了上限），Propedia，DBAASP | `tools/build_natural.py` |
| `real.*` | 38.2 万条真实肽：SureChEMBL 26.5 万，ChEMBL 37 6.8 万，CREMP 3.6 万，DBAASP 0.7 万，CycPeptMPDB 0.6 万 | `tools/build_real.py` |
| `virtual.*` | 约 400 万条虚拟修饰/大环肽 | `tools/build_virtual.py` |
| `vocab.json` | 512 词表 | `tools/build_vocab.py` |

- 10 个下游测试集里的分子（6083 个）和 Propedia 测试肽已从预训练数据中剔除。旧项目的 MLM 语料没有剔除，比较时要注意。
- DBAASP 列表接口不标注首尾成环和二硫键配对，所以修饰肽只取 C 端酰胺化、Cys 不超过 1 个的条目。
- PeptideAtlas 是 CC BY-NC 4.0 许可，商用前要重新评估。

## 与方案不同的地方

1. **第 15 个骨架模板** `)C(=O)%` 换成 `C(=O)`。`%9k` 总是先被切开，原模板永远不会出现。
2. **半开放的骨架模板不参与 BPE 合并**。方案 3.1 要求永远切成三段，3.2 又允许跨括号合并，这里以 3.1 为准。
3. **手性不用"跨过奇数个分支就翻转"的规则修补**，改为由邻居书写顺序的置换奇偶直接算出 `@`/`@@`。方案的规则是它的特例。
4. **MDLM 分支有 1/4 的 `<m>` 块按单个 token 掩码**。采样器逐 token 揭示，训练时必须见过这种状态。
5. **序列拼接不固定为 2048 窗口**，而是把整个 micro-batch（约 3.2 万 token）拼成一条，用 `cu_seqlens` 隔开。
6. **天然肽的描述符按残基求和**，不逐条跑 RDKit。32 个里有 29 个与 RDKit 误差小于 1e-3，FractionCSP3 由求和得到的计数相除；BalabanJ 和 BertzCT 不可加，对天然肽屏蔽。非负的广延量先取 log1p。
7. **下游没有做 LoRA**。流程沿用旧项目（相同划分、evidential head、100 epoch），编码器学习率按方案用 2e-5。
8. **只训练 1 个预训练种子**，下游 3 个种子。旧模型是 3 个预训练种子，标准差含义不同。

9. **GPU 上把归一化、RoPE 和 SwiGLU 用 `torch.compile` 融合**，权重和数学定义不变。L40S 实测 3.9 万 → 9.4 万 token/s，
   梯度与普通版最大相差 0.3%（bf16 舍入），m3 门控会检查。`MacConfig(compiled=False)` 可关闭。Sonic 上 2026-12-28 提交的快照没有这个改动。
10. **对齐损失改成对比形式**（从正式第一阶段起，2026-12-28）：每个残基要在整批残基里认出自己的另一种写法，温度 0.1，权重仍是 0.05；
   视图 B 的打散概率从 0.15/0.3/0.6/1.0 里均匀抽取。没有负样本的写法试过两种，都坍缩了：
   - 方案原文的余弦（试训，6521 步）：随机两个残基的余弦也有 0.997，槽位向量模长平方的 99.7% 是一个公共常数。
   - 减均值后的余弦（第一阶段第 1 次尝试，1000 步）：98.6% 的方差落在一个方向上，有效维度 1.0。
   训练日志里的 `cos_random`、`align_hit`、`slot_dims` 用来监视坍缩。余弦 > 0.85 这条线单独看没有意义，要和随机配对的余弦一起看。
   阶段 1/2b 的 `max_tokens` 相应放宽到 40000，2a 到 42000。
11. **M4 没有完整通过就进入了大规模训练**，由项目负责人决定（2026-12-28）。全原子余弦 0.734（红线 0.85）没过，生成的两条过了，PAMPA 部分没有跑完。
   记录在 VM 的 `gates/m4_waived.json`。
   后补的 PAMPA 冻结探针（`/workspace/diag/probe2.py`，每个检查点自动测，结果在 `/workspace/diag/probe_track.txt`；R²，随机划分 / 骨架划分）：

   | 模型 | 随机 | 骨架 |
   |---|---|---|
   | Morgan+RDKit 岭回归 | 0.526 | 0.423 |
   | 试训（天然 70% + 虚拟 15% + 真实 15%） | 0.575 | 0.261 |
   | 阶段 1 结束（只有天然肽） | 0.450 | 0.174 |
   | 阶段 2a 第 8,000–14,000 步平均 | 0.531 | 0.329 |
   | 阶段 2a 第 15,000–19,342 步平均 | 0.538 | 0.318 |
   | 阶段 2a 结束 | 0.543 | 0.304 |
   | 阶段 2b 第 1,000–9,638 步平均 | 0.564 | 0.343 |
   | 阶段 2b 结束（最终模型） | 0.567 | 0.326 |

   相邻检查点之间骨架划分会上下波动 0.05–0.08，单个点不能当真。
   阶段 2a 日志里天然肽验证损失从 4.54 变成 5.36 只是遮盖设置不同（p1 0.25 → 0.15）；用同一批数据、同样的遮盖重测，阶段 1 模型是 5.349，2a 第 14,000 步是 5.356；换成 2b 的遮盖，2a 模型是 5.920，最终模型是 5.914，没有遗忘。

## 在 VM 上运行

没有 Slurm 的机器用 `hpc/run_local.sh`，迁移包由 `tools/make_bundle.sh` 生成，运行方法见 `README.md`。

下游评测的 3 个种子同时跑：`hpc/run_local.sh` 自己跑 42，`hpc/downstream_parallel.sh`（VM 上 tmux 会话 `seeds`）等 stage2b 完成后同时跑 43 和 44。
每个种子有一把锁，主流程轮到还没跑完的种子时会等它跑完，再跳过已完成的任务。同一个分子在一个进程里只解析一次。评测内容没有变。

## PepBenchmark 评测（arXiv 2604.10531，PepBenchData-50）

主流程结束后自动运行：`hpc/pepbench_after.sh`（VM 上 tmux 会话 `pepbench`）等 stage2b 完成且 `run_local.sh` 退出，再评测 `stage2b/model.pt`。

- 协议照论文：微调最多 50 轮，批量 64，学习率 5e-5 线性降到 0，验证损失早停（耐心 5），5 组（训练种子，划分种子）。天然肽 26 个数据集用 hybrid 划分，
  非天然肽 5 个用 ECFP 划分，肽-蛋白 3 个用蛋白冷启动划分（ESM2-150M 蛋白向量固定，批量 16，学习率 1e-4）。共 34 个数据集、170 次运行。
- 脚本：`tools/prepare_pepbench.py`（切分缓存、与预训练语料的重叠标记）、`hpc/run_pepbench.py`、`hpc/summarize_pepbench.py`；论文成绩在 `configs/pepbench_paper.csv`。
- 对照：同一脚本跑 ESM2-8M（26 个天然数据集，22 个分类集平均 80.0，论文 80.3）和 ECFP6 随机森林（5 个非天然数据集，4 个分类集平均 95.7，论文 95.9）。
- **3 个肽-蛋白数据集的蛋白向量和论文不同**：这里取 `<cls>` 向量（基准代码自己运行蛋白模型时的做法），论文的分数对应作者预先算好的整条平均向量。
  `peptide-llm/PEPBERT-PEPBENCH` 的对照：ESM2-8M 在 PpI 上用 `<cls>` 是 51.7，用平均是 62.6，论文 60.2。所以这 3 个数据集只能和同样用 `<cls>` 的结果比，没有用平均向量重跑。
- 和旧模型在同样测试肽上的两两比较：`hpc/compare_pepbench.py`，结果是 `results/pepbench/paired.csv` 和 `unseen.csv`。
- 释出的非天然数据集行数比论文表里略少，比较时以重跑的随机森林为准。约 1.55 万个非天然分子里有 13 个写不成 MAC-SMILES，用一个甘氨酸代替，保留在数据里。
- **重叠**：4 个非天然分类数据集（nc-antibacterial / nc-antifungal / nc-antimicrobial / nc-hemolytic）的阳性有 75% / 71% / 76% / 67% 在 `real.*` 里，
  阴性是 0%（人工生成），模型可能靠熟悉程度区分。用试训模型实测（每个分子约见过 11 次）：不微调、只看掩码预测的似然，区分阴性与"见过的阳性"的 ROC-AUC 是
  0.73 / 0.62 / 0.76（抗菌 / 抗微生物 / 溶血），与"在语料里但试训模型没见过的阳性"是 0.75 / 0.63 / 0.73，没有测出见过带来的好处。正式模型在 stage2b 里每个分子约见 18 次，仍不能排除。
  `tools/exclude_pepbench.py OUT nc-antibacterial nc-antifungal nc-antimicrobial nc-hemolytic` 只剔除这 4 个数据集的分子（382,226 → 380,561 条）。
  VM 上备好了 `/workspace/pepbench/real_filtered_cls` 和 `/workspace/pepbench/swap_real.sh`，**但没有换上**：项目负责人 2026-12-29 决定用原语料跑完，
  所以这 4 个数据集的成绩必须注明"约七成阳性分子在预训练中见过"。以后要换，stage2b、下游评测和 PepBenchmark 都得重跑。
  PAMPA 是回归任务，没有阳性/阴性不对称，靠分开报告"见过/没见过"处理，不剔除，以免削弱环肽透膜性任务。
  天然肽数据集也有 2%–79% 出现在 `natural.*` 里，汇总表另列"没见过的测试肽"的成绩。

## 对方案的疑问

- **5.2 的 MDLM 损失多乘了一次 1/t**。先按被掩码数取平均、再乘 1/t，会让低噪声样本的权重偏大；无偏的 ELBO 应该除以可掩码的总长度。目前按方案原文实现，位置在 `training/losses.py`。
- **M4 的基线红线已放宽**（项目负责人 2026-12-28 决定：与基线相当、不差太多即可继续）。现在的判定是 PAMPA 两种划分上，
  冻结线性探测和微调的 R² 都不比各自的 Morgan+RDKit 基线低超过 0.10（`hpc/gate_m4.py` 的 `BASELINE_MARGIN`，数值由实现者选定）。
  方案原来的"显著超过"仍会计算并写进 `gate_m4.json`，但不再拦截。其余三条红线（余弦 > 0.85、合法率 ≥ 99%、成环率 ≥ 98%）不变。

## 测试

```bash
export PYTHONPATH=src:/scratch/duz/PepScale/pylibs OMP_NUM_THREADS=1
/home/people/duz/.conda/envs/peptide-llm/bin/python -m pytest -q tests
```

flash-attn 2.8.3 和 pyarrow 装在 `/scratch/duz/PepScale/pylibs`，没有改动 conda 环境 `peptide-llm`。
PyPI 的预编译包与 torch 2.6.0+cu124 的 ABI 不匹配，必须从源码编译（`FLASH_ATTENTION_FORCE_BUILD=TRUE`）。
