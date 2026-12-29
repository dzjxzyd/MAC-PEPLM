# MAC-PepLM: one language model for natural, modified and cyclic peptides

A bidirectional encoder with 157 M parameters. Every residue is written as a small SMILES fragment that keeps its own slot in the chain ("MAC-SMILES"). Joining the fragments gives the exact molecule back, stereochemistry included,
and 512 tokens cover all of them, so an unusual residue is never an unknown token. The model was pretrained on natural, virtual and real modified peptides with masked-span prediction and masked diffusion.

Everything here was run on 28 and 29 December 2026 on one rented NVIDIA L40S: about 20 hours of pretraining and 5 hours of evaluation. This repository holds the code, every score, the predictions and the logs. The weights are [not included](#weights).

**In short: the model is not better overall than the much smaller models before it.** Its frozen vectors give the best membrane-permeability predictions. After fine-tuning it is level with the older models.
On natural peptides, above all in small data sets, and on peptide-protein binding it is worse.

## Results

"Frozen" means that only a prediction head is trained on the fixed vectors, "fine-tuned" that the whole network is trained. Mean ± standard deviation over three seeds. Bold: better than every older model.

### Membrane permeability (R², higher is better)

| task | frozen: this model | frozen: best older model | fine-tuned: this model | fine-tuned: best older model |
|---|---|---|---|---|
| all assays, random split | **0.665 ± 0.012** | 0.645 ± 0.017 (bsmi) | 0.657 ± 0.008 | 0.668 ± 0.005 (struct) |
| all assays, scaffold split | **0.567 ± 0.007** | 0.523 ± 0.071 (plain) | **0.556 ± 0.017** | 0.544 ± 0.017 (hsmi) |
| PAMPA, random split | **0.800 ± 0.003** | 0.779 ± 0.014 (bsmi) | 0.821 ± 0.005 | 0.822 ± 0.006 (struct) |
| PAMPA, scaffold split | **0.586 ± 0.004** | 0.546 ± 0.019 (hsmi) | 0.557 ± 0.029 | 0.575 ± 0.026 (bsmi) |
| Caco2, random split | 0.619 ± 0.051 | 0.702 ± 0.018 (biln) | 0.728 ± 0.032 | 0.732 ± 0.050 (biln) |
| Caco2, scaffold split | 0.538 ± 0.051 | 0.646 ± 0.013 (biln) | 0.562 ± 0.053 | 0.722 ± 0.010 (helm) |

### Peptide-protein binding (ROC-AUC, frozen)

| task | this model | range of the older models | place |
|---|---|---|---|
| Propedia, random split | 0.934 ± 0.005 | 0.951 to 0.971 | 9 of 9 |
| Propedia, aCSM split | 0.804 ± 0.004 | 0.851 to 0.873 | 9 of 9 |
| ChEMBL, random split | 0.992 ± 0.001 | 0.989 to 0.992 | level with the best |
| ChEMBL, split by protein family | 0.795 ± 0.053 | 0.779 to 0.839 | 8 of 9 |

The low Propedia scores are not an artefact of the evaluation code: fed with the vectors of the older `helm` model, the same code gives 0.868, the score that model had before (`logs/checks/ppi_equivalence.txt`).

The older models were trained by us on about 75,000 peptides, three pretraining seeds each: `helm` (HELM-BERT retrained on HELM strings), `biln` and `biln_half` (BILN strings; the second with half the width, 14 M parameters), `hsmi` and `bsmi` (HELM and BILN with
the SMILES of unusual residues written out), `dual` (residue sequence and chemical structure trained together), `plain` and `struct` (a simpler encoder on `bsmi` strings, without and with a structure loss). All scores: `results/downstream/`.

### PepBenchmark ([arXiv 2604.10531](https://arxiv.org/abs/2604.10531), five splits each)

ROC-AUC in %, higher is better, guessing gives 50. MAE: lower is better. The older models were tested on the same peptides in the repository PEPBERT-PEPBENCH.

| data sets | this model | HELM-BERT | PepBERT-large-UniParc | ESM2-8M | random forest | best in the paper |
|---|---|---|---|---|---|---|
| natural peptides, 22 classification sets | 77.8 | 80.4 | 80.8 | 80.3 | 79.2 | 81.5 (ESM2-150M-F) |
| natural peptides, 4 regression sets, MAE | 0.533 | 0.494 | 0.512 | 0.504 | 0.554 | 0.469 (ESM2-650M) |
| modified peptides, 4 classification sets | **97.4** | 96.7 |  |  | 95.7 | 96.0 (XGBoost) |
| modified peptides, permeability, MAE | 0.646 | 0.665 |  |  | 0.644 | 0.649 (random forest) |

- **Natural peptides:** 2.6 points below HELM-BERT (95 % interval 1.1 to 4.3). The gap comes from the 13 sets with at most 5,000 peptides (4.3 points); in the 9 larger ones it is 0.2 points.
- **Modified peptides:** the lead over HELM-BERT (+0.7) is within the error (-1.1 to +3.2).

Every data set: `results/pepbench/summary.md`. Differences on identical splits: `results/pepbench/paired.csv`.

### What to keep in mind

1. **One pretraining run.** The standard deviations of this model come from three fine-tuning seeds on the same pretrained weights, those of the older models from three separate pretraining runs. Differences of about 0.02 mean nothing here.
2. **The downstream test molecules were removed from the pretraining data of this model, but not from those of the older ones.** This works slightly against this model.
3. **Four modified-peptide classification sets overlap with the pretraining data:** 67 to 76 % of their positives were seen, without labels, and none of the negatives. On test peptides that were never seen, this model and HELM-BERT are level
   (94.3 and 95.0 on the three sets with enough positives, `results/pepbench/unseen.csv`). High scores on these sets also say little in general: whether the C-terminus is amidated already gives 85 to 90.
4. **The three PepBenchmark interaction sets are not comparable with the paper.** They were run with the `<cls>` vector of the protein model; the paper's scores correspond to the mean over the protein. With `<cls>`, every model tested on `PpI` is close to guessing
   (this model 49.6, HELM-BERT 50.3, ESM2-8M 51.7, PepBERT-large-UniParc 56.0).
5. **The learning rate of PepBenchmark (5e-5) is the paper's** and was not tuned for this model.
6. **One quality gate before the large run was not passed but waived** (`results/training/gates/m4_waived.json`). It found that the alignment loss of the plan collapses; the loss was then replaced by a contrastive one, see `docs/IMPLEMENTATION_zh.md`, point 10.

## Model and training

24 layers, width 768, 12 heads, SwiGLU, FlashAttention-2 on packed sequences. Rotary positions have two parts, the residue number and the place inside the residue, so writing one residue out in atoms does not move the others.
The peptide vector is made in two steps: tokens to residues (mean), residues to peptide (gated attention).

Half of the batch learns masked spans, half masked diffusion on a canvas with empty slots. Two small losses are added: 32 RDKit descriptors of the molecule, and a contrastive loss that pulls together two spellings of the same residue.

| stage | data mix | steps | tokens | time |
|---|---|---|---|---|
| 1 | natural peptides only | 35,771 | 3.4 billion | 11.0 h |
| 2a | 30 % natural, 70 % virtual modified and macrocyclic | 19,342 | 1.8 billion | 6.1 h |
| 2b | 20 % natural, 20 % virtual, 60 % real modified | 9,638 | 0.9 billion | 3.0 h |

| corpus | peptides | sources |
|---|---|---|
| natural | 13.8 million | UniRef50 (5 to 128 residues), PeptideAtlas human 2026-01, DBAASP, Propedia |
| virtual | about 4 million | made from natural sequences by reaction rules (`tools/build_virtual.py`) |
| real | 382,226 | SureChEMBL, ChEMBL 37, CREMP, DBAASP, CycPeptMPDB |

## Folders

| path | content |
|---|---|
| `src/mac_peplm/` | the package: chemistry (`chem`), tokenizer, data, model, training, inference |
| `tools/` | build the corpora, the vocabulary and the PepBenchmark input |
| `hpc/` | run everything: gates, training chain, downstream and PepBenchmark evaluation, summaries |
| `configs/` | templates; `configs/run/` the exact settings of the run; `pepbench_paper.csv` scores read from the paper's LaTeX |
| `tests/` | unit tests |
| `data/` | vocabulary, descriptor statistics, counts of the corpora |
| `results/downstream/`, `results/pepbench/` | tables; `runs/` holds the metrics and the predictions of every run |
| `results/training/` | training curves, step plan, gates; `stage1_attempt1_metrics.jsonl` is the first attempt, stopped because of the collapse |
| `checks/`, `logs/checks/` | single questions asked during the run and the answers |
| `logs/` | everything the runs printed |
| `environment/` | package versions and the machine |
| `docs/` (Chinese) | `SPEC_zh.md` the plan, `IMPLEMENTATION_zh.md` what was built differently and why, `REPORT_zh.md` the results |

## Use the model

```python
import torch
from mac_peplm.data.sources import BUILT, sequence_slots
from mac_peplm.inference.embedder import embed, load_model, smiles_slots
from mac_peplm.tokenizer.tokenizer import MacTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = MacTokenizer(BUILT / "vocab.json")
model = load_model("model.pt", device, attention=None if device.type == "cuda" else "sdpa")   # the default needs flash-attn and a GPU

peptides = [sequence_slots("GIGKFLHSAKKFGKAFVGEIMNS"),               # natural peptide with free ends
            sequence_slots("GIGKFLHSAKKFGKAFVGEIMNS", c_cap="N"),    # the same, C-terminus amidated
            smiles_slots("CC(C)C[C@@H]1NC(=O)[C@@H](Cc2ccccc2)N(C)C(=O)[C@H](C)NC(=O)[C@@H]2CCCN2C1=O")]   # any peptide as SMILES, here a cyclic one
z = embed(model, tok, peptides, device)                              # one vector of 768 numbers per peptide
```

```bash
pip install -r environment/requirements.txt          # Python 3.11
export PYTHONPATH=$PWD/src:$PWD/hpc MAC_BUILT=$PWD/data
```

`flash-attn` 2.8.3 has to be compiled for torch 2.6.0 (`FLASH_ATTENTION_FORCE_BUILD=TRUE`); without it use `attention="sdpa"`.

## Check and rebuild without a GPU

```bash
export PYTHONPATH=$PWD/src:$PWD/hpc MAC_BUILT=$PWD/data
python -m pytest -q tests --ignore tests/test_dataset.py                     # that one needs the training data
export PEPBENCH_CACHE=$PWD/results/pepbench                                  # tables again from the saved predictions
python hpc/summarize_pepbench.py --results results/pepbench/runs --paper configs/pepbench_paper.csv --out rebuilt --extra ../PEPBERT-PEPBENCH/tables/per_dataset.csv
python hpc/compare_pepbench.py --mac results/pepbench/runs --old ../PEPBERT-PEPBENCH/results --seen results/pepbench/seen.json --out rebuilt
```

The last two lines expect the repository PEPBERT-PEPBENCH in the folder next to this one. Without it, leave out `--extra` and the last line.

## Run it again

1. Data: download the sources, then `tools/build_natural.py`, `build_real.py`, `build_vocab.py`, `build_virtual.py`, `build_stats.py`. Paths come from `src/mac_peplm/data/sources.py` and can be set with `MAC_SCRATCH`, `MAC_BUILT` and `MAC_OLD`.
2. One machine: put this repository in `HOME/code`, the built data in `HOME/data/built`, the downstream splits in `HOME/old` and `flash-attn` in `HOME/pylibs`, then

   ```bash
   PYTHON=/path/to/python hpc/run_local.sh NAME        # m1 m2 plan m3 smoke m4 stage1 stage2a stage2b downstream finalize
   ```

   It stops at a missed gate, and the same command continues an interrupted run. On a Slurm cluster: `hpc/submit.py`.
3. PepBenchmark: `tools/prepare_pepbench.py`, `hpc/run_pepbench.py`, `hpc/summarize_pepbench.py`.

`hpc/submit.py`, `cpu.sh`, `gpu.sh`, `pepbench_after.sh`, `tools/make_bundle.sh` and the scripts in `checks/` carry the paths of the machines they ran on.

## Weights

`model.pt` of the final model has 631 MB, more than GitHub accepts for one file. It is kept on the Sonic cluster in `/scratch/duz/PepScale/runs/vm1/stage2b/`, next to the models after stage 1 and stage 2a.
SHA-256 of the final model: `6b0d2472fc166bc65bb8dd5de6cb483d24fa9099fa3d38c94383ebf3f3d921db`.

## Sources and licences

The training data are not included. PeptideAtlas is CC BY-NC 4.0; check the terms of every source before any commercial use.
`src/mac_peplm/training/evidential.py` and `metrics.py` are copied from [HELM-BERT](https://github.com/clinfo/HELM-BERT) (MIT, see `THIRD_PARTY_NOTICES.md`). No licence has been chosen for the rest of this repository.
