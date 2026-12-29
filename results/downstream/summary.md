# MAC-PepLM `vm1`

Downstream runs finished: 78/78.

## Gates

**m1: passed**

- ok | unit tests, 8 hard topologies: 16 passed in 0.42s (required all pass)
- ok | CycPeptMPDB split rate %: 100.0 (required >= 98)
- ok | stereo-exact round trip of split molecules %: 100.0 (required = 100.00)

**m2: passed**

- ok | tokenizer tests (incl. 30-mer <= 50 tokens): 18 passed in 0.99s (required all pass)
- ok | vocabulary size: 512 (required = 512)
- ok | encodings with an unknown token: 0 (required = 0)
- ok | decoded molecules that differ: 0 (required = 0)

**m3: passed**

- ok | RoPE invariance (< 1e-6) and grammar tests: 9 passed in 8.03s (required all pass)
- ok | flash vs padded attention, max relative gap: 0.0006509384838864207 (required < 0.05 (bf16))
- ok | compiled vs eager gradients, max relative gap: 0.0034010738600045443 (required < 0.02 (bf16))
- ok | finite loss and gradients, 60 steps: True (required true)
- ok | loss falls on repeated batches: 16.03 -> 6.25 (required lower)
- ok | peak memory / GPU memory: 0.5609518697436031 (required < 0.92)

**m4: NOT passed, waived by the project owner**

- waived_by_project_owner: 2026-12-28 16:00:02
- residue cosine, one-letter vs fully atomised (required > 0.85): 0.734
- random residue pairs: 0.9969
- generated molecules valid (required >= 0.99): 0.997
- generated rings closed (required >= 0.98): 1.0
- PAMPA vs Morgan+RDKit: not finished
- change before stage1: alignment cosine centred on the shared mean; view B BPE dropout drawn from 0.15/0.3/0.6/1.0; max_tokens 37000 -> 40000

## Downstream, mean over seeds (R2 for permeability, ROC-AUC for PPI)

MAC-PepLM: one pretraining seed, three downstream seeds. The other arms: three pretraining seeds. Same splits.

### full

| benchmark | mac_peplm | biln | biln_half | bsmi | dual | helm | hsmi | plain | struct |
|---|---|---|---|---|---|---|---|---|---|
| permeability_caco2_random | 0.728 | 0.732 | 0.720 | 0.720 | 0.720 | 0.700 | 0.669 | 0.715 | 0.725 |
| permeability_caco2_scaffold | 0.562 | 0.721 | 0.675 | 0.662 | 0.366 | 0.722 | 0.663 | 0.637 | 0.576 |
| permeability_pampa_random | 0.821 | 0.812 | 0.802 | 0.814 | 0.802 | 0.807 | 0.805 | 0.803 | 0.822 |
| permeability_pampa_scaffold | 0.557 | 0.417 | 0.425 | 0.575 | 0.378 | 0.422 | 0.562 | 0.567 | 0.508 |
| permeability_random | 0.657 | 0.663 | 0.648 | 0.654 | 0.634 | 0.654 | 0.637 | 0.660 | 0.668 |
| permeability_scaffold | 0.556 | 0.464 | 0.423 | 0.531 | 0.410 | 0.493 | 0.544 | 0.518 | 0.507 |

### head

| benchmark | mac_peplm | biln | biln_half | bsmi | dual | helm | hsmi | plain | struct |
|---|---|---|---|---|---|---|---|---|---|
| permeability_caco2_random | 0.619 | 0.702 | 0.664 | 0.682 |  |  | 0.648 | 0.652 | 0.593 |
| permeability_caco2_scaffold | 0.538 | 0.646 | 0.448 | 0.565 |  |  | 0.502 | 0.573 | 0.220 |
| permeability_pampa_random | 0.800 | 0.741 | 0.707 | 0.779 |  |  | 0.769 | 0.775 | 0.735 |
| permeability_pampa_scaffold | 0.586 | 0.310 | 0.381 | 0.521 |  |  | 0.546 | 0.540 | 0.351 |
| permeability_random | 0.665 | 0.602 | 0.545 | 0.645 |  |  | 0.621 | 0.636 | 0.606 |
| permeability_scaffold | 0.567 | 0.361 | 0.366 | 0.521 |  |  | 0.520 | 0.523 | 0.326 |
| ppi_acsm | 0.804 | 0.867 | 0.873 | 0.867 | 0.854 | 0.873 | 0.866 | 0.866 | 0.851 |
| ppi_chembl_family | 0.795 | 0.779 | 0.817 | 0.825 | 0.839 | 0.807 | 0.798 | 0.802 | 0.835 |
| ppi_chembl_random | 0.992 | 0.989 | 0.992 | 0.991 | 0.990 | 0.991 | 0.992 | 0.991 | 0.989 |
| ppi_random | 0.934 | 0.964 | 0.971 | 0.966 | 0.959 | 0.971 | 0.969 | 0.963 | 0.951 |

### linear

| benchmark | mac_peplm | biln | biln_half | bsmi | hsmi | plain | struct |
|---|---|---|---|---|---|---|---|
| permeability_caco2_random | 0.542 | 0.677 | 0.636 | 0.645 | 0.638 | 0.627 | 0.611 |
| permeability_caco2_scaffold | 0.220 | 0.440 | 0.320 | 0.384 | 0.401 | 0.386 | 0.357 |
| permeability_pampa_random | 0.488 | 0.495 | 0.457 | 0.495 | 0.471 | 0.490 | 0.463 |
| permeability_pampa_scaffold | 0.434 | 0.235 | 0.331 | 0.429 | 0.352 | 0.336 | 0.347 |
| permeability_random | 0.334 | 0.383 | 0.347 | 0.378 | 0.362 | 0.364 | 0.380 |
| permeability_scaffold | 0.370 | 0.219 | 0.227 | 0.288 | 0.312 | 0.273 | 0.312 |
| ppi_acsm | 0.646 | 0.621 | 0.596 | 0.601 | 0.621 | 0.622 | 0.646 |
| ppi_chembl_family | 0.790 | 0.801 | 0.791 | 0.793 | 0.797 | 0.802 | 0.806 |
| ppi_chembl_random | 0.878 | 0.883 | 0.874 | 0.879 | 0.880 | 0.880 | 0.890 |
| ppi_random | 0.679 | 0.648 | 0.661 | 0.651 | 0.679 | 0.638 | 0.681 |

