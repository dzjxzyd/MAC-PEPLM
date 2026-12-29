# PepBenchmark (PepBenchData-50)

Finished runs: {'esm2_8m': 130, 'mac': 170, 'rf': 25}

## canonical classification, ROC-AUC (22 data sets)

Mean over the data sets, best first: ESM2-150M-F 81.53, DPLM-650M 81.21, DPLM-150M 80.91, **PepBERT-large-UniParc 80.79**, **PepBERT-small-UniParc 80.70**, ESM2-150M 80.65, ESM2-650M 80.61, ESM2-35M 80.56, **HELM-BERT 80.44**, ESM2-8M 80.33, **esm2_8m 80.02**, **PepBERT-small-UniRef90 79.72**, **PepBERT-large-UniRef100 79.68**, **PepBERT-small-UniRef50 79.42**, **PepBERT-large-UniRef90 79.35**, **PepBERT-large-UniRef50 79.17**, RF 79.17, **PepBERT-small-UniRef100 79.10**, LightGBM 78.48, XGBoost 77.97, **mac 77.82**, ESM2-8M-S 77.16, GradBoost 76.54, **PepLand 75.10**, AdaBoost 73.31, ChemBERTa 73.19, **PepMNet 72.65**, GIN 69.54, GCN 69.08, ProtBERT 69.04, GAT 66.08, **PepLand-frozen 65.00**, Pepland 63.90, PeptideCLM 62.94, PepDoRA 62.14

| data set | mac | rank | best published | mac, unseen test peptides | unseen share | esm2_8m here / published | rf here / published | ESM2-8M-protmean | HELM-BERT | HELM-BERT-protmean | HELM-BERT-protmean-lr2e-5 | LightGBM | PepBERT-large-UniParc | PepBERT-large-UniParc-protmean | PepBERT-large-UniRef100 | PepBERT-large-UniRef50 | PepBERT-large-UniRef90 | PepBERT-small-UniParc | PepBERT-small-UniRef100 | PepBERT-small-UniRef50 | PepBERT-small-UniRef90 | PepLand | PepLand-frozen | PepMNet | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ace_inhibitory | 79.1 ± 1.2 | 13 of 22 | RF 82.2 | 79.3 | 96% | 80.2 / 79.2 | - | - | 82.1 | - | - | - | 80.7 | - | 80.6 | 79.8 | 79.7 | 80.1 | 79.4 | 79.6 | 79.5 | 79.7 | 76.1 | 76.3 | - |
| allergen | 87.9 ± 2.3 | 4 of 22 | ESM2-150M 90.2 | 88.6 | 86% | 87.3 / 88.3 | - | - | 88.5 | - | - | - | 89.0 | - | 86.5 | 86.7 | 85.6 | 89.4 | 85.7 | 88.8 | 86.9 | 84.6 | 70.2 | 77.1 | - |
| antiaging | 55.7 ± 6.8 | 16 of 22 | ESM2-35M 67.2 | 56.7 | 92% | 63.6 / 61.4 | - | - | 67.2 | - | - | - | 60.8 | - | 62.6 | 63.8 | 64.6 | 61.1 | 57.7 | 59.2 | 61.0 | 59.0 | 54.7 | 48.6 | - |
| antibacterial | 92.6 ± 0.4 | 5 of 22 | ESM2-150M-F 93.2 | 92.6 | 73% | 92.2 / 92.0 | - | - | 91.4 | - | - | - | 92.6 | - | 91.9 | 91.6 | 91.9 | 91.7 | 91.2 | 91.2 | 91.8 | 89.2 | 81.0 | 87.8 | - |
| anticancer | 90.8 ± 1.2 | 8 of 22 | DPLM-650M 92.5 | 90.2 | 77% | 90.7 / 92.3 | - | - | 90.9 | - | - | - | 91.7 | - | 90.8 | 90.3 | 90.5 | 90.9 | 90.3 | 89.5 | 90.4 | 87.3 | 73.5 | 87.0 | - |
| antidiabetic | 71.5 ± 3.4 | 9 of 22 | ESM2-650M 74.6 | 71.7 | 92% | 70.6 / 72.9 | - | - | 74.4 | - | - | - | 72.5 | - | 72.1 | 70.3 | 71.2 | 71.9 | 70.0 | 71.9 | 71.3 | 69.6 | 61.1 | 66.5 | - |
| antifungal | 90.0 ± 0.7 | 8 of 22 | ESM2-150M-F 91.1 | 89.4 | 72% | 90.3 / 90.6 | - | - | 90.1 | - | - | - | 90.7 | - | 89.3 | 89.8 | 90.0 | 90.1 | 89.3 | 89.3 | 89.8 | 86.2 | 70.5 | 86.6 | - |
| antiinflamatory | 75.8 ± 1.8 | 8 of 22 | ESM2-150M-F 79.9 | 76.1 | 87% | 77.5 / 77.3 | - | - | 74.9 | - | - | - | 78.0 | - | 76.5 | 76.1 | 76.3 | 77.6 | 76.1 | 76.6 | 77.2 | 73.2 | 64.3 | 72.9 | - |
| antimicrobial | 92.1 ± 0.3 | 8 of 22 | ESM2-150M-F 93.2 | 91.7 | 79% | 92.4 / 92.3 | - | - | 91.4 | - | - | - | 92.2 | - | 91.8 | 91.5 | 91.7 | 92.2 | 91.5 | 91.5 | 91.6 | 90.5 | 79.3 | 87.8 | - |
| antioxidant | 63.2 ± 3.4 | 12 of 22 | RF 68.1 | 63.2 | 93% | 66.3 / 67.4 | - | - | 70.0 | - | - | - | 66.7 | - | 64.8 | 63.7 | 64.6 | 66.6 | 65.3 | 64.2 | 64.8 | 61.5 | 56.3 | 64.4 | - |
| antiparasitic | 87.4 ± 2.3 | 9 of 22 | DPLM-150M 91.8 | 85.6 | 72% | 91.0 / 90.7 | - | - | 89.5 | - | - | - | 90.6 | - | 89.6 | 89.1 | 89.8 | 90.6 | 88.0 | 88.9 | 88.5 | 85.4 | 66.8 | 86.7 | - |
| antiviral | 84.7 ± 1.5 | 8 of 22 | ESM2-150M-F 87.1 | 83.0 | 79% | 86.1 / 86.0 | - | - | 85.3 | - | - | - | 85.6 | - | 84.8 | 84.4 | 85.1 | 85.9 | 84.7 | 85.9 | 84.7 | 80.6 | 63.2 | 76.7 | - |
| bbp | 59.4 ± 5.8 | 20 of 22 | ESM2-8M-S 71.6 | 60.1 | 89% | 62.9 / 66.8 | - | - | 70.7 | - | - | - | 64.4 | - | 59.9 | 68.0 | 65.1 | 69.7 | 68.0 | 65.1 | 66.6 | 66.0 | 60.4 | 66.9 | - |
| cpp | 73.4 ± 5.4 | 15 of 22 | DPLM-650M 83.8 | 73.7 | 86% | 81.9 / 80.5 | - | - | 81.3 | - | - | - | 83.4 | - | 81.7 | 80.0 | 79.6 | 83.9 | 80.8 | 82.2 | 83.7 | 72.9 | 52.9 | 64.0 | - |
| dppiv_inhibitors | 78.4 ± 3.1 | 12 of 22 | DPLM-150M 84.4 | 77.9 | 94% | 78.8 / 81.5 | - | - | 81.4 | - | - | - | 78.4 | - | 79.8 | 77.4 | 77.1 | 80.9 | 79.9 | 77.9 | 77.6 | 75.6 | 62.6 | 71.2 | - |
| hemolytic | 83.1 ± 2.3 | 8 of 22 | DPLM-650M 86.0 | 84.8 | 67% | 84.7 / 84.5 | - | - | 84.5 | - | - | - | 84.4 | - | 83.7 | 82.9 | 84.7 | 85.5 | 81.9 | 83.6 | 82.8 | 80.0 | 63.1 | 76.5 | - |
| neuropeptide | 84.6 ± 1.7 | 8 of 22 | DPLM-650M 88.0 | 84.6 | 88% | 85.0 / 85.2 | - | - | 85.4 | - | - | - | 85.0 | - | 84.3 | 84.1 | 83.7 | 84.0 | 83.4 | 83.9 | 84.4 | 80.2 | 67.8 | 80.8 | - |
| neurotoxin | 62.7 ± 2.5 | 10 of 22 | ESM2-150M-F 73.0 | 65.4 | 54% | 67.0 / 66.5 | - | - | 63.0 | - | - | - | 69.3 | - | 69.6 | 66.6 | 66.9 | 67.7 | 69.0 | 66.9 | 68.0 | 58.1 | 55.7 | 55.9 | - |
| nonfouling | 76.9 ± 1.5 | 10 of 22 | ESM2-150M-F 78.2 | 77.6 | 98% | 77.9 / 77.3 | - | - | 77.8 | - | - | - | 77.7 | - | 77.5 | 77.3 | 77.5 | 77.9 | 77.3 | 77.5 | 77.1 | 77.3 | 74.5 | 76.2 | - |
| quorum_sensing | 78.5 ± 2.4 | 11 of 22 | ESM2-150M-F 86.6 | 80.5 | 89% | 84.1 / 85.2 | - | - | 85.2 | - | - | - | 91.2 | - | 82.9 | 81.6 | 83.1 | 83.9 | 84.1 | 84.4 | 85.6 | 62.7 | 55.6 | 65.2 | - |
| toxicity | 64.6 ± 2.3 | 10 of 22 | ESM2-150M-F 78.0 | 66.5 | 56% | 71.3 / 69.6 | - | - | 65.3 | - | - | - | 72.9 | - | 73.6 | 71.6 | 70.5 | 69.9 | 69.8 | 71.1 | 72.1 | 56.3 | 53.5 | 54.2 | - |
| ttca | 79.7 ± 5.4 | 5 of 22 | DPLM-650M 82.9 | 80.7 | 90% | 78.7 / 79.7 | - | - | 79.4 | - | - | - | 79.6 | - | 78.7 | 75.2 | 76.4 | 83.9 | 76.8 | 78.0 | 78.5 | 76.3 | 66.8 | 69.0 | - |

## canonical regression, MAE (4 data sets)

Mean over the data sets, best first: ESM2-650M 0.4688, ESM2-150M-F 0.4862, ESM2-150M 0.4863, ESM2-35M 0.4932, **HELM-BERT 0.4935**, DPLM-650M 0.4980, ESM2-8M 0.5030, DPLM-150M 0.5040, **PepBERT-large-UniRef90 0.5095**, **esm2_8m 0.5103**, **PepBERT-large-UniParc 0.5117**, **PepBERT-large-UniRef50 0.5205**, **PepBERT-small-UniRef90 0.5218**, **PepBERT-small-UniRef50 0.5232**, **PepBERT-small-UniParc 0.5240**, **PepBERT-large-UniRef100 0.5258**, ESM2-8M-S 0.5280, **PepBERT-small-UniRef100 0.5298**, **mac 0.5335**, RF 0.5547, LightGBM 0.5573, ChemBERTa 0.5620, XGBoost 0.5695, **PepLand 0.5763**, GIN 0.5828, ProtBERT 0.5835, GradBoost 0.5857, PeptideCLM 0.5870, Pepland 0.5950, PepDoRA 0.5970, GAT 0.6055, **PepLand-frozen 0.6070**, **PepMNet 0.6225**, GCN 0.6320, AdaBoost 0.6332

| data set | mac | rank | best published | mac, unseen test peptides | unseen share | esm2_8m here / published | rf here / published | ESM2-8M-protmean | HELM-BERT | HELM-BERT-protmean | HELM-BERT-protmean-lr2e-5 | LightGBM | PepBERT-large-UniParc | PepBERT-large-UniParc-protmean | PepBERT-large-UniRef100 | PepBERT-large-UniRef50 | PepBERT-large-UniRef90 | PepBERT-small-UniParc | PepBERT-small-UniRef100 | PepBERT-small-UniRef50 | PepBERT-small-UniRef90 | PepLand | PepLand-frozen | PepMNet | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| antimicrobial_E_coli_mic | 0.551 ± 0.012 | 9 of 22 | ESM2-650M 0.488 | 0.598 | 20% | 0.544 / 0.539 | - | - | 0.503 | - | - | - | 0.539 | - | 0.541 | 0.535 | 0.528 | 0.559 | 0.557 | 0.557 | 0.551 | 0.621 | 0.664 | 0.625 | - |
| antimicrobial_P_aeruginosa_mic | 0.543 ± 0.028 | 13 of 22 | ESM2-650M 0.471 | 0.528 | 22% | 0.493 / 0.506 | - | - | 0.494 | - | - | - | 0.510 | - | 0.522 | 0.517 | 0.495 | 0.522 | 0.518 | 0.517 | 0.519 | 0.535 | 0.563 | 0.641 | - |
| antimicrobial_S_aureus_mic | 0.571 ± 0.012 | 9 of 22 | ESM2-650M 0.522 | 0.529 | 27% | 0.573 / 0.545 | - | - | 0.560 | - | - | - | 0.574 | - | 0.580 | 0.580 | 0.568 | 0.590 | 0.591 | 0.565 | 0.578 | 0.632 | 0.678 | 0.626 | - |
| hemolytic_hc50 | 0.469 ± 0.022 | 9 of 22 | ESM2-650M 0.394 | 0.450 | 72% | 0.431 / 0.422 | - | - | 0.417 | - | - | - | 0.424 | - | 0.460 | 0.450 | 0.447 | 0.425 | 0.453 | 0.454 | 0.439 | 0.517 | 0.523 | 0.598 | - |

## non-canonical classification, ROC-AUC (4 data sets)

Mean over the data sets, best first: **mac 97.44**, **HELM-BERT 96.70**, XGBoost 96.00, **XGBoost 96.00**, RF 95.88, **rf 95.72**, LightGBM 95.67, **LightGBM 95.67**, GradBoost 95.08, AdaBoost 93.83, GIN 89.33, ChemBERTa 89.12, **PepLand 87.12**, GCN 86.88, Pepland 84.80, GAT 81.22, **PepLand-frozen 78.40**, PepDoRA 72.60, PeptideCLM 70.30

| data set | mac | rank | best published | mac, unseen test peptides | unseen share | esm2_8m here / published | rf here / published | ESM2-8M-protmean | HELM-BERT | HELM-BERT-protmean | HELM-BERT-protmean-lr2e-5 | LightGBM | PepBERT-large-UniParc | PepBERT-large-UniParc-protmean | PepBERT-large-UniRef100 | PepBERT-large-UniRef50 | PepBERT-large-UniRef90 | PepBERT-small-UniParc | PepBERT-small-UniRef100 | PepBERT-small-UniRef50 | PepBERT-small-UniRef90 | PepLand | PepLand-frozen | PepMNet | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nc-antibacterial | 96.2 ± 1.2 | 1 of 13 | RF 94.4 | 88.6 | 88% | - | 93.9 / 94.4 | - | 96.3 | - | - | 93.8 | - | - | - | - | - | - | - | - | - | 89.1 | 76.8 | - | 93.6 |
| nc-antifungal | 98.1 ± 1.7 | 1 of 13 | XGBoost 96.5 | - | 82% | - | 95.7 / 95.4 | - | 93.8 | - | - | 94.8 | - | - | - | - | - | - | - | - | - | 79.6 | 73.9 | - | 96.5 |
| nc-antimicrobial | 97.5 ± 1.5 | 4 of 13 | LightGBM 97.8 | 97.2 | 88% | - | 97.5 / 97.6 | - | 99.0 | - | - | 97.8 | - | - | - | - | - | - | - | - | - | 90.0 | 79.7 | - | 97.7 |
| nc-hemolytic | 97.9 ± 0.5 | 1 of 13 | LightGBM 96.3 | 97.1 | 91% | - | 95.8 / 96.1 | - | 97.7 | - | - | 96.3 | - | - | - | - | - | - | - | - | - | 89.8 | 83.2 | - | 96.2 |

## non-canonical regression, MAE (1 data sets)

Mean over the data sets, best first: **rf 0.6437**, **mac 0.6457**, RF 0.6490, LightGBM 0.6510, **LightGBM 0.6510**, **HELM-BERT 0.6650**, **PepLand 0.6760**, GradBoost 0.6830, GIN 0.7010, XGBoost 0.7050, **XGBoost 0.7050**, ChemBERTa 0.7120, **PepLand-frozen 0.7190**, Pepland 0.7360, GCN 0.7540, GAT 0.7670, PeptideCLM 0.8220, AdaBoost 0.8290, PepDoRA 0.8790

| data set | mac | rank | best published | mac, unseen test peptides | unseen share | esm2_8m here / published | rf here / published | ESM2-8M-protmean | HELM-BERT | HELM-BERT-protmean | HELM-BERT-protmean-lr2e-5 | LightGBM | PepBERT-large-UniParc | PepBERT-large-UniParc-protmean | PepBERT-large-UniRef100 | PepBERT-large-UniRef50 | PepBERT-large-UniRef90 | PepBERT-small-UniParc | PepBERT-small-UniRef100 | PepBERT-small-UniRef50 | PepBERT-small-UniRef90 | PepLand | PepLand-frozen | PepMNet | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nc-cpp_pampa | 0.646 ± 0.033 | 1 of 13 | RF 0.649 | 0.629 | 23% | - | 0.644 / 0.649 | - | 0.665 | - | - | 0.651 | - | - | - | - | - | - | - | - | - | 0.676 | 0.719 | - | 0.705 |

## peptide-protein, MAE (2 data sets)

Mean over the data sets, best first: PepDoRA 1.2745, ChemBERTa 1.3235, **mac 1.3391**, ECFP6 1.3450, ECFP4 1.3540, PeptideCLM 1.3540, Pepland 1.4405, GIN 1.4650

| data set | mac | rank | best published | mac, unseen test peptides | unseen share | esm2_8m here / published | rf here / published | ESM2-8M-protmean | HELM-BERT | HELM-BERT-protmean | HELM-BERT-protmean-lr2e-5 | LightGBM | PepBERT-large-UniParc | PepBERT-large-UniParc-protmean | PepBERT-large-UniRef100 | PepBERT-large-UniRef50 | PepBERT-large-UniRef90 | PepBERT-small-UniParc | PepBERT-small-UniRef100 | PepBERT-small-UniRef50 | PepBERT-small-UniRef90 | PepLand | PepLand-frozen | PepMNet | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PpI_ba | 1.075 ± 0.075 | 8 of 13 | ChemBERTa 1.034 | 1.071 | 71% | - | - | 1.034 | 1.133 | 1.067 | 1.060 | - | 1.033 | 1.024 | - | - | - | - | - | - | - | - | - | - | - |
| nc-PpI_ba | 1.604 ± 0.312 | 3 of 8 | PepDoRA 1.465 | - | 66% | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |

## peptide-protein, ROC-AUC (1 data sets)

Mean over the data sets, best first: **ESM2-8M-protmean 62.60**, GIN 61.30, ESM2-8M 60.20, **PepBERT-large-UniParc-protmean 60.10**, Pepland 59.60, PepDoRA 59.40, ESM2-35M 57.60, ESM2-150M-F 56.00, **PepBERT-large-UniParc 56.00**, ESM2-150M 55.40, ECFP4 54.40, ECFP6 53.70, ChemBERTa 52.00, ESM2-650M 51.90, PeptideCLM 51.40, **HELM-BERT-protmean-lr2e-5 51.10**, **HELM-BERT-protmean 50.60**, **HELM-BERT 50.30**, **mac 49.64**

| data set | mac | rank | best published | mac, unseen test peptides | unseen share | esm2_8m here / published | rf here / published | ESM2-8M-protmean | HELM-BERT | HELM-BERT-protmean | HELM-BERT-protmean-lr2e-5 | LightGBM | PepBERT-large-UniParc | PepBERT-large-UniParc-protmean | PepBERT-large-UniRef100 | PepBERT-large-UniRef50 | PepBERT-large-UniRef90 | PepBERT-small-UniParc | PepBERT-small-UniRef100 | PepBERT-small-UniRef50 | PepBERT-small-UniRef90 | PepLand | PepLand-frozen | PepMNet | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PpI | 49.6 ± 0.9 | 13 of 13 | GIN 61.3 | 48.3 | 70% | - | - | 62.6 | 50.3 | 50.6 | 51.1 | - | 56.0 | 60.1 | - | - | - | - | - | - | - | - | - | - | - |

