#!/usr/bin/env bash
# Build export/mac_peplm_vm.tar.gz: code, built data, downstream splits and flash-attn, everything the chain needs.
set -euo pipefail
P=/home/people/duz/project/PepScale; D=/scratch/duz/PepScale; O=/home/people/duz/project/peptide-llm; B=$D/export/mac_peplm_vm
mkdir -p $B/{code,data/built/real_parts,old/BILN-SMILES-BERT/data_bsmi/mlm,pylibs,sonic_gates}
rsync -a --delete --exclude __pycache__ --exclude results $P/ $B/code/
cp $P/VM_HANDOFF.md $B/HANDOFF.md
rsync -a $D/data/built/ $B/data/built/ --exclude virtual_parts --exclude real_parts --exclude real.tmp
cp -u $D/data/built/real_parts/{chembl,cycpeptmpdb}_*.jsonl $B/data/built/real_parts/
cp -u $D/data/esm2_650m_targets.pt $B/data/
rsync -a $O/BILN-SMILES-BERT/data_bsmi/downstream $B/old/BILN-SMILES-BERT/data_bsmi/
cp -u $O/BILN-SMILES-BERT/data_bsmi/mlm/cycpeptmpdb_deduplicated.csv $B/old/BILN-SMILES-BERT/data_bsmi/mlm/
# The older models' scores are unpublished and not needed for training: they stay on Sonic, where the comparison is made.
rm -rf $B/old/results-*
rsync -a $D/pylibs/{flash_attn,flash_attn-2.8.3.dist-info,flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so,einops,einops-0.8.2.dist-info} $B/pylibs/
cp $D/runs/mac_20261228/gates/m[12].json $B/sonic_gates/
cat > $B/requirements.txt <<'R'
--extra-index-url https://download.pytorch.org/whl/cu124
torch==2.6.0
numpy==1.26.4
pandas==2.2.3
scipy==1.17.1
scikit-learn==1.6.1
rdkit==2025.9.3
PyYAML==6.0.3
pytest==9.1.1
triton==3.2.0
setuptools<81
R
cd $B && find . -type f ! -name SHA256SUMS ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 -P 4 -n 20 sha256sum > SHA256SUMS
if [ "${1:-}" = tar ]; then
  cd .. && tar --exclude __pycache__ -cf - mac_peplm_vm | pigz -p 8 -6 > mac_peplm_vm.tar.gz.part && mv mac_peplm_vm.tar.gz.part mac_peplm_vm.tar.gz
  sha256sum mac_peplm_vm.tar.gz > mac_peplm_vm.tar.gz.sha256; ls -la mac_peplm_vm.tar.gz; cat mac_peplm_vm.tar.gz.sha256
fi
du -sh $B
