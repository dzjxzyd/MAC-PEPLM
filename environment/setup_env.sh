set -euo pipefail
export UV_CACHE_DIR=/workspace/.uvcache UV_PYTHON_INSTALL_DIR=/workspace/python
command -v uv >/dev/null || pip install -q --break-system-packages uv
uv venv --python 3.11 /workspace/env
cat > /workspace/requirements.txt <<R
torch==2.6.0
numpy==1.26.4
pandas==2.2.3
scipy==1.17.1
scikit-learn==1.6.1
rdkit==2025.9.3
PyYAML==6.0.3
pytest==9.1.1
R
uv pip install --python /workspace/env/bin/python --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match -r /workspace/requirements.txt
env -u PYTHONPATH /workspace/env/bin/python -c "import sys,torch; print(sys.version.split()[0], torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(), torch._C._GLIBCXX_USE_CXX11_ABI)"
rm -rf /workspace/.uvcache; echo ENV_READY
