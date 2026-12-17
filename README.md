# BULL

Official implementation of the KDD 2027 paper **BULL: Bi-level Robust Transfer with Compatibility-aware Calibration for Graph Domain Adaptation**.

BULL uses neighborhood evidence and responses to graph perturbations to calibrate target pseudo-labels. This release implements BULL on the [DFT](https://github.com/TechnologyAiGroup/DFT) backbone.

## Installation

The following commands set up Python 3.11 and PyTorch 2.2.2 with CUDA 12.1.

```bash
conda create -n bull python=3.11 -y
conda activate bull
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install torch-scatter torch-sparse \
  -f https://data.pyg.org/whl/torch-2.2.2+cu121.html
pip install -r requirements.txt
```

## Data

Download `BULL_datasets.zip` from [Baidu Netdisk](https://pan.baidu.com/s/10OvK5IntqyW5JbmpM9SJzw?pwd=ttgr) (access code `ttgr`). Place the archive in the repository root and extract the files used by DFT.

```bash
python scripts/prepare_data.py
```

| Dataset | Transfer tasks |
| --- | --- |
| Citation | `A_to_C`, `C_to_A`, `A_to_D`, `D_to_A`, `C_to_D`, `D_to_C` |
| Blog | `Blog1_to_Blog2`, `Blog2_to_Blog1` |
| PubMed | `Pubmed1_to_Pubmed2`, `Pubmed2_to_Pubmed1` |

In Citation, `A`, `C`, and `D` denote ACMv9, Citationv1, and DBLPv7, respectively.

## Training

We use [A → C](scripts/run_a_to_c.sh) as an example.

```bash
bash scripts/run_a_to_c.sh
```
