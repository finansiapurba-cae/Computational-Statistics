# Statistical Analysis (Final Project, Steps 0–4)

Code notebooks (`*_程式.ipynb`) for the final project. The bilingual slides (`Step*_簡報_中英對照.pdf`) are in the repository's [`slides/`](../slides/) folder. All data are in the repository's `data/` folder.

## Which question each step answers

| Folder | Question |
|-----|-----|
| `Step0_資料整理/` | Data preparation for Steps 2–4 (one row per crash, one row per pedestrian) |
| `Step1_重現Hsu/` | Was the 2023 regulation effective? Replicates Hsu et al. (2025) and tests the reform with causal inference; finds no evidence that it reduced pedestrian casualties. This is the "not effective regulation" premise of the next two questions. |
| `Step2_影響因素/` | *Not effective regulation, which factor affects A1 most?* and *which factor affects all accidents most?* |
| `Step3_縣市比較/` | *Which counties and cities have more A1 crashes than the whole region?* (also crashes per 100,000 people by county) |
| `Step4_人口與死亡率/` | *Population of Taiwan: how does it relate to the death rate and accident rate?* Pedestrian deaths and casualties per 100,000 people, by age group and by county |

## How to run

1. Install the environment (Python 3.12), either with conda:

   ```bash
   conda env create -f environment.yml
   conda activate roadsafety
   python -m ipykernel install --user --name roadsafety --display-name "Python (roadsafety)"
   ```

   or with pip:

   ```bash
   pip install -r requirements.txt
   python -m ipykernel install --user --name roadsafety --display-name "Python (roadsafety)"
   ```

2. Run `Step0_資料整理/Step0_資料整理_程式.ipynb` first (about 1 minute). It reads `data/raw/` and writes `crashes_2018_2025.csv.gz` and `pedestrians_2018_2025.csv.gz` to `data/processed/`. These files (about 80 MB) are not stored in git.
3. Run Steps 1–4 in any order (Step 1 does not need Step 0). Open each notebook from its own folder, choose the `Python (roadsafety)` kernel and run all cells. Step 2 takes about 7 minutes; the others take 1–3 minutes.

Data used: `data/raw/` (A1 and A2 crash records 2018–2025, township boundaries, and population by age in `data/raw/population/`) and `data/processed/` (output of Step 0).
