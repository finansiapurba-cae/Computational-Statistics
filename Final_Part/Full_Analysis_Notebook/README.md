# Full Analysis Notebook

The whole road-safety analysis in **one notebook**, from the raw police downloads to the final numbers in `../Final_Analysis_Technical_Edition.pdf`.

| Item | What it is |
|---|---|
| `Full_Analysis_Journey.ipynb` | The notebook (105 cells, run with all outputs saved). Self-contained: every function is written inside it |
| `requirements.txt` | Python packages (tested versions in brackets) |
| `notebook_outputs/processed_data/` | Cleaned tables made by Part 1 (crashes, parties; Parquet) |
| `notebook_outputs/tables/` | Every result table (CSV) |
| `notebook_outputs/figures/` | Every figure (PNG) |
| `nb_builder/` | Source of the notebook, one file per part; `build_notebook.py` assembles the `.ipynb` |

## Inputs (read only, not copied here)

- `../../Computational-Statistics/data/raw/`: police A1/A2 files 2018–2025, township boundaries, official monthly totals
- `../../Computational-Statistics/Additional/data/raw/`: MOI population, MOHW death registry, township density

## Run

```
pip install -r requirements.txt
systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 \
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Full_Analysis_Journey.ipynb
```

About 30 minutes; memory stays under 6 GB.

## Edit

Change the part files in `nb_builder/`, then rebuild the notebook and run it again:

```
cd nb_builder && python build_notebook.py
```
