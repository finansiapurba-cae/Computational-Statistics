# 統計分析（期末專題 Step 0–4）

English version: [README_EN.md](README_EN.md)

這個資料夾是期末專題統計分析的程式版 notebook。Step 1–4 的中英對照簡報 PDF 放在 repo 的 [`slides/`](../slides/)。所有資料都在 repo 的 `data/`。

| 資料夾 | 內容 | 簡報 |
|-----|-----|-----|
| `Step0_資料整理/` | 把 `data/raw/` 的 2018–2025 年事故資料整理成事故表與行人表 | — |
| `Step1_重現Hsu/` | 重現 Hsu et al. (2025) 並檢定其解讀；延長到 2025 年 6 月；以因果推論（事件研究、DiD、結構時間序列、變點偵測）估計修法效果 | [`Step1_簡報_中英對照.pdf`](../slides/Step1_簡報_中英對照.pdf) |
| `Step2_影響因素/` | 與致死事故、全部事故相關的因素；行人事故；因果推論（傾向分數加權、雙重穩健估計、E 值）；梯度提升樹與 SHAP | [`Step2_簡報_中英對照.pdf`](../slides/Step2_簡報_中英對照.pdf) |
| `Step3_縣市比較/` | 各縣市 A1 與全國比較（間接標準化、經驗貝氏、漏斗圖）；事故率；鄉鎮的空間聚集（Moran's I、LISA） | [`Step3_簡報_中英對照.pdf`](../slides/Step3_簡報_中英對照.pdf) |
| `Step4_人口與死亡率/` | 各年齡層、各縣市每 10 萬人的行人死傷率；率的變化分解（人口老化） | [`Step4_簡報_中英對照.pdf`](../slides/Step4_簡報_中英對照.pdf) |

## 資料（repo 的 `data/`）

| 位置 | 內容 |
|-----|-----|
| `data/raw/2018/` … `data/raw/2025/` | 內政部警政署 A1、A2 類道路交通事故資料 |
| `data/raw/boundary/` | 內政部鄉鎮市區界線 `TOWN_MOI_1140318` |
| `data/raw/population/` | 內政部統計處表 c0110203「人口數單一年齡組」2017–2025 年底資料 |
| `data/processed/` | Step 0 產生的 `crashes_2018_2025.csv.gz`（約 80 MB）與 `pedestrians_2018_2025.csv.gz`，不 commit |

## 安裝環境

二選一。

用 conda（建議，geopandas 比較好裝）：

```bash
conda env create -f environment.yml
conda activate roadsafety
python -m ipykernel install --user --name roadsafety --display-name "Python (roadsafety)"
```

用 pip（Python 3.12）：

```bash
pip install -r requirements.txt
```

```bash
python -m ipykernel install --user --name roadsafety --display-name "Python (roadsafety)"
```

notebook 預設的 kernel 名稱是 `roadsafety`，用 pip 安裝時也要執行上面這行，或在 Jupyter 裡手動換成自己的 kernel。

## 執行順序

1. 先跑 `Step0_資料整理/Step0_資料整理_程式.ipynb`（約 1 分鐘）。它讀 `data/raw/`，在 `data/processed/` 產生事故表與行人表。這兩個檔案太大，沒有放進 repo，所以第一次一定要先跑 Step 0。
2. 之後 Step 1–4 可以照任意順序跑。Step 1 直接讀 `data/raw/`，不需要 Step 0。

| notebook | 大約時間 | 讀的資料（相對於 notebook 的資料夾） |
|-----|-----|-----|
| Step0_資料整理 | 1 分鐘 | `../../data/raw/` |
| Step1_重現Hsu | 3 分鐘 | `../../data/raw/` |
| Step2_影響因素 | 7 分鐘 | `../../data/processed/crashes_2018_2025.csv.gz` |
| Step3_縣市比較 | 1 分鐘 | `../../data/processed/crashes_2018_2025.csv.gz`、`../../data/raw/population/`、`../../data/raw/boundary/` |
| Step4_人口與死亡率 | 1 分鐘 | `../../data/processed/pedestrians_2018_2025.csv.gz`、`../../data/raw/population/`、`../../data/raw/boundary/` |

notebook 裡的路徑都是相對於 notebook 本身的資料夾，所以要在 notebook 所在的資料夾開啟（用 Jupyter 或 VS Code 直接打開檔案即可）。kernel 選 `Python (roadsafety)` 或裝好套件的環境，然後 Run All。

也可以用指令一次跑完（在 `統計分析/` 資料夾）：

```bash
for s in Step0_資料整理 Step1_重現Hsu Step2_影響因素 Step3_縣市比較 Step4_人口與死亡率; do (cd $s && jupyter nbconvert --to notebook --execute --inplace ${s}_程式.ipynb); done
```

執行時每一步會在自己的資料夾產生 `results/`（結果表）與 `figures/`（中英文圖），這些已列在 `.gitignore`，不會被 commit。

## 注意

- 圖的中文字用標楷體（DFKai-SB），英文用 Times New Roman。Windows 與 macOS 通常都有這兩個字型；沒有的話中文會顯示成方塊，不影響計算結果。
- 部分步驟有隨機抽樣（蒙地卡羅、自助法、排列檢定），都已固定亂數種子，重跑結果相同。
- Step 2 的梯度提升樹需要 `lightgbm`。

## 資料來源

- 內政部警政署 A1、A2 類道路交通事故資料（2018–2025），政府資料開放平臺。
- 內政部統計處「人口數單一年齡組─按性別、區域別分」（表 c0110203），政府資料開放授權條款第 1 版。
- 內政部鄉鎮市區界線 `TOWN_MOI_1140318`。
