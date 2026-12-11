# 🧬 chrY 真實資料集

## 📦 裡面有什麼

| 資料夾 | 內容 |
|---|---|
| 📥 `input/` | `chrY_1043.fasta`、`reference.fasta`、`calibrations.cal`（校準） |
| ⚙️ `bin/` | `delphy`、`delphy_clades`、`delphy_mcc` |
| 📜 `script/` | 按編號執行的四個腳本 |
| 📤 `output/` | 各鏈結果（`chain_s<種子>/`）與合併檔 |

## 🎯 時間校準（距 2020 年，常態先驗）

| 節點 | 單倍群 | 樣本數 | 均值 ± SD（年） |
|---|---|---|---|
| 🔵 NO | N、O | 329 | 41,900 ± 1,708 |
| 🟢 GT | G 至 T | 384 | 51,557 ± 1,355 |

## 🚀 快速開始

在本目錄下依次執行：

```bash
bash script/1-Delphy-run.sh              # 🏃 跑 MCMC（預設種子 1 至 7，七鏈並行，每鏈 2 線程）
bash script/2-Delphy-clades.sh           # 🌿 匯總分支群年代（可選，先把腳本內的 SEEDS 改成要匯總的種子）
bash script/3-combine-logs.sh            # 🧩 合併 log（每鏈燒入 30%）
bash script/4-combine-TreeAnnotator.sh   # 🌲 合併樹並生成 MCC 樹
```

然後 👀：

- 📈 用 **Tracer** 打開 `output/combine-chain.log` 看 ESS 和軌跡
- 🎄 用 **FigTree** 打開 `output/combine-TreeAnnotator-chain.tree` 看樹

## 🛠️ 模型配方

- 🔤 替換模型：GTR+FO，預設不開位點速率異質性
- 🧱 補回恆定位點 8,818,561 個
- ⏱️ 分子鐘初值與 Gamma 先驗（均值、SD）：8.333e-10 /位點/年
- 👥 群體歷史：Skygrid（staircase，50 個參數，截止 200,000 年）
- 🔀 拓撲自由，帶 MRCA 校準與精確共祖修正
- 🔁 每鏈 1.5 億步

想改參數？都集中在 `script/1-Delphy-run.sh` 開頭 ✏️

## ⚠️ 小提醒

- 📅 現代樣本日期統一設為 `2020-01-01`，所以絕對年代**主要靠校準先驗**。
- 🌳 樹每 1000 萬步記一棵，每鏈約 15 棵；想要更多，調小 `TREE_EVERY`。
- 🐘 完整執行吃資源，建議丟到遠端伺服器上跑。
- ♻️ 重跑腳本 1 會覆寫同名鏈的輸出，記得先備份。
