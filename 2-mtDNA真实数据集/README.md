# 🧬 mtDNA 真實資料集

## 📦 裡面有什麼

| 資料夾 | 內容 |
|---|---|
| 📥 `input/` | `mtDNA_1000.fasta`（1000 條序列）、`reference.fasta`（參考序列，16554 bp）、`calibrations.cal`（校準） |
| ⚙️ `bin/` | `delphy`、`delphy_clades`、`delphy_mcc` |
| 📜 `script/` | 按編號執行的四個腳本 |
| 📤 `output/` | 各鏈結果（`chain_s<種子>/`）與合併檔 |

## 🎯 時間校準（距 2020 年，常態先驗）

| 節點 | 樣本數 | 均值 ± SD（年） |
|---|---|---|
| 🌍 root | 全部 | 143,000 ± 8,000 |
| 🟤 L3 | 912 | 66,000 ± 6,000 |
| 🔵 M | 349 | 52,000 ± 6,000 |
| 🟢 N | 516 | 59,000 ± 6,000 |
| 🟣 R | 407 | 58,000 ± 6,000 |

## 🚀 快速開始

在本目錄下依次執行：

```bash
bash script/1-Delphy-run.sh              # 🏃 跑 MCMC（預設種子 42、7，兩鏈並行）
bash script/2-Delphy-clades.sh           # 🌿 匯總分支群年代（可選，預設只處理種子 42）
bash script/3-combine-logs.sh            # 🧩 合併 log（每鏈燒入 30%）
bash script/4-combine-TreeAnnotator.sh   # 🌲 合併樹並生成 MCC 樹
```

然後 👀：

- 📈 用 **Tracer** 打開 `output/combine-chain.log` 看 ESS 和軌跡
- 🎄 用 **FigTree** 打開 `output/combine-TreeAnnotator-chain.tree` 看樹

## 🛠️ 模型配方

- 🔤 替換模型：GTR + 位點速率異質性（連續模型，不用另加 `+G4`）
- ⏱️ 分子鐘初值與先驗：2.53e-8 /位點/年
- 👥 群體歷史：Skygrid（staircase，100 個參數，截止 160,000 年）
- 🔀 拓撲自由，帶 MRCA 校準與精確共祖修正
- 🔁 每鏈 20 億步

想改參數？都集中在 `script/1-Delphy-run.sh` 開頭 ✏️

## ⚠️ 小提醒

- 📅 現代樣本日期統一設為 `2020-01-01`，所以絕對年代**主要靠校準先驗**。
- 🔍 **我暂时还没有解决Delphy的MCMC采样效率低下问题，我已经头秃**。
- ❗ 特别不建议一条链给上超过4个线程，受到串行瓶颈影响，提升有限。
- 🐘 完整執行很吃資源，建議丟到遠端伺服器上跑。
