#!/usr/bin/env bash
# 推断完成后，在数据集目录运行：bash script/2-Delphy-clades.sh
set -euo pipefail

# 可修改参数：输入与分支群年代汇总
BASE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BIN="$BASE/bin/delphy_clades"              # 分支群年代汇总程序
OUT_DIR="$BASE/output"                     # 读取各链的树，汇总结果写回对应链目录
CAL_FILE="$BASE/input/calibrations.cal"    # 使用推断时的校准文件
SEEDS=(42)                                 # 要汇总的链种子，多个用空格分隔
BURN_IN_FRACTION=0.2                       # 汇总前丢弃每条链开头 20% 的树

for seed in "${SEEDS[@]}"; do
  # 屏幕输出用 .txt 后缀，避免被 3-combine-logs.sh 当作链日志
  out="$OUT_DIR/chain_s$seed"
  "$BIN" --trees "$out/chain.trees" --calibration-file "$CAL_FILE" \
    --burn-in-fraction "$BURN_IN_FRACTION" --out-summary "$out/clades_summary.tsv" \
    --out-samples "$out/clades_samples.tsv" > "$out/clades.txt" 2>&1
done
