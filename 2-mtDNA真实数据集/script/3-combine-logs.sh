#!/usr/bin/env bash
# 在数据集目录运行：bash script/3-combine-logs.sh
# 功能：扫描 output 下所有链的 .log，去除各链烧入期后合并为一个 log（类似 LogCombiner）
set -euo pipefail

# 可修改参数
BASE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
OUT_DIR="$BASE/output"                      # 扫描此目录下的所有 .log
COMBINED="$OUT_DIR/combine-chain.log"       # 合并后的输出文件
BURNIN_PERCENT=30                           # 每条链丢弃的前百分之多少样本（0 表示不丢弃）

# 查找所有 log，排除合并结果本身
mapfile -t LOGS < <(find "$OUT_DIR" -type f -name '*.log' ! -path "$COMBINED" | sort)
if [ "${#LOGS[@]}" -eq 0 ]; then
  echo "错误：$OUT_DIR 下没有找到 .log 文件" >&2
  exit 1
fi

# 取每个文件的列名行（以 state 开头的第一行），要求所有链一致
header_of() { awk -F'\t' '$1=="state"{print; exit}' "$1"; }
HEADER=$(header_of "${LOGS[0]}")
if [ -z "$HEADER" ]; then
  echo "错误：${LOGS[0]} 中没有以 state 开头的列名行" >&2
  exit 1
fi
for f in "${LOGS[@]}"; do
  if [ "$(header_of "$f")" != "$HEADER" ]; then
    echo "错误：$f 的列名与 ${LOGS[0]} 不一致，不能合并（请确认各链模型设置相同）" >&2
    exit 1
  fi
done

# 以第一条链相邻两行的 state 差作为合并后的记录间隔
INTERVAL=$(awk -F'\t' '$1=="state"{h=1; next} h && $1!~/^#/ && NF>1{n++; s[n]=$1; if(n==2){print s[2]-s[1]; exit}}' "${LOGS[0]}")
if [ -z "$INTERVAL" ] || [ "$INTERVAL" -le 0 ]; then
  echo "错误：无法从 ${LOGS[0]} 推断记录间隔（至少需要两行数据）" >&2
  exit 1
fi
NCOL=$(awk -F'\t' '{print NF}' <<< "$HEADER")

TMP="$COMBINED.tmp"
{
  echo "# Combined from ${#LOGS[@]} log file(s), burn-in ${BURNIN_PERCENT}% per file, state renumbered with interval $INTERVAL"
  echo "$HEADER"
} > "$TMP"

next_state=0
for f in "${LOGS[@]}"; do
  # 只统计列数完整的数据行（被中断的链最后一行可能不完整）
  total=$(awk -F'\t' -v nc="$NCOL" '$1=="state"{h=1; next} h && $1!~/^#/ && NF==nc{n++} END{print n+0}' "$f")
  skip=$(( total * BURNIN_PERCENT / 100 ))
  kept=$(( total - skip ))
  awk -F'\t' -v OFS='\t' -v nc="$NCOL" -v skip="$skip" -v st="$next_state" -v iv="$INTERVAL" '
    $1=="state"{h=1; next}
    h && $1!~/^#/ && NF==nc { n++; if (n<=skip) next; $1=st; st+=iv; print }
  ' "$f" >> "$TMP"
  next_state=$(( next_state + kept * INTERVAL ))
  echo "${f#"$BASE"/}: 共 $total 行，丢弃 $skip 行，保留 $kept 行"
done

mv "$TMP" "$COMBINED"
echo "已合并 ${#LOGS[@]} 个 log -> ${COMBINED#"$BASE"/}（共 $(( $(wc -l < "$COMBINED") - 2 )) 行数据）"
