#!/usr/bin/env bash
# 在数据集目录运行：bash script/4-combine-TreeAnnotator.sh
# 功能：扫描 output 下所有链的 .trees，去除各链烧入期后合并，再用 BEAST TreeAnnotator 生成 MCC 树
#       （节点注释含 posterior、height_mean、height_median（节点高度见 HEIGHTS）、height_95%_HPD、height_range）
set -euo pipefail

# 可修改参数
BASE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
TREEANNOTATOR="$HOME/opt/BEASTv10.6.0/bin/treeannotator"   # BEAST TreeAnnotator
JAVA_DIR="$HOME/miniconda3/envs/BigLin/bin"                # 含 java 的目录
OUT_DIR="$BASE/output"                                  # 扫描此目录下的所有 .trees
COMBINED_TREES="$OUT_DIR/combine-chain.trees"           # 合并后的树文件（中间结果）
MCC_OUT="$OUT_DIR/combine-TreeAnnotator-chain.tree"     # 最终 MCC 树
BURNIN_PERCENT=30                                       # 每条链丢弃的前百分之多少棵树（0 表示不丢弃）
TREE_TYPE=mcc                                           # 汇总树类型：mcc 或 hipstr（TreeAnnotator 默认 hipstr）
HEIGHTS=ca                                              # 节点高度：ca（共同祖先年龄，不产生负支长）、median 或 mean
HPD=0.95                                                # HPD 区间水平
# 查找所有树文件，排除合并结果本身
mapfile -t TREES < <(find "$OUT_DIR" -type f -name '*.trees' ! -path "$COMBINED_TREES" | sort)
if [ "${#TREES[@]}" -eq 0 ]; then
  echo "错误：$OUT_DIR 下没有找到 .trees 文件" >&2
  exit 1
fi

# 文件头：从开头到 Translate 表结束（第一棵树之前），各链必须相同才能合并
header_of() { awk '/^tree /{exit} {print}' "$1" | grep -v '^#'; }
HEADER=$(header_of "${TREES[0]}")
for f in "${TREES[@]}"; do
  if [ "$(header_of "$f")" != "$HEADER" ]; then
    echo "错误：$f 的样本表（Taxa/Translate）与 ${TREES[0]} 不一致，不能合并" >&2
    exit 1
  fi
done

# 以第一条链相邻两棵树的 STATE 差作为合并后的间隔
INTERVAL=$(awk '/^tree STATE_/{split($2,a,"_"); n++; s[n]=a[2]; if(n==2){print s[2]-s[1]; exit}}' "${TREES[0]}")
if [ -z "$INTERVAL" ] || [ "$INTERVAL" -le 0 ]; then
  echo "错误：无法从 ${TREES[0]} 推断树的间隔（至少需要两棵树）" >&2
  exit 1
fi

TMP="$COMBINED_TREES.tmp"
{
  echo "#NEXUS"
  echo "# Combined from ${#TREES[@]} trees file(s), burn-in ${BURNIN_PERCENT}% per file, states renumbered with interval $INTERVAL"
  echo "$HEADER" | grep -v '^#NEXUS'
} > "$TMP"

next_state=0
total_kept=0
for f in "${TREES[@]}"; do
  # 只统计以分号结尾的完整树（被中断的链最后一棵可能不完整）
  total=$(awk '/^tree STATE_/ && /;[[:space:]]*$/{n++} END{print n+0}' "$f")
  skip=$(( total * BURNIN_PERCENT / 100 ))
  kept=$(( total - skip ))
  awk -v skip="$skip" -v st="$next_state" -v iv="$INTERVAL" '
    /^tree STATE_/ && /;[[:space:]]*$/ {
      n++; if (n<=skip) next
      sub(/^tree STATE_[0-9]+/, "tree STATE_" st); st+=iv; print
    }
  ' "$f" >> "$TMP"
  next_state=$(( next_state + kept * INTERVAL ))
  total_kept=$(( total_kept + kept ))
  echo "${f#"$BASE"/}: 共 $total 棵树，丢弃 $skip 棵，保留 $kept 棵"
done
echo "End;" >> "$TMP"
mv "$TMP" "$COMBINED_TREES"

if [ "$total_kept" -eq 0 ]; then
  echo "错误：去除烧入期后没有剩余的树" >&2
  exit 1
fi

echo "已合并 ${#TREES[@]} 个树文件（共 $total_kept 棵树）-> ${COMBINED_TREES#"$BASE"/}"

# 无法自动运行 TreeAnnotator 时，提示用户手动操作（合并后的树文件已保留）
manual_hint() {
  echo "已保留合并后的树文件：${COMBINED_TREES#"$BASE"/}（烧入期已按链去除）"
  echo "请手动运行 TreeAnnotator，烧入设为 0，例如："
  echo "  treeannotator -type $TREE_TYPE -heights $HEIGHTS -burninTrees 0 \\"
  echo "    \"$COMBINED_TREES\" \"$MCC_OUT\""
  echo "或在 TreeAnnotator 图形界面中打开该文件，Burnin 填 0。"
}

# 查找 TreeAnnotator 与 java：先用上面设定的路径，找不到再从 PATH 中查找
export PATH="$JAVA_DIR:$PATH"
if [ ! -x "$TREEANNOTATOR" ]; then
  TREEANNOTATOR=$(command -v treeannotator || true)
fi
if [ -z "$TREEANNOTATOR" ] || ! command -v java > /dev/null; then
  [ -z "$TREEANNOTATOR" ] && echo "提示：没有找到 treeannotator（已检查 TREEANNOTATOR 变量和 PATH）"
  command -v java > /dev/null || echo "提示：没有找到 java（已检查 JAVA_DIR 变量和 PATH）"
  manual_hint
  exit 0
fi
echo "使用 TreeAnnotator：$TREEANNOTATOR"

# 旧版 TreeAnnotator（如 BEAST 10.5）不支持 -hpdIntervals，只输出 95% HPD
TA_ARGS=(-type "$TREE_TYPE" -heights "$HEIGHTS" -burninTrees 0)
if "$TREEANNOTATOR" -help 2>&1 | grep -q 'hpdIntervals'; then
  TA_ARGS+=(-hpdIntervals "$HPD")
elif [ "$HPD" != "0.95" ]; then
  echo "警告：该版本 TreeAnnotator 不支持 -hpdIntervals，HPD 将使用默认的 95%"
fi

# 烧入期已在合并时按链去除，这里不再丢弃
if ! "$TREEANNOTATOR" "${TA_ARGS[@]}" "$COMBINED_TREES" "$MCC_OUT"; then
  echo "提示：TreeAnnotator 运行失败（见上方报错）"
  manual_hint
  exit 1
fi
echo "MCC 树 -> ${MCC_OUT#"$BASE"/}"
