#!/usr/bin/env bash
# 在数据集目录运行：bash script/1-Delphy-run.sh
# 模型：估计钟速率、NO 与 GT 的 MRCA 校准、自由拓扑、SkyGrid 群体历史
set -euo pipefail

# 可修改参数：路径与并行链
BASE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BIN="$BASE/bin/delphy"                      # Delphy 可执行文件
OUT_DIR="$BASE/output"                      # 各链输出到其下的 chain_s<种子> 目录
FASTA="$BASE/input/chrY_1043.fasta"        # 输入比对
REFERENCE="$BASE/input/reference.fasta"    #? 随便挑一条共识序列
REFERENCE_STANDARD=custom                  # 使用自定义参考
EXPECTED_LENGTH=66315                      # 预期比对长度，单位为位点
SAMPLE_DATE=2020-01-01                     #! 现代样本统一使用的采样日期
CAL_FILE="$BASE/input/calibrations.cal"    # MRCA 校准文件
MAX_MISSING_FRACTION=0.20                  # --v0-human-max-missing-fraction
CONSTANT_SITES="A=1841399,C=2539443,G=2572713,T=1865006"  # 补回的恒定位点组成，共 8818561 个

SUBST_MODEL=GTR+FO                         #! 核苷酸替换模型
SITE_RATE_HETEROGENEITY=false              #! 不建议打开
MU_INIT=8.333e-10                          #! 分子钟初始速率，每位点每年替换数
MU_PRIOR_MEAN=8.333e-10                    #  均值
MU_PRIOR_SD=8.333e-10                      #  标准差

POP_MODEL=skygrid                          # 群体历史模型
SKYGRID_TYPE=staircase                     # 可选：staircase（分段恒定）、log-linear（对数尺度分段线性）
SKYGRID_CUTOFF=200000                      # Skygrid 截止时间，单位为年
SKYGRID_NUM_PARAMETERS=50                 #! Skygrid 人口曲线参数个数
TAU_ALPHA=0.001                            # 平滑度 Gamma 超先验的形状参数
TAU_BETA=0.001                             # 平滑度 Gamma 超先验的速率参数
LOW_POP_BARRIER=10                         # 低于此共祖时间尺度时施加惩罚，单位为年
COAL_GRID_STEP=20                          # 共祖计算网格的固定步长，单位为年

THREADS=2                                  # 每条链使用的线程数
SEEDS=(1 2 3 4 5 6 7)                 # 每条链的随机种子，并行运行
STEPS=150000000                            # 每条链运行的总步数
LOG_EVERY=100000                          # 每隔多少步记录一次日志
TREE_EVERY=10000000                         # 每隔多少步记录一棵树
TREE_DIGITS=9                              # 树文件中枝长的有效数字位数
SNAPSHOT_EVERY=100000000                   # 每隔多少步写一次 .dphy 快照

DELPHY_FLAGS=(
  --v0-human-mode                          # 启用人类序列输入模式
  --v0-skygrid-infer-prior-smoothness      # 估计 Skygrid 平滑度
  --v0-exact-coalescent-correction         # 启用精确共祖修正
  --v0-allow-free-topology-calibration     # 允许在自由拓扑下使用 MRCA 校准
  --v0-threshold-partition                 # 使用阈值分区并行更新树
  --v0-global-scale-move                   # 速率与节点时间联合缩放移动，改善速率-时间脊线混合
  --v0-skip-fixed-tip-moves                # 样本日期固定时跳过无效的末端日期移动
  --v0-report-timing                       # 输出运行计时
  --v0-batch-aligned-output                # 在批次边界写日志，避免截断批次
  --v0-local-moves-per-node-per-global-move 20   # 每批每节点的局部移动数
  --v0-spr-wide-fraction 0.001                   # 全树 SPR 的比例
  --v0-global-scale-moves-per-global-move 8      # 每批的联合缩放次数
  --v0-global-scale-window 0.03                  # 联合缩放的步幅
  --v0-global-scale-batch                        # 联合缩放批量计算
  --v0-global-scale-refit-skygrid                # 联合缩放时 Skygrid 曲线随树调整
)
if [ "$SITE_RATE_HETEROGENEITY" = true ]; then
  DELPHY_FLAGS+=(--v0-site-rate-heterogeneity)
fi

# 彩色进度条
PB_INTERVAL=2                               # 终端刷新间隔，单位为秒
PB_PLAIN_INTERVAL=600                       # 输出不是终端时的汇报间隔，单位为秒

declare -A PB_STEP0 PB_TIME0

pb_duration() {
  local s=$1
  if (( s >= 86400 )); then
    printf '%d天%02d时%02d分' $((s / 86400)) $((s % 86400 / 3600)) $((s % 3600 / 60))
  else
    printf '%02d时%02d分%02d秒' $((s / 3600)) $((s % 3600 / 60)) $((s % 60))
  fi
}

# 生成一条链的显示行，结果写入 PB_LINE、PB_ETA（-1 表示未知）和 PB_DONE
pb_chain() {
  local seed=$1 pid=$2 width=$3 total=$STEPS
  local dir="$OUT_DIR/chain_s$seed" last="" step=0 reported="" speed=0 code=""
  local R=$'\033[1;31m' G=$'\033[1;32m' Y=$'\033[1;33m' C=$'\033[1;36m' D=$'\033[2m' N=$'\033[0m'
  PB_ETA=-1
  PB_DONE=0

  if [ -f "$dir/stderr.txt" ]; then
    last=$(tail -c 20000 "$dir/stderr.txt" | grep -aoE '[0-9.]+ M steps/s, Step [0-9]+' | tail -n 1) || true
  fi
  if [ -n "$last" ]; then
    step=${last##* }
    reported=${last%% *}
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    code="未知"
    if [ -f "$dir/exit.txt" ]; then read -r _ code < "$dir/exit.txt" || true; fi
    PB_DONE=1
  fi

  if (( step > 0 )); then
    if [ -z "${PB_STEP0[$seed]:-}" ]; then
      PB_STEP0[$seed]=$step
      PB_TIME0[$seed]=$SECONDS
    fi
    local ds=$((step - PB_STEP0[$seed])) dt=$((SECONDS - PB_TIME0[$seed]))
    if (( ds > 0 && dt >= 10 )); then
      speed=$((ds / dt))
    elif [[ $reported =~ ^([0-9]+)\.([0-9])$ ]]; then
      speed=$((10#${BASH_REMATCH[1]} * 1000000 + 10#${BASH_REMATCH[2]} * 100000))
    fi
    if (( speed > 0 )); then
      PB_ETA=$(( step >= total ? 0 : (total - step) / speed ))
    fi
  fi

  local permille=$((step >= total ? 1000 : step * 1000 / total))
  local filled=$((permille * width / 1000)) bar="" rest="" i
  for ((i = 0; i < filled; i++)); do bar+="█"; done
  for ((i = filled; i < width; i++)); do rest+="░"; done

  local color=$C note
  if (( PB_DONE )) && [ "$code" = 0 ]; then
    color=$G note="${G}完成${N}"
    PB_ETA=0
  elif (( PB_DONE )); then
    color=$R note="${R}失败 (exit $code)${N}"
    PB_ETA=0
  elif (( step == 0 )); then
    note="${D}初始化中…${N}"
  elif (( PB_ETA < 0 )); then
    note="${D}估算中…${N}"
  else
    note="剩余 ${Y}$(pb_duration "$PB_ETA")${N}"
  fi
  printf -v PB_LINE '%-10s %s%s%s%s%s %3d.%d%% %5d/%dM %d.%02dM步/s %s' \
    "chain_s$seed" "$color" "$bar" "$D" "$rest" "$N" $((permille / 10)) $((permille % 10)) \
    $((step / 1000000)) $((total / 1000000)) $((speed / 1000000)) $((speed % 1000000 / 10000)) "$note"
}

# 持续显示所有链的进度，全部结束后返回
pb_watch() {
  local tty=0 drawn=0 next_plain=0
  [ -t 1 ] && tty=1
  if (( tty )); then
    printf '\033[?7l'                       # 关闭自动换行，保证原地刷新
    trap 'printf "\033[?7h\n"' EXIT
    trap 'exit 130' INT TERM
  fi
  while true; do
    local cols width i lines=() running=0 max_eta=0 unknown=0
    cols=$(tput cols 2>/dev/null) || cols=100
    width=$((cols - 66))
    (( width < 10 )) && width=10
    (( width > 40 )) && width=40
    for i in "${!SEEDS[@]}"; do
      pb_chain "${SEEDS[$i]}" "${pids[$i]}" "$width"
      lines+=("$PB_LINE")
      (( PB_DONE )) || running=1
      if (( PB_ETA < 0 )); then unknown=1; elif (( PB_ETA > max_eta )); then max_eta=$PB_ETA; fi
    done
    if (( ! running )); then
      lines+=($'\033[1;32m全部链已结束\033[0m')
    elif (( unknown )); then
      lines+=($'\033[1;35m整体剩余时间：估算中…\033[0m')
    else
      lines+=($'\033[1;35m'"整体剩余时间：$(pb_duration "$max_eta")，预计 $(date -d "+$max_eta seconds" '+%m-%d %H:%M') 完成"$'\033[0m')
    fi
    if (( tty )); then
      (( drawn )) && printf '\033[%dA' "$drawn"
      printf '\r\033[2K%s\n' "${lines[@]}"
      drawn=${#lines[@]}
    elif (( ! running || SECONDS >= next_plain )); then
      printf '%s\n' "${lines[@]}" | sed 's/\x1b\[[0-9;]*m//g'
      # 尚无剩余时间估计时尽快再汇报一次
      next_plain=$((SECONDS + (unknown ? 30 : PB_PLAIN_INTERVAL)))
    fi
    (( running )) || break
    sleep "$PB_INTERVAL"
  done
  if (( tty )); then
    printf '\033[?7h'
    trap - EXIT INT TERM
  fi
}

run_chain() {
  local seed=$1
  local out="$OUT_DIR/chain_s$seed"
  local status=0
  "$BIN" "${DELPHY_FLAGS[@]}" --v0-seed "$seed" \
    --v0-in-fasta "$FASTA" \
    --v0-human-reference-fasta "$REFERENCE" \
    --v0-human-reference-standard "$REFERENCE_STANDARD" \
    --v0-human-expected-length "$EXPECTED_LENGTH" \
    --v0-human-uniform-sample-date "$SAMPLE_DATE" \
    --v0-human-max-missing-fraction "$MAX_MISSING_FRACTION" \
    --v0-human-snp-only-constant-sites "$CONSTANT_SITES" \
    --v0-calibration-file "$CAL_FILE" \
    --v0-subst-model "$SUBST_MODEL" \
    --v0-init-mutation-rate "$MU_INIT" \
    --v0-mu-prior-mean "$MU_PRIOR_MEAN" \
    --v0-mu-prior-stddev "$MU_PRIOR_SD" \
    --v0-pop-model "$POP_MODEL" \
    --v0-skygrid-type "$SKYGRID_TYPE" \
    --v0-skygrid-cutoff "$SKYGRID_CUTOFF" \
    --v0-skygrid-num-parameters "$SKYGRID_NUM_PARAMETERS" \
    --v0-skygrid-tau-prior-alpha "$TAU_ALPHA" \
    --v0-skygrid-tau-prior-beta "$TAU_BETA" \
    --v0-skygrid-low-pop-barrier-loc "$LOW_POP_BARRIER" \
    --v0-coal-prior-fixed-t-step "$COAL_GRID_STEP" \
    --v0-threads "$THREADS" \
    --v0-steps "$STEPS" \
    --v0-log-every "$LOG_EVERY" \
    --v0-tree-every "$TREE_EVERY" \
    --v0-out-trees-digits "$TREE_DIGITS" \
    --v0-delphy-snapshot-every "$SNAPSHOT_EVERY" \
    --v0-out-delphy-file "$out/chain.dphy" \
    --v0-out-log-file "$out/chain.log" --v0-out-trees-file "$out/chain.trees" \
    --v0-human-audit-report "$out/chain.audit.json" > "$out/stdout.txt" \
    2> "$out/stderr.txt" || status=$?
  echo "exit $status" > "$out/exit.txt"
  return "$status"
}

# 启动前清除上一次运行的状态，避免进度条误读
for seed in "${SEEDS[@]}"; do
  mkdir -p "$OUT_DIR/chain_s$seed"
  rm -f "$OUT_DIR/chain_s$seed/exit.txt"
  : > "$OUT_DIR/chain_s$seed/stderr.txt"
done

echo "运行日志写入 $OUT_DIR/chain_s<种子>/stderr.txt"
pids=()
for seed in "${SEEDS[@]}"; do
  run_chain "$seed" &
  pids+=("$!")
done
pb_watch
status=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    status=1
    log="$OUT_DIR/chain_s${SEEDS[$i]}/stderr.txt"
    printf '\033[1;31mchain_s%s 运行失败，%s 的末尾内容：\033[0m\n' "${SEEDS[$i]}" "$log" >&2
    tail -n 15 "$log" | cut -c1-300 >&2
  fi
done
# 定义彩色输出函数
echo_black()  { echo -e "\033[1;30m$*\033[0m"; }
echo_red()    { echo -e "\033[1;31m$*\033[0m"; }
echo_green()  { echo -e "\033[1;32m$*\033[0m"; }
echo_yellow() { echo -e "\033[1;33m$*\033[0m"; }
echo_blue()   { echo -e "\033[1;34m$*\033[0m"; }
echo_magenta(){ echo -e "\033[1;35m$*\033[0m"; }  
echo_cyan()   { echo -e "\033[1;36m$*\033[0m"; } 
echo_white()  { echo -e "\033[37m$*\033[0m"; }

if [ "$status" -eq 0 ]; then
  echo_cyan "任务运行完成！下一步请依次执行："
  echo_green "1. 使用 bash script/2-Delphy-clades.sh 汇总各链的分支群年代。（可做可不做）"
  echo_green "2. 使用 bash script/3-combine-logs.sh 合并logs（如果开启了多条链）。"
  echo_green "3. 使用 bash script/4-combine-TreeAnnotator.sh 软件合并trees（调用TreeAnnotator软件）。"
  echo_green "4. 使用 Tracer 软件查看log的ESS。"
  echo_green "5. 使用 FigTree 软件查看tree。"
fi
exit "$status"