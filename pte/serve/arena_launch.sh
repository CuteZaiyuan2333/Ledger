#!/usr/bin/env bash
# 对话测试台:在两张空卡上起五个模型进程(tmux 会话 arena,日志 /home/lyy2/arena/logs)。
#   arena_launch.sh start | stop | status
# 卡 A(默认物理 3):Qwen3-8B 全注意力 + StreamingLLM;卡 B(默认物理 2):两个 PTE + RWKV-7。
# 我方足迹恒为这两张卡;持有 /home/lyy2/pte_full_kl_20260929/gpuN.lock 的共享锁,独占式启动器会因此拒绝上卡。
set -euo pipefail
ROOT=/home/lyy2/arena
LOG=$ROOT/logs
GA=${ARENA_GPU_A:-3}
GB=${ARENA_GPU_B:-2}
PY=/home/lyy2/miniconda3/envs/pse/bin/python
BENCH=/home/lyy2/finite_state_bench_20260928
FSQ=/home/lyy2/finite_state_qa_20260928
LOCKS=/home/lyy2/pte_full_kl_20260929
ADAPTER_KL=/home/lyy2/pte_kl_round3_20260930/checkpoints/step7629.adapter.pt
ADAPTER_QA=/home/lyy2/rl_it100r1/it50.adapter.pt
NAMES="full stream pte_kl pte_qa rwkv"

uuid() { nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader; }
used() { nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits; }

start() {
    mkdir -p "$LOG"
    if tmux has-session -t arena 2>/dev/null; then echo "arena 会话已存在,先 stop"; exit 1; fi
    for g in $GA $GB; do
        [ "$g" = 6 ] && { echo "禁止使用 6 号卡"; exit 2; }
        u=$(used "$g"); [ "$u" -gt 1000 ] && { echo "卡 $g 已占用 ${u} MiB,拒绝启动"; exit 3; }
    done
    tmux new-session -d -s arena -n ctl "sleep infinity"
    local Q="$PY -m pte.serve.arena --log_dir $LOG"
    run() {  # run <名字> <卡> <额外环境> <参数…>
        local name=$1 gpu=$2 extra=$3; shift 3
        local env="CUDA_VISIBLE_DEVICES=$(uuid "$gpu") CUDA_DEVICE_ORDER=PCI_BUS_ID ARENA_GPU=$gpu OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false $extra"
        echo "=== $(date -Is) start $name gpu=$gpu" >> "$LOG/$name.log"
        tmux new-window -t arena -n "$name" \
            "cd /home/lyy2/PTE && env $env flock -s -n $LOCKS/gpu$gpu.lock $* >> $LOG/$name.log 2>&1; echo EXIT \$? \$(date -Is) >> $LOG/$name.log; sleep infinity"
    }
    local QP="PYTHONPATH=/home/lyy2/PTE"
    run full   "$GA" "$QP" $Q --kind full   --name full   --port 19311
    sleep 20
    run stream "$GA" "$QP" $Q --kind stream --name stream --port 19312 --window 2048 --sink 4
    sleep 20
    run pte_kl "$GB" "$QP" $Q --kind pte    --name pte_kl --port 19313 --window 512 --adapter "$ADAPTER_KL"
    sleep 20
    run pte_qa "$GB" "$QP" $Q --kind pte    --name pte_qa --port 19314 --window 512 --adapter "$ADAPTER_QA"
    sleep 20
    # RWKV 用 finite_state 评测的独立环境(FLA 内核),变量取自 finite_state_qa_20260928/scripts/run_gpu.sh
    local RENV="CUDA_HOME=/home/lyy2/miniconda3/envs/pse PATH=$BENCH/venv/bin:/home/lyy2/miniconda3/envs/pse/bin:/usr/bin:/bin"
    RENV="$RENV LD_LIBRARY_PATH=/home/lyy2/miniconda3/envs/pse/targets/x86_64-linux/lib:/home/lyy2/miniconda3/envs/pse/lib:$BENCH/venv/lib/python3.11/site-packages/z3/lib"
    RENV="$RENV PYTHONPATH=$FSQ/python_deps:$BENCH/src/fla:$BENCH/src/xlstm:/home/lyy2/PTE"
    RENV="$RENV TORCH_EXTENSIONS_DIR=$BENCH/cache/extensions TRITON_CACHE_DIR=$BENCH/cache/triton MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.0"
    run rwkv   "$GB" "$RENV" "$BENCH/venv/bin/python -m pte.serve.arena --log_dir $LOG" --kind rwkv --name rwkv --port 19315 --max_ctx 262144
    echo "已起五个进程;载入与自检约 2-4 分钟,用 status 查看"
}

status() {
    tmux has-session -t arena 2>/dev/null && tmux list-windows -t arena -F '#{window_name}' | tr '\n' ' ' && echo || echo "arena 会话不存在"
    nvidia-smi -i "$GA,$GB" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    for n in $NAMES; do
        [ -f "$LOG/$n.log" ] && printf '%-7s %s\n' "$n" "$(grep -E 'SERVING|SELF_CHECK|Error|EXIT|Traceback' "$LOG/$n.log" | tail -n 1 | cut -c1-200)"
    done
}

stop() {
    tmux kill-session -t arena 2>/dev/null && echo "已停止 arena 会话" || echo "arena 会话不存在"
}

case "${1:-status}" in
    start) start ;;
    stop) stop ;;
    status) status ;;
    *) echo "用法: $0 start|stop|status"; exit 2 ;;
esac
