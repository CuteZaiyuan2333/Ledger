#!/usr/bin/env bash
# Intel XPU 一次性环境准备:让 Triton 的 XPU 后端能在本机编译。
#
# Triton XPU 首次启动会用系统 C++ 编译器构建一个小的 SYCL/Level-Zero 驱动扩展
# (triton/backends/intel/driver.c),需要 level_zero/ze_api.h。多数发行版把它放在
# level-zero-devel(或 level-zero-headers)包里;没装时本脚本把单头文件下载到
# $PTE_XPU_INCLUDE。
#
# 用法:  source scripts/xpu_env.sh     # 之后同一 shell 里运行 python
# 恒久:  把 source 这一行加进 ~/.bashrc,或安装发行版的 level-zero-devel。
#
# 注意:本脚本会被 source,因此不设置 set -e/-u,避免影响调用者的 shell。

INC="${PTE_XPU_INCLUDE:-$HOME/.local/include}"
HDR="$INC/level_zero/ze_api.h"

if [[ ! -f "$HDR" ]]; then
    echo "[xpu-env] 未找到 $HDR,尝试下载 Level Zero 头文件..." >&2
    mkdir -p "$INC/level_zero" 2>/dev/null
    url="https://raw.githubusercontent.com/oneapi-src/level-zero/master/include/ze_api.h"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 "$url" -o "$HDR.tmp" && mv "$HDR.tmp" "$HDR"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$HDR.tmp" "$url" && mv "$HDR.tmp" "$HDR"
    fi
    if [[ ! -f "$HDR" ]]; then
        echo "[xpu-env] 下载失败;请安装 level-zero-devel,或手动放置 $HDR" >&2
    fi
fi

# Triton 的构建脚本从 CPATH 找头文件;登录时已有的值保留。
case ":${CPATH:-}:" in
    *":$INC:"*) ;;
    *) export CPATH="$INC${CPATH:+:$CPATH}" ;;
esac
export PTE_XPU_INCLUDE="$INC"

echo "[xpu-env] CPATH=$CPATH"
PY="${PYTHON:-python3}"
if "$PY" -c 'import torch' >/dev/null 2>&1; then
    "$PY" - <<'PY'
import torch
if torch.xpu.is_available():
    p = torch.xpu.get_device_properties(torch.xpu.current_device())
    print("[xpu-env] torch %s / XPU %s (%.1f GiB)" % (torch.__version__, p.name, p.total_memory / 2**30))
else:
    print("[xpu-env] 警告:torch.xpu 不可用(检查驱动 / torch 是否为 XPU 构建)")
PY
else
    echo "[xpu-env] 提示:当前 python 没有 torch;激活 venv 后重新 source 可显示设备信息"
fi
