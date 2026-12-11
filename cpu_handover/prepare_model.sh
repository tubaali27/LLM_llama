#!/usr/bin/env bash
# Prepare the exp-003 model for CPU hosting on THIS server (Ubuntu 24.04) - steps 1-4 of the handover guide,
# end to end: merge -> GGUF -> quantise -> prompt check -> score every version -> handover folder.
#
#   export HF_TOKEN=...            # Hugging Face token with access to meta-llama/Llama-3.1-8B-Instruct
#   bash prepare_model.sh          # full run (several hours - start it inside tmux)
#   bash prepare_model.sh --quick  # trial: 10 test inputs per version instead of 86
#
# Needs: final_adapter/ in this folder, ~60 GB free disk, 16 GB+ RAM (32 GB+ uses the standard merge;
# 16-30 GB uses llama.cpp's low-memory merge instead). Safe to re-run: finished steps are skipped.
#
# Test-only switches (e.g. a trial run on Google Colab before handing over to DevOps):
#   NO_VENV=1       use the current Python instead of creating .venv
#   MIN_RAM_GB=11   allow less than 16 GB RAM (low-memory merge; the 16 GB f16 file is not served)
set -euo pipefail
cd "$(dirname "$0")"

QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1
LIMIT_ARG=(); [ "$QUICK" = 1 ] && LIMIT_ARG=(--limit 10)
THREADS="${THREADS:-$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)}"   # physical cores
RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
DISK_GB=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
BIN=llama.cpp/build/bin
F16=work/gguf/hcm-llama31-8b-f16.gguf
PORT=8089                                      # private test port, not the production one
SERVER_PID=""
log() { echo; echo "==== $(date +%H:%M) $* ===="; }

# ---------------------------------------------------------------- checks before anything is downloaded
log "Server: $(lscpu | awk -F: '/Model name/ {gsub(/^ +/, "", $2); print $2; exit}') | ${THREADS} cores | ${RAM_GB} GB RAM | ${DISK_GB} GB free disk"
for cmd in python3 git cmake g++ curl; do
  command -v "$cmd" >/dev/null || { echo "Missing '$cmd'. Run: sudo apt update && sudo apt install -y python3-venv python3-pip git cmake build-essential curl"; exit 1; }
done
grep -q avx2 /proc/cpuinfo || echo "WARNING: this CPU has no AVX2 - the model will run very slowly."
[ "$RAM_GB" -ge "${MIN_RAM_GB:-15}" ] || { echo "Need at least 16 GB RAM (have ${RAM_GB} GB)."; exit 1; }
[ -f final_adapter/adapter_config.json ] || { echo "Copy the final_adapter folder into $(pwd) first."; exit 1; }
[ -f data/chat_template.jinja ] || { echo "data/chat_template.jinja is missing - use the complete package."; exit 1; }
[ -n "${HF_TOKEN:-}" ] || { echo "Set HF_TOKEN first:  export HF_TOKEN=<token with Llama-3.1-8B-Instruct access>"; exit 1; }
if [ ! -f "$F16" ] && [ "$DISK_GB" -lt 60 ]; then echo "Need ~60 GB free disk (have ${DISK_GB} GB)."; exit 1; fi
export HF_TOKEN
# transformers must never load TensorFlow (on machines that have it, e.g. Colab, a protobuf mismatch crashes it)
export USE_TF=0 USE_TORCH=1
mkdir -p work/gguf work/results work/logs

# ---------------------------------------------------------------- 0. software
log "0/6 Python environment"
if [ "${NO_VENV:-0}" = 1 ]; then
  echo "NO_VENV=1: using $(command -v python3)"
else
  [ -d .venv ] || python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
PY=python3
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install -q -r requirements.txt
"$PY" 01_merge.py --adapter final_adapter --check-only

log "0/6 llama.cpp (build for this CPU)"
[ -d llama.cpp ] || git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp rev-parse HEAD > work/gguf/llama_cpp_commit.txt
echo "llama.cpp commit: $(cat work/gguf/llama_cpp_commit.txt)"
"$PY" -m pip install -q -r llama.cpp/requirements.txt
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF > work/logs/cmake.log
cmake --build llama.cpp/build --config Release -j "$(nproc)" --target llama-server llama-quantize llama-export-lora >> work/logs/cmake.log

# ---------------------------------------------------------------- 1-2. merge + convert
if [ ! -f "$F16" ]; then
  if [ "$RAM_GB" -ge 30 ]; then
    log "1/6 Merge adapter into the base model (float16, standard route)"
    "$PY" 01_merge.py --adapter final_adapter --out work/merged
    log "2/6 Convert to GGUF f16"
    "$PY" llama.cpp/convert_hf_to_gguf.py work/merged --outfile "$F16" --outtype f16
  else
    log "1/6 Merge with llama.cpp (low-memory route, ${RAM_GB} GB RAM)"
    "$PY" -c "from huggingface_hub import snapshot_download as d; d('meta-llama/Llama-3.1-8B-Instruct', local_dir='work/base', allow_patterns=['*.json', '*.safetensors'])"
    "$PY" llama.cpp/convert_hf_to_gguf.py work/base --outfile work/gguf/base-f16.gguf --outtype f16
    "$PY" llama.cpp/convert_lora_to_gguf.py --base work/base --outfile work/gguf/lora-f16.gguf --outtype f16 final_adapter
    "$BIN/llama-export-lora" -m work/gguf/base-f16.gguf --lora work/gguf/lora-f16.gguf -o "$F16" -t "$THREADS"
    rm -f work/gguf/base-f16.gguf
  fi
else
  log "1-2/6 f16 GGUF already exists - skipping merge and conversion"
fi
TOKDIR=work/merged; [ -d work/merged ] || TOKDIR=work/base
if [ ! -d "$TOKDIR" ]; then   # tokenizer only, for the prompt check
  "$PY" -c "from huggingface_hub import snapshot_download as d; d('meta-llama/Llama-3.1-8B-Instruct', local_dir='work/base', allow_patterns=['tokenizer*', '*config.json'])"
  TOKDIR=work/base
fi

log "2/6 Quantise: Q8_0, Q5_K_M, Q4_K_M"
for Q in Q8_0 Q5_K_M Q4_K_M; do
  OUT=work/gguf/hcm-llama31-8b-$Q.gguf
  [ -f "$OUT" ] || "$BIN/llama-quantize" "$F16" "$OUT" "$Q" "$THREADS" > "work/logs/quantize-$Q.log" 2>&1
done
ls -lh work/gguf/*.gguf

# ---------------------------------------------------------------- 3. merged model check (standard route only)
if [ -d work/merged ] && [ ! -f work/results/merged/summary.json ] && [ "${SKIP_MERGED_CHECK:-0}" != 1 ]; then
  log "3/6 Check the merged model before conversion (11 samples, slow on CPU)"
  if [ "$QUICK" = 1 ]; then "$PY" 03_merged_check.py --merged work/merged --limit 3; else "$PY" 03_merged_check.py --merged work/merged; fi
fi

# ---------------------------------------------------------------- 4-5. prompt check + scoring in llama-server
start_server() {   # $1 = gguf, $2 = label
  "$BIN/llama-server" -m "$1" --jinja --chat-template-file data/chat_template.jinja -np 1 \
    --host 127.0.0.1 --port "$PORT" -c 4096 -t "$THREADS" > "work/logs/server-$2.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 300); do
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "llama-server stopped - see work/logs/server-$2.log"; exit 1; }
    sleep 2
  done
  echo "llama-server did not become ready - see work/logs/server-$2.log"; exit 1
}
stop_server() {
  if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
  SERVER_PID=""
}
trap 'stop_server || true' EXIT

VERSIONS=(Q8_0 Q5_K_M Q4_K_M)
if [ "$RAM_GB" -ge 24 ]; then VERSIONS=(f16 "${VERSIONS[@]}")
else echo "Note: ${RAM_GB} GB RAM is too little to serve the 16 GB f16 file - scoring the smaller versions only."; fi

# results from an earlier run must never be mistaken for this one
rm -f work/results/template_check.json
for Q in "${VERSIONS[@]}"; do rm -rf "work/results/$Q"; done
rm -rf work/hcm-llama31-8b-handover

FIRST=1
for Q in "${VERSIONS[@]}"; do
  GGUF=work/gguf/hcm-llama31-8b-$Q.gguf
  log "4-5/6 llama-server with $Q"
  start_server "$GGUF" "$Q"
  if [ "$FIRST" = 1 ]; then
    "$PY" 04_check_template.py --merged "$TOKDIR" --url "http://127.0.0.1:$PORT"
    FIRST=0
  fi
  "$PY" 05_score_server.py --label "$Q" --gguf "$GGUF" --pid "$SERVER_PID" --url "http://127.0.0.1:$PORT" "${LIMIT_ARG[@]}" \
    > "work/logs/score-$Q.log"
  tail -n 14 "work/logs/score-$Q.log"
  stop_server
done

# ---------------------------------------------------------------- 6. handover folder
log "6/6 Results table, choice and handover folder"
"$PY" 06_make_handover.py
echo
echo "Done. Review work/hcm-llama31-8b-handover/HANDOVER.md, then install the service:"
echo "   sudo bash install_service.sh            (API on 127.0.0.1:8080)"
echo "   sudo bash install_service.sh --listen <private IP of this server>"
