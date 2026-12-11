#!/usr/bin/env bash
# Step 2 - convert the merged model to GGUF (the format llama.cpp runs on CPUs) and make 3 smaller versions.
#
#   bash 02_convert.sh work/merged
#
# Needs: git, cmake, a C++ compiler, python3, ~40 GB free disk. Takes roughly 20-40 minutes.
# Output (in work/gguf/):
#   hcm-llama31-8b-f16.gguf      ~16 GB   full precision - the reference for step 5
#   hcm-llama31-8b-Q8_0.gguf     ~8.5 GB
#   hcm-llama31-8b-Q5_K_M.gguf   ~5.7 GB
#   hcm-llama31-8b-Q4_K_M.gguf   ~4.9 GB
set -euo pipefail

MERGED="${1:-work/merged}"
OUT="work/gguf"
mkdir -p "$OUT"

if [ ! -d llama.cpp ]; then
  git clone https://github.com/ggml-org/llama.cpp
fi
# record the exact llama.cpp version - goes into the handover
git -C llama.cpp rev-parse HEAD > "$OUT/llama_cpp_commit.txt"
echo "llama.cpp commit: $(cat "$OUT/llama_cpp_commit.txt")"

python3 -m pip install -r llama.cpp/requirements.txt
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF
cmake --build llama.cpp/build --config Release -j

python3 llama.cpp/convert_hf_to_gguf.py "$MERGED" --outfile "$OUT/hcm-llama31-8b-f16.gguf" --outtype f16

for Q in Q8_0 Q5_K_M Q4_K_M; do
  llama.cpp/build/bin/llama-quantize "$OUT/hcm-llama31-8b-f16.gguf" "$OUT/hcm-llama31-8b-$Q.gguf" "$Q"
done

ls -lh "$OUT"/*.gguf
echo "Step 2 done. Next: step 3 (optional merged check) or step 4 (start the server + template check)."
