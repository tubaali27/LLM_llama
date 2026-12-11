#!/usr/bin/env bash
# Install the chosen model as a permanent service on this server (systemd), protected by an API key.
# Run AFTER prepare_model.sh has created work/hcm-llama31-8b-handover/.
#
#   sudo bash install_service.sh                          # listens on 127.0.0.1:8080 (HCM on this same server)
#   sudo bash install_service.sh --listen 10.0.0.2        # listens on this server's PRIVATE network address
#   sudo bash install_service.sh --listen 10.0.0.2 --port 8080 --threads 8
#
# What it sets up:
#   /opt/hcm-llm/bin/llama-server         the server program (built by prepare_model.sh)
#   /opt/hcm-llm/models/<chosen>.gguf     the model file (checked against SHA256SUMS.txt)
#   /opt/hcm-llm/chat_template.jinja      the chat template with the date fixed to the one used in training
#   /etc/hcm-llm/api_keys                 the API key (created once; readable by root and the service only)
#   hcm-llm.service                       starts at boot, restarts if it crashes, runs as user 'llm'
set -euo pipefail
cd "$(dirname "$0")"
[ "$(id -u)" = 0 ] || { echo "Run with sudo."; exit 1; }

LISTEN=127.0.0.1; PORT=8080
THREADS=$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)
while [ $# -gt 0 ]; do
  case "$1" in
    --listen) LISTEN="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done
[ "$LISTEN" = "0.0.0.0" ] && { echo "Refusing to listen on all addresses (0.0.0.0). Use 127.0.0.1 or the private network IP."; exit 1; }

HANDOVER=work/hcm-llama31-8b-handover
GGUF=$(find "$HANDOVER" -maxdepth 1 -name '*.gguf' | head -1)
[ -n "$GGUF" ] || { echo "No .gguf in $HANDOVER - run prepare_model.sh first."; exit 1; }
NAME=$(basename "$GGUF")
ALIAS=$(python3 -c "import json; print(json.load(open('data/contract.json'))['model_version'])")

echo "Installing $NAME as hcm-llm.service on $LISTEN:$PORT with $THREADS threads"
id llm > /dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin llm
install -d -m 755 /opt/hcm-llm/bin /opt/hcm-llm/models
install -m 755 llama.cpp/build/bin/llama-server /opt/hcm-llm/bin/llama-server
install -m 644 "$GGUF" "/opt/hcm-llm/models/$NAME"
install -m 644 data/chat_template.jinja /opt/hcm-llm/chat_template.jinja   # Llama 3.1 template, date fixed as in training
EXPECTED=$(awk '{print $1}' "$HANDOVER/SHA256SUMS.txt")
ACTUAL=$(sha256sum "/opt/hcm-llm/models/$NAME" | awk '{print $1}')
[ "$EXPECTED" = "$ACTUAL" ] || { echo "Checksum mismatch - the model file is damaged."; exit 1; }
echo "Model file checksum OK"

install -d -m 750 -o root -g llm /etc/hcm-llm
if [ ! -f /etc/hcm-llm/api_keys ]; then
  openssl rand -hex 32 > /etc/hcm-llm/api_keys
  echo "New API key created in /etc/hcm-llm/api_keys"
fi
chown root:llm /etc/hcm-llm/api_keys
chmod 640 /etc/hcm-llm/api_keys

cat > /etc/systemd/system/hcm-llm.service <<EOF
[Unit]
Description=HCM fine-tuned Llama 3.1 8B (${ALIAS}) - llama.cpp server
After=network-online.target
Wants=network-online.target

[Service]
User=llm
Group=llm
ExecStart=/opt/hcm-llm/bin/llama-server -m /opt/hcm-llm/models/${NAME} --jinja --chat-template-file /opt/hcm-llm/chat_template.jinja -np 1 --alias ${ALIAS} --host ${LISTEN} --port ${PORT} -c 4096 -t ${THREADS} --api-key-file /etc/hcm-llm/api_keys
Restart=always
RestartSec=5
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable hcm-llm > /dev/null
systemctl restart hcm-llm
echo -n "Waiting for the model to load"
for _ in $(seq 1 120); do
  curl -sf "http://${LISTEN}:${PORT}/health" > /dev/null && { echo " - ready."; break; }
  echo -n "."; sleep 2
done
systemctl is-active --quiet hcm-llm || { echo; echo "The service did not start. See: journalctl -u hcm-llm -n 50"; exit 1; }

echo
echo "Installed:"
echo "  endpoint   http://${LISTEN}:${PORT}/v1/chat/completions   (OpenAI-compatible, model name: ${ALIAS})"
echo "  health     http://${LISTEN}:${PORT}/health"
echo "  API key    /etc/hcm-llm/api_keys   (give it to the HCM backend through its secret store - never by chat or email)"
echo "  logs       journalctl -u hcm-llm -f"
echo "  restart    sudo systemctl restart hcm-llm"
if [ "$LISTEN" != "127.0.0.1" ]; then
  echo
  echo "Firewall: allow ONLY the HCM backend server to reach port ${PORT}, for example:"
  echo "  sudo ufw allow from <HCM backend private IP> to any port ${PORT} proto tcp"
  echo "  (and keep port ${PORT} closed in the Hetzner Cloud Firewall for the public internet)"
fi
echo
echo "Next: sudo .venv/bin/python smoke_test.py --url http://${LISTEN}:${PORT}"
