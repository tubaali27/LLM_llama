# HCM fine-tuned model — deployment guide for DevOps

**What:** deploy `hcm-llm.service`, a fine-tuned Llama-3.1-8B-Instruct model served by llama.cpp on CPU, on the Hetzner
server (Ubuntu 24.04), for the HCM backend to call over the private network.
**Model owner (questions about the model):** Tuba · **Date of this package:** 30 September 2026

Everything you need is in this folder. You do **not** need GPU drivers, Docker, or any external AI service.

---

## 1. What ends up running

```
HCM backend ──private network, Authorization: Bearer <key>──►  hcm-llm.service (port 8080)
(Celery job)                                                   = /opt/hcm-llm/bin/llama-server
                                                               + /opt/hcm-llm/models/hcm-llama31-8b-<version>.gguf
```

| Permanent item | Location |
|---|---|
| Server program (llama.cpp, self-contained binary) | `/opt/hcm-llm/bin/llama-server` |
| Model file (4.9–8.5 GB, chosen automatically in step 3) | `/opt/hcm-llm/models/` |
| API key (64 hex characters) | `/etc/hcm-llm/api_keys` (root + service only) |
| Chat template (Llama 3.1, date fixed to the training date) | `/opt/hcm-llm/chat_template.jinja` |
| systemd unit, runs as user `llm`, read-only system | `/etc/systemd/system/hcm-llm.service` |
| API | port 8080 on `127.0.0.1` or the private IP: `POST /v1/chat/completions` (OpenAI-compatible), `GET /health` |

At runtime: ~6–10 GB RAM, ~6–10 GB disk, all cores busy for tens of seconds per request, **no outgoing network
traffic**.

## 2. What is in this folder

```
hcm-llm-devops-handover/
├── DEVOPS_DEPLOYMENT_GUIDE.md      ← this file
├── SHA256SUMS.txt                  ← checksums, to verify the copy on the server
└── cpu_handover/                   ← run everything from here
    ├── final_adapter/              ← the fine-tuned adapter (0.168 GB)
    ├── prepare_model.sh            ← step 3: merge, convert, test, choose (one command)
    ├── install_service.sh          ← step 5: install as a systemd service with an API key
    ├── smoke_test.py               ← step 6: check the service
    ├── 01_merge.py … 06_make_handover.py, kit_common.py   (used by prepare_model.sh)
    ├── requirements.txt
    └── data/                       ← 86 test inputs + expected answers, prompt contract
```

**Confidential:** `data/` contains real (redacted) screen text from employees. Keep this folder on company machines and
private storage only.

## 3. Server requirements

| | Minimum | Recommended |
|---|---|---|
| CPU | x86-64 with **AVX2** | 8–16 **dedicated** cores (dedicated vCPU / dedicated server) |
| RAM | 16 GB | 32 GB (faster standard merge + full-precision reference test) |
| Free disk | **60 GB** during step 3 | 80 GB |
| OS | Ubuntu 24.04 | — |
| Outbound internet | Hugging Face, GitHub, PyPI — **during step 3 only** | — |

Check:
```bash
lscpu | grep -E 'Model name|^CPU\(s\)|Core'; grep -o -m1 avx2 /proc/cpuinfo; free -h; df -h ~
```

## 4. Before you start

| # | Needed | Notes |
|---:|---|---|
| 1 | **Hugging Face token** from a company account that has accepted the licence of `meta-llama/Llama-3.1-8B-Instruct` | read access is enough; used only in step 3 to download the base model; set it in the shell, never in a file |
| 2 | **The HCM backend's private IP** | for the listen address and the firewall rule |
| 3 | **This server's private IP** (Hetzner Cloud Network / vSwitch) | the service listens there, never on 0.0.0.0 |
| 4 | Go-ahead from the model owner / senior | the target HCM feature is still being confirmed; installing and testing is fine, **connecting HCM waits for that** |

## 5. Deployment steps

All commands as a normal user with sudo rights.

### Step 1 — Install tools (5 min)
```bash
sudo apt update && sudo apt install -y python3-venv python3-pip git cmake build-essential curl tmux unzip
```

### Step 2 — Copy this folder to the server and verify it (5 min)
From the machine that has the folder:
```bash
rsync -a hcm-llm-devops-handover/ <user>@<server>:~/hcm-llm-devops-handover/
```
On the server:
```bash
cd ~/hcm-llm-devops-handover && sha256sum -c SHA256SUMS.txt
```
Every line must say `OK`.

### Step 3 — Prepare the model (3–6 h, unattended)
```bash
cd ~/hcm-llm-devops-handover/cpu_handover
tmux new -s model                 # keeps running if SSH drops; come back with: tmux attach -t model
export HF_TOKEN=<token>           # from section 4
bash prepare_model.sh --quick     # optional 1-hour trial run (10 test inputs per version)
bash prepare_model.sh             # the real run (86 test inputs per version)
```
It automatically:
1. checks the server, the adapter and the token;
2. builds llama.cpp for this CPU and merges the adapter into the base model (a low-memory method if RAM < 30 GB);
3. converts to GGUF and makes 3 smaller versions (Q8_0 ~8.5 GB, Q5_K_M ~5.7 GB, Q4_K_M ~4.9 GB);
4. checks that llama-server formats all 86 test prompts identically to training (`--jinja`);
5. runs every version on the 86 test inputs and compares the answers with the training notebook's;
6. chooses the **smallest version with 100% valid output and at most 2 fewer identical answers than full precision**,
   and writes `work/hcm-llama31-8b-handover/` (model file, checksum, test answers, `HANDOVER.md`).

It is safe to re-run: finished parts are skipped. Logs are in `work/logs/`.

**When it finishes:** send `work/hcm-llama31-8b-handover/HANDOVER.md` to the model owner (Tuba). It contains the
results table, the chosen version, the measured latency and RAM, and the prompt contract for the backend.

### Step 4 — Review (model owner)
Wait for the model owner's OK on `HANDOVER.md` before step 5. If step 3 printed "No version passes", stop and send
`work/logs/` to the model owner.

### Step 5 — Install the service (5 min)
```bash
cd ~/hcm-llm-devops-handover/cpu_handover
sudo bash install_service.sh --listen <this server's private IP>      # or no option if HCM runs on this same server
```
It installs the binary and the chosen model under `/opt/hcm-llm`, checks the model's SHA-256, creates the API key (once),
writes and starts `hcm-llm.service`, and waits until `/health` answers.

**Firewall:** allow only the HCM backend to reach port 8080.
```bash
sudo ufw allow OpenSSH                                                   # first, so SSH stays open
sudo ufw allow from <HCM backend private IP> to any port 8080 proto tcp
sudo ufw enable
```
In the Hetzner Cloud Firewall, do **not** open port 8080 to the internet.

### Step 6 — Check the service (2 min)
```bash
sudo .venv/bin/python smoke_test.py --url http://<this server's private IP>:8080
```
Expected: seven `PASS` lines (health, no key refused, wrong key refused, real answer, valid JSON, usable, same as the
notebook) and `Service is ready for HCM.`

### Step 7 — Hand over to the HCM backend developer
| Give them | How |
|---|---|
| Base URL `http://<private IP>:8080/v1`, model name `hcm-llama31-8b-ocr-summary-v1` | any channel |
| The API key from `/etc/hcm-llm/api_keys` | **only** via the company secret store / the backend's environment variables; never chat or email |
| `HANDOVER.md` (prompt contract, output format, limits) | company channel |

Backend rules (also in `HANDOVER.md`): `temperature 0`, `max_tokens 160`, call from a **background job** (answers take
tens of seconds; HCM's user-facing limit is 12 s), validate every answer and fall back to the non-AI value on failure.

### Step 8 — Clean up and archive (5 min)
```bash
cd ~/hcm-llm-devops-handover/cpu_handover
rm -rf work/merged work/base work/gguf .venv/lib/python*/site-packages/torch   # ~50 GB of intermediate files
```
Copy `work/hcm-llama31-8b-handover/` to **private** company storage (it is the model release: model file + checksum +
test results). Keep `smoke_test.py` and `.venv` if you want to re-run the smoke test later (then skip removing torch).

---

## 6. Operations

| Task | Command |
|---|---|
| Status | `systemctl status hcm-llm` |
| Logs | `journalctl -u hcm-llm -f` |
| Restart | `sudo systemctl restart hcm-llm` |
| Health (for monitoring) | `curl -sf http://<private IP>:8080/health` → HTTP 200 |
| Rotate the API key | `openssl rand -hex 32 \| sudo tee /etc/hcm-llm/api_keys > /dev/null && sudo systemctl restart hcm-llm`, then update HCM's secret |
| New model version | put the new `final_adapter/` in `cpu_handover/`, delete `work/`, run step 3 and step 5 again |
| Remove completely | `sudo systemctl disable --now hcm-llm && sudo rm -rf /opt/hcm-llm /etc/hcm-llm /etc/systemd/system/hcm-llm.service && sudo systemctl daemon-reload` |

The service restarts automatically after a crash or reboot. It needs no internet access after step 3.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `sha256sum -c` shows FAILED | the copy is damaged; copy the folder again |
| `Missing 'cmake'` (or git, g++, curl) | redo step 1 |
| `Set HF_TOKEN first` / 401 / "gated repo" from Hugging Face | token missing, or its account has not accepted the Llama 3.1 licence |
| `Copy the final_adapter folder … first` | `cpu_handover/final_adapter/adapter_config.json` must exist |
| `Adapter file is too small` | the adapter was truncated in transfer; copy again (0.168 GB) |
| killed during the merge | not enough free RAM; stop other jobs (the script uses the low-memory method below 30 GB total RAM) |
| `llama-server stopped` / `did not become ready` | see `work/logs/server-<version>.log` |
| template check prints `DIFFERENT` | check `data/chat_template.jinja` exists (the server must use it: without it llama-server puts today's date into every prompt); otherwise send `work/logs/` to the model owner; do not continue |
| `No version passes the acceptance rule` | stop; send `work/logs/` and `work/results/` to the model owner |
| service does not start | `journalctl -u hcm-llm -n 50` |
| smoke test: `no key -> refused` FAILS | the service is running without `--api-key-file`; re-run step 5 |

## 8. Contacts and decisions

| Topic | Who |
|---|---|
| The model, test results, `HANDOVER.md` | Tuba (model owner) |
| Which HCM feature this serves (it was trained for `ocr_summary`, retired 23 Sep 2026) | senior / product owner — **before HCM is connected** |
| Privacy: the model reads employees' screen text (names are not removed) | privacy owner |
