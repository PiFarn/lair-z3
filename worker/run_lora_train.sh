#!/usr/bin/env bash
set -euo pipefail

WORKER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAIR_DIR="$(dirname "$WORKER_DIR")"
VENV_PY="${LAIR_DIR}/.venv/bin/python"
[ -x "$VENV_PY" ] || VENV_PY="python3"
READY_FILE="${WORKER_DIR}/READY_FOR_LORA_TRAIN.json"

C_RESET=$'\033[0m'
C_BOLD=$'\033[1m'
C_BLUE=$'\033[1;38;5;75m'
C_GREEN=$'\033[1;32m'
C_YELLOW=$'\033[1;33m'
C_RED=$'\033[1;31m'

echo "${C_BLUE}==================================================================${C_RESET}"
echo "${C_BLUE}  LAIR-Z3 LOCAL LORA / DPO FINE-TUNING LAUNCHER${C_RESET}"
echo "${C_BLUE}==================================================================${C_RESET}"

if [ ! -f "$READY_FILE" ]; then
  echo "${C_YELLOW}[!] READY_FOR_LORA_TRAIN.json not present yet (< 50 Z3-verified proofs).${C_RESET}"
else
  SAMPLES=$("$VENV_PY" -c "import json; print(json.load(open('$READY_FILE')).get('samples', '?'))")
  echo "  Dataset ready     : ${C_GREEN}${SAMPLES} Z3-verified samples${C_RESET}"
fi

TEMP_NOW=$("$VENV_PY" -c 'import glob; ts=[float(open(p).read().strip())/1000 for p in glob.glob("/sys/class/hwmon/hwmon*/temp*_input") if 10000<float(open(p).read().strip())<120000]; print(f"{max(ts):.1f}°C" if ts else "N/A")')
RAM_FREE=$(free -h | awk '/^Mem:/ {print $7}')

echo ""
echo "${C_YELLOW}${C_BOLD}HOST RESOURCE IMPACT SUMMARY:${C_RESET}"
echo "  1. ${C_RED}Temporarily paused during training:${C_RESET}"
echo "     - lair-worker.service (pauses autonomous curriculum & self-improve)"
echo "     - ollama.service (frees inference RAM & CPU threads)"
echo "  2. ${C_GREEN}Background real-time services remain untouched.${C_RESET}"
echo "  3. ${C_BOLD}Resources:${C_RESET} Free RAM=${RAM_FREE} | Max CPU Temp=${TEMP_NOW} | Priority=Nice 19 (2 threads)"
echo ""

if [ "${1:-}" = "--dry-run" ]; then
  echo "${C_BLUE}[DRY-RUN] Impact simulation complete. No services were altered.${C_RESET}"
  exit 0
fi

read -r -p "Confirm launching LoRA fine-tuning? (type 'yes' to continue): " CONFIRM
if [ "$CONFIRM" != "yes" ]; then
  echo "${C_YELLOW}Aborted by user.${C_RESET}"
  exit 0
fi

cleanup() {
  echo ""
  echo "${C_BLUE}[RESTORE] Restarting ollama.service and lair-worker.service...${C_RESET}"
  sudo systemctl start ollama.service || true
  systemctl --user start lair-worker.service || true
  echo "${C_GREEN}[OK] Services restored.${C_RESET}"
}
trap cleanup EXIT

echo "${C_YELLOW}[1/3] Pausing lair-worker and ollama...${C_RESET}"
systemctl --user stop lair-worker.service || true
sudo systemctl stop ollama.service || true

echo "${C_YELLOW}[2/3] Running LoRA training pipeline (Nice=19)...${C_RESET}"
TRAIN_SCRIPT="${WORKER_DIR}/train_lora_gguf.py"
if [ -f "$TRAIN_SCRIPT" ]; then
  OMP_NUM_THREADS=2 nice -n 19 "$VENV_PY" "$TRAIN_SCRIPT"
  rm -f "$READY_FILE"
  echo "${C_GREEN}[3/3] Training complete and READY_FOR_LORA_TRAIN.json cleared.${C_RESET}"
else
  echo "${C_RED}[ERROR] Training script not found: ${TRAIN_SCRIPT}${C_RESET}"
  exit 1
fi
