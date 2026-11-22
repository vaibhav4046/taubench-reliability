#!/usr/bin/env bash
# Run one arm of the experiment against the local llama-server (see README).
# Usage: scripts/run_arm.sh <llm_agent|guarded_agent> <save-name> [num_tasks | dev | test] [num_trials]
#   dev/test read task IDs from splits/<name>.txt (made by scripts/make_split.py)
set -euo pipefail
AGENT=${1:?agent}; NAME=${2:?save name}; TASKS=${3:-20}; TRIALS=${4:-3}
MODEL=openai/qwen3.5-4b
ARGS='{"temperature":0,"max_tokens":768,"timeout":180,"num_retries":1,"api_base":"http://127.0.0.1:8089/v1","api_key":"local","extra_headers":{"Connection":"close"},"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
export TAU2_JUDGE_MODEL=$MODEL TAU2_JUDGE_ARGS=$ARGS PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/../tau2-bench"
uv run python ../agent/run.py run \
  --domain retail --agent "$AGENT" \
  --agent-llm $MODEL --agent-llm-args "$ARGS" \
  --user-llm $MODEL --user-llm-args "$ARGS" \
  --communicate-scorer substring \
  $( [ -f "../splits/$TASKS.txt" ] && echo --task-ids $(cat "../splits/$TASKS.txt") || echo --num-tasks "$TASKS" ) --num-trials "$TRIALS" --seed 300 \
  --max-concurrency ${CONC:-1} --save-to "$NAME"
