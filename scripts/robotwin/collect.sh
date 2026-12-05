#!/usr/bin/env bash
# Collect Panthera demonstrations in RoboTwin with a task config kept in this repository.
# Usage: bash scripts/robotwin/collect.sh [task_name] [config_name] [episode_num]
# Defaults: move_pillbottle_pad, move_pillbottle_pad_panthera_single_30hz, the config's episode_num.
# RoboTwin reads configs only from its own task_config/, so the config is copied there first
# (a new file; no RoboTwin file is edited). Output: $ROBOTWIN_DIR/data/<task_name>/<config_name>/.
# DART=1 collects through dart_collect.py, which perturbs the expert (DART_PROB, DART_STD) and
# lists the perturbation frames in <output>/dart/; use a config such as *_dart.yml for that.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
ROBOTWIN_DIR="${ROBOTWIN_DIR:-$HOME/panthera/Panthera-HT_RoboTwin/RoboTwin}"
task_name="${1:-move_pillbottle_pad}"
config_name="${2:-move_pillbottle_pad_panthera_single_30hz}"
episode_args=()
if [[ -n "${3:-}" ]]; then
  episode_args=(--episode-num "$3")
fi

collector=script/collect_data.py
if [[ -n "${DART:-}" ]]; then
  collector="$here/dart_collect.py"
fi

cp "$here/$config_name.yml" "$ROBOTWIN_DIR/task_config/$config_name.yml"
# Tasks written in this repository (scripts/robotwin/envs/) are copied in as new files too, all of
# them, because a task may build on another (pick_medicine_shelf_mixed imports pick_medicine_shelf).
for env_file in "$here"/envs/*.py; do
  name="$(basename "$env_file" .py)"
  cp "$env_file" "$ROBOTWIN_DIR/envs/$name.py"
  cp "$here/envs/$name.json" "$ROBOTWIN_DIR/description/task_instruction/$name.json"
done
cd "$ROBOTWIN_DIR"
conda run --no-capture-output -n RoboTwin \
  python -u "$collector" "$task_name" "$config_name" "${episode_args[@]}"
