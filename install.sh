#!/bin/bash
set -euo pipefail

if [[ $(uname -s) != "Darwin" || $(uname -m) != "arm64" ]]; then
    echo "Apollo Live Radio requires an Apple Silicon Mac." >&2
    exit 1
fi

for command in python3.10 ffmpeg ffprobe; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "Required command not found: $command" >&2
        echo "Install it with Homebrew: brew install python@3.10 ffmpeg" >&2
        exit 1
    fi
done

if [[ $(python3.10 -c 'import platform; print(platform.machine())') != "arm64" ]]; then
    echo "Native arm64 Python 3.10 is required; Intel Python is not supported." >&2
    exit 1
fi

project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=$project_dir/.venv/bin/python

python3.10 -m venv "$project_dir/.venv"
"$python" -m pip install --upgrade pip
"$python" -m pip install -r "$project_dir/requirements.txt"
(
    cd "$project_dir"
    "$python" -c 'import inference; print("Apollo checkpoint:", inference.resolve_checkpoint(inference.OFFICIAL_CHECKPOINT))'
)

printf '\nReady.\n'
printf 'Convert a file: %s/apollo-upscale input.mp3\n' "$project_dir"
printf 'Start live radio: %s/apollo-live --source YOUR_STREAM_URL --host 0.0.0.0 --prebuffer 10\n' "$project_dir"
