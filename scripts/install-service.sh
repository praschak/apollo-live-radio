#!/bin/bash
set -euo pipefail

if [[ $(uname -s) != "Darwin" ]]; then
    echo "The background service requires macOS." >&2
    exit 1
fi

project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python=$project_dir/.venv/bin/python
if [[ ! -x $python ]]; then
    echo "Run ./install.sh first." >&2
    exit 1
fi

label=local.apollo-live
domain=gui/$(id -u)
target=$HOME/Library/LaunchAgents/$label.plist
escaped_project_dir=${project_dir//\\/\\\\}
escaped_project_dir=${escaped_project_dir//&/\\&}
escaped_project_dir=${escaped_project_dir//|/\\|}

mkdir -p "$HOME/Library/LaunchAgents" "$project_dir/logs"
sed "s|__PROJECT_DIR__|$escaped_project_dir|g" \
    "$project_dir/service/$label.plist" > "$target"

if launchctl print "$domain/$label" >/dev/null 2>&1; then
    launchctl bootout "$domain/$label"
fi
launchctl bootstrap "$domain" "$target"
launchctl kickstart "$domain/$label"
printf 'Apollo Live Radio is running at http://127.0.0.1:8090/stream.flac\n'
