#!/bin/bash
set -euo pipefail

usage() {
    echo "Usage: $0 --source URL [--station-name NAME] [--station-description TEXT]" >&2
}

source=
station_name="Apollo Live Radio"
station_description="Apollo restored 24-bit FLAC"
while [[ $# -gt 0 ]]; do
    case $1 in
        --source|--station-name|--station-description)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            case $1 in
                --source) source=$2 ;;
                --station-name) station_name=$2 ;;
                --station-description) station_description=$2 ;;
            esac
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            usage
            exit 2
            ;;
    esac
done

if [[ -z $source ]]; then
    usage
    exit 2
fi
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
mkdir -p "$HOME/Library/LaunchAgents" "$project_dir/logs"

export APOLLO_PROJECT_DIR=$project_dir
export APOLLO_SOURCE_URL=$source
export APOLLO_STATION_NAME=$station_name
export APOLLO_STATION_DESCRIPTION=$station_description
export APOLLO_PLIST_TARGET=$target
"$python" - "$project_dir/service/$label.plist" <<'PY'
import os
from pathlib import Path
import plistlib
import sys

with Path(sys.argv[1]).open("rb") as source:
    config = plistlib.load(source)
project = os.environ["APOLLO_PROJECT_DIR"]
config["ProgramArguments"] = [
    value.replace("__PROJECT_DIR__", project)
    for value in config["ProgramArguments"]
]
config["ProgramArguments"].extend([
    "--source", os.environ["APOLLO_SOURCE_URL"],
    "--station-name", os.environ["APOLLO_STATION_NAME"],
    "--station-description", os.environ["APOLLO_STATION_DESCRIPTION"],
])
config["WorkingDirectory"] = project
config["StandardOutPath"] = project + "/logs/apollo-live.log"
config["StandardErrorPath"] = project + "/logs/apollo-live.log"
with Path(os.environ["APOLLO_PLIST_TARGET"]).open("wb") as target:
    plistlib.dump(config, target)
PY

if launchctl print "$domain/$label" >/dev/null 2>&1; then
    launchctl bootout "$domain/$label"
fi
launchctl bootstrap "$domain" "$target"
launchctl kickstart "$domain/$label"
printf '%s is running at http://127.0.0.1:8090/stream.flac\n' "$station_name"
