#!/bin/sh
# Mac / Linux: sh install.sh
set -e
SRC="$(dirname "$0")/skills/janim"
DST="$HOME/.claude/skills/janim"
rm -rf "$DST"
mkdir -p "$HOME/.claude/skills"
cp -R "$SRC" "$DST"
python3 "$DST/scripts/janim.py" setup
echo "Done. Restart Claude, then attach a video and type: /janim"
