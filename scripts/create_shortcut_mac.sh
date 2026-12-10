#!/usr/bin/env bash
# Create a double-clickable Desktop launcher for ZAO 分子工作台 on macOS.
# Equivalent of scripts/create_shortcut.ps1 (Windows).
#
# Usage:
#   bash scripts/create_shortcut_mac.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$SCRIPT_DIR/.." && pwd)"
LAUNCHER="$WS/launch_zao_ui_mac.py"
DESKTOP="$HOME/Desktop"
COMMAND_FILE="$DESKTOP/ZAO 分子工作台.command"

if [ ! -f "$LAUNCHER" ]; then
  echo "找不到 $LAUNCHER，请先确认仓库完整。" >&2
  exit 1
fi

{
  printf '#!/usr/bin/env bash\nset -e\n'
  printf 'cd -- %q\n' "$WS"
  cat <<'EOF'
PYTHON=".venv/bin/python3"
if [ ! -x "$PYTHON" ]; then
  PYTHON="python3"
fi
exec "$PYTHON" launch_zao_ui_mac.py
EOF
} > "$COMMAND_FILE"

chmod +x "$COMMAND_FILE"

echo "已创建 Desktop 启动器：$COMMAND_FILE"
echo "双击该文件即可启动 ZAO 分子工作台（首次运行 macOS 可能提示需要在系统设置中允许运行）。"
