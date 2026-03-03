#!/bin/bash
# Install profile-commands into Claude Code
# Usage: ./install.sh           (just install commands, no sudo needed)
#        sudo ./install.sh      (install commands + fix GPU profiling permissions)

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REAL_USER="${SUDO_USER:-$USER}"
REAL_HOME=$(eval echo "~$REAL_USER")
COMMANDS_DIR="$REAL_HOME/.claude/commands"

# ── 1. Install skill commands ──────────────────────────────────
mkdir -p "$COMMANDS_DIR"

echo "Installing commands..."
for cmd in "$SCRIPT_DIR"/commands/*.md; do
    name=$(basename "$cmd")
    target="$COMMANDS_DIR/$name"
    rm -f "$target"
    ln -s "$cmd" "$target"
    echo "  LINK /$( basename "$name" .md )"
done

# ── 2. Fix GPU profiling permissions (only if running as root) ─
if [ "$(id -u)" -eq 0 ]; then
    echo ""
    echo "Setting up GPU profiling permissions..."

    # 2a. Linux kernel: perf_event_paranoid
    current=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo "?")
    if [ "$current" -gt 2 ] 2>/dev/null; then
        echo 'kernel.perf_event_paranoid = 2' > /etc/sysctl.d/99-perf.conf
        sysctl -w kernel.perf_event_paranoid=2 > /dev/null
        echo "  FIXED perf_event_paranoid: $current -> 2"
    else
        echo "  OK    perf_event_paranoid = $current"
    fi

    # 2b. NVIDIA driver: allow non-admin profiling (permanent, takes effect after reboot)
    nvidia_param="/proc/driver/nvidia/params"
    if [ -f "$nvidia_param" ]; then
        rmprofiling=$(grep -oP 'RmProfilingAdminOnly: \K[0-9]+' "$nvidia_param" 2>/dev/null || echo "?")
        if [ "$rmprofiling" = "1" ]; then
            echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' > /etc/modprobe.d/ncu-profiling.conf
            echo "  FIXED modprobe config (ncu works without sudo after reboot)"
        else
            echo "  OK    RmProfilingAdminOnly = $rmprofiling"
        fi
    else
        echo "  SKIP  NVIDIA driver params not found (no GPU?)"
    fi

    # 2c. Passwordless sudo for ncu (works immediately, no reboot needed)
    #     Scoped to this user + ncu binary only. After reboot (2b takes effect),
    #     ncu won't need sudo at all, and this entry becomes a no-op.
    NCU_PATH=$(su "$REAL_USER" -c "which ncu" 2>/dev/null || \
               find /usr/local /opt "$REAL_HOME/miniconda3" "$REAL_HOME/anaconda3" \
                    -name "ncu" -type f 2>/dev/null | head -1)
    if [ -n "$NCU_PATH" ]; then
        SUDOERS_FILE="/etc/sudoers.d/ncu-profiling"
        SUDOERS_LINE="$REAL_USER ALL=(root) NOPASSWD: $NCU_PATH *"
        if [ -f "$SUDOERS_FILE" ] && grep -qF "$SUDOERS_LINE" "$SUDOERS_FILE" 2>/dev/null; then
            echo "  OK    sudoers for ncu"
        else
            echo "$SUDOERS_LINE" > "$SUDOERS_FILE"
            chmod 0440 "$SUDOERS_FILE"
            echo "  FIXED sudoers: 'sudo ncu' now works without password"
        fi
    else
        echo "  SKIP  ncu not found"
    fi
else
    echo ""
    echo "Skipping GPU permissions (run with sudo to configure)."
fi

echo ""
echo "Done. Run /roofline in Claude Code to profile CUDA kernels."
