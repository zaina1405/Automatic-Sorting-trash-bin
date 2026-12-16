#!/usr/bin/env bash
# Start the sorter automatically when the Pi boots.
#
#   bash deploy/install_service.sh            # install and start
#   bash deploy/install_service.sh --remove   # uninstall
#
# Expects the repo's .venv and best.pt (or best_ncnn_model/) in the repo folder.
# Edit ARGS below to change how the sorter runs.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="best.pt"
[ -d "$REPO/best_ncnn_model" ] && MODEL="best_ncnn_model"
# add --cloud to use the cloud classifier (key in ~/.config/trashbin/openai.env)
ARGS="--model $MODEL --auto --servo --no-feedback --lcd --headless"
UNIT=/etc/systemd/system/trashbin.service

if [ "${1:-}" = "--remove" ]; then
    sudo systemctl disable --now trashbin.service || true
    sudo rm -f "$UNIT"
    sudo systemctl daemon-reload
    echo "removed"
    exit 0
fi

sudo tee "$UNIT" > /dev/null <<UNITFILE
[Unit]
Description=Automatic sorting trash bin
After=multi-user.target

[Service]
User=$USER
WorkingDirectory=$REPO
ExecStart=$REPO/.venv/bin/python vision/sort_demo.py $ARGS
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
UNITFILE

sudo systemctl daemon-reload
sudo systemctl enable --now trashbin.service
echo "installed. Logs: journalctl -u trashbin -f"
