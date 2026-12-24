#!/bin/bash
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
#
# Board access used by the Taskfiles: c7x.sh <command> ...
#   ssh ARGS...          run a command on the board
#   put FILE... [-as NAME]   copy files to the board's home directory (-as: one file under another name)
#   sudo SCRIPT          run SCRIPT as root (sh -c); the script is passed base64-encoded, so quotes inside it are safe
#   trace [N]            last N lines of the C7x (c71_0) trace
#   wait                 wait until the board is reachable again after a reboot
# Configuration: C7X_HOST (192.168.7.2), C7X_USER (gemstone), optional C7X_SSH_PASS / C7X_SUDO_PASS
# (prefer SSH keys and passwordless sudo; the passwords are never written to disk).
set -e
C7X_HOST=${C7X_HOST:-192.168.7.2}; C7X_USER=${C7X_USER:-gemstone}
_ssh() { if [ -n "${C7X_SSH_PASS:-}" ]; then sshpass -p "$C7X_SSH_PASS" ssh -o StrictHostKeyChecking=accept-new "$C7X_USER@$C7X_HOST" "$@"
         else ssh -o StrictHostKeyChecking=accept-new "$C7X_USER@$C7X_HOST" "$@"; fi; }
_scp() { if [ -n "${C7X_SSH_PASS:-}" ]; then sshpass -p "$C7X_SSH_PASS" scp "$@"; else scp "$@"; fi; }
_sudo() {
    local b; b=$(printf %s "$1" | base64 -w0)
    if [ -n "${C7X_SUDO_PASS:-}" ]; then _ssh "printf '%s\\n' $(printf %q "$C7X_SUDO_PASS") | sudo -S -p '' sh -c \"\$(echo $b | base64 -d)\""
    else _ssh "sudo -n sh -c \"\$(echo $b | base64 -d)\""; fi; }

cmd=${1:?usage: c7x.sh ssh|put|sudo|trace|wait ...}; shift
case $cmd in
    ssh)   _ssh "$@" ;;
    put)   if [ "${2:-}" = -as ]; then _scp "$1" "$C7X_USER@$C7X_HOST:~/${3:?name}"; else _scp "$@" "$C7X_USER@$C7X_HOST:~/"; fi ;;
    sudo)  _sudo "${1:?script}" ;;
    trace) _sudo "tr -d '\\000' < /sys/kernel/debug/remoteproc/remoteproc0/trace0 | tail -${1:-8}" ;;
    wait)  sleep 50; for i in $(seq 1 40); do _ssh -o ConnectTimeout=4 uptime 2>/dev/null && break; sleep 5; done; sleep 20 ;;
    *)     echo "unknown command: $cmd"; exit 1 ;;
esac
