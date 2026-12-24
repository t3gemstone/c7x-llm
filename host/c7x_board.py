# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
"""Talk to the target board over SSH. Configure with environment variables:
  C7X_HOST (default 192.168.7.2)   C7X_USER (default gemstone)
  C7X_SSH_PASS   optional: password for sshpass (prefer SSH keys instead)
  C7X_SUDO_PASS  optional: sudo password on the board (prefer passwordless sudo for /dev/mem scripts)
  C7X_CORE       optional: C7x core that runs the request, 0 = c71_0 (default), 1 = c71_1 (needs the engine firmware there too)
"""
import os, shlex, subprocess, sys
HOST=os.environ.get('C7X_HOST','192.168.7.2'); USER=os.environ.get('C7X_USER','gemstone')
def _ssh(cmd):
    base=['ssh','-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=10','%s@%s'%(USER,HOST),cmd]
    return (['sshpass','-p',os.environ['C7X_SSH_PASS']]+base) if os.environ.get('C7X_SSH_PASS') else base
def sudo_prefix():
    p=os.environ.get('C7X_SUDO_PASS')
    return "echo %s | sudo -S -p '' "%shlex.quote(p) if p else "sudo -n "
def warn_exit(msg):
    """print a warning (no traceback) and stop"""
    print('WARNING: '+msg.rstrip(), file=sys.stderr); sys.exit(1)
def run_board_script(script, arg):
    """run ~/<script> on the board as root with one JSON/text argument; return the last stdout line"""
    core=os.environ.get('C7X_CORE','')
    if core not in ('','0','1'): warn_exit('C7X_CORE must be 0 (c71_0) or 1 (c71_1), not %r'%core)
    cmd=sudo_prefix()+("env C7X_CORE=%s "%core if core else "")+"python3 ~/%s %s"%(script,shlex.quote(arg))
    try: r=subprocess.run(_ssh(cmd),capture_output=True,text=True)
    except FileNotFoundError as e: warn_exit('cannot run %s: install it, or use the devbox shell'%e.filename)
    out=r.stdout.strip().splitlines()
    if out: return out[-1]
    err=[l for l in r.stderr.strip().splitlines() if l.strip()][-3:]
    hints=[]
    if r.returncode==255 or any('Permission denied' in l or 'Could not resolve' in l or 'timed out' in l or 'No route' in l for l in err):
        hints.append('SSH to %s@%s failed: check the board connection and C7X_HOST / C7X_USER, and set C7X_SSH_PASS if SSH keys are not set up'%(USER,HOST))
    if any('sudo' in l for l in err) or not os.environ.get('C7X_SUDO_PASS'):
        hints.append('~/%s needs root on the board: set C7X_SUDO_PASS (or allow passwordless sudo for the board user)'%script)
    if any('No such file' in l for l in err):
        hints.append('the board tools may be missing: task board:install')
    warn_exit('no answer from ~/%s on the board (%s@%s, exit status %d).\n'%(script,USER,HOST,r.returncode)
              +''.join('  stderr: %s\n'%l for l in err)+''.join('  hint: %s\n'%h for h in hints))
