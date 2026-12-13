"""torchrun substitute for a quick local test (torchrun's rendezvous fails on some Windows builds).
  python scripts/launch_local.py 2 scripts/train_ddp.py <train_ddp args...>
"""
import os, subprocess, sys
n, script, rest = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=os.environ.get("MASTER_PORT", "29511"), WORLD_SIZE=str(n), USE_LIBUV="0")
ps = [subprocess.Popen([sys.executable, script, *rest], env=dict(env, RANK=str(r), LOCAL_RANK=str(r))) for r in range(n)]
sys.exit(max(p.wait() for p in ps))
