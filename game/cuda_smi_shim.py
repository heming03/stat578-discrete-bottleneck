#!/usr/bin/env python
"""Stand-in for the two nvidia-smi queries of card_guard.py on a machine whose NVML is broken but whose CUDA works (written 2026-12-06).

On 2026-12-05 at 21:32 UTC the compute machine's kernel module (580.178.04) and its user-space NVML library (580.196) stopped matching: `nvidia-smi` fails ('Driver/library version mismatch') and card_guard.py can
no longer list the processes on the card, while the CUDA driver API (torch.cuda) still works.  This file is used only through  CARD_NVSMI=<its path>  in the environment of the queue (card_guard.py reads that
variable); no frozen file changes.  It answers exactly the two queries that card_guard.py makes:

    --query-gpu=index,uuid               ->  '<card>, GPU-SHIM-<card>'     (the card is the one index in CUDA_VISIBLE_DEVICES)
    --query-compute-apps=gpu_uuid,pid    ->  nothing, or the line 'GPU-SHIM-<card>, 999999' (a pid that does not exist, which card_guard.py counts as another user's process) when somebody else seems to be on the card

What it can and cannot see.  Without NVML another user's process cannot be listed, so the signal is the MEMORY IN USE on the card, read through the CUDA driver API (one short context of the shim itself, about 0.27 GiB
for a few seconds).  Every other CUDA context holds at least about 0.25 GiB, so
  - a card on which none of our own processes holds a /dev/nvidia* device counts as occupied when more than IDLE_MIB (default 450) of it is in use;
  - a card on which a job of ours holds such a device counts as shared when more than RUN_MIB (default 6144) is in use (our jobs used up to about 2.5 GiB in earlier runs).
It does not see a small process (less than RUN_MIB minus our own use) that arrives while our job runs, and it learns nothing about another user's process beyond the memory figure.  When the memory cannot be read
(CUDA reports the card busy or unavailable, as for GPU 3 on 2026-12-06) it exits with 3 and card_guard.py then treats the card as not free.
    python cuda_smi_shim.py --measure    # prints the memory in use (MiB), whether a job of ours holds a device and the verdict: the read-only reading for a hand check
Every query that reads the memory appends one line to card_shim.log (UTC, card, MiB in use, whether a job of ours holds a device, verdict): the only record of the card's occupancy while NVML is down.
Test hooks (tests_cuda_smi_shim.py): CARD_PROC and CARD_ROOT (as in card_guard.py), CARD_SHIM_FAKE_USED_MIB, CARD_SHIM_LOG, CARD_SHIM_IDLE_MIB, CARD_SHIM_RUN_MIB.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.realpath(os.environ.get("CARD_ROOT", os.path.dirname(HERE)))
PROC = os.environ.get("CARD_PROC", "/proc")
IDLE_MIB = float(os.environ.get("CARD_SHIM_IDLE_MIB", "450"))
RUN_MIB = float(os.environ.get("CARD_SHIM_RUN_MIB", "6144"))
LOG = os.environ.get("CARD_SHIM_LOG", os.path.join(HERE, "card_shim.log"))
FAKE_PID = "999999"


def card():
    c = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return c if c.isdigit() else None


def ours_hold_a_device():
    """True when a process of this account whose working directory lies inside the project holds a /dev/nvidia* device: a job of ours is on a card.  Called before CUDA is touched, so this process is not counted."""
    me = os.getuid()
    for name in os.listdir(PROC):
        if not name.isdigit():
            continue
        base = os.path.join(PROC, name)
        try:
            if os.stat(base).st_uid != me:
                continue
            cwd = os.path.realpath(os.readlink(os.path.join(base, "cwd")))
        except OSError:
            continue
        if not (cwd == ROOT or cwd.startswith(ROOT + os.sep)):
            continue
        try:
            fds = os.listdir(os.path.join(base, "fd"))
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(os.path.join(base, "fd", fd)).startswith("/dev/nvidia"):
                    return True
            except OSError:
                continue
    return False


def used_mib():
    fake = os.environ.get("CARD_SHIM_FAKE_USED_MIB")
    if fake is not None:
        return float(fake)
    import torch
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2 ** 20


def occupied(used, ours):
    return used > (RUN_MIB if ours else IDLE_MIB)


def log(c, used, ours, occ):
    try:
        with open(LOG, "a") as f:
            f.write("%s card=%s used_MiB=%.0f ours_on_card=%d verdict=%s\n"
                    % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), c, used, int(ours), "occupied" if occ else "free"))
    except OSError:
        pass


def main(argv):
    c = card()
    if c is None:
        print("cuda_smi_shim: CUDA_VISIBLE_DEVICES must be exactly one card index", file=sys.stderr)
        return 2
    text = " ".join(argv)
    if "--measure" in argv:
        ours = ours_hold_a_device()
        try:
            used = used_mib()
        except Exception as e:                       # CUDA cannot be used on this card
            print("card %s: the memory cannot be read: %s" % (c, str(e).splitlines()[0][:200]))
            return 3
        print("card %s: %.0f MiB in use; a job of ours holds a device: %s; verdict: %s"
              % (c, used, "yes" if ours else "no", "occupied" if occupied(used, ours) else "free"))
        return 0
    if "--query-gpu=index,uuid" in text:
        print("%s, GPU-SHIM-%s" % (c, c))
        return 0
    if "--query-compute-apps=gpu_uuid,pid" in text:
        ours = ours_hold_a_device()
        try:
            used = used_mib()
        except Exception as e:
            print("cuda_smi_shim: the memory of card %s cannot be read: %s" % (c, str(e).splitlines()[0][:200]), file=sys.stderr)
            return 3
        occ = occupied(used, ours)
        log(c, used, ours, occ)
        if occ:
            print("GPU-SHIM-%s, %s" % (c, FAKE_PID))
        return 0
    print("cuda_smi_shim: only the two queries of card_guard.py (and --measure) are answered", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
