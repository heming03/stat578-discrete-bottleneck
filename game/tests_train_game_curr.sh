#!/usr/bin/env bash
# Smoke test of train_game_curr.py on the one visible GPU (two epochs of CIFAR-10, written under runs_test/, outside runs/): the policy switch happens at the stated epoch, args.json records it, a resume after the switch
# builds the second policy at once, and a run without --aug_to is the plain trainer.  About 4 minutes.     bash tests_train_game_curr.sh
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p runs_test
P="--mode discrete --vocab 128 --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed 0 --workers 4 --fast --resume --ckpt_every 1 --eval_every 1"
run () { bash gpu_lock.sh "$1" nice -n 19 python train_game_curr.py $P "${@:2}"; }
OUT=runs_test/cu_smoke; rm -rf "$OUT" "$OUT.log"
run cu_smoke:train --epochs 2 --aug full --aug_to crop --aug_switch 1 --out "$OUT" > "$OUT.log" 2>&1 || { echo "FAILED: the curriculum run"; tail -5 "$OUT.log"; exit 1; }
grep -q "epoch 1: augmentation policy full -> crop" "$OUT.log" && echo "ok: the switch is announced at epoch 1" || { echo "FAILED: no switch message"; exit 1; }
python - "$OUT" <<'PY' || exit 1
import json, sys
a = json.load(open(sys.argv[1] + "/args.json"))
rows = [l.split(",") for l in open(sys.argv[1] + "/metrics.csv")][1:]
assert a["aug"] == "full" and a["aug_to"] == "crop" and a["aug_switch"] == 1, a
assert len(rows) == 2 and rows[0][0] == "0" and rows[1][0] == "1", rows
print("ok: args.json records the curriculum; metrics.csv has the two epochs")
PY
run cu_smoke:resume --epochs 2 --aug full --aug_to crop --aug_switch 1 --out "$OUT" > "$OUT.resume.log" 2>&1 || { echo "FAILED: the resumed run"; tail -5 "$OUT.resume.log"; exit 1; }
grep -q "resumed from epoch 2" "$OUT.resume.log" && echo "ok: a resume after the switch starts from the checkpoint" || { echo "FAILED: no resume message"; exit 1; }
OUT2=runs_test/cu_smoke_plain; rm -rf "$OUT2" "$OUT2.log"
run cu_smoke:plain --epochs 1 --aug crop --out "$OUT2" > "$OUT2.log" 2>&1 || { echo "FAILED: the plain run"; tail -5 "$OUT2.log"; exit 1; }
grep -q "augmentation policy" "$OUT2.log" && { echo "FAILED: a run without --aug_to announced a switch"; exit 1; } || echo "ok: a run without --aug_to has no switch"
python - <<'PY'
import subprocess, sys
r = subprocess.run([sys.executable, "train_game_curr.py", "--aug_to", "crop", "--out", "runs_test/cu_bad", "--epochs", "2"], capture_output=True, text=True)
assert r.returncode != 0 and "go together" in (r.stderr + r.stdout), (r.returncode, r.stderr[-300:])
print("ok: --aug_to without --aug_switch is refused")
PY
echo "all train_game_curr smoke tests passed"
