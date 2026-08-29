#!/bin/bash
# P1 controlled sweep — 7 configs x 10 scenarios (LID-DS-2019)
# Part of dissertation Ch8 "Adding Parameters" (controlled 7-config ablation sweep)
#
# Run order: p1_2 FIRST (validation anchor, gate), then p1_0, p1_1, p1_3, p1_4, p1_5, p1_6.
# The gate aborts the sweep if p1_2 does not reproduce the canonical result
# (mean_DR 0.876696, mean_CFP 0.0) — in that case do NOT trust any other row.
#
# Usage (from repo root, no venv activation needed):
#   EVAL_TIMEOUT=7200 MAX_CACHE_GB=24 bash autoresearch/p1/run_p1_sweep.sh
#
# Env knobs:
#   EVAL_TIMEOUT  per-config safety timeout in s (default here: 7200; runner default 3600)
#   MAX_CACHE_GB  line-cache budget in GB (default here: 24 — tuned for 36 GB RAM MBP)
#   MAX_WORKERS   scenario workers (default: runner default 15)

set -u

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$REPO/.venv/bin/python"
P1DIR="$REPO/autoresearch/p1"
LOGDIR="$P1DIR/logs"
RESULTS="$REPO/autoresearch/results.tsv"
mkdir -p "$LOGDIR"

export EVAL_TIMEOUT="${EVAL_TIMEOUT:-7200}"
CACHE="${MAX_CACHE_GB:-24}"
WORKERS_ARG=""
[ -n "${MAX_WORKERS:-}" ] && WORKERS_ARG="--max-workers $MAX_WORKERS"

run_one() {  # run_one <name> <configfile> <desc>
    local name="$1" cfg="$2" desc="$3"
    echo ""
    echo "==================================================================="
    echo "=== [$(date '+%F %H:%M:%S')] P1 run: $name — $desc"
    echo "==================================================================="
    # NOTE: $P1DIR must be on PYTHONPATH — macOS uses spawn (not fork) for worker
    # processes, so workers re-import build_fn's module by name (Linux/fork hid this).
    PYTHONPATH="$REPO:$P1DIR" "$PY" "$REPO/autoresearch/autoresearch_runner.py" \
        --config-file "$cfg" \
        --desc "P1-sweep $name: $desc" \
        --max-cache-gb "$CACHE" $WORKERS_ARG \
        > "$LOGDIR/$name.log" 2>&1
    local rc=$?
    echo "--- tail of $LOGDIR/$name.log ---"
    tail -25 "$LOGDIR/$name.log"
    echo "--- exit code: $rc ---"
    return $rc
}

gate_p1_2() {  # abort sweep unless last results.tsv row is the canonical anchor
    "$PY" - "$RESULTS" <<'EOF'
import csv, sys
rows = list(csv.reader(open(sys.argv[1]), delimiter='\t'))
hdr, last = rows[0], rows[-1]
d = dict(zip(hdr, last))
ok = (d['status'] == 'success'
      and abs(float(d['mean_DR']) - 0.876696) < 5e-4
      and float(d['mean_CFP']) == 0.0)
print(f"GATE p1_2: desc={d['description']!r}")
print(f"GATE p1_2: status={d['status']} mean_DR={d['mean_DR']} mean_CFP={d['mean_CFP']}")
print(f"GATE p1_2: {'OK — canonical result reproduced' if ok else 'FAIL — protocol/environment mismatch, STOP'}")
sys.exit(0 if ok else 1)
EOF
}

echo "P1 sweep started $(date '+%F %H:%M:%S') — EVAL_TIMEOUT=$EVAL_TIMEOUT MAX_CACHE_GB=$CACHE"
echo "Repo: $REPO"
echo "Results (append-only): $RESULTS"
echo "Logs: $LOGDIR"

# --- 1) validation anchor FIRST ---
if run_one p1_2 "$P1DIR/p1_2_and_name_ret.py" "canonical best AND(name+ret n=2 w=40, name n=4 w=5)"; then
    if ! gate_p1_2; then
        echo "!! GATE FAILED — aborting sweep. Investigate environment before rerunning."
        exit 2
    fi
else
    echo "!! p1_2 runner failed — aborting sweep."
    exit 3
fi

# --- 2) remaining configs (continue on individual failure, report at end) ---
FAILED=""
for spec in \
    "p1_0|$P1DIR/p1_0_stide5_baseline.py|STIDE name-only baseline n=5 SA w=100 (diss conf 8 replica)" \
    "p1_1|$P1DIR/p1_1_and_name.py|AND ablation reference: branch A name-only n=2 w=40" \
    "p1_3|$P1DIR/p1_3_and_name_ret_mode.py|branch A name+ret+mode n=2 w=40" \
    "p1_4|$P1DIR/p1_4_and_name_ret_uf.py|branch A name+ret+unknownflags n=2 w=40" \
    "p1_5|$P1DIR/p1_5_and_name_flags.py|branch A name+flags n=2 w=40" \
    "p1_6|$P1DIR/p1_6_and_name_fdcontent.py|branch A name+fd-content n=2 w=40" \
; do
    name="${spec%%|*}"; rest="${spec#*|}"
    cfg="${rest%%|*}"; desc="${rest#*|}"
    if ! run_one "$name" "$cfg" "$desc"; then
        echo "!! $name FAILED (continuing with remaining configs)"
        FAILED="$FAILED $name"
    fi
done

echo ""
echo "==================================================================="
echo "=== P1 sweep finished $(date '+%F %H:%M:%S') — new rows:"
echo "==================================================================="
grep "P1-sweep" "$RESULTS" | column -t -s $'\t' | cut -c1-160
[ -n "$FAILED" ] && echo "!! failed configs:$FAILED"
echo "Next: validate per-scenario logs in $LOGDIR, then commit results.tsv + logs."
exit 0
