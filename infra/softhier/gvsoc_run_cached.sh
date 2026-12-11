#!/usr/bin/env bash
# Plain (untraced) GVSoC run with a cached gvsoc_config.json: skips gapy's Python front end when nothing it reads
# has changed.
#
#   cd "$SOFTHIER_HOME"; bash infra/softhier/gvsoc_run_cached.sh <binary> <preload.elf>
#   (after require_sim and sim_lock; run_kernel.sh's measurement run calls it)
#
# Why: gapy (install/bin/gvsoc) spends about 10 s per run building and writing a 24 MB gvsoc_config.json before it
# execs gvsoc_launcher (perf + cProfile, 2026-12-03: JSON import 28 %, json.dumps 23 %, property merge 16 %, ELF
# symbol scan per cluster 12 %). The file was byte-identical for GEMM, GELU and FlatAttention binaries on H1, and
# launching gvsoc_launcher on it directly gave the same output and kernel time in half the wall time (20.3 s ->
# 9.9 s, gemm_50x2048x720).
#
# Cache key (sha256), everything gapy's config depends on in this setup:
#   - the simulator stamp $SOFTHIER_HOME/.shvla_stamp.json (tree = base + patch series, arch file, build options),
#   - the contents of the generator scripts install/generators/**/*.py,
#   - the gapy command line (the preload is always passed as sw_build/shvla_preload.elf, a copy, so the path in the
#     config does not change between runs; gapy reads no preload contents),
#   - the binary's `_start` address (the one value gapy reads from the binary: cluster_unit.find_binary_entry),
#   - the environment variables the generators read: SOFTHIER_IDEAL_HBM, GAPY_CONFIGS, BUILDER_CONFIGS_PATH,
#     SDK_CONFIGS_PATH, PULP_CONFIGS_PATH.
# Hit: gvsoc_launcher --config=<cache>/<key>.json, the same command gapy would exec. Miss: gapy as before, then its
# gvsoc_config.json is stored under the key (only after a successful run). Cache: $SOFTHIER_HOME/.shvla_cfg_cache.
# SHVLA_CFG_CACHE=0 disables the cache (always gapy). Traced runs (--trace...) never come here: trace options
# change the config and select the debug launcher.
set -euo pipefail

BIN=$1; PLD=$2
SH=${SOFTHIER_HOME:?SOFTHIER_HOME not set}
[ "$(pwd -P)" = "$(cd "$SH" && pwd -P)" ] || { echo "gvsoc_run_cached: run from \$SOFTHIER_HOME" >&2; exit 2; }

cp "$PLD" sw_build/shvla_preload.elf
ARGS=(--target=pulp.chips.flex_cluster.flex_cluster --binary "$BIN" run --preload sw_build/shvla_preload.elf)

if [ "${SHVLA_CFG_CACHE:-1}" = 0 ]; then
    exec ./install/bin/gvsoc "${ARGS[@]}"
fi

start=$(python3 - "$BIN" <<'EOF'
import sys
from elftools.elf.elffile import ELFFile
with open(sys.argv[1], 'rb') as f:
    sym = ELFFile(f).get_section_by_name('.symtab').get_symbol_by_name('_start')
print(hex(sym[0]['st_value']) if sym else 'none')
EOF
)
key=$( {
    echo "stamp"; cat .shvla_stamp.json
    echo "generators"; (cd install/generators && find . -name '*.py' -print0 | sort -z | xargs -0 sha256sum)
    echo "args ${ARGS[*]}"
    echo "_start $start"
    for v in SOFTHIER_IDEAL_HBM GAPY_CONFIGS BUILDER_CONFIGS_PATH SDK_CONFIGS_PATH PULP_CONFIGS_PATH; do
        echo "env $v=${!v-<unset>}"
    done
} | sha256sum | cut -c1-16)
CACHE=$SH/.shvla_cfg_cache; CFG=$CACHE/$key.json

# PATH and LD_LIBRARY_PATH as the install/bin/gvsoc wrapper sets them before gapy.
export LD_LIBRARY_PATH="$SH/install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$SH/install/bin:$PATH"

if [ -f "$CFG" ]; then
    echo "shvla: gvsoc config cache hit $key (gapy skipped)"
    exec gvsoc_launcher --config="$CFG"
fi

echo "shvla: gvsoc config cache miss $key (running gapy)"
# gapy runs as a child here (the config is copied afterwards), so a timeout's TERM is forwarded to it.
./install/bin/gvsoc "${ARGS[@]}" < /dev/null & pid=$!
trap 'kill -TERM $pid 2>/dev/null' TERM INT
rc=0; wait $pid || rc=$?
trap - TERM INT
if [ $rc = 0 ] && [ -f gvsoc_config.json ]; then
    mkdir -p "$CACHE"
    cp gvsoc_config.json "$CFG.tmp.$$" && mv "$CFG.tmp.$$" "$CFG"
fi
exit $rc
