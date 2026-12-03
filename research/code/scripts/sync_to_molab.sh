#!/bin/bash
# Push the working tree's code (no data/models) to the MoLab CPU box: /work/shrota3/repo
set -e
cd "$(dirname "$0")/.."
tar czf /tmp/shrota_code.tgz shrota shrota3 scripts tests configs plan 2>/dev/null || tar czf /tmp/shrota_code.tgz shrota shrota3 scripts tests
export MOLAB_URL=${MOLAB_URL:-$(cat /tmp/molab_url)}
python3 scripts/molab_exec.py up /tmp/shrota_code.tgz /work/shrota3/code.tgz >/dev/null
python3 scripts/molab_exec.py sh 'mkdir -p /work/shrota3/repo && cd /work/shrota3/repo && tar xzf /work/shrota3/code.tgz && echo synced' --timeout 120
