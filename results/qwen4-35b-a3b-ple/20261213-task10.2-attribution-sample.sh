#!/bin/bash
# Usage: sample.sh SWEEP_PID OUT — every 5 s while the sweep runs: per-file page cache,
# server read_bytes, scope refaults / file / anon.
SP=$1; OUT=$2
M=~/LLM/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=~/LLM/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file
echo "utc pid main_cached_GB engram_cached_GB read_GB refault_GB scope_file_GB scope_anon_GB" > $OUT
while kill -0 $SP 2>/dev/null; do
  p=$(pgrep -x llama-server | head -1)
  mc=$(fincore --bytes --noheadings --output RES $M); ec=$(fincore --bytes --noheadings --output RES $E)
  rb=-; rf=-; fl=-; an=-
  if [ -n "$p" ]; then
    rb=$(awk '/^read_bytes/{print $2}' /proc/$p/io 2>/dev/null)
    cg=/sys/fs/cgroup$(cut -d: -f3 /proc/$p/cgroup 2>/dev/null)
    rf=$(awk '/^workingset_refault_file /{print $2*4096}' $cg/memory.stat 2>/dev/null)
    fl=$(awk '/^file /{print $2}' $cg/memory.stat 2>/dev/null); an=$(awk '/^anon /{print $2}' $cg/memory.stat 2>/dev/null)
  fi
  g() { [ -n "$1" ] && [ "$1" != - ] && awk -v b=$1 'BEGIN{printf "%.2f", b/1e9}' || echo -; }
  echo "$(date -u +%T) ${p:--} $(g $mc) $(g $ec) $(g $rb) $(g $rf) $(g $fl) $(g $an)" >> $OUT
  sleep 5
done
