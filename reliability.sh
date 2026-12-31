#!/bin/bash
# usage: ./reliability.sh [./build/bf]
# Run from the project root; needs tests/mandelbrot.bf.
set -uo pipefail

BIN=${1:-./build/bf}
M=tests/mandelbrot.bf

if [ ! -x "$BIN" ]; then
  echo "error: compiler binary not found or not executable: $BIN" >&2
  exit 1
fi
if [ ! -f "$M" ]; then
  echo "error: missing $M" >&2
  exit 1
fi

W=$(mktemp -d /tmp/bfrel.XXXXXX)
trap 'rm -rf "$W"' EXIT

pass=0
failn=0
MD5=5024283fa65866ddd347b877798e84d8

md5f() {
  if command -v md5 >/dev/null 2>&1; then
    md5 -q
  else
    md5sum | cut -d' ' -f1
  fi
}

ok()  { pass=$((pass + 1));  printf 'PASS  %s\n' "$1"; }
bad() { failn=$((failn + 1)); printf 'FAIL  %s   (%s)\n' "$1" "$2"; }
eq()  { [ "$2" = "$3" ] && ok "$1" || bad "$1" "got '$2' expected '$3'"; }

echo ',[.,]' > "$W/cat.bf"
echo '++++++++[>++++++++<-]>+.' > "$W/a.bf"
cp "$W/a.bf" "$W/-dash.bf"
echo '+[>+]' > "$W/oob.bf"
echo '+[<+]' > "$W/oob_neg.bf"
echo '[' > "$W/open.bf"
echo ']' > "$W/close.bf"
: > "$W/empty.bf"
echo ',.' > "$W/eof.bf"
# 7 * 100 * 100 = 70000 'A' (> 64 KiB pipe buffer, fits within MAX_PRE_STEPS)
printf '++++++++[>++++++++<-]>+>+++++++[>++++++++++[>++++++++++<-]>[>++++++++++[>++++++++++<-]>[<<<<<.>>>>>-]<<-]<<-]' > "$W/pre70k.bf"

# --- basic behaviour & CLI ---------------------------------------------------------------------
eq "hello"                     "$(BF_CACHE_DIR="$W/c1" "$BIN" "$W/a.bf")" "A"
eq "empty program rc"          "$("$BIN" "$W/empty.bf" >/dev/null 2>&1; echo $?)" 0
eq "stdin pipe"                "$(printf hello | BF_CACHE_DIR="$W/c1" "$BIN" "$W/cat.bf")" hello
printf hello > "$W/in.txt"
eq "stdin file"                "$(BF_CACHE_DIR="$W/c1" "$BIN" "$W/cat.bf" < "$W/in.txt")" hello
eq "stdin empty"               "$(BF_CACHE_DIR="$W/c1" "$BIN" "$W/cat.bf" < /dev/null | wc -c | tr -d ' ')" 0
eq "stdin closed rc"           "$(BF_CACHE_DIR="$W/c1" "$BIN" "$W/eof.bf" <&- >/dev/null 2>&1; echo $?)" 0
eq "oob + (tier) rc"           "$(BF_CACHE_DIR="$W/c1" "$BIN" "$W/oob.bf" >/dev/null 2>&1; echo $?)" 1
eq "oob + message"             "$(BF_CACHE_DIR="$W/c1" "$BIN" "$W/oob.bf" 2>&1 >/dev/null | grep -c 'out of bounds')" 1
eq "oob + (native) rc"         "$(BF_NO_TIER=1 BF_CACHE_DIR="$W/c1b" "$BIN" "$W/oob.bf" >/dev/null 2>&1; echo $?)" 1
eq "oob - (tier) rc"           "$(BF_CACHE_DIR="$W/c1" "$BIN" "$W/oob_neg.bf" >/dev/null 2>&1; echo $?)" 1
eq "oob - (native) rc"         "$(BF_NO_TIER=1 BF_CACHE_DIR="$W/c1b" "$BIN" "$W/oob_neg.bf" >/dev/null 2>&1; echo $?)" 1
eq "unclosed ["                "$("$BIN" "$W/open.bf" >/dev/null 2>&1; echo $?)" 1
eq "stray ]"                   "$("$BIN" "$W/close.bf" >/dev/null 2>&1; echo $?)" 1
eq "missing file rc"           "$("$BIN" "$W/none.bf" >/dev/null 2>&1; echo $?)" 1
eq "directory as source rc"    "$("$BIN" "$W" >/dev/null 2>&1; echo $?)" 1
eq "no args rc"                "$("$BIN" >/dev/null 2>&1; echo $?)" 2
eq "--help rc"                 "$("$BIN" --help >/dev/null 2>&1; echo $?)" 0
eq "unknown flag rc"           "$("$BIN" --bogus "$W/a.bf" >/dev/null 2>&1; echo $?)" 1
eq "mutually exclusive rc"     "$("$BIN" --emit-c --pgo "$W/a.bf" >/dev/null 2>&1; echo $?)" 1
eq "extra positional arg rc"   "$("$BIN" "$W/a.bf" "$W/a.bf" >/dev/null 2>&1; echo $?)" 1
eq "tune rejects input prog"   "$("$BIN" --tune "$W/cat.bf" >/dev/null 2>&1; echo $?)" 1
eq "leading dash with --"      "$(BF_CACHE_DIR="$W/c1" "$BIN" -- "$W/-dash.bf")" "A"
eq "source from stdin (-)"     "$(printf '++++++++[>++++++++<-]>+.' | BF_CACHE_DIR="$W/c1" "$BIN" -)" "A"

mkfifo "$W/src.fifo"
(printf '++++++++[>++++++++<-]>+.' > "$W/src.fifo") &
fifo_out=$(BF_CACHE_DIR="$W/c1" "$BIN" "$W/src.fifo")
wait
eq "source from fifo"          "$fifo_out" "A"

eq "--emit-c has bf_run"       "$("$BIN" --emit-c "$W/a.bf" | grep -c 'void bf_run(')" 1
eq "pre_output >64KiB (tier)"  "$(BF_CACHE_DIR="$W/c7" "$BIN" "$W/pre70k.bf" | wc -c | tr -d ' ')" 70000
eq "pre_output >64KiB (nat.)"  "$(BF_NO_TIER=1 BF_NO_UPGRADE=1 BF_CACHE_DIR="$W/c7b" "$BIN" "$W/pre70k.bf" | wc -c | tr -d ' ')" 70000

# --- mandelbrot in every mode ------------------------------------------------------------------
eq "mandelbrot default cold" "$(BF_CACHE_DIR="$W/c2" BF_NO_UPGRADE=1 "$BIN" "$M" | md5f)" "$MD5"
eq "mandelbrot default warm" "$(BF_CACHE_DIR="$W/c2" BF_NO_UPGRADE=1 "$BIN" "$M" | md5f)" "$MD5"
eq "mandelbrot native only"  "$(BF_CACHE_DIR="$W/c3" BF_NO_TIER=1 BF_NO_UPGRADE=1 "$BIN" "$M" | md5f)" "$MD5"
eq "mandelbrot no-obj"       "$(BF_CACHE_DIR="$W/c4" BF_NO_OBJ=1 BF_NO_TIER=1 "$BIN" "$M" | md5f)" "$MD5"
eq "mandelbrot -O3 direct"   "$(BF_CACHE_DIR="$W/c5" BF_NO_FAST=1 BF_NO_TIER=1 "$BIN" "$M" | md5f)" "$MD5"
eq "mandelbrot --no-cache"   "$(BF_CACHE_DIR="$W/c6" "$BIN" --no-cache "$M" | md5f)" "$MD5"

# --- environment problems ----------------------------------------------------------------------
eq "compiler missing (tier)" "$(BF_CC=/nonexistent BF_CACHE_DIR="$W/d1" "$BIN" "$M" 2>/dev/null | md5f)" "$MD5"
eq "compiler missing (pipe)" "$(printf hello | BF_CC=/nonexistent BF_CACHE_DIR="$W/d2" "$BIN" "$W/cat.bf" 2>/dev/null)" hello
eq "compiler missing (nat.)" "$(BF_CC=/nonexistent BF_NO_TIER=1 BF_CACHE_DIR="$W/d3" "$BIN" "$M" 2>/dev/null | md5f)" "$MD5"
eq "bad cache dir"           "$(BF_CACHE_DIR=/dev/null/x "$BIN" "$M" 2>/dev/null | md5f)" "$MD5"
eq "bad cache dir + pipe"    "$(printf hello | BF_CACHE_DIR=/dev/null/x "$BIN" "$W/cat.bf" 2>/dev/null)" hello

# --- cache corruption: must self-heal and must NOT disable object mode -------------------------
CC="$W/e1"
BF_CACHE_DIR="$CC" BF_NO_TIER=1 BF_NO_UPGRADE=1 "$BIN" "$M" >/dev/null
for f in "$CC"/bf_*.o "$CC"/bf_*.dylib "$CC"/bf_*.so; do
  [ -f "$f" ] || continue
  sz=$(wc -c < "$f")
  cp "$f" "$W/orig"

  : > "$f"
  eq "corrupt: empty file"       "$(BF_CACHE_DIR="$CC" BF_NO_TIER=1 BF_NO_UPGRADE=1 "$BIN" "$M" 2>/dev/null | md5f)" "$MD5"

  case "$f" in
    *.o)
      head -c $((sz / 2)) "$W/orig" > "$f"
      eq "corrupt: truncated half" "$(BF_CACHE_DIR="$CC" BF_NO_TIER=1 BF_NO_UPGRADE=1 "$BIN" "$M" 2>/dev/null | md5f)" "$MD5"
      printf 'BFMO1 99\n' > "$f"
      eq "corrupt: bad BFMO1"      "$(BF_CACHE_DIR="$CC" BF_NO_TIER=1 BF_NO_UPGRADE=1 "$BIN" "$M" 2>/dev/null | md5f)" "$MD5"
      ;;
  esac

  head -c 4096 /dev/urandom > "$f"
  eq "corrupt: random bytes"     "$(BF_CACHE_DIR="$CC" BF_NO_TIER=1 BF_NO_UPGRADE=1 "$BIN" "$M" 2>/dev/null | md5f)" "$MD5"
  eq "corrupt: file rebuilt"     "$([ -s "$f" ] && echo yes || echo no)" yes
done
eq "no obj-unsupported marker"   "$([ -e "$CC/bf_obj_unsupported" ] && echo present || echo absent)" absent

printf hey > "$W/in2.txt"
BF_CACHE_DIR="$W/e2" BF_NO_TIER=1 BF_NO_UPGRADE=1 "$BIN" "$W/cat.bf" < "$W/in2.txt" >/dev/null
for f in "$W/e2"/bf_*.o "$W/e2"/bf_*.dylib "$W/e2"/bf_*.so; do [ -f "$f" ] && : > "$f"; done
eq "corrupt + stdin file restart" "$(BF_CACHE_DIR="$W/e2" BF_NO_TIER=1 BF_NO_UPGRADE=1 "$BIN" "$W/cat.bf" < "$W/in2.txt" 2>/dev/null)" hey

printf XXhey > "$W/in_off.txt"
BF_CACHE_DIR="$W/e3" BF_NO_TIER=1 BF_NO_UPGRADE=1 "$BIN" "$W/cat.bf" < "$W/in2.txt" >/dev/null
for f in "$W/e3"/bf_*.o "$W/e3"/bf_*.dylib "$W/e3"/bf_*.so; do [ -f "$f" ] && : > "$f"; done
off_out=$({ dd bs=2 count=1 >/dev/null 2>&1; BF_CACHE_DIR="$W/e3" BF_NO_TIER=1 BF_NO_UPGRADE=1 "$BIN" "$W/cat.bf" 2>/dev/null; } < "$W/in_off.txt")
eq "corrupt + stdin offset kept" "$off_out" hey

# --- concurrency & background upgrade ----------------------------------------------------------
rm -rf "$W/g1"
for i in 1 2 3 4 5 6; do
  (BF_CACHE_DIR="$W/g1" "$BIN" "$M" | md5f > "$W/g.$i") &
done
wait
eq "6 parallel cold runs"        "$(cat "$W"/g.? | sort -u | tr '\n' ' ')" "$MD5 "
sleep 3
eq "after upgrade, still correct" "$(BF_CACHE_DIR="$W/g1" "$BIN" "$M" | md5f)" "$MD5"
eq "no stale .up markers"        "$(find "$W/g1" -name '*.up' | wc -l | tr -d ' ')" 0

echo
echo "passed: $pass  failed: $failn"
[ "$failn" -eq 0 ]
