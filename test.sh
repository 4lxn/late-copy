#!/bin/sh
# Builds everything and checks the example with and without the library. Needs one NVIDIA GPU.
# Exit status: 0 if every check passes, 1 otherwise.
cd "$(dirname "$0")" || exit 1
make -s all || exit 1
lib=$PWD/lib/libcuda.so
log=$(mktemp) || exit 1
trap 'rm -f "$log"' EXIT
failed=0

# check <expected exit status> <description> <command...>
check() {
  want=$1 what=$2
  shift 2
  "$@" >"$log" 2>&1
  got=$?
  if [ "$got" = "$want" ]; then
    echo "PASS  $what"
  else
    echo "FAIL  $what (exit status $got, expected $want)"
    sed 's/^/      /' "$log"
    failed=1
  fi
}

echo "Without the library"
env -u LATE_COPY_FIX ./stale_read nonblocking >"$log" 2>&1
echo "INFO  no wait: $(tail -n 1 "$log") (depends on timing, any count is possible)"
for mode in wait default blocking; do check 0 "$mode: no stale reads" ./stale_read $mode; done

for how in LD_PRELOAD LD_LIBRARY_PATH; do
  if [ $how = LD_PRELOAD ]; then program=./stale_read setting="LD_PRELOAD=$lib"
  else program=./stale_read_dlopen setting="LD_LIBRARY_PATH=$PWD/lib"; fi
  echo "With the library, through $how"
  check 1 "nonblocking, no wait: stale reads caught" env -u LATE_COPY_FIX "$setting" $program nonblocking
  for mode in wait context event pinned default blocking; do
    check 0 "$mode: correct program not accused" env -u LATE_COPY_FIX "$setting" $program $mode
  done
  check 0 "nonblocking, LATE_COPY_FIX=1: no stale reads" env LATE_COPY_FIX=1 "$setting" $program nonblocking
done

[ $failed = 0 ] && echo "PASS: all checks" || echo "FAIL: see above"
exit $failed
