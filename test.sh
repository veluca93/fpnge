#!/bin/bash -e
# Copyright 2021 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

prepare_default() {
  ./build.sh
}

prepare_dispatch() {
  ./build.sh -march=x86-64 -msse4.1
}

run_default() {
  ./build/fpnge "$@"
}

run_best() {
  ./build/fpnge -5 "$@"
}

run_approxpred() {
  ./build/fpnge -3 "$@"
}

run_fast() {
  ./build/fpnge -2 "$@"
}

run_superfast() {
  ./build/fpnge -1 "$@"
}

run_stored() {
  ./build/fpnge -0 "$@"
}

FAILURES=0
CASES=0

TMPDIR_TEST=$(mktemp -d)
trap 'rm -rf "$TMPDIR_TEST"' EXIT

run_testcase() {
  local setting="$1" file="$2" build="$3" idx="$4"
  local out="$TMPDIR_TEST/${build}_${idx}.png"
  if ! "run_$setting" "$file" "$out"; then
    echo -e "\033[1;31m$build $setting $file\033[;m: encode failed"
    FAILURES=$((FAILURES+1))
    CASES=$((CASES+1))
    return
  fi
  compare -metric pae "$file" "$out" null: 2> "$TMPDIR_TEST/pae" && status=0 || status=1
  if [ "$status" -eq 0 ]; then
    local ref="$TMPDIR_TEST/default_${idx}.png"
    if [ "$build" != "default" ] && [ -f "$ref" ] && ! cmp -s "$ref" "$out"; then
      echo -e "\033[1;31m$build $setting $file\033[;m: output differs from default build"
      FAILURES=$((FAILURES+1))
    else
      echo -e "\033[0;32m$build $setting $file\033[;m"
    fi
  else
    echo -e "\033[1;31m$build $setting $file\033[;m: $(cat "$TMPDIR_TEST/pae")"
    FAILURES=$((FAILURES+1))
  fi
  CASES=$((CASES+1))
}

FILES=(testdata/terminal.png)
while IFS= read -r -d '' f; do
  FILES+=("$f")
done < <(find jxl_testdata -name '*.png' -print0)

for BUILD in default dispatch; do
  "prepare_$BUILD"
  IDX=0
  for SETTING in best default approxpred fast superfast stored; do
    for FILE in "${FILES[@]}"; do
      run_testcase "$SETTING" "$FILE" "$BUILD" "$IDX"
      IDX=$((IDX+1))
    done
  done
done

echo "$CASES cases, $FAILURES failures"

if [ "$FAILURES" -gt 0 ]; then
  exit 1
fi
