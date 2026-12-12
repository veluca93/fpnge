#!/bin/bash -e
# Copyright 2021 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https:#www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

prepare_default() {
  ./build.sh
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
  "run_$1" "$2" "$TMPDIR_TEST/fast.png"
  compare -metric pae "$2" "$TMPDIR_TEST/fast.png" null: 2> "$TMPDIR_TEST/pae" && status=0 || status=1
  if [ "$status" -eq 0 ]
  then
    echo -e "\033[0;32m$1 $2\033[;m"
  else
    echo -e "\033[1;31m$1 $2\033[;m: $(cat "$TMPDIR_TEST/pae")"
    FAILURES=$((FAILURES+1))
  fi
  CASES=$((CASES+1))
}


for BUILD in default
do
  "prepare_$BUILD"
  for SETTING in best default approxpred fast superfast stored
  do
    for FILE in testdata/terminal.png $(find jxl_testdata -name '*.png')
    do
      run_testcase "$SETTING" "$FILE"
    done
  done
done


echo "$CASES cases, $FAILURES failures"

if [ "$FAILURES" -gt 0 ]
then
  exit 1
fi
