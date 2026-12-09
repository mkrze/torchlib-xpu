#!/usr/bin/env bash
# Copyright (c) 2026 Intel Corporation. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Usage: check-pypi-versions.sh <wheel-dir>
#
# Lists each package in <wheel-dir> with its version, whether that version is
# already on PyPI and whether the package changed under packages/ since the
# last release tag, in the log and in the job summary. Publishing with
# skip-existing uploads only the versions that are not on PyPI yet.
#
# On a release, warns about each package that changed but kept a version that
# is already on PyPI, because it is not published. The step never fails, since
# a release may leave a package out on purpose.

set -euo pipefail
shopt -s nullglob

wheel_dir=$1
summary=${GITHUB_STEP_SUMMARY:-/dev/null}

# On a release HEAD carries the new tag, so compare with the one before it.
if [ "${GITHUB_EVENT_NAME:-}" = release ]; then
  last_tag=$(git describe --tags --abbrev=0 HEAD^ 2>/dev/null || true)
else
  last_tag=$(git describe --tags --abbrev=0 HEAD 2>/dev/null || true)
fi

{
  echo "| Package | Version | On PyPI | Changed since ${last_tag:-last tag} | Action |"
  echo "| --- | --- | --- | --- | --- |"
} >> "$summary"

for name_version in $(for wheel in "$wheel_dir"/*.whl; do basename "$wheel" | cut -d- -f1,2; done | sort -u); do
  project=${name_version%-*}
  project=${project//_/-}
  version=${name_version#*-}
  code=$(curl -s -o /dev/null -w '%{http_code}' "https://pypi.org/pypi/$project/$version/json" || true)
  case $code in
    200) on_pypi=yes; action=skip ;;
    404) on_pypi=no; action=publish ;;
    *) on_pypi="unknown (HTTP $code)"; action=unknown
       echo "::warning::Could not check whether $project $version is on PyPI." ;;
  esac
  changed=-
  if [ -n "$last_tag" ] && [ -d "packages/$project" ]; then
    if git diff --quiet "$last_tag" HEAD -- "packages/$project"; then changed=no; else changed=yes; fi
  fi
  echo "$project $version: on PyPI: $on_pypi, changed since ${last_tag:-last tag}: $changed, action: $action"
  echo "| $project | $version | $on_pypi | $changed | $action |" >> "$summary"
  if [ "${GITHUB_EVENT_NAME:-}" = release ] && [ "$action" = skip ] && [ "$changed" = yes ]; then
    echo "::warning::$project changed since $last_tag, but $version is already on PyPI, so it is not published. Bump packages/$project/version.txt to publish it."
  fi
done
