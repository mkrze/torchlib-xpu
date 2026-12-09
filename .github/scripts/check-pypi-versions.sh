#!/usr/bin/env bash
# Copyright (c) 2026 Intel Corporation. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Usage: check-pypi-versions.sh <wheel-dir>
#
# Lists each package in <wheel-dir> with its version and whether that version
# is already on PyPI, in the log and in the job summary. Publishing with
# skip-existing uploads only the versions that are not on PyPI yet.
#
# On a release, fails if a package whose version is already on PyPI changed
# under packages/ since the previous release tag. Its version was not bumped,
# so the change would not be published.

set -euo pipefail

wheel_dir=$1
summary=${GITHUB_STEP_SUMMARY:-/dev/null}

previous_tag=
if [ "${GITHUB_EVENT_NAME:-}" = release ]; then
  previous_tag=$(git describe --tags --abbrev=0 HEAD^ 2>/dev/null || true)
fi

{
  echo "| Package | Version | On PyPI | Action |"
  echo "| --- | --- | --- | --- |"
} >> "$summary"

status=0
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
  echo "$project $version: on PyPI: $on_pypi, action: $action"
  echo "| $project | $version | $on_pypi | $action |" >> "$summary"
  if [ "$action" = skip ] && [ -n "$previous_tag" ] && [ -d "packages/$project" ] &&
     ! git diff --quiet "$previous_tag" HEAD -- "packages/$project"; then
    echo "::error::$project $version is already on PyPI, but packages/$project changed since $previous_tag. Bump packages/$project/version.txt."
    status=1
  fi
done
exit $status
