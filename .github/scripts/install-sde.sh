#!/usr/bin/env bash
set -euo pipefail

destination=${1:?Specify the Intel SDE installation directory}
url=https://downloadmirror.intel.com/915934/sde-external-10.8.0-2026-03-15-lin.tar.xz
sha256=50b320cd226acef7a491f5b321fc1be3c3c7984f9e27a456e64894b5b0979dd3

archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
curl --fail --location --retry 3 --output "$archive" "$url"
echo "$sha256  $archive" | sha256sum --check
mkdir -p "$destination"
tar --extract --xz --file "$archive" --directory "$destination" --strip-components=1
