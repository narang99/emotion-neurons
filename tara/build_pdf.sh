#!/usr/bin/env bash
set -euo pipefail

tara_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$tara_dir/../docs/draft/build_pdf.sh" "${1:-$tara_dir/tara.md}" "${2:-$tara_dir/tara.pdf}"
