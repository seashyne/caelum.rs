#!/usr/bin/env bash
# Assemble the somtum release package from a trained checkpoint export.
#
#   ./package.sh --onnx runs/thai/rec.onnx --dict runs/thai/dict.txt --version 1.0.0
#
# Writes dist/somtum-<version>/ and dist/somtum-<version>.tar.gz.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"

onnx=""
dict=""
version=""
out="$here/dist"

usage() {
    sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "options:"
    echo "  --onnx FILE       exported rec.onnx"
    echo "  --dict FILE       charset, one character per line"
    echo "  --version X.Y.Z   package version"
    echo "  --out DIR         output directory (default: $here/dist)"
    exit "${1:-2}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --onnx) onnx="${2:?}"; shift 2 ;;
        --dict) dict="${2:?}"; shift 2 ;;
        --version) version="${2:?}"; shift 2 ;;
        --out) out="${2:?}"; shift 2 ;;
        -h|--help) usage 0 ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
done

[ -n "$onnx" ] && [ -n "$dict" ] && [ -n "$version" ] || usage
[ -f "$onnx" ] || { echo "no such onnx: $onnx" >&2; exit 1; }
[ -f "$dict" ] || { echo "no such charset: $dict" >&2; exit 1; }
[ -s "$onnx" ] || { echo "onnx is empty: $onnx" >&2; exit 1; }
[ -s "$dict" ] || { echo "charset is empty: $dict" >&2; exit 1; }
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
    echo "version must be major.minor.patch, got: $version" >&2; exit 1;
}
[ -f "$repo/LICENSE" ] || { echo "missing $repo/LICENSE" >&2; exit 1; }

dups="$(sort "$dict" | uniq -d | tr -d '\n')"
if [ -n "$dups" ]; then
    echo "charset has duplicate characters: $dups" >&2
    exit 1
fi

pkg="$out/somtum-$version"
if [ -e "$pkg" ]; then
    echo "$pkg already exists; remove it first" >&2
    exit 1
fi

mkdir -p "$pkg"
cp "$onnx" "$pkg/rec.onnx"
cp "$dict" "$pkg/rec_dict.txt"
cp "$here/config.json" "$here/MODEL_CARD.md" "$here/README.md" "$here/REPORT.md" "$here/NOTICE" "$pkg/"
cp "$repo/LICENSE" "$pkg/LICENSE"

if command -v sha256sum >/dev/null 2>&1; then
    sum="sha256sum"
else
    sum="shasum -a 256"
fi
( cd "$pkg" && $sum rec.onnx rec_dict.txt config.json MODEL_CARD.md README.md REPORT.md NOTICE LICENSE > SHA256SUMS )

tar -C "$out" -czf "$pkg.tar.gz" "somtum-$version"

echo "package: $pkg"
echo "tarball: $pkg.tar.gz"
echo "charset: $(wc -l < "$dict" | tr -d ' ') characters"
