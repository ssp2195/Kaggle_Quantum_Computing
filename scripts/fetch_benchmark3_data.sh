#!/usr/bin/env bash
# Fetch only official competition files; never reuse another entry's data.
set -euo pipefail
root="$(realpath -m "$1")"
slug=google-verifiable-quantum-circuit-compilation
paths=(
  verifiers/dfthcsos/FeMoCo76o113e.fcidump
  verifiers/dfthcsos/FeMoCo76o113e.fixed_shifts.npz
  sample_submission/dfthcsos/submission.npz
)
check() {
  echo "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd  $root/${paths[0]}" | sha256sum -c - &&
  echo "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87  $root/${paths[1]}" | sha256sum -c - &&
  python -m zipfile -t "$root/${paths[2]}"
}
if check 2>/dev/null; then exit 0; fi
ok=1
for p in "${paths[@]}"; do
  mkdir -p "$root/$(dirname "$p")"
  encoded=$(python -c 'from urllib.parse import quote; import sys; print(quote(sys.argv[1],safe=""))' "$p")
  if ! curl -fLsS --max-time 180 "https://www.kaggle.com/api/v1/competitions/data/download/$slug/$encoded" -o "$root/$p"; then
    ok=0
    break
  fi
done
if [[ "$ok" == 1 ]] && check; then exit 0; fi
if [[ -z "${KAGGLE_API_TOKEN:-}" && ( -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ) ]]; then
  echo 'Official files unavailable anonymously. Supply accepted-competition Kaggle credentials as repository secrets or place the official files in the indicated directory.' >&2
  exit 1
fi
python -m pip install kaggle==2.2.5 six==1.17.0
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
kaggle competitions download -c "$slug" -p "$tmp" --force
unzip -o "$tmp/$slug.zip" "${paths[@]}" -d "$root"
check
