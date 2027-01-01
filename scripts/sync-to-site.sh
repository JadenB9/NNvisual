#!/usr/bin/env bash
# Copy the deployable app into the j4den.com site repo, which serves it at
# j4den.com/nnvisual/. Run from anywhere; commit the site repo afterwards.
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
site="${J4DEN_REPO:-$here/../j4den}"
dest="$site/frontend/public/nnvisual"

if [ ! -d "$site/frontend/public" ]; then
    echo "site repo not found at $site (set J4DEN_REPO to override)" >&2
    exit 1
fi

mkdir -p "$dest"
# the site serves these fonts from /fonts/ already
rsync -a --delete --exclude .DS_Store --exclude /fonts/ "$here/public/" "$dest/"
perl -pi -e 's#"\.\./fonts/#"/fonts/#g' "$dest/css/base.css"
echo "synced public/ -> $dest"
