#!/usr/bin/env bash
#
# download_data.sh — Download and extract the DESPOT dataset from Zenodo.
#
# Zenodo record: https://zenodo.org/records/25289901  (version 1.1.0, 2026-12-16)
# DOI:           10.5281/zenodo.25289901
# All versions:  10.5281/zenodo.19218613 (concept DOI, resolves to the latest)
#
# Run this from the ROOT of the DESPOT GitHub repository. It creates a data/
# subdirectory, downloads the requested archives there, verifies their MD5
# checksums, and extracts them in place.
#
# Usage:
#   ./download_data.sh                # essential only: metadata + potentials (~3.1 GB)
#   ./download_data.sh --all          # all 5 archives (~32.6 GB download)
#   ./download_data.sh --force        # replace data extracted from an older dataset version
#   ./download_data.sh --help
#
set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RECORD_ID="25289901"
RECORD_VERSION="1.1.0"
# Primary: Zenodo's REST API file endpoint (intended for scripted downloads).
# Fallback: the website's download link.
API_BASE="https://zenodo.org/api/records/${RECORD_ID}/files"
RECORD_BASE="https://zenodo.org/records/${RECORD_ID}/files"
USER_AGENT="DESPOT-download_data.sh/${RECORD_VERSION} (+https://github.com/robin-poelmans/DESPOT)"
DATA_DIR="data"

# Marker written inside each extracted directory, holding the MD5 of the archive
# it came from. Lets the script tell current data apart from older versions.
STAMP_NAME=".zenodo_md5"

# Essential archives (downloaded by default).
ESSENTIAL=(metadata potentials)

# Optional archives (only with --all).
OPTIONAL=(casf_2016 crown_train hiqbind_train)

# MD5 checksums from Zenodo record 25289901 (file name -> md5).
declare -A MD5=(
  [metadata.tar.gz]="eda3e309cc599fc2f8efa3562bb01bd2"
  [potentials.tar.gz]="506919f802659363553366f132947e3b"
  [casf_2016.tar.gz]="c618053535bad5af2d59f041fc9adb8a"
  [crown_train.tar.gz]="712e75affa797af1c974cf7147ab070a"
  [hiqbind_train.tar.gz]="597e0f688b54794eb284f08528a701f8"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
usage() {
  cat <<EOF
Usage: ./download_data.sh [--all] [--force]

Download and extract the DESPOT dataset (Zenodo record ${RECORD_ID},
version ${RECORD_VERSION}) into ./data/.

Options:
  (no flag)    Download only the essential archives needed to run DESPOT:
                 metadata.tar.gz (~20 MB) and potentials.tar.gz (~3.1 GB).
  --all        Download all 5 archives, additionally including:
                 casf_2016.tar.gz (~4.1 GB), crown_train.tar.gz (~20.3 GB),
                 hiqbind_train.tar.gz (~5.1 GB). ~32.6 GB total download.
  --force      Replace directories in ./data/ that were extracted from an
               older dataset version (or whose origin can't be verified).
               Without this flag such directories are left alone and reported.
  -h, --help   Show this help message and exit.

Interrupted downloads are resumed on the next run.
Run from the root of the DESPOT repository.
EOF
}

log() { printf '[despot] %s\n' "$*"; }
err() { printf '[despot] ERROR: %s\n' "$*" >&2; }
warn() { printf '[despot] WARNING: %s\n' "$*" >&2; }

# Pick an available downloader.
if command -v curl >/dev/null 2>&1; then
  DOWNLOADER="curl"
elif command -v wget >/dev/null 2>&1; then
  DOWNLOADER="wget"
else
  err "Neither curl nor wget is installed. Please install one and retry."
  exit 1
fi

# Pick an available md5 tool.
HAVE_MD5=1
if command -v md5sum >/dev/null 2>&1; then
  md5_of() { md5sum "$1" | awk '{print $1}'; }
elif command -v md5 >/dev/null 2>&1; then
  md5_of() { md5 -q "$1"; }            # macOS / BSD
else
  HAVE_MD5=0
  md5_of() { echo ""; }
  warn "No md5sum/md5 tool found; checksum verification will be skipped."
fi

# Fetch one URL into a file, resuming if it already holds a partial download.
fetch_url() {
  local url="$1" part="$2"
  if [[ "$DOWNLOADER" == "curl" ]]; then
    # -L follow redirects, -C - resume partial downloads, --fail on HTTP errors.
    curl -L -C - --fail --retry 3 --retry-delay 5 -A "$USER_AGENT" -o "$part" "$url"
  else
    # -c continue partial downloads.
    wget -c --tries=3 -U "$USER_AGENT" -O "$part" "$url"
  fi
}

# Download an archive to "<out>.part" (trying each URL in turn), then rename.
download() {
  local archive="$1" out="$2"
  local part="${out}.part"
  local urls=(
    "${API_BASE}/${archive}/content"
    "${RECORD_BASE}/${archive}?download=1"
  )
  local url
  for url in "${urls[@]}"; do
    if fetch_url "$url" "$part"; then
      mv -f "$part" "$out"
      return 0
    fi
    warn "Download from ${url} failed."
  done

  # Drop an empty leftover so it isn't mistaken for a partial download.
  [[ -f "$part" && ! -s "$part" ]] && rm -f -- "$part"
  err "Could not download ${archive} from Zenodo."
  err "To see what Zenodo returns, run:"
  err "  curl -sSL -A \"${USER_AGENT}\" \"${urls[0]}\" -r 0-511 | head -c 512; echo"
  err "A 403 or 429 can mean Zenodo is rate-limiting or blocking this machine's"
  err "IP address; waiting a while or running from another network usually helps."
  exit 1
}

# Prints "ok" if the checksum matches (or can't be checked), "bad" otherwise.
checksum_status() {
  local path="$1" expected="$2"
  if [[ "$HAVE_MD5" -eq 0 || -z "$expected" ]]; then
    echo "ok"
  elif [[ "$(md5_of "$path")" == "$expected" ]]; then
    echo "ok"
  else
    echo "bad"
  fi
}

STALE=()   # directories left in place because they look out of date

# Download (with resume), verify md5, and extract a single archive.
fetch_and_extract() {
  local name="$1"
  local archive="${name}.tar.gz"
  local path="${DATA_DIR}/${archive}"
  local target="${DATA_DIR}/${name}"
  local stamp="${target}/${STAMP_NAME}"
  local expected="${MD5[$archive]:-}"

  # Already extracted? Only skip if it came from this version's archive.
  if [[ -d "$target" ]]; then
    if [[ -f "$stamp" && "$(cat "$stamp")" == "$expected" ]]; then
      log "${name}/ is up to date (v${RECORD_VERSION}) — skipping."
      return 0
    fi
    if [[ "$FORCE" -eq 1 ]]; then
      log "${name}/ is from an older or unknown dataset version — removing it (--force)."
      rm -rf -- "$target"
    else
      warn "${name}/ exists but was not extracted from the v${RECORD_VERSION} archive — leaving it alone."
      STALE+=("$name")
      return 0
    fi
  fi

  # A complete archive from an earlier run: reuse it if it verifies.
  if [[ -f "$path" ]]; then
    if [[ "$(checksum_status "$path" "$expected")" == "ok" ]]; then
      log "${archive} already downloaded — skipping download."
    else
      log "${archive} present but checksum doesn't match v${RECORD_VERSION} — re-downloading."
      rm -f -- "$path"
    fi
  fi

  if [[ ! -f "$path" ]]; then
    if [[ -f "${path}.part" ]]; then
      log "Resuming download of ${archive} ..."
    else
      log "Downloading ${archive} ..."
    fi
    download "$archive" "$path"
  fi

  # Verify checksum.
  if [[ "$HAVE_MD5" -eq 1 && -n "$expected" ]]; then
    log "Verifying ${archive} checksum ..."
    local actual
    actual="$(md5_of "$path")"
    if [[ "$actual" != "$expected" ]]; then
      err "Checksum mismatch for ${archive}!"
      err "  expected: ${expected}"
      err "  actual:   ${actual}"
      rm -f -- "$path"
      err "Deleted the corrupt archive; run the script again to retry."
      exit 1
    fi
    log "Checksum OK for ${archive}."
  fi

  log "Extracting ${archive} into ${DATA_DIR}/ ..."
  tar -xzf "$path" -C "$DATA_DIR"

  if [[ ! -d "$target" ]]; then
    err "Extracting ${archive} did not create ${target}/ — archive layout may have changed."
    exit 1
  fi
  printf '%s\n' "$expected" > "$stamp"

  log "Done with ${name}."
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
MODE="essential"
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --all)        MODE="all" ;;
    --force)      FORCE=1 ;;
    -h|--help)    usage; exit 0 ;;
    *)            err "Unknown option: $arg"; echo; usage; exit 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
# Sanity check: refuse to run outside the repo root.
if [[ ! -e "environment.yml" && ! -e "pyproject.toml" && ! -e "setup.py" ]]; then
  err "This doesn't look like the DESPOT repo root (no environment.yml/pyproject.toml/setup.py)."
  err "Run the script from the root of the cloned repository."
  exit 1
fi

mkdir -p "$DATA_DIR"

log "Zenodo record ${RECORD_ID} (DESPOT dataset v${RECORD_VERSION})."
TARGETS=("${ESSENTIAL[@]}")
if [[ "$MODE" == "all" ]]; then
  TARGETS+=("${OPTIONAL[@]}")
  log "Mode: ALL — downloading all 5 archives (~32.6 GB)."
else
  log "Mode: ESSENTIAL — downloading metadata + potentials only (~3.1 GB)."
  log "(Use --all to also fetch casf_2016, crown_train, and hiqbind_train.)"
fi

for name in "${TARGETS[@]}"; do
  fetch_and_extract "$name"
done

if [[ ${#STALE[@]} -gt 0 ]]; then
  warn "These directories in ${DATA_DIR}/ were NOT updated to v${RECORD_VERSION}: ${STALE[*]}"
  warn "They were probably extracted from an older dataset version."
  warn "Re-run with --force to replace them (add --all if they are optional archives)."
  exit 2
fi

log "All requested archives downloaded and extracted into ${DATA_DIR}/."
