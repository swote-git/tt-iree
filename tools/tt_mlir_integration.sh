#!/usr/bin/env bash
# Manages the tt-mlir branch that tt-iree builds against.
#
# tt-iree does not wait for upstream reviews. It depends on one commit of
# `tt-iree-integration` in the tt-mlir fork: upstream `main` plus the topic
# branches in TOPICS, merged in that order. Each topic is also the source of
# an upstream PR. When a topic lands upstream, drop it from TOPICS and rebuild.
#
# usage: tools/tt_mlir_integration.sh build   rebuild tt-iree-integration
#        tools/tt_mlir_integration.sh pin     write its HEAD to the pin file
#        tools/tt_mlir_integration.sh check   verify the tt-mlir checkout
#
# TT_MLIR (default ~/dev/tt-mlir) is the tt-mlir checkout. `build` merges in a
# temporary worktree, so the checkout and its build directory are not touched.
# Enable `git config rerere.enabled true` in tt-mlir so conflict resolutions
# are replayed on the next rebuild.
set -euo pipefail

TT_MLIR=${TT_MLIR:-$HOME/dev/tt-mlir}
BASE=${BASE:-main}
BRANCH=tt-iree-integration
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PIN_FILE=$REPO_ROOT/third_party/tt-mlir.version

# Merge order. Later topics may depend on earlier ones.
TOPICS=(
  # Upstream fixes, each a PR against main.
  d2m-fix-batched-transpose-b
  d2m-fix-div-scalar-reciprocal
  d2m-fix-scalar-op-result-slot
  d2m-fp32-dest-from-dst
  d2m-bcast-section-init
  # Features kept in the fork until upstream agrees on them.
  # d2m-epilogue-typecast is stacked on d2m-matmul-epilogue-fusion.
  d2m-epilogue-typecast
  linalg-to-d2m
)

WORKTREE=""

remove_worktree() {
  if [[ -n $WORKTREE ]]; then
    git -C "$TT_MLIR" worktree remove "$WORKTREE" >/dev/null 2>&1 ||
      echo "note: temporary worktree left at $WORKTREE" >&2
  fi
}

cmd_build() {
  if [[ $(git -C "$TT_MLIR" symbolic-ref -q --short HEAD || true) == "$BRANCH" ]]; then
    echo "error: $BRANCH is checked out in $TT_MLIR; switch away first" >&2
    exit 1
  fi
  WORKTREE=$(mktemp -d "${TMPDIR:-/tmp}/tt-mlir-integration.XXXXXX")
  rmdir "$WORKTREE"
  trap remove_worktree EXIT
  local tmp=$WORKTREE
  git -C "$TT_MLIR" worktree add --quiet --detach "$tmp" "$BASE"
  git -C "$tmp" switch --quiet -C "$BRANCH" "$BASE"
  for topic in "${TOPICS[@]}"; do
    if ! git -C "$tmp" merge --quiet --no-ff --no-edit \
         -m "Merge $topic into $BRANCH" "$topic"; then
      if git -C "$tmp" diff --name-only --diff-filter=U | grep -q .; then
        echo "error: conflict merging $topic; resolve it in $tmp" >&2
        WORKTREE=""  # keep it for the resolution
        exit 1
      fi
      git -C "$tmp" commit --quiet --no-edit  # rerere resolved it
    fi
    echo "merged $topic"
  done
  echo "$BRANCH = $(git -C "$tmp" rev-parse --short HEAD) (base $BASE = $(git -C "$TT_MLIR" rev-parse --short "$BASE"))"
}

cmd_pin() {
  local sha
  sha=$(git -C "$TT_MLIR" rev-parse "$BRANCH")
  cat > "$PIN_FILE" <<EOF
# tt-mlir commit tt-iree builds against: branch $BRANCH of the tt-mlir fork.
# Written by tools/tt_mlir_integration.sh pin. Bump it only after lit and the
# device checks pass on that commit.
$sha
EOF
  echo "pinned $sha"
}

cmd_check() {
  local want have dirty
  want=$(grep -v '^#' "$PIN_FILE" | head -1)
  have=$(git -C "$TT_MLIR" rev-parse HEAD)
  dirty=$(git -C "$TT_MLIR" status --porcelain --untracked-files=no)
  if [[ $want != "$have" ]]; then
    echo "tt-mlir mismatch: pinned $want, checkout at $have" >&2
    exit 1
  fi
  if [[ -n $dirty ]]; then
    echo "tt-mlir checkout matches the pin but has local changes:" >&2
    echo "$dirty" >&2
    exit 1
  fi
  echo "tt-mlir at pinned $want, clean"
}

case ${1:-} in
  build) cmd_build ;;
  pin) cmd_pin ;;
  check) cmd_check ;;
  *) sed -n '2,16p' "$0" >&2; exit 2 ;;
esac
