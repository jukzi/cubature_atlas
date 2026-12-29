#!/usr/bin/env bash
# The initial checkout is shallow and sparse; only restore content-addressed
# pack/index pairs, never credentials, git config, refs, hooks or worktree files.
set -euo pipefail
shopt -s nullglob
cache=$1
pack_dir=$(git rev-parse --git-path objects/pack)
mkdir -p "$pack_dir"
installed=()
for pack in "$cache"/pack-*.pack; do
    name=${pack##*/}
    [[ $name =~ ^pack-[0-9a-f]{40,64}\.pack$ ]] || continue
    idx=${pack%.pack}.idx
    [[ -f $pack && ! -L $pack && -f $idx && ! -L $idx ]] || continue
    [[ ! -e "$pack_dir/$name" && ! -e "$pack_dir/${name%.pack}.idx" ]] || continue
    cp "$pack" "$pack_dir/$name"
    cp "$idx" "$pack_dir/${name%.pack}.idx"
    installed+=("$pack_dir/$name" "$pack_dir/${name%.pack}.idx")
done
echo "Restored ${#installed[@]} Git pack/index files"
# A corrupt/missing cache is an optimization failure, not a CI failure.
if ! git sparse-checkout disable; then
    echo "::warning::Cached Git pack checkout failed; retrying without restored packs"
    if (( ${#installed[@]} )); then rm -f -- "${installed[@]}"; fi
    git sparse-checkout disable
    git reset --hard HEAD
fi
# Git resolves every worktree path from the requested immutable commit.
git status --porcelain --untracked-files=no
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
    echo "Unexpected tracked changes after checkout" >&2
    exit 1
fi
