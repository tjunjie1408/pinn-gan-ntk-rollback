#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
remote=https://github.com/realcrane/PINN-GAN.git
revision=081527f087b8228c4d2ebc8d17f5775f5f9911c6
target=upstream/PINN-GAN

mkdir -p upstream
if [[ ! -e upstream/.gitignore ]]; then
    printf '*\n' > upstream/.gitignore
fi

if [[ -e "$target" ]]; then
    if [[ -e "$target/.git" ]] &&
        [[ "$(git -C "$target" rev-parse HEAD)" == "$revision" ]] &&
        [[ -z "$(git -C "$target" status --porcelain --untracked-files=all)" ]]; then
        printf 'Using pinned upstream %s\n' "$revision"
        exit 0
    fi
    printf 'Expected a clean checkout at %s (%s)\n' "$target" "$revision" >&2
    exit 1
fi

scratch="$(mktemp -d "$PWD/upstream/.fetch.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
git -C "$scratch" init --quiet
git -C "$scratch" -c core.autocrlf=false fetch --quiet --depth 1 "$remote" "$revision"
git -C "$scratch" -c core.autocrlf=false checkout --quiet --detach FETCH_HEAD
[[ "$(git -C "$scratch" rev-parse HEAD)" == "$revision" ]]
mv -T -- "$scratch" "$target"
printf 'Fetched pinned upstream %s\n' "$revision"
