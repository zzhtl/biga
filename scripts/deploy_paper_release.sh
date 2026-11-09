#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${1:-$project_dir/.tools/release-target/release}"
release_id="$(date -u +%Y%m%dT%H%M%SZ)"
release_dir="$project_dir/.data/releases/$release_id"
for binary in "$build_dir/biga" "$build_dir/biga-scheduler" "$build_dir/examples/paper_admin"; do
    test -x "$binary"
done
mkdir -p "$release_dir" "$project_dir/.data/paper-live/tmp"
install -m 755 "$build_dir/biga" "$release_dir/biga"
install -m 755 "$build_dir/biga-scheduler" "$release_dir/biga-scheduler"
install -m 755 "$build_dir/examples/paper_admin" "$release_dir/paper_admin"
python3 - "$project_dir" "$release_dir" <<'PY'
import datetime, hashlib, json, pathlib, subprocess
import sqlite3
import sys
project, release = map(pathlib.Path, sys.argv[1:])
paths = subprocess.check_output(['git','ls-files','-co','--exclude-standard','-z'],cwd=project).decode().split('\0')
sources = {}
for name in paths:
    path = project/name
    if name and path.is_file() and (name.startswith(('src/','static/','src-tauri/src/','src-tauri/icons/','src-tauri/migrations/','scripts/','deploy/','resources/strategies/','.agents/skills/')) or name in ['src-tauri/Cargo.toml','src-tauri/Cargo.lock','src-tauri/tauri.conf.json','package.json','README.md']):
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest = {'built_from':'working tree','deployed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=project).decode().strip(),
            'dirty':bool(subprocess.check_output(['git','status','--porcelain'],cwd=project)),
            'sha256':{name:hashlib.sha256((release/name).read_bytes()).hexdigest() for name in ['biga','biga-scheduler','paper_admin']},
            'sources_sha256':sources}
(release/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
with sqlite3.connect(project/'src-tauri/db/stock_data.db') as source, sqlite3.connect(release/'before-deploy.db') as destination:
    source.backup(destination)
PY
if test -L "$project_dir/.data/releases/current"; then
    previous_release="$(readlink -f "$project_dir/.data/releases/current")"
    ln -sfn "$previous_release" "$project_dir/.data/releases/previous"
fi
ln -sfn "$release_dir" "$project_dir/.data/releases/current"
systemctl --user enable "$project_dir/deploy/biga-paper.service"
systemctl --user daemon-reload
systemctl --user restart biga-paper.service
systemctl --user is-active biga-paper.service
printf '%s\n' "$release_dir"
