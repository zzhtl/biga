#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
package_file="$(realpath -- "${1:?用法：bash scripts/install_local_release.sh DEB_PATH}")"
test "$(dpkg-deb -f "$package_file" Package)" = big-a
test "$(dpkg-deb -f "$package_file" Architecture)" = "$(dpkg --print-architecture)"
sudo -n dpkg -i "$package_file"

# 本机菜单入口连接现有数据；桌面与后台共存时只读取定时任务。
mkdir -p "$project_dir/.data/paper-live/tmp"
python3 - "$project_dir" <<'PY'
from pathlib import Path
import subprocess
import sys

project = Path(sys.argv[1])
entries = [Path(name) for name in subprocess.check_output(['dpkg','-L','big-a'],text=True).splitlines() if name.endswith('.desktop')]
if len(entries) != 1:
    raise SystemExit('安装包桌面入口数量不符合预期，未修改用户菜单')
original = entries[0]
lines = original.read_text().splitlines()
lines = [line for line in lines if not line.startswith(('Exec=','Path=','TryExec=','Icon='))]
index = lines.index('[Desktop Entry]') + 1
lines[index:index] = [f'Exec=/usr/bin/env "TMPDIR={project}/.data/paper-live/tmp" /usr/bin/biga',f'Path={project}','TryExec=/usr/bin/biga',f'Icon={project}/src-tauri/icons/biga.svg']
definition = project/'deploy'/original.name
definition.write_text('\n'.join(lines)+'\n')
subprocess.run(['desktop-file-validate',str(definition)],check=True)
destination = Path.home()/'.local/share/applications'/original.name
destination.parent.mkdir(parents=True,exist_ok=True)
if destination.is_file() and not destination.is_symlink():
    backup = project/'.data'/f'{original.name}.before-install'
    if not backup.exists(): backup.write_bytes(destination.read_bytes())
if destination.exists() or destination.is_symlink(): destination.unlink()
destination.symlink_to(definition)
subprocess.run(['update-desktop-database',str(destination.parent)],check=True)
print(f'桌面入口：{destination}')
PY
dpkg-query -W -f='${Package} ${Version} ${Status}\n' big-a
