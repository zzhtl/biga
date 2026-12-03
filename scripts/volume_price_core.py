"""BigA 正式 Rust 基准的兼容入口。"""
import os
from pathlib import Path
import sys


def main():
    manifest = Path(__file__).resolve().parents[1] / 'baseline' / 'Cargo.toml'
    os.execvp('cargo', ['cargo', 'run', '--locked', '--release', '--quiet',
                        '--manifest-path', str(manifest), '--', *sys.argv[1:]])


if __name__ == '__main__':
    main()
