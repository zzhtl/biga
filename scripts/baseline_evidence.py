"""Verify the compressed source archive, or restore one original under .data/benchmark-evidence/restored."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import zlib


def deflate(data, level, sync):
    codec = zlib.compressobj(level, zlib.DEFLATED, -15)
    stream = codec.compress(data)
    if sync:
        stream += codec.flush(zlib.Z_SYNC_FLUSH)
    return stream + codec.flush()


def verify(folder, restore=None):
    with gzip.open(folder/'originals-manifest.json.gz','rt') as f:
        records = json.load(f)
    if restore is not None and restore not in records:
        raise ValueError('指定来源不在原件清单中')
    seen = set()
    with subprocess.Popen(['zstd','-qdc',str(folder/'originals.tar.zst')], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:
            for entry in tar:
                name = entry.name
                if name in seen or name not in records or not entry.isfile() or '..' in Path(name).parts or Path(name).is_absolute():
                    raise ValueError('归档目录与清单不符')
                seen.add(name)
                body = tar.extractfile(entry).read()
                record = records[name]
                if isinstance(record, str):
                    expected = record
                else:
                    expected, (head, level, sync, tail) = record
                    body = base64.b64decode(head) + deflate(body,level,sync) + base64.b64decode(tail)
                if hashlib.sha256(body).hexdigest() != expected:
                    raise ValueError('原件 SHA-256 不符 '+name)
                if name == restore:
                    target = folder/'restored'/name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(body)
        if proc.wait() or seen != set(records):
            raise ValueError('归档不完整')
    return len(seen)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore',metavar='RELATIVE_PATH')
    args=parser.parse_args()
    count=verify(Path(__file__).resolve().parents[1]/'.data/benchmark-evidence',args.restore)
    print(f'已核对 {count} 份原件的 SHA-256。')
