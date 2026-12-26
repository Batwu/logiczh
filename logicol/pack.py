"""Bundle only the required training files. Exclude caches, weights and outputs."""
from pathlib import Path
import hashlib
import zipfile

root = Path(__file__).resolve().parent.parent
package = root/"logicol"
data = root/"data/logicol/hybrid"
files = sorted(p for p in package.iterdir() if p.suffix in {".py",".json",".sh",".txt",".md"})
files += [root/"experiment_zhquest_v3.json", root/"models.lock.json"]
files += [data/name for name in ("train_zh_natural.jsonl","corpus.jsonl","qrels.jsonl","README.md","stats.json")]
archive = root/"dist/logicol-zh-train-v2.zip"
archive.parent.mkdir(exist_ok=True)
checks = []
with zipfile.ZipFile(archive.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in files:
        name = p.relative_to(root).as_posix()
        checks.append(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+name)
        z.write(p,name)
    z.writestr("SHA256SUMS","\n".join(checks)+"\n")
with zipfile.ZipFile(archive.with_suffix(".tmp")) as z:
    if z.testzip() is not None:
        raise ValueError("Corrupt archive")
archive.with_suffix(".tmp").replace(archive)
print(archive, archive.stat().st_size, "bytes")
