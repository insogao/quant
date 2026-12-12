"""Unit test for F29: atomic snapshot-hash-pack in `tools/kaggle/launch.py`."""
from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

from tools.kaggle.launch import snapshot_and_pack_code


def test_snapshot_and_pack_code_is_atomic_and_warns_on_midbuild_change(tmp_path: Path, capsys) -> None:
    """If a file is modified on disk between snapshotting and tar packing, the tarball must
    still contain the exact snapshotted bytes matching `files[r]` / `digest`, AND emit a warning."""
    f1 = tmp_path / "pkg" / "mod_a.py"
    f2 = tmp_path / "pkg" / "mod_b.py"
    f1.parent.mkdir(parents=True, exist_ok=True)
    orig_a = b"def f(): return 1\n"
    orig_b = b"def g(): return 2\n"
    f1.write_bytes(orig_a)
    f2.write_bytes(orig_b)

    out_tar = tmp_path / "code.tar.gz"

    def _mutate_during_build() -> None:
        # Simulate a concurrent edit landing after hashing and before packing
        f1.write_bytes(b"def f(): return 999  # concurrent edit\n")

    files, digest, changed = snapshot_and_pack_code(
        tmp_path,
        ["pkg/mod_a.py", "pkg/mod_b.py"],
        out_tar,
        check_secrets=True,
        on_before_pack=_mutate_during_build,
    )

    assert len(digest) == 16
    assert changed == ["pkg/mod_a.py"]
    captured = capsys.readouterr()
    assert "[WARN] F29" in captured.out and "pkg/mod_a.py" in captured.out

    # Every file inside the tarball MUST match the frozen snapshot hashes, NOT the mutated disk file
    with tarfile.open(out_tar, "r:gz") as tf:
        members = {m.name: tf.extractfile(m).read() for m in tf.getmembers()}
    assert set(members.keys()) == {"pkg/mod_a.py", "pkg/mod_b.py"}
    assert members["pkg/mod_a.py"] == orig_a
    assert members["pkg/mod_b.py"] == orig_b
    for name, content in members.items():
        assert hashlib.sha256(content).hexdigest() == files[name]
    assert not out_tar.with_name(out_tar.name + ".tmp").exists()


def test_snapshot_and_pack_code_clean_no_warning(tmp_path: Path, capsys) -> None:
    f1 = tmp_path / "a.py"
    f1.write_bytes(b"x = 42\n")
    out_tar = tmp_path / "code.tar.gz"
    files, digest, changed = snapshot_and_pack_code(tmp_path, ["a.py"], out_tar, check_secrets=True)
    assert changed == []
    assert "[WARN]" not in capsys.readouterr().out
    assert len(digest) == 16 and len(files) == 1
