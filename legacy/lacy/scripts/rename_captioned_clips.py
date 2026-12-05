"""Rename the all_remaining MP4s after the exporter has stopped.

Run with no options to preview, --apply to start, --resume after an
interruption, or --rollback to restore the original names and checkpoint.
Keep the exporter stopped throughout any apply, resume, or rollback.
"""
import argparse
import fcntl
import json
import os
import re
import stat
import subprocess
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "clips/all_remaining"
CAPTIONS = ROOT / "analysis/captions/caption_manifest.json"
COMPLETED = OUT / "completed.json"
STATE = OUT / ".caption-rename"
BACKUP = STATE / "completed.original.json"
JOURNAL = STATE / "journal.json"


def require_exporter_stopped():
    # Match Python running the exporter by relative or absolute script path.
    processes = subprocess.run(
        ["ps", "-axww", "-o", "pid=", "-o", "command="],
        check=True, capture_output=True, text=True,
    ).stdout
    for line in processes.splitlines():
        parts = line.strip().split(maxsplit=2)
        if len(parts) != 3:
            continue
        pid, executable, arguments = parts
        if ("python" in Path(executable).name.lower()
                and re.search(r"(?:^|[/\s'\"=])export_remaining\.py(?:$|[\s'\"])", arguments)):
            raise RuntimeError(f"Exporter is still running (PID {pid}). Wait for it to stop.")


def canonical(name):
    return unicodedata.normalize("NFKC", name).casefold()


def filename(value):
    if (not isinstance(value, str) or not value.endswith(".mp4")
            or value in {".mp4", "..mp4"} or value.startswith(("rendering_", "."))
            or re.search(r'[<>:"/\\|?*\x00-\x1f\x7f]', value)
            or len(unicodedata.normalize("NFD", value).encode()) > 255):
        raise ValueError(f"Unsafe MP4 filename: {value!r}")
    return value


def identity(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_size <= 10000:
        raise RuntimeError(f"Expected a regular completed MP4 larger than 10000 bytes: {path}")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".caption-write-", delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def new_plan(original):
    completed = json.loads(original)
    if not isinstance(completed, dict):
        raise ValueError("Expected completed.json to contain an object")
    manifest = json.loads(CAPTIONS.read_bytes())
    rows = manifest["clips"]
    wanted = {row["candidate_id"]: filename(row["filename"]) for row in rows}
    if (manifest["schema_version"] != 1 or len(rows) != 406 or len(wanted) != 406
            or len({canonical(name) for name in wanted.values()}) != len(wanted)):
        raise ValueError("Expected 406 unique candidate IDs and 406 unique target filenames")
    missing = [row["rank"] for row in rows if row["candidate_id"] not in completed]
    if missing:
        raise RuntimeError(f"Render checkpoint is missing {len(missing)} eligible clips (first ranks: {missing[:10]}).")
    tracked = [canonical(filename(name)) for name in completed.values()]
    if len(tracked) != len(set(tracked)):
        raise RuntimeError("Multiple checkpoint records point to the same filename.")
    occupied = {canonical(path.name) for path in OUT.iterdir()}
    moves = []
    for key, target in wanted.items():
        old = completed[key]
        fingerprint = identity(OUT / old)
        if fingerprint is None:
            raise RuntimeError(f"Missing source MP4 for {key}: {old}")
        if old == target:
            continue
        if canonical(target) in occupied:
            raise RuntimeError(f"Destination already exists: {target}")
        moves.append({"id": key, "old": old, "new": target, "identity": fingerprint})
    return moves


def updated_checkpoint(original, moves):
    completed = json.loads(original)
    for move in moves:
        if completed[move["id"]] != move["old"]:
            raise RuntimeError(f"Journal source disagrees with backup for {move['id']}")
        completed[move["id"]] = move["new"]
    return json_bytes(completed)


def inspect_move(move):
    old = OUT / filename(move["old"])
    new = OUT / filename(move["new"])
    expected = move["identity"]
    old_id, new_id = identity(old), identity(new)
    if (old_id not in (None, expected) or new_id not in (None, expected)
            or (old_id is None and new_id is None)):
        raise RuntimeError(f"Clip changed, is missing, or has a collision: {old.name} -> {new.name}")
    return old, new, old_id is not None, new_id is not None


def transfer(move, rollback):
    old, new, has_old, has_new = inspect_move(move)
    if rollback:
        old, new, has_old, has_new = new, old, has_new, has_old
    if not has_new:
        # Same-directory hard links fail if a destination exists. If interrupted
        # before unlink, both names still reference the original MP4.
        os.link(old, new, follow_symlinks=False)
    if has_old:
        old.unlink()


def run_transaction(journal, original, rollback):
    moves = journal["moves"]
    updated = updated_checkpoint(original, moves)
    before = COMPLETED.read_bytes()
    if before not in (original, updated):
        raise RuntimeError("completed.json changed outside this transaction.")
    expected_status = "rolling_back" if rollback else "applying"
    for move in moves:
        inspect_move(move)
    require_exporter_stopped()
    journal["status"] = expected_status
    atomic_write(JOURNAL, json_bytes(journal))
    for move in reversed(moves) if rollback else moves:
        require_exporter_stopped()
        transfer(move, rollback)
    require_exporter_stopped()
    if COMPLETED.read_bytes() != before:
        raise RuntimeError("completed.json changed during the transaction.")
    atomic_write(COMPLETED, original if rollback else updated)
    journal["status"] = "rolled_back" if rollback else "applied"
    atomic_write(JOURNAL, json_bytes(journal))
    print(f"{'Restored' if rollback else 'Renamed'} {len(moves)} clips. Checkpoint updated. Backup: {BACKUP}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview without writing (default)")
    mode.add_argument("--apply", action="store_true", help="Start a new rename transaction")
    mode.add_argument("--resume", action="store_true", help="Resume the journal's direction")
    mode.add_argument("--rollback", action="store_true", help="Restore original names and checkpoint")
    args = parser.parse_args()
    require_exporter_stopped()
    if not (args.apply or args.resume or args.rollback):
        if JOURNAL.exists():
            journal = json.loads(JOURNAL.read_bytes())
            print(f"Existing transaction: {journal['status']}. Use --resume or --rollback if needed.")
            return
        moves = new_plan(COMPLETED.read_bytes())
        for move in moves:
            print(f"{move['id']}  {move['old']} -> {move['new']}")
        print(f"Dry run: {len(moves)} renames. No writes.")
        return
    STATE.mkdir(exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_exporter_stopped()
        if args.apply:
            if JOURNAL.exists():
                raise RuntimeError("Transaction already exists. Use --resume or --rollback.")
            original = COMPLETED.read_bytes()
            moves = new_plan(original)
            if not moves:
                print("All eligible MP4s already have their caption filenames.")
                return
            atomic_write(BACKUP, original)
            journal = {"status": "applying", "moves": moves}
            atomic_write(JOURNAL, json_bytes(journal))
            run_transaction(journal, original, rollback=False)
        else:
            journal = json.loads(JOURNAL.read_bytes())
            original = BACKUP.read_bytes()
            status = journal["status"]
            if status not in {"applying", "applied", "rolling_back", "rolled_back"}:
                raise RuntimeError(f"Unknown journal status: {status}")
            if status == "rolled_back" or (args.resume and status == "applied"):
                print(f"Transaction already {status}.")
                return
            run_transaction(journal, original, rollback=args.rollback or status == "rolling_back")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Stopped: {error}") from error
