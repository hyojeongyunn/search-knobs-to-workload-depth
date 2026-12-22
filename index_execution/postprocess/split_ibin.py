#!/usr/bin/env python3
import os
import sys
import struct
import argparse

def strip_ibin_distances(filepath: str, *, make_backup: bool = True, dry_run: bool = False) -> None:
    file_size = os.path.getsize(filepath)

    with open(filepath, "rb") as f:
        header = f.read(8)
        if len(header) != 8:
            raise ValueError("File too small to contain the 8-byte header.")
        npts, dim = struct.unpack("<ii", header)

    if npts <= 0 or dim <= 0:
        raise ValueError(f"Invalid header values: npts={npts}, dim={dim}")

    header_size = 8
    ids_size = npts * dim * 4
    dists_size = npts * dim * 4

    expected_with_dists = header_size + ids_size + dists_size
    expected_ids_only = header_size + ids_size

    print(f"[info] file: {filepath}")
    print(f"[info] header: npts={npts}, dim={dim}")
    print(f"[info] size: actual={file_size} bytes")
    print(f"[info] expected(with dists)={expected_with_dists} bytes, expected(ids only)={expected_ids_only} bytes")

    if file_size == expected_ids_only:
        print("[ok] The file already has no distances block (ids-only).")
        return

    if file_size != expected_with_dists:
        raise ValueError(
            "File size does not match the expected truthset layout.\n"
            "Possible reasons: different format, corrupted file, or incorrect header values."
        )

    if make_backup:
        backup_path = filepath + ".bak"
        if not os.path.exists(backup_path):
            print(f"[info] Creating backup: {backup_path}")
            if not dry_run:
                with open(filepath, "rb") as src, open(backup_path, "wb") as dst:
                    while True:
                        chunk = src.read(16 * 1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
        else:
            print(f"[warn] Backup already exists: {backup_path} (will not overwrite)")

    print(f"[action] Truncating file to {expected_ids_only} bytes (removing distances block)")
    if dry_run:
        print("[dry_run] Not truncating anything.")
        return

    with open(filepath, "r+b") as f:
        f.truncate(expected_ids_only)

    new_size = os.path.getsize(filepath)
    print(f"[done] new size: {new_size} bytes")

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strip the trailing distance block from a DiskANN truthset (.ibin) file."
    )
    parser.add_argument("path", help="Path to the .ibin file")
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not create a .bak backup file"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be done without modifying the file"
    )

    args = parser.parse_args()

    try:
        strip_ibin_distances(
            args.path,
            make_backup=not args.no_backup,
            dry_run=args.dry_run
        )
        return 0
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())