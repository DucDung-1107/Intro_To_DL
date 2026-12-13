
import csv
import hashlib
import os
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

# ============================================================
# CONFIG
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("OSCAR_LEGACY_DATA_ROOT", REPO_ROOT / "data" / "raw"))
REPO = REPO_ROOT / "vendor" / "multisurv"
RAW_DIR = ROOT
MANIFEST_DIR = RAW_DIR / "manifests"
DATA_DIR = RAW_DIR / "omics"
CLINICAL_SOURCE = REPO / "data" / "clinical_data.tsv"
CLINICAL_PATH = RAW_DIR / "clinical_data.tsv"

ZIP_PATH = ROOT / "MultiSurv-TCGA-Raw.zip"
FAILED_LOG = ROOT / "failed_downloads.txt"
UNAVAILABLE_LOG = ROOT / "unavailable_downloads.txt"

MANIFESTS = {
    "mRNA": REPO / "data" / "gdc_manifest.2019-08-23.txt",
    "miRNA": REPO / "data" / "gdc_manifest.2019-08-22.txt",
    "CNV": REPO / "data" / "gdc_manifest.2019-09-26.txt",
}

API = "https://api.gdc.cancer.gov/data"
VERSIONS_API = "https://api.gdc.cancer.gov/files/versions"

WORKERS = 24
RETRIES = 4
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB
CONNECT_TIMEOUT = 30
READ_TIMEOUT = 180
REPORT_INTERVAL = 60  # seconds

_local = threading.local()
_lock = threading.Lock()

stats = {
    "verified_files": 0,
    "verified_bytes": 0,
    "wire_bytes": 0,
    "active": {},
}

# ============================================================
# HTTP SESSION
# ============================================================

def get_session():
    if not hasattr(_local, "session"):
        session = requests.Session()

        adapter = HTTPAdapter(
            pool_connections=1,
            pool_maxsize=1,
            max_retries=0,
        )

        session.mount("https://", adapter)
        session.headers.update({
            "Accept": "application/octet-stream",
            "User-Agent": "MultiSurv-TCGA-Raw-Downloader/2.0",
        })

        _local.session = session

    return _local.session


# ============================================================
# MANIFEST / CHECKSUM
# ============================================================

def read_manifest(path):
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"id", "filename", "md5", "size", "state"}

        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"Invalid manifest: {path}\n"
                f"Columns: {reader.fieldnames}"
            )

        rows = []

        for row in reader:
            if not row.get("id") or not row.get("filename"):
                continue

            rows.append({
                "id": row["id"].strip(),
                "filename": row["filename"].strip(),
                "md5": row["md5"].strip().lower(),
                "size": int(row["size"]),
                "state": row["state"].strip().lower(),
            })

        return rows


def md5_file(path):
    digest = hashlib.md5()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            digest.update(chunk)

    return digest.hexdigest()


def stage_clinical_data():
    """Stage the repository's raw TCGA clinical table beside the omics data."""
    if not CLINICAL_SOURCE.is_file():
        raise FileNotFoundError(f"Clinical source not found: {CLINICAL_SOURCE}")

    with CLINICAL_SOURCE.open("r", encoding="utf-8", newline="") as source:
        header = next(csv.reader(source, delimiter="\t"), None)

    if not header or "submitter_id" not in header:
        raise ValueError(f"Invalid clinical TSV: {CLINICAL_SOURCE}")

    if (
        not CLINICAL_PATH.is_file()
        or CLINICAL_PATH.stat().st_size != CLINICAL_SOURCE.stat().st_size
        or md5_file(CLINICAL_PATH) != md5_file(CLINICAL_SOURCE)
    ):
        shutil.copy2(CLINICAL_SOURCE, CLINICAL_PATH)

    print(f"Clinical: {CLINICAL_PATH.name} ({CLINICAL_PATH.stat().st_size:,} bytes)")


def is_valid(path, row):
    return (
        path.is_file()
        and path.stat().st_size == row["size"]
        and md5_file(path) == row["md5"]
    )


def permanently_deleted(row):
    """Return version metadata only when GDC permanently deleted this UUID."""
    try:
        response = get_session().get(
            f"{VERSIONS_API}/{row['id']}",
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )
        response.raise_for_status()
        version = response.json()
        if isinstance(version, list):
            version = version[0] if len(version) == 1 else None
    except (requests.RequestException, ValueError):
        return None

    if version and (
        version.get("state") == "deleted"
        and version.get("latest_state") == "deleted"
        and version.get("latest_id") == row["id"]
    ):
        return version

    return None


# ============================================================
# DOWNLOAD
# ============================================================

def download_one(row, folder):
    folder.mkdir(parents=True, exist_ok=True)

    destination = folder / row["filename"]
    partial = folder / (row["filename"] + ".part")
    key = f"{folder.name}/{row['filename']}"

    # Verify and reuse files from a previous run.
    if is_valid(destination, row):
        with _lock:
            stats["verified_files"] += 1
            stats["verified_bytes"] += row["size"]

        return "SKIP", row["filename"]

    if destination.exists():
        destination.unlink()

    last_error = None

    for attempt in range(1, RETRIES + 1):
        try:
            with _lock:
                stats["active"][key] = 0

            with get_session().get(
                f"{API}/{row['id']}",
                stream=True,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
            ) as response:

                if response.status_code == 403:
                    deleted = permanently_deleted(row)
                    if deleted is not None:
                        return "UNAVAILABLE", (
                            f"{row['filename']} | UUID={row['id']} | "
                            "GDC state=deleted; no replacement version"
                        )

                response.raise_for_status()

                content_type = response.headers.get(
                    "Content-Type", ""
                ).lower()

                if "application/json" in content_type:
                    raise RuntimeError(
                        f"API returned JSON for UUID {row['id']}"
                    )

                received = 0

                with partial.open("wb") as f:
                    for chunk in response.iter_content(
                        chunk_size=CHUNK_SIZE
                    ):
                        if not chunk:
                            continue

                        f.write(chunk)
                        received += len(chunk)

                        # Live byte-level progress for the ETA reporter.
                        with _lock:
                            stats["active"][key] = received
                            stats["wire_bytes"] += len(chunk)

            actual_size = partial.stat().st_size

            if actual_size != row["size"]:
                raise ValueError(
                    f"Size mismatch: expected {row['size']:,}, "
                    f"received {actual_size:,}"
                )

            if md5_file(partial) != row["md5"]:
                raise ValueError("MD5 checksum mismatch")

            os.replace(partial, destination)

            with _lock:
                stats["active"].pop(key, None)
                stats["verified_files"] += 1
                stats["verified_bytes"] += row["size"]

            return "OK", row["filename"]

        except Exception as exc:
            last_error = exc

            try:
                partial.unlink(missing_ok=True)
            except OSError:
                pass

            with _lock:
                stats["active"].pop(key, None)

            if attempt < RETRIES:
                # Backoff prevents immediate repeated requests on API errors.
                time.sleep(min(2 ** attempt, 30))

    return "FAIL", (
        f"{row['filename']} | UUID={row['id']} | {last_error}"
    )


# ============================================================
# PROGRESS / ETA
# ============================================================

def fmt_duration(seconds):
    if seconds is None or seconds < 0:
        return "calculating..."

    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)

    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def fmt_size(num_bytes):
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def print_download_status(total_files, total_bytes, start_time):
    now = time.time()
    elapsed = now - start_time

    with _lock:
        verified_files = stats["verified_files"]
        verified_bytes = stats["verified_bytes"]
        wire_bytes = stats["wire_bytes"]
        active_bytes = sum(stats["active"].values())
        active_files = len(stats["active"])

    # Include currently downloading bytes in the progress estimate.
    progress_bytes = min(
        verified_bytes + active_bytes,
        total_bytes,
    )

    percent = (
        progress_bytes / total_bytes * 100
        if total_bytes else 100.0
    )

    throughput = wire_bytes / elapsed if elapsed > 0 else 0

    remaining_bytes = max(total_bytes - progress_bytes, 0)

    eta = (
        remaining_bytes / throughput
        if throughput > 0 else None
    )

    files_per_min = (
        verified_files / elapsed * 60
        if elapsed > 0 else 0
    )

    print(
        f"\n[{time.strftime('%H:%M:%S')}] "
        f"DOWNLOAD: {percent:.2f}% | "
        f"verified files={verified_files:,}/{total_files:,} | "
        f"active={active_files} | "
        f"data={fmt_size(progress_bytes)}/{fmt_size(total_bytes)}"
    )

    print(
        f"  Speed={throughput / (1024 ** 2):.2f} MiB/s | "
        f"{files_per_min:.1f} verified files/min | "
        f"Elapsed={fmt_duration(elapsed)} | "
        f"ETA={fmt_duration(eta)}"
    )


# ============================================================
# ZIP WITH PROGRESS / ETA
# ============================================================

def create_zip():
    files = []

    for base in (DATA_DIR, MANIFEST_DIR, CLINICAL_PATH):
        if base.is_file():
            files.append(base)
        elif base.exists():
            files.extend(
                path for path in base.rglob("*")
                if path.is_file() and not path.name.endswith(".part")
            )

    total_bytes = sum(path.stat().st_size for path in files)
    done_bytes = 0
    start_time = time.time()
    last_report = start_time

    print(f"\nCreating ZIP: {ZIP_PATH}")
    print(f"Files={len(files):,} | Total={fmt_size(total_bytes)}")

    ZIP_PATH.unlink(missing_ok=True)

    try:
        with zipfile.ZipFile(
            ZIP_PATH,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as archive:

            for index, path in enumerate(files, start=1):
                archive_name = path.relative_to(ROOT).as_posix()

                with path.open("rb") as source:
                    with archive.open(
                        archive_name,
                        mode="w",
                        force_zip64=True,
                    ) as target:

                        while True:
                            chunk = source.read(CHUNK_SIZE)
                            if not chunk:
                                break

                            target.write(chunk)
                            done_bytes += len(chunk)

                            now = time.time()

                            if now - last_report >= REPORT_INTERVAL:
                                elapsed = now - start_time
                                speed = done_bytes / elapsed if elapsed else 0
                                remaining = max(total_bytes - done_bytes, 0)
                                eta = remaining / speed if speed else None
                                percent = (
                                    done_bytes / total_bytes * 100
                                    if total_bytes else 100
                                )

                                print(
                                    f"[{time.strftime('%H:%M:%S')}] "
                                    f"ZIP {percent:.1f}% | "
                                    f"{fmt_size(done_bytes)}/"
                                    f"{fmt_size(total_bytes)} | "
                                    f"Speed={speed / (1024 ** 2):.1f} MiB/s | "
                                    f"Elapsed={fmt_duration(elapsed)} | "
                                    f"ETA={fmt_duration(eta)}"
                                )

                                last_report = now

                if index % 1000 == 0:
                    print(f"ZIP processed {index:,}/{len(files):,} files")

        print(f"\nZIP complete: {ZIP_PATH}")
        print(f"ZIP size: {fmt_size(ZIP_PATH.stat().st_size)}")

    except Exception:
        ZIP_PATH.unlink(missing_ok=True)
        raise


# ============================================================
# MAIN
# ============================================================

def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stage_clinical_data()

    jobs = []
    manifest_rows = {}

    for modality, manifest_path in MANIFESTS.items():
        rows = read_manifest(manifest_path)

        shutil.copy2(
            manifest_path,
            MANIFEST_DIR / manifest_path.name,
        )

        manifest_rows[modality] = rows

        folder = DATA_DIR / modality

        print(f"{modality}: {len(rows):,} files")

        for row in rows:
            if row["state"] != "released":
                print(
                    f"Warning: {row['filename']} "
                    f"has state={row['state']}"
                )

            jobs.append((modality, row, folder))

    total_files = len(jobs)
    total_bytes = sum(row["size"] for _, row, _ in jobs)

    print("\n" + "=" * 75)
    print(f"Total files : {total_files:,}")
    print(f"Total size  : {fmt_size(total_bytes)}")
    print(f"Workers     : {WORKERS}")
    print(f"ETA interval: every {REPORT_INTERVAL} seconds")
    print("=" * 75)

    # Remove stale log before a new run.
    FAILED_LOG.unlink(missing_ok=True)
    UNAVAILABLE_LOG.unlink(missing_ok=True)

    failed = []
    unavailable = []
    start_time = time.time()
    next_report = start_time + REPORT_INTERVAL

    print_download_status(total_files, total_bytes, start_time)

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        pending = {
            executor.submit(download_one, row, folder): (modality, row)
            for modality, row, folder in jobs
        }

        while pending:
            timeout = max(0, next_report - time.time())

            done, _ = wait(
                pending,
                timeout=timeout,
                return_when=FIRST_COMPLETED,
            )

            for future in done:
                modality, row = pending.pop(future)

                try:
                    status, detail = future.result()
                except Exception as exc:
                    status = "FAIL"
                    detail = (
                        f"{modality}/{row['filename']}: {exc}"
                    )

                if status == "FAIL":
                    failed.append(detail)
                    print(f"\n[FAILED] {detail}")
                elif status == "UNAVAILABLE":
                    unavailable.append(detail)
                    print(f"\n[UNAVAILABLE] {detail}")

            now = time.time()

            if now >= next_report:
                print_download_status(
                    total_files,
                    total_bytes,
                    start_time,
                )
                next_report = now + REPORT_INTERVAL

    print_download_status(total_files, total_bytes, start_time)

    if failed:
        FAILED_LOG.write_text(
            "\n".join(failed),
            encoding="utf-8",
        )

        print(f"\nDownload failed for {len(failed):,} files.")
        print(f"Log: {FAILED_LOG}")
        print("Fix the errors and rerun the script.")
        print("Verified files will be skipped.")
        print("ZIP not created because downloads are incomplete.")
        return

    if unavailable:
        UNAVAILABLE_LOG.write_text(
            "\n".join(unavailable) + "\n",
            encoding="utf-8",
        )
        print(
            f"\n{len(unavailable):,} historical manifest file(s) were "
            "permanently deleted by GDC and are excluded from the archive."
        )
        print(f"Log: {UNAVAILABLE_LOG}")

    # Every available file has been validated either after download or on reuse.
    print("\nAll available files passed size and MD5 validation.")

    try:
        create_zip()
    except Exception as exc:
        print(f"\nZIP creation failed: {exc}")
        print("Raw files remain available; rerun to recreate the ZIP.")
        return

    print("\nALL DONE.")


if __name__ == "__main__":
    main()
