import os
from typing import Any, Callable, NamedTuple, Protocol

from app.assets.services.gil import yield_gil
from safe_comfyui import is_safe_mode
from safe_comfyui.encrypted_store import encrypted_store


class SafeStat:
    """Stat-compatible record for SCFS/memory-backed files using plaintext size and exact mtime_ns."""

    __slots__ = ("st_size", "st_mtime_ns", "st_ctime_ns", "st_mtime", "st_ctime", "st_dev", "st_ino")

    def __init__(
        self,
        size_bytes: int,
        mtime_ns: int,
        *,
        ctime_ns: int | None = None,
        dev: int = 0,
        ino: int = 0,
    ) -> None:
        self.st_size = int(size_bytes)
        self.st_mtime_ns = int(mtime_ns)
        self.st_ctime_ns = int(mtime_ns if ctime_ns is None else ctime_ns)
        self.st_mtime = self.st_mtime_ns / 1_000_000_000
        self.st_ctime = self.st_ctime_ns / 1_000_000_000
        self.st_dev = int(dev)
        self.st_ino = int(ino)


def safe_stat(path: str, follow_symlinks: bool = True) -> os.stat_result | SafeStat:
    """Return os.stat in normal mode, or plaintext-size + exact-mtime_ns SafeStat in safe mode."""
    if not is_safe_mode():
        return os.stat(path, follow_symlinks=follow_symlinks)
    if encrypted_store.is_in_memory(path):
        size_bytes = encrypted_store.getsize(path)
        mtime_ns = encrypted_store.getmtime_ns(path)
        return SafeStat(size_bytes, mtime_ns)
    st = os.stat(path, follow_symlinks=follow_symlinks)
    size_bytes = encrypted_store.getsize(path)
    return SafeStat(
        size_bytes,
        st.st_mtime_ns,
        ctime_ns=st.st_ctime_ns,
        dev=st.st_dev,
        ino=st.st_ino,
    )

# Longer run window for output rescans: they repeat after prompts, so pausing every
# 2ms would add up to a much slower rescan.
RESCAN_YIELD_RUN = 0.010


class _DirListingCounter(Protocol):
    dirs_listed: int


def get_mtime_ns(stat_result: os.stat_result) -> int:
    """Extract mtime in nanoseconds from a stat result."""
    return getattr(
        stat_result, "st_mtime_ns", int(stat_result.st_mtime * 1_000_000_000)
    )


def get_size_and_mtime_ns(path: str, follow_symlinks: bool = True) -> tuple[int, int]:
    """Get file size in bytes and mtime in nanoseconds."""
    st = safe_stat(path, follow_symlinks=follow_symlinks)
    return st.st_size, get_mtime_ns(st)


def verify_file_unchanged(
    mtime_db: int | None,
    size_db: int | None,
    stat_result: os.stat_result,
) -> bool:
    """Check if a file is unchanged based on mtime and size.

    Returns True if the file's mtime and size match the database values.
    Returns False if mtime_db is None or values don't match.

    size_db=None means don't check size; 0 is a valid recorded size.
    """
    if mtime_db is None:
        return False
    actual_mtime_ns = get_mtime_ns(stat_result)
    if int(mtime_db) != int(actual_mtime_ns):
        return False
    if size_db is not None:
        return int(stat_result.st_size) == int(size_db)
    return True


def is_visible(name: str) -> bool:
    """Return True if a file or directory name is visible (not hidden)."""
    return not name.startswith(".")


def list_files_recursively(
    base_dir: str,
    counter: _DirListingCounter | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[str]:
    """Recursively list all files in a directory, following symlinks.

    ``counter.dirs_listed`` gains one per directory os.walk listed. ``should_stop`` is
    called before each directory; it may block, and True ends the walk early with a
    partial list.
    """
    out: list[str] = []
    base_abs = os.path.abspath(base_dir)
    if is_safe_mode():
        if not encrypted_store.isdir(base_abs):
            return out
        seen_dirs_safe: set[str] = set()
        stack: list[str] = [base_abs]
        while stack:
            if should_stop is not None and should_stop():
                break
            dirpath = stack.pop()
            norm_dir = (
                os.path.normcase(os.path.realpath(dirpath))
                if os.path.isdir(dirpath)
                else os.path.normcase(os.path.abspath(dirpath))
            )
            if norm_dir in seen_dirs_safe:
                continue
            seen_dirs_safe.add(norm_dir)
            if counter is not None:
                counter.dirs_listed += 1
            try:
                entries = encrypted_store.listdir(dirpath)
            except OSError:
                continue
            subdirs_safe: list[str] = []
            for name in entries:
                if not is_visible(name) or name.endswith(".scfs.tmp"):
                    continue
                child = os.path.abspath(os.path.join(dirpath, name))
                if encrypted_store.isdir(child):
                    subdirs_safe.append(child)
                elif encrypted_store.isfile(child):
                    out.append(child)
            stack.extend(reversed(subdirs_safe))
        return out
    if not os.path.isdir(base_abs):
        return out
    # Track seen real directory identities to prevent circular symlink loops
    seen_dirs: set[tuple[int, int]] = set()
    for dirpath, subdirs, filenames in os.walk(
        base_abs, topdown=True, followlinks=True
    ):
        if should_stop is not None and should_stop():
            break
        if counter is not None:
            counter.dirs_listed += 1
        try:
            st = os.stat(dirpath)
            dir_id = (st.st_dev, st.st_ino)
        except OSError:
            subdirs.clear()
            continue
        if dir_id in seen_dirs:
            subdirs.clear()
            continue
        seen_dirs.add(dir_id)
        subdirs[:] = [d for d in subdirs if is_visible(d)]
        for name in filenames:
            if not is_visible(name):
                continue
            out.append(os.path.abspath(os.path.join(dirpath, name)))
    return out


# dir path -> (visible file names, visible subdir names)
DirListings = dict[str, tuple[list[str], list[str]]]


class ListingWalk(NamedTuple):
    files: list[str]
    listings: DirListings
    dirs_listed: int


def _list_visible_entries(dirpath: str) -> tuple[list[str], list[str]]:
    """One directory's visible (file names, subdir names), classified as os.walk does:
    anything whose is_dir() is false or raises is a file. The exception is a symlink
    whose target is gone: it is left out, so a row for it reads as vanished, as it did
    when the rescan stat'ed every row through the link."""
    files: list[str] = []
    subdirs: list[str] = []
    with os.scandir(dirpath) as entries:
        for entry in entries:
            yield_gil(run=RESCAN_YIELD_RUN)
            if not is_visible(entry.name):
                continue
            try:
                is_dir = entry.is_dir()
            except OSError:
                is_dir = False
            if is_dir:
                subdirs.append(entry.name)
            elif not (entry.is_symlink() and not os.path.exists(entry.path)):
                files.append(entry.name)
    return files, subdirs


def walk_listings(base_dir: str) -> ListingWalk:
    """list_files_recursively, also returning every directory listing it read.

    Same traversal as the os.walk version (visit order, symlink following, device/inode
    cycle guard, hidden filtering), except each directory is stat'ed before it is listed.
    ``listings`` holds exactly the directories this walk listed, keyed by normalized
    absolute path, so it doubles as the record of which directories the walk can vouch for.
    """
    files: list[str] = []
    listings: DirListings = {}
    if is_safe_mode():
        seen_dirs_safe: set[str] = set()
        stack = [os.path.abspath(base_dir)]
        while stack:
            yield_gil(run=RESCAN_YIELD_RUN)
            dirpath = stack.pop()
            if not encrypted_store.isdir(dirpath):
                continue
            norm_dir = (
                os.path.normcase(os.path.realpath(dirpath))
                if os.path.isdir(dirpath)
                else os.path.normcase(os.path.abspath(dirpath))
            )
            if norm_dir in seen_dirs_safe:
                continue
            try:
                entries = encrypted_store.listdir(dirpath)
            except OSError:
                continue
            seen_dirs_safe.add(norm_dir)
            names: list[str] = []
            subdirs: list[str] = []
            for entry_name in entries:
                yield_gil(run=RESCAN_YIELD_RUN)
                if not is_visible(entry_name) or entry_name.endswith(".scfs.tmp"):
                    continue
                child = os.path.join(dirpath, entry_name)
                if encrypted_store.isdir(child):
                    subdirs.append(entry_name)
                elif encrypted_store.isfile(child):
                    names.append(entry_name)
            listings[dirpath] = (names, subdirs)
            for name in names:
                yield_gil(run=RESCAN_YIELD_RUN)
                files.append(os.path.abspath(os.path.join(dirpath, name)))
            stack.extend(os.path.join(dirpath, name) for name in reversed(subdirs))
        return ListingWalk(files, listings, len(listings))
    # No isdir() precheck, so each directory costs exactly one stat: a root that is
    # missing or not a directory fails its stat or scandir below and yields nothing.
    seen_dirs: set[tuple[int, int]] = set()
    stack = [os.path.abspath(base_dir)]
    while stack:
        yield_gil(run=RESCAN_YIELD_RUN)
        dirpath = stack.pop()
        try:
            st = os.stat(dirpath)
        except OSError:
            continue
        dir_id = (st.st_dev, st.st_ino)
        if dir_id in seen_dirs:
            continue
        try:
            names, subdirs = _list_visible_entries(dirpath)
        except OSError:
            continue
        seen_dirs.add(dir_id)
        listings[dirpath] = (names, subdirs)
        for name in names:
            yield_gil(run=RESCAN_YIELD_RUN)
            files.append(os.path.abspath(os.path.join(dirpath, name)))
        stack.extend(os.path.join(dirpath, name) for name in reversed(subdirs))
    return ListingWalk(files, listings, len(listings))
