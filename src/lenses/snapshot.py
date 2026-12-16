"""A frozen view of the project under review, cut into scopes.

A scope is a set of line ranges small enough for one expert to read in full.
Every expert of a run sees the same snapshot, so findings are comparable.
"""

import fnmatch
import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass, field

SKIPPED_DIRECTORIES = {"node_modules", "__pycache__", "build", "dist", "target", "venv", "runs"}
RUN_MARK = "run.json"  # written by `lenses review` at the top of every run directory
STATE_DIRECTORY = ".lenses"  # written by this tool into the project; never part of it
MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_BYTES = 50_000_000
WHOLE_PROJECT = "all"


@dataclass(frozen=True)
class Part:
    path: str
    line_start: int  # 1-based, inclusive
    line_end: int


@dataclass
class Scope:
    id: str
    title: str
    parts: list = field(default_factory=list)


@dataclass
class Snapshot:
    root: str
    files: dict  # path -> list of lines
    skipped: list  # (path, reason)
    scopes: list = field(default_factory=list)
    unlisted: list = field(default_factory=list)  # in the copy, but with lines too long for a listing
    digest: str = ""

    @classmethod
    def from_directory(cls, root: str, scope_chars: int = 40_000, exclude=(),
                       max_total_bytes: int = MAX_TOTAL_BYTES) -> "Snapshot":
        """`exclude`: shell patterns of paths to leave out, for example "bench/planted/*".

        Symbolic links are not followed, so nothing outside `root` is read.
        Whatever is left out is listed in `skipped`, never dropped silently.
        """
        root = os.path.abspath(root)
        files, skipped, total = {}, [], 0
        paths = _list_paths(root)
        # Directories of earlier reviews kept inside the project hold copies
        # of it and model output about it; they are not part of the project.
        runs = tuple(path[:-len(RUN_MARK)] for path in paths if path.endswith("/" + RUN_MARK))
        for path in paths:
            if path == STATE_DIRECTORY or path.startswith(STATE_DIRECTORY + "/"):
                continue
            if path.startswith(runs) and runs:
                continue
            if any(fnmatch.fnmatch(path, pattern) for pattern in exclude):
                continue
            full = os.path.join(root, path)
            if os.path.islink(full):
                skipped.append((path, "symbolic link"))
                continue
            try:
                size = os.path.getsize(full)
                if size > MAX_FILE_BYTES:
                    skipped.append((path, "larger than %d bytes" % MAX_FILE_BYTES))
                    continue
                if total + size > max_total_bytes:
                    skipped.append((path, "over the total limit of %d bytes" % max_total_bytes))
                    continue
                with open(full, "rb") as handle:
                    raw = handle.read()
            except OSError as error:
                skipped.append((path, "unreadable: %s" % error))
                continue
            if b"\0" in raw[:8192]:
                skipped.append((path, "binary"))
                continue
            try:
                files[path] = split_lines(raw.decode("utf-8"))
                total += size
            except UnicodeDecodeError:
                skipped.append((path, "not UTF-8"))
        return cls.from_files(files, root=root, skipped=skipped, scope_chars=scope_chars)

    @classmethod
    def from_files(cls, files: dict, root: str = "", skipped=None, scope_chars: int = 40_000):
        snapshot = cls(root=root, files=dict(sorted(files.items())), skipped=skipped or [])
        snapshot.scopes, snapshot.unlisted = _cut_scopes(snapshot.files, scope_chars)
        hasher = hashlib.sha256()
        for path, lines in snapshot.files.items():
            hasher.update(path.encode() + b"\0" + "\n".join(lines).encode() + b"\0")
        snapshot.digest = hasher.hexdigest()[:16]
        return snapshot

    def materialise(self, directory: str) -> str:
        """Write exactly the snapshot's files under `directory` and return
        it. Experts run there, so their file tools see what the listings
        show: no excluded or ignored files, no links, no later edits.
        Whatever else is in `directory` from an earlier state of the project
        is removed, so a file since deleted or excluded cannot be read."""
        os.makedirs(directory, exist_ok=True)
        wanted = {os.path.normpath(os.path.join(directory, *path.split("/"))) for path in self.files}
        for folder, names, file_names in os.walk(directory, topdown=False):
            for name in file_names:
                full = os.path.join(folder, name)
                if os.path.normpath(full) not in wanted:
                    os.remove(full)
            for name in names:
                full = os.path.join(folder, name)
                if os.path.islink(full):
                    os.remove(full)
                elif not os.listdir(full):
                    os.rmdir(full)
        for path, lines in self.files.items():
            target = os.path.join(directory, *path.split("/"))
            if os.path.islink(target) or os.path.isdir(target):  # left by an earlier state
                os.remove(target) if os.path.islink(target) else shutil.rmtree(target)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("\n".join(lines) + ("\n" if lines else ""))
        return directory

    def scope(self, scope_id: str) -> Scope:
        return next(s for s in self.scopes if s.id == scope_id)

    def brief(self, max_entries: int = 400, readme_lines: int = 120) -> str:
        """Orientation shared by all experts: file list and the README head."""
        out = ["Files (path, lines):"]
        paths = list(self.files)
        for path in paths[:max_entries]:
            out.append("  %s  %d" % (path, len(self.files[path])))
        if len(paths) > max_entries:
            out.append("  ... and %d more files not listed" % (len(paths) - max_entries))
        if self.skipped:
            out.append("Not readable as text (%d): %s" % (
                len(self.skipped), ", ".join(p for p, _ in self.skipped[:20])))
        if self.unlisted:
            out.append("In no listing, because a line is too long; read parts of them with the file tools "
                       "if you need to (%d): %s" % (len(self.unlisted), ", ".join(self.unlisted[:20])))
        readme = next((p for p in paths if p.lower().startswith("readme") and "/" not in p), None)
        if readme:
            lines = self.files[readme]
            out.append("\nStart of %s:" % readme)
            out.extend(lines[:readme_lines])
            if len(lines) > readme_lines:
                out.append("... (%d more lines)" % (len(lines) - readme_lines))
        return "\n".join(out)

    def listing(self, scope: Scope) -> str:
        """The scope's text with line numbers, as the expert reads it."""
        if not scope.parts:
            return "(No listing: this scope is the whole project. Use the file tools to read what you need.)"
        out = []
        for part in scope.parts:
            lines = self.files[part.path]
            out.append("=== %s, lines %d-%d of %d ===" % (
                part.path, part.line_start, part.line_end, len(lines)))
            for number in range(part.line_start, part.line_end + 1):
                out.append("%5d  %s" % (number, lines[number - 1]))
        return "\n".join(out)


def split_lines(text: str) -> list:
    """Lines as editors and compilers count them: split at LF (after CRLF),
    not at form feeds or Unicode separators as str.splitlines does."""
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _list_paths(root: str) -> list:
    if os.path.exists(os.path.join(root, ".git")):
        try:
            done = subprocess.run(
                ["git", "ls-files", "-z", "-co", "--exclude-standard"],
                cwd=root, capture_output=True, text=True, encoding="utf-8", check=True)
            paths = []
            for path in done.stdout.split("\0"):
                if not path:
                    continue
                full = os.path.join(root, path)
                if os.path.islink(full) or os.path.isfile(full):
                    paths.append(path)
            return sorted(paths)
        except (OSError, subprocess.CalledProcessError, UnicodeError):
            pass  # fall back to walking the tree
    paths = []
    for directory, names, file_names in os.walk(root):
        names[:] = sorted(n for n in names if not n.startswith(".") and n not in SKIPPED_DIRECTORIES)
        for name in sorted(file_names):
            if not name.startswith("."):
                paths.append(os.path.relpath(os.path.join(directory, name), root).replace(os.sep, "/"))
    return paths


def _cut_scopes(files: dict, budget: int) -> tuple:
    """Pack files in path order into scopes of about `budget` characters,
    preferring to break between top-level directories; split oversized files
    into line ranges. Returns (scopes, paths left out of every listing).

    A scope is cut between lines only, so a file with a line longer than
    half the budget (minified code, data on one line) would make a scope
    many times the budget, past what a model can read. Such files get no
    listing; they stay in the copy the experts can read from."""
    groups, current, used = [], [], 0
    unlisted = [path for path, lines in files.items() if lines and max(map(len, lines)) > budget // 2]
    files = {path: lines for path, lines in files.items() if path not in set(unlisted)}

    def close():
        nonlocal current, used
        if current:
            groups.append(current)
        current, used = [], 0

    previous_top = None
    for path, lines in files.items():
        if not lines:
            continue
        top = path.split("/")[0] if "/" in path else ""
        if current and top != previous_top and used >= budget // 4:
            close()
        previous_top = top
        start, size = 1, 0
        for number, line in enumerate(lines, 1):
            size += len(line) + 1
            if used + size > budget and (current or number > start):
                if number > start:
                    current.append(Part(path, start, number - 1))
                close()
                start, size = number, len(line) + 1
        current.append(Part(path, start, len(lines)))
        used += size
    close()

    scopes = []
    for index, parts in enumerate(groups):
        names = sorted({p.path for p in parts})
        title = names[0] if len(names) == 1 else "%s ... %s (%d files)" % (names[0], names[-1], len(names))
        scopes.append(Scope("k%03d" % index, title, parts))
    scopes.append(Scope(WHOLE_PROJECT, "the whole project, across files", []))
    return scopes, unlisted
