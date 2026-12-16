#!/usr/bin/env python3
"""Collect release notices without copying source code, media, or local paths.

Python 3.11+; run from any directory:
    python scripts/collect-notices.py
    python scripts/collect-notices.py --offline
    python scripts/collect-notices.py --self-test

The active, locked Windows normal/build Cargo dependency tree is authoritative.
Cached crate notices are preferred. Missing crate license texts are fetched only
from the repository and exact Git commit recorded in .cargo_vcs_info.json.
No mutable branch, guessed copyright, or download of model/runtime binaries is
used. A CC0-only crate with no supplied license file retains its declaration
alongside the versioned CC0 legal text, explicitly identified as such.
--offline refuses missing cached notices.

This is notice collection, not a legal compatibility or vulnerability audit.
Separate model, ONNX Runtime/DirectML, FFmpeg, and project notices must also ship.
"""

from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tomllib
from urllib.error import HTTPError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
TARGET = "x86_64-pc-windows-msvc"
LEGAL_NAME = re.compile(r"^(?:licen[cs]e|copying|notice|copyright|authors)(?:[._-]|$)", re.I)
LEGAL_DIRECTORY = re.compile(r"^(?:licen[cs]es?|notices?)$", re.I)
FONT_NOTICES = (
    "fonts/Hack-Regular.txt",
    "fonts/UFL.txt",
    "fonts/OFL.txt",
    "fonts/emoji-icon-font-mit-license.txt",
)
MAX_DOCUMENT_BYTES = 3 * 1024 * 1024
CC0_TEXT = "https://raw.githubusercontent.com/spdx/license-list-data/d46e94e2c78ceede1cfc63cfa0396472d2798d4c/text/CC0-1.0.txt"


def run(*args: str) -> str:
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        # Commands can contain local paths in diagnostic output; do not include
        # those diagnostics in the distributable notice file.
        raise RuntimeError(f"{args[0]} failed; inspect it separately (exit {result.returncode})")
    return result.stdout.strip()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def legal_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    if PurePosixPath(path).suffix.lower() in {
        ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".ttf", ".otf",
        ".woff", ".woff2", ".eot", ".pdf", ".exe", ".dll", ".zip", ".crate", ".rs",
    }:
        return False
    return bool(parts) and (
        bool(LEGAL_NAME.match(parts[-1]))
        or any(LEGAL_DIRECTORY.match(part) for part in parts[:-1])
    )


def license_text_path(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    return name.startswith(("license", "licence", "copying")) or any(
        re.fullmatch(r"licen[cs]es?", part, re.I) for part in PurePosixPath(path).parts[:-1]
    )


class PlainHTML(HTMLParser):
    """Retain the textual legal content and link targets; omit HTML styling."""

    BLOCKS = {"p", "div", "li", "ul", "ol", "pre", "h1", "h2", "h3", "h4", "br", "tr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.chunks: list[str] = []
        self.links: set[str] = set()
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"style", "script"}:
            self.hidden += 1
        if not self.hidden and tag in self.BLOCKS:
            self.chunks.append("\n")
        if tag == "a":
            href = dict(attrs).get("href")
            if href and not href.startswith("#"):
                self.links.add(href)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"style", "script"}:
            self.hidden = max(0, self.hidden - 1)
        if not self.hidden and tag in self.BLOCKS:
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.chunks.append(data)

    def text(self) -> str:
        value = "\n".join(line.rstrip() for line in "".join(self.chunks).splitlines())
        return re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", value).strip()


def decode_document(data: bytes, label: str) -> str:
    if len(data) > MAX_DOCUMENT_BYTES or b"\x00" in data:
        raise RuntimeError(f"Not a bounded text notice: {label}")
    text = data.decode("utf-8-sig", errors="strict").replace("\r\n", "\n").replace("\r", "\n")
    if label.lower().endswith((".html", ".htm")):
        parser = PlainHTML()
        parser.feed(text)
        text = parser.text()
        if parser.links:
            text += "\n\nReferenced links:\n" + "\n".join(sorted(parser.links))
    if not text.strip():
        raise RuntimeError(f"Empty legal notice: {label}")
    return text.rstrip() + "\n"


def fetch(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "GyroReframe-notice-collector/1.0"})
    with urlopen(request, timeout=40) as response:
        data = response.read(MAX_DOCUMENT_BYTES + 1)
    if len(data) > MAX_DOCUMENT_BYTES:
        raise RuntimeError("Upstream notice or metadata exceeded the size limit")
    return data


class Collector:
    def __init__(self, offline: bool) -> None:
        self.offline = offline
        self.documents: dict[str, dict] = {}
        self.remote_trees: dict[tuple[str, str], list[str]] = {}
        self.remote_files: dict[str, bytes] = {}
        self.remote_count = 0

    def add(self, data: bytes, label: str, origin: str) -> str:
        text = decode_document(data, label)
        sha = digest(text.encode("utf-8"))
        item = self.documents.setdefault(sha, {"text": text, "origins": set()})
        item["origins"].add(origin)
        return sha

    def upstream(self, package: dict, directory: Path) -> list[tuple[str, bytes, str]]:
        vcs_path = directory / ".cargo_vcs_info.json"
        if self.offline:
            raise RuntimeError(f"{package['name']} {package['version']}: missing cached license; rerun without --offline")
        if not vcs_path.is_file():
            raise RuntimeError(f"{package['name']}: no pinned upstream revision")
        vcs = json.loads(vcs_path.read_text(encoding="utf-8"))
        revision = vcs.get("git", {}).get("sha1", "")
        repository = package.get("repository", "")
        parsed = urlparse(repository)
        if parsed.hostname != "github.com" or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise RuntimeError(f"{package['name']}: unsupported unpinned upstream repository")
        parts = parsed.path.strip("/").split("/")
        if len(parts) < 2:
            raise RuntimeError(f"{package['name']}: invalid upstream repository")
        repo = "/".join(parts[:2]).removesuffix(".git")
        key = (repo, revision)
        if key not in self.remote_trees:
            endpoint = f"https://api.github.com/repos/{repo}/git/trees/{revision}?recursive=1"
            try:
                tree = json.loads(fetch(endpoint))
            except HTTPError as error:
                if error.code not in (403, 429) or not shutil.which("gh"):
                    raise RuntimeError(f"{package['name']}: pinned upstream tree HTTP {error.code}") from None
                # Authenticated CLI fallback for GitHub's public API rate limit.
                tree = json.loads(run("gh", "api", "--hostname", "github.com", urlparse(endpoint).path + "?recursive=1"))
            if tree.get("truncated"):
                raise RuntimeError(f"{package['name']}: incomplete upstream tree")
            self.remote_trees[key] = [node["path"] for node in tree["tree"] if node["type"] == "blob"]
        crate_path = PurePosixPath(vcs.get("path_in_vcs", ""))
        ancestors = {str(parent) for parent in (crate_path, *crate_path.parents)} | {"."}
        selected = []
        for path in self.remote_trees[key]:
            parent = str(PurePosixPath(path).parent)
            # Only legal documents at crate/ancestor roots or their legal-only
            # subdirectories; never copy unrelated source, assets, or photos.
            legal_parent = parent in ancestors or any(
                str(PurePosixPath(path).parent) == str(PurePosixPath(ancestor) / legal_dir)
                for ancestor in ancestors for legal_dir in ("licenses", "LICENSES", "notices", "NOTICES")
            )
            if legal_parent and legal_path(path):
                url = f"https://raw.githubusercontent.com/{repo}/{revision}/{quote(path, safe='/')}"
                if url not in self.remote_files:
                    self.remote_files[url] = fetch(url)
                    self.remote_count += 1
                selected.append((path, self.remote_files[url], url))
        if not any(license_text_path(path) for path, _, _ in selected):
            if package.get("license") == "CC0-1.0":
                # hexf-parse's published crate and exact upstream commit have
                # only the explicit CC0 declaration in Cargo.toml. CC0 has no
                # required attribution notice. Preserve that declaration in
                # the inventory and supply the canonical legal text, without
                # fabricating an author-specific grant or copyright statement.
                if CC0_TEXT not in self.remote_files:
                    self.remote_files[CC0_TEXT] = fetch(CC0_TEXT)
                    self.remote_count += 1
                return [("CC0-1.0.txt", self.remote_files[CC0_TEXT], CC0_TEXT)]
            raise RuntimeError(f"{package['name']}: no license text at its exact upstream revision")
        return selected


def dependencies() -> tuple[list[dict], str, str]:
    tree = run("cargo", "tree", "--locked", "--offline", "--target", TARGET,
               "--prefix", "none", "--format", "{p}", "--edges", "normal,build")
    pairs = set(re.findall(r"^(\S+) v(\S+)", tree, flags=re.M))
    metadata = json.loads(run("cargo", "metadata", "--locked", "--offline", "--format-version", "1",
                              "--filter-platform", TARGET))
    packages = [package for package in metadata["packages"]
                if (package["name"], package["version"]) in pairs and package.get("source")]
    roots = [package for package in metadata["packages"]
             if (package["name"], package["version"]) in pairs and not package.get("source")]
    if len(packages) + len(roots) != len(pairs) or not roots:
        raise RuntimeError("Cargo tree and package metadata do not agree")
    # Never include a workspace location printed by Cargo in the output.
    root_label = ", ".join(sorted(f"{p['name']} {p['version']}" for p in roots))
    return sorted(packages, key=lambda p: (p["name"], p["version"])), root_label, digest((ROOT / "Cargo.lock").read_bytes())


def validate_private_content(text: str) -> None:
    # Upstream author names/emails are required attribution, not local identity.
    # Refuse machine paths instead of redacting legal documents silently.
    if re.search(r"(?i)(?:[A-Z]:[\\/](?:Users|Develop)[\\/]|/Users/|/home/)", text):
        raise RuntimeError("Local absolute path found in generated notices")
    for value in (str(ROOT), str(Path.home()), os.environ.get("USERNAME", "")):
        if len(value) >= 4 and value.casefold() in text.casefold():
            raise RuntimeError("Local machine/user identifier found in generated notices")
    if "data:image/" in text.lower() or "\x00" in text:
        raise RuntimeError("Embedded binary content found in generated notices")


def collect(offline: bool) -> tuple[str, int, int, int]:
    packages, root_label, lock_sha = dependencies()
    collector = Collector(offline)
    inventory = []
    font_count = 0
    for package in packages:
        directory = Path(package["manifest_path"]).parent
        label = f"{package['name']} {package['version']}"
        manifest = tomllib.loads((directory / "Cargo.toml").read_text(encoding="utf-8"))["package"]
        references: set[str] = set()
        cached = []
        for path in sorted(directory.rglob("*")):
            if path.is_file() and not path.is_symlink():
                relative = path.relative_to(directory).as_posix()
                if legal_path(relative):
                    cached.append((relative, path))
        declared = manifest.get("license-file") or manifest.get("license_file")
        if declared:
            path = (directory / declared).resolve()
            if not path.is_relative_to(directory.resolve()) or not path.is_file():
                raise RuntimeError(f"{label}: license-file is missing or outside the crate")
            if path not in [entry[1] for entry in cached]:
                cached.append((path.relative_to(directory).as_posix(), path))
        for relative, path in cached:
            references.add(collector.add(path.read_bytes(), relative, f"crate {label}: {relative}"))
        if not any(license_text_path(relative) for relative, _ in cached):
            for relative, data, url in collector.upstream(package, directory):
                references.add(collector.add(data, relative, url))
        if package["name"] == "epaint_default_fonts":
            for relative in FONT_NOTICES:
                path = directory / relative
                if not path.is_file():
                    raise RuntimeError(f"Missing embedded font notice: {relative}")
                references.add(collector.add(path.read_bytes(), relative, f"crate {label}: {relative}"))
                font_count += 1
        if not references or not package.get("license"):
            raise RuntimeError(f"{label}: missing license declaration or notices")
        authors = manifest.get("authors", [])
        inventory.append((label, package["license"], authors, package.get("repository"), sorted(references)))
    if font_count != len(FONT_NOTICES):
        raise RuntimeError("The default Windows build must include all four embedded font notices")

    sysroot = Path(run("rustc", "--print", "sysroot"))
    rust_version = run("rustc", "--version")
    rust_doc = sysroot / "share/doc/rust"
    library = rust_doc / "COPYRIGHT-library.html"
    if not library.is_file():
        raise RuntimeError("Installed Rust standard-library notices are missing; install its matching rust-docs component")
    raw_html = library.read_bytes()
    rust_refs = {collector.add(raw_html, "COPYRIGHT-library.html", f"{rust_version}: COPYRIGHT-library.html (text conversion)")}
    parser = PlainHTML()
    parser.feed(raw_html.decode("utf-8"))
    rust_licenses = {link for link in parser.links if link.startswith("licenses/")}
    # Current rust-docs embeds dependency license texts directly instead of
    # linking every SPDX ID. Add the installed license texts for the IDs named
    # in this library-only inventory, including the main dual-license pair.
    html_text = raw_html.decode("utf-8")
    for path in (rust_doc / "licenses").glob("*.txt"):
        if path.stem in {"MIT", "Apache-2.0"} or re.search(
            rf"(?<![A-Za-z0-9.-]){re.escape(path.stem)}(?![A-Za-z0-9.-])", html_text
        ):
            rust_licenses.add(f"licenses/{path.name}")
    if not {"licenses/MIT.txt", "licenses/Apache-2.0.txt"}.issubset(rust_licenses):
        raise RuntimeError("Rust standard-library primary license files are missing")
    for relative in sorted(rust_licenses):
        path = (rust_doc / relative).resolve()
        if not path.is_relative_to(rust_doc.resolve()) or not path.is_file():
            raise RuntimeError("Rust standard-library referenced license file is missing")
        rust_refs.add(collector.add(path.read_bytes(), relative, f"{rust_version}: {relative}"))

    ordered = sorted(collector.documents)
    numbers = {sha: index + 1 for index, sha in enumerate(ordered)}
    lines = [
        "GYROREFRAME - RUST THIRD-PARTY NOTICES", "=" * 72,
        f"Application: {root_label}", f"Target: {TARGET}",
        "Cargo features: project defaults; normal and build dependencies (no dev dependencies).",
        f"Cargo.lock SHA256: {lock_sha}", f"Rust toolchain: {rust_version}",
        "Collection: cargo tree --locked --offline --target x86_64-pc-windows-msvc",
        "            --prefix none --format {p} --edges normal,build",
        "", "Scope and limits:",
        "This file preserves cached crate and exact-revision upstream legal texts.",
        "Identical texts are retained once and referenced by document number.",
        "Declared license expressions are reproduced without a new license grant.",
        "For CC0-only hexf-parse, no separate upstream license file was supplied;",
        "its package declaration is retained with the canonical CC0 legal text.",
        "Build/proc-macro dependencies are included conservatively, even when their",
        "executable code is not part of the shipped application. Rust library notices",
        "are the installed toolchain's complete library inventory and may include",
        "components unused by this Windows binary. HTML is converted to plain text.",
        "This is not a license compatibility, binary linkage, or security audit.",
        "Project, GyroView, optical curves, models, ONNX Runtime/DirectML, and any",
        "FFmpeg distribution have additional notices provided separately.",
        "", f"CRATE INVENTORY ({len(packages)} packages)", "=" * 72,
    ]
    for label, license_id, authors, repository, references in inventory:
        lines += ["", label, f"Declared license: {license_id}",
                  "Authors: " + ("; ".join(authors) if authors else "not declared in package metadata")]
        if repository:
            lines.append(f"Repository: {repository}")
        lines.append("Legal documents: " + ", ".join(str(numbers[sha]) for sha in references))
    lines += ["", "RUST STANDARD LIBRARY", "=" * 72,
              rust_version, "Legal documents: " + ", ".join(str(numbers[sha]) for sha in sorted(rust_refs)),
              "", f"PRESERVED LEGAL DOCUMENTS ({len(ordered)} distinct texts)", "=" * 72]
    for sha in ordered:
        document = collector.documents[sha]
        lines += ["", f"DOCUMENT {numbers[sha]}", f"Normalized UTF-8 SHA256: {sha}", "Origins:"]
        lines += [f"  {origin}" for origin in sorted(document["origins"])]
        lines += ["-" * 72, document["text"].rstrip(), "-" * 72]
    output = "\n".join(lines) + "\n"
    validate_private_content(output)
    return output, len(packages), len(ordered), collector.remote_count


def self_test() -> None:
    assert legal_path("LICENSE-MIT") and legal_path("licenses/Apache-2.0.txt")
    assert legal_path("NOTICE.md") and not legal_path("photos/license-cover.png")
    assert not legal_path("src/lib.rs")
    assert license_text_path("LICENSE.md") and not license_text_path("NOTICE.md")
    html = b"<html><style>secret</style><h1>Notice</h1><p>Copyright A &amp; B</p><a href='licenses/MIT.txt'>MIT</a></html>"
    plain = decode_document(html, "notice.html")
    assert "Copyright A & B" in plain and "secret" not in plain and "licenses/MIT.txt" in plain
    for value in ("C:" + r"\Users\someone\private", "C:" + "/Develop/private", "data:" + "image/png;base64,AAAA"):
        try:
            validate_private_content(value)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Private or embedded content was accepted")
    try:
        decode_document(b"\x00image", "LICENSE")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Binary notice was accepted")
    print("Notice collector self-tests passed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "test-output/publish-v010/RUST-NOTICES.txt")
    parser.add_argument("--offline", action="store_true", help="refuse missing cached upstream legal texts")
    parser.add_argument("--self-test", action="store_true", help="run small collector safety tests without Cargo/network")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    try:
        output, packages, documents, downloads = collect(args.offline)
        destination = args.output.resolve()
        # One approved output only; never overwrite a source file or arbitrary
        # project/media path through an accidentally supplied CLI argument.
        if destination.suffix.lower() != ".txt" or not destination.is_relative_to((ROOT / "test-output").resolve()):
            raise RuntimeError("Output must be a .txt file inside the repository's ignored test-output directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(output, encoding="utf-8", newline="\n")
        print(f"Collected {packages} packages, four font notices, Rust std, {documents} distinct documents; {downloads} pinned upstream documents.")
        print(f"Output: test-output/{destination.relative_to(ROOT / 'test-output').as_posix()}")
        print(f"SHA256: {digest(destination.read_bytes())}")
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Notice collection failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
