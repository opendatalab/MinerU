"""校验固定源码提交、release 标签和最终 wheel，输出可追溯的发布记录。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import parse_wheel_filename
from packaging.version import Version


def source_version(root: Path, tag: str) -> Version:
    """发版只验证已经提交的版本，拒绝用移动分支或临时改版本替代标签源码。"""
    source = (root / "mineru/version.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"$', source, re.MULTILINE)
    if match is None:
        raise ValueError("Missing __version__ assignment")
    version = Version(match.group(1))
    if tag:
        tag_match = re.fullmatch(r"mineru-(.+)-released", tag)
        if tag_match is None or Version(tag_match.group(1)) != version:
            raise ValueError(f"Release tag {tag!r} must match the committed version {version}; update it before tagging")
    core = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    ui = tomllib.loads((root / "webui/pyproject.toml").read_text(encoding="utf-8"))["project"]
    if ui["name"] != "mineru-webui" or ui["version"] != str(version) or core["name"] != "mineru":
        raise ValueError("Both projects must match mineru/version.py")
    if ui["requires-python"] != core["requires-python"] or ui["classifiers"] != core["classifiers"]:
        raise ValueError("WebUI must support the same Python versions as MinerU")
    extras = core["optional-dependencies"]
    if extras["webui"] != [f"mineru-webui=={version}"] or extras["all"] != ["mineru[full,webui]"]:
        raise ValueError("WebUI must be pinned to the current release and included in all")
    if [item for item in ui["dependencies"] if Requirement(item).name == "mineru"] != [f"mineru=={version}"]:
        raise ValueError("WebUI must pin the matching MinerU release")
    return version


def verify_wheels(root: Path, directory: Path, version: Version) -> dict[str, str]:
    """拒绝缺失、多余或版本不同的发行包，分别记录两个 wheel 的摘要。"""
    wheels = list(directory.glob("*.whl"))
    if len(wheels) != 2:
        raise ValueError(f"Expected exactly two wheels, found {len(wheels)}")
    files = {}
    for wheel in wheels:
        name, wheel_version, _, _ = parse_wheel_filename(wheel.name)
        if str(wheel_version) != str(version):
            raise ValueError(f"Unexpected wheel version: {wheel.name}")
        files[name] = wheel
    if set(files) != {"mineru", "mineru-webui"}:
        raise ValueError("Expected mineru and mineru-webui wheels")
    core, ui = files["mineru"], files["mineru-webui"]
    return {
        "wheel": core.name,
        "wheel_sha256": _verify_wheel(root, core, version),
        "webui_wheel": ui.name,
        "webui_wheel_sha256": _verify_wheel(root / "webui", ui, version),
    }


def _verify_wheel(root: Path, wheel: Path, version: Version) -> str:
    """核对发行元数据、双向精确版本约束和两个包各自拥有的文件。"""
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    with ZipFile(wheel) as archive:
        metadata_paths = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise ValueError("Wheel must have exactly one METADATA file")
        metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
        for field in ("Name", "Version", "Requires-Python"):
            if len(metadata.get_all(field, [])) != 1:
                raise ValueError(f"Missing or duplicate wheel metadata: {field}")
        if metadata["Name"] != project["name"] or metadata["Version"] != str(version):
            raise ValueError("Wheel name/version does not match the release source")
        if SpecifierSet(metadata["Requires-Python"]) != SpecifierSet(project["requires-python"]):
            raise ValueError("Wheel Python requirement does not match pyproject.toml")
        if set(metadata.get_all("Classifier", [])) != set(project["classifiers"]):
            raise ValueError("Wheel classifiers do not match pyproject.toml")
        requirements = [Requirement(item) for item in metadata.get_all("Requires-Dist", [])]
        names = set(archive.namelist())
        if project["name"] == "mineru":
            pins = [req for req in requirements if req.name == "mineru-webui"]
            if pins != [Requirement(f'mineru-webui=={version}; extra == "webui"')]:
                raise ValueError("Core wheel must pin WebUI only in the webui extra")
            if Requirement('mineru[full,webui]; extra == "all"') not in requirements:
                raise ValueError("Missing full and webui extras in all")
            if any(req.name == "gradio" for req in requirements):
                raise ValueError("Gradio belongs in the WebUI wheel")
            forbidden = (
                "mineru_webui/",
                "mineru/kit/gradio/",
                "mineru/resources/gradio_",
                "mineru/resources/pdf_preview/",
                "mineru/resources/epub_preview/",
                "mineru/resources/office_preview/",
            )
            if any(name.startswith(forbidden) for name in names):
                raise ValueError("Core wheel contains WebUI files")
        else:
            pins = [req for req in requirements if req.name == "mineru"]
            if pins != [Requirement(f"mineru=={version}")]:
                raise ValueError("UI wheel must pin the matching core release")
            if any(name.startswith("mineru/") for name in names):
                raise ValueError("UI wheel contains core files")
            for path in (root / "mineru_webui/resources").rglob("*"):
                if path.is_file() and not path.name.startswith("."):
                    member = path.relative_to(root).as_posix()
                    if member not in names or archive.read(member) != path.read_bytes():
                        raise ValueError(f"Missing or modified WebUI asset: {member}")
    with wheel.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest


def main() -> None:
    """在构建前校验标签，在构建后补充 wheel 身份，两个阶段都锁定相同源码提交。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--wheel-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit) or commit != args.commit:
        raise ValueError("Checkout must match the workflow commit SHA")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "mineru", "pyproject.toml", "webui"], check=True)
    version = source_version(root, args.tag)
    record = {"source_commit": commit, "tag": args.tag, "version": str(version)}
    if args.wheel_dir is not None:
        record.update(verify_wheels(root, args.wheel_dir, version))
    result = json.dumps(record, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
