#!/usr/bin/env python3
"""Build physically isolated Full and ablation plugin directories from plugin_templates/analog-porting/.

Each generated directory contains only the files, SKILL.md sections, frontmatter metadata,
and plugin.json descriptions belonging to that variant's enabled modules, preventing prompt
leakage and source-code access when mounted in the sandbox.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "plugin_templates" / "analog-porting"
PLUGINS_ROOT = BASE_DIR / "plugins"

VARIANTS = {
    "analog-porting": {
        "enabled_modules": {"pdk", "cegis", "sizing"},
        "tools": {"pdk_manifold.py", "sensitivity_tr.py"},
        "description": (
            "Physics-grounded workflow for porting analog circuits across process nodes "
            "(e.g., 0.18 um to SKY130) with empirical PDK gm/Id characterization, "
            "headroom-aware topology escalation, sensitivity trust-region sizing, and "
            "sound infeasibility checks. Use whenever asked to port an analog circuit, "
            "resize or redesign under reduced VDD headroom, or verify whether "
            "specifications are achievable."
        ),
        "compatibility": "Python 3.10+, numpy, scipy, ngspice, SKY130 PDK (PDK_ROOT)",
    },
    "analog-porting-no-pdk": {
        "enabled_modules": {"cegis", "sizing"},
        "tools": {"sensitivity_tr.py"},
        "description": (
            "Workflow for porting analog circuits across process nodes "
            "(e.g., 0.18 um to SKY130) with headroom-aware topology escalation, "
            "sensitivity trust-region sizing, and structured feasibility checks. "
            "Use whenever asked to port an analog circuit, resize or redesign under "
            "reduced VDD headroom, or verify whether specifications are achievable."
        ),
        "compatibility": "Python 3.10+, numpy, scipy, ngspice, SKY130 PDK (PDK_ROOT)",
    },
    "analog-porting-no-cegis": {
        "enabled_modules": {"pdk", "sizing"},
        "tools": {"pdk_manifold.py", "sensitivity_tr.py"},
        "description": (
            "Workflow for porting analog circuits across process nodes "
            "(e.g., 0.18 um to SKY130) with empirical PDK gm/Id characterization "
            "and sensitivity trust-region sizing. Use whenever asked to port an "
            "analog circuit, resize devices for a target technology, or optimize "
            "circuit specifications in ngspice."
        ),
        "compatibility": "Python 3.10+, numpy, scipy, ngspice, SKY130 PDK (PDK_ROOT)",
    },
    "analog-porting-no-sizing": {
        "enabled_modules": {"pdk", "cegis"},
        "tools": {"pdk_manifold.py"},
        "description": (
            "Physics-grounded workflow for porting analog circuits across process nodes "
            "(e.g., 0.18 um to SKY130) with empirical PDK gm/Id characterization, "
            "headroom-aware topology escalation, and sound infeasibility checks. "
            "Use whenever asked to port an analog circuit, resize or redesign under "
            "reduced VDD headroom, or verify whether specifications are achievable."
        ),
        "compatibility": "Python 3.10+, numpy, ngspice, SKY130 PDK (PDK_ROOT)",
    },
}

MODULE_BLOCK_RE = re.compile(
    r"<!--\s*MODULE:([a-zA-Z0-9_-]+)\s*-->\s*(.*?)\s*<!--\s*/MODULE:\1\s*-->",
    re.DOTALL,
)


def render_skill_md(
    template_text: str,
    enabled_modules: set[str],
    description: str,
    compatibility: str,
) -> str:
    def _replace(match: re.Match) -> str:
        mod_name = match.group(1)
        body = match.group(2)
        return body if mod_name in enabled_modules else ""

    rendered = MODULE_BLOCK_RE.sub(_replace, template_text)
    rendered = rendered.replace("<SKILL_DESCRIPTION>", description)
    rendered = rendered.replace("<COMPATIBILITY>", compatibility)
    rendered = re.sub(r"\n{3,}", "\n\n", rendered).strip() + "\n"
    return rendered


def build_all(src_dir: Path = SRC_DIR, out_root: Path = PLUGINS_ROOT) -> dict[str, Path]:
    src_plugin_json = src_dir / ".claude-plugin" / "plugin.json"
    src_skill_md = src_dir / "skills" / "analog-porting" / "SKILL.md"
    src_tools_dir = src_dir / "skills" / "analog-porting" / "tools"

    if not src_plugin_json.exists() or not src_skill_md.exists():
        raise FileNotFoundError(f"Plugin source incomplete under {src_dir}")

    base_meta = json.loads(src_plugin_json.read_text(encoding="utf-8"))
    template_text = src_skill_md.read_text(encoding="utf-8")

    built: dict[str, Path] = {}
    for variant_name, spec in VARIANTS.items():
        target_dir = out_root / variant_name
        if target_dir.exists():
            shutil.rmtree(target_dir)

        (target_dir / ".claude-plugin").mkdir(parents=True, exist_ok=True)
        skill_dir = target_dir / "skills" / "analog-porting"
        skill_dir.mkdir(parents=True, exist_ok=True)

        meta = dict(base_meta)
        meta["name"] = "analog-porting"
        meta["description"] = spec["description"]
        (target_dir / ".claude-plugin" / "plugin.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        rendered_md = render_skill_md(
            template_text,
            spec["enabled_modules"],
            spec["description"],
            spec["compatibility"],
        )
        (skill_dir / "SKILL.md").write_text(rendered_md, encoding="utf-8")

        tools_dst = skill_dir / "tools"
        tools_dst.mkdir(parents=True, exist_ok=True)
        for tool_name in sorted(spec["tools"]):
            src_tool = src_tools_dir / tool_name
            if not src_tool.exists():
                raise FileNotFoundError(f"Missing source tool: {src_tool}")
            shutil.copy2(src_tool, tools_dst / tool_name)

        built[variant_name] = target_dir

    return built


def main() -> int:
    parser = argparse.ArgumentParser(description="Build physically isolated ablation plugins.")
    parser.add_argument("--src", default=str(SRC_DIR))
    parser.add_argument("--out-root", default=str(PLUGINS_ROOT))
    args = parser.parse_args()

    built = build_all(Path(args.src), Path(args.out_root))
    for name, path in built.items():
        tools = sorted(p.name for p in (path / "skills" / "analog-porting" / "tools").glob("*.py"))
        print(f"Built {name}: {path} (tools={tools})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
