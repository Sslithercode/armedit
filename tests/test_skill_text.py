"""The skill tells the agent about the method fixes (docs/superpowers/plans/2026-12-11-armedit-method-fixes.md)."""
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1] / "skill" / "arm-edit-agent"


def test_skill_mentions_new_checks():
    main = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    tools = (SKILL / "references" / "tools.md").read_text(encoding="utf-8")
    for text in (main, tools):
        assert "--gate nK" in text or "--gate n35" in text
        assert "c_rot-q_rot" in text
        assert "reach:<member>" in text and "goal:<member>" in text
    assert "Reuse before adding" in main
    assert "Edit what it perceives" in main
    assert "--reuse-scope" in tools and "anti_detectors" in tools


def test_skill_mentions_fix_round2():
    main = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    tools = (SKILL / "references" / "tools.md").read_text(encoding="utf-8")
    assert "Gates on existing units can leak" in main and "gate_crosstalk:<card>" in main
    for text in (main, tools):
        assert "--zero-units" in text
        assert "--min-r2 0" in text
        assert "beats_random:joint" in text
        assert "carry_red == 1 and grip_to_left_bin < 0.08" in text
    assert "need no\ncoupling" in main or "need no coupling" in main
    assert "cards added later" in main and "cards added\nafter it ran" in tools
    assert "only when it drops" in tools and "within the detector's own `gate`" in tools
    assert "reach is per member" in main and "reach is per member" in tools


def test_skill_mentions_versions():
    main = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    tools = (SKILL / "references" / "tools.md").read_text(encoding="utf-8")
    readme = (SKILL.parents[1] / "README.md").read_text(encoding="utf-8")
    assert "makes it the\nbase" not in main and "makes it the base" not in main
    for s in ("layer", "edit-accept", "history", "disable --edit", "verify --edit", "merge --out", "unverified",
              "deployment"):
        assert s in main, s
    for s in ("history", "show --edit", "diff --from", "enable --edit", "disable --edit", "revert --edit",
              "checkout --version", "verify --edit", "merge --out", "--force-reason", "manifest.json",
              "edit-undo --name N [--group G]"):
        assert s in tools, s
    for s in ("## Versions", "edit-accept", "history", "armedit merge", "--out", "manifest.json"):
        assert s in readme, s


def test_no_current_pt_advice():
    """The skill must not tell the agent to delete base/current.pt (accepted edits are layers now)."""
    import re
    texts = {p.name: p.read_text(encoding="utf-8") for p in SKILL.rglob("*.md")}
    texts["README.md"] = (SKILL.parents[1] / "README.md").read_text(encoding="utf-8")
    for name, text in texts.items():
        for para in re.split(r"\n\s*\n", text):
            flat = " ".join(para.split())
            assert not re.search(r"(delet|remov|rm )[^.]*current\.pt", flat), (name, flat)
    groups = texts["behavior-groups.md"]
    for s in ("versions/", "stack.yaml", "layer.json", "history", "disable --edit", "revert --edit", "checkout",
              "verify --edit", "merge --out"):
        assert s in groups, s
    assert "older runs" in groups
    main = texts["SKILL.md"]
    assert "not for further edits" not in main and "new run" in main
