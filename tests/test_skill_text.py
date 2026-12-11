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
