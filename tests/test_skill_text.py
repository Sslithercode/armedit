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
        assert "beats_random:<member>" in text
        assert "carry_red == 1 and grip_to_left_bin < 0.08" in text
    assert "need no\ncoupling" in main or "need no coupling" in main
    assert "cards added later" in main and "cards added\nafter it ran" in tools
    assert "only when it drops" in tools and "within the detector's own `gate`" in tools
    assert "reach is per member" in main and "reach is per member" in tools
