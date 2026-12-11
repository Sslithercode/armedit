"""Rulebook (rulebook.yaml) and gaps (gaps.yaml). Rule IDs are tied to the units a rule covers,
so re-checking a unit reuses its ID and nothing is renumbered or duplicated."""

import json
from pathlib import Path

import yaml


def _num(rid):
    return int(rid[1:])


def unit_key(layer, basis):
    return f"{layer}:{'+'.join(basis) if isinstance(basis, list) else basis}"


class Rulebook:
    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / "rulebook.yaml"
        self.gaps_path = Path(run_dir) / "gaps.yaml"

    def rules(self):
        return yaml.safe_load(self.path.read_text()) or [] if self.path.exists() else []

    def passed(self):
        return [r for r in self.rules() if r.get("verified", {}).get("passed")]

    def id_for(self, layer, basis):
        k = unit_key(layer, basis)
        book = self.rules()
        for r in book:
            if unit_key(r["units"]["layer"], r["units"]["basis"]) == k:
                return r["id"]
        return f"R{max([_num(r['id']) for r in book], default=0) + 1}"

    def upsert(self, rule):
        book = [r for r in self.rules() if r["id"] != rule["id"]] + [rule]
        book.sort(key=lambda r: _num(r["id"]))
        self.path.write_text(yaml.safe_dump(book, sort_keys=False, width=120))
        self._drop_gap(rule["units"]["layer"], rule["units"]["basis"])
        return rule["id"]

    def remove(self, rid):
        self.path.write_text(yaml.safe_dump([r for r in self.rules() if r["id"] != rid], sort_keys=False, width=120))

    def gaps(self):
        return yaml.safe_load(self.gaps_path.read_text()) or [] if self.gaps_path.exists() else []

    def add_gap(self, unit, reason, evidence=None):
        g = [x for x in self.gaps() if x["unit"] != unit] + [{"unit": unit, "reason": reason, "evidence": evidence or {}}]
        self.gaps_path.write_text(yaml.safe_dump(g, sort_keys=False, width=120))

    def _drop_gap(self, layer, basis):
        if isinstance(basis, list) and len(basis) == 1:
            u = f"{layer}.{basis[0]}"
            g = self.gaps()
            if any(x["unit"] == u for x in g):
                self.gaps_path.write_text(yaml.safe_dump([x for x in g if x["unit"] != u], sort_keys=False, width=120))

    def coverage(self, survey_path: Path):
        """Share of damaging units (from the survey) that belong to a verified rule, and share of damage."""
        if not survey_path.exists():
            return None
        s = json.loads(survey_path.read_text())
        damaging = {u["unit"]: u["drop"] for u in s["units"] if u["damaging"]}
        covered = set()
        for r in self.passed():
            b = r["units"]["basis"]
            if isinstance(b, list):
                covered |= {f"{r['units']['layer']}.{x}" for x in b}
        hit = [u for u in damaging if u in covered]
        tot = sum(max(d, 0) for d in damaging.values()) or 1e-9
        gaps = {g["unit"] for g in self.gaps()}
        return {"damaging_units": len(damaging), "covered": len(hit),
                "unit_coverage": round(len(hit) / max(len(damaging), 1), 3),
                "damage_coverage": round(sum(max(damaging[u], 0) for u in hit) / tot, 3),
                "recorded_gaps": len([u for u in damaging if u in gaps]),
                "untouched": [u for u in damaging if u not in covered and u not in gaps]}
