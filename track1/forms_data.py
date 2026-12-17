"""Load cua-s1-forms rows, group them into forms, and map each row to the
4B chooser's native per-element option format (role-appropriate actions)."""
from __future__ import annotations
import json, re, random
from collections import OrderedDict
from dataclasses import dataclass, field

ELEM_RE = re.compile(r'^ELEMENT (\S+) "(.*)"(?: .*)?$', re.M)
ROLE_ACTIONS = {"Edit": ("fill", "skip"), "ComboBox": ("fill", "skip"),
                "CheckBox": ("check", "skip"), "Button": ("click", "skip"), "MenuItem": ("click", "skip"),
                "Pane": ("click", "skip"), "ScrollBar": ("click", "skip"), "TitleBar": ("click", "skip")}

@dataclass
class Row:
    context: str
    options: list[str]
    label: int
    role: str
    elem_label: str
    gold_action: str
    allowed: list[int] = field(default_factory=list)  # indices into options valid for role
    form_key: str = ""

def parse(r: dict) -> Row:
    m = ELEM_RE.search(r["context"])
    role, lab = m.group(1), m.group(2)
    opts = r["options"]
    acts = ROLE_ACTIONS.get(role, ("fill", "check", "click", "skip"))
    allowed = [i for i, o in enumerate(opts) if o.split(" ", 1)[0] in acts]
    gold = opts[r["label"]].split(" ", 1)[0]
    form = r["context"].split("\n")[1]
    key = f'{r["meta"].get("seed", r["meta"].get("page"))}|{form}|{hash(tuple(opts))}'
    return Row(r["context"], opts, r["label"], role, lab, gold, allowed, key)

def load_forms(path: str, max_forms: int | None = None, seed: int = 0) -> list[list[Row]]:
    groups: "OrderedDict[str, list[Row]]" = OrderedDict()
    for line in open(path):
        row = parse(json.loads(line))
        groups.setdefault(row.form_key, []).append(row)
    forms = list(groups.values())
    if max_forms and len(forms) > max_forms:
        forms = random.Random(seed).sample(forms, max_forms)
    return forms
