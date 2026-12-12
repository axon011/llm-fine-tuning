import json

from jdx.prompts import SYSTEM_PROMPT, build_messages, completion_text, pick_few_shot
from jdx.schema import FIELDS

LABEL = {k: ([] if k in ("required_skills", "nice_to_have") else "") for k in FIELDS}


def test_completion_is_compact_json_in_field_order():
    text = completion_text({**LABEL, "title": "AI Engineer"})
    assert "\n" not in text
    assert list(json.loads(text)) == FIELDS


def test_messages_zero_shot_and_few_shot_layout():
    zero = build_messages("  the ad  ")
    assert [m["role"] for m in zero] == ["system", "user"]
    assert zero[0]["content"] == SYSTEM_PROMPT and zero[1]["content"] == "the ad"
    few = build_messages("target", [("ad1", LABEL), ("ad2", LABEL)])
    assert [m["role"] for m in few] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert few[-1]["content"] == "target"
    assert json.loads(few[2]["content"]) == LABEL


def _rows():
    rows = []
    for i, (g, src, n) in enumerate([("a", "lever", 5), ("b", "ashby", 30), ("b", "ashby", 10),
                                     ("c", "greenhouse", 20), ("d", "greenhouse", 40)]):
        rows.append({"id": f"r{i}", "company_group": g, "source": src, "input": "x" * n})
    return rows


def test_few_shot_is_shortest_distinct_company_board_ads_and_deterministic():
    picked = pick_few_shot(_rows(), 3)
    # r0 (lever, 5 chars) is shortest; r1 is skipped because r2 is the shorter 'b' ad
    assert [r["id"] for r in picked] == ["r0", "r2", "r3"]
    assert picked == pick_few_shot(list(reversed(_rows())), 3)
