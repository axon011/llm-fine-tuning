"""The split is by company, seeded, and the committed files are what the script produces."""

import json

from jdx.data import (
    MIN_TEST,
    PROCESSED,
    load_examples,
    read_jsonl,
    split_by_company,
    to_jsonl_row,
)


def test_no_company_in_both_train_and_test_committed_files():
    train = read_jsonl(PROCESSED / "train.jsonl")
    test = read_jsonl(PROCESSED / "test.jsonl")
    assert not {r["company_group"] for r in train} & {r["company_group"] for r in test}
    assert not {r["id"] for r in train} & {r["id"] for r in test}


def test_sizes_meet_the_brief():
    train = read_jsonl(PROCESSED / "train.jsonl")
    test = read_jsonl(PROCESSED / "test.jsonl")
    assert len(test) >= 50 and len(train) > 28
    assert len(train) + len(test) == len(load_examples())


def test_committed_split_equals_regenerated_split():
    rows = load_examples()
    train, test = split_by_company(rows)
    assert [to_jsonl_row(r) for r in train] == read_jsonl(PROCESSED / "train.jsonl")
    assert [to_jsonl_row(r) for r in test] == read_jsonl(PROCESSED / "test.jsonl")
    manifest = json.loads((PROCESSED / "split.json").read_text(encoding="utf-8"))
    assert manifest["test_ids"] == [r["id"] for r in test]


def test_split_changes_with_seed_but_never_shares_a_company():
    rows = load_examples()
    a_train, a_test = split_by_company(rows, seed=1)
    b_train, b_test = split_by_company(rows, seed=2)
    assert [r["id"] for r in a_test] != [r["id"] for r in b_test]
    for train, test in ((a_train, a_test), (b_train, b_test)):
        assert not {r["company_group"] for r in train} & {r["company_group"] for r in test}
        assert len(test) >= MIN_TEST


def test_same_company_spelled_differently_is_one_group():
    # 'Mistral AI' appears in two original ads; they must not be separated.
    rows = [r for r in load_examples() if r["company_group"] == "mistralai"]
    assert len(rows) == 2
    train, test = split_by_company(load_examples())
    sides = {r["id"] in {t["id"] for t in test} for r in rows}
    assert len(sides) == 1
