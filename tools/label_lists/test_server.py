import pytest

from server import clean_record, latest

OK = {"who": "a1", "index": 0, "counts": {"rice": 2}, "seconds": 4}


def test_good_answer_is_kept():
    record, who = clean_record(OK, 5, {"rice"})
    assert who == "a1" and record["counts"] == {"rice": 2}


@pytest.mark.parametrize("change", [
    {"who": "../x"}, {"index": 5}, {"index": True}, {"counts": {"pizza": 1}}, {"counts": {"rice": 0}},
    {"counts": {"rice": True}}, {"counts": {}}, {"flags": ["x"]}, {"seconds": float("nan")}, {"other": 3}])
def test_bad_answers_are_rejected(change):
    with pytest.raises(ValueError):
        clean_record({**OK, **change}, 5, {"rice"})


def test_empty_plate_must_be_said():
    assert clean_record({**OK, "counts": {}, "empty": True}, 5, {"rice"})[0]["empty"]


def test_last_answer_wins(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text('{"index": 0, "v": 1}\n{"index": 0, "v": 2}\n')
    assert latest(f)[0]["v"] == 2
