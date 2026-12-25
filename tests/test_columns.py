import argparse
import json

import pytest
from rag_helpers import FakeLLM

from lattice import cli_rag
from lattice.config import Settings
from lattice.errors import LatticeError
from lattice.matrix.columns import load_columns, merge, parse_wish, remove, save_columns, suggest_columns

REPLY = json.dumps({"columns": [
    {"name": "Coolant", "description": "fluid used to cool the cells", "unit": "none"},
    {"name": "Peak temperature", "description": "highest cell temperature", "unit": "°C"},
    {"name": "coolant", "description": "coolant used", "unit": None}]})


def test_suggestions_use_the_question_and_titles_and_drop_repeats():
    llm = FakeLLM(REPLY)
    columns = suggest_columns(llm, "Which coolant works best?", ["Paper A"])
    assert [(c.name, c.unit, c.kind) for c in columns] == [
        ("coolant", None, "text"), ("Peak temperature", "°C", "quantity")]
    assert "Which coolant works best?" in llm.prompts[0] and "Paper A" in llm.prompts[0]


def test_own_columns():
    assert parse_wish("Pack voltage").description == "Pack voltage"
    full = parse_wish("Flow rate [mL/min]: coolant flow, ratio 1:2")
    assert (full.name, full.unit, full.description) == ("Flow rate", "mL/min", "coolant flow, ratio 1:2")
    for bad in ("", "[V]", ": text"):
        with pytest.raises(LatticeError):
            parse_wish(bad)


def test_merge_and_remove_ignore_case():
    columns = merge([parse_wish("A"), parse_wish("B")], [parse_wish("a [V]")])
    assert [(c.name, c.unit) for c in columns] == [("a", "V"), ("B", None)]
    assert [c.name for c in remove(columns, ["A"])] == ["B"]
    with pytest.raises(LatticeError, match="No such column"):
        remove(columns, ["C"])


def test_saved_sets(tmp_path):
    save_columns(tmp_path, "my", [parse_wish("Résumé [°C]")])
    assert load_columns(tmp_path, "my")[0].unit == "°C"
    assert len(load_columns(tmp_path, "battery")) == 4
    for name in ("battery", "../x"):
        with pytest.raises(LatticeError):
            save_columns(tmp_path, name, [parse_wish("A")])
    with pytest.raises(LatticeError, match="Unknown column set"):
        load_columns(tmp_path, "nope")


def test_command_creates_then_edits(tmp_path, monkeypatch, capsys):
    class LLM(FakeLLM):
        def __init__(self): super().__init__(REPLY)
        def __enter__(self): return self
        def __exit__(self, *_): pass

    monkeypatch.setattr("lattice.llm.ollama.OllamaLLM", LLM)
    settings = Settings(_env_file=None, columns_dir=tmp_path / "c", index_dir=tmp_path / "i")
    parser = argparse.ArgumentParser()
    cli_rag.add_commands(parser.add_subparsers(dest="command"))

    def run(*argv):
        cli_rag.run(parser.parse_args(["columns", *argv]), settings)
        return capsys.readouterr().out

    run("Which coolant?", "--add", "Pack voltage [V]")
    run("--add", "Flow rate", "--remove", "coolant")
    assert [c.name for c in load_columns(tmp_path / "c", "my")] == ["Peak temperature", "Pack voltage", "Flow rate"]
    assert "my: Peak temperature, Pack voltage, Flow rate" in run()
