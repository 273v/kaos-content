"""``register_table`` with and without pyarrow, in memory and in a database file."""

from __future__ import annotations

import datetime
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from kaos_content.model.tabular import Column, ColumnType, Table, TabularDocument

duckdb = pytest.importorskip("duckdb")

from kaos_content.bridges.duckdb import (  # noqa: E402
    query_to_table,
    register_document,
    register_table,
)

_VALUES = {
    ColumnType.TEXT: "x",
    ColumnType.INTEGER: 1,
    ColumnType.FLOAT: 1.5,
    ColumnType.BOOLEAN: True,
    ColumnType.DATE: datetime.date(2020, 1, 2),
    ColumnType.TIME: datetime.time(1, 2),
    ColumnType.DATETIME: datetime.datetime(2020, 1, 2, 3),
    ColumnType.NULL: None,
    ColumnType.DECIMAL: Decimal("1.25"),
    ColumnType.BINARY: b"a",
    ColumnType.DURATION: datetime.timedelta(hours=1),
    ColumnType.LIST: ["a", "b"],
    ColumnType.STRUCT: {"k": 1},
    ColumnType.VERBATIM_QUOTE: "q",
    ColumnType.MONEY: {"amount": 1, "currency": "USD"},
    ColumnType.SCORE: 3,
    ColumnType.ENTITY_ROLE: {"name": "n"},
}


@pytest.fixture(params=["pyarrow", "no-pyarrow"])
def any_path(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run a test through the Polars path and through the fallback."""
    if request.param == "pyarrow":
        pytest.importorskip("pyarrow")
        pytest.importorskip("polars")
    else:
        monkeypatch.setitem(sys.modules, "pyarrow", None)
    return request.param


@pytest.fixture
def polars_path() -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("polars")


def _numbers(name: str, *values: int) -> Table:
    return Table(
        name=name,
        columns=(Column("n", ColumnType.INTEGER),),
        rows=tuple((v,) for v in values),
    )


def _relations(con: duckdb.DuckDBPyConnection) -> set[tuple[str, str]]:
    return set(
        con.execute("SELECT table_name, table_type FROM information_schema.tables").fetchall()
    )


def test_every_column_type_survives_reopening(any_path: str, tmp_path: Path) -> None:
    table = Table(
        name="all types",
        columns=tuple(Column(t.name, t) for t in ColumnType),
        rows=(tuple(_VALUES[t] for t in ColumnType), (None,) * len(ColumnType)),
    )
    memory = duckdb.connect()
    register_table(memory, table)
    expected = query_to_table(memory, 'SELECT * FROM "all types"')

    path = str(tmp_path / "db.duckdb")
    with duckdb.connect(path) as con:
        register_table(con, table)
    with duckdb.connect(path, read_only=True) as con:
        assert query_to_table(con, 'SELECT * FROM "all types"') == expected
        assert _relations(con) == {("all types", "BASE TABLE")}


def test_document_survives_reopening(any_path: str, tmp_path: Path) -> None:
    path = str(tmp_path / "db.duckdb")
    with duckdb.connect(path) as con:
        names = register_document(
            con, TabularDocument(tables=(_numbers("a", 1), _numbers("b"))), prefix="s_"
        )
    assert names == ["s_a", "s_b"]
    with duckdb.connect(path, read_only=True) as con:
        assert con.execute("SELECT * FROM s_a").fetchall() == [(1,)]
        assert con.execute("SELECT * FROM s_b").fetchall() == []


def test_registering_again_replaces_the_data(any_path: str, tmp_path: Path) -> None:
    path = str(tmp_path / "db.duckdb")
    with duckdb.connect(path) as con:
        register_table(con, _numbers("t", 1, 2))
        register_table(con, _numbers("t", 3))
        assert con.execute("SELECT * FROM t").fetchall() == [(3,)]
    with duckdb.connect(path, read_only=True) as con:
        assert con.execute("SELECT * FROM t").fetchall() == [(3,)]


def test_name_is_quoted(any_path: str, tmp_path: Path) -> None:
    name = 'x" AS SELECT 1; DROP TABLE keep; --'
    with duckdb.connect(str(tmp_path / "db.duckdb")) as con:
        register_table(con, _numbers("keep", 1))
        register_table(con, _numbers(name, 2))
        assert _relations(con) == {("keep", "BASE TABLE"), (name, "BASE TABLE")}


def test_rollback_undoes_registration(any_path: str, tmp_path: Path) -> None:
    with duckdb.connect(str(tmp_path / "db.duckdb")) as con:
        con.execute("BEGIN")
        register_table(con, _numbers("t", 1))
        con.execute("ROLLBACK")
        assert _relations(con) == set()


def test_in_memory_data_is_exported(any_path: str, tmp_path: Path) -> None:
    con = duckdb.connect()
    register_table(con, _numbers("t", 1))
    con.execute(f"EXPORT DATABASE '{tmp_path / 'export'}'")
    copy = duckdb.connect()
    copy.execute(f"IMPORT DATABASE '{tmp_path / 'export'}'")
    assert copy.execute("SELECT * FROM t").fetchall() == [(1,)]


def test_read_only_file_gets_a_view(polars_path: None, tmp_path: Path) -> None:
    path = str(tmp_path / "db.duckdb")
    duckdb.connect(path).close()
    with duckdb.connect(path, read_only=True) as con:
        register_table(con, _numbers("t", 1))
        assert con.execute("SELECT * FROM t").fetchall() == [(1,)]
