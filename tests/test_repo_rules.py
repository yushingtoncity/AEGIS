"""CLAUDE.md rules that no other test holds, enforced statically.

- Invariant 8, paper trading only: the data layer's trading client talks to
  the paper host, every ``TradingClient`` is built with a literal
  ``paper=True`` in one of the two files that may build one, and no live
  endpoint is written anywhere. (``tests/test_execution_paper.py`` holds the
  executor's own client to more than this.)
- Invariant 5, reconstructible: a migration that has been merged never
  changes, and no module outside ``aegis/store`` runs SQL of its own.
- ECC section: a dependency is added only with the owner's approval.

When one of these fails, the change is what to question, not the test.
Editing a list below is how the owner's approval is recorded in the diff.
"""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

import pytest

from aegis.data import clients
from aegis.store.db import MIGRATIONS_DIR

REPO_ROOT = Path(__file__).resolve().parent.parent
AEGIS_DIR = REPO_ROOT / "aegis"
STORE_DIR = AEGIS_DIR / "store"
ALL_SOURCES = sorted(AEGIS_DIR.rglob("*.py"))
OUTSIDE_STORE = [path for path in ALL_SOURCES if STORE_DIR not in path.parents]


def _id(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_the_walk_covers_the_package():
    names = {_id(path) for path in OUTSIDE_STORE}
    assert {"aegis/config.py", "aegis/cli/orders.py", "aegis/policy/dispatch.py"} <= names
    assert not any(name.startswith("aegis/store/") for name in names)
    assert STORE_DIR / "repo.py" in ALL_SOURCES


# --- paper trading only (invariant 8) -----------------------------------------

TRADING_CLIENT_FILES = {"aegis/data/clients.py", "aegis/execution/paper.py"}
# Alpaca's trading and broker hosts are "api." and "broker-api."; only
# "paper-api." is allowed. "data.alpaca.markets" serves quotes, not orders.
LIVE_ENDPOINT_RE = re.compile(r"TRADING_LIVE|(?<!paper-)\bapi\.alpaca\.markets")


def names_trading_client(source: str) -> bool:
    """Whether code (not a docstring or comment) names ``TradingClient``."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id == "TradingClient":
            return True
        if isinstance(node, ast.Attribute) and node.attr == "TradingClient":
            return True
        if isinstance(node, ast.alias) and node.name == "TradingClient":
            return True
    return False


def paper_arguments(source: str) -> list[bool]:
    """For each ``TradingClient(...)`` call, whether it says ``paper=True`` literally."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", getattr(node.func, "attr", None))
        if name == "TradingClient":
            found.append(
                any(
                    keyword.arg == "paper"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is True
                    for keyword in node.keywords
                )
            )
    return found


class TestPaperTradingOnly:
    def test_the_data_layers_trading_client_talks_to_the_paper_host(self, monkeypatch):
        from alpaca.common.enums import BaseURL

        monkeypatch.setattr(clients, "load_env", lambda: None)  # never touch the real .env
        monkeypatch.setenv("ALPACA_API_KEY", "test-key-id")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")
        clients.trading_client.cache_clear()
        try:
            assert clients.trading_client()._base_url == BaseURL.TRADING_PAPER
        finally:
            clients.trading_client.cache_clear()  # no other test may be handed this client

    def test_only_two_files_name_the_trading_client(self):
        assert {_id(p) for p in ALL_SOURCES if names_trading_client(_source(p))} == TRADING_CLIENT_FILES

    @pytest.mark.parametrize("name", sorted(TRADING_CLIENT_FILES))
    def test_each_builds_it_once_with_paper_written_out(self, name):
        assert paper_arguments(_source(REPO_ROOT / name)) == [True]

    @pytest.mark.parametrize(
        "path", [*ALL_SOURCES, REPO_ROOT / "config.yaml", REPO_ROOT / ".env.example"], ids=_id
    )
    def test_no_live_endpoint_is_written_down(self, path):
        assert LIVE_ENDPOINT_RE.findall(_source(path)) == []

    @pytest.mark.parametrize(
        "call",
        [
            "TradingClient(api_key=k, secret_key=s)",
            "TradingClient(api_key=k, secret_key=s, paper=False)",
            "TradingClient(api_key=k, secret_key=s, paper=config.broker.paper)",
            "client.TradingClient(k, s, **options)",
        ],
    )
    def test_the_checker_refuses_anything_but_a_literal_true(self, call):
        assert paper_arguments(call) == [False]

    @pytest.mark.parametrize(
        ("text", "live"),
        [
            ("https://api.alpaca.markets", True),
            ("https://broker-api.alpaca.markets", True),
            ("BaseURL.TRADING_LIVE", True),
            ("https://paper-api.alpaca.markets", False),
            ("https://data.alpaca.markets", False),
        ],
    )
    def test_the_endpoint_pattern(self, text, live):
        assert bool(LIVE_ENDPOINT_RE.search(text)) is live


# --- merged migrations never change (invariant 5) -----------------------------

# sha256 of each file with LF line endings, so a Windows checkout agrees.
# A new migration adds a line. An existing line never changes once merged: the
# databases that already ran the old text would silently keep the old schema.
MIGRATION_SHA256 = {
    "0001_initial.sql": "e3f3db2cdd600cb083dc175103c1610fb6bc6b05a77f1d111c2a39613e919100",
    "0002_reasoning_cycles_and_legs.sql": "33e1984306dc474561d7400cef2268e37f2b70fc6888272d51f6a9d9ac8cfe5a",
    "0003_controls.sql": "04b8acdfaf6b09b3b4e3841b25abe42a5336bd54dfc954645e3191291a504234",
    "0004_execution.sql": "a4d1ecd5219b4922d284c9fb358fe1d95a47b902835d4c7725cd882865bd98c7",
    "0005_forecasts.sql": "cd34e9ebb8abc75fe56fa02aa5494e4b598b25ab3ba6f1e73aeaae0743a4f661",
    "0006_signals.sql": "5cf34ef921cd8275fa2276ceabb21b6c2abe2485fada43234e132e8d975471a5",
}


class TestMigrationsAreFrozen:
    def test_every_migration_is_listed(self):
        assert {path.name for path in MIGRATIONS_DIR.glob("*.sql")} == set(MIGRATION_SHA256)

    @pytest.mark.parametrize("name", sorted(MIGRATION_SHA256))
    def test_a_merged_migration_is_unchanged(self, name):
        text = (MIGRATIONS_DIR / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(text).hexdigest() == MIGRATION_SHA256[name], (
            f"{name} changed. If it is already merged, restore it and write a new migration."
        )


# --- only the store runs SQL (invariant 5) ------------------------------------

SQL_METHODS = {"execute", "executemany", "executescript", "cursor", "blobopen"}
# The one statement another module may run: it takes write access away.
READ_ONLY_PRAGMA = "PRAGMA query_only=ON"


def sql_uses(source: str) -> list[str]:
    """Every way ``source`` runs SQL or opens a database itself.

    A method counts wherever it is named, called or not, so handing
    ``conn.execute`` on is a finding too. A name built at run time is beyond a
    static rule; this is here to catch a shortcut, not an adversary.
    """
    tree = ast.parse(source)
    sqlite_names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "sqlite3"
    }
    allowed = {
        id(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "execute"
        and not node.keywords
        and [getattr(arg, "value", None) for arg in node.args] == [READ_ONLY_PRAGMA]
    }
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            of_sqlite = isinstance(node.value, ast.Name) and node.value.id in sqlite_names
            if (node.attr in SQL_METHODS and id(node) not in allowed) or (
                of_sqlite and node.attr == "connect"
            ):
                found.append(f"line {node.lineno}: .{node.attr}")
        elif isinstance(node, ast.ImportFrom) and node.module == "sqlite3":
            found += [f"line {node.lineno}: {a.name}" for a in node.names if a.name in {"connect", "*"}]
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "getattr":
            named = [getattr(arg, "value", None) for arg in node.args[1:2]]
            found += [f"line {node.lineno}: getattr {n}" for n in named if n in SQL_METHODS]
    return found


class TestOnlyTheStoreRunsSql:
    @pytest.mark.parametrize("path", OUTSIDE_STORE, ids=_id)
    def test_no_module_outside_the_store_runs_sql(self, path):
        assert sql_uses(_source(path)) == []

    def test_the_rule_is_not_vacuous(self):
        assert sql_uses(_source(STORE_DIR / "db.py"))

    @pytest.mark.parametrize(
        "snippet",
        [
            "conn.execute('DELETE FROM events')",
            "conn.execute('PRAGMA query_only=OFF')",
            "conn.execute('PRAGMA query_only=ON; DELETE FROM events')",
            "conn.execute(sql)",
            "conn.executemany(sql, rows)",
            "conn.executescript(sql)",
            "conn.cursor()",
            "run = conn.execute",
            "getattr(conn, 'execute')(sql)",
            "import sqlite3\nsqlite3.connect(path)",
            "import sqlite3 as db\ndb.connect(path)",
            "from sqlite3 import connect",
        ],
    )
    def test_the_checker_catches(self, snippet):
        assert len(sql_uses(snippet)) == 1

    @pytest.mark.parametrize(
        "snippet",
        [
            "conn.execute('PRAGMA query_only=ON')",
            "import sqlite3\ndef f(conn: sqlite3.Connection): ...",
            "from aegis.store.db import connect\nconnect(path)",
            "'''conn.execute(sql) belongs in the store'''",
        ],
    )
    def test_the_checker_leaves_alone(self, snippet):
        assert sql_uses(snippet) == []


# --- dependencies need approval -----------------------------------------------

APPROVED_REQUIREMENTS = {
    "alpaca-py", "anthropic", "matplotlib", "pydantic", "pytest", "python-dotenv", "pyyaml",
    "requests", "scipy", "tzdata",
}  # fmt: skip


def test_requirements_are_the_approved_ones():
    """Names only: moving a version bound is not a new dependency."""
    lines = [line.split("#")[0].strip() for line in _source(REPO_ROOT / "requirements.txt").splitlines()]
    names = {re.split(r"[<>=!~;\[@ ]", line)[0].lower().replace("_", "-") for line in lines if line}
    assert names == APPROVED_REQUIREMENTS
