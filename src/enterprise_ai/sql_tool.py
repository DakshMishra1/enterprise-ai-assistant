import hashlib
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import sqlglot
from sqlglot import exp

from enterprise_ai.models import SQLResult


class SQLToolError(ValueError):
    pass


ALLOWED_TABLES = {"departments", "tickets", "inventory", "incidents"}
ALLOWED_FUNCTIONS = {"COUNT", "SUM", "AVG", "MIN", "MAX", "ROUND", "COALESCE", "ABS"}


def seed_database(path: Path, seed_path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("BEGIN IMMEDIATE;\n" + seed_path.read_text(encoding="utf-8"))


class SQLTool:
    def __init__(self, path: Path, row_limit: int = 100, timeout_seconds: float = 1):
        self.path = path
        self.row_limit = row_limit
        self.timeout_seconds = timeout_seconds

    def validate(self, query: str) -> str:
        if len(query) > 8000:
            raise SQLToolError("Query exceeds the length limit.")
        try:
            statements = sqlglot.parse(query, read="sqlite")
        except sqlglot.errors.ParseError as exc:
            raise SQLToolError("Query could not be parsed.") from exc
        if len(statements) != 1 or not isinstance(statements[0], exp.Select):
            raise SQLToolError("Only one SELECT statement is allowed.")
        tree = statements[0]
        forbidden = (
            exp.Insert,
            exp.Update,
            exp.Delete,
            exp.Create,
            exp.Drop,
            exp.Command,
            exp.Attach,
            exp.Pragma,
            exp.Transaction,
        )
        if any(isinstance(node, forbidden) for node in tree.walk()):
            raise SQLToolError("Unauthorized SQL operation.")
        if tree.args.get("with_"):
            raise SQLToolError("Common table expressions are disabled.")
        tables = list(tree.find_all(exp.Table))
        if not tables:
            raise SQLToolError("A permitted business table is required.")
        for table in tables:
            if table.name.lower() not in ALLOWED_TABLES or table.db or table.catalog:
                raise SQLToolError("Query references a table outside the permitted schema.")
        for function in tree.find_all(exp.Func):
            name = (
                function.name.upper()
                if isinstance(function, exp.Anonymous)
                else function.sql_name()
            )
            if name not in ALLOWED_FUNCTIONS:
                raise SQLToolError("SQL function is not permitted.")
        return tree.sql(dialect="sqlite")

    def _connect(self):
        uri = self.path.resolve().as_uri() + "?mode=ro"
        conn = None
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds)
            conn.enable_load_extension(False)
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
            conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 8000)
            conn.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 1)
            return conn
        except sqlite3.Error as exc:
            if conn:
                conn.close()
            raise SQLToolError("Operations database could not be opened safely.") from exc

    def execute(self, query: str) -> SQLResult:
        validated = self.validate(query)
        if not self.path.is_file():
            raise SQLToolError("Synthetic operations database is missing. Run the demo command.")
        deadline = time.monotonic() + self.timeout_seconds
        conn = self._connect()
        reads = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}

        def authorize(action, arg1, arg2, database, source):
            if action not in reads:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and arg1 not in ALLOWED_TABLES:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").upper() not in ALLOWED_FUNCTIONS:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(authorize)
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 500)
        try:
            cursor = conn.execute(validated)
            rows = cursor.fetchmany(self.row_limit + 1)
            return SQLResult(
                query=validated,
                columns=[c[0] for c in cursor.description],
                rows=[list(row) for row in rows[: self.row_limit]],
                truncated=len(rows) > self.row_limit,
                evidence_id="sql:operations:" + hashlib.sha256(validated.encode()).hexdigest()[:16],
            )
        except sqlite3.Error as exc:
            raise SQLToolError(
                "SQL query was rejected, failed, or exceeded its execution limit."
            ) from exc
        finally:
            conn.close()
