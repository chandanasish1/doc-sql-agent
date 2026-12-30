"""PostgreSQL connection management, schema initialization, and schema introspection."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, text

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Canonical DDL injected into Text-to-SQL prompts (matches sql/init.sql)
SCHEMA_DDL = """
CREATE TABLE financial_metrics (
    id              BIGSERIAL PRIMARY KEY,
    company         TEXT NOT NULL,          -- e.g. 'Apple', 'Microsoft'
    fiscal_year     INT NOT NULL,           -- e.g. 2025
    quarter         TEXT NOT NULL,          -- e.g. 'Q1', 'Q2', 'Q3', 'Q4', 'FY'
    metric_name     TEXT NOT NULL,          -- canonical metric label
    value           DOUBLE PRECISION NOT NULL,
    unit            TEXT NOT NULL,          -- normalized: 'USD Millions', 'USD', '%', 'Shares Millions'
    page_num        INT NOT NULL,           -- 1-indexed PDF page number
    source_doc      TEXT NOT NULL           -- PDF filename
);

CREATE TABLE segment_revenue (
    id              BIGSERIAL PRIMARY KEY,
    company         TEXT NOT NULL,
    fiscal_year     INT NOT NULL,
    quarter         TEXT NOT NULL,
    segment_name    TEXT NOT NULL,          -- e.g. 'iPhone', 'Services', 'Intelligent Cloud'
    revenue         DOUBLE PRECISION NOT NULL, -- normalized to USD Millions
    yoy_growth_pct  DOUBLE PRECISION,       -- e.g. 12.5 for +12.5% (nullable)
    page_num        INT NOT NULL,
    source_doc      TEXT NOT NULL
);

CREATE TABLE chart_datapoints (
    id              BIGSERIAL PRIMARY KEY,
    company         TEXT NOT NULL,
    fiscal_year     INT NOT NULL,
    quarter         TEXT NOT NULL,
    chart_title     TEXT NOT NULL,
    x_label         TEXT NOT NULL,
    y_value         DOUBLE PRECISION NOT NULL,
    unit            TEXT NOT NULL,
    page_num        INT NOT NULL,
    source_doc      TEXT NOT NULL
);
""".strip()

DATA_TABLES = ("financial_metrics", "segment_revenue", "chart_datapoints")


@lru_cache(maxsize=1)
def get_admin_engine() -> Engine:
    """Return SQLAlchemy Engine with write privileges for ETL and schema setup."""
    settings = get_settings()
    return create_engine(
        settings.postgres_dsn,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
        future=True,
    )


@lru_cache(maxsize=1)
def get_readonly_engine() -> Engine:
    """Return SQLAlchemy Engine connected via the SELECT-only PostgreSQL role."""
    settings = get_settings()
    return create_engine(
        settings.postgres_readonly_dsn,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        connect_args={
            "options": (
                f"-c default_transaction_read_only=on "
                f"-c statement_timeout={settings.sql_statement_timeout_ms}"
            )
        },
        future=True,
    )


def ensure_schema(engine: Engine | None = None, settings: Settings | None = None) -> None:
    """Idempotently create tables, indexes, and sync read-only role permissions."""
    cfg = settings or get_settings()
    eng = engine or get_admin_engine()
    init_sql_path = Path(__file__).resolve().parent.parent / "sql" / "init.sql"
    init_sql = init_sql_path.read_text(encoding="utf-8")

    # Apply table/index/role DDL cleanly via psycopg raw cursor (supports DO $$ blocks)
    raw_conn = eng.raw_connection()
    try:
        cur = raw_conn.cursor()
        # Replace hardcoded default password with configured password safely
        # only via separate parameterized-free identifier/literal escaping below.
        cur.execute(init_sql)
        # Ensure configured readonly password & privileges match .env
        ro_user = cfg.postgres_readonly_user.replace('"', '""')
        ro_pwd = cfg.postgres_readonly_password.replace("'", "''")
        db_name = cfg.postgres_db.replace('"', '""')
        cur.execute(
            f"""
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{ro_user.replace("'", "''")}') THEN
                    CREATE ROLE "{ro_user}" LOGIN PASSWORD '{ro_pwd}';
                ELSE
                    ALTER ROLE "{ro_user}" WITH LOGIN PASSWORD '{ro_pwd}';
                END IF;
            END $$;
            """
        )
        cur.execute(f'ALTER ROLE "{ro_user}" SET default_transaction_read_only = on;')
        cur.execute(f"ALTER ROLE \"{ro_user}\" SET statement_timeout = '{cfg.sql_statement_timeout_ms}ms';")
        cur.execute(f'GRANT CONNECT ON DATABASE "{db_name}" TO "{ro_user}";')
        cur.execute(f'GRANT USAGE ON SCHEMA public TO "{ro_user}";')
        cur.execute(f'GRANT SELECT ON ALL TABLES IN SCHEMA public TO "{ro_user}";')
        cur.execute(f'ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO "{ro_user}";')
        cur.execute(f'REVOKE CREATE ON SCHEMA public FROM "{ro_user}";')
        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()
    logger.info("PostgreSQL schema and read-only role '%s' verified.", cfg.postgres_readonly_user)


def get_schema_context(engine: Engine | None = None) -> str:
    """Build live DDL + DISTINCT categorical values + 3 sample rows for Text-to-SQL."""
    eng = engine or get_readonly_engine()
    sections: list[str] = ["### PostgreSQL Schema DDL", f"```sql\n{SCHEMA_DDL}\n```"]

    with eng.connect() as conn:
        def _distinct(table: str, col: str, limit: int = 60) -> list[Any]:
            rows = conn.execute(
                text(f"SELECT DISTINCT {col} FROM {table} WHERE {col} IS NOT NULL ORDER BY 1 LIMIT :lim"),
                {"lim": limit},
            ).fetchall()
            return [r[0] for r in rows]

        sections.append("\n### Available Values in Database (USE THESE EXACT STRINGS)")
        for table in DATA_TABLES:
            count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar() or 0
            sections.append(f"\n**Table `{table}`** ({count} rows)")
            if count == 0:
                sections.append("- (currently empty)")
                continue
            companies = _distinct(table, "company", 20)
            years = _distinct(table, "fiscal_year", 20)
            quarters = _distinct(table, "quarter", 20)
            sections.append(f"- company: {companies}")
            sections.append(f"- fiscal_year: {years}")
            sections.append(f"- quarter: {quarters}")
            if table == "financial_metrics":
                sections.append(f"- metric_name: {_distinct(table, 'metric_name', 120)}")
                sections.append(f"- unit: {_distinct(table, 'unit', 20)}")
            elif table == "segment_revenue":
                sections.append(f"- segment_name: {_distinct(table, 'segment_name', 80)}")
            elif table == "chart_datapoints":
                sections.append(f"- chart_title: {_distinct(table, 'chart_title', 60)}")
                sections.append(f"- unit: {_distinct(table, 'unit', 20)}")

            # 3 sample rows excluding id/created_at
            if table == "financial_metrics":
                cols = "company, fiscal_year, quarter, metric_name, value, unit, page_num, source_doc"
            elif table == "segment_revenue":
                cols = "company, fiscal_year, quarter, segment_name, revenue, yoy_growth_pct, page_num, source_doc"
            else:
                cols = "company, fiscal_year, quarter, chart_title, x_label, y_value, unit, page_num, source_doc"

            samples = conn.execute(text(f"SELECT {cols} FROM {table} LIMIT 3")).mappings().all()
            if samples:
                sections.append(f"- Sample rows ({cols}):")
                for row in samples:
                    sections.append(f"  - {dict(row)}")

    return "\n".join(sections)


def check_postgres_health(engine: Engine | None = None) -> dict[str, Any]:
    """Check PostgreSQL connectivity and row counts across the 3 core tables."""
    eng = engine or get_readonly_engine()
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
            counts = {}
            for table in DATA_TABLES:
                try:
                    counts[table] = int(conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar() or 0)
                except Exception:
                    counts[table] = -1
        return {"status": "ok", "tables": counts}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
