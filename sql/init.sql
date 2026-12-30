-- Normalized Financial Reporting Schema for doc-sql-agent
-- Executed automatically on first PostgreSQL container boot via /docker-entrypoint-initdb.d/
-- Also applied idempotently by src/db.py:ensure_schema()

CREATE TABLE IF NOT EXISTS financial_metrics (
    id              BIGSERIAL PRIMARY KEY,
    company         TEXT NOT NULL,
    fiscal_year     INT NOT NULL,
    quarter         TEXT NOT NULL,
    metric_name     TEXT NOT NULL,
    value           DOUBLE PRECISION NOT NULL,
    unit            TEXT NOT NULL,
    page_num        INT NOT NULL,
    source_doc      TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_financial_metrics
        UNIQUE (company, fiscal_year, quarter, metric_name, unit, source_doc)
);

CREATE INDEX IF NOT EXISTS idx_fm_company_period
    ON financial_metrics (company, fiscal_year, quarter);
CREATE INDEX IF NOT EXISTS idx_fm_metric_name
    ON financial_metrics (metric_name);

CREATE TABLE IF NOT EXISTS segment_revenue (
    id              BIGSERIAL PRIMARY KEY,
    company         TEXT NOT NULL,
    fiscal_year     INT NOT NULL,
    quarter         TEXT NOT NULL,
    segment_name    TEXT NOT NULL,
    revenue         DOUBLE PRECISION NOT NULL,
    yoy_growth_pct  DOUBLE PRECISION,
    page_num        INT NOT NULL,
    source_doc      TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_segment_revenue
        UNIQUE (company, fiscal_year, quarter, segment_name, source_doc)
);

CREATE INDEX IF NOT EXISTS idx_sr_company_period
    ON segment_revenue (company, fiscal_year, quarter);
CREATE INDEX IF NOT EXISTS idx_sr_segment_name
    ON segment_revenue (segment_name);

CREATE TABLE IF NOT EXISTS chart_datapoints (
    id              BIGSERIAL PRIMARY KEY,
    company         TEXT NOT NULL,
    fiscal_year     INT NOT NULL,
    quarter         TEXT NOT NULL,
    chart_title     TEXT NOT NULL,
    x_label         TEXT NOT NULL,
    y_value         DOUBLE PRECISION NOT NULL,
    unit            TEXT NOT NULL,
    page_num        INT NOT NULL,
    source_doc      TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_chart_datapoints
        UNIQUE (company, fiscal_year, quarter, chart_title, x_label, unit, source_doc)
);

CREATE INDEX IF NOT EXISTS idx_cd_company_period
    ON chart_datapoints (company, fiscal_year, quarter);
CREATE INDEX IF NOT EXISTS idx_cd_chart_title
    ON chart_datapoints (chart_title);

-- Defense-in-depth read-only role used exclusively by the Text-to-SQL agent node
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'doc_sql_reader') THEN
        CREATE ROLE doc_sql_reader LOGIN PASSWORD 'readonly_dev_password';
    END IF;
END
$$;

ALTER ROLE doc_sql_reader SET default_transaction_read_only = on;
ALTER ROLE doc_sql_reader SET statement_timeout = '5s';

GRANT CONNECT ON DATABASE doc_sql_agent TO doc_sql_reader;
GRANT USAGE ON SCHEMA public TO doc_sql_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO doc_sql_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO doc_sql_reader;

-- Explicitly ensure read-only user cannot write/create anything
REVOKE CREATE ON SCHEMA public FROM doc_sql_reader;
