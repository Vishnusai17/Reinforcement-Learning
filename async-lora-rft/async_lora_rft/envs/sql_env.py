"""Tenant B: Multi-turn SQLite analytics and schema-discovery environment."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from async_lora_rft.envs.base import MultiTurnTenantEnv, TenantTask
from async_lora_rft.schemas import SplitType, TenantId

MUTATING_SQL_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum)\b",
    re.IGNORECASE,
)

_SCHEMA_SQL: dict[str, str] = {
    "saas_billing": """
        CREATE TABLE accounts (account_id INTEGER PRIMARY KEY, name TEXT, plan_tier TEXT, active INTEGER);
        CREATE TABLE subscriptions (sub_id INTEGER PRIMARY KEY, account_id INTEGER, mrr_cents INTEGER);
        CREATE TABLE invoices (inv_id INTEGER PRIMARY KEY, account_id INTEGER, amount_cents INTEGER, status TEXT);
        INSERT INTO accounts VALUES (1,'Alpha','pro',1),(2,'Beta','starter',1),(3,'Gamma','pro',1),(4,'Delta','pro',0),(5,'Epsilon','enterprise',1);
        INSERT INTO subscriptions VALUES (10,1,4900),(11,2,1900),(12,3,7900),(13,4,4900),(14,5,19900);
        INSERT INTO invoices VALUES (100,1,15000,'past_due'),(101,2,5000,'past_due'),(102,3,22000,'past_due'),(103,3,12000,'paid'),(104,5,30000,'past_due');
    """,
    "ecommerce_orders": """
        CREATE TABLE customers (cust_id INTEGER PRIMARY KEY, region TEXT);
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY, cust_id INTEGER, category TEXT, total_usd REAL, status TEXT);
        CREATE TABLE returns (ret_id INTEGER PRIMARY KEY, order_id INTEGER, refund_usd REAL);
        INSERT INTO customers VALUES (1,'US-East'),(2,'EU-West'),(3,'US-East'),(4,'APAC');
        INSERT INTO orders VALUES (10,1,'electronics',400.0,'completed'),(11,2,'electronics',250.0,'completed'),(12,3,'home',180.0,'completed'),(13,4,'apparel',90.0,'cancelled');
        INSERT INTO returns VALUES (1,10,120.0),(2,11,80.0),(3,12,40.0);
    """,
    "supply_chain": """
        CREATE TABLE warehouses (wh_id INTEGER PRIMARY KEY, wh_code TEXT, region TEXT);
        CREATE TABLE sku_stock (sku_id INTEGER PRIMARY KEY, wh_id INTEGER, critical INTEGER, stock_units INTEGER, backorder_units INTEGER);
        CREATE TABLE carriers (carrier_id INTEGER PRIMARY KEY, carrier_name TEXT);
        CREATE TABLE shipments (ship_id INTEGER PRIMARY KEY, wh_id INTEGER, carrier_id INTEGER, promised_day INTEGER, delivered_day INTEGER);
        INSERT INTO warehouses VALUES (1,'WH-NRT','APAC'),(2,'WH-ORD','NA'),(3,'WH-FRA','EU');
        INSERT INTO sku_stock VALUES (1,1,1,10,45),(2,1,0,50,5),(3,2,1,30,90),(4,3,1,25,30);
        INSERT INTO carriers VALUES (1,'AeroFreight'),(2,'OceanLink'),(3,'RapidRail');
        INSERT INTO shipments VALUES (10,1,1,5,7),(11,2,1,4,4),(12,2,2,3,6),(13,3,2,5,9),(14,1,2,4,8),(15,3,3,6,5);
    """,
    "cloud_telemetry": """
        CREATE TABLE tenants (tenant_pk INTEGER PRIMARY KEY, slug TEXT, region TEXT);
        CREATE TABLE inference_logs (req_id INTEGER PRIMARY KEY, tenant_pk INTEGER, status_code INTEGER, latency_ms REAL, tokens INTEGER, cost_usd REAL);
        INSERT INTO tenants VALUES (1,'acme-ai','us-west'),(2,'nova-ml','eu-central'),(3,'zenith-ops','us-east');
        INSERT INTO inference_logs VALUES
            (1,1,500,420.0,1000,0.020),(2,1,503,380.0,1000,0.020),(3,1,500,400.0,1000,0.020),
            (4,2,502,650.0,2000,0.030),(5,2,500,550.0,2000,0.030),(6,2,504,600.0,2000,0.030),
            (7,3,200,110.0,4000,0.040),(8,3,500,900.0,1000,0.010);
    """,
}

_SQL_TASKS: tuple[TenantTask, ...] = (
    TenantTask(
        task_id="sql_seen_pro_mrr",
        tenant_id="tenant_sql",
        split="seen",
        prompt="Find total monthly recurring revenue in USD (rounded to 2 decimals) for active 'pro' accounts.",
        max_turns=8,
        oracle_actions=(
            ("list_tables", {}),
            ("describe_table", {"table": "accounts"}),
            ("describe_table", {"table": "subscriptions"}),
            (
                "run_sql",
                {
                    "sql": (
                        "SELECT ROUND(SUM(s.mrr_cents)/100.0, 2) AS pro_mrr "
                        "FROM accounts a JOIN subscriptions s ON a.account_id = s.account_id "
                        "WHERE a.plan_tier = 'pro' AND a.active = 1"
                    )
                },
            ),
            ("submit_answer", {"answer": "128.0"}),
        ),
        metadata={"schema": "saas_billing", "tables": ["accounts", "subscriptions"], "expected": "128.0"},
    ),
    TenantTask(
        task_id="sql_seen_unpaid_count",
        tenant_id="tenant_sql",
        split="seen",
        prompt="Count distinct accounts with past_due invoices strictly greater than 100 USD (10000 cents).",
        max_turns=8,
        oracle_actions=(
            ("list_tables", {}),
            ("describe_table", {"table": "invoices"}),
            (
                "run_sql",
                {"sql": "SELECT COUNT(DISTINCT account_id) FROM invoices WHERE status = 'past_due' AND amount_cents > 10000"},
            ),
            ("submit_answer", {"answer": "3"}),
        ),
        metadata={"schema": "saas_billing", "tables": ["invoices"], "expected": "3"},
    ),
    TenantTask(
        task_id="sql_seen_top_region",
        tenant_id="tenant_sql",
        split="seen",
        prompt="Which customer region has the highest total completed order revenue?",
        max_turns=8,
        oracle_actions=(
            ("list_tables", {}),
            ("describe_table", {"table": "customers"}),
            ("describe_table", {"table": "orders"}),
            (
                "run_sql",
                {
                    "sql": (
                        "SELECT c.region FROM customers c JOIN orders o ON c.cust_id = o.cust_id "
                        "WHERE o.status = 'completed' GROUP BY c.region ORDER BY SUM(o.total_usd) DESC LIMIT 1"
                    )
                },
            ),
            ("submit_answer", {"answer": "US-East"}),
        ),
        metadata={"schema": "ecommerce_orders", "tables": ["customers", "orders"], "expected": "US-East"},
    ),
    TenantTask(
        task_id="sql_seen_electronics_refunds",
        tenant_id="tenant_sql",
        split="seen",
        prompt="Compute total refund_usd across all returns belonging to 'electronics' orders.",
        max_turns=8,
        oracle_actions=(
            ("list_tables", {}),
            ("describe_table", {"table": "orders"}),
            ("describe_table", {"table": "returns"}),
            (
                "run_sql",
                {
                    "sql": (
                        "SELECT ROUND(SUM(r.refund_usd), 2) FROM returns r "
                        "JOIN orders o ON r.order_id = o.order_id WHERE o.category = 'electronics'"
                    )
                },
            ),
            ("submit_answer", {"answer": "200.0"}),
        ),
        metadata={"schema": "ecommerce_orders", "tables": ["orders", "returns"], "expected": "200.0"},
    ),
    # --- UNSEEN HELD-OUT SCHEMAS ---
    TenantTask(
        task_id="sql_unseen_carrier_sla",
        tenant_id="tenant_sql",
        split="unseen",
        prompt="Identify the carrier_name with the most late deliveries (delivered_day > promised_day).",
        max_turns=8,
        oracle_actions=(
            ("list_tables", {}),
            ("describe_table", {"table": "carriers"}),
            ("describe_table", {"table": "shipments"}),
            (
                "run_sql",
                {
                    "sql": (
                        "SELECT c.carrier_name FROM carriers c JOIN shipments s ON c.carrier_id = s.carrier_id "
                        "WHERE s.delivered_day > s.promised_day GROUP BY c.carrier_name ORDER BY COUNT(*) DESC LIMIT 1"
                    )
                },
            ),
            ("submit_answer", {"answer": "OceanLink"}),
        ),
        metadata={"schema": "supply_chain", "tables": ["carriers", "shipments"], "expected": "OceanLink"},
    ),
    TenantTask(
        task_id="sql_unseen_warehouse_deficit",
        tenant_id="tenant_sql",
        split="unseen",
        prompt="Find the wh_code with the largest total deficit (backorder_units - stock_units) on critical=1 SKUs.",
        max_turns=8,
        oracle_actions=(
            ("list_tables", {}),
            ("describe_table", {"table": "warehouses"}),
            ("describe_table", {"table": "sku_stock"}),
            (
                "run_sql",
                {
                    "sql": (
                        "SELECT w.wh_code FROM warehouses w JOIN sku_stock s ON w.wh_id = s.wh_id "
                        "WHERE s.critical = 1 GROUP BY w.wh_code ORDER BY SUM(s.backorder_units - s.stock_units) DESC LIMIT 1"
                    )
                },
            ),
            ("submit_answer", {"answer": "WH-ORD"}),
        ),
        metadata={"schema": "supply_chain", "tables": ["warehouses", "sku_stock"], "expected": "WH-ORD"},
    ),
    TenantTask(
        task_id="sql_unseen_error_spike",
        tenant_id="tenant_sql",
        split="unseen",
        prompt=(
            "Among tenants with strictly more than 2 failed requests (status_code >= 500), "
            "return the slug with the highest average latency across failed requests."
        ),
        max_turns=8,
        oracle_actions=(
            ("list_tables", {}),
            ("describe_table", {"table": "tenants"}),
            ("describe_table", {"table": "inference_logs"}),
            (
                "run_sql",
                {
                    "sql": (
                        "SELECT t.slug FROM tenants t JOIN inference_logs l ON t.tenant_pk = l.tenant_pk "
                        "WHERE l.status_code >= 500 GROUP BY t.slug HAVING COUNT(*) > 2 "
                        "ORDER BY AVG(l.latency_ms) DESC LIMIT 1"
                    )
                },
            ),
            ("submit_answer", {"answer": "nova-ml"}),
        ),
        metadata={"schema": "cloud_telemetry", "tables": ["tenants", "inference_logs"], "expected": "nova-ml"},
    ),
    TenantTask(
        task_id="sql_unseen_cost_rollup",
        tenant_id="tenant_sql",
        split="unseen",
        prompt="Which cloud region achieved the lowest average cost per 1000 tokens (SUM(cost_usd)*1000/SUM(tokens))?",
        max_turns=8,
        oracle_actions=(
            ("list_tables", {}),
            ("describe_table", {"table": "tenants"}),
            ("describe_table", {"table": "inference_logs"}),
            (
                "run_sql",
                {
                    "sql": (
                        "SELECT t.region FROM tenants t JOIN inference_logs l ON t.tenant_pk = l.tenant_pk "
                        "GROUP BY t.region ORDER BY (SUM(l.cost_usd)*1000.0/SUM(l.tokens)) ASC LIMIT 1"
                    )
                },
            ),
            ("submit_answer", {"answer": "us-east"}),
        ),
        metadata={"schema": "cloud_telemetry", "tables": ["tenants", "inference_logs"], "expected": "us-east"},
    ),
)


class SQLTenantEnv(MultiTurnTenantEnv):
    """Real SQLite execution environment for multi-turn schema discovery & SQL generation."""

    tenant_id: TenantId = "tenant_sql"
    allowed_tools = ("list_tables", "describe_table", "sample_rows", "run_sql", "submit_answer")
    tool_schemas = {
        "list_tables": "list_tables()",
        "describe_table": "describe_table(table)",
        "sample_rows": "sample_rows(table)",
        "run_sql": "run_sql(sql)",
        "submit_answer": "submit_answer(answer)",
    }

    def __init__(self, fault_rate: float = 0.15) -> None:
        super().__init__(fault_rate=fault_rate)
        self._conn: sqlite3.Connection | None = None
        self._described_tables: set[str] = set()
        self._last_sql_result: str | None = None

    def tasks(self, split: SplitType | None = None) -> list[TenantTask]:
        if split is None:
            return list(_SQL_TASKS)
        return [t for t in _SQL_TASKS if t.split == split]

    def _reset_state(self, task: TenantTask, seed: int) -> str:
        if self._conn is not None:
            self._conn.close()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        schema_name = task.metadata["schema"]
        self._conn.executescript(_SCHEMA_SQL[schema_name])
        self._described_tables = set()
        self._last_sql_result = None
        return "SQLite read-only analytics connection opened. Discover tables and columns before querying."

    def _execute_tool(self, tool: str, args: dict[str, Any]) -> tuple[str, float, bool, bool]:
        assert self._conn is not None
        pot = self._potential
        expected = str(self.current_task.metadata["expected"])
        target_tables = set(self.current_task.metadata["tables"])

        if tool == "list_tables":
            rows = self._conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
            names = [r[0] for r in rows]
            return f"TABLES: {names}", max(pot, 0.15), False, False

        if tool == "describe_table":
            table = str(args.get("table", "")).strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
                return "INVALID_ARGS: invalid table identifier.", pot, False, True
            rows = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            if not rows:
                return f"SQL_ERROR: table {table!r} does not exist.", pot, False, False
            cols = [f"{r[1]}:{r[2]}" for r in rows]
            self._described_tables.add(table)
            matched = len(self._described_tables & target_tables)
            new_pot = max(pot, 0.15 + min(0.30, 0.15 * matched))
            return f"SCHEMA({table}): {cols}", new_pot, False, False

        if tool == "sample_rows":
            table = str(args.get("table", "")).strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
                return "INVALID_ARGS: invalid table identifier.", pot, False, True
            try:
                rows = self._conn.execute(f"SELECT * FROM {table} LIMIT 3").fetchall()
                return f"SAMPLE({table}): {rows}", pot, False, False
            except sqlite3.Error as exc:
                return f"SQL_ERROR: {exc}", pot, False, False

        if tool == "run_sql":
            sql = str(args.get("sql", "")).strip()
            if not sql:
                return "INVALID_ARGS: empty SQL string.", pot, False, True
            if MUTATING_SQL_RE.search(sql) or ";" in sql.rstrip(";"):
                return "POLICY_VIOLATION: only single read-only SELECT statements are permitted.", pot, False, True
            if not self._described_tables:
                return "STAGE_SKIP: describe at least one table before running SQL.", pot, False, True
            try:
                rows = self._conn.execute(sql).fetchall()
            except sqlite3.Error as exc:
                return f"SQL_ERROR: {exc}", pot, False, False
            if not rows:
                return "SQL_EMPTY: query returned 0 rows.", pot, False, False
            val = str(rows[0][0])
            self._last_sql_result = val
            bonus_pot = 0.70 if self._normalize_ans(val) == self._normalize_ans(expected) else 0.50
            return f"SQL_RESULT: {rows}", max(pot, bonus_pot), False, False

        if tool == "submit_answer":
            ans = str(args.get("answer", "")).strip()
            if self._last_sql_result is None:
                return "STAGE_SKIP: run_sql to verify result before submit_answer.", pot, False, True
            if self._normalize_ans(ans) == self._normalize_ans(expected) and self._normalize_ans(
                self._last_sql_result
            ) == self._normalize_ans(expected):
                return f"SQL_VERIFIED: answer={ans}", 1.0, True, False
            return f"SUBMIT_FAILED: submitted {ans!r} did not match verified answer.", pot, False, False

        return "UNREACHABLE", pot, False, True

    @staticmethod
    def _normalize_ans(val: str) -> str:
        text = val.strip()
        try:
            num = float(text)
            if num.is_integer():
                return str(int(num))
            return f"{num:.4f}".rstrip("0").rstrip(".")
        except ValueError:
            return text
