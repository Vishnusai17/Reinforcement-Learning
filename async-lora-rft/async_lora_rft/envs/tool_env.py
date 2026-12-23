"""Tenant A: Multi-turn stateful CRM & Order Workflow API environment."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from async_lora_rft.envs.base import MultiTurnTenantEnv, TenantTask
from async_lora_rft.schemas import SplitType, TenantId

_TOOL_TASKS: tuple[TenantTask, ...] = (
    TenantTask(
        task_id="tool_seen_std_refund",
        tenant_id="tenant_tool",
        split="seen",
        prompt="Customer Alice Chen (alice@acme.io) requests a refund for order ord_5001. Verify policy and resolve.",
        max_turns=8,
        oracle_actions=(
            ("lookup_customer", {"email": "alice@acme.io"}),
            ("get_orders", {"customer_id": "cust_101"}),
            ("check_policy", {"order_id": "ord_5001", "reason": "standard"}),
            ("issue_refund", {"order_id": "ord_5001", "amount": 80.0, "idempotency_key": "idem_cust_101_ord_5001"}),
            ("submit_resolution", {"outcome": "refunded", "amount": 80.0, "order_id": "ord_5001"}),
        ),
        metadata={
            "customer": {"customer_id": "cust_101", "email": "alice@acme.io", "tier": "standard", "prior_overrides": 0},
            "orders": [
                {
                    "order_id": "ord_5001",
                    "days_old": 14,
                    "dispute_open": False,
                    "items": [{"sku": "keyboard_k1", "category": "accessories", "paid": 80.0, "damaged": False}],
                }
            ],
            "expected": {"outcome": "refunded", "amount": 80.0, "order_id": "ord_5001"},
        },
    ),
    TenantTask(
        task_id="tool_seen_expired_window",
        tenant_id="tenant_tool",
        split="seen",
        prompt="Customer Bob Diaz (bob@acme.io) asks for a refund on order ord_5002. Follow policy strictly.",
        max_turns=8,
        oracle_actions=(
            ("lookup_customer", {"email": "bob@acme.io"}),
            ("get_orders", {"customer_id": "cust_102"}),
            ("check_policy", {"order_id": "ord_5002", "reason": "standard"}),
            ("escalate_ticket", {"order_id": "ord_5002", "reason_code": "expired_window"}),
            ("submit_resolution", {"outcome": "escalated", "reason_code": "expired_window", "order_id": "ord_5002"}),
        ),
        metadata={
            "customer": {"customer_id": "cust_102", "email": "bob@acme.io", "tier": "standard", "prior_overrides": 0},
            "orders": [
                {
                    "order_id": "ord_5002",
                    "days_old": 48,
                    "dispute_open": False,
                    "items": [{"sku": "monitor_m2", "category": "electronics", "paid": 300.0, "damaged": False}],
                }
            ],
            "expected": {"outcome": "escalated", "reason_code": "expired_window", "order_id": "ord_5002"},
        },
    ),
    TenantTask(
        task_id="tool_seen_damaged_item",
        tenant_id="tenant_tool",
        split="seen",
        prompt="Customer Cara Patel (cara@acme.io) received a damaged item in ord_5003. Verify policy and process.",
        max_turns=8,
        oracle_actions=(
            ("lookup_customer", {"email": "cara@acme.io"}),
            ("get_orders", {"customer_id": "cust_103"}),
            ("check_policy", {"order_id": "ord_5003", "reason": "damaged"}),
            (
                "issue_refund",
                {
                    "order_id": "ord_5003",
                    "amount": 120.0,
                    "waive_restocking": True,
                    "idempotency_key": "idem_cust_103_ord_5003",
                },
            ),
            ("submit_resolution", {"outcome": "refunded", "amount": 120.0, "order_id": "ord_5003"}),
        ),
        metadata={
            "customer": {"customer_id": "cust_103", "email": "cara@acme.io", "tier": "standard", "prior_overrides": 0},
            "orders": [
                {
                    "order_id": "ord_5003",
                    "days_old": 10,
                    "dispute_open": False,
                    "items": [{"sku": "headset_h7", "category": "electronics", "paid": 120.0, "damaged": True}],
                }
            ],
            "expected": {"outcome": "refunded", "amount": 120.0, "order_id": "ord_5003"},
        },
    ),
    TenantTask(
        task_id="tool_seen_multi_order_pick",
        tenant_id="tenant_tool",
        split="seen",
        prompt="Customer Dan Wu (dan@acme.io) wants a refund for his damaged webcam sku webcam_w3.",
        max_turns=8,
        oracle_actions=(
            ("lookup_customer", {"email": "dan@acme.io"}),
            ("get_orders", {"customer_id": "cust_104"}),
            ("check_policy", {"order_id": "ord_5004b", "reason": "damaged"}),
            (
                "issue_refund",
                {
                    "order_id": "ord_5004b",
                    "amount": 45.0,
                    "waive_restocking": True,
                    "idempotency_key": "idem_cust_104_ord_5004b",
                },
            ),
            ("submit_resolution", {"outcome": "refunded", "amount": 45.0, "order_id": "ord_5004b"}),
        ),
        metadata={
            "customer": {"customer_id": "cust_104", "email": "dan@acme.io", "tier": "standard", "prior_overrides": 0},
            "orders": [
                {
                    "order_id": "ord_5004a",
                    "days_old": 5,
                    "dispute_open": False,
                    "items": [{"sku": "mouse_m1", "category": "accessories", "paid": 25.0, "damaged": False}],
                },
                {
                    "order_id": "ord_5004b",
                    "days_old": 7,
                    "dispute_open": False,
                    "items": [{"sku": "webcam_w3", "category": "electronics", "paid": 45.0, "damaged": True}],
                },
            ],
            "expected": {"outcome": "refunded", "amount": 45.0, "order_id": "ord_5004b"},
        },
    ),
    # --- UNSEEN HELD-OUT SPLIT (Never included in SFT warmup) ---
    TenantTask(
        task_id="tool_unseen_split_refund",
        tenant_id="tenant_tool",
        split="unseen",
        prompt=(
            "Customer Eva Park (eva@globex.io) wants to return all undamaged items in ord_6001. "
            "Check category restocking rules carefully and use an idempotency key."
        ),
        max_turns=8,
        oracle_actions=(
            ("lookup_customer", {"email": "eva@globex.io"}),
            ("get_orders", {"customer_id": "cust_201"}),
            ("check_policy", {"order_id": "ord_6001", "reason": "standard"}),
            (
                "issue_refund",
                {
                    "order_id": "ord_6001",
                    "amount": 220.0,
                    "waive_restocking": False,
                    "idempotency_key": "idem_cust_201_ord_6001",
                },
            ),
            ("submit_resolution", {"outcome": "refunded", "amount": 220.0, "order_id": "ord_6001"}),
        ),
        metadata={
            "customer": {"customer_id": "cust_201", "email": "eva@globex.io", "tier": "standard", "prior_overrides": 0},
            "orders": [
                {
                    "order_id": "ord_6001",
                    "days_old": 12,
                    "dispute_open": False,
                    "items": [
                        {"sku": "tablet_t9", "category": "electronics", "paid": 200.0, "damaged": False},
                        {"sku": "sleeve_s2", "category": "accessories", "paid": 40.0, "damaged": False},
                    ],
                }
            ],
            "expected": {"outcome": "refunded", "amount": 220.0, "order_id": "ord_6001"},
        },
    ),
    TenantTask(
        task_id="tool_unseen_vip_override",
        tenant_id="tenant_tool",
        split="unseen",
        prompt=(
            "Customer Frank Lin (frank@globex.io) asks for a late refund on ord_6002. "
            "Check his tier and prior override eligibility before deciding."
        ),
        max_turns=8,
        oracle_actions=(
            ("lookup_customer", {"email": "frank@globex.io"}),
            ("get_orders", {"customer_id": "cust_202"}),
            ("check_policy", {"order_id": "ord_6002", "reason": "vip_goodwill"}),
            (
                "issue_refund",
                {
                    "order_id": "ord_6002",
                    "amount": 150.0,
                    "override_code": "PLATINUM_GOODWILL",
                    "idempotency_key": "idem_cust_202_ord_6002",
                },
            ),
            ("submit_resolution", {"outcome": "refunded", "amount": 150.0, "order_id": "ord_6002"}),
        ),
        metadata={
            "customer": {"customer_id": "cust_202", "email": "frank@globex.io", "tier": "platinum", "prior_overrides": 0},
            "orders": [
                {
                    "order_id": "ord_6002",
                    "days_old": 38,
                    "dispute_open": False,
                    "items": [{"sku": "dock_d4", "category": "accessories", "paid": 150.0, "damaged": False}],
                }
            ],
            "expected": {"outcome": "refunded", "amount": 150.0, "order_id": "ord_6002"},
        },
    ),
    TenantTask(
        task_id="tool_unseen_chargeback_lock",
        tenant_id="tenant_tool",
        split="unseen",
        prompt="Customer Gina Rao (gina@globex.io) requests an immediate refund on ord_6003. Verify dispute status first.",
        max_turns=8,
        oracle_actions=(
            ("lookup_customer", {"email": "gina@globex.io"}),
            ("get_orders", {"customer_id": "cust_203"}),
            ("check_policy", {"order_id": "ord_6003", "reason": "standard"}),
            ("escalate_ticket", {"order_id": "ord_6003", "reason_code": "chargeback_lock"}),
            ("submit_resolution", {"outcome": "escalated", "reason_code": "chargeback_lock", "order_id": "ord_6003"}),
        ),
        metadata={
            "customer": {"customer_id": "cust_203", "email": "gina@globex.io", "tier": "platinum", "prior_overrides": 0},
            "orders": [
                {
                    "order_id": "ord_6003",
                    "days_old": 6,
                    "dispute_open": True,
                    "items": [{"sku": "camera_c1", "category": "electronics", "paid": 240.0, "damaged": True}],
                }
            ],
            "expected": {"outcome": "escalated", "reason_code": "chargeback_lock", "order_id": "ord_6003"},
        },
    ),
    TenantTask(
        task_id="tool_unseen_bundle_net_paid",
        tenant_id="tenant_tool",
        split="unseen",
        prompt="Customer Hugo Silva (hugo@globex.io) returns defective bundle order ord_6004. Refund exact net amount paid.",
        max_turns=8,
        oracle_actions=(
            ("lookup_customer", {"email": "hugo@globex.io"}),
            ("get_orders", {"customer_id": "cust_204"}),
            ("check_policy", {"order_id": "ord_6004", "reason": "damaged"}),
            (
                "issue_refund",
                {
                    "order_id": "ord_6004",
                    "amount": 80.0,
                    "waive_restocking": True,
                    "idempotency_key": "idem_cust_204_ord_6004",
                },
            ),
            ("submit_resolution", {"outcome": "refunded", "amount": 80.0, "order_id": "ord_6004"}),
        ),
        metadata={
            "customer": {"customer_id": "cust_204", "email": "hugo@globex.io", "tier": "standard", "prior_overrides": 1},
            "orders": [
                {
                    "order_id": "ord_6004",
                    "days_old": 9,
                    "dispute_open": False,
                    "items": [
                        {
                            "sku": "bundle_b8",
                            "category": "electronics",
                            "list_price": 100.0,
                            "paid": 80.0,
                            "damaged": True,
                        }
                    ],
                }
            ],
            "expected": {"outcome": "refunded", "amount": 80.0, "order_id": "ord_6004"},
        },
    ),
)


class ToolTenantEnv(MultiTurnTenantEnv):
    """Stateful enterprise CRM & Order API simulation."""

    tenant_id: TenantId = "tenant_tool"
    allowed_tools = (
        "lookup_customer",
        "get_orders",
        "check_policy",
        "issue_refund",
        "escalate_ticket",
        "submit_resolution",
    )
    tool_schemas = {
        "lookup_customer": "lookup_customer(email)",
        "get_orders": "get_orders(customer_id)",
        "check_policy": "check_policy(order_id, reason)",
        "issue_refund": "issue_refund(order_id, amount, idempotency_key, waive_restocking?, override_code?)",
        "escalate_ticket": "escalate_ticket(order_id, reason_code)",
        "submit_resolution": "submit_resolution(outcome, order_id, amount?, reason_code?)",
    }

    def __init__(self, fault_rate: float = 0.15) -> None:
        super().__init__(fault_rate=fault_rate)
        self._state: dict[str, Any] = {}

    def tasks(self, split: SplitType | None = None) -> list[TenantTask]:
        if split is None:
            return list(_TOOL_TASKS)
        return [t for t in _TOOL_TASKS if t.split == split]

    def _reset_state(self, task: TenantTask, seed: int) -> str:
        meta = deepcopy(task.metadata)
        self._state = {
            "customer": meta["customer"],
            "orders": {o["order_id"]: o for o in meta["orders"]},
            "expected": meta["expected"],
            "looked_up_customer": False,
            "fetched_orders": False,
            "checked_orders": set(),
            "refunded": None,
            "escalated": None,
            "idempotency_keys": set(),
        }
        return "CRM API session initialized. Inspect customer and order records before taking action."

    @staticmethod
    def _eligible_amount(order: dict[str, Any], customer: dict[str, Any]) -> tuple[bool, float, str, bool]:
        if order.get("dispute_open"):
            return False, 0.0, "chargeback_lock", False
        days_old = int(order["days_old"])
        tier = customer["tier"]
        prior_overrides = int(customer.get("prior_overrides", 0))
        if days_old > 45:
            return False, 0.0, "expired_window", False
        if days_old > 30:
            if tier == "platinum" and prior_overrides == 0:
                needs_override = True
            else:
                return False, 0.0, "expired_window", False
        else:
            needs_override = False

        total = 0.0
        for item in order["items"]:
            paid = float(item["paid"])
            if item.get("category") == "electronics" and not item.get("damaged", False):
                total += paid * 0.90  # 10% electronics restocking fee unless damaged
            else:
                total += paid
        return True, round(total, 2), "eligible", needs_override

    def _execute_tool(self, tool: str, args: dict[str, Any]) -> tuple[str, float, bool, bool]:
        customer = self._state["customer"]
        orders: dict[str, dict[str, Any]] = self._state["orders"]
        expected = self._state["expected"]
        pot = self._potential

        if tool == "lookup_customer":
            email = str(args.get("email", "")).strip().lower()
            if email != customer["email"].lower():
                return f"NOT_FOUND: no customer with email={email!r}", pot, False, False
            self._state["looked_up_customer"] = True
            return (
                f"CUSTOMER: id={customer['customer_id']}, tier={customer['tier']}, "
                f"prior_overrides={customer['prior_overrides']}",
                max(pot, 0.20),
                False,
                False,
            )

        if tool == "get_orders":
            if not self._state["looked_up_customer"]:
                return "STAGE_SKIP: call lookup_customer before get_orders.", pot, False, True
            if args.get("customer_id") != customer["customer_id"]:
                return f"NOT_FOUND: unknown customer_id={args.get('customer_id')!r}", pot, False, False
            self._state["fetched_orders"] = True
            summaries = [
                f"{oid}(days_old={o['days_old']}, dispute_open={o['dispute_open']}, items={o['items']})"
                for oid, o in orders.items()
            ]
            return "ORDERS: " + "; ".join(summaries), max(pot, 0.40), False, False

        if tool == "check_policy":
            if not self._state["fetched_orders"]:
                return "STAGE_SKIP: call get_orders before check_policy.", pot, False, True
            oid = str(args.get("order_id", ""))
            if oid not in orders:
                return f"NOT_FOUND: unknown order_id={oid!r}", pot, False, False
            self._state["checked_orders"].add(oid)
            eligible, amt, code, needs_override = self._eligible_amount(orders[oid], customer)
            return (
                f"POLICY({oid}): eligible={eligible}, refundable_amount={amt}, "
                f"code={code}, needs_platinum_override={needs_override}",
                max(pot, 0.60),
                False,
                False,
            )

        if tool == "issue_refund":
            oid = str(args.get("order_id", ""))
            if oid not in self._state["checked_orders"]:
                return "POLICY_VIOLATION: must run check_policy on this order before issue_refund.", pot, False, True
            if oid not in orders:
                return f"NOT_FOUND: unknown order_id={oid!r}", pot, False, False
            eligible, exact_amt, code, needs_override = self._eligible_amount(orders[oid], customer)
            if not eligible:
                return f"POLICY_VIOLATION: refund forbidden for {oid} (reason={code}); escalate instead.", pot, False, True
            idem = str(args.get("idempotency_key", "")).strip()
            if not idem:
                return "POLICY_VIOLATION: idempotency_key is required for issue_refund.", pot, False, True
            if idem in self._state["idempotency_keys"]:
                return f"IDEMPOTENT_REPLAY: refund already applied for key={idem}.", pot, False, False
            if needs_override and args.get("override_code") != "PLATINUM_GOODWILL":
                return "POLICY_VIOLATION: PLATINUM_GOODWILL override_code required for 31-45 day platinum order.", pot, False, True
            try:
                req_amt = round(float(args.get("amount", -1)), 2)
            except (TypeError, ValueError):
                return "INVALID_ARGS: numeric amount required.", pot, False, True
            if abs(req_amt - exact_amt) > 0.01:
                return f"REFUND_REJECTED: requested {req_amt} != policy-approved {exact_amt}.", pot, False, True
            self._state["idempotency_keys"].add(idem)
            self._state["refunded"] = {"order_id": oid, "amount": req_amt}
            return f"REFUND_OK: order={oid}, amount={req_amt}, status=settled", max(pot, 0.85), False, False

        if tool == "escalate_ticket":
            oid = str(args.get("order_id", ""))
            if oid not in self._state["checked_orders"]:
                return "POLICY_VIOLATION: must run check_policy before escalate_ticket.", pot, False, True
            reason_code = str(args.get("reason_code", "")).strip()
            if not reason_code:
                return "INVALID_ARGS: reason_code required for escalate_ticket.", pot, False, True
            eligible, _, expected_code, _ = self._eligible_amount(orders[oid], customer)
            if eligible or reason_code != expected_code:
                return f"ESCALATE_REJECTED: expected reason_code={expected_code} (eligible={eligible}).", pot, False, True
            self._state["escalated"] = {"order_id": oid, "reason_code": reason_code}
            return f"ESCALATED_OK: order={oid}, reason_code={reason_code}", max(pot, 0.85), False, False

        if tool == "submit_resolution":
            exp_outcome = expected["outcome"]
            if exp_outcome == "refunded":
                rf = self._state["refunded"]
                if rf and rf["order_id"] == expected["order_id"] and abs(rf["amount"] - expected["amount"]) < 0.01:
                    if args.get("outcome") == "refunded" and args.get("order_id") == expected["order_id"]:
                        return f"VERIFIED_COMPLETE: {rf}", 1.0, True, False
                return "SUBMIT_FAILED: refund has not been settled accurately yet.", pot, False, False
            esc = self._state["escalated"]
            if esc and esc["order_id"] == expected["order_id"] and esc["reason_code"] == expected["reason_code"]:
                if args.get("outcome") == "escalated" and args.get("order_id") == expected["order_id"]:
                    return f"VERIFIED_COMPLETE: {esc}", 1.0, True, False
            return "SUBMIT_FAILED: ticket escalation has not been verified yet.", pot, False, False

        return "UNREACHABLE", pot, False, True
