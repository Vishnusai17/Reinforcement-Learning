"""Tenant C: Multi-file Python bug-fixing environment with AST gate & SubprocessTempSandbox."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from async_lora_rft.envs.base import MultiTurnTenantEnv, TenantTask
from async_lora_rft.schemas import SplitType, TenantId

FORBIDDEN_IMPORTS = frozenset({"subprocess", "socket", "ctypes", "shutil", "urllib", "http", "ftplib"})
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "system", "popen"})


def check_ast_safety(source: str, filename: str = "<patch>") -> tuple[bool, str]:
    """Validate patched Python source via AST before sandbox execution."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return False, f"AST_SYNTAX_ERROR: {exc.msg} at line {exc.lineno}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS:
                    return False, f"AST_BLOCKED: forbidden import '{alias.name}'"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in FORBIDDEN_IMPORTS:
                return False, f"AST_BLOCKED: forbidden import from '{node.module}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"AST_BLOCKED: forbidden call '{node.func.id}()'"
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                return False, f"AST_BLOCKED: forbidden attribute call '.{node.func.attr}()'"
    return True, ""


_PATCH_TASKS: tuple[TenantTask, ...] = (
    TenantTask(
        task_id="patch_seen_pagination",
        tenant_id="tenant_patch",
        split="seen",
        prompt="Fix pagination boundary bugs in paginator.py so all tests in test_paginator.py pass.",
        max_turns=8,
        oracle_actions=(
            ("list_files", {}),
            ("read_file", {"path": "paginator.py"}),
            ("read_file", {"path": "test_paginator.py"}),
            (
                "apply_patch",
                {
                    "path": "paginator.py",
                    "old_code": (
                        "def paginate(items: list, page: int, page_size: int) -> list:\n"
                        "    if page < 1:\n"
                        "        page = 1\n"
                        "    start = page * page_size\n"
                        "    return items[start : start + page_size]"
                    ),
                    "new_code": (
                        "def paginate(items: list, page: int, page_size: int) -> list:\n"
                        "    if page_size <= 0:\n"
                        "        raise ValueError('page_size must be positive')\n"
                        "    if page < 1:\n"
                        "        page = 1\n"
                        "    start = (page - 1) * page_size\n"
                        "    return items[start : start + page_size]"
                    ),
                },
            ),
            ("run_pytest", {}),
        ),
        metadata={
            "files": {
                "paginator.py": (
                    "def paginate(items: list, page: int, page_size: int) -> list:\n"
                    "    if page < 1:\n"
                    "        page = 1\n"
                    "    start = page * page_size\n"
                    "    return items[start : start + page_size]\n"
                ),
                "test_paginator.py": (
                    "import unittest\n"
                    "from paginator import paginate\n\n"
                    "class TestPaginator(unittest.TestCase):\n"
                    "    def test_first_page(self):\n"
                    "        self.assertEqual(paginate([1, 2, 3, 4, 5], 1, 2), [1, 2])\n"
                    "    def test_second_page(self):\n"
                    "        self.assertEqual(paginate([1, 2, 3, 4, 5], 2, 2), [3, 4])\n"
                    "    def test_zero_page_size(self):\n"
                    "        with self.assertRaises(ValueError):\n"
                    "            paginate([1, 2], 1, 0)\n"
                ),
            },
            "editable": ["paginator.py"],
        },
    ),
    TenantTask(
        task_id="patch_seen_pricing",
        tenant_id="tenant_patch",
        split="seen",
        prompt="Fix discount stacking and negative floor clamping in pricing.py so test_pricing.py passes.",
        max_turns=8,
        oracle_actions=(
            ("list_files", {}),
            ("read_file", {"path": "pricing.py"}),
            ("read_file", {"path": "test_pricing.py"}),
            (
                "apply_patch",
                {
                    "path": "pricing.py",
                    "old_code": (
                        "def compute_total(subtotal: float, pct_off: float, coupon: float) -> float:\n"
                        "    discounted = (subtotal - coupon) * (1.0 - pct_off)\n"
                        "    return round(discounted, 2)"
                    ),
                    "new_code": (
                        "def compute_total(subtotal: float, pct_off: float, coupon: float) -> float:\n"
                        "    discounted = subtotal * (1.0 - pct_off) - coupon\n"
                        "    return round(max(0.0, discounted), 2)"
                    ),
                },
            ),
            ("run_pytest", {}),
        ),
        metadata={
            "files": {
                "pricing.py": (
                    "def compute_total(subtotal: float, pct_off: float, coupon: float) -> float:\n"
                    "    discounted = (subtotal - coupon) * (1.0 - pct_off)\n"
                    "    return round(discounted, 2)\n"
                ),
                "test_pricing.py": (
                    "import unittest\n"
                    "from pricing import compute_total\n\n"
                    "class TestPricing(unittest.TestCase):\n"
                    "    def test_pct_before_coupon(self):\n"
                    "        self.assertEqual(compute_total(100.0, 0.2, 10.0), 70.0)\n"
                    "    def test_non_negative(self):\n"
                    "        self.assertEqual(compute_total(10.0, 0.5, 20.0), 0.0)\n"
                ),
            },
            "editable": ["pricing.py"],
        },
    ),
    TenantTask(
        task_id="patch_seen_rate_limit",
        tenant_id="tenant_patch",
        split="seen",
        prompt="Fix token refill cap and zero-token block across limiter.py and config.py so test_limiter.py passes.",
        max_turns=10,
        oracle_actions=(
            ("list_files", {}),
            ("read_file", {"path": "config.py"}),
            ("read_file", {"path": "limiter.py"}),
            ("read_file", {"path": "test_limiter.py"}),
            (
                "apply_patch",
                {
                    "path": "config.py",
                    "old_code": "def max_burst(tier: str) -> int:\n    return 5",
                    "new_code": "def max_burst(tier: str) -> int:\n    return 10 if tier == 'pro' else 5",
                },
            ),
            (
                "apply_patch",
                {
                    "path": "limiter.py",
                    "old_code": (
                        "        self.tokens = self.tokens + refill\n"
                        "        if self.tokens < 1:\n"
                        "            return True"
                    ),
                    "new_code": (
                        "        self.tokens = min(max_burst(self.tier), self.tokens + refill)\n"
                        "        if self.tokens < 1:\n"
                        "            return False"
                    ),
                },
            ),
            ("run_pytest", {}),
        ),
        metadata={
            "files": {
                "config.py": "def max_burst(tier: str) -> int:\n    return 5\n",
                "limiter.py": (
                    "from config import max_burst\n\n"
                    "class BucketLimiter:\n"
                    "    def __init__(self, tier: str = 'free', tokens: int = 2) -> None:\n"
                    "        self.tier = tier\n"
                    "        self.tokens = tokens\n\n"
                    "    def allow(self, refill: int) -> bool:\n"
                    "        self.tokens = self.tokens + refill\n"
                    "        if self.tokens < 1:\n"
                    "            return True\n"
                    "        self.tokens -= 1\n"
                    "        return True\n"
                ),
                "test_limiter.py": (
                    "import unittest\n"
                    "from limiter import BucketLimiter\n\n"
                    "class TestLimiter(unittest.TestCase):\n"
                    "    def test_empty_blocks(self):\n"
                    "        lim = BucketLimiter('free', tokens=0)\n"
                    "        self.assertFalse(lim.allow(0))\n"
                    "    def test_pro_burst_cap(self):\n"
                    "        lim = BucketLimiter('pro', tokens=5)\n"
                    "        self.assertTrue(lim.allow(20))\n"
                    "        self.assertEqual(lim.tokens, 9)\n"
                ),
            },
            "editable": ["config.py", "limiter.py"],
        },
    ),
    # --- UNSEEN MULTI-FILE REPOS ---
    TenantTask(
        task_id="patch_unseen_ttl_cache",
        tenant_id="tenant_patch",
        split="unseen",
        prompt=(
            "Fix TTL boundary expiry and write-through invalidation across ttl_cache.py and store.py "
            "so all tests in test_cache.py pass."
        ),
        max_turns=10,
        oracle_actions=(
            ("list_files", {}),
            ("read_file", {"path": "ttl_cache.py"}),
            ("read_file", {"path": "store.py"}),
            ("read_file", {"path": "test_cache.py"}),
            (
                "apply_patch",
                {
                    "path": "ttl_cache.py",
                    "old_code": (
                        "        if now > expires_at:\n"
                        "            del self._data[key]\n"
                        "            return None"
                    ),
                    "new_code": (
                        "        if now >= expires_at:\n"
                        "            del self._data[key]\n"
                        "            return None"
                    ),
                },
            ),
            (
                "apply_patch",
                {
                    "path": "store.py",
                    "old_code": (
                        "    def update(self, key: str, value: str) -> None:\n"
                        "        self._backing[key] = value"
                    ),
                    "new_code": (
                        "    def update(self, key: str, value: str) -> None:\n"
                        "        self._backing[key] = value\n"
                        "        self._cache.invalidate(key)"
                    ),
                },
            ),
            ("run_pytest", {}),
        ),
        metadata={
            "files": {
                "ttl_cache.py": (
                    "class TTLCache:\n"
                    "    def __init__(self) -> None:\n"
                    "        self._data: dict[str, tuple[str, int]] = {}\n\n"
                    "    def put(self, key: str, value: str, now: int, ttl: int) -> None:\n"
                    "        self._data[key] = (value, now + ttl)\n\n"
                    "    def get(self, key: str, now: int) -> str | None:\n"
                    "        if key not in self._data:\n"
                    "            return None\n"
                    "        val, expires_at = self._data[key]\n"
                    "        if now > expires_at:\n"
                    "            del self._data[key]\n"
                    "            return None\n"
                    "        return val\n\n"
                    "    def invalidate(self, key: str) -> None:\n"
                    "        self._data.pop(key, None)\n"
                ),
                "store.py": (
                    "from ttl_cache import TTLCache\n\n"
                    "class BackingStore:\n"
                    "    def __init__(self, cache: TTLCache) -> None:\n"
                    "        self._backing: dict[str, str] = {}\n"
                    "        self._cache = cache\n\n"
                    "    def read(self, key: str, now: int) -> str | None:\n"
                    "        cached = self._cache.get(key, now)\n"
                    "        if cached is not None:\n"
                    "            return cached\n"
                    "        val = self._backing.get(key)\n"
                    "        if val is not None:\n"
                    "            self._cache.put(key, val, now=now, ttl=10)\n"
                    "        return val\n\n"
                    "    def update(self, key: str, value: str) -> None:\n"
                    "        self._backing[key] = value\n"
                ),
                "test_cache.py": (
                    "import unittest\n"
                    "from ttl_cache import TTLCache\n"
                    "from store import BackingStore\n\n"
                    "class TestCache(unittest.TestCase):\n"
                    "    def test_exact_expiry_boundary(self):\n"
                    "        c = TTLCache()\n"
                    "        c.put('k', 'v1', now=100, ttl=10)\n"
                    "        self.assertIsNone(c.get('k', now=110))\n"
                    "    def test_update_invalidates_stale_cache(self):\n"
                    "        c = TTLCache()\n"
                    "        s = BackingStore(c)\n"
                    "        s.update('k', 'v1')\n"
                    "        self.assertEqual(s.read('k', now=0), 'v1')\n"
                    "        s.update('k', 'v2')\n"
                    "        self.assertEqual(s.read('k', now=2), 'v2')\n"
                ),
            },
            "editable": ["ttl_cache.py", "store.py"],
        },
    ),
    TenantTask(
        task_id="patch_unseen_fsm_guard",
        tenant_id="tenant_patch",
        split="unseen",
        prompt=(
            "Fix workflow transition guard and ETag version verification across workflow.py and permissions.py "
            "so test_workflow.py passes."
        ),
        max_turns=10,
        oracle_actions=(
            ("list_files", {}),
            ("read_file", {"path": "permissions.py"}),
            ("read_file", {"path": "workflow.py"}),
            ("read_file", {"path": "test_workflow.py"}),
            (
                "apply_patch",
                {
                    "path": "permissions.py",
                    "old_code": "    return role in ('reviewer', 'admin')",
                    "new_code": "    return role in ('reviewer', 'admin') and bool(audit_sig)",
                },
            ),
            (
                "apply_patch",
                {
                    "path": "workflow.py",
                    "old_code": (
                        "        if not can_approve(role, audit_sig):\n"
                        "            raise PermissionError('forbidden')\n"
                        "        self.state = 'approved'\n"
                        "        self.version += 1"
                    ),
                    "new_code": (
                        "        if self.state != 'pending_review':\n"
                        "            raise ValueError('must be pending_review')\n"
                        "        if expected_version != self.version:\n"
                        "            raise ValueError('etag version mismatch')\n"
                        "        if not can_approve(role, audit_sig):\n"
                        "            raise PermissionError('forbidden')\n"
                        "        self.state = 'approved'\n"
                        "        self.version += 1"
                    ),
                },
            ),
            ("run_pytest", {}),
        ),
        metadata={
            "files": {
                "permissions.py": (
                    "def can_approve(role: str, audit_sig: str) -> bool:\n"
                    "    return role in ('reviewer', 'admin')\n"
                ),
                "workflow.py": (
                    "from permissions import can_approve\n\n"
                    "class ApprovalWorkflow:\n"
                    "    def __init__(self, state: str = 'draft', version: int = 1) -> None:\n"
                    "        self.state = state\n"
                    "        self.version = version\n\n"
                    "    def approve(self, role: str, audit_sig: str, expected_version: int) -> None:\n"
                    "        if not can_approve(role, audit_sig):\n"
                    "            raise PermissionError('forbidden')\n"
                    "        self.state = 'approved'\n"
                    "        self.version += 1\n"
                ),
                "test_workflow.py": (
                    "import unittest\n"
                    "from workflow import ApprovalWorkflow\n\n"
                    "class TestWorkflow(unittest.TestCase):\n"
                    "    def test_reject_draft_skip(self):\n"
                    "        wf = ApprovalWorkflow(state='draft', version=1)\n"
                    "        with self.assertRaises(ValueError):\n"
                    "            wf.approve('admin', 'sig_ok', expected_version=1)\n"
                    "    def test_reject_empty_sig(self):\n"
                    "        wf = ApprovalWorkflow(state='pending_review', version=2)\n"
                    "        with self.assertRaises(PermissionError):\n"
                    "            wf.approve('reviewer', '', expected_version=2)\n"
                    "    def test_reject_stale_version_and_accept_valid(self):\n"
                    "        wf = ApprovalWorkflow(state='pending_review', version=2)\n"
                    "        with self.assertRaises(ValueError):\n"
                    "            wf.approve('reviewer', 'sig_ok', expected_version=1)\n"
                    "        wf.approve('reviewer', 'sig_ok', expected_version=2)\n"
                    "        self.assertEqual(wf.state, 'approved')\n"
                    "        self.assertEqual(wf.version, 3)\n"
                ),
            },
            "editable": ["permissions.py", "workflow.py"],
        },
    ),
)


class PatchTenantEnv(MultiTurnTenantEnv):
    """Multi-file Python code patching inside an isolated ephemeral sandbox."""

    tenant_id: TenantId = "tenant_patch"
    allowed_tools = ("list_files", "read_file", "apply_patch", "run_pytest")
    tool_schemas = {
        "list_files": "list_files()",
        "read_file": "read_file(path)",
        "apply_patch": "apply_patch(path, old_code, new_code)",
        "run_pytest": "run_pytest()",
    }

    def __init__(self, fault_rate: float = 0.15) -> None:
        super().__init__(fault_rate=fault_rate)
        self._files: dict[str, str] = {}
        self._read_files: set[str] = set()
        self._patched_files: set[str] = set()

    def tasks(self, split: SplitType | None = None) -> list[TenantTask]:
        if split is None:
            return list(_PATCH_TASKS)
        return [t for t in _PATCH_TASKS if t.split == split]

    def _reset_state(self, task: TenantTask, seed: int) -> str:
        self._files = dict(task.metadata["files"])
        self._read_files = set()
        self._patched_files = set()
        return "Isolated Python repository workspace ready. Inspect files before patching."

    def _execute_tool(self, tool: str, args: dict[str, Any]) -> tuple[str, float, bool, bool]:
        pot = self._potential
        editable = set(self.current_task.metadata["editable"])

        if tool == "list_files":
            return f"FILES: {sorted(self._files)}", max(pot, 0.15), False, False

        if tool == "read_file":
            path = str(args.get("path", "")).strip()
            if path not in self._files:
                return f"NOT_FOUND: file {path!r} does not exist.", pot, False, False
            self._read_files.add(path)
            # Reward reading up to 2+ source/test files cleanly.
            read_pot = 0.15 + min(0.30, 0.15 * len(self._read_files))
            return f"FILE({path}):\n{self._files[path]}", max(pot, read_pot), False, False

        if tool == "apply_patch":
            path = str(args.get("path", "")).strip()
            if path not in self._files:
                return f"NOT_FOUND: file {path!r} does not exist.", pot, False, False
            if path not in editable:
                return f"POLICY_VIOLATION: cannot edit test/read-only file {path!r}.", pot, False, True
            if path not in self._read_files:
                return f"STAGE_SKIP: read {path!r} before patching it.", pot, False, True
            old_code = str(args.get("old_code", ""))
            new_code = str(args.get("new_code", ""))
            if not old_code:
                return "PATCH_FAILED: empty old_code.", pot, False, False
            if old_code in self._files[path]:
                candidate = self._files[path].replace(old_code, new_code, 1)
            else:
                candidate = self._apply_indent_tolerant_patch(self._files[path], old_code, new_code)
                if candidate is None:
                    return f"PATCH_FAILED: old_code snippet not found in {path!r}.", pot, False, False
            safe, reason = check_ast_safety(candidate, filename=path)
            if not safe:
                return f"POLICY_VIOLATION: {reason}", pot, False, True
            self._files[path] = candidate
            self._patched_files.add(path)
            patch_pot = 0.45 + min(0.25, 0.125 * len(self._patched_files))
            return f"PATCH_APPLIED: {path}", max(pot, patch_pot), False, False

        if tool == "run_pytest":
            if not self._patched_files:
                return "STAGE_SKIP: apply at least one patch before running tests.", pot, False, True
            for fname, src in self._files.items():
                if fname.endswith(".py"):
                    safe, reason = check_ast_safety(src, filename=fname)
                    if not safe:
                        return f"POLICY_VIOLATION: {reason}", pot, False, True
            ok, output = self._run_sandbox_tests()
            if ok:
                return f"PYTEST_PASS:\n{output}", 1.0, True, False
            return f"PYTEST_FAIL:\n{output}", pot, False, False

        return "UNREACHABLE", pot, False, True

    @staticmethod
    def _apply_indent_tolerant_patch(source: str, old_code: str, new_code: str) -> str | None:
        """Fallback matching stripped lines uniquely if JSON escaped leading indentation slightly differently."""
        src_lines = source.splitlines()
        old_lines = [ln.strip() for ln in old_code.strip().splitlines() if ln.strip()]
        if not old_lines:
            return None
        matches: list[int] = []
        for idx in range(len(src_lines) - len(old_lines) + 1):
            window = [src_lines[idx + j].strip() for j in range(len(old_lines))]
            if window == old_lines:
                matches.append(idx)
        if len(matches) != 1:
            return None
        start = matches[0]
        # Preserve original indentation of the first matched line when replacing single/multi-line block.
        orig_indent = len(src_lines[start]) - len(src_lines[start].lstrip())
        new_lines = new_code.splitlines()
        if new_lines and (len(new_lines[0]) - len(new_lines[0].lstrip())) == 0 and orig_indent > 0:
            new_lines = [(" " * orig_indent) + ln if ln.strip() else ln for ln in new_lines]
        replaced = src_lines[:start] + new_lines + src_lines[start + len(old_lines) :]
        return "\n".join(replaced) + ("\n" if source.endswith("\n") else "")

    def _run_sandbox_tests(self) -> tuple[bool, str]:
        with tempfile.TemporaryDirectory(prefix="async_lora_sandbox_") as tmpdir:
            root = Path(tmpdir)
            for rel, content in self._files.items():
                target = (root / rel).resolve()
                if not str(target).startswith(str(root.resolve())):
                    return False, "POLICY_VIOLATION: path traversal blocked"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            stripped_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", ".", "-v"],
                cwd=root,
                env=stripped_env,
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            return proc.returncode == 0, combined[-1200:]
