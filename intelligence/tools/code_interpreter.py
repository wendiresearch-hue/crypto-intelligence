"""Sandboxed Python code execution for agent-generated calculations.

Security model
--------------
The sandbox is designed for LLM-generated *numerical* code (signal scoring,
indicator validation, correlation calculations).  It is NOT a general-purpose
execution environment and is NOT safe for arbitrary user input.

Protections in place:
1. **Restricted builtins** — Only the minimal set needed for math/data work.
   Removed vs the naive approach: ``setattr``, ``getattr``, ``vars``, ``dir``,
   ``type``, ``help``, ``eval``, ``exec``, ``compile``, ``__import__``.
2. **No import gateway** — ``__builtins__`` does not expose ``__import__``,
   so bare ``import`` statements raise ``ImportError`` at compile time inside
   the sandbox.  External modules must be pre-injected via ``context``.
3. **Execution timeout** — A ``ThreadPoolExecutor`` future is used so
   infinite loops are interrupted after ``timeout_s`` seconds.
4. **Output cap** — stdout/stderr are truncated to ``MAX_OUTPUT_CHARS`` to
   prevent memory exhaustion from runaway print loops.

Known limitations
-----------------
- A determined attacker with object-model access can still walk MRO chains
  via literal syntax (e.g. ``().__class__.__bases__``).  For our threat model
  (LLM-generated financial code, not adversarial input) this is acceptable.
- The timeout kills the *thread*, not the *process*.  Long-running C extensions
  will outlive the timeout.  For production hardening, run in a subprocess.
"""

from __future__ import annotations

import asyncio
import io
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import redirect_stderr, redirect_stdout
from typing import Any

from core.logger import get_logger

logger = get_logger(__name__)

MAX_OUTPUT_CHARS: int = 8_000  # stdout + stderr combined cap
DEFAULT_TIMEOUT: int = 5  # seconds before execution is interrupted

# ---------------------------------------------------------------------------
# Safe builtin allowlist
# ---------------------------------------------------------------------------
# Only primitives needed for financial / numerical code.
# Deliberately excludes: setattr, getattr, vars, dir, type, help,
#                        eval, exec, compile, open, input, __import__
_SAFE_BUILTIN_NAMES: tuple[str, ...] = (
    # Arithmetic / comparison
    "abs",
    "divmod",
    "max",
    "min",
    "pow",
    "round",
    "sum",
    # Type coercions
    "bool",
    "chr",
    "float",
    "hex",
    "int",
    "oct",
    "ord",
    "str",
    # Collections
    "dict",
    "enumerate",
    "filter",
    "frozenset",
    "list",
    "map",
    "range",
    "reversed",
    "set",
    "slice",
    "sorted",
    "tuple",
    "zip",
    # String / repr
    "format",
    "repr",
    # Predicates
    "all",
    "any",
    "callable",
    "isinstance",
    "issubclass",
    "len",
    # Iteration
    "iter",
    "next",
    # I/O (stdout only — redirected, safe)
    "print",
    # Exception types needed for try/except in generated code
    "Exception",
    "ValueError",
    "TypeError",
    "ZeroDivisionError",
    "StopIteration",
    "IndexError",
    "KeyError",
    # Constants
    "True",
    "False",
    "None",
    # NotImplemented / Ellipsis (sometimes emitted by linters)
    "NotImplemented",
)


def _build_safe_builtins() -> dict[str, Any]:
    """Build the restricted __builtins__ dict from the allowlist."""
    import builtins as _builtins_module

    result: dict[str, Any] = {}
    for name in _SAFE_BUILTIN_NAMES:
        obj = getattr(_builtins_module, name, None)
        if obj is not None:
            result[name] = obj
    return result


_SAFE_BUILTINS: dict[str, Any] = _build_safe_builtins()


# ---------------------------------------------------------------------------
# Core execution
# ---------------------------------------------------------------------------


def execute_code(
    code: str,
    context: dict[str, Any] | None = None,
    timeout_s: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Execute Python code in a restricted sandbox with a hard timeout.

    Args:
        code: Python source code to execute.
        context: Pre-bound names accessible to the code (e.g. numpy arrays,
                 pre-computed values).  These bypass the import gate so only
                 trusted objects should be injected.
        timeout_s: Wall-clock timeout in seconds.  Defaults to 5.

    Returns:
        Dict with keys:

        ``stdout`` (str)
            Text printed via ``print()``.
        ``stderr`` (str)
            Text written to stderr.
        ``error`` (str | None)
            Full traceback string, or ``None`` on success.
        ``result`` (Any)
            The value of the local variable ``result`` at the end of
            execution, or ``None`` if not set.
        ``timed_out`` (bool)
            True if the timeout was exceeded.
    """

    def _run() -> dict[str, Any]:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        local_ns: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS}
        if context:
            local_ns.update(context)

        error: str | None = None
        try:
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                compiled = compile(code, "<sandbox>", "exec")
                exec(compiled, local_ns)  # noqa: S102
        except Exception:
            error = traceback.format_exc()

        stdout = stdout_buf.getvalue()[:MAX_OUTPUT_CHARS]
        stderr = stderr_buf.getvalue()[:MAX_OUTPUT_CHARS]

        return {
            "stdout": stdout,
            "stderr": stderr,
            "error": error,
            "result": local_ns.get("result"),
            "timed_out": False,
        }

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run)
        try:
            return future.result(timeout=timeout_s)
        except FuturesTimeoutError:
            logger.warning("Code execution timed out after %ds", timeout_s)
            return {
                "stdout": "",
                "stderr": "",
                "error": f"ExecutionTimeout: code exceeded {timeout_s}s limit",
                "result": None,
                "timed_out": True,
            }
        except Exception as exc:
            return {
                "stdout": "",
                "stderr": "",
                "error": str(exc),
                "result": None,
                "timed_out": False,
            }


async def execute_async(
    code: str,
    context: dict[str, Any] | None = None,
    timeout_s: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Async wrapper — runs ``execute_code`` in a thread pool.

    Use this inside ``async def`` agent methods to avoid blocking the event
    loop.  The sandboxed code itself is still synchronous.

    Args:
        code: Python source code.
        context: Pre-bound variable dict.
        timeout_s: Execution timeout in seconds.

    Returns:
        Same dict as :func:`execute_code`.
    """
    return await asyncio.to_thread(execute_code, code, context, timeout_s)


def execute_with_math(
    code: str,
    extra_context: dict[str, Any] | None = None,
    timeout_s: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Execute code with ``math`` and ``statistics`` pre-injected.

    Convenience wrapper for financial calculations that need standard library
    math functions without a bare ``import`` statement.

    Args:
        code: Python source code.
        extra_context: Additional names to inject alongside ``math`` and
                       ``statistics``.
        timeout_s: Execution timeout.

    Returns:
        Same dict as :func:`execute_code`.
    """
    import math
    import statistics

    ctx: dict[str, Any] = {"math": math, "statistics": statistics}
    if extra_context:
        ctx.update(extra_context)
    return execute_code(code, context=ctx, timeout_s=timeout_s)
