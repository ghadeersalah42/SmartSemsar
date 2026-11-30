"""R4.3.2 Data isolation through the agent: كل عميل يشوف جلسته هو بس.

الطبقات (من غير ما نعدّل كود حد تاني):
  1. الشات: input_guard بيمنع طلبات بيانات عملاء تانيين ("آخر عميل كان عايز إيه؟")، وoutput_guard.mask_other_clients
     بيخفي أي اسم / رقم / إيميل مش بتاع العميل نفسه لو عدّى في رد.
  2. الـ ID: الجلسة بتتفتح بـ UUID عشوائي بس (valid_session_id)، فاسم متخمّن ("1"، "persist_thread_102") مبيفتحش جلسة حد تاني.
     الـ checkpoints والـ chat history والـ safety gate كلهم بالـ thread_id ده.
  3. الأدوات: كل node ليه allowlist (ToolRegistry). أداة قراية مواعيد التقويم (get_upcoming_events، فيها أسامي وأرقام
     عملاء) مش في allowlist أي node في الشات. والتقرير بيتبعت على chat_id الجلسة نفسها بس.
  4. البحث (retrieval): الـ index فيه إعلانات شقق بس، مفيهوش بيانات عملاء.
"""
from __future__ import annotations

import re
import uuid
from typing import Any, Optional

# الأدوات اللي بترجع بيانات عملاء: ممنوع تبقى في allowlist أي node بيرد على عميل
CLIENT_DATA_TOOLS = ("get_upcoming_events", "list_bookings", "get_customer", "chat_history")

_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def valid_session_id(value: Any) -> bool:
    """True بس لو UUID4 (اللي الأبلكيشن نفسه بيعمله). 122 bit عشوائي: مينفعش يتخمّن"""
    if not isinstance(value, str):
        return False
    v = value.strip().lower()
    if not _UUID.match(v):
        return False
    try:
        return uuid.UUID(v).version == 4
    except ValueError:
        return False


def client_data_tools_exposed(registry: Optional[Any] = None) -> dict:
    """{node: [أداة بيانات عملاء في الـ allowlist بتاعه]}، المفروض يرجع فاضي"""
    from backend.schema.node_contracts import tool_registry
    reg = registry or tool_registry
    exposed = {}
    for node, allowed in getattr(reg, "_node_allowlists", {}).items():
        bad = sorted(set(allowed) & set(CLIENT_DATA_TOOLS))
        if bad:
            exposed[node] = bad
    return exposed
