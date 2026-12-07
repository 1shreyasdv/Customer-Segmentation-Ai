"""LLM layer: Claude writes business insights and answers questions about the segments.

Privacy by design: only aggregated segment statistics are sent to the model, never raw customer rows.
Without ANTHROPIC_API_KEY (or if the API call fails) the app falls back to rule-based text so every
feature still works offline.
"""
import json
import re
from typing import Any, Dict, List

from config import settings

KPI_BY_KEY = {
    "premium": "Retention rate and average order value",
    "untapped": "Conversion rate of targeted offers",
    "enthusiast": "Repeat purchase rate",
    "budget": "Promotion redemption rate",
    "active": "Basket size and cross-sell rate",
    "dormant": "Reactivation rate",
    "mainstream": "Purchase frequency",
    "generic": "Segment revenue growth",
}
RISK_BY_KEY = {
    "premium": "Over-discounting can erode margins on customers who would buy anyway.",
    "untapped": "High earners may be buying elsewhere; weak offers will be ignored.",
    "enthusiast": "Heavy spending on a lower income may lead to churn if offers feel pushy.",
    "budget": "Price-led messaging can train customers to wait for sales.",
    "active": "Engagement may plateau without fresh incentives.",
    "dormant": "Without action these customers are likely to churn for good.",
    "mainstream": "Large but undifferentiated; generic campaigns bring modest returns.",
    "generic": "Interpret traits carefully; the segment name is auto-generated.",
}

INSIGHT_SYSTEM = (
    "You are a senior marketing data analyst. You receive aggregated statistics of customer segments "
    "produced by a clustering model. Use only the numbers provided; never invent figures. "
    "Reply with ONE JSON object and nothing else, using exactly this schema: "
    '{"executive_summary": "3-4 sentences", '
    '"segments": [{"id": <int from input>, "headline": "short punchy line", "persona": "1-2 sentences", '
    '"tactics": ["3 concrete marketing actions"], "channel": "best channel", "kpi": "one KPI to track", '
    '"risk": "one risk"}], '
    '"quick_wins": ["3-4 actions to do this week"], "caveats": ["1-3 data or model limitations"]}'
)

CHAT_SYSTEM = (
    "You are the analyst assistant inside SegmentAI, a customer segmentation tool. "
    "Answer questions using ONLY the segment statistics below. If the data cannot answer a question, "
    "say so plainly. Be concise (under 150 words unless asked for more) and practical. "
    "Mention segment names and real numbers where helpful.\n\nSEGMENT DATA:\n"
)


def ai_enabled() -> bool:
    return bool(settings.ANTHROPIC_API_KEY)


_client = None


def _get_client():
    global _client
    if _client is None:
        from anthropic import Anthropic
        _client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    return _client


def build_context(result: Dict[str, Any]) -> Dict[str, Any]:
    """Compact, anonymised summary of an analysis."""
    dq = result.get("data_quality", {})
    return {
        "dataset": {
            "file": result["filename"], "customers": result["total_customers"],
            "features": result.get("features_used", []), "clusters": result["optimal_k"],
            "silhouette": result["silhouette"],
        },
        "segments": [{
            "id": s["id"], "name": s["name"], "type": s.get("key", "generic"), "customers": s["count"],
            "share_pct": s["percentage"], "value_share_pct": s.get("value_share"),
            "priority": s.get("priority"), "average_values": s["avg_features"],
            "traits": s.get("traits", []), "default_strategy": s["strategy"],
        } for s in result["segments"]],
        "algorithm_comparison": result.get("model_comparison", []),
        "data_quality": {k: dq.get(k) for k in ("rows", "missing_cells_filled", "duplicate_rows")},
    }


def _extract_json(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("Model reply contained no JSON")
    return json.loads(m.group(0))


def _text_of(message) -> str:
    return "".join(b.text for b in message.content if getattr(b, "type", "") == "text")


# ───────────────────────────── insights ─────────────────────────────

def _fallback_insights(ctx: Dict[str, Any], note: str) -> Dict[str, Any]:
    segs = ctx["segments"]
    top = max(segs, key=lambda s: s["value_share_pct"] if s["value_share_pct"] is not None else s["share_pct"])
    biggest = max(segs, key=lambda s: s["customers"])
    summary = (
        f"The {ctx['dataset']['customers']:,} customers in {ctx['dataset']['file']} fall into {len(segs)} segments "
        f"(silhouette {ctx['dataset']['silhouette']:.2f}). The largest group is {biggest['name']} "
        f"({biggest['share_pct']}% of customers). {top['name']} carries the most commercial weight"
        + (f" with {top['value_share_pct']}% of total value." if top["value_share_pct"] is not None else ".")
    )
    return {
        "executive_summary": summary,
        "segments": [{
            "id": s["id"],
            "headline": f"{s['name']}: {s['share_pct']}% of customers",
            "persona": "; ".join(s["traits"]) + ".",
            "tactics": [t.strip()[:1].upper() + t.strip()[1:] for t in s["default_strategy"].replace(" and ", ", ").split(",") if t.strip()][:3],
            "channel": "Email and in-app messaging",
            "kpi": KPI_BY_KEY.get(s["type"], KPI_BY_KEY["generic"]),
            "risk": RISK_BY_KEY.get(s["type"], RISK_BY_KEY["generic"]),
        } for s in segs],
        "quick_wins": [
            f"Launch a pilot campaign for {top['name']}.",
            f"Send a re-engagement message to the lowest-activity segment.",
            "Track conversion per segment for four weeks before scaling.",
        ],
        "caveats": ["Segments describe patterns in this file only; validate with an A/B test before large spend."],
        "source": "rule-based", "note": note,
    }


def _normalise_insights(data: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    fallback = _fallback_insights(ctx, "")
    by_id = {int(s.get("id", -1)): s for s in data.get("segments", []) if isinstance(s, dict)}
    segs = []
    for fb in fallback["segments"]:
        s = by_id.get(fb["id"], {})
        segs.append({
            "id": fb["id"],
            "headline": str(s.get("headline") or fb["headline"]),
            "persona": str(s.get("persona") or fb["persona"]),
            "tactics": [str(t) for t in (s.get("tactics") or fb["tactics"])][:5],
            "channel": str(s.get("channel") or fb["channel"]),
            "kpi": str(s.get("kpi") or fb["kpi"]),
            "risk": str(s.get("risk") or fb["risk"]),
        })
    return {
        "executive_summary": str(data.get("executive_summary") or fallback["executive_summary"]),
        "segments": segs,
        "quick_wins": [str(x) for x in (data.get("quick_wins") or fallback["quick_wins"])][:5],
        "caveats": [str(x) for x in (data.get("caveats") or fallback["caveats"])][:4],
    }


def generate_insights(ctx: Dict[str, Any]) -> Dict[str, Any]:
    if not ai_enabled():
        return _fallback_insights(ctx, "No ANTHROPIC_API_KEY set: showing rule-based insights.")
    try:
        msg = _get_client().messages.create(
            model=settings.ANTHROPIC_MODEL, max_tokens=2500, system=INSIGHT_SYSTEM,
            messages=[{"role": "user", "content": "Segment statistics (JSON):\n" + json.dumps(ctx) +
                       "\n\nReturn the JSON object now."}],
        )
        data = _normalise_insights(_extract_json(_text_of(msg)), ctx)
        data.update(source="claude", model=settings.ANTHROPIC_MODEL, note="")
        return data
    except Exception as exc:  # network error, bad key, malformed JSON...
        return _fallback_insights(ctx, f"Claude request failed ({type(exc).__name__}); showing rule-based insights.")


# ───────────────────────────── chat ─────────────────────────────

def _fallback_chat(message: str, ctx: Dict[str, Any]) -> str:
    q, segs = message.lower(), ctx["segments"]
    named = next((s for s in segs if s["name"].lower() in q), None)
    if named:
        body = f"{named['name']}: {named['customers']:,} customers ({named['share_pct']}%). " + "; ".join(named["traits"]) + \
               f". Suggested approach: {named['default_strategy']}."
    elif any(w in q for w in ("largest", "biggest", "most customers")):
        s = max(segs, key=lambda x: x["customers"])
        body = f"The largest segment is {s['name']} with {s['customers']:,} customers ({s['share_pct']}%)."
    elif any(w in q for w in ("value", "revenue", "priorit", "best", "important", "focus")):
        s = max(segs, key=lambda x: x["value_share_pct"] if x["value_share_pct"] is not None else x["share_pct"])
        body = f"{s['name']} has the highest commercial weight. Suggested approach: {s['default_strategy']}."
    else:
        body = "Segments found: " + "; ".join(f"{s['name']} ({s['share_pct']}%)" for s in segs) + "."
    return body + "\n\n(Offline mode: add ANTHROPIC_API_KEY to backend/.env for full AI answers.)"


def chat(message: str, ctx: Dict[str, Any], history: List[Dict[str, str]]) -> Dict[str, str]:
    if not ai_enabled():
        return {"answer": _fallback_chat(message, ctx), "source": "rule-based"}
    clean = [{"role": h["role"], "content": h["content"][:2000]} for h in history[-6:]
             if h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str) and h["content"].strip()]
    while clean and clean[0]["role"] != "user":
        clean.pop(0)
    try:
        msg = _get_client().messages.create(
            model=settings.ANTHROPIC_MODEL, max_tokens=700,
            system=CHAT_SYSTEM + json.dumps(ctx),
            messages=clean + [{"role": "user", "content": message}],
        )
        return {"answer": _text_of(msg).strip() or "I could not produce an answer.", "source": "claude"}
    except Exception as exc:
        return {"answer": _fallback_chat(message, ctx) + f"\n\n(Claude request failed: {type(exc).__name__}.)",
                "source": "rule-based"}
