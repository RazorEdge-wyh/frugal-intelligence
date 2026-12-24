"""Deterministic tools, retrieval, skills and cache."""

from frugal.accounting import TokenLedger
from frugal.resources import BM25Retriever, Document, PlanCache, SkillSelector, ToolRegistry, safe_calc


def test_safe_calc_precedence_and_safety():
    assert safe_calc("17*24-113") == 295
    assert safe_calc("2*(19+13)") == 64
    assert safe_calc("3**2+4**2") == 25
    assert safe_calc("sqrt(81)") == 9
    for bad in ("__import__('os')", "open('x')", "1/0", "2**9999"):
        try:
            safe_calc(bad)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            continue
        raise AssertionError(f"unsafe expression accepted: {bad}")


def test_tool_expression_extraction():
    tools = ToolRegistry()
    ledger = TokenLedger()
    assert tools.extract_expression("A shop. expr = 12*(8+7)-45") == "12*(8+7)-45"
    assert tools.extract_expression("计算 3*7+2") == "3*7+2"
    assert tools.extract_expression("No arithmetic here") is None
    assert tools.calculator("12*(8+7)-45", ledger) == "135"
    assert ledger.by_category["tool"] > 0


def test_bm25_bilingual_and_trimming():
    docs = [
        Document(id="a", title="Capitals", text="The capital of Australia is Canberra."),
        Document(id="b", title="Inventions", text="The telephone was patented in 1876."),
        Document(id="c", title="首都", text="澳大利亚的首都是堪培拉。"),
    ]
    ret = BM25Retriever(docs)
    hits = ret.search("capital of Australia", top_k=3)
    assert hits and hits[0][0].id in ("a", "c")
    cn = ret.search("首都", top_k=3)
    assert cn and cn[0][0].id == "c"
    kept = ret.trim([d for d, _ in hits], budget_tokens=docs[0].tokens)
    assert len(kept) <= 1


def test_skill_budget_and_masking():
    skills = {
        "s1": {"instruction": "x" * 400, "targets": {"format": 0.3}, "triggers": ["json"]},
        "s2": {"instruction": "y" * 400, "targets": {"format": 0.3}, "triggers": ["json"]},
    }
    sel = SkillSelector({k: __import__("frugal.resources", fromlist=["Skill"]).Skill(id=k, **v) for k, v in skills.items()})
    chosen = sel.select("output json", budget_tokens=40)
    assert chosen == []
    chosen = sel.select("output json", budget_tokens=130, max_skills=2)
    assert len(chosen) == 1
    assert sel.select("output json", budget_tokens=130, masked={"s1", "s2"}) == []


def test_plan_cache():
    c = PlanCache()
    assert c.lookup("capital of Australia") is None
    c.store("capital of Australia", ["rag", "protocol"])
    assert c.lookup("capital of Australia") == ["rag", "protocol"]
    assert c.hits == 1 and c.misses == 1
