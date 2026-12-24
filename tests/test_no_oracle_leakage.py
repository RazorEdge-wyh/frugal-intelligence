"""Critical integrity test: solving methods must never see hidden task fields."""

import ast
from pathlib import Path

from frugal.eval.runner import load_benchmark
from frugal.methods import PublicTask
from frugal.types import Task


def test_public_task_has_only_id_and_prompt():
    assert set(PublicTask.__dataclass_fields__) == {"id", "prompt"}
    t = Task(id="t1", prompt="Compute 1+1", answer="2", requires={"reasoning": 0.9})
    p = PublicTask(id=t.id, prompt=t.prompt)
    assert "answer" not in dir(p)
    assert "requires" not in dir(p)
    assert "externalizable" not in dir(p)
    assert "support_docs" not in dir(p)


def test_methods_source_has_no_hidden_field_access():
    methods_dir = Path(__file__).resolve().parents[1] / "src" / "frugal" / "methods"
    forbidden = ("env.latent_task", "env.relevant_docs", "task.answer", "task.requires",
                 "task.difficulty", "task.externalizable", "task.support_docs", "task.gold_expr")
    for path in methods_dir.glob("*.py"):
        if path.name == "base.py":  # defines the boundary
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {
                f.split(".")[-1] for f in forbidden
            }:
                # Allow MethodContext.env / ctx.task.prompt / ctx.task.id only.
                code = ast.unparse(node)
                for frag in forbidden:
                    if frag in code:
                        raise AssertionError(f"oracle leakage in {path.name}: {code}")
    # Explicit string scan for indirect access (e.g. getattr).
    for path in methods_dir.glob("*.py"):
        if path.name == "base.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert "getattr(" not in text, f"dynamic attribute access in {path.name}"


def test_benchmark_split_is_disjoint():
    tasks = load_benchmark(Path(__file__).resolve().parents[1] / "benchmarks" / "tasks.jsonl")
    dev = {t.id for t in tasks if t.split == "dev"}
    test = {t.id for t in tasks if t.split == "test"}
    assert dev and test and not (dev & test)
