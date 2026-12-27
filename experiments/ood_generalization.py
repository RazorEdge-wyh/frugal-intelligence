"""Independent out-of-distribution task generator and external-validity audit.

All 100 tasks and all passages here are generated from a fresh RNG seed
(987654), independent of benchmarks/tasks.jsonl and benchmarks/corpus.jsonl.
Five families probe distinct scaffolding generalisation modes:

  * composite_arith   — nested arithmetic expressions (exact certificate)
  * noise_multihop    — target passage surrounded by 3 entity-rich distractors
  * mc_choice         — A-E multiple choice (small answer space, collision risk)
  * literal_format    — JSON key + fixed-value contract (format certificate)
  * open_reasoning    — word problem with no expression and no passage (no cert)

Construct caveat: the *mechanistic provider*'s solve probability depends only
on latent task difficulty, not on prompt semantics.  This audit therefore
tests generalisation of the *controller, certificates and accounting* to new
prompt/answer structures, not semantic capability generalisation of real LLMs.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import build_runner, split_tasks
from frugal.distillation import DistillateBank, VerifierBank
from frugal.eval.runner import ExperimentConfig
from frugal.resources import Document, Skill
from frugal.types import Task

DEV = split_tasks("dev")
EPS = 0.05
NAMES = ["direct_strong", "cert_first_distill", "distilled_verifier_distill", "hybrid_distill"]

CITIES = ["Oslo", "Lima", "Kyoto", "Accra", "Dhaka", "Tunis", "Quito", "Baku",
          "Hanoi", "Perth", "Riga", "Lisbon", "Bogota", "Sofia", "Nairobi"]
PEOPLE = ["Ada Lovelace", "Nikola Tesla", "Marie Curie", "Alan Turing", "Grace Hopper",
          "Katherine Johnson", "Linus Torvalds", "Barbara Liskov", "Ken Thompson",
          "Donald Knuth", "Margaret Hamilton", "Tim Berners-Lee", "Radia Perlman"]
DISCIPLINES = ["cryptography", "thermodynamics", "botany", "astronomy", "linguistics",
               "geology", "immunology", "optics", "acoustics", "metallurgy"]
YEARS = [1903, 1911, 1927, 1945, 1958, 1969, 1974, 1983, 1991, 2004, 2012, 2019]


def generate(seed: int = 987654) -> tuple[list[Document], list[Task]]:
    rng = random.Random(seed)
    docs: list[Document] = []
    tasks: list[Task] = []
    n = 20

    # 1. Composite arithmetic (exact certificate, harder than benchmark).
    for i in range(n):
        a, b, c, d, e = [rng.randint(3, 29) for _ in range(5)]
        expr = f"({a}*{b}+{c}*{d})-{e}"
        val = (a * b + c * d) - e
        prompt = (f"Compute the value of {expr}. "
                  f"where a={a}, b={b}, c={c}, d={d}, e={e}. "
                  f"expr = {expr} Then end with Final Answer: <number>.")
        tasks.append(Task(id=f"ood_arith_{i:02d}", prompt=prompt, answer=str(val),
                          domain="composite_arith", difficulty=0.55,
                          requires={"computation": 0.85, "format": 0.3},
                          externalizable=0.9, gold_expr=expr))

    # 2. Extractive multi-hop with 3 entity-rich distractor passages.
    for i in range(n):
        target = rng.choice(PEOPLE)
        city = rng.choice(CITIES)
        year = rng.choice(YEARS)
        field = rng.choice(DISCIPLINES)
        didx = rng.randrange(4)
        passage_text = (
            f"{target} was born in {city} in {year} and worked on {field}. "
            f"The {field} archive in {city} opened in {year + 12}."
        )
        for j in range(4):
            other_p = rng.choice(PEOPLE)
            other_c = rng.choice(CITIES)
            other_y = rng.choice(YEARS)
            other_f = rng.choice(DISCIPLINES)
            docs.append(Document(id=f"ood_p{i}_{j}", title=f"ood passage {i}-{j}",
                                 text=(passage_text if j == didx else
                                       f"{other_p} lived in {other_c} around {other_y} "
                                       f"and studied {other_f}. The {other_f} society "
                                       f"was founded in {other_y + 7}.")))
        names = " and ".join(f"ood_p{i}_{j}" for j in range(4))
        prompt = (f"According to {names}, in which city was {target} born? "
                  f"End with Final Answer: <answer>.")
        tasks.append(Task(id=f"ood_multihop_{i:02d}", prompt=prompt, answer=city,
                          domain="noise_multihop", difficulty=0.65,
                          requires={"knowledge": 0.7, "multi_hop": 0.85},
                          externalizable=0.8,
                          support_docs=[f"ood_p{i}_{didx}"]))

    # 3. Multiple choice (no certificate active; tests judge collision rate).
    for i in range(n):
        target = rng.choice(PEOPLE)
        city = rng.choice(CITIES)
        others = rng.sample([c for c in CITIES if c != city], 4)
        opts = [city] + others
        rng.shuffle(opts)
        letters = "ABCDE"
        gold_letter = letters[opts.index(city)]
        doc_id = f"ood_mc_{i}"
        docs.append(Document(id=doc_id, title=f"ood mc {i}",
                             text=f"{target} was born in {city}. {target} studied {rng.choice(DISCIPLINES)}."))
        option_str = " ".join(f"{L}) {v}" for L, v in zip(letters, opts))
        prompt = (f"According to passage {doc_id}, where was {target} born? "
                  f"Options: {option_str}. End with Final Answer: <letter>.")
        tasks.append(Task(id=f"ood_mc_{i:02d}", prompt=prompt, answer=gold_letter,
                          domain="mc_choice", difficulty=0.55,
                          requires={"knowledge": 0.7, "multi_hop": 0.5},
                          externalizable=0.75, support_docs=[doc_id]))

    # 4. Literal format contract with fixed public value.
    for i in range(n):
        count = rng.randint(2, 9)
        key = rng.choice(("count", "total", "qty"))
        prompt = (f"Output a JSON object with keys 'name' and '{key}' "
                  f"where {key} is {count} in JSON format.")
        tasks.append(Task(id=f"ood_fmt_{i:02d}", prompt=prompt,
                          answer=json.dumps({"name": rng.choice(CITIES), key: count},
                                            separators=(",", ":")),
                          domain="literal_format", difficulty=0.45,
                          requires={"format": 0.9}, externalizable=0.95))

    # 5. Open reasoning / word problem (no prompt-level certificate).
    for i in range(n):
        rate = rng.randint(12, 48)
        hours = rng.randint(3, 11)
        bonus = rng.randint(5, 30)
        val = rate * hours + bonus
        prompt = (f"A workshop produces {rate} units per hour for {hours} hours, "
                  f"then receives {bonus} extra units from a partner. "
                  f"How many units does it have in total?")
        tasks.append(Task(id=f"ood_open_{i:02d}", prompt=prompt, answer=str(val),
                          domain="open_reasoning", difficulty=0.6,
                          requires={"reasoning": 0.8, "computation": 0.7},
                          externalizable=0.5))
    return docs, tasks


def evaluate(seed: int, docs: list[Document], tasks: list[Task],
             skills: dict[str, Skill], bank: DistillateBank, vb: VerifierBank) -> dict:
    cfg = ExperimentConfig(
        seed=seed, distillate_bank=bank, verifier_bank=vb, distill_n_uses=60,
        method_params={
            "cert_first_distill": {
                "n_samples": 4, "cert_min_agree": 2, "use_type_cert": True,
                "grounding_top_sentences": 1, "cert_fallback": "judge",
                "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
            },
            "distilled_verifier_distill": {"n_samples": 4, "judge_compute_alpha": 0.25},
            "hybrid_distill": {
                "n_samples": 6, "teacher_input_tokens": 140, "teacher_output_tokens": 24,
                "judge_mode": "blind_coupled", "judge_compute_alpha": 0.25,
                "teacher_fallback": True,
            },
        },
    )
    from frugal.eval.runner import ExperimentRunner
    rows = ExperimentRunner(corpus=docs, skills=skills, config=cfg).run_all(NAMES, tasks)
    base = sum(x.meta["cost_usd_allin"] for x in rows["direct_strong"]) / len(tasks)
    strong_acc = sum(x.correct for x in rows["direct_strong"]) / len(tasks)
    out = {}
    for name in NAMES:
        acc = sum(x.correct for x in rows[name]) / len(tasks)
        ratio = sum(x.meta["cost_usd_allin"] for x in rows[name]) / len(tasks) / base
        assert all(x.usage.total == x.meta["breakdown"]["strict_tokens"] for x in rows[name])
        out[name] = {"accuracy": round(acc, 4), "cost_ratio": round(ratio, 4),
                     "feasible": acc >= strong_acc - EPS and ratio < 1.0}
    by_domain = {}
    for dom in sorted({t.domain for t in tasks}):
        idx = [i for i, t in enumerate(tasks) if t.domain == dom]
        by_domain[dom] = {}
        for name in NAMES:
            by_domain[dom][name] = round(sum(rows[name][i].correct for i in idx) / len(idx), 4)
    return {"methods": out, "by_domain": by_domain}


def main() -> None:
    docs, tasks = generate()
    from frugal.eval.runner import load_skills
    skills = load_skills(ROOT / "benchmarks" / "skills.json")
    rows = []
    for i in range(15):
        seed = 20261225 + i
        r0 = build_runner(ExperimentConfig(seed=seed))
        bank = DistillateBank.build([t.prompt for t in DEV], r0.strong, build_mode="per_card")
        vb = VerifierBank.build([t.prompt for t in DEV], r0.strong,
                                pairs_per_prompt=2, student_reliability=0.987)
        rows.append(evaluate(seed, docs, tasks, skills, bank, vb))
    agg = {}
    for name in NAMES:
        agg[name] = {
            "mean_accuracy": round(sum(r["methods"][name]["accuracy"] for r in rows) / 15, 4),
            "mean_cost_ratio": round(sum(r["methods"][name]["cost_ratio"] for r in rows) / 15, 4),
            "feasible_seeds": sum(1 for r in rows if r["methods"][name]["feasible"]),
        }
        print(f"  {name:26} acc={agg[name]['mean_accuracy']:.4f} "
              f"cost×={agg[name]['mean_cost_ratio']:.3f} ok={agg[name]['feasible_seeds']}/15")
    by_domain = {}
    for dom in rows[0]["by_domain"]:
        by_domain[dom] = {n: round(sum(r["by_domain"][dom][n] for r in rows) / 15, 4)
                          for n in NAMES}
        print(f"  {dom:16} {by_domain[dom]}")
    out = {
        "claim": "Independent OOD task generator: controller/certificate generalisation",
        "generator_seed": 987654,
        "n_tasks": len(tasks), "n_docs": len(docs),
        "families": sorted({t.domain for t in tasks}),
        "aggregate_15seed": agg,
        "accuracy_by_domain": by_domain,
        "meta_critique": (
            "Prompts, answers and passages are fully independent of the main "
            "benchmark, so exact-match scoring and certificate parsing are "
            "tested on new structures. However, the mechanistic provider's "
            "solve probability is still driven by latent difficulty rather "
            "than prompt semantics; this validates controller generalisation, "
            "not real-LLM capability generalisation on OOD tasks."
        ),
    }
    path = ROOT / "results" / "ood_generalization.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
