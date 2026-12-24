#!/usr/bin/env python3
"""Deterministically generate the auditable benchmark, corpus and skill library.

The benchmark is split into ``dev`` (used for concept distillation / triage
tuning) and ``test`` (held out).  Every task declares latent capability
requirements used ONLY by the mechanistic environment, never by solving methods.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks"

CORPUS = [
    ("geo_capitals", "World capitals reference",
     "The capital of Australia is Canberra. The capital of Canada is Ottawa. The capital of Brazil is Brasilia. The capital of Japan is Tokyo."),
    ("inventions", "Invention timeline",
     "The telephone was patented by Alexander Graham Bell in 1876. The first practical light bulb was demonstrated by Thomas Edison in 1879. The World Wide Web was proposed by Tim Berners-Lee in 1989."),
    ("scientists", "Scientist biographies",
     "Alexander Graham Bell was born in 1847 in Edinburgh. Thomas Edison was born in 1847 in Milan, Ohio. Marie Curie was born in 1867 in Warsaw. Alan Turing was born in 1912 in London."),
    ("astronomy", "Solar system facts",
     "Mercury is the closest planet to the Sun. Venus has the hottest surface. Jupiter has the largest mass. Saturn is known for its prominent ring system."),
    ("chemistry", "Periodic table notes",
     "The chemical symbol for gold is Au. The symbol for sodium is Na. The symbol for tungsten is W. Helium has atomic number 2."),
    ("computing", "Computing history",
     "The first programmable computer ENIAC was completed in 1945. The UNIX operating system was created in 1969. Linux was first released by Linus Torvalds in 1991."),
    ("physics_units", "SI unit reference",
     "The SI unit of force is the newton. The SI unit of energy is the joule. The SI unit of electric current is the ampere. The SI unit of power is the watt."),
    ("biology", "Biology reference",
     "Photosynthesis converts light energy into chemical energy in chloroplasts. Mitochondria are the site of aerobic respiration. DNA stands for deoxyribonucleic acid."),
    ("history_dates", "Historical milestones",
     "The Great Fire of London occurred in 1666. The French Revolution began in 1789. The Apollo 11 Moon landing took place in 1969."),
    ("economics", "Economic definitions",
     "Gross domestic product measures the total value of final goods produced within a country. Inflation is a sustained rise in the general price level. Opportunity cost is the value of the next best alternative."),
    ("math_defs", "Mathematics definitions",
     "A prime number is a natural number greater than 1 with no positive divisors other than 1 and itself. The derivative of x squared is 2x. The sum of interior angles of a triangle is 180 degrees."),
    ("geography_rivers", "River facts",
     "The Nile flows through Egypt into the Mediterranean Sea. The Amazon River flows through Brazil into the Atlantic Ocean. The Yangtze is the longest river in Asia."),
    ("space_missions", "Space mission facts",
     "Apollo 11 landed Neil Armstrong on the Moon in 1969. Voyager 1 was launched in 1977. The Hubble Space Telescope was deployed in 1990."),
    ("languages", "Language facts",
     "Esperanto was created by L. L. Zamenhof in 1887. Mandarin Chinese is the most spoken native language worldwide. Latin is the parent language of French, Spanish and Italian."),
    ("sports", "Sports facts",
     "The modern Olympic Games began in Athens in 1896. Association football is governed by FIFA, founded in 1904. Wimbledon is played on grass."),
    ("distractor_1", "Unrelated agriculture notes",
     "Wheat is harvested in late summer. Crop rotation improves soil fertility. Irrigation increases yield in arid regions."),
    ("distractor_2", "Unrelated music notes",
     "A major scale has seven distinct pitch classes. The piano has 88 keys. A whole note lasts four beats in common time."),
    ("distractor_3", "Unrelated weather notes",
     "Cumulus clouds are low-level convective clouds. A cold front brings a temperature drop. Barometric pressure falls before a storm."),
    ("distractor_4", "Unrelated cooking notes",
     "Braising combines searing and slow moist cooking. Emulsions combine oil and water via an emulsifier. Yeast ferments sugars into carbon dioxide."),
    ("distractor_5", "Unrelated transport notes",
     "Container ships standardise cargo in twenty-foot equivalent units. High-speed rail typically operates above 200 km/h. Air freight has higher cost per kilogram than sea freight."),
]

SKILLS = {
    "arithmetic_protocol": {
        "instruction": "Arithmetic protocol: extract the expression, respect operator precedence, check units and sign, then give one number.",
        "targets": {"computation": 0.30, "format": 0.10},
        "triggers": ["expr", "计算", "calculate", "multiply", "percent", "total", "remain"],
        "negative_on": [],
    },
    "evidence_grounding": {
        "instruction": "Evidence protocol: answer strictly from the provided passages; cite the passage id; if absent, say unknown.",
        "targets": {"knowledge": 0.26, "multi_hop": 0.14, "format": 0.10},
        "triggers": ["according to", "passage", "corpus", "document", "evidence", "事实", "根据"],
        "negative_on": ["pure_reasoning"],
    },
    "json_format": {
        "instruction": "Format protocol: output valid JSON only, with exactly the requested keys and no prose.",
        "targets": {"format": 0.42, "planning": 0.30},
        "triggers": ["json", "schema", "keys", "format", "格式", "表格"],
        "negative_on": [],
    },
    "step_decomposition": {
        "instruction": "Decomposition protocol: enumerate short steps, verify each step, then commit to a single final answer.",
        "targets": {"planning": 0.42, "reasoning": 0.20},
        "triggers": ["steps", "procedure", "sequence", "plan", "步骤", "流程", "顺序"],
        "negative_on": [],
    },
    "logic_check": {
        "instruction": "Logic protocol: state the premises, test the contrapositive, and avoid affirming the consequent.",
        "targets": {"reasoning": 0.24, "format": 0.06},
        "triggers": ["if ", "all ", "therefore", "logical", "valid", "implication", "推理", "逻辑"],
        "negative_on": [],
    },
    "multi_hop_bridge": {
        "instruction": "Bridge protocol: identify the intermediate entity from the first passage, then resolve the second passage.",
        "targets": {"multi_hop": 0.34, "knowledge": 0.10},
        "triggers": ["inventor", "born", "author", "founded", "then", "bridge", "who", "哪一年", "出生"],
        "negative_on": ["computation"],
    },
}


def make_tasks(seed: int = 20261225) -> list[Task]:
    rng = random.Random(seed)
    tasks: list[Task] = []
    idx = 0

    def add(prompt, answer, domain, requires, difficulty, externalizable, *, expr="", support=None, tags=None):
        nonlocal idx
        idx += 1
        tasks.append({
            "id": f"t{idx:03d}",
            "split": "dev" if idx <= 60 else "test",
            "prompt": prompt,
            "answer": str(answer),
            "domain": domain,
            "requires": requires,
            "difficulty": difficulty,
            "externalizable": externalizable,
            "gold_expr": expr,
            "support_docs": support or [],
            "tags": tags or [],
        })

    # 1) Computation (24 tasks): expression explicitly present in public prompt.
    arith = [
        ("A warehouse has 17 boxes with 24 items each and ships 113 items. expr = 17*24-113", 17 * 24 - 113),
        ("A ticket costs 35 and 18 people buy one, then 4 refunds are issued. expr = 35*18-4*35", 35 * 18 - 4 * 35),
        ("Compute the total: 12*(8+7)-45. expr = 12*(8+7)-45", 12 * (8 + 7) - 45),
        ("A tank holds 240 liters and loses 17 liters per hour for 6 hours. expr = 240-17*6", 240 - 17 * 6),
        ("What is 25% of 680 plus 42? expr = 680*0.25+42", 680 * 0.25 + 42),
        ("Three teams score 48, 57 and 39; subtract a 12-point penalty. expr = 48+57+39-12", 48 + 57 + 39 - 12),
        ("A rectangle is 19 by 13; find its perimeter. expr = 2*(19+13)", 2 * (19 + 13)),
        ("Compute: 144/12 + 9*7. expr = 144/12+9*7", 144 / 12 + 9 * 7),
        ("A store discounts 80 by 15 percent. expr = 80*(1-0.15)", 80 * (1 - 0.15)),
        ("Sum of squares 3^2+4^2+5^2. expr = 3**2+4**2+5**2", 3 ** 2 + 4 ** 2 + 5 ** 2),
        ("A bus travels 63 km/h for 5 hours. expr = 63*5", 63 * 5),
        ("Split 756 equally among 9 groups. expr = 756/9", 756 / 9),
        ("Compute: (250-38)*3. expr = (250-38)*3", (250 - 38) * 3),
        ("A garden is 22 by 14; find its area. expr = 22*14", 22 * 14),
        ("Compute: 1000-7*89. expr = 1000-7*89", 1000 - 7 * 89),
        ("Add 36 and 64, then divide by 5. expr = (36+64)/5", (36 + 64) / 5),
        ("A printer makes 45 pages/min for 11 minutes. expr = 45*11", 45 * 11),
        ("Compute: 8*8*8-100. expr = 8*8*8-100", 8 * 8 * 8 - 100),
        ("A budget of 500 spends 124 and 187. expr = 500-124-187", 500 - 124 - 187),
        ("Compute 12.5% of 400. expr = 400*0.125", 400 * 0.125),
        ("Compute: (99+1)*(13-3). expr = (99+1)*(13-3)", (99 + 1) * (13 - 3)),
        ("A runner does 7 laps of 400 m plus 250 m. expr = 7*400+250", 7 * 400 + 250),
        ("Compute: 360/6 - 17. expr = 360/6-17", 360 / 6 - 17),
        ("A factory makes 310 units, rejects 23, packs rest in 9s? Only compute remainder: expr = (310-23)%9", (310 - 23) % 9),
    ]
    for p, a in arith:
        fmt = str(int(a)) if float(a).is_integer() else f"{a:.2f}".rstrip("0").rstrip(".")
        add(p, fmt, "computation", {"computation": 0.90, "reasoning": 0.35, "format": 0.35},
            rng.uniform(0.40, 0.65), 0.95, expr=p.split("expr = ")[1].strip(), tags=["tool"])

    # 2) Single-hop factual (20 tasks): answer is in corpus, ids in public prompt.
    facts = [
        ("According to passage geo_capitals, what is the capital of Australia?", "Canberra", "geo_capitals"),
        ("According to passage geo_capitals, what is the capital of Canada?", "Ottawa", "geo_capitals"),
        ("According to passage geo_capitals, what is the capital of Brazil?", "Brasilia", "geo_capitals"),
        ("According to passage inventions, who patented the telephone?", "Alexander Graham Bell", "inventions"),
        ("According to passage inventions, in what year was the telephone patented?", "1876", "inventions"),
        ("According to passage inventions, who proposed the World Wide Web?", "Tim Berners-Lee", "inventions"),
        ("According to passage chemistry, what is the chemical symbol for gold?", "Au", "chemistry"),
        ("According to passage chemistry, what is the symbol for sodium?", "Na", "chemistry"),
        ("According to passage chemistry, what is the atomic number of helium?", "2", "chemistry"),
        ("According to passage physics_units, what is the SI unit of force?", "newton", "physics_units"),
        ("According to passage physics_units, what is the SI unit of energy?", "joule", "physics_units"),
        ("According to passage astronomy, which planet has the largest mass?", "Jupiter", "astronomy"),
        ("According to passage astronomy, which planet is closest to the Sun?", "Mercury", "astronomy"),
        ("According to passage computing, when was ENIAC completed?", "1945", "computing"),
        ("According to passage computing, who first released Linux?", "Linus Torvalds", "computing"),
        ("According to passage history_dates, when did the French Revolution begin?", "1789", "history_dates"),
        ("According to passage biology, where does photosynthesis occur?", "chloroplasts", "biology"),
        ("According to passage economics, what is opportunity cost?", "the value of the next best alternative", "economics"),
        ("According to passage languages, who created Esperanto?", "L. L. Zamenhof", "languages"),
        ("According to passage sports, where did the modern Olympic Games begin in 1896?", "Athens", "sports"),
    ]
    for p, a, doc in facts:
        add(p, a, "factual", {"knowledge": 0.88, "format": 0.30, "reasoning": 0.20},
            rng.uniform(0.35, 0.55), 0.95, support=[doc], tags=["rag"])

    # 3) Multi-hop (16 tasks): requires bridging two corpus passages.
    hops = [
        ("According to inventions and scientists, in what year was the person who patented the telephone born?", "1847", ["inventions", "scientists"]),
        ("According to inventions and scientists, in what year was the person who demonstrated the first practical light bulb born?", "1847", ["inventions", "scientists"]),
        ("According to computing and space_missions, which operating system was created in the same year as the Apollo 11 Moon landing?", "UNIX", ["computing", "space_missions"]),
        ("According to history_dates and space_missions, which year appears in both the Apollo 11 Moon landing and a space mission?", "1969", ["history_dates", "space_missions"]),
        ("According to astronomy and chemistry, what is the symbol of the element with atomic number 2?", "He", ["astronomy", "chemistry"]),
        ("According to geography_rivers and geo_capitals, what is the capital of the country through which the Amazon flows?", "Brasilia", ["geography_rivers", "geo_capitals"]),
        ("According to inventions and computing, how many years after the telephone patent was UNIX created?", "93", ["inventions", "computing"]),
        ("According to history_dates and computing, how many years after the French Revolution was ENIAC completed?", "156", ["history_dates", "computing"]),
        ("According to scientists and computing, what is the surname of the scientist born in 1912 in London?", "Turing", ["scientists"]),
        ("According to inventions and sports, how many years after the telephone patent did the modern Olympic Games begin?", "20", ["inventions", "sports"]),
        ("According to biology and chemistry, what molecule is spelled out by DNA?", "deoxyribonucleic acid", ["biology"]),
        ("According to math_defs and physics_units, what is the derivative of x squared?", "2x", ["math_defs"]),
        ("According to inventions and scientists, in which city was Alexander Graham Bell born?", "Edinburgh", ["inventions", "scientists"]),
        ("According to computing and history_dates, which year is shared by ENIAC and UNIX?", "1969", ["computing", "history_dates"]),
        ("According to economics and math_defs, what is the sum of interior angles of a triangle?", "180 degrees", ["math_defs"]),
        ("According to space_missions and history_dates, which mission landed Neil Armstrong on the Moon?", "Apollo 11", ["space_missions", "history_dates"]),
    ]
    for p, a, docs in hops:
        add(p, a, "multi_hop", {"multi_hop": 0.85, "knowledge": 0.72, "reasoning": 0.55},
            rng.uniform(0.55, 0.75), 0.88, support=docs, tags=["rag", "multi_hop"])

    # 4) Procedural / format (20 tasks): skills + compact protocol help.
    proc = [
        ("List exactly 3 steps in JSON format with keys 'steps' and 'done'.", '{"steps": 3, "done": true}', ["step", "json", "format"]),
        ("Output a JSON object with keys 'name' and 'count' where count is 4 in JSON format.", '{"name": "items", "count": 4}', ["json", "format"]),
        ("Give exactly 2 steps as a numbered list, then end with Final Answer: OK.", "OK", ["step", "list"]),
        ("In JSON format, return a schema with keys 'a' and 'b'.", '{"a": 1, "b": 2}', ["json", "schema"]),
        ("List the procedure in 3 steps and end with Final Answer: DONE.", "DONE", ["procedure", "step"]),
        ("Format the result as a table with columns 'item' and 'qty' with 2 rows.", "item | qty", ["format", "table"]),
        ("Output valid JSON only with the key 'ok' set to true.", '{"ok": true}', ["json", "format"]),
        ("Provide 3 numbered steps for verifying an arithmetic result.", "3", ["steps", "verify"]),
        ("In JSON format, give keys 'x' and 'y' with numeric values.", '{"x": 1, "y": 2}', ["json", "format"]),
        ("List exactly 4 steps in order and end with Final Answer: 4.", "4", ["list", "order"]),
        ("Format your answer as a JSON array with 2 elements.", "[1, 2]", ["json", "format"]),
        ("Give a 3-step procedure and end with Final Answer: READY.", "READY", ["procedure", "step"]),
        ("Output a JSON schema with exactly one key 'status'.", '{"status": "ok"}', ["json", "schema"]),
        ("List 2 items as a numbered list, then Final Answer: YES.", "YES", ["list", "format"]),
        ("In JSON format, return key 'total' equal to 10.", '{"total": 10}', ["json", "format"]),
        ("Provide the format protocol output with keys 'a','b','c' in JSON format.", '{"a": 1, "b": 2, "c": 3}', ["format", "json"]),
        ("List exactly 3 steps to plan a trip and end with Final Answer: PLAN.", "PLAN", ["plan", "steps"]),
        ("Output valid JSON only with an empty list under key 'items'.", '{"items": []}', ["json", "keys"]),
        ("Give 2 steps and end with Final Answer: TWO.", "TWO", ["steps"]),
        ("In JSON format with keys 'ok' and 'n', set n to 7.", '{"ok": true, "n": 7}', ["json", "keys"]),
    ]
    for p, a, trig in proc:
        add(p, a, "procedural", {"format": 0.88, "planning": 0.80, "reasoning": 0.30},
            rng.uniform(0.35, 0.60), 0.72, tags=["skill"])

    # 5) Pure reasoning / low externalizability (20 tasks): honest limit region.
    logic = [
        ("All ravens are black. Some birds are ravens. Therefore some birds are black. Answer YES or NO.", "YES"),
        ("If A then B. Not B. Is A necessarily true? Answer YES or NO.", "NO"),
        ("If A then B. B is true. Is A necessarily true? Answer YES or NO.", "NO"),
        ("Every critic admits some poets. Every poet is a dreamer. Must every critic admit a dreamer? YES or NO.", "YES"),
        ("No reptiles are mammals. All snakes are reptiles. Are all snakes mammals? YES or NO.", "NO"),
        ("Find the next number: 2, 6, 12, 20, 30, ?", "42"),
        ("Find the next number: 3, 9, 27, 81, ?", "243"),
        ("Find the next number: 1, 1, 2, 3, 5, 8, ?", "13"),
        ("Find the next number: 5, 11, 17, 23, ?", "29"),
        ("Find the next number: 100, 50, 25, 12.5, ?", "6.25"),
        ("If today is Tuesday, what day will it be 10 days from now?", "Friday"),
        ("A is taller than B. B is taller than C. Who is shortest?", "C"),
        ("Three boxes: only one contains gold. Box 1 label is false, Box 2 label is true. Without labels, which box has gold? Answer 1, 2 or 3.", "2"),
        ("All Zips are Zaps. Some Zaps are Zups. Must some Zips be Zups? YES or NO.", "NO"),
        ("If it rains the ground is wet. The ground is wet. Must it have rained? YES or NO.", "NO"),
        ("Find the odd one out: 2, 3, 5, 7, 9.", "9"),
        ("A clock reads 3:15. What is the angle between hour and minute hands in degrees? expr = 360/12*0.25", "7.5"),
        ("Five people shake hands once with each other. How many handshakes? expr = 5*4/2", "10"),
        ("A binary string of length 4 has how many possible values? expr = 2**4", "16"),
        ("If the sequence alternates +3, -1 starting at 4: 4, 7, 6, 9, 8, ?", "11"),
    ]
    for p, a in logic:
        # Externalizability is low: no corpus/tool can resolve a novel abstraction.
        ext = 0.18 if "expr =" not in p else 0.65
        add(p, a, "pure_reasoning", {"reasoning": 0.88, "planning": 0.50, "format": 0.25},
            rng.uniform(0.55, 0.80), ext, expr=p.split("expr = ")[1].strip() if "expr =" in p else "",
            tags=["reasoning"])

    # 6) Mixed tasks (20 tasks): tool + format or rag + format.
    for i in range(10):
        a, b, c = rng.randint(11, 90), rng.randint(3, 25), rng.randint(2, 9)
        ans = a * b - c
        add(
            f"Compute a*b-c where a={a}, b={b}, c={c}. expr = {a}*{b}-{c} "
            "Then end with Final Answer: <number>.",
            str(ans), "mixed_compute",
            {"computation": 0.88, "format": 0.62, "reasoning": 0.45},
            rng.uniform(0.50, 0.70), 0.92, expr=f"{a}*{b}-{c}", tags=["tool", "format"],
        )
    for i, (p, a, doc) in enumerate(facts[:10]):
        add(
            p + " End with Final Answer: <answer>.",
            a, "mixed_factual",
            {"knowledge": 0.85, "format": 0.65, "reasoning": 0.30},
            rng.uniform(0.40, 0.60), 0.92, support=[doc], tags=["rag", "format"],
        )

    return tasks


def main() -> None:
    OUT.mkdir(exist_ok=True)
    tasks = make_tasks()
    # Shuffle deterministically so dev/test are i.i.d. across domains.
    random.Random(20261225).shuffle(tasks)
    for i, t in enumerate(tasks, 1):
        t["id"] = f"t{i:03d}"
        t["split"] = "dev" if i <= 60 else "test"

    with (OUT / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with (OUT / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for doc_id, title, text in CORPUS:
            f.write(json.dumps({
                "id": doc_id, "title": title, "text": text,
                "tags": [], "dup_group": doc_id,
            }, ensure_ascii=False) + "\n")
    (OUT / "skills.json").write_text(json.dumps(SKILLS, ensure_ascii=False, indent=2), encoding="utf-8")
    # Rules distilled from dev-set failure analysis only (concept distillation).
    (OUT / "concepts.json").write_text(json.dumps({
        "source": "dev split only; hand-audited protocol rules",
        "concepts": [
            "Always respect operator precedence and sign.",
            "Ground factual claims in the given passages only.",
            "Emit valid JSON with exactly the requested keys.",
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"generated {len(tasks)} tasks (dev=60, test={len(tasks)-60}), {len(CORPUS)} docs, {len(SKILLS)} skills")


if __name__ == "__main__":
    main()
