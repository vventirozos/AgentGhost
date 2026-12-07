#!/usr/bin/env python3
"""§4WP — the owner-fact WORD RULE scorecard (`GraphMemory._word_names_predicate_token`
as `owner_facts_matching` uses it). The bar for ANY change to which owner facts a recall
or hydration names: 186 checks — every question the §4WN reviewers raised (r0–r13) and
the §4WP reviewer's derived forms, each with its expected answer.

§4WP result (2026-12-07): two replacements of the 5-letter prefix rule were scored —
plain inflections + category words, and the prefix rule on owner questions only. Both
fixed every unrelated general query and both LOST real owner answers (34 and 10), so
the rule stays. A change is acceptable only if no check that passes today fails;
`tests/test_4wp_recall_scorecard.py` pins today's results both ways.

Fictional owner data only (Elena, husband Markos, sons Kosmas and Petros, the dog
Bruno, Athens/Patras). No model, no embedder, no network: a real GraphMemory in a
temp dir.

    PYTHONPATH=src python scripts/recall_scorecard.py [--json]
    PYTHONPATH=<other tree>/src python scripts/recall_scorecard.py --json   # compare trees
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

#: the owner's edges — shapes as the profile mirrors and the extractor write them
EDGES = [
    ("HAS_NAME", "elena"), ("HAS_RELATIONSHIPS_HUSBAND_NAME", "markos"),
    ("HAS_RELATIONSHIPS_HUSBAND_BIRTHDATE", "1983-05-01"), ("HAS_RELATIONSHIPS_SON_NAME", "kosmas"),
    ("HAS_RELATIONSHIPS_SON_BIRTHDAY", "2015-04-02"), ("HAS_RELATIONSHIPS_SONS", "kosmas and petros"),
    ("MARRIED_TO", "markos"), ("HAS_PET_DOG_NAME", "bruno"), ("HAS_BIRTHDATE", "1985-03-02"),
    ("HAS_ASSETS_VEHICLES", "blue hatchback"), ("HAS_ASSETS_UPS_INSTALLED", "ups in the hall closet"),
    ("HAS_INVESTMENTS_PORTFOLIO_ALLOCATION", "ninety percent world fund"), ("HAS_LOCATION", "athens"),
    ("HAS_COMPANY", "orbitdata"), ("HAS_ROLE", "ward nurse"), ("HAS_PROFESSION", "nurse"),
    ("EMPLOYED_BY", "kalopetres clinic"), ("HAS_CONDITION", "asthma"), ("DIAGNOSED_WITH", "asthma"),
    ("HAS_MEDICATION", "ventolin"), ("ALLERGIC_TO", "penicillin"), ("HAS_INTEREST", "astronomy"),
    ("HAS_INTERESTS_HOBBIES", "gardening"), ("INTERESTED_IN", "pottery"),
    ("HAS_PREFERENCES_GREP_TOOL", "ripgrep"), ("HAS_PREFERENCES_DEBUGGING_TOOL_MACOS", "lldb"),
    ("PREFERS", "dark mode"), ("PLAYS", "chess"), ("USES", "linux"), ("VISITED", "patras"),
]

#: an owner question → the predicates the answer must include (r0–r13 + the
#: live predicate shapes). `extended` is what recall passes: MemoryBus._asks_about_owner
OWNER = [
    ("what are my allergies?", ["ALLERGIC_TO"]), ("my allergies", ["ALLERGIC_TO"]),
    ("allergies", ["ALLERGIC_TO"]), ("what am I allergic to?", ["ALLERGIC_TO"]),
    ("what medications do I take?", ["HAS_MEDICATION"]), ("medications", ["HAS_MEDICATION"]),
    ("my medicines", ["HAS_MEDICATION"]),
    ("what's my professional background?", ["HAS_PROFESSION"]), ("what's my occupation?", ["HAS_PROFESSION"]),
    ("what is my diagnosis?", ["DIAGNOSED_WITH"]), ("tell me about my marriage", ["MARRIED_TO"]),
    ("my marriage", ["MARRIED_TO"]), ("where is my employment?", ["EMPLOYED_BY"]),
    ("my employment history", ["EMPLOYED_BY"]), ("what is my job?", ["HAS_PROFESSION"]),
    ("what company do I work for?", ["HAS_COMPANY"]), ("what's my role?", ["HAS_ROLE"]),
    ("what car do I drive?", ["HAS_ASSETS_VEHICLES"]), ("what vehicles do I have?", ["HAS_ASSETS_VEHICLES"]),
    ("what are the user's assets?", ["HAS_ASSETS_VEHICLES"]),
    ("do I have a UPS installed?", ["HAS_ASSETS_UPS_INSTALLED"]),
    ("when is my birthday?", ["HAS_BIRTHDATE"]), ("when is my husband's birthday?", ["HAS_RELATIONSHIPS_HUSBAND_BIRTHDATE"]),
    ("when was I born?", ["HAS_BIRTHDATE"]), ("when is my son's birthday?", ["HAS_RELATIONSHIPS_SON_BIRTHDAY"]),
    ("what are my interests?", ["HAS_INTEREST", "HAS_INTERESTS_HOBBIES"]),
    ("what am I interested in?", ["INTERESTED_IN"]), ("what are my hobbies?", ["HAS_INTERESTS_HOBBIES"]),
    ("what do I prefer?", ["PREFERS"]), ("what are my preferences?", ["HAS_PREFERENCES_GREP_TOOL"]),
    ("which grep tool do I prefer?", ["HAS_PREFERENCES_GREP_TOOL"]),
    ("what's my preferred debugging tool?", ["HAS_PREFERENCES_DEBUGGING_TOOL_MACOS"]),
    ("what are my investments?", ["HAS_INVESTMENTS_PORTFOLIO_ALLOCATION"]),
    ("my investments", ["HAS_INVESTMENTS_PORTFOLIO_ALLOCATION"]),
    ("investments", ["HAS_INVESTMENTS_PORTFOLIO_ALLOCATION"]),
    ("the user's investments", ["HAS_INVESTMENTS_PORTFOLIO_ALLOCATION"]),
    ("how am I invested?", ["HAS_INVESTMENTS_PORTFOLIO_ALLOCATION"]),
    ("what is my portfolio allocation?", ["HAS_INVESTMENTS_PORTFOLIO_ALLOCATION"]),
    ("what do I play?", ["PLAYS"]), ("which places have I visited?", ["VISITED"]),
    ("where do I live?", ["HAS_LOCATION"]), ("what is my location?", ["HAS_LOCATION"]),
    ("what's my husband's name?", ["HAS_RELATIONSHIPS_HUSBAND_NAME"]),
    ("my husband's name", ["HAS_RELATIONSHIPS_HUSBAND_NAME"]), ("who are my sons?", ["HAS_RELATIONSHIPS_SONS"]),
    ("what is my dog's name?", ["HAS_PET_DOG_NAME"]), ("who is in my family?", ["HAS_RELATIONSHIPS_HUSBAND_NAME"]),
    ("who are my relatives?", ["HAS_RELATIONSHIPS_HUSBAND_NAME"]),
    ("my relationships", ["HAS_RELATIONSHIPS_HUSBAND_NAME"]), ("user relationships", ["HAS_RELATIONSHIPS_HUSBAND_NAME"]),
    ("what is my health condition?", ["HAS_CONDITION"]), ("my medical conditions", ["HAS_CONDITION"]),
    ("what tools do I use?", ["USES"]), ("what is my name?", ["HAS_NAME"]),
]

#: a query NOT about the owner → owner predicates it must NOT reach (B1: the prefix
#: rule's false pairs; r3/r4/r12 statements). None = no owner fact at all.
GENERAL = [
    ("compare python and go", None), ("relational database normalization", None),
    ("my notes on relational database normalization", None), ("locate a file in linux", None),
    ("what was the X investigation about", None), ("interactive charts in d3", None),
    ("compact a sqlite database", None), ("medical imaging dataset formats", None),
    ("related posts plugin for wordpress", None), ("memorable password ideas", None),
    ("installation guide for postgres", None), ("conditional formatting in excel", None),
    ("visitor counter for a website", None), ("investigate a memory leak", None),
    ("companion planting for tomatoes", None), ("relative paths in python", None),
    ("medicare coverage rules", None), ("preferable ways to cache in redis", None),
    ("interaction design patterns", None), ("an investor pitch deck outline", None),
    ("where is the eiffel tower located", None), ("professional email template", None),
    ("seasonal allergies remedies", None), ("marriage certificate translation", None),
    ("asset allocation for a beginner", ["HAS_RELATIONSHIPS_HUSBAND_NAME", "HAS_ASSETS_VEHICLES"]),
    ("my heart rate monitor app", ["HAS_CONDITION", "HAS_MEDICATION"]),
    ("my kid's school website is down", ["HAS_RELATIONSHIPS_SON_NAME"]),
    ("my bike chain skips", ["HAS_ASSETS_VEHICLES"]),
    ("linux birthday party ideas", ["HAS_RELATIONSHIPS_SON_BIRTHDAY"]),
    ("python family of languages", ["HAS_RELATIONSHIPS_SON_NAME"]),
]

#: recall's topic filter over graph edges: (query, edge line, kept?)
TOPIC = [
    ("medicine for headaches", "(ibuprofen) -[IS_A]-> (medication)", True),
    ("investment tips", "(User) -[INVESTED_IN]-> (world fund)", True),
    ("relational algebra basics", "(sql) -[BASED_ON]-> (relations)", True),
    ("requests library timeout", "(User) -[REQUESTED]-> (weather report)", True),
    ("running a marathon", "(User) -[RUNS]-> (5k on sundays)", True),
    ("interactive maps", "(User) -[HAS_INTEREST]-> (astronomy)", False),
    ("compact cars", "(User) -[HAS_COMPANY]-> (orbitdata)", False),
    ("memorable quotes", "(User) -[HAS_PREFERENCES_MEMORY_USAGE_NOTE]-> (keep it short)", False),
    ("investigation report template", "(User) -[INVESTED_IN]-> (world fund)", False),
]

#: the relative/field check (`recall_rules.covers`): (field tokens, asked word, covered?)
COVERS = [
    (["relationships", "son", "name"], "kids", True), (["assets", "vehicles"], "car", True),
    (["relationships", "husband", "phone"], "phone", True), (["pet", "dog", "name"], "pets", True),
    (["relationships", "son", "name"], "sons", True), (["company"], "companion", False),
]

#: the reviewers' word pairs (r0–r2): (query word, predicate token, same?)
PAIRS = [
    ("allergies", "allergic", True), ("medications", "medication", True), ("vehicle", "vehicles", True),
    ("car", "cars", True), ("lives", "live", True), ("compare", "company", False),
    ("investigation", "investments", False), ("relational", "relationships", False),
    ("companion", "company", False), ("trains", "traits", False), ("located", "location", False),
    ("locate", "location", False), ("professional", "profession", True), ("diagnosis", "diagnosed", True),
    ("marriage", "married", True), ("employment", "employed", True),
]

# ── §4WP r1 reviewer additions (a second owner graph: EDGES + NEW_EDGES) ─────────
#: extra owner edges (profile mirrors HAS_<CATEGORY>_<FIELD> + extractor predicates)
NEW_EDGES = [
    ("PREFERS", "dark mode"), ("INVESTED_IN", "world fund"), ("SUBSCRIBED_TO", "the athens chess club newsletter"),
    ("HAS_INSURANCE_PROVIDER", "kalopetres mutual"), ("HAS_EDUCATION_DEGREE", "bsc nursing"),
    ("STUDIED_AT", "kalopetres college"), ("GRADUATED_FROM", "kalopetres college"),
    ("HAS_HEALTH_DIAGNOSIS", "asthma"), ("HAS_HEALTH_MEDICINES", "ventolin"),
    ("HAS_HEALTH_VACCINATIONS", "flu 2026"), ("HAS_HEALTH_SURGERIES", "appendectomy 2009"),
    ("HAS_HEALTH_PRESCRIPTIONS", "ventolin inhaler"), ("HAS_HEALTH_THERAPIST", "a counsellor in patras"),
    ("HAS_RELATIONSHIPS_MARRIAGE_DATE", "2012-06-16"), ("HAS_CITIZENSHIP", "greek"),
    ("HAS_RESIDENCE", "athens, pangrati"), ("HAS_DRIVERS_LICENSE", "category b"),
    ("HAS_RELIGION", "orthodox"), ("SUBSCRIBES_TO", "netflix"),
]
NEW_OWNER = [
    ("what are my preferences?", ["PREFERS"]), ("what do I prefer?", ["HAS_PREFERENCES_GREP_TOOL"]),
    ("what are my investments?", ["INVESTED_IN"]), ("where do I invest?", ["HAS_INVESTMENTS_PORTFOLIO_ALLOCATION"]),
    ("what are my subscriptions?", ["SUBSCRIBED_TO"]), ("what do I subscribe to?", ["SUBSCRIBED_TO"]),
    ("am I insured?", ["HAS_INSURANCE_PROVIDER"]), ("who am I insured with?", ["HAS_INSURANCE_PROVIDER"]),
    ("what is my educational background?", ["HAS_EDUCATION_DEGREE"]), ("where was I educated?", ["HAS_EDUCATION_DEGREE"]),
    ("what were my studies?", ["STUDIED_AT"]), ("when did I graduate?", ["GRADUATED_FROM"]),
    ("what was I diagnosed with?", ["HAS_HEALTH_DIAGNOSIS"]),
    ("what medications do I take?", ["HAS_HEALTH_MEDICINES"]), ("what meds am I on?", ["HAS_HEALTH_MEDICINES"]),
    ("am I vaccinated?", ["HAS_HEALTH_VACCINATIONS"]), ("what surgery have I had?", ["HAS_HEALTH_SURGERIES"]),
    ("what am I prescribed?", ["HAS_HEALTH_PRESCRIPTIONS"]), ("am I in therapy?", ["HAS_HEALTH_THERAPIST"]),
    ("when did I get married?", ["HAS_RELATIONSHIPS_MARRIAGE_DATE"]),
    ("tell me about my husband", ["HAS_RELATIONSHIPS_MARRIAGE_DATE"]),
    ("who is my employer?", ["EMPLOYED_BY"]), ("which companies have I worked for?", ["HAS_COMPANY"]),
    ("what do I do professionally?", ["HAS_PROFESSION"]),
    ("who am I related to?", ["HAS_RELATIONSHIPS_HUSBAND_NAME"]), ("who are my relations?", ["HAS_RELATIONSHIPS_HUSBAND_NAME"]),
    ("where am I located?", ["HAS_LOCATION"]), ("am I a citizen of greece?", ["HAS_CITIZENSHIP"]),
    ("where do I reside?", ["HAS_RESIDENCE"]), ("am I a resident of athens?", ["HAS_RESIDENCE"]),
    ("do I have a driving licence?", ["HAS_DRIVERS_LICENSE"]), ("am I religious?", ["HAS_RELIGION"]),
    ("what services am I subscribed to?", ["SUBSCRIBES_TO"]),
    # model-written recall statements (no question mark → extended=False)
    ("user preferences", ["PREFERS"]), ("owner investments", ["INVESTED_IN"]),
    ("owner subscriptions", ["SUBSCRIBED_TO"]), ("user employer", ["EMPLOYED_BY"]),
    ("user insurance", ["HAS_INSURANCE_PROVIDER"]), ("user's education", ["HAS_EDUCATION_DEGREE"]),
    ("user medications", ["HAS_HEALTH_MEDICINES"]), ("user surgery history", ["HAS_HEALTH_SURGERIES"]),
    ("what is my hobby?", ["HAS_INTERESTS_HOBBIES"]), ("where am I living?", ["HAS_LOCATION"]),
    ("what do I drive?", ["HAS_ASSETS_VEHICLES"]), ("what's my child's name?", ["HAS_RELATIONSHIPS_SON_NAME"]),
    ("where did I study?", ["STUDIED_AT"]), ("where am I based?", ["HAS_LOCATION"]),
]
NEW_PAIRS = [
    ("preferences", "prefers", True), ("investments", "invested", True), ("subscriptions", "subscribed", True),
    ("insured", "insurance", True), ("educated", "education", True), ("employer", "employed", True),
    ("companies", "company", True), ("married", "marriage", True), ("graduate", "graduated", True),
    ("vaccinated", "vaccinations", True), ("surgery", "surgeries", True), ("licence", "license", True),
]


def run():
    import asyncio
    from ghost_agent.core.bus import MemoryBus
    from ghost_agent.memory import recall_rules
    from ghost_agent.memory.graph import GraphMemory
    from ghost_agent.tools import memory as mem
    results = {}
    with tempfile.TemporaryDirectory() as d:
        g = GraphMemory(Path(d))
        for i, (p, o) in enumerate(EDGES):
            g.add_triplets([{"subject": "user", "predicate": p, "object": o}], raw=True, as_of=1.7e9 + i * 86400)
        for q, want in OWNER:
            got = " ".join(g.owner_facts_matching(q, extended=MemoryBus._asks_about_owner(q)))
            results[f"owner: {q}"] = all(f"-[{p}]->" in got for p in want)
        for q, never in GENERAL:
            got = g.owner_facts_matching(q, extended=MemoryBus._asks_about_owner(q))
            if never is None:
                ok = not got
            else:
                ok = not any(f"-[{p}]->" in x for x in got for p in never)
            results[f"general: {q}"] = ok
        # hydration (the bus) reads the same selection: an owner question's answer reaches it
        bus = MemoryBus(graph_memory=g)
        for q, want in OWNER[:12]:
            got = " ".join(asyncio.run(bus._owner_facts(q)))
            results[f"hydration: {q}"] = all(f"-[{p}]->" in got for p in want)
    for q, edge, keep in TOPIC:
        results[f"topic: {q} | {edge}"] = bool(mem._graph_edges_on_topic(q, [edge])) is keep
    for toks, w, cov in COVERS:
        results[f"covers: {w} ~ {'_'.join(toks)}"] = recall_rules.covers(toks, w) is cov
    for w, tok, same in PAIRS:
        with tempfile.TemporaryDirectory() as d:
            g = GraphMemory(Path(d))
            g.add_triplets([{"subject": "user", "predicate": f"HAS_{tok.upper()}", "object": "x"}], raw=True)
            hit = bool(g.owner_facts_matching(f"what is my {w}?", extended=True))
        results[f"pair: my {w}? ~ HAS_{tok.upper()}"] = hit is same
    with tempfile.TemporaryDirectory() as d:
        g = GraphMemory(Path(d))
        for i, (p, o) in enumerate(EDGES + NEW_EDGES):
            g.add_triplets([{"subject": "user", "predicate": p, "object": o}], raw=True, as_of=1.7e9 + i * 86400)
        for q, want in NEW_OWNER:
            ext = MemoryBus._asks_about_owner(q)
            lines = g.owner_facts_matching(q, extended=ext)
            got = " ".join(lines)
            results[f"NEW owner: {q}"] = all(f"-[{p}]->" in got for p in want)
    for w, tok, same in NEW_PAIRS:
        with tempfile.TemporaryDirectory() as d:
            g = GraphMemory(Path(d))
            g.add_triplets([{"subject": "user", "predicate": f"HAS_{tok.upper()}", "object": "x"}], raw=True)
            hit = bool(g.owner_facts_matching(f"what is my {w}?", extended=True))
        results[f"NEW pair: my {w}? ~ HAS_{tok.upper()}"] = hit is same
    return results



def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = run()
    if a.json:
        print(json.dumps(res, indent=1))
    else:
        for k, v in res.items():
            print(("PASS " if v else "FAIL ") + k)
        print(f"{sum(res.values())}/{len(res)} pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
