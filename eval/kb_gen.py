"""A fictional enterprise + clinical knowledge base.

Everything here is invented on purpose: no model can know these facts from
pre-training, so answering correctly *requires* retrieval.  Confusable names
(e.g. "Helix Atlas" vs "Helix Atlas Pro") make retrieval imperfect, the way it
is in real document stores.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

SEED = 7


@dataclass
class Doc:
    id: str
    title: str
    text: str


FIRST = ["Mara", "Tobias", "Ines", "Kenji", "Priya", "Lucas", "Amara", "Jonas",
         "Selin", "Dmitri", "Noor", "Felix", "Rosa", "Arjun", "Elena", "Omar"]
LAST = ["Okafor", "Lindqvist", "Haddad", "Moreau", "Tanaka", "Ruiz", "Nakamura",
        "Brennan", "Kowalski", "Sato", "Varga", "Achebe", "Duarte", "Iyer"]
TEAMS = ["Orion", "Kestrel", "Basalt", "Juniper", "Halcyon", "Quarry", "Meridian",
         "Tundra", "Cobalt", "Lantern", "Sable", "Vireo"]
CITIES = ["Lisbon", "Pune", "Austin", "Tallinn", "Osaka", "Nairobi", "Montreal",
          "Krakow", "Bogota", "Leeds", "Perth", "Seoul"]
PRODUCT_BASES = ["Atlas", "Nimbus", "Quill", "Ember", "Drift", "Vector", "Harbor",
                 "Pulse", "Cinder", "Lumen", "Orbit", "Mosaic"]
PRODUCT_SUFFIXES = ["", " Pro", " Max"]
DRUGS = ["Zorvatin", "Melaprine", "Tavoxil", "Quenidrol", "Brivastat", "Olanecor",
         "Fendralix", "Peloquine", "Sarvutan", "Dexilore", "Monterapin", "Kavelux",
         "Ultrazem", "Ribocaine", "Velnatrin", "Ostrafen", "Calopram", "Nitrivox"]
DRUG_CLASSES = ["beta-channel modulator", "serotonergic agent", "CYP3A4 inhibitor",
                "anticoagulant", "loop diuretic", "MAO-B inhibitor"]
POLICY_TOPICS = [
    ("contract termination notice period", "days", [30, 45, 60, 90]),
    ("data retention period for customer logs", "days", [90, 180, 365, 730]),
    ("maximum late payment penalty", "percent", [2, 5, 8, 10]),
    ("breach notification deadline", "hours", [24, 48, 72, 96]),
    ("non-compete duration for senior staff", "months", [6, 12, 18, 24]),
    ("warranty period for hardware units", "months", [12, 24, 36]),
    ("audit log retention for financial records", "years", [5, 7, 10]),
    ("probation period for new contractors", "days", [30, 60, 90]),
    ("cooling-off period for consumer contracts", "days", [7, 14, 21]),
    ("maximum liability cap", "percent of annual fees", [50, 100, 150, 200]),
]

FILLER = [
    "This record is maintained by the internal documentation group.",
    "Last reviewed during the quarterly compliance cycle.",
    "Questions about this entry should go through the service desk.",
    "Earlier revisions of this page are kept in the archive.",
]


class KnowledgeBase:
    def __init__(self, seed: int = SEED):
        rng = random.Random(seed)
        self.docs: dict[str, Doc] = {}
        self.teams: dict[str, dict] = {}
        self.products: dict[str, dict] = {}
        self.drugs: dict[str, dict] = {}
        self.policies: dict[str, dict] = {}

        used = set()
        for i, t in enumerate(TEAMS):
            while True:
                lead = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
                if lead not in used:
                    used.add(lead)
                    break
            self.teams[t] = {"lead": lead, "city": CITIES[i], "size": rng.randint(4, 30)}
            did = f"team:{t.lower()}"
            self.docs[did] = Doc(did, f"Team {t}",
                                 f"Team {t} is led by {lead} and is based in {CITIES[i]}. "
                                 f"The team has {self.teams[t]['size']} engineers. "
                                 + rng.choice(FILLER))

        for base in PRODUCT_BASES:
            for suf in PRODUCT_SUFFIXES:
                name = f"Helix {base}{suf}"
                p = {
                    "refund_days": rng.choice([14, 30, 45, 60, 90]),
                    "price": rng.choice([9, 19, 29, 49, 79, 129, 249]),
                    "team": rng.choice(TEAMS),
                    "sla": rng.choice(["99.5", "99.9", "99.95", "99.99"]),
                }
                self.products[name] = p
                did = "prod:" + name.lower().replace(" ", "-")
                self.docs[did] = Doc(did, name,
                                     f"{name} is a Helix Systems subscription product priced at "
                                     f"${p['price']} per month. Customers of {name} may request a "
                                     f"full refund within {p['refund_days']} days of purchase. "
                                     f"{name} carries an uptime SLA of {p['sla']}% and is owned "
                                     f"by Team {p['team']}. " + rng.choice(FILLER))

        for d in DRUGS:
            cls = rng.choice(DRUG_CLASSES)
            avoid = rng.choice([c for c in DRUG_CLASSES if c != cls])
            dose = rng.choice([150, 200, 300, 400, 600, 800, 1200, 2400])
            self.drugs[d] = {"class": cls, "avoid_class": avoid, "max_dose": dose}
            did = f"drug:{d.lower()}"
            self.docs[did] = Doc(did, d,
                                 f"{d} is a {cls} listed in the Varonex clinical formulary. "
                                 f"The maximum daily dose of {d} for adults is {dose} mg. "
                                 f"{d} must not be co-administered with any {avoid}. "
                                 + rng.choice(FILLER))

        for i, (topic, unit, values) in enumerate(POLICY_TOPICS):
            sec = f"{i + 3}.{rng.randint(1, 9)}"
            val = rng.choice(values)
            self.policies[topic] = {"section": sec, "value": val, "unit": unit, "values": values}
            did = f"policy:{sec}"
            self.docs[did] = Doc(did, f"Policy section {sec}",
                                 f"Helix master services agreement, section {sec}: the {topic} "
                                 f"is {val} {unit}. " + rng.choice(FILLER))

    def doc_id_for_product(self, name: str) -> str:
        """File name of a product's document."""
        return "prod:" + name.lower().replace(" ", "-")

    def all_docs(self) -> list[Doc]:
        """Every document of the knowledge base."""
        return list(self.docs.values())
