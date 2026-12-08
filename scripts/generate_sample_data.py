"""Generate a realistic, fully synthetic multi-format dataset for a fictional
telecom company ("Acme Mobile").

Produces a mix of STRUCTURED and UNSTRUCTURED sources, deliberately messy:
  sample_data/
    crm/crm.db                 SQLite: customers, agents, tickets   (structured / SQL)
    transcripts/*.json         Contact-center call transcripts       (semi-structured, contains PII)
    knowledge/*.md, *.html     Help-center articles                  (unstructured)
    policies/*.pdf, *.docx     Policy documents                      (unstructured, binary docs)
    catalog/plans.json         Product catalog (REST-API style page) (semi-structured)

All names, numbers and emails are fake. Deterministic via a fixed seed.
"""
from __future__ import annotations

import json
import random
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

SEED = 42
rng = random.Random(SEED)

FIRST = ["Maria", "James", "Priya", "Chen", "Fatima", "Lucas", "Aisha", "Diego", "Hannah", "Omar",
         "Sofia", "Ravi", "Emily", "Kenji", "Grace", "Mateo", "Zara", "Noah", "Leila", "Ethan"]
LAST = ["Garcia", "Smith", "Patel", "Wang", "Khan", "Silva", "Johnson", "Lopez", "Mueller", "Haddad",
        "Rossi", "Iyer", "Brown", "Tanaka", "Kim", "Fernandez", "Ali", "Davis", "Nasser", "Clark"]
CITIES = ["Palo Alto", "San Jose", "Austin", "Seattle", "Denver", "Chicago", "Boston", "Atlanta"]
PLANS = [
    {"plan_id": "PLN-100", "name": "Starter 5GB", "monthly_price": 25.0, "data_gb": 5, "roaming": False},
    {"plan_id": "PLN-200", "name": "Unlimited Plus", "monthly_price": 55.0, "data_gb": None, "roaming": True},
    {"plan_id": "PLN-300", "name": "Family Share 4 Lines", "monthly_price": 140.0, "data_gb": None, "roaming": True},
    {"plan_id": "PLN-400", "name": "Business Pro", "monthly_price": 75.0, "data_gb": None, "roaming": True},
]

# Call scenarios: (intent, customer lines, agent lines, resolved?)
SCENARIOS = {
    "billing_dispute": (
        ["Hi, I was charged twice on my last bill and I'm really frustrated.",
         "It shows two charges of fifty five dollars on the same day.",
         "My account email is {email} and my number is {phone}.",
         "Okay, thank you, that is helpful."],
        ["I'm sorry about that, let me look into your billing history.",
         "I can see the duplicate charge. I've issued a refund which takes 3 to 5 business days.",
         "Per our billing policy, duplicate charges are always refunded in full.",
         "Is there anything else I can help you with today?"], True),
    "roaming": (
        ["I'm traveling to Japan next week. Will my phone work there?",
         "I'm on the {plan} plan. Do I need to pay extra?",
         "Great, can you turn international roaming on for me?",
         "Perfect, thanks so much!"],
        ["Happy to help with international roaming.",
         "Your plan includes roaming in over 200 countries, Japan is included at no extra cost.",
         "Done, roaming is now enabled. Data speeds abroad may be reduced after 5GB.",
         "Have a great trip!"], True),
    "cancellation": (
        ["I want to cancel my service. The coverage at my house is terrible.",
         "I've had dropped calls every day for a month. This is unacceptable.",
         "No, I don't want a discount, I just want to cancel.",
         "Fine. What is the early termination fee?"],
        ["I'm sorry to hear about the coverage problems.",
         "Before you go, I can offer a free network extender or 20 percent off for six months.",
         "I understand. I've started the cancellation request.",
         "Since you are within the contract period, the early termination fee is 150 dollars."], False),
    "device_issue": (
        ["My phone won't connect to 5G anymore after the update.",
         "I already restarted it twice. It still shows LTE only.",
         "Oh that worked! It's showing 5G now.",
         "Thanks, appreciate it."],
        ["Let's troubleshoot that together.",
         "Please go to settings, mobile network, and reset network settings. Then toggle airplane mode.",
         "Excellent, the network reset usually fixes it after a software update.",
         "You're welcome. Have a good day!"], True),
    "plan_upgrade": (
        ["I keep running out of data every month. What are my options?",
         "How much is Unlimited Plus?",
         "That sounds good, please upgrade me starting today.",
         "Awesome, thank you."],
        ["I can definitely help you find a better plan.",
         "Unlimited Plus is 55 dollars per month and includes unlimited data and roaming.",
         "Done! Your plan is upgraded and the change is prorated on your next bill.",
         "Thanks for being an Acme Mobile customer."], True),
    "payment_issue": (
        ["My autopay failed and now my line is suspended.",
         "I updated my card, the number is {card}. Can you retry it?",
         "This is really annoying, I need my phone for work.",
         "Okay, it's working now."],
        ["I apologize for the inconvenience, let me check the payment status.",
         "For security, please don't share full card numbers on calls. I've sent you a secure payment link instead.",
         "Payment received. I've restored your service, it may take up to 15 minutes.",
         "Thank you for your patience."], True),
}

KB_ARTICLES = {
    "international-roaming": ("International Roaming Guide",
        "Unlimited Plus, Family Share and Business Pro plans include international roaming in over 200 "
        "countries at no extra cost. Starter plans pay $10 per day for roaming passes. High speed data "
        "abroad is limited to 5GB per billing cycle, after which speeds are reduced to 256kbps. To enable "
        "roaming, open the Acme app, go to Settings > Travel, and toggle International Roaming. Roaming "
        "can also be enabled by a support agent. Calls to the United States while abroad are free on "
        "eligible plans."),
    "billing-disputes": ("How to Dispute a Charge",
        "If you see a charge you don't recognize, contact support within 60 days of the statement date. "
        "Duplicate charges are refunded in full within 3 to 5 business days. Disputed charges under $100 "
        "can be credited immediately by a tier 1 agent; larger amounts require supervisor approval. "
        "Refunds are returned to the original payment method."),
    "5g-troubleshooting": ("Troubleshooting 5G Connectivity",
        "If your device shows LTE instead of 5G: 1) confirm you are in a 5G coverage area, 2) make sure "
        "5G is enabled under Settings > Mobile Network, 3) reset network settings, 4) toggle airplane "
        "mode for 10 seconds. After a software update, a network settings reset resolves most issues. "
        "If the issue persists, the SIM card may need to be replaced at a retail store."),
    "autopay": ("Autopay and Payment Failures",
        "When an autopay payment fails, we retry automatically after 3 days. If the balance stays unpaid "
        "for 10 days, service is suspended. Service is restored within 15 minutes after payment. Agents "
        "must never take full card numbers verbally; always send a secure payment link (PCI compliance)."),
    "plan-changes": ("Changing Your Plan",
        "You can upgrade your plan at any time and the change is prorated on your next bill. Downgrades "
        "take effect at the start of the next billing cycle. Unlimited Plus costs $55 per month per line. "
        "Business Pro costs $75 per line and includes priority support."),
    "network-extender": ("Free Network Extender Program",
        "Customers with poor indoor coverage can request a free network extender. The device connects to "
        "home broadband and creates a small cell with full bars. Eligibility requires 3 or more "
        "coverage complaints in 90 days. Extenders ship in 2 business days."),
}

POLICIES = {
    "early_termination_policy": ("Early Termination Fee Policy",
        ["Customers who cancel service during a 24 month contract owe an early termination fee (ETF).",
         "The ETF is 150 dollars in months 1 to 12 and 75 dollars in months 13 to 24.",
         "The ETF is waived when the customer documents persistent coverage failure, defined as 3 or more "
         "logged coverage tickets within 90 days, and a network extender did not resolve the problem.",
         "Retention offers (discounts or a network extender) must be presented before processing a cancellation."]),
    "pci_data_handling": ("Payment Card and PII Handling Standard",
        ["Agents must never record, repeat, or store full primary account numbers (PAN).",
         "All call recordings and transcripts are automatically redacted for card numbers, emails, and phone numbers "
         "before entering the analytics data lake.",
         "Access to unredacted data is restricted to the compliance team and is audited quarterly.",
         "Data retention for transcripts is 18 months, after which records are purged."]),
}


def fake_phone() -> str:
    return f"({rng.randint(200, 989)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}"


def fake_card() -> str:
    return "4" + "".join(str(rng.randint(0, 9)) for _ in range(3)) + " " + " ".join(
        "".join(str(rng.randint(0, 9)) for _ in range(4)) for _ in range(3))


def build_crm(out: Path, n_customers: int = 40, n_agents: int = 8) -> tuple[list[dict], list[dict]]:
    out.mkdir(parents=True, exist_ok=True)
    db = out / "crm.db"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE customers (customer_id TEXT PRIMARY KEY, first_name TEXT, last_name TEXT, email TEXT,
                                phone TEXT, city TEXT, plan_id TEXT, tenure_months INTEGER,
                                lifetime_value REAL, updated_at TEXT);
        CREATE TABLE agents (agent_id TEXT PRIMARY KEY, name TEXT, team TEXT, hire_date TEXT, updated_at TEXT);
        CREATE TABLE tickets (ticket_id TEXT PRIMARY KEY, customer_id TEXT, category TEXT, status TEXT,
                              priority TEXT, created_at TEXT, updated_at TEXT);
        """
    )
    base = datetime(2026, 11, 1)
    customers, agents = [], []
    for i in range(n_customers):
        f, l = rng.choice(FIRST), rng.choice(LAST)
        c = {
            "customer_id": f"CUS-{1000 + i}", "first_name": f, "last_name": l,
            "email": f"{f.lower()}.{l.lower()}{i}@example.com", "phone": fake_phone(),
            "city": rng.choice(CITIES), "plan_id": rng.choice(PLANS)["plan_id"],
            "tenure_months": rng.randint(1, 72), "lifetime_value": round(rng.uniform(150, 6000), 2),
            "updated_at": (base + timedelta(hours=i)).isoformat(),
        }
        customers.append(c)
        con.execute("INSERT INTO customers VALUES (:customer_id,:first_name,:last_name,:email,:phone,:city,"
                    ":plan_id,:tenure_months,:lifetime_value,:updated_at)", c)
    for i in range(n_agents):
        a = {"agent_id": f"AGT-{10 + i}", "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
             "team": rng.choice(["Billing", "Technical", "Retention", "General"]),
             "hire_date": f"20{rng.randint(18, 25)}-0{rng.randint(1, 9)}-15",
             "updated_at": base.isoformat()}
        agents.append(a)
        con.execute("INSERT INTO agents VALUES (:agent_id,:name,:team,:hire_date,:updated_at)", a)
    for i in range(60):
        created = base + timedelta(hours=rng.randint(0, 700))
        con.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?)", (
            f"TCK-{5000 + i}", rng.choice(customers)["customer_id"],
            rng.choice(["coverage", "billing", "device", "payment", "plan"]),
            rng.choice(["open", "closed", "closed", "pending"]), rng.choice(["low", "medium", "high"]),
            created.isoformat(), (created + timedelta(hours=rng.randint(1, 48))).isoformat()))
    con.commit()
    con.close()
    return customers, agents


def build_transcripts(out: Path, customers, agents, n_calls: int = 30) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    plan_names = {p["plan_id"]: p["name"] for p in PLANS}
    start = datetime(2026, 11, 3, 9, 0)
    cancellers = []
    for i in range(n_calls):
        intent = rng.choice(list(SCENARIOS))
        cust_lines, agent_lines, resolved = SCENARIOS[intent]
        cust, agent = rng.choice(customers), rng.choice(agents)
        if intent == "cancellation":
            cancellers.append(cust["customer_id"])
        t, turns = 0.0, []
        for c_line, a_line in zip(cust_lines, agent_lines):
            for speaker, text in (("customer", c_line), ("agent", a_line)):
                text = text.format(email=cust["email"], phone=cust["phone"], card=fake_card(),
                                   plan=plan_names[cust["plan_id"]])
                dur = round(len(text.split()) * 0.4 + rng.uniform(0.5, 2.0), 1)
                turns.append({"speaker": speaker, "start_sec": round(t, 1), "end_sec": round(t + dur, 1), "text": text})
                t += dur + rng.uniform(0.2, 1.5)
        call = {
            "call_id": f"CALL-{20000 + i}",
            "started_at": (start + timedelta(minutes=37 * i)).isoformat(),
            "channel": rng.choice(["voice", "voice", "voice", "chat"]),
            "agent_id": agent["agent_id"], "customer_id": cust["customer_id"],
            "language": "en", "resolved": resolved, "turns": turns,
        }
        # Introduce realistic messiness: a few files with missing fields / different casing.
        if i % 11 == 0:
            call.pop("channel")
        (out / f"{call['call_id']}.json").write_text(json.dumps(call, indent=2))
    # One deliberately corrupt file to exercise the dead-letter path.
    (out / "CALL-CORRUPT.json").write_text('{"call_id": "CALL-BAD", "turns": [ {"speaker": ')
    return cancellers


def add_coverage_history(db: Path, customer_ids: list[str]) -> None:
    """Customers who call to cancel usually have a coverage-complaint history - seed it
    so the churn-risk SQL (sql/analytics.sql) has a real signal to find."""
    con = sqlite3.connect(db)
    for n, cid in enumerate(dict.fromkeys(customer_ids)):
        for k in range(rng.randint(1, 3)):
            ts = datetime(2026, 11, 20, 8) + timedelta(hours=n * 3 + k)
            con.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?)", (
                f"TCK-{6000 + n * 10 + k}", cid, "coverage", rng.choice(["open", "pending"]), "high",
                ts.isoformat(), ts.isoformat()))
    con.commit()
    con.close()


def build_knowledge(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for i, (slug, (title, body)) in enumerate(KB_ARTICLES.items()):
        if i % 2 == 0:
            (out / f"{slug}.md").write_text(f"# {title}\n\n_Last reviewed: 2026-10-0{i+1}_\n\n{body}\n")
        else:
            (out / f"{slug}.html").write_text(
                f"<html><head><title>{title}</title><style>body{{font:14px}}</style>"
                f"<script>trackPageView()</script></head><body><nav>Home | Support</nav>"
                f"<h1>{title}</h1><p>{body}</p><footer>© Acme Mobile</footer></body></html>")


def build_policies(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    import docx

    items = list(POLICIES.items())
    slug, (title, paras) = items[0]
    c = canvas.Canvas(str(out / f"{slug}.pdf"), pagesize=letter)
    c.setTitle(title)
    y = 740
    c.setFont("Helvetica-Bold", 14); c.drawString(72, y, title); y -= 30
    c.setFont("Helvetica", 10)
    for p in paras:
        words, line = p.split(), ""
        for w in words:
            if len(line) + len(w) > 90:
                c.drawString(72, y, line); y -= 14; line = ""
            line += w + " "
        c.drawString(72, y, line); y -= 24
    c.showPage(); c.save()

    slug, (title, paras) = items[1]
    d = docx.Document()
    d.add_heading(title, 1)
    for p in paras:
        d.add_paragraph(p)
    d.save(out / f"{slug}.docx")


def build_catalog(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # Shaped like a paginated REST response
    (out / "plans.json").write_text(json.dumps({"data": PLANS, "next": None}, indent=2))


def main(root: str = "sample_data") -> None:
    r = Path(root)
    customers, agents = build_crm(r / "crm")
    cancellers = build_transcripts(r / "transcripts", customers, agents)
    add_coverage_history(r / "crm" / "crm.db", cancellers)
    build_knowledge(r / "knowledge")
    build_policies(r / "policies")
    build_catalog(r / "catalog")
    print(f"Sample data written to {r.resolve()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
