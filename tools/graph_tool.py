"""Tool 3: Neo4j graph queries. Build: python -m tools.graph_tool setup ; demo: python -m tools.graph_tool"""
import json
import sys
from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

try:  # the neo4j package is required (pip install -r requirements.txt)
    from neo4j import GraphDatabase
except ImportError:
    GraphDatabase = None

SEGMENTS = [  # (name, description)
    ("New Month-to-Month", "Month-to-month contract, tenure under 12 months"),
    ("Established Month-to-Month", "Month-to-month contract, tenure 12 months or more"),
    ("One Year Contract", "Customers on a one-year contract"),
    ("Two Year Contract", "Customers on a two-year contract"),
]
PLANS = ["DSL", "Fiber optic", "Phone only"]
OFFERS = [  # (name, description, min_tenure, requires_contract_change)
    ("Contract Upgrade Discount", "15% off monthly bill when moving to a one or two year contract", 0, True),
    ("Loyalty Credit", "One-time $50 bill credit for customers with 12+ months of tenure", 12, False),
    ("Free Tech Support 6 Months", "Six months of free TechSupport and OnlineSecurity", 0, False),
    ("Fiber Speed Upgrade", "Free speed tier upgrade for fiber customers for 3 months", 6, False),
    ("Autopay Discount", "$5 monthly discount for switching to automatic payment", 0, False),
    ("Welcome Back Bundle", "Streaming add-on free for 3 months for new customers", 0, False),
]
# segment -> offers available, offer -> plans it applies to
SEGMENT_OFFERS = {
    "New Month-to-Month": ["Contract Upgrade Discount", "Free Tech Support 6 Months", "Autopay Discount", "Welcome Back Bundle"],
    "Established Month-to-Month": ["Contract Upgrade Discount", "Loyalty Credit", "Autopay Discount", "Fiber Speed Upgrade"],
    "One Year Contract": ["Loyalty Credit", "Autopay Discount", "Fiber Speed Upgrade"],
    "Two Year Contract": ["Loyalty Credit", "Free Tech Support 6 Months"],
}
OFFER_PLANS = {"Fiber Speed Upgrade": ["Fiber optic"]}  # all others apply to every plan
REQUIREMENTS = {
    "Contract Upgrade Discount": ["Customer agrees to a 12 or 24 month contract", "Account in good standing"],
    "Loyalty Credit": ["At least 12 months of tenure", "No unpaid balance"],
    "Free Tech Support 6 Months": ["Active internet service", "Account in good standing"],
    "Fiber Speed Upgrade": ["Fiber optic plan", "At least 6 months of tenure"],
    "Autopay Discount": ["Enroll in bank transfer or credit card autopay"],
    "Welcome Back Bundle": ["Customer tenure under 12 months"],
}


def _driver():
    if GraphDatabase is None:
        raise RuntimeError("neo4j package not installed (pip install neo4j)")
    missing = [n for n, v in (("NEO4J_URI", NEO4J_URI), ("NEO4J_USER", NEO4J_USER), ("NEO4J_PASSWORD", NEO4J_PASSWORD)) if not v]
    if missing:
        raise RuntimeError("Neo4j Aura is required. Missing environment variable(s): " + ", ".join(missing)
                           + ". Create a free Aura instance at console.neo4j.io and set NEO4J_URI (neo4j+s://xxxx.databases.neo4j.io), NEO4J_USER and NEO4J_PASSWORD. See README.")
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def setup_graph() -> dict:
    """Create nodes and relationships (idempotent: clears and rebuilds)."""
    with _driver() as d, d.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
        for n, desc in SEGMENTS:
            s.run("CREATE (:Segment {name:$n, description:$d})", n=n, d=desc)
        for p in PLANS:
            s.run("CREATE (:Plan {name:$n})", n=p)
        for n, desc, mt, cc in OFFERS:
            s.run("CREATE (:Offer {name:$n, description:$d, min_tenure:$mt, needs_contract_change:$cc})",
                  n=n, d=desc, mt=mt, cc=cc)
        for seg, offers in SEGMENT_OFFERS.items():
            for o in offers:
                s.run("MATCH (s:Segment {name:$s}),(o:Offer {name:$o}) CREATE (s)-[:ELIGIBLE_FOR]->(o)", s=seg, o=o)
        for o in [x[0] for x in OFFERS]:
            for p in OFFER_PLANS.get(o, PLANS):
                s.run("MATCH (o:Offer {name:$o}),(p:Plan {name:$p}) CREATE (o)-[:APPLIES_TO]->(p)", o=o, p=p)
        for o, reqs in REQUIREMENTS.items():
            for r in reqs:
                s.run("MATCH (o:Offer {name:$o}) CREATE (o)-[:REQUIRES]->(:Requirement {text:$r})", o=o, r=r)
        c = s.run("MATCH (n) RETURN count(n) AS n").single()["n"]
        r = s.run("MATCH ()-[r]->() RETURN count(r) AS n").single()["n"]
    return {"nodes": c, "relationships": r}


def assign_segment(contract: str, tenure_months: float) -> str:
    if contract == "One year":
        return "One Year Contract"
    if contract == "Two year":
        return "Two Year Contract"
    return "New Month-to-Month" if tenure_months < 12 else "Established Month-to-Month"


QUERIES = {
    "offers_for_customer": ("params: contract, tenure, internet_service(optional). Offers the customer segment is eligible for.", None),
    "offer_requirements": ("params: offer (offer name). Eligibility requirements of one offer.", None),
    "list_segments": ("no params. All customer segments.", None),
}


def query_graph(query_type: str, params: dict | None = None) -> dict:
    """Run one of the supported graph queries. Never raises."""
    params = params or {}
    try:
        if query_type not in QUERIES:
            return {"error": f"unknown query_type {query_type!r}. Supported: {list(QUERIES)}"}
        with _driver() as d, d.session() as s:
            if query_type == "list_segments":
                return {"segments": [dict(r) for r in s.run("MATCH (s:Segment) RETURN s.name AS name, s.description AS description")]}
            if query_type == "offer_requirements":
                name = params.get("offer")
                if not name:
                    return {"error": "param 'offer' is required"}
                rows = s.run("MATCH (o:Offer {name:$n}) OPTIONAL MATCH (o)-[:REQUIRES]->(r) "
                             "RETURN o.description AS description, collect(r.text) AS requirements", n=name).data()
                if not rows or rows[0]["description"] is None:
                    return {"error": f"offer not found: {name!r}"}
                return {"offer": name, **rows[0]}
            # offers_for_customer
            if "contract" not in params or "tenure" not in params:
                return {"error": "params 'contract' and 'tenure' are required"}
            try:
                tenure = float(params["tenure"])
            except (TypeError, ValueError):
                return {"error": "tenure must be a number"}
            seg = assign_segment(params["contract"], tenure)
            plan = params.get("internet_service")
            rows = s.run(
                "MATCH (:Segment {name:$seg})-[:ELIGIBLE_FOR]->(o:Offer) WHERE o.min_tenure <= $t "
                "OPTIONAL MATCH (o)-[:APPLIES_TO]->(p:Plan) "
                "WITH o, collect(p.name) AS plans WHERE $plan IS NULL OR $plan IN plans OR "
                "($plan = 'No' AND 'Phone only' IN plans) "
                "OPTIONAL MATCH (o)-[:REQUIRES]->(r) "
                "RETURN o.name AS offer, o.description AS description, collect(r.text) AS requirements ORDER BY o.name",
                seg=seg, t=tenure, plan=plan).data()
            return {"segment": seg, "offers": rows}
    except Exception as e:
        return {"error": f"graph tool failed: {type(e).__name__}: {e}"}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "setup":
        print(setup_graph())
    else:
        print(json.dumps(query_graph("offers_for_customer", {"contract": "Month-to-month", "tenure": 3, "internet_service": "Fiber optic"}), indent=2))
