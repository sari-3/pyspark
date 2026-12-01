"""
generate_data.py - builds the course dataset for "PySpark for Data Engineering".

Meridian Insurance is a fictional UK insurer. The data is synthetic and
deliberately messy, so that cleaning and data-quality work is realistic.

    python generate_data.py            # default size (a few thousand rows)
    python generate_data.py --scale 50 # 50x bigger, for the performance module

Outputs (in ./data):
    customers.csv   customer master data (with exact duplicates, untidy text, missing postcodes)
    policies.csv    one row per policy (Motor, Home, Pet, Travel)
    claims.jsonl    one JSON object per line (amounts as text, mixed date formats,
                    negative and missing amounts, claims for policies that do not exist)
    claim_events/   optional Week 4 warm-up: one Parquet file per year with every status
                    change on every claim (duplicates, untidy and abbreviated statuses,
                    missing timestamps). Needs pyarrow, which Databricks already has.
"""
import argparse
import csv
import json
import os
import random
from datetime import date, datetime, timedelta

FIRST = ["Amelia", "Oliver", "Isla", "George", "Ava", "Noah", "Mia", "Arthur", "Grace", "Leo",
         "Freya", "Oscar", "Lily", "Harry", "Sophia", "Jack", "Priya", "Mohammed", "Chloe", "Kwame",
         "Zara", "Ethan", "Aisha", "Callum", "Niamh", "Rhys", "Mei", "Tomasz", "Eilidh", "Sanjay"]
LAST = ["Smith", "Jones", "Taylor", "Brown", "Williams", "Wilson", "Johnson", "Davies", "Patel",
        "Robinson", "Wright", "Thompson", "Evans", "Walker", "White", "Roberts", "Green", "Hall",
        "Khan", "Lewis", "Clarke", "Hughes", "Edwards", "Murphy", "Campbell", "Nowak", "Okafor"]
REGIONS = ["London", "South East", "South West", "Midlands", "North West", "North East",
           "Yorkshire", "Scotland", "Wales", "East of England"]
POSTCODE_AREAS = ["SW1A", "EC2V", "M1", "B2", "LS1", "NE1", "CF10", "EH1", "BS1", "NR1", "G1", "L1"]
PRODUCTS = {"Motor": (350, 1400), "Home": (180, 900), "Pet": (90, 600), "Travel": (40, 250)}
CLAIM_TYPES = {"Motor": ["Collision", "Theft", "Windscreen"],
               "Home": ["Escape of water", "Storm", "Theft", "Accidental damage"],
               "Pet": ["Illness", "Injury"],
               "Travel": ["Cancellation", "Medical", "Lost baggage"]}
CLAIM_SIZE = {"Motor": 6.9, "Home": 6.5, "Pet": 6.2, "Travel": 5.0}  # log-normal mu per product


def messy_case(s, rng):
    """Return the text in a random, inconsistent style (as real source systems do)."""
    choice = rng.random()
    if choice < 0.70:
        return s
    if choice < 0.80:
        return s.upper()
    if choice < 0.90:
        return s.lower()
    return f"  {s} "


def rand_date(rng, start, end):
    return start + timedelta(days=rng.randint(0, (end - start).days))


def main(scale=1, out="data", seed=42):
    rng = random.Random(seed)
    os.makedirs(out, exist_ok=True)
    n_customers, n_policies, n_claims = 2000 * scale, 3500 * scale, 1800 * scale

    # ---------- customers ----------
    customers = []
    for i in range(1, n_customers + 1):
        dob = rand_date(rng, date(1950, 1, 1), date(2005, 12, 31))
        postcode = "" if rng.random() < 0.04 else \
            f"{rng.choice(POSTCODE_AREAS)} {rng.randint(1, 9)}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}"
        if postcode and rng.random() < 0.3:
            postcode = postcode.lower()
        customers.append({
            "customer_id": f"C{i:06d}",
            "first_name": messy_case(rng.choice(FIRST), rng),
            "last_name": messy_case(rng.choice(LAST), rng),
            "date_of_birth": dob.isoformat(),
            "postcode": postcode,
            "region": messy_case(rng.choice(REGIONS), rng),
            "signup_date": rand_date(rng, date(2015, 1, 1), date(2025, 12, 31)).isoformat(),
        })
    dupes = rng.sample(customers, k=max(1, int(n_customers * 0.03)))  # 3% exact duplicate rows
    rows = customers + [dict(d) for d in dupes]
    rng.shuffle(rows)
    with open(os.path.join(out, "customers.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(customers[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # ---------- policies ----------
    policies = []
    for i in range(1, n_policies + 1):
        product = rng.choices(list(PRODUCTS), weights=[40, 30, 15, 15])[0]
        lo, hi = PRODUCTS[product]
        start = rand_date(rng, date(2023, 1, 1), date(2026, 6, 30))
        end = start + timedelta(days=364)
        status = "ACTIVE" if end >= date(2026, 11, 1) else rng.choice(["LAPSED", "CANCELLED", "EXPIRED"])
        policies.append({
            "policy_id": f"P{i:07d}",
            "customer_id": f"C{rng.randint(1, n_customers):06d}",
            "product": product,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "annual_premium": f"{rng.uniform(lo, hi):.2f}",
            "status": status,
        })
    with open(os.path.join(out, "policies.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(policies[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(policies)

    # ---------- claims ----------
    claim_info = []
    with open(os.path.join(out, "claims.jsonl"), "w") as f:
        for i in range(1, n_claims + 1):
            pol = rng.choice(policies)
            orphan = rng.random() < 0.02                     # claim for an unknown policy
            pid = f"P{n_policies + rng.randint(1, 9999):07d}" if orphan else pol["policy_id"]
            start = date.fromisoformat(pol["start_date"])
            cdate = min(start + timedelta(days=rng.randint(0, 364)), date(2026, 11, 20))
            d = rng.random()
            date_txt = cdate.isoformat() if d < 0.85 else cdate.strftime("%d/%m/%Y") if d < 0.995 else "N/A"
            amount = round(rng.lognormvariate(CLAIM_SIZE[pol["product"]], 1.0), 2)
            r = rng.random()
            if r < 0.04:
                amount_txt = None                            # missing
            elif r < 0.06:
                amount_txt = f"-{amount:.2f}"                # negative: a data-entry error
            elif r < 0.40:
                amount_txt = f"£{amount:,.2f}"               # currency symbol and thousands separator
            else:
                amount_txt = f"{amount:.2f}"
            rec = {
                "claim_id": f"CL{i:07d}",
                "policy_id": None if rng.random() < 0.01 else pid,
                "claim_date": date_txt,
                "claim_type": rng.choice(CLAIM_TYPES[pol["product"]]),
                "claim_amount": amount_txt,
                "status": rng.choice(["OPEN", "SETTLED", "SETTLED", "SETTLED", "REJECTED"]),
            }
            f.write(json.dumps(rec) + "\n")
            claim_info.append((rec["claim_id"], cdate, pol["product"]))
    n_events = write_claim_events(claim_info, out, seed)
    print(f"Wrote {len(rows)} customers, {len(policies)} policies, {n_claims} claims, {n_events} claim events to ./{out}")


# How long a claim typically waits in each status, in days (min, max), by product.
STATUS_WAIT = {
    "Received": {"Motor": (1, 5), "Home": (1, 5), "Pet": (1, 4), "Travel": (1, 4)},
    "Investigating": {"Motor": (4, 14), "Home": (10, 32), "Pet": (2, 9), "Travel": (2, 8)},
    "Agreed": {"Motor": (3, 12), "Home": (3, 12), "Pet": (2, 8), "Travel": (2, 8)},
}
AS_OF = datetime(2026, 11, 20, 23, 59)


def messy_status(status, rng):
    """Source systems write the same status many ways."""
    r = rng.random()
    if r < 0.003:
        return "?"
    if status == "Settled" and r < 0.20:
        return "STLD"
    if status == "Investigating" and r < 0.10:
        return "INVSTG"
    if r < 0.30:
        return messy_case(status, rng)
    return status


def write_claim_events(claim_info, out, seed):
    """Status history for every claim, one Parquet file per year of the event."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        print("pyarrow not installed: skipping claim_events (only needed for the optional exercises)")
        return 0
    rng = random.Random(seed + 1)        # separate stream: the other files stay identical
    events = []
    for claim_id, cdate, product in claim_info:
        ts = datetime(cdate.year, cdate.month, cdate.day, rng.randint(8, 17), rng.randint(0, 59))
        path = ["Received", "Investigating"] + (["Agreed", "Settled"] if rng.random() < 0.85 else ["Rejected"])
        for k, status in enumerate(path):
            if ts > AS_OF:
                break                    # not happened yet: the claim is still open
            events.append({"claim_id": claim_id, "status": status, "event_ts": ts,
                           "handler_id": f"H{rng.randint(1, 24):02d}"})
            if status in STATUS_WAIT:
                lo, hi = STATUS_WAIT[status][product]
                ts = ts + timedelta(days=rng.uniform(lo, hi))
    rows = []
    for i, e in enumerate(events, start=1):
        rows.append({"event_id": f"E{i:08d}", "claim_id": e["claim_id"], "status": messy_status(e["status"], rng),
                     "event_ts": None if rng.random() < 0.004 else e["event_ts"], "handler_id": e["handler_id"],
                     "_year": e["event_ts"].year})
    rows += [dict(r) for r in rng.sample(rows, k=len(rows) // 100)]   # 1% exact duplicates
    rng.shuffle(rows)
    folder = os.path.join(out, "claim_events")
    os.makedirs(folder, exist_ok=True)
    schema = pa.schema([("event_id", pa.string()), ("claim_id", pa.string()), ("status", pa.string()),
                        ("event_ts", pa.timestamp("us", tz="UTC")), ("handler_id", pa.string())])
    for year in sorted({r["_year"] for r in rows}):
        part = [{k: v for k, v in r.items() if k != "_year"} for r in rows if r["_year"] == year]
        pq.write_table(pa.Table.from_pylist(part, schema=schema), os.path.join(folder, f"claim_events_{year}.parquet"))
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    main(scale=a.scale, out=a.out)
