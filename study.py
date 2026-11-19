"""Evaluate a purchase-based recommender on each customer's next future basket."""

import hashlib
import io
import json
import sqlite3
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
CUTOFF = pd.Timestamp("2011-10-01")
SHA = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
K = 10


def load():
    path = HERE / "data" / "raw" / "uci.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=90) as response:
            content = response.read(70_000_001)
        if hashlib.sha256(content).hexdigest() != SHA:
            raise ValueError("UCI download has an unexpected SHA-256.")
        staging = path.with_suffix(".part")
        staging.write_bytes(content)
        staging.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("UCI archive checksum mismatch.")
    with ZipFile(path) as archive:
        raw = pd.read_excel(io.BytesIO(archive.read("online_retail_II.xlsx")), sheet_name=1)
    cells = raw.rename(columns={
        "Invoice": "invoice", "StockCode": "item", "Quantity": "quantity",
        "InvoiceDate": "timestamp", "Price": "price", "Customer ID": "customer",
    })
    product = cells.item.astype(str).str.upper()
    mask = (cells.customer.notna() & cells.timestamp.notna() & cells.price.gt(0) & cells.quantity.gt(0)
            & ~cells.invoice.astype(str).str.startswith("C")
            & product.str.fullmatch(r"\d{5}[A-Z]{0,2}"))
    selected = cells.loc[mask, ["invoice", "customer", "timestamp", "quantity", "price"]].copy()
    selected["item"] = product[mask]
    selected = selected.astype({"customer": "int64", "invoice": "str"})
    selected["net_sales"] = selected.quantity * selected.price
    return selected, {
        "source_rows": len(raw), "retained_rows": len(selected), "excluded_rows": int((~mask).sum()),
        "missing_customer_rows": int(raw["Customer ID"].isna().sum()),
        "nonpositive_quantity_rows": int(raw.Quantity.le(0).sum()),
    }


def split(purchases):
    historical = purchases[purchases.timestamp < CUTOFF].copy()
    future = purchases[purchases.timestamp >= CUTOFF].copy()
    earliest = future.sort_values(["timestamp", "invoice"]).drop_duplicates("customer")[["customer", "invoice"]]
    baskets = future.merge(earliest, on=["customer", "invoice"], how="inner", validate="many_to_one")
    return historical, baskets


def rfm(train):
    participant = train[["customer", "invoice", "net_sales"]].assign(day=train.timestamp.dt.strftime("%Y-%m-%d"))
    with sqlite3.connect(":memory:") as database:
        participant.to_sql("purchases", database, index=False)
        return pd.read_sql_query(
            (HERE / "rfm.sql").read_text(), database, params={"cutoff": str(CUTOFF.date())},
        )


def ranking(predicted, target):
    gains = [int(item in target) for item in predicted]
    discount = np.log2(np.arange(2, len(predicted) + 2))
    ideal = min(len(target), len(predicted))
    return float(sum(gains) / len(target)), float((gains / discount).sum() / (1 / discount[:ideal]).sum())


def experiment(train, baskets):
    users = pd.Index(sorted(train.customer.unique()))
    items = pd.Index(sorted(train.item.unique()))
    catalog = set(items)
    pairs = train.drop_duplicates(["customer", "item"])
    interactions = csr_matrix(
        (np.ones(len(pairs), dtype=np.float64), (users.get_indexer(pairs.customer), items.get_indexer(pairs.item))),
        shape=(len(users), len(items)),
    )
    trend = np.asarray(interactions.sum(axis=0)).ravel()
    popularity = np.argsort(-trend, kind="stable")[:K]
    model = TruncatedSVD(n_components=48, n_iter=8, random_state=1511)
    profiles = model.fit_transform(interactions)
    history = train.groupby(["customer", "item"], sort=True).invoice.nunique()
    records = []
    for person, cart in baskets.groupby("customer"):
        truth = set(cart.item)
        index = users.get_indexer([person])[0]
        catalog_hits = len(truth & catalog)
        models = {"Popularity": popularity}
        if index >= 0:
            recent = history.loc[person].sort_values(ascending=False, kind="stable").index
            repeat = list(dict.fromkeys([*items.get_indexer(recent), *popularity]))[:K]
            collaborative = np.argsort(-(profiles[index] @ model.components_), kind="stable")[:K]
            models.update({"Repeat purchase": repeat, "Collaborative SVD": collaborative})
        else:
            models.update({"Repeat purchase": popularity, "Collaborative SVD": popularity})
        for label, result in models.items():
            recall, ndcg = ranking(items[list(result)], truth)
            records.append(dict(segment="Warm" if index >= 0 else "Cold", model=label, recall=recall,
                                ndcg=ndcg, target_products=len(truth), catalog_products=catalog_hits))
    return pd.DataFrame(records), interactions


def simulate_ab():
    rng = np.random.default_rng(1511)
    rows = []
    for arm, click_probability, conversion_given_click in (("Control", .24, .20), ("Treatment", .26, .21)):
        views = 12_000
        clicks = int(rng.binomial(views, click_probability))
        orders = int(rng.binomial(clicks, conversion_given_click))
        rows.append({"arm": arm, "views": views, "clicks": clicks, "orders": orders, "conversion": orders / views})
    a, b = rows
    change = b["conversion"] - a["conversion"]
    sigma = np.sqrt(sum(row["conversion"] * (1 - row["conversion"]) / row["views"] for row in rows))
    return {"kind": "SIMULATED", "arms": rows, "difference": change,
            "wald_ci95": [float(change - 1.96 * sigma), float(change + 1.96 * sigma)]}


def plot(train, segments, results, interactions, ab):
    target = HERE / "reports" / "figures"
    target.mkdir(parents=True, exist_ok=True)

    def save(fig, key, note="UCI Online Retail II · 2010–2011 workbook"):
        fig.text(.02, .01, note, fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, .99))
        fig.savefig(target / f"{key}.png", dpi=165, facecolor="#f8faf9")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    order = results.pivot(index="model", columns="segment", values="recall_at_10")
    order.plot.barh(ax=ax, color=["#859899", "#157a63"])
    ax.set(title="Recall@10 by customer history", xlabel="Mean next-basket recall")
    save(fig, "ranking")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.barh(segments.segment, segments.customers, color="#157a63")
    ax.set(title="Pre-cutoff SQL customer segments", xlabel="Customers")
    save(fig, "rfm")

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    top_users = np.argsort(-interactions.getnnz(axis=1))[:60]
    top_items = np.argsort(-interactions.getnnz(axis=0))[:80]
    ax.imshow(interactions[top_users][:, top_items].toarray(), cmap="Greens", aspect="auto")
    ax.set(title="Purchases among high-activity customers and items", xlabel="Product popularity rank",
           ylabel="Customer assortment-size rank")
    save(fig, "interaction-matrix")

    fig, ax = plt.subplots(figsize=(8.1, 4.8))
    sales = train.set_index("timestamp").net_sales.resample("W").sum()
    ax.plot(sales.index, sales.to_numpy(), color="#157a63")
    ax.set(title="Historical gross product sales after cleaning", ylabel="Weekly sales (GBP)")
    save(fig, "gross-sales")

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for row, color in zip(ab["arms"], ("#859899", "#157a63"), strict=True):
        ax.plot(("Views", "Clicks", "Orders"), [row[k] for k in ("views", "clicks", "orders")],
                "o-", label=row["arm"], color=color)
    ax.set(title="Simulated randomized conversion funnel", ylabel="Synthetic users", yscale="log")
    ax.legend()
    save(fig, "simulated-funnel", "Simulated data · fixed-seed demonstration")

    fig, ax = plt.subplots(figsize=(8.0, 3.2))
    low, high = ab["wald_ci95"]
    change = ab["difference"]
    ax.errorbar(change * 100, 0, xerr=[[100 * (change - low)], [100 * (high - change)]], fmt="o", capsize=5, color="#157a63")
    ax.axvline(0, linestyle="--", color="#53666d")
    ax.set(title="Simulated treatment-control conversion difference", xlabel="Percentage points and approximate 95% interval", yticks=[])
    save(fig, "simulated-uncertainty", "Simulated data · Wald difference interval")


def run():
    data, audit = load()
    train, baskets = split(data)
    segments = rfm(train)
    rankings, pairs = experiment(train, baskets)
    grouped = rankings.groupby(["segment", "model"]).agg(
        customers=("recall", "size"), recall_at_10=("recall", "mean"), ndcg_at_10=("ndcg", "mean"),
        target_products=("target_products", "sum"), catalog_products=("catalog_products", "sum"),
    ).reset_index()
    ab = simulate_ab()
    plot(train, segments, grouped, pairs, ab)
    report = {
        "cutoff": str(CUTOFF.date()), "sha256": SHA, "audit": audit,
        "historical_rows": len(train), "next_basket_rows": len(baskets),
        "train_users": int(pairs.shape[0]), "train_items": int(pairs.shape[1]), "train_interactions": int(pairs.nnz),
        "ranking": grouped.to_dict(orient="records"), "segments": segments.to_dict(orient="records"),
        "experiment": ab,
    }
    output = HERE / "reports" / "metrics.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
