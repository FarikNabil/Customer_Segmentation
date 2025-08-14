import os
import sys
import time
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import joblib

# Reading CSV 
DEFAULT_CSV_PATH = "hasil_clustering.csv"
# MySQL credentials
MYSQL_CFG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "rooter123",
    "database": "customer_segmentation"
}

MYSQL_TABLE = "customers"

# Fitur yg akan dipakai untuk clustering
FEATURE_CANDIDATES = {
    "spending": ["total_spending", "total_purchase_amount", "total_spend", "total_purchase"],
    "quantity": ["total_quantity", "quantity", "total_items", "items_sold"],
    "frequency": ["shopping_frequency", "purchase_frequency", "freq", "purchase_date_count"],
    "return": ["return_rate", "returns", "return"]
}
# ------------------------------------------

def norm_col_name(c):
    return str(c).strip().lower().replace(" ", "_").replace("-", "_")

def find_col(df_cols, candidates):
    for c in candidates:
        nc = norm_col_name(c)
        if nc in df_cols:
            return nc
    return None

def auto_detect_columns(df):
    # normalize df columns
    orig_cols = list(df.columns)
    mapping = {c: norm_col_name(c) for c in orig_cols}
    df = df.rename(columns=mapping)
    cols = set(df.columns)
    # find features
    spending_col = find_col(cols, FEATURE_CANDIDATES["spending"])
    quantity_col = find_col(cols, FEATURE_CANDIDATES["quantity"])
    freq_col = find_col(cols, FEATURE_CANDIDATES["frequency"])
    return_col = find_col(cols, FEATURE_CANDIDATES["return"])
    # optional extras
    age_col = find_col(cols, ["age", "customer_age"])
    gender_col = find_col(cols, ["gender", "sex"])
    payment_col = find_col(cols, ["payment_method", "payment", "payment_type"])
    customer_id = find_col(cols, ["customer_id", "customerid", "id"])
    return df, {
        "spending": spending_col,
        "quantity": quantity_col,
        "frequency": freq_col,
        "return": return_col,
        "age": age_col,
        "gender": gender_col,
        "payment": payment_col,
        "id": customer_id
    }

def load_from_csv(path):
    if not os.path.exists(path):
        raise SystemExit(f"CSV not found: {path}")
    df = pd.read_csv(path)
    return df

def load_from_mysql(cfg, table):
    import mysql.connector
    conn = mysql.connector.connect(**cfg)
    query = f"SELECT * FROM {table}"
    df = pd.read_sql(query, conn)
    conn.close()
    return df

def choose_input_source():
    print("Choose data source:")
    print("1) CSV file")
    print("2) MySQL table")
    choice = input("Enter 1 or 2 [default 1]: ").strip() or "1"
    return choice

def prepare_features(df, cols_map):
    feat_cols = []
    for k in ["spending", "quantity", "frequency", "return"]:
        c = cols_map.get(k)
        if c:
            # fill NaN with 0
            df[c] = df[c].fillna(0)
            feat_cols.append(c)
        else:
            # If essential columns missing, raise when both spending and quantity absent
            pass
    return df, feat_cols

def detect_optimal_k(X, k_min=2, k_max=10):
    # compute inertia
    inertias = []
    K_range = range(1, k_max + 1)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
    # attempt knee detection using second derivative heuristic
    diffs = np.diff(inertias)
    if len(diffs) < 2:
        return 2
    diff2 = np.diff(diffs)
    # pick argmin of second derivative (largest curvature)
    k_opt = int(np.argmin(diff2) + 2)  # +2 because diff2 index offset
    # bounds
    if k_opt < k_min:
        k_opt = k_min
    if k_opt > k_max:
        k_opt = k_max
    return k_opt

def safe_cast_to_python(val):
    # ensure values are native python types for DB insertion
    if pd.isna(val):
        return None
    if isinstance(val, (np.integer, np.floating)):
        return val.item()
    return val

def create_latest_copy(ts_path, latest_path):
    try:
        import shutil
        shutil.copyfile(ts_path, latest_path)
    except Exception:
        pass

def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    choice = choose_input_source()
    if choice == "2":
        print("Loading data from MySQL...")
        df = load_from_mysql(MYSQL_CFG, MYSQL_TABLE)
    else:
        csv_path = input(f"CSV path (default: {DEFAULT_CSV_PATH}): ").strip() or DEFAULT_CSV_PATH
        print(f"Loading data from CSV: {csv_path}")
        df = load_from_csv(csv_path)

    print("Original columns:", list(df.columns)[:30])
    df, cols_map = auto_detect_columns(df)
    print("Normalized columns:", list(df.columns)[:30])
    print("Detected mapping:", cols_map)

    # Validate we have at least spending and quantity or frequency
    if cols_map["spending"] is None and cols_map["quantity"] is None:
        raise SystemExit("Tidak ditemukan kolom spending/quantity untuk clustering. Periksa file input.")

    # Prepare features (fill NaN)
    df, feature_cols = prepare_features(df, cols_map)
    print("Feature columns used for clustering:", feature_cols)

    # If column names exist, create copies with prefix 'orig_'
    for c in feature_cols:
        df["orig_" + c] = df[c].copy()

    # Scale features for clustering
    scaler = StandardScaler()
    X = df[feature_cols].values
    X_scaled = scaler.fit_transform(X)

    # Auto-detect k
    k = detect_optimal_k(X_scaled, k_min=2, k_max=10)
    print(f"Detected optimal k = {k}")

    # Run KMeans
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    df["cluster"] = labels

    # Save model (optional)
    model_path = f"kmeans_model_{ts}.pkl"
    joblib.dump(kmeans, model_path)
    print("Saved KMeans model to", model_path)

    # Export clustered data (include original numeric columns, not scaled)
    clustered_fname = f"clustered_data_{ts}.csv"
    df.to_csv(clustered_fname, index=False)
    # create latest copy (overwritten) for easy Power BI connection
    latest_clustered = "clustered_data_latest.csv"
    create_latest_copy(clustered_fname, latest_clustered)
    print("Saved clustered data to:", clustered_fname)

    # Build summary per cluster
    grp = df.groupby("cluster")
    summary = grp.agg({
        # use original columns if available
        **({ "orig_" + cols_map["spending"]: "mean" } if cols_map["spending"] else {}),
        **({ "orig_" + cols_map["quantity"]: "mean" } if cols_map["quantity"] else {}),
        **({ cols_map["age"]: "mean" } if cols_map["age"] else {}),
        **({ cols_map["return"]: "mean" } if cols_map["return"] else {}),
        **({ cols_map["frequency"]: "mean" } if cols_map["frequency"] else {})
    }).rename(columns=lambda x: str(x).replace("orig_", "avg_")).reset_index()

    # If gender/payment exist, compute dominant mode
    if cols_map["gender"]:
        gender_mode = grp[cols_map["gender"]].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan).reset_index().rename(columns={cols_map["gender"]: "dominant_gender"})
        summary = summary.merge(gender_mode, on="cluster")
    if cols_map["payment"]:
        pay_mode = grp[cols_map["payment"]].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan).reset_index().rename(columns={cols_map["payment"]: "popular_payment_method"})
        summary = summary.merge(pay_mode, on="cluster")

    # Rename columns to readable names
    # replace long original candidate names to friendly names
    rename_map = {}
    if cols_map["spending"]:
        rename_map["avg_" + cols_map["spending"]] = "avg_spending"
    if cols_map["quantity"]:
        rename_map["avg_" + cols_map["quantity"]] = "avg_quantity"
    if cols_map["age"]:
        rename_map[cols_map["age"]] = "avg_age"
    if cols_map["return"]:
        rename_map[cols_map["return"]] = "avg_return_rate"
    if cols_map["frequency"]:
        rename_map[cols_map["frequency"]] = "avg_frequency"
    summary = summary.rename(columns=rename_map)

    # Fill NA with 0 for numeric summary fields for safety
    for c in ["avg_spending", "avg_quantity", "avg_age", "avg_return_rate", "avg_frequency"]:
        if c in summary.columns:
            summary[c] = summary[c].fillna(0).round(2)

    # Create marketing strategy per cluster using simple rules
    # compute global means where available
    global_avg_spend = summary["avg_spending"].mean() if "avg_spending" in summary.columns else 0
    global_avg_qty = summary["avg_quantity"].mean() if "avg_quantity" in summary.columns else 0

    def strategy_rule(row):
        parts = []
        if "avg_spending" in row and row["avg_spending"] > global_avg_spend and "avg_quantity" in row and row["avg_quantity"] > global_avg_qty:
            parts.append("High value: loyalty program & premium bundle")
        elif "avg_spending" in row and row["avg_spending"] < global_avg_spend and "avg_quantity" in row and row["avg_quantity"] > global_avg_qty:
            parts.append("Frequent buyers: upsell premium items & volume discounts")
        else:
            parts.append("General promotions & awareness campaigns")

        if "avg_return_rate" in row and row["avg_return_rate"] > 0.2:
            parts.append("High returns: product quality check & buyer guidance")
        if "dominant_gender" in row and pd.notna(row.get("dominant_gender")):
            parts.append(f"Consider targeted creative for {row['dominant_gender']} customers")
        return " | ".join(parts)

    summary["marketing_strategy"] = summary.apply(strategy_rule, axis=1)

    # Export summary and strategy
    summary_fname = f"cluster_summary_{ts}.csv"
    strategy_fname = f"cluster_strategy_{ts}.csv"
    summary.to_csv(summary_fname, index=False)
    summary[["cluster", "marketing_strategy"]].to_csv(strategy_fname, index=False)

    # latest copies
    create_latest_copy(summary_fname, "cluster_summary_latest.csv")
    create_latest_copy(strategy_fname, "cluster_strategy_latest.csv")

    print("Exported files:")
    print(" -", clustered_fname)
    print(" -", summary_fname)
    print(" -", strategy_fname)
    print("Latest copies also available: clustered_data_latest.csv, cluster_summary_latest.csv, cluster_strategy_latest.csv")

    # Optional: update MySQL table with cluster label (if input was MySQL)
    if choice == "2":
        try:
            import mysql.connector
            conn2 = mysql.connector.connect(**MYSQL_CFG)
            cursor2 = conn2.cursor()
            # add column if not exists
            cursor2.execute("SHOW COLUMNS FROM %s LIKE 'cluster'" % MYSQL_TABLE)
            if cursor2.fetchone() is None:
                cursor2.execute(f"ALTER TABLE {MYSQL_TABLE} ADD COLUMN cluster INT")
            # update rows
            id_col = cols_map["id"]
            if id_col:
                for _, r in df.iterrows():
                    cursor2.execute(f"UPDATE {MYSQL_TABLE} SET cluster = %s WHERE {id_col} = %s", (int(r["cluster"]), safe_cast_to_python(r[id_col])))
                conn2.commit()
            cursor2.close()
            conn2.close()
            print("Updated MySQL table with cluster labels.")
        except Exception as e:
            print("Warning: gagal update MySQL:", e)

if __name__ == "__main__":
    main()
