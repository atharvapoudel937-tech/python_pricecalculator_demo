import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = SCRIPT_DIR if os.path.exists(os.path.join(SCRIPT_DIR, "data")) else os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUT_DIR = os.path.join(PROJECT_ROOT, "charts")


def clean_num(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series
    return pd.to_numeric(
        series.astype(str).str.replace(r"[^\d.\-]", "", regex=True),
        errors="coerce",
    )


def plot_1_land_prices(loc_df: pd.DataFrame) -> None:
    df = loc_df[["neighborhood", "land_rate_npr_per_aana"]].copy()
    df["land_rate_npr_per_aana"] = clean_num(df["land_rate_npr_per_aana"])
    df = df.dropna(subset=["neighborhood", "land_rate_npr_per_aana"])

    grouped = (
        df.groupby("neighborhood", as_index=False)["land_rate_npr_per_aana"]
        .mean()
        .sort_values("land_rate_npr_per_aana", ascending=True)
    )

    plt.figure(figsize=(10, max(6, len(grouped) * 0.28)))
    plt.barh(grouped["neighborhood"].astype(str), grouped["land_rate_npr_per_aana"] / 1e5, color="#2563eb")
    plt.title("Average Land Rate by Location (Lakh NPR per Aana)")
    plt.xlabel("Average Land Rate (Lakh NPR / Aana)")
    plt.ylabel("Location")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, "1_land_price_by_location.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def plot_2_material_and_location_contribution(
    loc_df: pd.DataFrame, mat_df: pd.DataFrame, house_df: pd.DataFrame
) -> None:
    loc_clean = loc_df.copy()
    loc_clean["land_rate_npr_per_aana"] = clean_num(loc_clean["land_rate_npr_per_aana"])
    loc_clean["construction_cost_npr_per_sqft"] = clean_num(loc_clean["construction_cost_npr_per_sqft"])

    avg_land_per_aana = float(loc_clean["land_rate_npr_per_aana"].dropna().mean())
    avg_base_sqft_cost = float(loc_clean["construction_cost_npr_per_sqft"].dropna().mean())

    sample_aana = 4.0
    sample_sqft = 2500.0
    if "land_area_aana" in house_df.columns:
        vals = clean_num(house_df["land_area_aana"]).dropna()
        if not vals.empty:
            sample_aana = float(vals.mean())
    if "built_up_area_sqft" in house_df.columns:
        vals = clean_num(house_df["built_up_area_sqft"]).dropna()
        if not vals.empty:
            sample_sqft = float(vals.mean())

    mat_clean = mat_df.copy()
    mat_clean["added_cost_npr"] = clean_num(mat_clean["added_cost_npr"])
    mat_clean = mat_clean.dropna(subset=["item_name", "added_cost_npr"])

    contributions = {
        "Location (Land)": avg_land_per_aana * sample_aana,
        "Base Construction": avg_base_sqft_cost * sample_sqft,
    }

    for _, row in mat_clean.iterrows():
        item = str(row["item_name"]).strip()
        rate = float(row["added_cost_npr"])
        unit = str(row.get("unit_type", "")).strip().lower()
        cost = rate * sample_sqft if "sqft" in unit or "sq.ft" in unit else rate
        contributions[item] = contributions.get(item, 0.0) + cost

    comp_df = pd.DataFrame({"Component": list(contributions.keys()), "NPR": list(contributions.values())})
    comp_df["Share_%"] = (comp_df["NPR"] / comp_df["NPR"].sum()) * 100
    comp_df = comp_df.sort_values("Share_%", ascending=False).head(12).iloc[::-1]

    plt.figure(figsize=(10, 6))
    plt.barh(comp_df["Component"], comp_df["Share_%"], color="#0d9488")
    plt.title(
        f"Contribution of Location & Materials to House Price\n"
        f"[Basis: {sample_aana:.1f} Aana Land, {sample_sqft:,.0f} sq.ft. Built-Up]"
    )
    plt.xlabel("Share of Estimated House Price (%)")
    plt.ylabel("Component")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, "2_material_and_location_contribution.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def plot_3_house_prices_by_location(house_df: pd.DataFrame) -> None:
    loc_col = "neighborhood" if "neighborhood" in house_df.columns else "location"
    price_col = (
        "total_price_npr"
        if "total_price_npr" in house_df.columns
        else house_df.select_dtypes(include=[np.number]).columns[-1]
    )

    df = house_df[[loc_col, price_col]].copy()
    df[price_col] = clean_num(df[price_col])
    df = df.dropna(subset=[loc_col, price_col])

    grouped = (
        df.groupby(loc_col, as_index=False)[price_col]
        .mean()
        .sort_values(price_col, ascending=True)
    )

    plt.figure(figsize=(10, max(6, len(grouped) * 0.28)))
    plt.barh(grouped[loc_col].astype(str), grouped[price_col] / 1e7, color="#d97706")
    plt.title("Average House Price by Location (Crore NPR)")
    plt.xlabel("Average House Price (Crore NPR)")
    plt.ylabel("Location")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, "3_house_prices_by_location.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    house_df = pd.read_csv(os.path.join(DATA_DIR, "house_prices.csv"))
    loc_df = pd.read_csv(os.path.join(DATA_DIR, "locationprice.csv"))
    mat_df = pd.read_csv(os.path.join(DATA_DIR, "materialrates.csv"))

    plot_1_land_prices(loc_df)
    plot_2_material_and_location_contribution(loc_df, mat_df, house_df)
    plot_3_house_prices_by_location(house_df)


if __name__ == "__main__":
    main()