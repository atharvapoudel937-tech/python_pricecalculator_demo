import os
import tkinter as tk
from tkinter import messagebox, ttk
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")

POOL_BUDGET_THRESHOLD_NPR = 50_000_000.0  # NPR 5 Crore

BHK_PRESETS = {
    "2BHK": {"bedrooms": 2, "bathrooms": 2, "total_rooms": 5, "aana": 3.0, "sqft": 1450, "floors": 1.5},
    "3BHK": {"bedrooms": 3, "bathrooms": 3, "total_rooms": 7, "aana": 4.0, "sqft": 2100, "floors": 2.0},
    "4BHK": {"bedrooms": 4, "bathrooms": 4, "total_rooms": 9, "aana": 5.5, "sqft": 2800, "floors": 2.5},
    "5BHK": {"bedrooms": 5, "bathrooms": 5, "total_rooms": 11, "aana": 7.5, "sqft": 3600, "floors": 3.0},
    "6BHK+": {"bedrooms": 6, "bathrooms": 6, "total_rooms": 13, "aana": 10.0, "sqft": 4600, "floors": 3.5},
}

BUILD_TIERS = {
    "1. Basic (Cost Effective)": "basic",
    "2. Mid-Tier (Comfortable)": "mid",
    "3. Highlight (Best One Can Get)": "highlight",
}


def load_data():
    house_df = pd.read_csv(os.path.join(DATA_DIR, "house_prices.csv"))
    loc_df = pd.read_csv(os.path.join(DATA_DIR, "locationprice.csv"))
    mat_df = pd.read_csv(os.path.join(DATA_DIR, "materialrates.csv"))

    for df in (house_df, loc_df, mat_df):
        df.columns = [c.strip() for c in df.columns]

    return house_df, loc_df, mat_df


def get_closest_location_row(loc_df: pd.DataFrame, city: str, neighborhood: str, road_ft: float) -> pd.Series:
    sub = loc_df[(loc_df["city"] == city) & (loc_df["neighborhood"] == neighborhood)]
    if sub.empty:
        sub = loc_df[loc_df["neighborhood"] == neighborhood]
    if sub.empty:
        sub = loc_df[loc_df["city"] == city]
    if sub.empty:
        sub = loc_df

    idx = (sub["road_access_feet"] - road_ft).abs().idxmin()
    return sub.loc[idx]


def get_min_location_rates(loc_df: pd.DataFrame, city: str, neighborhood: str) -> tuple[float, float]:
    sub = loc_df[(loc_df["city"] == city) & (loc_df["neighborhood"] == neighborhood)]
    if sub.empty:
        sub = loc_df[loc_df["neighborhood"] == neighborhood]
    if sub.empty:
        sub = loc_df[loc_df["city"] == city]
    if sub.empty:
        sub = loc_df

    min_land = float(sub["land_rate_npr_per_aana"].min())
    min_const = float(sub["construction_cost_npr_per_sqft"].min())
    return min_land, min_const


def enrich_dataframe(df: pd.DataFrame, loc_df: pd.DataFrame, mat_df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cost_map = dict(zip(mat_df["item_name"].str.strip(), mat_df["added_cost_npr"]))
    tier_map = dict(zip(mat_df["item_name"].str.strip(), mat_df["tier_score"]))
    mult_map = dict(zip(mat_df["item_name"].str.strip(), mat_df["resale_value_multiplier"]))

    land_rates = []
    base_const_rates = []
    loc_tiers = []

    for _, row in df.iterrows():
        matched = get_closest_location_row(
            loc_df,
            str(row.get("city", "")),
            str(row.get("neighborhood", "")),
            float(row.get("road_access_feet", 16)),
        )
        land_rates.append(float(matched["land_rate_npr_per_aana"]))
        base_const_rates.append(float(matched["construction_cost_npr_per_sqft"]))
        loc_tiers.append(int(matched["location_tier"]))

    df["matched_land_rate"] = land_rates
    df["matched_base_const"] = base_const_rates
    df["location_tier"] = loc_tiers

    for col in ["flooring_type", "lighting_type", "plumbing_grade"]:
        vals = df[col].astype(str).str.strip()
        df[f"{col}_cost"] = vals.map(cost_map).fillna(0)
        df[f"{col}_tier"] = vals.map(tier_map).fillna(1)
        df[f"{col}_mult"] = vals.map(mult_map).fillna(1.0)

    pool_cost = float(cost_map.get("has_swimming_pool", 6500000))
    tennis_cost = float(cost_map.get("has_tennis_court", 12000000))
    avg_extra_amenity = float(
        mat_df[
            (mat_df["feature_category"] == "amenity")
            & (~mat_df["item_name"].isin(["has_swimming_pool", "has_tennis_court"]))
        ]["added_cost_npr"].mean()
    )

    df["anchor_land_npr"] = df["land_area_aana"] * df["matched_land_rate"]
    material_per_sqft = df["flooring_type_cost"] + df["lighting_type_cost"] + df["plumbing_grade_cost"]
    avg_mult = (df["flooring_type_mult"] + df["lighting_type_mult"] + df["plumbing_grade_mult"]) / 3.0

    df["anchor_structure_npr"] = (
        df["built_up_area_sqft"] * (df["matched_base_const"] + material_per_sqft) * avg_mult
        + df["has_swimming_pool"] * pool_cost
        + df["has_tennis_court"] * tennis_cost
        + df["extra_amenities_count"] * avg_extra_amenity
    )
    df["anchor_total_npr"] = df["anchor_land_npr"] + df["anchor_structure_npr"]
    return df


def load_or_train_model(house_df: pd.DataFrame, loc_df: pd.DataFrame, mat_df: pd.DataFrame):
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)

    enriched = enrich_dataframe(house_df, loc_df, mat_df)
    target = "total_price_npr"
    drop_cols = [c for c in ["property_id", target] if c in enriched.columns]
    X = enriched.drop(columns=drop_cols)
    y = enriched[target]

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("reg", RandomForestRegressor(n_estimators=250, random_state=42)),
        ]
    )
    pipeline.fit(X, y)

    os.makedirs(MODEL_DIR, exist_ok=True)
    bundle = {"pipeline": pipeline, "feature_columns": X.columns.tolist()}
    joblib.dump(bundle, MODEL_PATH)
    return bundle


class HousePriceEstimatorUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Nepal House Price Estimator")

        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.root.geometry(f"{sw}x{sh}+0+0")
        try:
            self.root.state("zoomed")
        except tk.TclError:
            try:
                self.root.attributes("-zoomed", True)
            except tk.TclError:
                pass

        self.bg_main = "#0b1120"
        self.bg_card = "#111827"
        self.bg_panel = "#1e293b"
        self.fg_text = "#f8fafc"
        self.fg_muted = "#94a3b8"
        self.accent = "#10b981"
        self.accent_hover = "#059669"
        self.highlight_bg = "#064e3b"
        self.highlight_fg = "#6ee7b7"
        self.bench_bg = "#31102f"
        self.bench_fg = "#f9a8d4"
        self.smart_bg = "#172554"
        self.smart_fg = "#93c5fd"
        self.budget_bg = "#1e1b4b"
        self.budget_fg = "#c4b5fd"

        self.root.configure(bg=self.bg_main)

        self.house_df, self.loc_df, self.mat_df = load_data()
        self.model_bundle = load_or_train_model(self.house_df, self.loc_df, self.mat_df)

        self.cost_map = dict(zip(self.mat_df["item_name"].str.strip(), self.mat_df["added_cost_npr"]))
        self.mult_map = dict(zip(self.mat_df["item_name"].str.strip(), self.mat_df["resale_value_multiplier"]))

        self.city_to_nb = (
            self.loc_df.groupby("city")["neighborhood"]
            .apply(lambda s: sorted(s.unique().tolist()))
            .to_dict()
        )
        self.cities = sorted(self.city_to_nb.keys())

        self.flooring_opts = self.mat_df[self.mat_df["feature_category"] == "flooring_type"]["item_name"].tolist()
        self.lighting_opts = self.mat_df[self.mat_df["feature_category"] == "lighting_type"]["item_name"].tolist()
        self.plumbing_opts = self.mat_df[self.mat_df["feature_category"] == "plumbing_grade"]["item_name"].tolist()
        self.amenity_rows = self.mat_df[
            (self.mat_df["feature_category"] == "amenity")
            & (~self.mat_df["item_name"].isin(["has_swimming_pool", "has_tennis_court"]))
        ]

        self._auto_sync_enabled = True
        self._setup_styles()
        self._build_top_bar()
        self._build_main_layout()
        self._update_smart_suggestion_label()
        self._on_budget_slider_change()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Dark.TCombobox",
            fieldbackground=self.bg_panel,
            background=self.bg_panel,
            foreground=self.fg_text,
            arrowcolor=self.fg_text,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", self.bg_panel)],
            foreground=[("readonly", self.fg_text)],
        )

    def _build_top_bar(self):
        top = tk.Frame(self.root, bg="#020617", height=58, padx=24)
        top.pack(fill="x")
        top.pack_propagate(False)

        tk.Label(
            top,
            text="NEPAL HOUSE PRICE ESTIMATOR",
            bg="#020617",
            fg=self.fg_text,
            font=("Segoe UI", 15, "bold"),
        ).pack(side="left", pady=12)

        tk.Button(
            top,
            text="Fullscreen (F11)",
            bg=self.bg_panel,
            fg=self.fg_text,
            relief="flat",
            padx=12,
            pady=5,
            font=("Segoe UI", 9, "bold"),
            command=self._toggle_fullscreen,
        ).pack(side="right", pady=12)

        self.is_fullscreen = False
        self.root.bind("<F11>", lambda _e: self._toggle_fullscreen())

    def _toggle_fullscreen(self):
        self.is_fullscreen = not self.is_fullscreen
        self.root.attributes("-fullscreen", self.is_fullscreen)

    def _card(self, parent, title):
        card = tk.Frame(
            parent,
            bg=self.bg_card,
            padx=16,
            pady=12,
            highlightthickness=1,
            highlightbackground="#1e293b",
        )
        tk.Label(
            card,
            text=title,
            bg=self.bg_card,
            fg=self.accent,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 6))
        body = tk.Frame(card, bg=self.bg_card)
        body.pack(fill="both", expand=True)
        return card, body

    def _labeled_combo(self, parent, label, var, values, row, on_change=None):
        tk.Label(parent, text=label, bg=self.bg_card, fg=self.fg_text, font=("Segoe UI", 10)).grid(
            row=row, column=0, sticky="w", pady=4, padx=(0, 10)
        )
        cb = ttk.Combobox(
            parent,
            textvariable=var,
            values=values,
            state="readonly",
            style="Dark.TCombobox",
            font=("Segoe UI", 10),
            width=20,
        )
        cb.grid(row=row, column=1, sticky="ew", pady=4, ipady=2)
        if on_change:
            cb.bind("<<ComboboxSelected>>", on_change)
        parent.columnconfigure(1, weight=1)
        return cb

    def _labeled_slider(self, parent, label, var, from_, to_, resolution, row, unit="", on_change=None):
        tk.Label(parent, text=label, bg=self.bg_card, fg=self.fg_text, font=("Segoe UI", 10)).grid(
            row=row, column=0, sticky="w", pady=4, padx=(0, 10)
        )
        ctrl = tk.Frame(parent, bg=self.bg_card)
        ctrl.grid(row=row, column=1, sticky="ew", pady=4)
        ctrl.columnconfigure(0, weight=1)

        val_lbl = tk.Label(
            ctrl,
            text=f"{var.get():g}{unit}",
            bg=self.bg_card,
            fg=self.accent,
            font=("Segoe UI", 10, "bold"),
            width=9,
            anchor="e",
        )
        val_lbl.grid(row=0, column=1, padx=(8, 0))

        def _handle_scale(v):
            num = float(v)
            if resolution >= 1:
                num = round(num)
            else:
                num = round(num / resolution) * resolution
            var.set(round(num, 2))
            val_lbl.config(text=f"{var.get():g}{unit}")
            if on_change:
                on_change()

        scale = tk.Scale(
            ctrl,
            from_=from_,
            to=to_,
            resolution=resolution,
            orient="horizontal",
            showvalue=False,
            bg=self.bg_card,
            fg=self.fg_text,
            troughcolor=self.bg_panel,
            highlightthickness=0,
            activebackground=self.accent,
            command=_handle_scale,
        )
        scale.set(var.get())
        scale.grid(row=0, column=0, sticky="ew")
        parent.columnconfigure(1, weight=1)
        return scale, val_lbl

    def _set_slider_value(self, var: tk.DoubleVar, scale: tk.Scale, lbl: tk.Label, val: float, unit: str):
        val = round(float(val), 2)
        var.set(val)
        scale.set(val)
        lbl.config(text=f"{val:g}{unit}")

    def _build_main_layout(self):
        board = tk.Frame(self.root, bg=self.bg_main, padx=20, pady=14)
        board.pack(fill="both", expand=True)
        board.columnconfigure(0, weight=1)
        board.columnconfigure(1, weight=1)
        board.columnconfigure(2, weight=1)
        board.rowconfigure(0, weight=1)

        # LEFT COLUMN: Location + BHK + Smart Sliders
        left_col = tk.Frame(board, bg=self.bg_main)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        loc_card, loc_body = self._card(left_col, "1. LOCATION, BHK & SMART SLIDERS")
        loc_card.pack(fill="both", expand=True)

        self.city_var = tk.StringVar(value=self.cities[0])
        self.nb_var = tk.StringVar(value=self.city_to_nb[self.cities[0]][0])
        self.bhk_var = tk.StringVar(value="4BHK")

        self.road_var = tk.DoubleVar(value=20.0)
        self.aana_var = tk.DoubleVar(value=5.5)
        self.sqft_var = tk.DoubleVar(value=2800.0)
        self.floors_var = tk.DoubleVar(value=2.5)

        self._labeled_combo(loc_body, "City", self.city_var, self.cities, 0, self._on_city_change)
        self.nb_cb = self._labeled_combo(
            loc_body, "Neighborhood", self.nb_var, self.city_to_nb[self.cities[0]], 1, self._on_location_change
        )
        self._labeled_combo(loc_body, "BHK Type", self.bhk_var, list(BHK_PRESETS.keys()), 2, self._on_bhk_or_facility_change)

        self.road_scale, self.road_lbl = self._labeled_slider(
            loc_body, "Road Access", self.road_var, 8, 40, 1, 3, " ft", self._on_location_change
        )
        self.aana_scale, self.aana_lbl = self._labeled_slider(
            loc_body, "Land Size", self.aana_var, 1.5, 20.0, 0.5, 4, " Aana"
        )
        self.sqft_scale, self.sqft_lbl = self._labeled_slider(
            loc_body, "Built-Up Area", self.sqft_var, 800, 8000, 50, 5, " sq.ft."
        )
        self.floors_scale, self.floors_lbl = self._labeled_slider(
            loc_body, "Floors", self.floors_var, 1.0, 5.0, 0.5, 6, " Fl"
        )

        # Smart suggestion box
        smart_box = tk.Frame(
            loc_body,
            bg=self.smart_bg,
            padx=12,
            pady=8,
            highlightthickness=1,
            highlightbackground="#3b82f6",
        )
        smart_box.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        smart_box.columnconfigure(0, weight=1)

        tk.Label(
            smart_box,
            text="SMART SIZE SUGGESTION",
            bg=self.smart_bg,
            fg=self.smart_fg,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w")

        self.smart_tip_lbl = tk.Label(
            smart_box,
            text="",
            bg=self.smart_bg,
            fg="#ffffff",
            font=("Segoe UI", 9),
            justify="left",
            wraplength=290,
        )
        self.smart_tip_lbl.grid(row=1, column=0, sticky="w", pady=(2, 6))

        tk.Button(
            smart_box,
            text="Apply Smart Suggestion",
            bg="#2563eb",
            fg="#ffffff",
            relief="flat",
            padx=10,
            pady=4,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            command=self.apply_smart_suggestion,
        ).grid(row=2, column=0, sticky="w")

        # MIDDLE COLUMN: Hidden Result Slot on top + Auto-Budget Selector + Build Tier & Materials below
        mid_col = tk.Frame(board, bg=self.bg_main)
        mid_col.grid(row=0, column=1, sticky="nsew", padx=10)

        self.result_panel = tk.Frame(
            mid_col,
            bg=self.highlight_bg,
            padx=16,
            pady=12,
            highlightthickness=2,
            highlightbackground=self.accent,
        )
        self.result_panel.pack_forget()

        tk.Label(
            self.result_panel,
            text="ESTIMATED HOUSE PRICE",
            bg=self.highlight_bg,
            fg=self.highlight_fg,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")

        self.total_price_lbl = tk.Label(
            self.result_panel,
            text="",
            bg=self.highlight_bg,
            fg="#ffffff",
            font=("Segoe UI", 22, "bold"),
        )
        self.total_price_lbl.pack(anchor="w")

        self.sub_price_lbl = tk.Label(
            self.result_panel,
            text="",
            bg=self.highlight_bg,
            fg=self.highlight_fg,
            font=("Segoe UI", 10, "bold"),
        )
        self.sub_price_lbl.pack(anchor="w", pady=(0, 6))

        self.breakdown_lbl = tk.Label(
            self.result_panel,
            text="",
            bg=self.highlight_bg,
            fg="#e2e8f0",
            font=("Consolas", 10),
            justify="left",
        )
        self.breakdown_lbl.pack(anchor="w", pady=(0, 8))

        self.benchmark_box = tk.Frame(
            self.result_panel,
            bg=self.bench_bg,
            padx=10,
            pady=6,
            highlightthickness=1,
            highlightbackground="#ec4899",
        )
        self.benchmark_box.pack(fill="x", pady=(0, 6))

        tk.Label(
            self.benchmark_box,
            text="BENCHMARK FLOOR (MINIMUM POSSIBLE PRICE)",
            bg=self.bench_bg,
            fg=self.bench_fg,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w")

        self.benchmark_lbl = tk.Label(
            self.benchmark_box,
            text="",
            bg=self.bench_bg,
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            justify="left",
        )
        self.benchmark_lbl.pack(anchor="w")

        tk.Button(
            self.result_panel,
            text="Hide Result",
            bg=self.bg_panel,
            fg=self.fg_text,
            relief="flat",
            padx=10,
            pady=3,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            command=self.hide_result,
        ).pack(anchor="e")

        # Auto-Requirement Budget Calculator Card
        budget_card, budget_body = self._card(mid_col, "AUTO REQUIREMENT SELECTOR (BY BUDGET)")
        budget_card.pack(fill="x", pady=(0, 10))

        self.budget_cr_var = tk.DoubleVar(value=4.0)
        self.priority_var = tk.StringVar(value="Land + BHK + Floors + Materials First")

        self._labeled_slider(
            budget_body,
            "Offer Budget",
            self.budget_cr_var,
            1.0,
            25.0,
            0.25,
            0,
            " Cr",
            self._on_budget_slider_change,
        )

        tk.Label(budget_body, text="Priority Rule", bg=self.bg_card, fg=self.fg_text, font=("Segoe UI", 10)).grid(
            row=1, column=0, sticky="w", pady=4, padx=(0, 10)
        )
        prio_cb = ttk.Combobox(
            budget_body,
            textvariable=self.priority_var,
            values=["Land + BHK + Floors + Materials First", "Balanced Fit"],
            state="readonly",
            style="Dark.TCombobox",
            font=("Segoe UI", 10),
            width=20,
        )
        prio_cb.grid(row=1, column=1, sticky="ew", pady=4, ipady=2)

        self.budget_status_lbl = tk.Label(
            budget_body,
            text="",
            bg=self.budget_bg,
            fg=self.budget_fg,
            font=("Segoe UI", 9),
            padx=10,
            pady=6,
            justify="left",
            wraplength=310,
        )
        self.budget_status_lbl.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 8))

        tk.Button(
            budget_body,
            text="Auto-Select Requirements for Budget",
            bg="#4f46e5",
            fg="#ffffff",
            relief="flat",
            padx=12,
            pady=7,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
            command=self.auto_select_for_budget,
        ).grid(row=3, column=0, columnspan=2, sticky="ew")

        # Build Tier + Materials Card
        mat_card, mat_body = self._card(mid_col, "2. BUILD TIER & MATERIALS")
        mat_card.pack(fill="both", expand=True)

        self.tier_var = tk.StringVar(value="2. Mid-Tier (Comfortable)")
        self._labeled_combo(mat_body, "Build Preset", self.tier_var, list(BUILD_TIERS.keys()), 0, self._on_tier_change)

        self.floor_var = tk.StringVar(value=self.flooring_opts[2] if len(self.flooring_opts) > 2 else self.flooring_opts[0])
        self.light_var = tk.StringVar(value=self.lighting_opts[1] if len(self.lighting_opts) > 1 else self.lighting_opts[0])
        self.plumb_var = tk.StringVar(value=self.plumbing_opts[1] if len(self.plumbing_opts) > 1 else self.plumbing_opts[0])

        self._labeled_combo(mat_body, "Flooring Type", self.floor_var, self.flooring_opts, 1)
        self._labeled_combo(mat_body, "Lighting Type", self.light_var, self.lighting_opts, 2)
        self._labeled_combo(mat_body, "Water Plumbing", self.plumb_var, self.plumbing_opts, 3)

        # RIGHT COLUMN: Luxury & Extra Features + Calculate Button
        right_col = tk.Frame(board, bg=self.bg_main)
        right_col.grid(row=0, column=2, sticky="nsew", padx=(10, 0))

        amen_card, amen_body = self._card(right_col, "3. LUXURY & EXTRA FEATURES")
        amen_card.pack(fill="both", expand=True, pady=(0, 12))

        self.pool_var = tk.IntVar(value=0)
        self.tennis_var = tk.IntVar(value=0)

        self.pool_cb = tk.Checkbutton(
            amen_body,
            text="Swimming Pool",
            variable=self.pool_var,
            bg=self.bg_card,
            fg=self.fg_text,
            selectcolor=self.bg_panel,
            activebackground=self.bg_card,
            activeforeground=self.fg_text,
            font=("Segoe UI", 10, "bold"),
            command=self._on_bhk_or_facility_change,
        )
        self.pool_cb.pack(anchor="w", pady=3)

        self.tennis_cb = tk.Checkbutton(
            amen_body,
            text="Tennis Court",
            variable=self.tennis_var,
            bg=self.bg_card,
            fg=self.fg_text,
            selectcolor=self.bg_panel,
            activebackground=self.bg_card,
            activeforeground=self.fg_text,
            font=("Segoe UI", 10, "bold"),
            command=self._on_bhk_or_facility_change,
        )
        self.tennis_cb.pack(anchor="w", pady=3)

        tk.Frame(amen_body, bg="#1e293b", height=1).pack(fill="x", pady=6)

        self.extra_vars = {}
        for _, r in self.amenity_rows.iterrows():
            item = str(r["item_name"])
            var = tk.IntVar(value=0)
            self.extra_vars[item] = (var, float(r["added_cost_npr"]))
            tk.Checkbutton(
                amen_body,
                text=item.replace("_", " ").title(),
                variable=var,
                bg=self.bg_card,
                fg=self.fg_text,
                selectcolor=self.bg_panel,
                activebackground=self.bg_card,
                activeforeground=self.fg_text,
                font=("Segoe UI", 9),
                command=self._update_smart_suggestion_label,
            ).pack(anchor="w", pady=1)

        tk.Button(
            right_col,
            text="CALCULATE PRICE",
            bg=self.accent,
            fg="#020617",
            activebackground=self.accent_hover,
            activeforeground="#020617",
            relief="flat",
            font=("Segoe UI", 12, "bold"),
            pady=12,
            cursor="hand2",
            command=self.submit_estimate,
        ).pack(fill="x")

    def _on_budget_slider_change(self):
        budget_cr = float(self.budget_cr_var.get())
        if budget_cr < 5.0:
            self.budget_status_lbl.config(
                text=f"Auto-select at NPR {budget_cr:.2f} Cr (< 5 Cr): prioritizes Land, BHK, Floors & Materials; skips Pool/Tennis."
            )
        else:
            self.budget_status_lbl.config(
                text=f"Auto-select at NPR {budget_cr:.2f} Cr (>= 5 Cr): prioritizes Land, BHK, Floors & Materials first, then amenities."
            )

    def _estimate_core_and_materials_cost(
        self, aana: float, sqft: float, floors: float, floor_item: str, light_item: str, plumb_item: str
    ) -> float:
        matched = get_closest_location_row(self.loc_df, self.city_var.get(), self.nb_var.get(), float(self.road_var.get()))
        land_rate = float(matched["land_rate_npr_per_aana"])
        base_const = float(matched["construction_cost_npr_per_sqft"])

        floor_cost = float(self.cost_map.get(floor_item, 0))
        light_cost = float(self.cost_map.get(light_item, 0))
        plumb_cost = float(self.cost_map.get(plumb_item, 0))

        avg_mult = (
            float(self.mult_map.get(floor_item, 1.0))
            + float(self.mult_map.get(light_item, 1.0))
            + float(self.mult_map.get(plumb_item, 1.0))
        ) / 3.0

        floor_factor = 1.0 + max(0.0, (floors - 2.0) * 0.04)
        land_cost = aana * land_rate
        struct_and_mat_cost = sqft * (base_const + floor_cost + light_cost + plumb_cost) * avg_mult * floor_factor
        return land_cost + struct_and_mat_cost

    def auto_select_for_budget(self):
        budget_npr = float(self.budget_cr_var.get()) * 1e7

        basic_mats = (
            self._pick_by_tier("flooring_type", self.flooring_opts, "basic"),
            self._pick_by_tier("lighting_type", self.lighting_opts, "basic"),
            self._pick_by_tier("plumbing_grade", self.plumbing_opts, "basic"),
        )
        mid_mats = (
            self._pick_by_tier("flooring_type", self.flooring_opts, "mid"),
            self._pick_by_tier("lighting_type", self.lighting_opts, "mid"),
            self._pick_by_tier("plumbing_grade", self.plumbing_opts, "mid"),
        )
        high_mats = (
            self._pick_by_tier("flooring_type", self.flooring_opts, "highlight"),
            self._pick_by_tier("lighting_type", self.lighting_opts, "highlight"),
            self._pick_by_tier("plumbing_grade", self.plumbing_opts, "highlight"),
        )

        # Priority 1: Largest fitting BHK + Land + Floors + Materials (materials before luxury amenities)
        chosen_bhk = "2BHK"
        chosen_preset = BHK_PRESETS["2BHK"]
        chosen_mats = basic_mats
        chosen_tier_label = "1. Basic (Cost Effective)"

        for bhk_name in ["6BHK+", "5BHK", "4BHK", "3BHK", "2BHK"]:
            preset = BHK_PRESETS[bhk_name]
            for tier_label, mats in [
                ("3. Highlight (Best One Can Get)", high_mats),
                ("2. Mid-Tier (Comfortable)", mid_mats),
                ("1. Basic (Cost Effective)", basic_mats),
            ]:
                core_cost = self._estimate_core_and_materials_cost(
                    float(preset["aana"]), float(preset["sqft"]), float(preset["floors"]), *mats
                )
                if core_cost <= budget_npr:
                    chosen_bhk = bhk_name
                    chosen_preset = preset
                    chosen_mats = mats
                    chosen_tier_label = tier_label
                    break
            else:
                continue
            break

        self._auto_sync_enabled = False
        self.bhk_var.set(chosen_bhk)
        self.tier_var.set(chosen_tier_label)
        self.floor_var.set(chosen_mats[0])
        self.light_var.set(chosen_mats[1])
        self.plumb_var.set(chosen_mats[2])

        aana = float(chosen_preset["aana"])
        sqft = float(chosen_preset["sqft"])
        floors = float(chosen_preset["floors"])

        # Expand land & built-up area first using core + materials budget
        while aana < 20.0:
            next_aana = round(aana + 0.5, 2)
            if self._estimate_core_and_materials_cost(next_aana, sqft, floors, *chosen_mats) <= budget_npr * 0.90:
                aana = next_aana
            else:
                break

        while sqft < 8000.0:
            next_sqft = sqft + 100.0
            if self._estimate_core_and_materials_cost(aana, next_sqft, floors, *chosen_mats) <= budget_npr * 0.95:
                sqft = next_sqft
            else:
                break

        self._set_slider_value(self.aana_var, self.aana_scale, self.aana_lbl, aana, " Aana")
        self._set_slider_value(self.sqft_var, self.sqft_scale, self.sqft_lbl, sqft, " sq.ft.")
        self._set_slider_value(self.floors_var, self.floors_scale, self.floors_lbl, floors, " Fl")

        # Priority 2: Only after Land + BHK + Floors + Materials are priced, allocate leftover budget to amenities
        spent_core_and_mats = self._estimate_core_and_materials_cost(aana, sqft, floors, *chosen_mats)
        remaining = max(0.0, budget_npr - spent_core_and_mats)

        for v, _ in self.extra_vars.values():
            v.set(0)
        self.pool_var.set(0)
        self.tennis_var.set(0)

        sorted_extras = sorted(self.extra_vars.items(), key=lambda kv: kv[1][1])
        for name, (var, cost) in sorted_extras:
            if cost <= remaining:
                var.set(1)
                remaining -= cost

        # Pool & Tennis Court only auto-selected if budget >= 5 Cr and leftover budget covers them
        if budget_npr >= POOL_BUDGET_THRESHOLD_NPR:
            pool_cost = float(self.cost_map.get("has_swimming_pool", 6500000))
            tennis_cost = float(self.cost_map.get("has_tennis_court", 12000000))
            if pool_cost <= remaining:
                self.pool_var.set(1)
                remaining -= pool_cost
            if tennis_cost <= remaining:
                self.tennis_var.set(1)
                remaining -= tennis_cost

        self._auto_sync_enabled = True
        self._update_smart_suggestion_label()
        self.budget_status_lbl.config(
            text=f"Picked {chosen_bhk} ({aana:g} Aana, {sqft:g} sq.ft.) + {chosen_mats[0]} finishes; leftover budget used for amenities."
        )
        self.submit_estimate()

    def _compute_smart_sizes(self):
        preset = BHK_PRESETS.get(self.bhk_var.get(), BHK_PRESETS["3BHK"])
        aana = float(preset["aana"])
        sqft = float(preset["sqft"])
        floors = float(preset["floors"])

        if self.pool_var.get():
            aana += 1.5
            sqft += 450
        if self.tennis_var.get():
            aana += 3.0
            sqft += 800

        extra_count = sum(1 for v, _ in self.extra_vars.values() if v.get() == 1)
        if extra_count >= 4:
            aana += 0.5
            sqft += 150

        return round(min(max(aana, 1.5), 20.0) * 2) / 2, round(min(max(sqft, 800.0), 8000.0) / 50) * 50, floors

    def _update_smart_suggestion_label(self):
        sug_aana, sug_sqft, sug_floors = self._compute_smart_sizes()
        self.smart_tip_lbl.config(
            text=f"For {self.bhk_var.get()} + selected facilities: ~{sug_aana:g} Aana, {sug_sqft:g} sq.ft., {sug_floors:g} Fl"
        )

    def apply_smart_suggestion(self):
        sug_aana, sug_sqft, sug_floors = self._compute_smart_sizes()
        self._set_slider_value(self.aana_var, self.aana_scale, self.aana_lbl, sug_aana, " Aana")
        self._set_slider_value(self.sqft_var, self.sqft_scale, self.sqft_lbl, sug_sqft, " sq.ft.")
        self._set_slider_value(self.floors_var, self.floors_scale, self.floors_lbl, sug_floors, " Fl")
        self._update_smart_suggestion_label()

    def _on_bhk_or_facility_change(self, _event=None):
        self._update_smart_suggestion_label()
        if self._auto_sync_enabled:
            self.apply_smart_suggestion()

    def _on_location_change(self, _event=None):
        self._update_smart_suggestion_label()

    def _pick_by_tier(self, category: str, options: list[str], mode: str) -> str:
        sub = self.mat_df[self.mat_df["feature_category"] == category].copy()
        if sub.empty:
            return options[0]
        sub = sub.sort_values(by=["tier_score", "added_cost_npr"], ascending=[True, True])
        ordered_items = sub["item_name"].tolist()
        if mode == "basic":
            return ordered_items[0]
        if mode == "highlight":
            return ordered_items[-1]
        return ordered_items[len(ordered_items) // 2]

    def _on_tier_change(self, _event=None):
        mode = BUILD_TIERS.get(self.tier_var.get(), "mid")

        self.floor_var.set(self._pick_by_tier("flooring_type", self.flooring_opts, mode))
        self.light_var.set(self._pick_by_tier("lighting_type", self.lighting_opts, mode))
        self.plumb_var.set(self._pick_by_tier("plumbing_grade", self.plumbing_opts, mode))

        if mode == "basic":
            self.pool_var.set(0)
            self.tennis_var.set(0)
            for v, _ in self.extra_vars.values():
                v.set(0)
        elif mode == "mid":
            self.pool_var.set(0)
            self.tennis_var.set(0)
            comfort_items = {"modular_kitchen", "solar_water_heater", "CCTV_security", "backup_inverter", "garden"}
            for name, (v, _) in self.extra_vars.items():
                v.set(1 if name in comfort_items else 0)
        elif mode == "highlight":
            self.pool_var.set(1)
            self.tennis_var.set(1)
            for v, _ in self.extra_vars.values():
                v.set(1)

        self._on_bhk_or_facility_change()

    def hide_result(self):
        self.result_panel.pack_forget()

    def _on_city_change(self, _event=None):
        nbs = self.city_to_nb.get(self.city_var.get(), [])
        self.nb_cb["values"] = nbs
        if nbs:
            self.nb_var.set(nbs[0])
        self._update_smart_suggestion_label()

    def submit_estimate(self):
        road_ft = float(self.road_var.get())
        aana = float(self.aana_var.get())
        sqft = float(self.sqft_var.get())
        floors = float(self.floors_var.get())

        bhk_choice = self.bhk_var.get()
        preset = BHK_PRESETS.get(bhk_choice, BHK_PRESETS["3BHK"])

        has_pool = int(self.pool_var.get())
        has_tennis = int(self.tennis_var.get())

        selected_extras = [k for k, (v, _) in self.extra_vars.items() if v.get() == 1]
        exact_extra_cost = sum(cost for _, (v, cost) in self.extra_vars.items() if v.get() == 1)

        user_row = pd.DataFrame(
            [
                {
                    "city": self.city_var.get(),
                    "neighborhood": self.nb_var.get(),
                    "road_access_feet": road_ft,
                    "land_area_aana": aana,
                    "land_area_sqft": round(aana * 342.25, 2),
                    "built_up_area_sqft": sqft,
                    "floors": floors,
                    "bhk_type": bhk_choice,
                    "bedrooms": preset["bedrooms"],
                    "bathrooms": preset["bathrooms"],
                    "total_rooms": preset["total_rooms"],
                    "flooring_type": self.floor_var.get(),
                    "lighting_type": self.light_var.get(),
                    "plumbing_grade": self.plumb_var.get(),
                    "has_swimming_pool": has_pool,
                    "has_tennis_court": has_tennis,
                    "extra_amenities_count": len(selected_extras),
                }
            ]
        )

        enriched = enrich_dataframe(user_row, self.loc_df, self.mat_df)

        avg_mult = (
            float(self.mult_map.get(self.floor_var.get(), 1.0))
            + float(self.mult_map.get(self.light_var.get(), 1.0))
            + float(self.mult_map.get(self.plumb_var.get(), 1.0))
        ) / 3.0

        # 1. Land Cost
        land_cost = float(enriched["anchor_land_npr"].iloc[0])

        # 2. Building Cost
        base_const_raw = float(enriched["matched_base_const"].iloc[0]) * sqft
        plumbing_raw = float(self.cost_map.get(self.plumb_var.get(), 0)) * sqft
        building_cost = (base_const_raw + plumbing_raw) * avg_mult

        # 3. Flooring & Lighting Cost
        flooring_lighting_raw = (
            float(self.cost_map.get(self.floor_var.get(), 0))
            + float(self.cost_map.get(self.light_var.get(), 0))
        ) * sqft
        flooring_lighting_cost = flooring_lighting_raw * avg_mult

        # 4. Facilities Cost
        pool_val = has_pool * float(self.cost_map.get("has_swimming_pool", 6500000))
        tennis_val = has_tennis * float(self.cost_map.get("has_tennis_court", 12000000))
        facilities_cost = pool_val + tennis_val + exact_extra_cost

        rate_card_total = land_cost + building_cost + flooring_lighting_cost + facilities_cost

        feature_cols = self.model_bundle["feature_columns"]
        for col in feature_cols:
            if col not in enriched.columns:
                enriched[col] = 0
        ml_pred = float(self.model_bundle["pipeline"].predict(enriched[feature_cols])[0])

        final_price = 0.60 * rate_card_total + 0.40 * ml_pred

        min_land_rate, min_const_rate = get_min_location_rates(self.loc_df, self.city_var.get(), self.nb_var.get())
        benchmark_floor = (aana * min_land_rate) + (sqft * min_const_rate)

        self.total_price_lbl.config(text=f"NPR {final_price:,.0f}")
        self.sub_price_lbl.config(
            text=f"{final_price / 1e7:.2f} Crore  |  {final_price / 1e5:.1f} Lakh  ({self.tier_var.get()})"
        )
        self.breakdown_lbl.config(
            text=(
                f"Land Cost           : NPR {land_cost / 1e7:.2f} Cr\n"
                f"Building Cost       : NPR {building_cost / 1e7:.2f} Cr\n"
                f"Flooring & Lighting : NPR {flooring_lighting_cost / 1e7:.2f} Cr\n"
                f"Facilities Cost     : NPR {facilities_cost / 1e7:.2f} Cr"
            )
        )
        self.benchmark_lbl.config(
            text=f"NPR {benchmark_floor:,.0f} ({benchmark_floor / 1e7:.2f} Cr) — min floor for {self.nb_var.get()}"
        )

        self.result_panel.pack(fill="x", pady=(0, 10), before=self.result_panel.master.winfo_children()[1])


if __name__ == "__main__":
    root = tk.Tk()
    app = HousePriceEstimatorUI(root)
    root.mainloop()