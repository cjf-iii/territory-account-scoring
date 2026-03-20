"""
Territory & Account Scoring Model
===================================
A Streamlit + ML application that scores accounts by propensity-to-buy
and generates territory plans for media sales teams. Uses a logistic
regression model trained on synthetic account data to predict conversion
probability and assign tier rankings.

Tabs:
    1. Account Scorer — Input account details, get predicted conversion + tier
    2. Territory Planner — Segment accounts by tier, view geographic distribution
    3. Prioritization Matrix — 2x2 (Value vs. Propensity) with quadrant labels
    4. Pipeline Coverage — Model pipeline coverage against quota at conversion rates

Author: CJ Fleming
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import joblib
import sys

# ---------------------------------------------------------------------------
# Resolve project paths so imports and model loading work regardless of cwd
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.train import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    assign_tier,
    train_and_evaluate,
)
from data.generate_accounts import (
    INDUSTRIES,
    VENDORS,
    REGIONS,
    generate_accounts,
    save_accounts,
)

# ---------------------------------------------------------------------------
# Page Configuration — must be the first Streamlit command
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Territory & Account Scoring",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Tier badge styling */
    .tier-a { background: #28a745; color: white; padding: 6px 16px; border-radius: 20px; font-weight: 700; font-size: 1.1rem; }
    .tier-b { background: #17a2b8; color: white; padding: 6px 16px; border-radius: 20px; font-weight: 700; font-size: 1.1rem; }
    .tier-c { background: #ffc107; color: #333; padding: 6px 16px; border-radius: 20px; font-weight: 700; font-size: 1.1rem; }
    .tier-d { background: #dc3545; color: white; padding: 6px 16px; border-radius: 20px; font-weight: 700; font-size: 1.1rem; }

    /* Metric card */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px; border-radius: 12px; color: white; text-align: center;
    }
    .metric-card h3 { margin: 0; font-size: 2rem; }
    .metric-card p { margin: 5px 0 0 0; opacity: 0.85; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper functions for data loading and model inference
# ---------------------------------------------------------------------------
@st.cache_data
def load_account_data() -> pd.DataFrame:
    """
    Load the account dataset. Generate it first if the CSV doesn't exist.
    Returns a DataFrame with all account fields plus model predictions.
    """
    csv_path = PROJECT_ROOT / "data" / "accounts.csv"
    if not csv_path.exists():
        save_accounts(str(csv_path))
    return pd.read_csv(csv_path)


@st.cache_resource
def load_model():
    """
    Load the trained propensity model. Train it first if the joblib doesn't exist.
    Returns the sklearn Pipeline object.
    """
    model_path = PROJECT_ROOT / "model" / "propensity_model.joblib"
    if not model_path.exists():
        train_and_evaluate()
    return joblib.load(model_path)


def score_accounts(df: pd.DataFrame, model) -> pd.DataFrame:
    """
    Apply the propensity model to a DataFrame of accounts.
    Adds 'propensity_score' and 'tier' columns.
    """
    # Prepare feature matrix — only the columns the model expects
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()

    # Predict probabilities (column 1 = probability of converted=1)
    probabilities = model.predict_proba(X)[:, 1]

    # Add predictions to the DataFrame
    scored = df.copy()
    scored["propensity_score"] = np.round(probabilities, 3)
    scored["tier"] = scored["propensity_score"].apply(assign_tier)

    return scored


def calculate_account_value(row: pd.Series) -> float:
    """
    Calculate a composite account value score (0-100) based on revenue,
    employee count, growth rate, and tech sophistication. This is the
    Y-axis in the prioritization matrix.

    The formula weights revenue most heavily (it's the primary indicator
    of deal size potential), with growth and tech as secondary signals.
    """
    # Normalize each component to a 0-1 scale using reasonable max values
    rev_score = min(row["annual_revenue_mm"] / 500, 1.0)    # $500M+ = max
    emp_score = min(row["employee_count"] / 10000, 1.0)     # 10K+ = max
    growth_score = min(max(row["growth_rate_pct"], 0) / 50, 1.0)  # 50%+ = max
    tech_score = row["tech_stack_score"] / 10                # Already 1-10

    # Weighted composite — revenue is king, but tech and growth matter
    value = (
        0.40 * rev_score +
        0.15 * emp_score +
        0.25 * growth_score +
        0.20 * tech_score
    ) * 100

    return round(value, 1)


# ---------------------------------------------------------------------------
# Load data and model at startup
# ---------------------------------------------------------------------------
df_accounts = load_account_data()
model = load_model()
df_scored = score_accounts(df_accounts, model)

# Add account value for the prioritization matrix
df_scored["account_value"] = df_scored.apply(calculate_account_value, axis=1)

# ---------------------------------------------------------------------------
# Sidebar — navigation and summary stats
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Territory & Account Scoring")
    st.markdown("---")
    st.markdown(
        "**ML-powered account scoring** for media sales territories. "
        "Predicts propensity-to-buy, assigns tiers, and generates "
        "territory plans."
    )
    st.markdown("---")
    st.markdown("#### Portfolio Summary")

    tier_counts = df_scored["tier"].value_counts().sort_index()
    for tier_label in ["A", "B", "C", "D"]:
        count = tier_counts.get(tier_label, 0)
        st.metric(f"Tier {tier_label} Accounts", count)

    st.markdown("---")
    avg_propensity = df_scored["propensity_score"].mean()
    st.metric("Avg Propensity", f"{avg_propensity:.1%}")
    total_revenue = df_scored["annual_revenue_mm"].sum()
    st.metric("Total Territory Revenue", f"${total_revenue:,.0f}M")

    st.markdown("---")
    st.caption("Built by CJ Fleming | Media Sales & AI")


# ---------------------------------------------------------------------------
# Tab Layout
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Account Scorer",
    "Territory Planner",
    "Prioritization Matrix",
    "Pipeline Coverage",
])


# ===========================================================================
# TAB 1: ACCOUNT SCORER
# ===========================================================================
with tab1:
    st.header("Account Scorer")
    st.markdown(
        "Enter account details to predict conversion probability and tier assignment. "
        "The model uses logistic regression trained on historical account data."
    )

    # --- Input Form ---
    with st.form("account_scorer_form"):
        st.subheader("Account Details")

        col1, col2, col3 = st.columns(3)

        with col1:
            input_company = st.text_input("Company Name", placeholder="e.g., Apex Media Group")
            input_industry = st.selectbox("Industry", INDUSTRIES)
            input_revenue = st.number_input(
                "Annual Revenue ($M)", min_value=5.0, max_value=5000.0, value=100.0, step=10.0,
            )

        with col2:
            input_employees = st.number_input(
                "Employee Count", min_value=25, max_value=50000, value=500, step=50,
            )
            input_tech = st.slider("Tech Stack Score", min_value=1, max_value=10, value=6)
            input_growth = st.number_input(
                "Growth Rate (%)", min_value=-15.0, max_value=80.0, value=10.0, step=1.0,
            )

        with col3:
            input_vendor = st.selectbox("Existing Vendor", VENDORS)
            input_social = st.slider("Social Signals Score", min_value=1, max_value=10, value=5)
            input_engagement = st.number_input(
                "Engagement History (touchpoints)", min_value=0, max_value=20, value=3,
            )

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            input_region = st.selectbox("Region", list(REGIONS.keys()))

        score_submitted = st.form_submit_button("Score This Account", type="primary")

    # --- Scoring Output ---
    if score_submitted:
        # Build a single-row DataFrame matching the model's expected features
        input_data = pd.DataFrame([{
            "annual_revenue_mm": input_revenue,
            "employee_count": input_employees,
            "tech_stack_score": input_tech,
            "growth_rate_pct": input_growth,
            "social_signals_score": input_social,
            "engagement_history": input_engagement,
            "industry": input_industry,
            "existing_vendor": input_vendor,
            "region": input_region,
        }])

        # Get prediction from the model
        probability = model.predict_proba(input_data[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1][0]
        tier = assign_tier(probability)

        # Display results in a prominent card
        tier_colors = {"A": "#28a745", "B": "#17a2b8", "C": "#ffc107", "D": "#dc3545"}
        tier_text_colors = {"A": "#fff", "B": "#fff", "C": "#333", "D": "#fff"}
        tier_labels = {
            "A": "Tier A — High Priority (Invest)",
            "B": "Tier B — Growth Target (Grow)",
            "C": "Tier C — Maintain & Nurture",
            "D": "Tier D — Deprioritize",
        }

        st.markdown(f"""
        <div style="
            background-color: {tier_colors[tier]}22;
            border: 3px solid {tier_colors[tier]};
            border-radius: 16px;
            padding: 30px;
            text-align: center;
            margin: 20px 0;
        ">
            <h2 style="color: {tier_colors[tier]}; margin: 0;">
                {input_company or 'This Account'}
            </h2>
            <div style="margin: 15px 0;">
                <span class="tier-{tier.lower()}" style="font-size: 1.3rem;">
                    TIER {tier}
                </span>
            </div>
            <h3 style="color: #333; margin: 10px 0;">
                Conversion Probability: {probability:.1%}
            </h3>
            <p style="color: #666; font-size: 1.1rem;">
                {tier_labels[tier]}
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Feature contribution breakdown
        st.subheader("Score Drivers")
        st.markdown("How each input factor contributes to the overall score.")

        # Show a radar chart of the input features (normalized to 0-1 scale)
        radar_data = {
            "Revenue": min(input_revenue / 500, 1.0),
            "Employees": min(input_employees / 10000, 1.0),
            "Tech Stack": input_tech / 10,
            "Growth": min(max(input_growth, 0) / 50, 1.0),
            "Social Signals": input_social / 10,
            "Engagement": input_engagement / 20,
        }

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=list(radar_data.values()),
            theta=list(radar_data.keys()),
            fill="toself",
            fillcolor=f"{tier_colors[tier]}33",
            line_color=tier_colors[tier],
            name="Account Profile",
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=False,
            height=400,
            title="Account Profile Radar",
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # Comparison to portfolio
        st.subheader("Portfolio Comparison")
        col_a, col_b, col_c = st.columns(3)

        portfolio_avg_rev = df_scored["annual_revenue_mm"].mean()
        col_a.metric(
            "Revenue vs. Portfolio Avg",
            f"${input_revenue:.0f}M",
            delta=f"{((input_revenue - portfolio_avg_rev) / portfolio_avg_rev * 100):.0f}%",
        )

        portfolio_avg_prob = df_scored["propensity_score"].mean()
        col_b.metric(
            "Propensity vs. Portfolio Avg",
            f"{probability:.1%}",
            delta=f"{((probability - portfolio_avg_prob) / portfolio_avg_prob * 100):.0f}%",
        )

        tier_pct = (df_scored["tier"] == tier).mean()
        col_c.metric(
            f"Tier {tier} in Portfolio",
            f"{tier_pct:.0%}",
            help=f"Percentage of existing accounts also in Tier {tier}",
        )


# ===========================================================================
# TAB 2: TERRITORY PLANNER
# ===========================================================================
with tab2:
    st.header("Territory Planner")
    st.markdown(
        "Segment your territory by account tier, view geographic distribution, "
        "and calculate territory value. Use the sample dataset or upload your own."
    )

    # --- Data Source Selection ---
    data_source = st.radio(
        "Data Source",
        ["Sample Data (200 accounts)", "Upload CSV"],
        horizontal=True,
    )

    if data_source == "Upload CSV":
        uploaded_file = st.file_uploader("Upload account CSV", type=["csv"])
        if uploaded_file:
            df_territory = pd.read_csv(uploaded_file)
            # Validate required columns exist
            required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
            missing = required - set(df_territory.columns)
            if missing:
                st.error(f"Missing required columns: {', '.join(missing)}")
                st.stop()
            df_territory = score_accounts(df_territory, model)
            df_territory["account_value"] = df_territory.apply(calculate_account_value, axis=1)
        else:
            st.info("Upload a CSV with account data, or switch to Sample Data.")
            st.stop()
    else:
        df_territory = df_scored.copy()

    # --- Territory Summary Metrics ---
    st.markdown("### Territory Overview")
    m1, m2, m3, m4 = st.columns(4)

    total_accounts = len(df_territory)
    total_rev = df_territory["annual_revenue_mm"].sum()
    tier_a_count = (df_territory["tier"] == "A").sum()
    weighted_propensity = (
        df_territory["propensity_score"] * df_territory["annual_revenue_mm"]
    ).sum() / total_rev

    with m1:
        st.markdown(f'<div class="metric-card"><h3>{total_accounts}</h3><p>Total Accounts</p></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><h3>${total_rev:,.0f}M</h3><p>Total Revenue</p></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><h3>{tier_a_count}</h3><p>Tier A Accounts</p></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><h3>{weighted_propensity:.0%}</h3><p>Wtd Avg Propensity</p></div>', unsafe_allow_html=True)

    st.markdown("---")

    # --- Tier Segmentation ---
    st.subheader("Account Segmentation by Tier")

    col_chart, col_table = st.columns([2, 1])

    with col_chart:
        # Tier distribution bar chart
        tier_summary = df_territory.groupby("tier").agg(
            count=("company_name", "count"),
            total_revenue=("annual_revenue_mm", "sum"),
            avg_propensity=("propensity_score", "mean"),
        ).reindex(["A", "B", "C", "D"])

        fig_tier = go.Figure()
        tier_colors_list = ["#28a745", "#17a2b8", "#ffc107", "#dc3545"]

        fig_tier.add_trace(go.Bar(
            x=["Tier A", "Tier B", "Tier C", "Tier D"],
            y=tier_summary["count"].values,
            marker_color=tier_colors_list,
            text=tier_summary["count"].values,
            textposition="auto",
            name="Account Count",
        ))

        fig_tier.update_layout(
            title="Accounts by Tier",
            yaxis_title="Number of Accounts",
            showlegend=False,
            height=350,
        )
        st.plotly_chart(fig_tier, use_container_width=True)

    with col_table:
        st.markdown("**Tier Breakdown**")
        tier_display = tier_summary.copy()
        tier_display.columns = ["Accounts", "Revenue ($M)", "Avg Propensity"]
        tier_display["Revenue ($M)"] = tier_display["Revenue ($M)"].apply(lambda x: f"${x:,.0f}")
        tier_display["Avg Propensity"] = tier_display["Avg Propensity"].apply(lambda x: f"{x:.1%}")
        tier_display.index = [f"Tier {t}" for t in tier_display.index]
        st.dataframe(tier_display, use_container_width=True)

    # --- Geographic Distribution ---
    st.subheader("Geographic Distribution")

    # Regional breakdown with revenue and tier mix
    region_data = df_territory.groupby("region").agg(
        accounts=("company_name", "count"),
        total_revenue=("annual_revenue_mm", "sum"),
        tier_a=("tier", lambda x: (x == "A").sum()),
        avg_propensity=("propensity_score", "mean"),
    ).reset_index()

    col_geo1, col_geo2 = st.columns(2)

    with col_geo1:
        # Treemap showing region → tier hierarchy
        region_tier = df_territory.groupby(["region", "tier"]).agg(
            count=("company_name", "count"),
            revenue=("annual_revenue_mm", "sum"),
        ).reset_index()

        fig_tree = px.treemap(
            region_tier,
            path=["region", "tier"],
            values="count",
            color="tier",
            color_discrete_map={"A": "#28a745", "B": "#17a2b8", "C": "#ffc107", "D": "#dc3545"},
            title="Region → Tier Distribution",
        )
        fig_tree.update_layout(height=400)
        st.plotly_chart(fig_tree, use_container_width=True)

    with col_geo2:
        # Revenue by region horizontal bar
        fig_region_rev = px.bar(
            region_data.sort_values("total_revenue", ascending=True),
            x="total_revenue",
            y="region",
            orientation="h",
            color="avg_propensity",
            color_continuous_scale="Viridis",
            title="Territory Value by Region",
            labels={"total_revenue": "Revenue ($M)", "region": "Region", "avg_propensity": "Avg Propensity"},
        )
        fig_region_rev.update_layout(height=400)
        st.plotly_chart(fig_region_rev, use_container_width=True)

    # --- Industry Mix ---
    st.subheader("Industry Mix")
    industry_data = df_territory.groupby("industry").agg(
        accounts=("company_name", "count"),
        revenue=("annual_revenue_mm", "sum"),
        avg_propensity=("propensity_score", "mean"),
    ).reset_index().sort_values("revenue", ascending=False)

    fig_industry = px.bar(
        industry_data,
        x="industry",
        y="revenue",
        color="avg_propensity",
        color_continuous_scale="RdYlGn",
        text="accounts",
        title="Revenue and Propensity by Industry",
        labels={"revenue": "Revenue ($M)", "industry": "Industry", "avg_propensity": "Avg Propensity"},
    )
    fig_industry.update_layout(height=400)
    fig_industry.update_traces(texttemplate="%{text} accounts", textposition="outside")
    st.plotly_chart(fig_industry, use_container_width=True)

    # --- Full Account Table ---
    st.subheader("All Accounts")

    # Filter controls
    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        tier_filter = st.multiselect("Filter by Tier", ["A", "B", "C", "D"], default=["A", "B", "C", "D"])
    with filter_col2:
        industry_filter = st.multiselect("Filter by Industry", INDUSTRIES, default=INDUSTRIES)
    with filter_col3:
        region_filter = st.multiselect("Filter by Region", list(REGIONS.keys()), default=list(REGIONS.keys()))

    filtered = df_territory[
        (df_territory["tier"].isin(tier_filter)) &
        (df_territory["industry"].isin(industry_filter)) &
        (df_territory["region"].isin(region_filter))
    ].sort_values("propensity_score", ascending=False)

    display_cols = [
        "company_name", "industry", "annual_revenue_mm", "employee_count",
        "tech_stack_score", "growth_rate_pct", "existing_vendor",
        "social_signals_score", "engagement_history", "region",
        "propensity_score", "tier",
    ]

    st.dataframe(
        filtered[display_cols].rename(columns={
            "company_name": "Company",
            "industry": "Industry",
            "annual_revenue_mm": "Revenue ($M)",
            "employee_count": "Employees",
            "tech_stack_score": "Tech Score",
            "growth_rate_pct": "Growth %",
            "existing_vendor": "Current Vendor",
            "social_signals_score": "Social Score",
            "engagement_history": "Engagements",
            "region": "Region",
            "propensity_score": "Propensity",
            "tier": "Tier",
        }),
        use_container_width=True,
        hide_index=True,
        height=500,
    )


# ===========================================================================
# TAB 3: PRIORITIZATION MATRIX
# ===========================================================================
with tab3:
    st.header("Prioritization Matrix")
    st.markdown(
        "2x2 matrix mapping **Account Value** (Y-axis) against **Propensity to Buy** (X-axis). "
        "Each quadrant has a clear strategic action."
    )

    # --- Quadrant Definitions ---
    st.markdown("""
    | Quadrant | Value | Propensity | Strategy |
    |---|---|---|---|
    | **Invest** (top-right) | High | High | Maximum resources — these are your best bets |
    | **Grow** (bottom-right) | Low | High | Likely to convert but smaller deals — efficient plays |
    | **Maintain** (top-left) | High | Low | Big accounts with low intent — long-term nurture |
    | **Deprioritize** (bottom-left) | Low | Low | Minimal investment — automated touch only |
    """)

    st.markdown("---")

    # --- The Scatter Plot Matrix ---
    # Calculate medians for quadrant dividers
    value_median = df_scored["account_value"].median()
    propensity_median = df_scored["propensity_score"].median()

    # Assign quadrant labels based on median splits
    def assign_quadrant(row):
        high_value = row["account_value"] >= value_median
        high_propensity = row["propensity_score"] >= propensity_median
        if high_value and high_propensity:
            return "Invest"
        elif not high_value and high_propensity:
            return "Grow"
        elif high_value and not high_propensity:
            return "Maintain"
        else:
            return "Deprioritize"

    df_matrix = df_scored.copy()
    df_matrix["quadrant"] = df_matrix.apply(assign_quadrant, axis=1)

    # Color mapping for quadrants
    quadrant_colors = {
        "Invest": "#28a745",
        "Grow": "#17a2b8",
        "Maintain": "#ffc107",
        "Deprioritize": "#dc3545",
    }

    fig_matrix = px.scatter(
        df_matrix,
        x="propensity_score",
        y="account_value",
        color="quadrant",
        color_discrete_map=quadrant_colors,
        size="annual_revenue_mm",
        hover_data=["company_name", "industry", "tier", "annual_revenue_mm"],
        title="Account Prioritization Matrix",
        labels={
            "propensity_score": "Propensity to Buy",
            "account_value": "Account Value Score",
            "quadrant": "Strategy",
            "annual_revenue_mm": "Revenue ($M)",
        },
    )

    # Add quadrant divider lines at the median values
    fig_matrix.add_vline(x=propensity_median, line_dash="dash", line_color="#999", line_width=1)
    fig_matrix.add_hline(y=value_median, line_dash="dash", line_color="#999", line_width=1)

    # Add quadrant labels as annotations
    fig_matrix.add_annotation(x=0.85, y=95, text="<b>INVEST</b>", showarrow=False,
                              font=dict(size=16, color="#28a745"), xref="x", yref="y")
    fig_matrix.add_annotation(x=0.85, y=5, text="<b>GROW</b>", showarrow=False,
                              font=dict(size=16, color="#17a2b8"), xref="x", yref="y")
    fig_matrix.add_annotation(x=0.05, y=95, text="<b>MAINTAIN</b>", showarrow=False,
                              font=dict(size=16, color="#d4a017"), xref="x", yref="y")
    fig_matrix.add_annotation(x=0.05, y=5, text="<b>DEPRIORITIZE</b>", showarrow=False,
                              font=dict(size=16, color="#dc3545"), xref="x", yref="y")

    fig_matrix.update_layout(height=600, xaxis_range=[-0.05, 1.05], yaxis_range=[-5, 105])
    st.plotly_chart(fig_matrix, use_container_width=True)

    # --- Quadrant Summary Table ---
    st.subheader("Quadrant Summary")

    quadrant_summary = df_matrix.groupby("quadrant").agg(
        accounts=("company_name", "count"),
        total_revenue=("annual_revenue_mm", "sum"),
        avg_propensity=("propensity_score", "mean"),
        avg_value=("account_value", "mean"),
    ).reindex(["Invest", "Grow", "Maintain", "Deprioritize"])

    q_cols = st.columns(4)

    for i, (quadrant, row) in enumerate(quadrant_summary.iterrows()):
        with q_cols[i]:
            color = quadrant_colors[quadrant]
            st.markdown(f"""
            <div style="border: 2px solid {color}; border-radius: 12px; padding: 15px; text-align: center;">
                <h4 style="color: {color}; margin: 0;">{quadrant}</h4>
                <p><b>{int(row['accounts'])}</b> accounts</p>
                <p><b>${row['total_revenue']:,.0f}M</b> revenue</p>
                <p>Avg propensity: <b>{row['avg_propensity']:.1%}</b></p>
            </div>
            """, unsafe_allow_html=True)

    # --- Top accounts per quadrant ---
    st.subheader("Top Accounts by Quadrant")

    selected_quadrant = st.selectbox("Select Quadrant", ["Invest", "Grow", "Maintain", "Deprioritize"])
    q_accounts = df_matrix[df_matrix["quadrant"] == selected_quadrant].sort_values(
        "propensity_score", ascending=False,
    ).head(10)

    st.dataframe(
        q_accounts[["company_name", "industry", "annual_revenue_mm", "propensity_score", "tier", "region"]].rename(columns={
            "company_name": "Company",
            "industry": "Industry",
            "annual_revenue_mm": "Revenue ($M)",
            "propensity_score": "Propensity",
            "tier": "Tier",
            "region": "Region",
        }),
        use_container_width=True,
        hide_index=True,
    )


# ===========================================================================
# TAB 4: PIPELINE COVERAGE
# ===========================================================================
with tab4:
    st.header("Pipeline Coverage Analysis")
    st.markdown(
        "Model how your current pipeline covers quota at different conversion rates. "
        "Identifies whether you have enough pipeline to hit your number."
    )

    # --- Quota and Conversion Rate Inputs ---
    st.subheader("Parameters")
    param_col1, param_col2, param_col3 = st.columns(3)

    with param_col1:
        annual_quota = st.number_input(
            "Annual Quota ($M)", min_value=1.0, max_value=500.0, value=50.0, step=5.0,
        )
    with param_col2:
        avg_deal_size = st.number_input(
            "Avg Deal Size ($M)", min_value=0.1, max_value=50.0, value=2.0, step=0.5,
        )
    with param_col3:
        pipeline_multiplier_target = st.number_input(
            "Target Pipeline Multiplier (X)", min_value=1.0, max_value=10.0, value=3.0, step=0.5,
            help="Industry standard is 3-4X quota in pipeline",
        )

    st.markdown("---")

    # --- Pipeline Value Calculation ---
    # Estimate pipeline value from scored accounts: Tier A accounts are in active
    # pipeline, Tier B are qualified, Tier C are developing, Tier D are suspects
    pipeline_weights = {"A": 1.0, "B": 0.6, "C": 0.25, "D": 0.05}

    df_pipeline = df_scored.copy()
    df_pipeline["pipeline_value"] = df_pipeline.apply(
        lambda row: row["annual_revenue_mm"] * avg_deal_size / 100 * pipeline_weights.get(row["tier"], 0),
        axis=1,
    )

    total_pipeline = df_pipeline["pipeline_value"].sum()
    pipeline_multiplier = total_pipeline / annual_quota if annual_quota > 0 else 0

    # --- Coverage Metrics ---
    st.subheader("Pipeline Health")
    h_cols = st.columns(4)

    with h_cols[0]:
        st.metric("Total Pipeline Value", f"${total_pipeline:,.1f}M")
    with h_cols[1]:
        delta_color = "normal" if pipeline_multiplier >= pipeline_multiplier_target else "inverse"
        st.metric(
            "Pipeline Multiplier",
            f"{pipeline_multiplier:.1f}X",
            delta=f"{'Healthy' if pipeline_multiplier >= pipeline_multiplier_target else 'Below Target'}",
            delta_color=delta_color,
        )
    with h_cols[2]:
        deals_needed = annual_quota / avg_deal_size if avg_deal_size > 0 else 0
        st.metric("Deals Needed for Quota", f"{deals_needed:.0f}")
    with h_cols[3]:
        gap = max(0, annual_quota * pipeline_multiplier_target - total_pipeline)
        st.metric("Pipeline Gap", f"${gap:,.1f}M" if gap > 0 else "None")

    st.markdown("---")

    # --- Conversion Rate Sensitivity Analysis ---
    st.subheader("Conversion Rate Sensitivity")
    st.markdown(
        "How much revenue does the pipeline generate at different conversion rates? "
        "The highlighted row shows the rate needed to exactly hit quota."
    )

    conversion_rates = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    sensitivity_data = []

    for rate in conversion_rates:
        expected_revenue = total_pipeline * rate
        pct_of_quota = expected_revenue / annual_quota * 100 if annual_quota > 0 else 0
        deals_at_rate = total_pipeline / avg_deal_size * rate if avg_deal_size > 0 else 0

        sensitivity_data.append({
            "Conversion Rate": f"{rate:.0%}",
            "Expected Revenue ($M)": f"${expected_revenue:,.1f}",
            "% of Quota": f"{pct_of_quota:.0f}%",
            "Expected Deals": f"{deals_at_rate:.0f}",
            "Status": "HIT" if pct_of_quota >= 100 else "MISS",
        })

    sensitivity_df = pd.DataFrame(sensitivity_data)
    st.dataframe(sensitivity_df, use_container_width=True, hide_index=True)

    # --- Visual: Pipeline Coverage Waterfall ---
    st.subheader("Pipeline by Tier")

    tier_pipeline = df_pipeline.groupby("tier").agg(
        accounts=("company_name", "count"),
        raw_value=("annual_revenue_mm", "sum"),
        weighted_pipeline=("pipeline_value", "sum"),
    ).reindex(["A", "B", "C", "D"])

    fig_waterfall = go.Figure()

    # Stacked bar: raw value vs. weighted pipeline value by tier
    fig_waterfall.add_trace(go.Bar(
        x=[f"Tier {t}" for t in tier_pipeline.index],
        y=tier_pipeline["weighted_pipeline"].values,
        name="Weighted Pipeline",
        marker_color=["#28a745", "#17a2b8", "#ffc107", "#dc3545"],
        text=[f"${v:,.1f}M" for v in tier_pipeline["weighted_pipeline"].values],
        textposition="auto",
    ))

    # Add quota line
    fig_waterfall.add_hline(
        y=annual_quota, line_dash="dash", line_color="black",
        annotation_text=f"Quota: ${annual_quota:,.0f}M",
    )

    fig_waterfall.update_layout(
        title="Weighted Pipeline Value by Tier",
        yaxis_title="Pipeline Value ($M)",
        showlegend=True,
        height=400,
    )
    st.plotly_chart(fig_waterfall, use_container_width=True)

    # --- Cumulative pipeline coverage chart ---
    st.subheader("Cumulative Pipeline Coverage")

    # Show how pipeline accumulates as you move from Tier A → D
    cumulative_values = tier_pipeline["weighted_pipeline"].cumsum()

    fig_cumulative = go.Figure()

    fig_cumulative.add_trace(go.Scatter(
        x=[f"Tier {t}" for t in cumulative_values.index],
        y=cumulative_values.values,
        mode="lines+markers+text",
        text=[f"${v:,.1f}M" for v in cumulative_values.values],
        textposition="top center",
        line=dict(color="#667eea", width=3),
        marker=dict(size=12, color="#667eea"),
        fill="tozeroy",
        fillcolor="rgba(102, 126, 234, 0.15)",
    ))

    fig_cumulative.add_hline(
        y=annual_quota, line_dash="dash", line_color="red",
        annotation_text=f"Quota: ${annual_quota:,.0f}M",
    )
    fig_cumulative.add_hline(
        y=annual_quota * pipeline_multiplier_target, line_dash="dot", line_color="green",
        annotation_text=f"Target Pipeline ({pipeline_multiplier_target}X): ${annual_quota * pipeline_multiplier_target:,.0f}M",
    )

    fig_cumulative.update_layout(
        title="Cumulative Pipeline Coverage (Tier A → D)",
        yaxis_title="Cumulative Pipeline ($M)",
        height=400,
    )
    st.plotly_chart(fig_cumulative, use_container_width=True)

    # --- Action Items Based on Coverage ---
    st.subheader("Recommended Actions")

    if pipeline_multiplier >= pipeline_multiplier_target:
        st.success(
            f"Pipeline is healthy at **{pipeline_multiplier:.1f}X** quota "
            f"(target: {pipeline_multiplier_target:.1f}X). Focus on conversion — "
            f"move Tier A accounts through the funnel."
        )
    elif pipeline_multiplier >= pipeline_multiplier_target * 0.7:
        st.warning(
            f"Pipeline is at **{pipeline_multiplier:.1f}X** quota, below the "
            f"{pipeline_multiplier_target:.1f}X target. Actions:\n"
            f"- Accelerate Tier B accounts with targeted outreach\n"
            f"- Increase engagement with Tier C accounts to qualify/disqualify\n"
            f"- Gap to close: **${gap:,.1f}M** in additional pipeline"
        )
    else:
        st.error(
            f"Pipeline is critically low at **{pipeline_multiplier:.1f}X** quota. "
            f"Significant prospecting required:\n"
            f"- Pipeline gap: **${gap:,.1f}M**\n"
            f"- Need approximately **{gap / avg_deal_size:.0f}** additional opportunities\n"
            f"- Recommend territory expansion or marketing-sourced pipeline support"
        )
