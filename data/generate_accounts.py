"""
Synthetic Account Data Generator
=================================
Generates 200 realistic B2B account records for the Territory & Account
Scoring Model. Each account represents a potential media/advertising
customer with attributes that feed into the propensity-to-buy model.

The generator uses controlled randomness with a fixed seed so results
are reproducible. Revenue distributions, industry mixes, and geographic
spreads are calibrated to resemble a real media sales territory.

Generated Fields:
    - company_name: Realistic company name
    - industry: One of 8 media/advertising verticals
    - annual_revenue: In millions USD (log-normal distribution)
    - employee_count: Correlated with revenue
    - tech_stack_score: 1-10 indicator of tech sophistication
    - growth_rate: YoY revenue growth percentage
    - existing_vendor: Current vendor (competitor or none)
    - social_signals_score: 1-10 based on hiring, funding, press
    - engagement_history: Number of prior touchpoints (0-20)
    - region: US geographic region
    - state: US state abbreviation
    - converted: Binary label — did this account convert? (target variable)
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Fixed seed for reproducibility across runs
# ---------------------------------------------------------------------------
SEED = 42
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
N_ACCOUNTS = 200

# Industry distribution — weighted to reflect a media sales territory
INDUSTRIES = [
    "Media & Entertainment",
    "Retail & E-Commerce",
    "Financial Services",
    "Healthcare & Pharma",
    "Technology",
    "Automotive",
    "Travel & Hospitality",
    "CPG & Food & Beverage",
]
INDUSTRY_WEIGHTS = [0.20, 0.18, 0.15, 0.10, 0.12, 0.08, 0.08, 0.09]

# Geographic regions and their state pools
REGIONS = {
    "Northeast": ["NY", "NJ", "CT", "MA", "PA"],
    "Southeast": ["FL", "GA", "NC", "VA", "TN"],
    "Midwest": ["IL", "OH", "MI", "MN", "WI"],
    "Southwest": ["TX", "AZ", "CO", "NV", "NM"],
    "West": ["CA", "WA", "OR", "UT", "HI"],
}
REGION_WEIGHTS = [0.25, 0.20, 0.15, 0.15, 0.25]

# Existing vendor landscape — competitors in the media sales space
VENDORS = [
    "None",
    "Google Ad Manager",
    "The Trade Desk",
    "Xandr (Microsoft)",
    "Magnite",
    "Amazon Ads",
    "Comcast FreeWheel",
    "Other",
]
VENDOR_WEIGHTS = [0.25, 0.15, 0.12, 0.10, 0.08, 0.12, 0.08, 0.10]

# Company name components for realistic name generation
NAME_PREFIXES = [
    "Apex", "Vertex", "Pinnacle", "Summit", "Horizon", "Nexus", "Prime",
    "Stellar", "Vanguard", "Atlas", "Quantum", "Catalyst", "Beacon",
    "Meridian", "Ascent", "Forge", "Pulse", "Crest", "Nova", "Zenith",
    "Echo", "Onyx", "Stratos", "Ember", "Flux", "Aether", "Cobalt",
    "Radiant", "Kinetic", "Helix", "Vector", "Orion", "Pacific",
    "Evergreen", "Ironclad", "Sapphire", "Titan", "Falcon", "Coral",
    "Sterling", "Granite", "Ivory", "Sequoia", "Crimson", "Indigo",
    "Obsidian", "Alpine", "Cypress", "Velocity", "Prism",
]
NAME_SUFFIXES = [
    "Media", "Digital", "Group", "Networks", "Studios", "Interactive",
    "Communications", "Technologies", "Solutions", "Enterprises",
    "Holdings", "Partners", "Brands", "Global", "Labs", "Ventures",
    "Creative", "Analytics", "Dynamics", "Systems", "Corp",
]


def generate_company_names(n: int) -> list[str]:
    """
    Generate n unique, realistic-sounding company names by combining
    a prefix with a suffix from curated word lists.
    """
    names = set()
    while len(names) < n:
        prefix = rng.choice(NAME_PREFIXES)
        suffix = rng.choice(NAME_SUFFIXES)
        name = f"{prefix} {suffix}"
        names.add(name)
    return list(names)[:n]


def generate_accounts() -> pd.DataFrame:
    """
    Generate the full synthetic account dataset.

    The conversion label (target variable) is determined by a logistic
    function of the features, creating realistic correlations:
        - Higher revenue → slightly higher conversion
        - Higher tech stack score → higher conversion
        - Higher growth rate → higher conversion
        - Higher social signals → higher conversion
        - More engagement history → higher conversion
        - Having no existing vendor → lower conversion (no proven need)

    Returns:
        DataFrame with N_ACCOUNTS rows and all account fields.
    """
    # --- Generate base attributes ---
    companies = generate_company_names(N_ACCOUNTS)

    # Industry assignment using weighted random choice
    industries = rng.choice(INDUSTRIES, size=N_ACCOUNTS, p=INDUSTRY_WEIGHTS)

    # Annual revenue follows a log-normal distribution (in millions)
    # Median ~$50M, range roughly $5M to $2B+
    annual_revenue = np.round(rng.lognormal(mean=3.9, sigma=1.1, size=N_ACCOUNTS), 1)
    annual_revenue = np.clip(annual_revenue, 5, 5000)  # Floor at $5M, cap at $5B

    # Employee count correlated with revenue (roughly $200K per employee + noise)
    employee_count = (annual_revenue * 1_000_000 / 200_000 * rng.uniform(0.5, 1.5, N_ACCOUNTS)).astype(int)
    employee_count = np.clip(employee_count, 25, 50000)

    # Tech stack sophistication score (1-10)
    # Higher for Tech and Media industries
    tech_base = rng.normal(5.5, 1.8, N_ACCOUNTS)
    for i, ind in enumerate(industries):
        if ind in ("Technology", "Media & Entertainment"):
            tech_base[i] += 1.5
        elif ind in ("Financial Services",):
            tech_base[i] += 0.8
    tech_stack_score = np.clip(np.round(tech_base), 1, 10).astype(int)

    # Year-over-year growth rate (%)
    # Most companies grow 0-15%, some shrink, some hyper-grow
    growth_rate = np.round(rng.normal(8, 12, N_ACCOUNTS), 1)
    growth_rate = np.clip(growth_rate, -15, 80)

    # Existing vendor assignment
    existing_vendor = rng.choice(VENDORS, size=N_ACCOUNTS, p=VENDOR_WEIGHTS)

    # Social signals score (1-10) — hiring activity, funding rounds, press mentions
    social_base = rng.normal(5, 2, N_ACCOUNTS)
    # Boost for high-growth companies (they tend to have more press/hiring)
    social_base += (growth_rate / 20)
    social_signals_score = np.clip(np.round(social_base), 1, 10).astype(int)

    # Engagement history — number of prior touchpoints with our sales team
    # Exponential-ish distribution: many at 0-3, fewer at 10+
    engagement_history = rng.poisson(lam=4, size=N_ACCOUNTS)
    engagement_history = np.clip(engagement_history, 0, 20)

    # Geographic region and state
    regions = rng.choice(list(REGIONS.keys()), size=N_ACCOUNTS, p=REGION_WEIGHTS)
    states = [rng.choice(REGIONS[r]) for r in regions]

    # --- Generate conversion labels using a logistic model ---
    # This creates realistic correlations between features and outcomes.
    # The coefficients are chosen to produce roughly 30% overall conversion rate.
    log_revenue = np.log(annual_revenue + 1)  # Log-transform for the model
    has_vendor = (existing_vendor != "None").astype(float)

    # Linear combination of features (logistic regression input)
    z = (
        -3.5                                     # Intercept (controls base rate)
        + 0.15 * (log_revenue - 3.9)             # Revenue effect (centered)
        + 0.25 * (tech_stack_score - 5.5)        # Tech sophistication
        + 0.03 * growth_rate                     # Growth momentum
        + 0.15 * (social_signals_score - 5)      # Market signals
        + 0.12 * engagement_history              # Sales engagement
        + 0.5 * has_vendor                       # Has proven need (has a vendor)
    )

    # Sigmoid function to convert to probability, then sample binary outcome
    prob = 1 / (1 + np.exp(-z))
    converted = rng.binomial(1, prob)

    # --- Assemble the DataFrame ---
    df = pd.DataFrame({
        "company_name": companies,
        "industry": industries,
        "annual_revenue_mm": annual_revenue,
        "employee_count": employee_count,
        "tech_stack_score": tech_stack_score,
        "growth_rate_pct": growth_rate,
        "existing_vendor": existing_vendor,
        "social_signals_score": social_signals_score,
        "engagement_history": engagement_history,
        "region": regions,
        "state": states,
        "converted": converted,
    })

    return df


def save_accounts(output_path: str | None = None) -> pd.DataFrame:
    """
    Generate accounts and save to CSV.

    Args:
        output_path: Optional file path. Defaults to data/accounts.csv.

    Returns:
        The generated DataFrame.
    """
    df = generate_accounts()

    if output_path is None:
        output_path = str(Path(__file__).parent / "accounts.csv")

    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} accounts → {output_path}")
    print(f"Conversion rate: {df['converted'].mean():.1%}")
    print(f"Revenue range: ${df['annual_revenue_mm'].min():.0f}M - ${df['annual_revenue_mm'].max():.0f}M")

    return df


# ---------------------------------------------------------------------------
# Run as a standalone script to generate the CSV
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    save_accounts()
