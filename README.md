# Territory & Account Scoring Model

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**An ML-powered account scoring and territory planning tool for media sales teams.** Uses logistic regression to predict propensity-to-buy, segment accounts into tiers, and model pipeline coverage against quota.

---

## Why This Exists

Sales reps and managers waste hours manually ranking accounts based on intuition. This tool replaces gut feel with a data-driven scoring model that:

- **Predicts conversion probability** for every account using 9 features
- **Assigns tiers (A/B/C/D)** so reps know where to spend their time
- **Visualizes territory balance** across regions, industries, and deal sizes
- **Models pipeline coverage** at different conversion rates to flag quota risk early

---

## Scoring Flow

```mermaid
graph TD
    A[Account Data<br/>Revenue, Growth, Tech, Social, Engagement] --> B[Feature Engineering<br/>Scale numerics, encode categoricals]
    B --> C[Logistic Regression<br/>Trained on 200 accounts]
    C --> D[Propensity Score<br/>0-100% conversion probability]
    D --> E{Tier Assignment}
    E -->|>= 60%| F[Tier A — Invest]
    E -->|>= 40%| G[Tier B — Grow]
    E -->|>= 20%| H[Tier C — Maintain]
    E -->|< 20%| I[Tier D — Deprioritize]

    style A fill:#4a90d9,stroke:#2c6faa,color:#fff
    style B fill:#4a90d9,stroke:#2c6faa,color:#fff
    style C fill:#5cb85c,stroke:#4cae4c,color:#fff
    style D fill:#5cb85c,stroke:#4cae4c,color:#fff
    style E fill:#f0ad4e,stroke:#eea236,color:#fff
    style F fill:#28a745,stroke:#1e7e34,color:#fff
    style G fill:#17a2b8,stroke:#138496,color:#fff
    style H fill:#ffc107,stroke:#e0a800,color:#333
    style I fill:#dc3545,stroke:#c82333,color:#fff
```

---

## Features

### Account Scorer
Input any account's details and get an instant prediction:

```
┌─────────────────────────────────────────────────┐
│                                                 │
│              Apex Media Group                   │
│                                                 │
│              ┌──────────┐                       │
│              │  TIER A  │                       │
│              └──────────┘                       │
│                                                 │
│       Conversion Probability: 72.4%             │
│       Tier A — High Priority (Invest)           │
│                                                 │
├─────────────────────────────────────────────────┤
│  Revenue ████████░░  $200M                      │
│  Tech    ████████░░  8/10                       │
│  Growth  ██████░░░░  25%                        │
│  Social  ███████░░░  7/10                       │
│  Engage  █████░░░░░  10 touchpoints             │
└─────────────────────────────────────────────────┘
```

### Territory Planner
Upload accounts or use sample data to see:
- Tier distribution with account counts and revenue
- Geographic treemap (Region to Tier hierarchy)
- Revenue by region with propensity color coding
- Industry mix analysis
- Filterable full account table

### Prioritization Matrix
2x2 matrix with clear strategic labels:

```
                    Low Propensity          High Propensity
                 ┌─────────────────────┬─────────────────────┐
  High Value     │     MAINTAIN        │      INVEST         │
                 │  Long-term nurture  │  Maximum resources  │
                 │  Big but not ready  │  Best bets          │
                 ├─────────────────────┼─────────────────────┤
  Low Value      │   DEPRIORITIZE      │       GROW          │
                 │  Automated touch    │  Efficient plays    │
                 │  Minimal invest     │  Likely converts    │
                 └─────────────────────┴─────────────────────┘
```

### Pipeline Coverage
Model pipeline against quota:
- Conversion rate sensitivity table (10%-50%)
- Weighted pipeline by tier (A=100%, B=60%, C=25%, D=5%)
- Cumulative coverage chart with quota and target lines
- Automated gap analysis with recommended actions

---

## Quick Start

```bash
git clone https://github.com/cjf-iii/territory-account-scoring.git
cd territory-account-scoring
chmod +x run.sh && ./run.sh
```

The launch script automatically:
1. Installs dependencies
2. Generates 200 synthetic accounts
3. Trains the logistic regression model
4. Starts the Streamlit app

Or manually:

```bash
pip install -r requirements.txt
python data/generate_accounts.py    # Generate synthetic data
python model/train.py               # Train the model
streamlit run app.py                # Launch the app
```

Open [http://localhost:8502](http://localhost:8502) in your browser.

---

## Model Details

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression (L2 regularization) |
| Features | 9 (6 numeric + 3 categorical) |
| Training Set | 160 accounts (80/20 stratified split) |
| Class Balancing | Balanced class weights |
| Serialization | joblib |

**Numeric Features:** annual revenue, employee count, tech stack score, growth rate, social signals score, engagement history

**Categorical Features:** industry, existing vendor, region

---

## Project Structure

```
territory-account-scoring/
├── app.py                        # Main Streamlit application (4 tabs)
├── data/
│   ├── generate_accounts.py      # Synthetic data generator (200 accounts)
│   └── accounts.csv              # Generated at first run (git-ignored)
├── model/
│   ├── train.py                  # Model training pipeline
│   └── propensity_model.joblib   # Trained model (git-ignored)
├── requirements.txt
├── run.sh
└── README.md
```

---

## About the Author

**CJ Fleming** — Media sales leader with 15+ years of experience spanning digital advertising, sports media, and SaaS. Holds a Columbia University certification in Artificial Intelligence. Built this tool to demonstrate how machine learning can transform territory planning from an art into a science.

[LinkedIn](https://linkedin.com/in/cjfleming) | [GitHub](https://github.com/cjf-iii)
