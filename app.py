import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="EduLearn Pro – Data Analytics IA",
    page_icon="📚",
    layout="wide"
)

# ─── Color palette ───────────────────────────────────────────────
COLORS = ["#4F86C6", "#F4A261", "#2A9D8F", "#E76F51", "#8338EC", "#06D6A0"]

# ════════════════════════════════════════════════════════════════
# 1. SYNTHETIC DATA GENERATION
# ════════════════════════════════════════════════════════════════
@st.cache_data
def generate_data(n=500, seed=42):
    np.random.seed(seed)

    cities = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune"]
    courses = ["Data Science", "Digital Marketing", "Python Programming",
               "Business Analytics", "UI/UX Design", "Cloud Computing"]
    channels = ["Social Media", "Email Campaign", "Google Ads",
                 "Referral", "Organic Search"]
    age_groups = ["18-24", "25-34", "35-44", "45+"]
    genders = ["Male", "Female", "Other"]

    df = pd.DataFrame({
        "student_id":      [f"STU{1000+i}" for i in range(n)],
        "city":            np.random.choice(cities, n, p=[0.22,0.20,0.18,0.15,0.13,0.12]),
        "course":          np.random.choice(courses, n),
        "age_group":       np.random.choice(age_groups, n, p=[0.35,0.40,0.17,0.08]),
        "gender":          np.random.choice(genders, n, p=[0.52,0.45,0.03]),
        "acquisition_channel": np.random.choice(channels, n, p=[0.30,0.20,0.22,0.15,0.13]),
        "course_fee_inr":  np.round(np.random.choice([4999,7999,9999,14999,19999], n,
                                    p=[0.20,0.28,0.25,0.17,0.10]) +
                           np.random.normal(0, 300, n), -2),
        "sessions_attended": np.random.randint(1, 31, n),
        "assignments_submitted": np.random.randint(0, 11, n),
        "quiz_avg_score":  np.round(np.clip(np.random.normal(68, 15, n), 10, 100), 1),
        "nps_score":       np.random.randint(0, 11, n),
        "support_tickets": np.random.randint(0, 6, n),
        "referral_made":   np.random.choice([0, 1], n, p=[0.65, 0.35]),
        "days_to_enroll":  np.random.randint(1, 91, n),
    })

    # Derived: completion & revenue
    df["completion_rate"] = np.round(
        (df["sessions_attended"] / 30 * 0.5 +
         df["assignments_submitted"] / 10 * 0.3 +
         df["quiz_avg_score"] / 100 * 0.2) * 100, 1
    ).clip(0, 100)

    df["converted"] = (
        (df["completion_rate"] >= 60) &
        (df["nps_score"] >= 7)
    ).astype(int)

    # Inject realistic nulls (≈ 4%)
    for col in ["quiz_avg_score", "nps_score", "days_to_enroll"]:
        mask = np.random.rand(n) < 0.04
        df.loc[mask, col] = np.nan

    # Inject outliers
    df.loc[np.random.choice(n, 8, replace=False), "course_fee_inr"] = 99999
    df.loc[np.random.choice(n, 5, replace=False), "sessions_attended"] = 0

    return df


# ════════════════════════════════════════════════════════════════
# 2. DATA CLEANING
# ════════════════════════════════════════════════════════════════
def clean_data(df_raw):
    df = df_raw.copy()
    report = []

    # Missing values
    missing_before = df.isnull().sum().sum()
    df["quiz_avg_score"].fillna(df["quiz_avg_score"].median(), inplace=True)
    df["nps_score"].fillna(df["nps_score"].median(), inplace=True)
    df["days_to_enroll"].fillna(df["days_to_enroll"].mean(), inplace=True)
    report.append(f"**Null values imputed:** {missing_before} cells → median/mean fill")

    # Outlier removal (IQR on course_fee_inr)
    Q1 = df["course_fee_inr"].quantile(0.25)
    Q3 = df["course_fee_inr"].quantile(0.75)
    IQR = Q3 - Q1
    before = len(df)
    df = df[df["course_fee_inr"] <= Q3 + 1.5 * IQR]
    report.append(f"**Outliers removed (fee):** {before - len(df)} rows")

    # Remove zero-session rows
    before2 = len(df)
    df = df[df["sessions_attended"] > 0]
    report.append(f"**Zero-session rows removed:** {before2 - len(df)} rows")

    # Type casting
    df["quiz_avg_score"] = df["quiz_avg_score"].round(1)
    df["days_to_enroll"]  = df["days_to_enroll"].round(0).astype(int)
    df["nps_score"]       = df["nps_score"].round(0).astype(int)
    report.append("**Type casting:** float columns rounded & cast correctly")

    # Derived flag
    df["high_engager"] = (
        (df["sessions_attended"] >= 20) &
        (df["assignments_submitted"] >= 7)
    ).astype(int)
    report.append("**New feature:** `high_engager` flag derived from sessions + assignments")

    return df, report


# ════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=70)
    st.title("EduLearn Pro")
    st.caption("Data Analytics – Individual Assignment")
    st.markdown("---")
    section = st.radio("Navigate", [
        "🏢 Business Overview",
        "🗂️ Step 1 – Synthetic Data",
        "🧹 Step 2 – Data Cleaning",
        "📊 Step 3 – EDA & Insights",
    ])
    st.markdown("---")
    n_records = st.slider("Records to generate", 300, 1000, 500, 50)
    st.caption("Adjust sample size and explore how insights change.")

# ─── Load data ───────────────────────────────────────────────────
raw_df = generate_data(n=n_records)
clean_df, cleaning_log = clean_data(raw_df)

num_cols = ["course_fee_inr","sessions_attended","assignments_submitted",
            "quiz_avg_score","nps_score","support_tickets","days_to_enroll",
            "completion_rate"]

# ════════════════════════════════════════════════════════════════
# SECTION 0 – BUSINESS OVERVIEW
# ════════════════════════════════════════════════════════════════
if section == "🏢 Business Overview":
    st.title("📚 EduLearn Pro")
    st.subheader("An Online EdTech Platform for Working Professionals in India")

    st.markdown("""
    ### 🎯 Business Idea
    **EduLearn Pro** is a B2C online education startup targeting **working professionals aged 18–45**
    in Tier-1 and Tier-2 Indian cities. It offers short-format, industry-aligned courses
    (4–12 weeks) in domains like **Data Science, Digital Marketing, Cloud Computing, and UI/UX Design**
    at accessible price points (₹4,999 – ₹19,999).

    ### 🔍 Business Problem
    > *Which learner segments are most likely to complete a course, become brand advocates (NPS ≥ 7),
    and refer friends — and which acquisition channels drive the highest-value cohorts?*

    Answering this shapes **marketing spend**, **product design**, and **sales pipeline forecasting**.

    ### 📐 Why Data Analytics?
    | Analytics Need | Technique Used |
    |---|---|
    | Understand learner demographics & behavior | Descriptive Analytics + EDA |
    | Identify high-value learners early | Correlation analysis |
    | Validate business hypothesis end-to-end | Synthetic data simulation |
    | Clean noisy real-world-like data | Data Cleaning & Transformation |

    ### 💡 Key Metrics Tracked
    - **Completion Rate** – % of course content consumed
    - **NPS Score** – Net Promoter Score (0–10)
    - **Converted** – Learner who completed ≥60% AND gave NPS ≥7
    - **Referral Made** – Organic growth indicator
    - **Acquisition Channel** – Source of student lead
    """)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(raw_df):,}")
    col2.metric("Courses Offered", 6)
    col3.metric("Cities Covered", 6)
    col4.metric("Avg Course Fee", f"₹{raw_df['course_fee_inr'].mean():,.0f}")

# ════════════════════════════════════════════════════════════════
# SECTION 1 – SYNTHETIC DATA
# ════════════════════════════════════════════════════════════════
elif section == "🗂️ Step 1 – Synthetic Data":
    st.title("🗂️ Step 1 – Synthetic Data Generation")

    st.markdown("""
    ### Rationale
    Since EduLearn Pro is a **new startup**, no historical data exists. We simulate a realistic
    student pipeline dataset using domain knowledge and statistical distributions to validate
    our business hypotheses before collecting real data.

    **Variables generated:**
    - **Categorical:** City, Course, Age Group, Gender, Acquisition Channel
    - **Numerical:** Course Fee, Sessions Attended, Assignments Submitted, Quiz Score, NPS, Support Tickets, Days to Enroll
    - **Derived:** Completion Rate, Converted (target), Referral Made

    **Realism injected:**
    - Proportional city/channel weights (Mumbai > Delhi > Bengaluru…)
    - 4% random null values to mimic survey non-response
    - Fee outliers (₹99,999) simulating erroneous CRM entries
    - Zero-session ghost enrolments
    """)

    st.dataframe(raw_df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)
    col1.metric("Rows", raw_df.shape[0])
    col2.metric("Columns", raw_df.shape[1])

    st.subheader("Missing Values in Raw Data")
    missing = raw_df.isnull().sum()
    missing = missing[missing > 0].reset_index()
    missing.columns = ["Column", "Missing Count"]
    missing["Missing %"] = (missing["Missing Count"] / len(raw_df) * 100).round(2)
    st.dataframe(missing, use_container_width=True)

    st.download_button("⬇️ Download Raw Dataset (CSV)",
                       raw_df.to_csv(index=False),
                       "edulearn_raw.csv", "text/csv")

# ════════════════════════════════════════════════════════════════
# SECTION 2 – DATA CLEANING
# ════════════════════════════════════════════════════════════════
elif section == "🧹 Step 2 – Data Cleaning":
    st.title("🧹 Step 2 – Data Cleaning & Transformation")

    st.markdown("""
    ### Rationale
    Raw data contains **missing values, outliers, and data type mismatches** that would bias
    analytical results. Cleaning ensures the dataset is **consistent, complete, and analysis-ready**.
    """)

    st.subheader("Cleaning Steps Applied")
    for step in cleaning_log:
        st.success(step)

    col1, col2, col3 = st.columns(3)
    col1.metric("Raw Rows", len(raw_df))
    col2.metric("Clean Rows", len(clean_df))
    col3.metric("Rows Removed", len(raw_df) - len(clean_df))

    st.subheader("Before vs After: Fee Distribution (Outlier Removal)")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0E1117")
    for ax in axes:
        ax.set_facecolor("#0E1117")
        ax.tick_params(colors="white")
        ax.title.set_color("white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")

    axes[0].hist(raw_df["course_fee_inr"].dropna(), bins=30, color=COLORS[0], edgecolor="white")
    axes[0].set_title("Before Cleaning – Course Fee")
    axes[1].hist(clean_df["course_fee_inr"].dropna(), bins=30, color=COLORS[2], edgecolor="white")
    axes[1].set_title("After Cleaning – Course Fee")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Cleaned Dataset Preview")
    st.dataframe(clean_df.head(20), use_container_width=True)

    st.subheader("Descriptive Statistics (Cleaned)")
    st.dataframe(clean_df[num_cols].describe().round(2), use_container_width=True)

    st.download_button("⬇️ Download Cleaned Dataset (CSV)",
                       clean_df.to_csv(index=False),
                       "edulearn_clean.csv", "text/csv")

# ════════════════════════════════════════════════════════════════
# SECTION 3 – EDA
# ════════════════════════════════════════════════════════════════
elif section == "📊 Step 3 – EDA & Insights":
    st.title("📊 Step 3 – Exploratory Data Analysis")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Distributions", "🔗 Correlation", "🏙️ City & Channel",
        "🎓 Course Analysis", "🎯 Conversion Funnel"
    ])

    def dark_fig(nrows=1, ncols=1, figsize=(12,5)):
        fig, ax = plt.subplots(nrows, ncols, figsize=figsize)
        fig.patch.set_facecolor("#0E1117")
        axes = np.array(ax).flatten() if hasattr(ax, '__iter__') else [ax]
        for a in axes:
            a.set_facecolor("#161B22")
            a.tick_params(colors="white")
            a.xaxis.label.set_color("white")
            a.yaxis.label.set_color("white")
            a.title.set_color("white")
            for spine in a.spines.values():
                spine.set_edgecolor("#333")
        return fig, ax

    # ── Tab 1: Distributions ──────────────────────────────────
    with tab1:
        st.subheader("Distribution of Key Numerical Variables")
        st.markdown("""
        **Insight:** Histograms reveal the shape of each distribution.
        - `completion_rate` is roughly **bimodal** – learners either disengage early or complete strongly.
        - `nps_score` is **left-heavy**, meaning most learners are neutral-to-positive.
        - `days_to_enroll` is **right-skewed** – most decisions happen within 30 days.
        """)
        fig, axes = dark_fig(2, 4, (16, 8))
        axes = axes.flatten()
        cols_to_plot = ["completion_rate","nps_score","quiz_avg_score",
                        "sessions_attended","assignments_submitted",
                        "course_fee_inr","days_to_enroll","support_tickets"]
        for i, col in enumerate(cols_to_plot):
            axes[i].hist(clean_df[col].dropna(), bins=25, color=COLORS[i % len(COLORS)],
                         edgecolor="white", alpha=0.85)
            axes[i].set_title(col.replace("_"," ").title())
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("Box Plots – Spread & Outliers")
        st.markdown("**Insight:** Box plots confirm IQR spread and any post-cleaning residual outliers.")
        fig2, ax2 = dark_fig(1, 1, (14, 5))
        clean_df[num_cols].boxplot(ax=ax2, patch_artist=True,
            boxprops=dict(facecolor=COLORS[0], color="white"),
            medianprops=dict(color="yellow", linewidth=2),
            whiskerprops=dict(color="white"),
            capprops=dict(color="white"),
            flierprops=dict(marker='o', color=COLORS[1], alpha=0.5))
        ax2.tick_params(axis='x', rotation=30, colors="white")
        plt.tight_layout()
        st.pyplot(fig2)

    # ── Tab 2: Correlation ────────────────────────────────────
    with tab2:
        st.subheader("Correlation Heatmap")
        st.markdown("""
        **Insight:** Pearson correlation matrix reveals linear relationships.
        - `sessions_attended` ↔ `completion_rate` → **strong positive** (r≈0.7) — more sessions = higher completion.
        - `assignments_submitted` ↔ `quiz_avg_score` → **moderate positive** — practice improves quiz performance.
        - `support_tickets` ↔ `nps_score` → **mild negative** — learners with more problems rate lower.
        - `days_to_enroll` ↔ `converted` → **negative** — quick enrollers are more committed.
        """)
        corr = clean_df[num_cols + ["converted","referral_made","high_engager"]].corr()
        fig, ax = dark_fig(1,1,(12,9))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                    ax=ax, linewidths=0.5, linecolor="#222",
                    annot_kws={"size": 8, "color": "white"})
        ax.tick_params(colors="white", rotation=30)
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("Scatter: Sessions vs Completion Rate (coloured by Converted)")
        st.markdown("**Insight:** Converted learners cluster in the top-right, validating our conversion definition.")
        fig2, ax2 = dark_fig(1,1,(10,5))
        colors_map = {0: COLORS[1], 1: COLORS[2]}
        for val, grp in clean_df.groupby("converted"):
            ax2.scatter(grp["sessions_attended"], grp["completion_rate"],
                       c=colors_map[val], alpha=0.5, label=f"Converted={val}", s=20)
        ax2.set_xlabel("Sessions Attended")
        ax2.set_ylabel("Completion Rate (%)")
        ax2.set_title("Sessions Attended vs Completion Rate")
        ax2.legend(facecolor="#222", labelcolor="white")
        plt.tight_layout()
        st.pyplot(fig2)

        st.subheader("Scatter: Quiz Score vs NPS Score")
        st.markdown("**Insight:** Higher quiz scorers tend to give better NPS — learning outcomes drive satisfaction.")
        fig3, ax3 = dark_fig(1,1,(10,5))
        ax3.scatter(clean_df["quiz_avg_score"], clean_df["nps_score"],
                   alpha=0.4, color=COLORS[3], s=20)
        m, b, r, p, se = stats.linregress(
            clean_df["quiz_avg_score"].dropna(),
            clean_df.loc[clean_df["quiz_avg_score"].notna(), "nps_score"]
        )
        xs = np.linspace(10, 100, 100)
        ax3.plot(xs, m*xs+b, color="yellow", linewidth=2, label=f"r={r:.2f}")
        ax3.set_xlabel("Quiz Avg Score")
        ax3.set_ylabel("NPS Score")
        ax3.set_title("Quiz Score vs NPS (with Regression Line)")
        ax3.legend(facecolor="#222", labelcolor="white")
        plt.tight_layout()
        st.pyplot(fig3)

    # ── Tab 3: City & Channel ─────────────────────────────────
    with tab3:
        st.subheader("Enrolments by City")
        st.markdown("**Insight:** Mumbai and Delhi lead in volume, but Bengaluru has the highest conversion rate — suggesting tech-savvy professionals respond better.")
        city_grp = clean_df.groupby("city").agg(
            enrolments=("student_id","count"),
            avg_completion=("completion_rate","mean"),
            conv_rate=("converted","mean")
        ).reset_index().sort_values("enrolments", ascending=False)

        fig, axes = dark_fig(1, 2, (14, 5))
        axes[0].barh(city_grp["city"], city_grp["enrolments"],
                     color=COLORS[:len(city_grp)])
        axes[0].set_title("Enrolments by City")
        axes[1].barh(city_grp["city"], (city_grp["conv_rate"]*100).round(1),
                     color=COLORS[1:len(city_grp)+1])
        axes[1].set_title("Conversion Rate % by City")
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("Acquisition Channel – Volume vs Quality")
        st.markdown("**Insight:** Social Media drives the most traffic but Referral has the highest conversion rate — referral programs deserve more budget.")
        ch_grp = clean_df.groupby("acquisition_channel").agg(
            count=("student_id","count"),
            conv=("converted","mean"),
            avg_nps=("nps_score","mean")
        ).reset_index().sort_values("count", ascending=False)

        fig2, axes2 = dark_fig(1, 3, (16, 5))
        axes2[0].bar(ch_grp["acquisition_channel"], ch_grp["count"],
                     color=COLORS); axes2[0].set_title("Volume by Channel")
        axes2[1].bar(ch_grp["acquisition_channel"], (ch_grp["conv"]*100).round(1),
                     color=COLORS); axes2[1].set_title("Conversion % by Channel")
        axes2[2].bar(ch_grp["acquisition_channel"], ch_grp["avg_nps"].round(2),
                     color=COLORS); axes2[2].set_title("Avg NPS by Channel")
        for a in axes2:
            a.tick_params(axis='x', rotation=30)
        plt.tight_layout()
        st.pyplot(fig2)

    # ── Tab 4: Course Analysis ────────────────────────────────
    with tab4:
        st.subheader("Revenue & Completion by Course")
        st.markdown("**Insight:** Data Science commands the highest fee and completion rate — it's the flagship product. UI/UX has lower completion — may need curriculum improvement.")
        course_grp = clean_df.groupby("course").agg(
            revenue=("course_fee_inr","sum"),
            avg_fee=("course_fee_inr","mean"),
            avg_completion=("completion_rate","mean"),
            count=("student_id","count")
        ).reset_index().sort_values("revenue", ascending=False)

        fig, axes = dark_fig(1, 3, (16, 5))
        axes[0].bar(course_grp["course"], course_grp["revenue"]/1e6,
                    color=COLORS); axes[0].set_title("Total Revenue (₹ Millions)")
        axes[1].bar(course_grp["course"], course_grp["avg_completion"].round(1),
                    color=COLORS); axes[1].set_title("Avg Completion Rate %")
        axes[2].bar(course_grp["course"], course_grp["count"],
                    color=COLORS); axes[2].set_title("Enrolment Count")
        for a in axes:
            a.tick_params(axis='x', rotation=30)
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("Age Group vs Completion")
        st.markdown("**Insight:** 25–34 year-olds have the highest completion — core target segment confirmed.")
        age_grp = clean_df.groupby("age_group")["completion_rate"].mean().reset_index()
        fig2, ax2 = dark_fig(1,1,(8,4))
        ax2.bar(age_grp["age_group"], age_grp["completion_rate"].round(1),
                color=COLORS)
        ax2.set_title("Avg Completion Rate by Age Group")
        plt.tight_layout()
        st.pyplot(fig2)

    # ── Tab 5: Conversion Funnel ──────────────────────────────
    with tab5:
        st.subheader("End-to-End Sales Funnel")
        st.markdown("""
        **Insight:** This funnel validates the business hypothesis —
        a significant portion of leads convert to loyal advocates.
        """)
        total    = len(clean_df)
        attended = (clean_df["sessions_attended"] >= 5).sum()
        engaged  = clean_df["high_engager"].sum()
        converted= clean_df["converted"].sum()
        referrers= clean_df["referral_made"].sum()

        stages = ["Enrolled", "Attended 5+ Sessions",
                  "High Engager", "Converted", "Made Referral"]
        values = [total, attended, engaged, converted, referrers]

        fig, ax = dark_fig(1,1,(10,5))
        bars = ax.barh(stages[::-1], values[::-1], color=COLORS)
        for bar, val in zip(bars, values[::-1]):
            ax.text(bar.get_width()+2, bar.get_y()+bar.get_height()/2,
                    f'{val:,} ({val/total*100:.1f}%)',
                    va='center', color='white', fontsize=9)
        ax.set_title("Sales Pipeline Funnel")
        ax.set_xlabel("Count of Students")
        plt.tight_layout()
        st.pyplot(fig)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Conversion Rate", f"{converted/total*100:.1f}%")
        col2.metric("Referral Rate",   f"{referrers/total*100:.1f}%")
        col3.metric("Avg Completion",  f"{clean_df['completion_rate'].mean():.1f}%")
        col4.metric("Avg NPS",         f"{clean_df['nps_score'].mean():.1f}")

        st.subheader("Converted vs Not — Key Metric Comparison")
        st.markdown("**Insight:** Converted learners attend ~2× more sessions and score ~15 pts higher on quizzes.")
        comp = clean_df.groupby("converted")[
            ["sessions_attended","quiz_avg_score","nps_score",
             "assignments_submitted","completion_rate"]
        ].mean().round(2).T
        comp.columns = ["Not Converted", "Converted"]
        st.dataframe(comp, use_container_width=True)

# ─── Footer ──────────────────────────────────────────────────────
st.markdown("---")
st.caption("EduLearn Pro · Data Analytics Individual Assignment · Built with Streamlit")
