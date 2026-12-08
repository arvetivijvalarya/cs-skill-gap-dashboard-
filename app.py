import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="CS Curriculum vs. Industry Skill Gap",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------
# BUILT-IN REALISTIC DATASETS (REPLACEABLE VIA CSV UPLOAD)
# ---------------------------------------------------------
@st.cache_data
def load_default_data():
    skills_catalog = [
        # (Skill, Domain)
        ("Python", "Languages"),
        ("Java", "Languages"),
        ("C / C++", "Languages"),
        ("JavaScript / TypeScript", "Languages"),
        ("SQL", "Databases"),
        ("PostgreSQL / MySQL", "Databases"),
        ("MongoDB", "Databases"),
        ("Data Structures & Algorithms", "Core CS"),
        ("Operating Systems", "Core CS"),
        ("Computer Networks", "Core CS"),
        ("DBMS Theory", "Core CS"),
        ("React / Next.js", "Web & Frameworks"),
        ("Node.js / Express", "Web & Frameworks"),
        ("FastAPI / Django", "Web & Frameworks"),
        ("REST APIs", "Web & Frameworks"),
        ("Git & GitHub", "Cloud & DevOps"),
        ("Docker", "Cloud & DevOps"),
        ("AWS / Azure", "Cloud & DevOps"),
        ("CI/CD Pipelines", "Cloud & DevOps"),
        ("Linux Administration", "Cloud & DevOps"),
        ("Machine Learning", "AI & Data"),
        ("Pandas / NumPy", "AI & Data"),
        ("Deep Learning / PyTorch", "AI & Data"),
        ("Power BI / Tableau", "AI & Data"),
    ]

    # Simulated industry demand (%) across target roles
    demand_rows = [
        # Skill, Domain, SDE / Backend, Full-Stack Web, Data Analyst, AI / ML Engineer, Cloud / DevOps
        ("Python", "Languages", 72, 48, 88, 96, 82),
        ("Java", "Languages", 78, 35, 18, 22, 30),
        ("C / C++", "Languages", 42, 10, 8, 28, 18),
        ("JavaScript / TypeScript", "Languages", 45, 95, 20, 15, 25),
        ("SQL", "Databases", 82, 74, 95, 76, 65),
        ("PostgreSQL / MySQL", "Databases", 75, 70, 68, 45, 55),
        ("MongoDB", "Databases", 40, 65, 22, 20, 28),
        ("Data Structures & Algorithms", "Core CS", 92, 68, 35, 62, 40),
        ("Operating Systems", "Core CS", 58, 25, 12, 24, 78),
        ("Computer Networks", "Core CS", 55, 42, 10, 15, 85),
        ("DBMS Theory", "Core CS", 64, 48, 52, 32, 38),
        ("React / Next.js", "Web & Frameworks", 25, 92, 12, 18, 12),
        ("Node.js / Express", "Web & Frameworks", 52, 82, 8, 10, 22),
        ("FastAPI / Django", "Web & Frameworks", 56, 48, 28, 64, 34),
        ("REST APIs", "Web & Frameworks", 86, 90, 42, 58, 68),
        ("Git & GitHub", "Cloud & DevOps", 90, 92, 72, 85, 94),
        ("Docker", "Cloud & DevOps", 68, 60, 25, 66, 95),
        ("AWS / Azure", "Cloud & DevOps", 65, 55, 44, 62, 96),
        ("CI/CD Pipelines", "Cloud & DevOps", 58, 52, 18, 45, 92),
        ("Linux Administration", "Cloud & DevOps", 54, 38, 22, 48, 90),
        ("Machine Learning", "AI & Data", 18, 12, 55, 94, 15),
        ("Pandas / NumPy", "AI & Data", 20, 10, 86, 92, 18),
        ("Deep Learning / PyTorch", "AI & Data", 10, 8, 18, 84, 12),
        ("Power BI / Tableau", "AI & Data", 12, 8, 84, 28, 10),
    ]
    df_demand = pd.DataFrame(
        demand_rows,
        columns=[
            "Skill",
            "Domain",
            "SDE / Backend",
            "Full-Stack Web",
            "Data Analyst",
            "AI / ML Engineer",
            "Cloud / DevOps",
        ],
    )

    # Simulated B.Tech CS Syllabus coverage (raw credit-weighted exposure score 0-100)
    # Distinguishes mandatory Core courses vs. optional Electives
    syllabus_rows = [
        ("Python", "Core", 65, 85),
        ("Java", "Core", 80, 90),
        ("C / C++", "Core", 92, 95),
        ("JavaScript / TypeScript", "Elective", 15, 55),
        ("SQL", "Core", 60, 75),
        ("PostgreSQL / MySQL", "Core", 45, 60),
        ("MongoDB", "Elective", 10, 48),
        ("Data Structures & Algorithms", "Core", 95, 98),
        ("Operating Systems", "Core", 88, 90),
        ("Computer Networks", "Core", 85, 88),
        ("DBMS Theory", "Core", 90, 92),
        ("React / Next.js", "Elective", 8, 45),
        ("Node.js / Express", "Elective", 10, 45),
        ("FastAPI / Django", "Elective", 12, 42),
        ("REST APIs", "Elective", 18, 52),
        ("Git & GitHub", "Core", 25, 40),
        ("Docker", "Elective", 5, 35),
        ("AWS / Azure", "Elective", 8, 46),
        ("CI/CD Pipelines", "Elective", 4, 28),
        ("Linux Administration", "Core", 38, 52),
        ("Machine Learning", "Elective", 20, 72),
        ("Pandas / NumPy", "Core", 32, 68),
        ("Deep Learning / PyTorch", "Elective", 10, 58),
        ("Power BI / Tableau", "Elective", 12, 48),
    ]
    df_syllabus = pd.DataFrame(
        syllabus_rows,
        columns=["Skill", "Course_Type", "Core_Coverage", "All_Coverage"],
    )

    # Course text records for TF-IDF Cosine Similarity
    courses_text = [
        ("Sem 1-2", "Core", "Programming in C C++ problem solving arrays pointers structures file handling"),
        ("Sem 3", "Core", "Data Structures Algorithms Java object oriented programming stacks queues trees graphs sorting"),
        ("Sem 4", "Core", "Operating Systems processes threads scheduling deadlocks memory management Linux shell"),
        ("Sem 4", "Core", "Database Management Systems DBMS relational algebra normalization SQL queries transactions"),
        ("Sem 5", "Core", "Computer Networks TCP IP routing switching HTTP DNS socket programming"),
        ("Sem 5", "Core", "Data Analytics Visualization Python Pandas NumPy statistical hypothesis testing"),
        ("Sem 6", "Elective", "Full Stack Web Development HTML CSS JavaScript React Node Express REST APIs MongoDB"),
        ("Sem 6", "Elective", "Machine Learning supervised unsupervised regression classification clustering scikit-learn"),
        ("Sem 7", "Elective", "Cloud Computing DevOps virtualization AWS Azure Docker containers CI CD"),
        ("Sem 7", "Elective", "Deep Learning neural networks PyTorch computer vision NLP"),
    ]
    df_courses = pd.DataFrame(courses_text, columns=["Semester", "Type", "Syllabus_Text"])

    role_profiles = {
        "SDE / Backend": "Java Python C++ Data Structures Algorithms SQL PostgreSQL REST APIs Git Docker AWS Operating Systems Computer Networks",
        "Full-Stack Web": "JavaScript TypeScript React Next.js Node.js Express REST APIs SQL PostgreSQL MongoDB Git Docker AWS HTML CSS",
        "Data Analyst": "Python SQL Pandas NumPy Power BI Tableau statistical analysis data visualization PostgreSQL Excel",
        "AI / ML Engineer": "Python Machine Learning Deep Learning PyTorch Pandas NumPy SQL FastAPI Docker AWS Git linear algebra",
        "Cloud / DevOps": "Linux Administration Docker AWS Azure CI CD Pipelines Git Computer Networks Operating Systems Python Bash",
    }

    return df_demand, df_syllabus, df_courses, role_profiles


df_demand_default, df_syllabus_default, df_courses, role_profiles = load_default_data()

# ---------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------
st.sidebar.header("⚙️ Dashboard Filters")

roles = [
    "All Tech Roles (Average)",
    "SDE / Backend",
    "Full-Stack Web",
    "Data Analyst",
    "AI / ML Engineer",
    "Cloud / DevOps",
]
selected_role = st.sidebar.selectbox("Target Industry Role", roles, index=0)

curriculum_scope = st.sidebar.radio(
    "Curriculum Scope",
    options=["All Courses (Core + Electives)", "Mandatory Core Only"],
    index=0,
    help="Compare industry demand against mandatory core subjects only vs. full degree including electives.",
)

top_n = st.sidebar.slider("Top N Skills in Dumbbell Chart", min_value=8, max_value=24, value=15)
n_clusters = st.sidebar.slider("K-Means Skill Clusters", min_value=2, max_value=5, value=3)

st.sidebar.divider()
st.sidebar.subheader("📂 Custom Data Upload (Optional)")
uploaded_demand = st.sidebar.file_uploader("Upload Industry Demand CSV", type=["csv"])
uploaded_syllabus = st.sidebar.file_uploader("Upload Syllabus Coverage CSV", type=["csv"])

df_demand = pd.read_csv(uploaded_demand) if uploaded_demand else df_demand_default.copy()
df_syllabus = pd.read_csv(uploaded_syllabus) if uploaded_syllabus else df_syllabus_default.copy()

# ---------------------------------------------------------
# ANALYTICS ENGINE
# ---------------------------------------------------------
role_cols = ["SDE / Backend", "Full-Stack Web", "Data Analyst", "AI / ML Engineer", "Cloud / DevOps"]
df_demand["All Tech Roles (Average)"] = df_demand[role_cols].mean(axis=1).round(1)

df = pd.merge(df_demand, df_syllabus, on="Skill")

# 1. Normalized Demand-Supply Gap Scoring
scaler = MinMaxScaler(feature_range=(0, 100))
raw_supply_col = (
    "All_Coverage" if curriculum_scope == "All Courses (Core + Electives)" else "Core_Coverage"
)
df["Demand_Pct"] = df[selected_role]
df["Supply_Pct"] = scaler.fit_transform(df[[raw_supply_col]]).round(1)
df["Gap_Score"] = (df["Demand_Pct"] - df["Supply_Pct"]).round(1)

med_demand = df["Demand_Pct"].median()
med_supply = df["Supply_Pct"].median()


def classify_quadrant(row):
    if row["Demand_Pct"] >= med_demand and row["Supply_Pct"] < med_supply:
        return "Critical Gap (High Demand, Low Coverage)"
    elif row["Demand_Pct"] >= med_demand and row["Supply_Pct"] >= med_supply:
        return "Well-Aligned (High Demand, High Coverage)"
    elif row["Demand_Pct"] < med_demand and row["Supply_Pct"] >= med_supply:
        return "Over-Emphasized / Legacy"
    else:
        return "Niche / Low Priority"


df["Quadrant"] = df.apply(classify_quadrant, axis=1)

# 2. K-Means Skill Clustering
features_for_cluster = df[["Demand_Pct", "Supply_Pct", "Gap_Score"]]
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
df["Cluster_ID"] = kmeans.fit_predict(features_for_cluster)
cluster_means = df.groupby("Cluster_ID")["Gap_Score"].mean().sort_values(ascending=False)
cluster_labels = {
    cid: f"Cluster {rank + 1} (Avg Gap: {mean_gap:+.1f}%)"
    for rank, (cid, mean_gap) in enumerate(cluster_means.items())
}
df["Skill_Cluster"] = df["Cluster_ID"].map(cluster_labels)

# 3. TF-IDF & Cosine Similarity (Role vs. Curriculum Text Alignment)
filtered_courses = (
    df_courses
    if curriculum_scope == "All Courses (Core + Electives)"
    else df_courses[df_courses["Type"] == "Core"]
)
curriculum_corpus = " ".join(filtered_courses["Syllabus_Text"].tolist())

tfidf = TfidfVectorizer(stop_words="english")
corpus_docs = [curriculum_corpus] + list(role_profiles.values())
tfidf_matrix = tfidf.fit_transform(corpus_docs)
similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

df_similarity = pd.DataFrame(
    {
        "Role": list(role_profiles.keys()),
        "TFIDF_Readiness_Score": (similarities * 100).round(1),
    }
).sort_values("TFIDF_Readiness_Score", ascending=False)

# ---------------------------------------------------------
# HEADER & KPI METRICS
# ---------------------------------------------------------
st.title("📊 Industry-Demanded Skills vs. Current CS Curriculum")
st.caption(
    f"Active View: **{selected_role}** | Scope: **{curriculum_scope}** | "
    "Analytics: **TF-IDF Cosine Similarity, Min-Max Normalized Gap Scoring & K-Means Clustering**"
)

critical_gaps = df[df["Quadrant"] == "Critical Gap (High Demand, Low Coverage)"]
avg_gap = df["Gap_Score"].mean()
top_missing_skill = df.sort_values("Gap_Score", ascending=False).iloc[0]
active_readiness = (
    df_similarity["TFIDF_Readiness_Score"].mean()
    if selected_role == "All Tech Roles (Average)"
    else df_similarity.loc[df_similarity["Role"] == selected_role, "TFIDF_Readiness_Score"].values[0]
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("TF-IDF Curriculum Alignment", f"{active_readiness:.1f}%")
k2.metric("Critical Skill Gaps", f"{len(critical_gaps)} / {len(df)} skills")
k3.metric("Mean Demand–Supply Gap", f"{avg_gap:+.1f}%")
k4.metric(
    "Largest Single Gap",
    top_missing_skill["Skill"],
    f"{top_missing_skill['Gap_Score']:+.1f}% gap",
    delta_color="inverse",
)

st.divider()

# ---------------------------------------------------------
# VISUALIZATION 1: QUADRANT SCATTER PLOT
# ---------------------------------------------------------
st.subheader("1. Demand vs. Curriculum Coverage Quadrant")
st.markdown(
    "Splits skills along median thresholds to isolate **Critical Gaps** (top-left) from "
    "**Well-Aligned** strengths (top-right) and **Over-Emphasized** topics (bottom-right)."
)

color_map = {
    "Critical Gap (High Demand, Low Coverage)": "#EF553B",
    "Well-Aligned (High Demand, High Coverage)": "#00CC96",
    "Over-Emphasized / Legacy": "#636EFA",
    "Niche / Low Priority": "#AB63FA",
}

fig_quad = px.scatter(
    df,
    x="Supply_Pct",
    y="Demand_Pct",
    color="Quadrant",
    size="Demand_Pct",
    hover_name="Skill",
    hover_data={
        "Domain": True,
        "Course_Type": True,
        "Gap_Score": True,
        "Skill_Cluster": True,
    },
    text="Skill",
    color_discrete_map=color_map,
    labels={
        "Supply_Pct": "Normalized Curriculum Coverage (%)",
        "Demand_Pct": f"Industry Demand for {selected_role} (%)",
    },
    height=540,
)
fig_quad.update_traces(textposition="top center", textfont=dict(size=10))
fig_quad.add_vline(x=med_supply, line_dash="dash", line_color="gray", annotation_text="Median Supply")
fig_quad.add_hline(y=med_demand, line_dash="dash", line_color="gray", annotation_text="Median Demand")
fig_quad.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
st.plotly_chart(fig_quad, use_container_width=True)

# ---------------------------------------------------------
# VISUALIZATION 2 & 3 SIDE BY SIDE
# ---------------------------------------------------------
col_left, col_right = st.columns([1.15, 1])

with col_left:
    st.subheader(f"2. Top {top_n} Skill Gaps (Dumbbell Chart)")
    st.markdown("Line length shows the exact gap between **Industry Demand** and **Syllabus Supply**.")

    df_top = df.reindex(df["Gap_Score"].abs().sort_values(ascending=False).index).head(top_n)
    df_top = df_top.sort_values("Gap_Score", ascending=True)

    fig_dumbbell = go.Figure()

    for _, row in df_top.iterrows():
        line_color = "#EF553B" if row["Gap_Score"] > 0 else "#00CC96"
        fig_dumbbell.add_trace(
            go.Scatter(
                x=[row["Supply_Pct"], row["Demand_Pct"]],
                y=[row["Skill"], row["Skill"]],
                mode="lines",
                line=dict(color=line_color, width=3),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig_dumbbell.add_trace(
        go.Scatter(
            x=df_top["Supply_Pct"],
            y=df_top["Skill"],
            mode="markers",
            name="Curriculum Coverage (%)",
            marker=dict(color="#636EFA", size=11),
        )
    )
    fig_dumbbell.add_trace(
        go.Scatter(
            x=df_top["Demand_Pct"],
            y=df_top["Skill"],
            mode="markers",
            name="Industry Demand (%)",
            marker=dict(color="#EF553B", size=11),
        )
    )

    fig_dumbbell.update_layout(
        xaxis_title="Percentage (%)",
        yaxis_title="",
        height=520,
        margin=dict(l=10, r=10, t=30, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_dumbbell, use_container_width=True)

with col_right:
    st.subheader("3. Role-by-Domain Gap Heatmap")
    st.markdown("Average **Gap Score (Demand − Supply)** across roles and skill domains.")

    heatmap_records = []
    for role in role_cols:
        temp = df[["Domain", "Supply_Pct"]].copy()
        temp["Gap"] = df[role] - temp["Supply_Pct"]
        domain_avg = temp.groupby("Domain")["Gap"].mean()
        for domain, val in domain_avg.items():
            heatmap_records.append({"Role": role, "Domain": domain, "Avg_Gap": round(val, 1)})

    df_hm = pd.DataFrame(heatmap_records).pivot(index="Role", columns="Domain", values="Avg_Gap")

    fig_heatmap = px.imshow(
        df_hm,
        text_auto=True,
        color_continuous_scale="RdYlGn_r",
        color_continuous_midpoint=0,
        aspect="auto",
        labels=dict(x="Skill Domain", y="Target Role", color="Avg Gap (%)"),
        height=520,
    )
    fig_heatmap.update_layout(margin=dict(l=10, r=10, t=30, b=30))
    st.plotly_chart(fig_heatmap, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# ANALYTICS BREAKDOWN: TF-IDF READINESS & K-MEANS CLUSTERS
# ---------------------------------------------------------
b1, b2 = st.columns([1, 1.4])

with b1:
    st.subheader("📐 TF-IDF Role Readiness Scores")
    st.dataframe(
        df_similarity.style.background_gradient(subset=["TFIDF_Readiness_Score"], cmap="Blues"),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("🔍 Live Syllabus / Resume Matcher")
    custom_text = st.text_area(
        "Paste any course syllabus module or project description to test role alignment:",
        value="Built REST APIs using FastAPI and PostgreSQL, containerized with Docker, and deployed via GitHub Actions on AWS.",
        height=100,
    )
    if custom_text.strip():
        custom_vecs = tfidf.transform([custom_text] + list(role_profiles.values()))
        custom_sims = (cosine_similarity(custom_vecs[0:1], custom_vecs[1:]).flatten() * 100).round(1)
        best_idx = int(np.argmax(custom_sims))
        st.success(
            f"Best Role Match: **{list(role_profiles.keys())[best_idx]}** ({custom_sims[best_idx]}% TF-IDF similarity)"
        )

with b2:
    st.subheader("🗂️ Complete Skill Gap & K-Means Cluster Table")
    display_cols = [
        "Skill",
        "Domain",
        "Course_Type",
        "Demand_Pct",
        "Supply_Pct",
        "Gap_Score",
        "Quadrant",
        "Skill_Cluster",
    ]
    st.dataframe(
        df[display_cols].sort_values("Gap_Score", ascending=False),
        use_container_width=True,
        height=390,
        hide_index=True,
    )
