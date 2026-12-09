
import re
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="CS Curriculum vs. Industry Skill Gap",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# 1. MOTION BACKGROUND & EDITORIAL DARK UI
# ---------------------------------------------------------
def inject_custom_styles(reduced_motion: bool = False) -> None:
    """Inject dark navy/black atmospheric motion background and high-contrast translucent cards."""
    animation_css = (
        """
        .bg-orb-1, .bg-orb-2, .bg-orb-3, .bg-mesh {
            animation: none !important;
            transition: none !important;
        }
        """
        if reduced_motion
        else """
        @keyframes driftPulseOne {
            0%   { transform: translate3d(0px, 0px, 0) scale(1); opacity: 0.55; }
            50%  { transform: translate3d(160px, -90px, 0) scale(1.22); opacity: 0.85; }
            100% { transform: translate3d(0px, 0px, 0) scale(1); opacity: 0.55; }
        }
        @keyframes driftPulseTwo {
            0%   { transform: translate3d(0px, 0px, 0) scale(1); opacity: 0.50; }
            50%  { transform: translate3d(-150px, 110px, 0) scale(1.20); opacity: 0.80; }
            100% { transform: translate3d(0px, 0px, 0) scale(1); opacity: 0.50; }
        }
        @keyframes driftPulseThree {
            0%   { transform: translate3d(0px, 0px, 0) scale(1); opacity: 0.45; }
            50%  { transform: translate3d(110px, -120px, 0) scale(1.18); opacity: 0.75; }
            100% { transform: translate3d(0px, 0px, 0) scale(1); opacity: 0.45; }
        }
        @keyframes meshFlow {
            0%   { background-position: 0% 50%; }
            50%  { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        .ambient-bg { animation: meshFlow 14s ease-in-out infinite; background-size: 160% 160%; }
        .bg-orb-1 { animation: driftPulseOne 9s ease-in-out infinite; }
        .bg-orb-2 { animation: driftPulseTwo 11s ease-in-out infinite; }
        .bg-orb-3 { animation: driftPulseThree 13s ease-in-out infinite; }
        """
    )

    st.markdown(
        f"""
        <style>
        /* Ensure Streamlit root is transparent so fixed ambient layer is visible */
        html, body, .stApp {{
            background: #0b0a18 !important;
        }}
        .stApp {{
            background: transparent !important;
        }}
        .ambient-bg {{
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            overflow: hidden;
            background:
                radial-gradient(circle at 12% 88%, rgba(251, 146, 60, 0.55), transparent 46%),
                radial-gradient(circle at 22% 72%, rgba(244, 63, 94, 0.52), transparent 48%),
                radial-gradient(circle at 52% 48%, rgba(99, 102, 241, 0.42), transparent 55%),
                radial-gradient(circle at 86% 68%, rgba(56, 189, 248, 0.48), transparent 46%),
                linear-gradient(180deg, #090814 0%, #16132b 45%, #121024 100%);
        }}
        .bg-orb-1, .bg-orb-2, .bg-orb-3 {{
            position: absolute;
            border-radius: 999px;
            filter: blur(90px);
            will-change: transform, opacity;
        }}
        .bg-orb-1 {{
            width: 520px; height: 520px; bottom: -110px; left: -90px;
            background: radial-gradient(circle, rgba(251, 146, 60, 0.65), rgba(236, 72, 153, 0.55));
        }}
        .bg-orb-2 {{
            width: 500px; height: 500px; top: 18%; right: -100px;
            background: radial-gradient(circle, rgba(56, 189, 248, 0.58), rgba(59, 130, 246, 0.45));
        }}
        .bg-orb-3 {{
            width: 460px; height: 460px; top: 28%; left: 32%;
            background: radial-gradient(circle, rgba(139, 92, 246, 0.50), rgba(79, 70, 229, 0.35));
        }}
        {animation_css}

        /* Keep sidebar permanently visible without needing to click the arrow */
        [data-testid="stSidebar"] {{
            min-width: 300px !important;
            max-width: 340px !important;
            transform: none !important;
        }}
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapseButton"] {{
            display: none !important;
        }}

        /* Keep main content cleanly above ambient layer */
        .main .block-container, section.main > div.block-container {{
            position: relative;
            z-index: 1;
            padding-top: 1.7rem;
            padding-bottom: 3rem;
        }}

        /* Translucent glass cards with crisp borders & high-contrast text */
        .hero-panel {{
            background: rgba(15, 22, 36, 0.36);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 16px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
        }}
        .hero-badge {{
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #7dd3fc;
            background: rgba(56, 189, 248, 0.16);
            border: 1px solid rgba(125, 211, 252, 0.35);
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }}
        .hero-title {{
            font-size: 1.85rem;
            font-weight: 750;
            line-height: 1.2;
            margin: 0 0 0.4rem 0;
            color: #ffffff;
            letter-spacing: -0.02em;
            text-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
        }}
        .hero-subtitle {{
            font-size: 0.95rem;
            color: #f1f5f9;
            margin: 0;
            line-height: 1.5;
        }}
        .provenance-banner {{
            background: rgba(15, 22, 36, 0.36);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-left: 4px solid #38bdf8;
            border-radius: 12px;
            padding: 0.75rem 1.1rem;
            margin-bottom: 1.15rem;
            font-size: 0.88rem;
            color: #f8fafc;
        }}
        .kpi-card {{
            background: rgba(15, 22, 36, 0.36);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #cbd5e1;
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: #ffffff;
            line-height: 1.15;
            margin-bottom: 0.2rem;
        }}
        .kpi-delta {{
            font-size: 0.8rem;
            color: #e2e8f0;
        }}
        .method-note {{
            background: rgba(15, 22, 36, 0.38);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-left: 3px solid #38bdf8;
            border-radius: 0 10px 10px 0;
            padding: 0.65rem 0.95rem;
            font-size: 0.85rem;
            color: #f1f5f9;
            margin: 0.35rem 0 0.85rem 0;
            line-height: 1.45;
        }}
        [data-testid="stExpander"] {{
            background: rgba(15, 22, 36, 0.34) !important;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.16) !important;
            border-radius: 14px !important;
        }}
        .cursor-glow {{
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            background: radial-gradient(
                380px circle at var(--mx, 50%) var(--my, 50%),
                rgba(56, 189, 248, 0.28),
                rgba(236, 72, 153, 0.14) 45%,
                transparent 75%
            );
            transition: opacity 0.2s ease;
        }}
        /* Translucent glassmorphism tables */
        .glass-table-wrap {{
            background: rgba(15, 22, 36, 0.42);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            overflow: auto;
            margin-bottom: 0.75rem;
        }}
        .glass-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
            color: #f8fafc;
        }}
        .glass-table th {{
            position: sticky;
            top: 0;
            background: rgba(15, 23, 42, 0.78);
            color: #93c5fd;
            text-align: left;
            padding: 0.58rem 0.75rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.25);
            font-weight: 600;
            white-space: nowrap;
        }}
        .glass-table td {{
            padding: 0.50rem 0.75rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
            color: #f1f5f9;
        }}
        .glass-table tr:hover td {{
            background: rgba(56, 189, 248, 0.10);
        }}
        </style>
        <div class="ambient-bg" aria-hidden="true">
            <div class="bg-orb-1"></div>
            <div class="bg-orb-2"></div>
            <div class="bg-orb-3"></div>
        </div>
        <div class="cursor-glow" aria-hidden="true"></div>
        """,
        unsafe_allow_html=True,
    )
    if not reduced_motion:
        components.html(
            """
            <script>
            (function() {
                const doc = window.parent.document;
                if (doc._cursorGlowAttached) return;
                doc._cursorGlowAttached = true;
                doc.addEventListener("mousemove", function(e) {
                    doc.documentElement.style.setProperty("--mx", e.clientX + "px");
                    doc.documentElement.style.setProperty("--my", e.clientY + "px");
                }, { passive: true });
            })();
            </script>
            """,
            height=0,
            width=0,
        )


def render_glass_table(df: pd.DataFrame, max_height_px: int = 240) -> None:
    """Render a translucent glassmorphism HTML table with crisp light text."""
    html_table = df.to_html(index=False, classes="glass-table", border=0, na_rep="—")
    st.markdown(
        f'<div class="glass-table-wrap" style="max-height:{max_height_px}px;">{html_table}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# 2. BUILT-IN MESSY SAMPLE DATASETS (100 ROWS EACH)
# ---------------------------------------------------------
@st.cache_data
def load_builtin_industry_demand() -> pd.DataFrame:
    """Illustrative messy Industry-Demanded Skills benchmark dataset (100 rows)."""
    rows = [
        # Languages (15)
        ("  Python  ", "Languages", "AI / ML Engineer", "96%", "Python 3.12, uv"),
        ("python", "languages", "AI / ML Engineer", "96%", "Python 3.12, uv"),
        ("pythn", "Languages", "Data Analyst", 8.8, "Pandas, Polars"),
        ("Java", "Languages", "SDE / Backend", "78%", "Java 21, Maven"),
        ("C / C++", "Languages", "SDE / Backend", 45, "GCC, CMake"),
        ("TypeScript / JS", "Languages", "Full-Stack Web", 95, "TypeScript, ESNext"),
        ("Go (Golang)", "Languages", "Cloud / DevOps", "72%", "Go 1.22, Gin"),
        ("Rust", "Languages", "SDE / Backend", 38, "Cargo, Tokio"),
        ("Bash / Shell Scripting", "Languages", "Cloud / DevOps", "86%", "Bash, Zsh"),
        ("R Programming", "Languages", "Data Analyst", 42, "Tidyverse, ggplot2"),
        ("Kotlin", "Languages", "SDE / Backend", "54%", "Kotlin, Coroutines"),
        ("Swift", "Languages", "Full-Stack Web", 36, "SwiftUI, Xcode"),
        ("C# / .NET", "Languages", "SDE / Backend", "66%", ".NET 8, ASP.NET"),
        ("Scala", "Languages", "Data Analyst", 39, "Scala, Spark"),
        ("SQL Scripting", "Languages", "Data Analyst", "89%", "PL/SQL, T-SQL"),

        # Databases (15)
        ("SQL", "Databases", "Data Analyst", "95%", "PostgreSQL, BigQuery"),
        ("sql ", "Databases", "SDE / Backend", 82, "PostgreSQL, MySQL"),
        ("PostgreSQL / MySQL", "Databases", "SDE / Backend", "79%", "PostgreSQL, Indexing"),
        ("MongoDB", "Databases", "Full-Stack Web", 65, "MongoDB Atlas"),
        ("Redis", "Databases", "SDE / Backend", "68%", "Redis Cache, Streams"),
        ("Snowflake / BigQuery", "Databases", "Data Analyst", 76, "Snowflake, dbt"),
        ("Vector Databases", "Databases", "AI / ML Engineer", "74%", "Pinecone, pgvector"),
        ("Apache Cassandra", "Databases", "SDE / Backend", 34, "Cassandra, CQL"),
        ("Elasticsearch", "Databases", "SDE / Backend", "58%", "ELK Stack, Lucene"),
        ("DynamoDB", "Databases", "Cloud / DevOps", 52, "AWS DynamoDB"),
        ("Neo4j (Graph DB)", "Databases", "AI / ML Engineer", "35%", "Neo4j, Cypher"),
        ("ClickHouse", "Databases", "Data Analyst", 44, "ClickHouse OLAP"),
        ("SQLite / DuckDB", "Databases", "Data Analyst", "61%", "DuckDB, SQLite"),
        ("Database Sharding", "Databases", "SDE / Backend", 63, "Vitess, Citus"),
        ("Data Modeling (ER/Star)", "Databases", "Data Analyst", "77%", "dbt, Star Schema"),

        # Core CS (16)
        ("Data Structures & Algorithms", "Core CS", "SDE / Backend", 92, "LeetCode, Profiling"),
        ("Operating Systems", "Core CS", "Cloud / DevOps", 78, "Linux Kernel, eBPF"),
        ("Computer Networks", "Core CS", "Cloud / DevOps", 85, "TCP/IP, DNS, TLS"),
        ("DBMS Theory", "Core CS", "SDE / Backend", 64, "ACID, Transactions"),
        ("System Design", "Core CS", "SDE / Backend", "89%", "Load Balancers, Sharding"),
        ("Object-Oriented Design", "Core CS", "SDE / Backend", 75, "SOLID, Design Patterns"),
        ("Cybersecurity Fundamentals", "Core CS", "Cloud / DevOps", "80%", "OWASP, IAM, TLS"),
        ("Distributed Systems", "Core CS", "SDE / Backend", "84%", "Raft, Paxos, CAP"),
        ("Compiler Design", "Core CS", "SDE / Backend", 22, "LLVM, ANTLR"),
        ("Discrete Mathematics", "Core CS", "AI / ML Engineer", 48, "Graph Theory, Logic"),
        ("Linear Algebra & Calc", "Core CS", "AI / ML Engineer", "79%", "Matrices, Gradients"),
        ("Probability & Statistics", "Core CS", "Data Analyst", 88, "Hypothesis Testing"),
        ("Software Testing & QA", "Core CS", "SDE / Backend", "81%", "Pytest, JUnit, TDD"),
        ("Concurrency & Multithreading", "Core CS", "SDE / Backend", 73, "Asyncio, Mutexes"),
        ("Computer Architecture", "Core CS", "SDE / Backend", 31, "CPU Cache, SIMD"),
        ("Legacy Assembly", "Core CS", "SDE / Backend", -15, "x86 Assembly"),

        # Web & Frameworks (18)
        ("React / Next.js", "Web & Frameworks", "Full-Stack Web", "92%", "React 19, Next.js"),
        ("Node.js / Express", "Web & Frameworks", "Full-Stack Web", 82, "Node.js, Express"),
        ("REST APIs", "Web & Frameworks", "SDE / Backend", 86, "OpenAPI, Postman"),
        ("FastAPI / Django", "Web & Frameworks", "AI / ML Engineer", 74, "FastAPI, Pydantic"),
        ("Spring Boot", "Web & Frameworks", "SDE / Backend", "71%", "Spring Boot 3, JPA"),
        ("GraphQL", "Web & Frameworks", "Full-Stack Web", 54, "Apollo, Hasura"),
        ("Tailwind CSS", "Web & Frameworks", "Full-Stack Web", "76%", "Tailwind, CSS3"),
        ("Microservices Architecture", "Web & Frameworks", "SDE / Backend", 81, "gRPC, Kafka"),
        ("Angular / Vue.js", "Web & Frameworks", "Full-Stack Web", 49, "Vue 3, Angular 18"),
        ("HTML5 / CSS3 / Accessibility", "Web & Frameworks", "Full-Stack Web", "84%", "WCAG, Semantic HTML"),
        ("OAuth2 / JWT Auth", "Web & Frameworks", "SDE / Backend", 79, "Auth0, Keycloak"),
        ("WebSockets / Real-Time", "Web & Frameworks", "Full-Stack Web", "58%", "Socket.IO, SSE"),
        ("gRPC & Protobuf", "Web & Frameworks", "SDE / Backend", 62, "gRPC, HTTP/2"),
        ("Playwright / Cypress", "Web & Frameworks", "Full-Stack Web", "67%", "E2E Testing"),
        ("Streamlit / Gradio", "Web & Frameworks", "AI / ML Engineer", 64, "Streamlit, Gradio"),
        ("Flask", "Web & Frameworks", "SDE / Backend", 46, "Flask, Jinja2"),
        ("Redux / Zustand", "Web & Frameworks", "Full-Stack Web", "59%", "State Management"),
        ("Serverless Functions", "Web & Frameworks", "Cloud / DevOps", 61, "AWS Lambda, Vercel"),

        # Cloud & DevOps (18)
        ("Cloud & Data Engineering", "Cloud & DevOps", "Cloud / DevOps", "94%", "AWS, Spark, Airflow"),
        ("  cloud & data  ", "cloud & devops", "Cloud / DevOps", 94, "AWS, Spark, Airflow"),
        ("Docker & Kubernetes", "Cloud & DevOps", "Cloud / DevOps", "95%", "Docker, K8s, Helm"),
        ("k8s & docker", "Cloud & DevOps", "SDE / Backend", 68, "Docker Compose"),
        ("CI/CD Pipelines", "Cloud & DevOps", "Cloud / DevOps", 92, "GitHub Actions"),
        ("Git & GitHub", "Cloud & DevOps", "SDE / Backend", "90%", "Git, GitHub PRs"),
        ("AWS / Azure / GCP", "Cloud & DevOps", "Cloud / DevOps", "93%", "AWS, Azure, IAM"),
        ("Terraform / IaC", "Cloud & DevOps", "Cloud / DevOps", 84, "Terraform, Ansible"),
        ("Prometheus & Grafana", "Cloud & DevOps", "Cloud / DevOps", "77%", "Prometheus, Grafana"),
        ("Linux Administration", "Cloud & DevOps", "Cloud / DevOps", 88, "systemd, ufw, ssh"),
        ("Nginx / Reverse Proxy", "Cloud & DevOps", "Cloud / DevOps", "71%", "Nginx, Traefik"),
        ("Apache Kafka", "Cloud & DevOps", "SDE / Backend", 69, "Kafka, Event Streams"),
        ("Apache Airflow", "Cloud & DevOps", "Data Analyst", "72%", "Airflow DAGs, Prefect"),
        ("Helm & ArgoCD", "Cloud & DevOps", "Cloud / DevOps", 63, "GitOps, ArgoCD"),
        ("Cloud Security & IAM", "Cloud & DevOps", "Cloud / DevOps", "82%", "IAM, KMS, Vault"),
        ("OpenTelemetry", "Cloud & DevOps", "Cloud / DevOps", 58, "Distributed Tracing"),
        ("FinOps / Cloud Cost", "Cloud & DevOps", "Cloud / DevOps", "47%", "Cost Explorer"),
        ("Ansible Automation", "Cloud & DevOps", "Cloud / DevOps", 53, "Ansible Playbooks"),

        # AI & Data (18)
        ("Machine Learning", "AI & Data", "AI / ML Engineer", "94%", "scikit-learn, XGBoost"),
        ("mlops & ai", "AI & Data", "AI / ML Engineer", "TBD", "MLflow, BentoML"),
        ("Deep Learning / PyTorch", "AI & Data", "AI / ML Engineer", 84, "PyTorch, HuggingFace"),
        ("LLM & Prompt Engineering", "AI & Data", "AI / ML Engineer", "91%", "LangChain, OpenAI"),
        ("Pandas / NumPy", "AI & Data", "Data Analyst", 88, "Pandas, Polars, NumPy"),
        ("Power BI / Tableau", "AI & Data", "Data Analyst", 84, "Power BI, Tableau"),
        ("RAG & Agentic Workflows", "AI & Data", "AI / ML Engineer", "87%", "LlamaIndex, LangGraph"),
        ("Feature Engineering", "AI & Data", "AI / ML Engineer", 76, "Feast, scikit-learn"),
        ("Natural Language Processing", "AI & Data", "AI / ML Engineer", "78%", "spaCy, Transformers"),
        ("Computer Vision", "AI & Data", "AI / ML Engineer", 66, "OpenCV, YOLO"),
        ("A/B Testing & Experimentation", "AI & Data", "Data Analyst", "81%", "Statsmodels, Optimizely"),
        ("ETL / ELT Pipelines", "AI & Data", "Data Analyst", 85, "dbt, Airbyte"),
        ("Apache Spark / PySpark", "AI & Data", "Data Analyst", "75%", "PySpark, Databricks"),
        ("Data Visualization (Plotly)", "AI & Data", "Data Analyst", 79, "Plotly, Seaborn"),
        ("Model Evaluation & Guardrails", "AI & Data", "AI / ML Engineer", "73%", "Weights & Biases"),
        ("Time Series Forecasting", "AI & Data", "Data Analyst", 58, "Prophet, ARIMA"),
        ("Excel & Spreadsheet Modeling", "AI & Data", "Data Analyst", "82%", "Pivot Tables, PowerQuery"),
        ("Quantum Buzzword", None, "AI / ML Engineer", 210, "Qiskit"),
    ]
    return pd.DataFrame(rows, columns=["Skill", "Domain", "Role", "Demand_Raw", "Industry_Tools"])


@st.cache_data
def load_builtin_curriculum() -> pd.DataFrame:
    """Illustrative messy Current CS Curriculum coverage dataset (100 rows)."""
    rows = [
        # Languages (15)
        ("  Python  ", "All Courses", "85", "Applied Python packaging lab"),
        ("python", "All Courses", "85", "Applied Python packaging lab"),
        ("pythn", "Core Only", "65%", "Data wrangling core lab"),
        ("Java", "Core Only", 88, "Enterprise Spring Boot patterns"),
        ("C / C++", "Core Only", 94, "Already strong in Core CS"),
        ("TypeScript / JS", "All Courses", 55, "Mandatory TypeScript module"),
        ("Go (Golang)", "All Courses", 10, "Cloud-native Go elective"),
        ("Rust", "All Courses", 5, "Systems programming elective"),
        ("Bash / Shell Scripting", "Core Only", 42, "Linux automation & scripting lab"),
        ("R Programming", "All Courses", 35, "Statistical computing workshop"),
        ("Kotlin", "All Courses", 18, "Modern JVM / Android elective"),
        ("Swift", "All Courses", 12, "Mobile app dev elective"),
        ("C# / .NET", "All Courses", 25, "Enterprise .NET elective"),
        ("Scala", "All Courses", 8, "Functional & Spark elective"),
        ("SQL Scripting", "Core Only", 58, "Stored procedures & triggers lab"),

        # Databases (15)
        ("SQL", "Core Only", 60, "Window functions & query tuning"),
        ("sql ", "Core Only", "N/A", "Production schema design"),
        ("PostgreSQL / MySQL", "Core Only", 52, "Indexing & query plans lab"),
        ("MongoDB", "All Courses", 48, "NoSQL data modeling workshop"),
        ("Redis", "All Courses", 12, "Caching & distributed state lab"),
        ("Snowflake / BigQuery", "All Courses", 15, "Cloud data warehousing module"),
        ("Vector Databases", "All Courses", 8, "RAG & semantic search lab"),
        ("Apache Cassandra", "All Courses", 10, "Distributed NoSQL elective"),
        ("Elasticsearch", "All Courses", 9, "Full-text search & logging lab"),
        ("DynamoDB", "All Courses", 11, "Serverless NoSQL module"),
        ("Neo4j (Graph DB)", "All Courses", 14, "Graph data modeling elective"),
        ("ClickHouse", "All Courses", 4, "Columnar OLAP analytics lab"),
        ("SQLite / DuckDB", "All Courses", 22, "Embedded analytics lab"),
        ("Database Sharding", "All Courses", 18, "Horizontal scaling module"),
        ("Data Modeling (ER/Star)", "Core Only", 65, "Dimensional modeling workshop"),

        # Core CS (16)
        ("Data Structures & Algorithms", "Core Only", 95, "Already strong in Core CS"),
        ("Operating Systems", "Core Only", 88, "Connect OS to containers"),
        ("Computer Networks", "Core Only", 85, "Cloud networking lab"),
        ("DBMS Theory", "Core Only", 90, "Already strong in Core CS"),
        ("System Design", "All Courses", 24, "Scalable architecture capstone"),
        ("Object-Oriented Design", "Core Only", 78, "Clean architecture & testing"),
        ("Cybersecurity Fundamentals", "All Courses", 40, "AppSec & cloud IAM lab"),
        ("Distributed Systems", "All Courses", 28, "Consensus & fault tolerance lab"),
        ("Compiler Design", "Core Only", 82, "Already well covered in Core CS"),
        ("Discrete Mathematics", "Core Only", 91, "Already strong in Core CS"),
        ("Linear Algebra & Calc", "Core Only", 86, "Connect math to ML gradients"),
        ("Probability & Statistics", "Core Only", 74, "Applied A/B testing module"),
        ("Software Testing & QA", "Core Only", 36, "Mandatory unit & integration testing"),
        ("Concurrency & Multithreading", "Core Only", 54, "Async & parallel programming lab"),
        ("Computer Architecture", "Core Only", 84, "Already strong in Core CS"),
        ("Legacy Assembly", "Core Only", 90, "Reduce legacy weight"),

        # Web & Frameworks (18)
        ("React / Next.js", "All Courses", 45, "Modern frontend architecture"),
        ("Node.js / Express", "All Courses", 45, "Backend API & middleware"),
        ("REST APIs", "All Courses", 52, "API design & auth studio"),
        ("FastAPI / Django", "All Courses", 42, "Python microservice lab"),
        ("Spring Boot", "All Courses", 30, "Java backend microservice lab"),
        ("GraphQL", "All Courses", 14, "Modern API query elective"),
        ("Tailwind CSS", "All Courses", 28, "UI engineering workshop"),
        ("Microservices Architecture", "All Courses", 18, "Event-driven systems lab"),
        ("Angular / Vue.js", "All Courses", 22, "SPA framework elective"),
        ("HTML5 / CSS3 / Accessibility", "Core Only", 62, "Web accessibility & responsive lab"),
        ("OAuth2 / JWT Auth", "All Courses", 24, "API security & SSO module"),
        ("WebSockets / Real-Time", "All Courses", 16, "Real-time streaming lab"),
        ("gRPC & Protobuf", "All Courses", 10, "High-performance RPC module"),
        ("Playwright / Cypress", "All Courses", 12, "Automated browser testing lab"),
        ("Streamlit / Gradio", "All Courses", 20, "Rapid ML app prototyping"),
        ("Flask", "All Courses", 38, "Lightweight Python web lab"),
        ("Redux / Zustand", "All Courses", 18, "Frontend state management"),
        ("Serverless Functions", "All Courses", 15, "Event-driven cloud functions"),

        # Cloud & DevOps (18)
        ("Cloud & Data Engineering", "All Courses", 32, "Cloud data pipelines capstone"),
        ("  cloud & data  ", "All Courses", 32, "Cloud data pipelines capstone"),
        ("Docker & Kubernetes", "All Courses", "3.5/10", "Container orchestration lab"),
        ("k8s & docker", "Core Only", 5, "Containerization in OS/SE"),
        ("CI/CD Pipelines", "All Courses", 28, "Automated testing & CI/CD lab"),
        ("Git & GitHub", "Core Only", "25", "Mandatory Sem-1 Git workflow"),
        ("AWS / Azure / GCP", "All Courses", 38, "Cloud fundamentals & IAM"),
        ("Terraform / IaC", "All Courses", 10, "Infrastructure-as-Code lab"),
        ("Prometheus & Grafana", "All Courses", 12, "Observability & monitoring"),
        ("Linux Administration", "Core Only", 48, "Server ops & systemd lab"),
        ("Nginx / Reverse Proxy", "All Courses", 19, "Web server & TLS config lab"),
        ("Apache Kafka", "All Courses", 11, "Streaming data pipelines lab"),
        ("Apache Airflow", "All Courses", 14, "Workflow orchestration lab"),
        ("Helm & ArgoCD", "All Courses", 6, "GitOps deployment elective"),
        ("Cloud Security & IAM", "All Courses", 20, "Zero-trust cloud security"),
        ("OpenTelemetry", "All Courses", 5, "Observability & tracing lab"),
        ("FinOps / Cloud Cost", "All Courses", 4, "Cloud cost optimization module"),
        ("Ansible Automation", "All Courses", 12, "Configuration management lab"),

        # AI & Data (18)
        ("Machine Learning", "All Courses", 72, "Applied ML evaluation lab"),
        ("mlops & ai", "Core Only", 12, "Model serving & monitoring"),
        ("Deep Learning / PyTorch", "All Courses", 58, "Neural nets & LLM fine-tuning"),
        ("LLM & Prompt Engineering", "All Courses", 22, "Generative AI & RAG studio"),
        ("Pandas / NumPy", "Core Only", 68, "Data wrangling & EDA lab"),
        ("Power BI / Tableau", "All Courses", 48, "BI storytelling & dashboards"),
        ("RAG & Agentic Workflows", "All Courses", 15, "Vector search & agentic AI lab"),
        ("Feature Engineering", "All Courses", 34, "Production ML features lab"),
        ("Natural Language Processing", "All Courses", 42, "Transformers & text analytics"),
        ("Computer Vision", "All Courses", 40, "Image classification & detection"),
        ("A/B Testing & Experimentation", "All Courses", 26, "Causal inference & testing"),
        ("ETL / ELT Pipelines", "All Courses", 24, "Modern data stack with dbt"),
        ("Apache Spark / PySpark", "All Courses", 22, "Distributed data processing"),
        ("Data Visualization (Plotly)", "All Courses", 44, "Interactive storytelling lab"),
        ("Model Evaluation & Guardrails", "All Courses", 14, "AI safety & evals module"),
        ("Time Series Forecasting", "All Courses", 28, "Forecasting & anomaly lab"),
        ("Excel & Spreadsheet Modeling", "Core Only", 50, "Business analytics modeling"),
        ("Quantum Buzzword", "All Courses", "", "Outlier / unverified demand"),
    ]
    return pd.DataFrame(rows, columns=["Skill", "Track", "Coverage_Raw", "Suggested_Addition"])


SKILL_ALIASES = {
    "pythn": "Python",
    "python": "Python",
    "sql": "SQL",
    "cloud & data": "Cloud & Data Engineering",
    "cloud & data engineering": "Cloud & Data Engineering",
    "k8s & docker": "Docker & Kubernetes",
    "docker & kubernetes": "Docker & Kubernetes",
    "mlops & ai": "MLOps & Applied AI",
    "typescript / js": "TypeScript / JS",
}

DOMAIN_ALIASES = {
    "languages": "Languages",
    "databases": "Databases",
    "cloud & devops": "Cloud & DevOps",
    "core cs": "Core CS",
    "web & frameworks": "Web & Frameworks",
    "ai & data": "AI & Data",
}


def read_uploaded_table(uploaded_file) -> pd.DataFrame:
    if uploaded_file.name.lower().endswith(".json"):
        return pd.read_json(uploaded_file)
    return pd.read_csv(uploaded_file)


def parse_numeric_and_scale(val) -> tuple[float, bool]:
    """Parse messy numeric strings ('85%', '3.5/10', 'N/A', 'TBD', '') into 0-100 floats."""
    if pd.isna(val):
        return np.nan, False
    if isinstance(val, (int, float, np.number)):
        num = float(val)
        if 0 < num <= 10:
            return round(num * 10.0, 2), True
        return num, False

    s = str(val).strip()
    if s == "" or s.upper() in {"N/A", "NA", "TBD", "NONE", "NULL", "-"}:
        return np.nan, True

    frac_match = re.match(r"^(-?\d+(?:\.\d+)?)\s*/\s*10$", s)
    if frac_match:
        return round(float(frac_match.group(1)) * 10.0, 2), True

    pct_match = re.match(r"^(-?\d+(?:\.\d+)?)\s*%$", s)
    if pct_match:
        return float(pct_match.group(1)), True

    try:
        num = float(s)
        if 0 < num <= 10:
            return round(num * 10.0, 2), True
        return num, True
    except ValueError:
        return np.nan, True


def audit_raw_data(df_raw: pd.DataFrame) -> dict:
    """Compute raw data quality audit metrics before cleaning."""
    missing_tokens = {"", "N/A", "NA", "TBD", "NONE", "NULL", "-"}
    missing_count = 0
    format_anomalies = 0
    outliers_count = 0

    for col in df_raw.columns:
        for v in df_raw[col]:
            if pd.isna(v) or str(v).strip().upper() in missing_tokens:
                missing_count += 1

    for col in ["Demand_Raw", "Coverage_Raw"]:
        if col in df_raw.columns:
            for v in df_raw[col]:
                parsed, changed = parse_numeric_and_scale(v)
                if changed and not pd.isna(parsed):
                    format_anomalies += 1
                if not pd.isna(parsed) and (parsed < 0 or parsed > 100):
                    outliers_count += 1

    norm_skills = df_raw["Skill"].astype(str).str.strip().str.lower().map(lambda x: SKILL_ALIASES.get(x, x))
    dup_count = int(norm_skills.duplicated().sum())

    return {
        "total_rows": len(df_raw),
        "duplicate_count": dup_count,
        "missing_count": missing_count,
        "format_anomalies": format_anomalies,
        "outliers_count": outliers_count,
    }


# ---------------------------------------------------------
# SIDEBAR: UI, EXPLICIT DATA SOURCES & CLEANING CONTROLS
# ---------------------------------------------------------
st.sidebar.header("⚙️ UI & Motion")
reduced_motion = st.sidebar.toggle(
    "Reduced Motion",
    value=False,
    help="Freeze all background CSS animations and transitions.",
)
inject_custom_styles(reduced_motion=reduced_motion)

st.sidebar.divider()
st.sidebar.header("📥 Explicit Data Sources")

industry_source_opt = st.sidebar.selectbox(
    "Industry Demand Source",
    [
        "★ Recommended: Built-in Industry Demand Benchmark (Messy Sample)",
        "Upload Separate Industry Demand File (CSV/JSON)",
        "Derive from Combined Uploaded File",
    ],
    index=0,
)

curriculum_source_opt = st.sidebar.selectbox(
    "CS Curriculum Source",
    [
        "★ Recommended: Built-in CS Curriculum Sample (Messy Sample)",
        "Upload CS Curriculum File (CSV/JSON)",
        "Derive from Combined Uploaded File",
    ],
    index=0,
)

combined_file = None
if (
    industry_source_opt == "Derive from Combined Uploaded File"
    or curriculum_source_opt == "Derive from Combined Uploaded File"
):
    combined_file = st.sidebar.file_uploader(
        "Upload Combined Dataset (CSV/JSON)",
        type=["csv", "json"],
        help="Must include Skill, Demand_Raw (or Industry_Demand), and Coverage_Raw (or Curriculum_Coverage).",
    )

ind_file = None
if industry_source_opt == "Upload Separate Industry Demand File (CSV/JSON)":
    ind_file = st.sidebar.file_uploader("Upload Industry Demand (CSV/JSON)", type=["csv", "json"])

cur_file = None
if curriculum_source_opt == "Upload CS Curriculum File (CSV/JSON)":
    cur_file = st.sidebar.file_uploader("Upload CS Curriculum (CSV/JSON)", type=["csv", "json"])

# Resolve Industry Demand DataFrame
if industry_source_opt == "Upload Separate Industry Demand File (CSV/JSON)" and ind_file is not None:
    df_ind = read_uploaded_table(ind_file)
    ind_label = f"Uploaded Industry File ({ind_file.name})"
elif industry_source_opt == "Derive from Combined Uploaded File" and combined_file is not None:
    df_ind = read_uploaded_table(combined_file)
    ind_label = f"Combined File ({combined_file.name})"
else:
    df_ind = load_builtin_industry_demand()
    ind_label = "Built-in Industry Demand Benchmark (100-Row Messy Sample)"

# Resolve CS Curriculum DataFrame
if curriculum_source_opt == "Upload CS Curriculum File (CSV/JSON)" and cur_file is not None:
    df_cur = read_uploaded_table(cur_file)
    cur_label = f"Uploaded Curriculum File ({cur_file.name})"
elif curriculum_source_opt == "Derive from Combined Uploaded File" and combined_file is not None:
    df_cur = read_uploaded_table(combined_file)
    cur_label = f"Combined File ({combined_file.name})"
else:
    df_cur = load_builtin_curriculum()
    cur_label = "Built-in CS Curriculum Sample (100-Row Messy Sample)"

# Merge raw sources on Skill (preserving raw messy rows)
if industry_source_opt == "Derive from Combined Uploaded File" and curriculum_source_opt == "Derive from Combined Uploaded File" and combined_file is not None:
    df_raw = df_ind.copy()
else:
    df_ind_m = df_ind.copy()
    df_cur_m = df_cur.copy()
    df_ind_m["_row_idx"] = range(len(df_ind_m))
    df_cur_m["_row_idx"] = range(len(df_cur_m))
    df_raw = pd.merge(
        df_ind_m,
        df_cur_m,
        on=["Skill", "_row_idx"] if len(df_ind_m) == len(df_cur_m) else ["Skill"],
        how="outer",
        suffixes=("", "_cur"),
    ).drop(columns=["_row_idx"], errors="ignore")

# Ensure expected columns exist
for col, default_val in [
    ("Domain", "Unspecified"),
    ("Role", "All Roles"),
    ("Track", "All Courses"),
    ("Demand_Raw", np.nan),
    ("Coverage_Raw", np.nan),
    ("Industry_Tools", "N/A"),
    ("Suggested_Addition", "Review syllabus"),
]:
    if col not in df_raw.columns:
        df_raw[col] = default_val

# ---------------------------------------------------------
# SIDEBAR: CLEANING & PREPROCESSING DROPDOWNS (★ Recommended)
# ---------------------------------------------------------
st.sidebar.divider()
st.sidebar.header("🧹 Cleaning & Preprocessing")

dedup_strategy = st.sidebar.selectbox(
    "Deduplication Strategy",
    [
        "★ Recommended: Canonical Normalize + Keep First",
        "Canonical Normalize + Aggregate Mean",
        "Canonical Normalize + Aggregate Max",
        "Exact Row Deduplication Only",
        "Keep All Rows (No Deduplication)",
    ],
    index=0,
)

num_impute_strategy = st.sidebar.selectbox(
    "Numeric Missing Value Imputation",
    [
        "★ Recommended: Median (Outlier-Resistant)",
        "Mean (Sample Average)",
        "Group Median by Skill/Role",
        "KNN / Interpolated Imputation",
        "Drop Rows with Missing Numeric",
    ],
    index=0,
)

cat_impute_strategy = st.sidebar.selectbox(
    "Categorical Missing Value Imputation",
    [
        "★ Recommended: Mode (Most Frequent)",
        'Fill with "Unspecified"',
        "Group Mode by Domain",
        "Drop Rows with Missing Category",
    ],
    index=0,
)

scaling_method = st.sidebar.selectbox(
    "Scaling / Normalization Method",
    [
        "★ Recommended: Unified 0–100 + Min-Max [0, 1]",
        "Z-Score Standardization (μ=0, σ=1)",
        "Robust Scaling (Median/IQR)",
        "Unified 0–100 Only",
    ],
    index=0,
)

outlier_method = st.sidebar.selectbox(
    "Outlier Detection Method",
    [
        "★ Recommended: IQR (1.5 × IQR)",
        "Strict IQR (1.0 × IQR)",
        "Z-Score (|z| > 2.5)",
        "Modified Z-Score (MAD)",
        "None (Detection Only)",
    ],
    index=0,
)

outlier_action = st.sidebar.selectbox(
    "Outlier Treatment",
    [
        "★ Recommended: Clip / Cap to Bounds",
        "Winsorize (Percentile Cap)",
        "Remove Outlier Rows",
        "Flag Only (Keep Values)",
    ],
    index=0,
)

# ---------------------------------------------------------
# HERO HEADER & DATA PROVENANCE BANNER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-panel">
        <div class="hero-badge">Data Analytics &amp; Visualization Mini-Project</div>
        <h1 class="hero-title">Identifying the Gap: Industry-Demanded Skills vs. CS Curriculum</h1>
        <p class="hero-subtitle">
            Transparent end-to-end workflow: <strong>Raw Data Audit → Cleaning &amp; Preprocessing → Skill-Gap Analytics &amp; Simulator</strong>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="provenance-banner">
        <strong>📌 Active Data Provenance:</strong><br/>
        • <strong>Industry-Demanded Skills:</strong> {ind_label}<br/>
        • <strong>Current CS Curriculum:</strong> {cur_label}
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 3. TRANSPARENT DATA CLEANING & PREPROCESSING PIPELINE
# ---------------------------------------------------------
raw_audit = audit_raw_data(df_raw)

with st.expander("🔍 Stage 1–3: Raw Data Audit, Cleaning & Preprocessing Pipeline", expanded=True):
    st.markdown("#### Stage 1: Raw Data Quality Audit (Before Cleaning)")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Total Raw Rows", raw_audit["total_rows"])
    a2.metric("Duplicates Detected", raw_audit["duplicate_count"])
    a3.metric("Missing / Invalid Cells", raw_audit["missing_count"])
    a4.metric("Format / Scale Anomalies", raw_audit["format_anomalies"])
    a5.metric("Out-of-Range Outliers", raw_audit["outliers_count"])

    render_glass_table(df_raw.head(8), max_height_px=230)

    # --- Execute Cleaning Pipeline ---
    df_clean = df_raw.copy()

    # Step 1: Text Normalization & Canonical Mapping
    raw_skills_before = df_clean["Skill"].astype(str).tolist()
    if dedup_strategy != "Exact Row Deduplication Only":
        df_clean["Skill"] = (
            df_clean["Skill"]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .map(lambda x: SKILL_ALIASES.get(x.lower(), x.title()))
        )
        df_clean["Domain"] = df_clean["Domain"].map(
            lambda x: np.nan
            if pd.isna(x) or str(x).strip() == ""
            else DOMAIN_ALIASES.get(str(x).strip().lower(), str(x).strip().title())
        )
    text_changed_count = sum(1 for a, b in zip(raw_skills_before, df_clean["Skill"]) if a != b)

    # Step 2: Format Parsing & Scale Unification (0-100)
    demand_parsed = df_clean["Demand_Raw"].apply(parse_numeric_and_scale)
    cov_parsed = df_clean["Coverage_Raw"].apply(parse_numeric_and_scale)
    df_clean["Industry_Demand"] = [p[0] for p in demand_parsed]
    df_clean["Curriculum_Coverage"] = [p[0] for p in cov_parsed]
    parsed_count = sum(1 for p in demand_parsed if p[1]) + sum(1 for p in cov_parsed if p[1])

    # Step 3: Missing Value Imputation
    missing_before_impute = int(
        df_clean[["Industry_Demand", "Curriculum_Coverage", "Domain"]].isna().sum().sum()
    )
    if num_impute_strategy == "Drop Rows with Missing Numeric":
        df_clean = df_clean.dropna(subset=["Industry_Demand", "Curriculum_Coverage"]).copy()
    elif num_impute_strategy == "Mean (Sample Average)":
        df_clean["Industry_Demand"] = df_clean["Industry_Demand"].fillna(df_clean["Industry_Demand"].mean())
        df_clean["Curriculum_Coverage"] = df_clean["Curriculum_Coverage"].fillna(df_clean["Curriculum_Coverage"].mean())
    elif num_impute_strategy == "Group Median by Skill/Role":
        df_clean["Industry_Demand"] = df_clean["Industry_Demand"].fillna(
            df_clean.groupby("Role")["Industry_Demand"].transform("median")
        ).fillna(df_clean["Industry_Demand"].median())
        df_clean["Curriculum_Coverage"] = df_clean["Curriculum_Coverage"].fillna(
            df_clean.groupby("Role")["Curriculum_Coverage"].transform("median")
        ).fillna(df_clean["Curriculum_Coverage"].median())
    elif num_impute_strategy == "KNN / Interpolated Imputation":
        df_clean["Industry_Demand"] = df_clean["Industry_Demand"].interpolate(method="linear").bfill().ffill()
        df_clean["Curriculum_Coverage"] = df_clean["Curriculum_Coverage"].interpolate(method="linear").bfill().ffill()
    else:  # Median (Outlier-Resistant)
        df_clean["Industry_Demand"] = df_clean["Industry_Demand"].fillna(df_clean["Industry_Demand"].median())
        df_clean["Curriculum_Coverage"] = df_clean["Curriculum_Coverage"].fillna(df_clean["Curriculum_Coverage"].median())

    if cat_impute_strategy == "Drop Rows with Missing Category":
        df_clean = df_clean.dropna(subset=["Domain"]).copy()
    elif cat_impute_strategy == 'Fill with "Unspecified"':
        df_clean["Domain"] = df_clean["Domain"].fillna("Unspecified")
    elif cat_impute_strategy == "Group Mode by Domain":
        mode_val = df_clean["Domain"].mode()[0] if not df_clean["Domain"].dropna().empty else "Unspecified"
        df_clean["Domain"] = df_clean["Domain"].fillna(mode_val)
    else:  # Mode (Most Frequent)
        mode_val = df_clean["Domain"].mode()[0] if not df_clean["Domain"].dropna().empty else "Unspecified"
        df_clean["Domain"] = df_clean["Domain"].fillna(mode_val)

    # Step 4: Deduplication
    rows_before_dedup = len(df_clean)
    if dedup_strategy == "★ Recommended: Canonical Normalize + Keep First":
        df_clean = df_clean.drop_duplicates(subset=["Skill"], keep="first").copy()
    elif dedup_strategy == "Canonical Normalize + Aggregate Mean":
        df_clean = df_clean.groupby("Skill", as_index=False).agg(
            {
                "Domain": "first",
                "Role": "first",
                "Track": "first",
                "Industry_Demand": "mean",
                "Curriculum_Coverage": "mean",
                "Industry_Tools": "first",
                "Suggested_Addition": "first",
            }
        )
    elif dedup_strategy == "Canonical Normalize + Aggregate Max":
        df_clean = df_clean.groupby("Skill", as_index=False).agg(
            {
                "Domain": "first",
                "Role": "first",
                "Track": "first",
                "Industry_Demand": "max",
                "Curriculum_Coverage": "max",
                "Industry_Tools": "first",
                "Suggested_Addition": "first",
            }
        )
    elif dedup_strategy == "Exact Row Deduplication Only":
        df_clean = df_clean.drop_duplicates().copy()
    rows_removed_dedup = rows_before_dedup - len(df_clean)

    # Step 5: Outlier Detection & Treatment
    outliers_flagged = 0
    df_clean["Outlier_Flag"] = False
    if outlier_method != "None (Detection Only)":
        for col in ["Industry_Demand", "Curriculum_Coverage"]:
            if outlier_method == "★ Recommended: IQR (1.5 × IQR)":
                q1, q3 = df_clean[col].quantile(0.25), df_clean[col].quantile(0.75)
                iqr = q3 - q1
                low, high = max(0.0, q1 - 1.5 * iqr), min(100.0, q3 + 1.5 * iqr)
            elif outlier_method == "Strict IQR (1.0 × IQR)":
                q1, q3 = df_clean[col].quantile(0.25), df_clean[col].quantile(0.75)
                iqr = q3 - q1
                low, high = max(0.0, q1 - 1.0 * iqr), min(100.0, q3 + 1.0 * iqr)
            elif outlier_method == "Z-Score (|z| > 2.5)":
                mean, std = df_clean[col].mean(), max(df_clean[col].std(), 1e-6)
                low, high = max(0.0, mean - 2.5 * std), min(100.0, mean + 2.5 * std)
            else:  # Modified Z-Score (MAD)
                med = df_clean[col].median()
                mad = max((df_clean[col] - med).abs().median(), 1e-6)
                low, high = max(0.0, med - 3.5 * mad), min(100.0, med + 3.5 * mad)

            mask = (df_clean[col] < low) | (df_clean[col] > high) | (df_clean[col] < 0) | (df_clean[col] > 100)
            outliers_flagged += int(mask.sum())
            df_clean["Outlier_Flag"] = df_clean["Outlier_Flag"] | mask

            if outlier_action == "★ Recommended: Clip / Cap to Bounds":
                df_clean[col] = df_clean[col].clip(lower=0.0, upper=100.0)
            elif outlier_action == "Winsorize (Percentile Cap)":
                p05, p95 = df_clean[col].quantile(0.05), df_clean[col].quantile(0.95)
                df_clean[col] = df_clean[col].clip(lower=max(0.0, p05), upper=min(100.0, p95))
            elif outlier_action == "Remove Outlier Rows":
                df_clean = df_clean[~mask].copy()

    # Step 6: Scaling / Normalization
    if scaling_method == "★ Recommended: Unified 0–100 + Min-Max [0, 1]":
        df_clean["Scaled_Score"] = MinMaxScaler().fit_transform(df_clean[["Industry_Demand"]]).round(3)
    elif scaling_method == "Z-Score Standardization (μ=0, σ=1)":
        df_clean["Scaled_Score"] = StandardScaler().fit_transform(df_clean[["Industry_Demand"]]).round(3)
    elif scaling_method == "Robust Scaling (Median/IQR)":
        df_clean["Scaled_Score"] = RobustScaler().fit_transform(df_clean[["Industry_Demand"]]).round(3)
    else:
        df_clean["Scaled_Score"] = (df_clean["Industry_Demand"] / 100.0).round(3)

    df_clean["Industry_Demand"] = df_clean["Industry_Demand"].round(1)
    df_clean["Curriculum_Coverage"] = df_clean["Curriculum_Coverage"].round(1)

    st.markdown("#### Stage 2: Step-by-Step Cleaning & Preprocessing Log")
    st.markdown(
        f"""
        - **1. Text Normalization & Canonical Mapping**: Trimmed whitespace, standardized casing, and mapped aliases/typos (`pythn` → `Python`). **Effect:** {text_changed_count} labels standardized.
        - **2. Format Parsing & Scale Normalization (`{scaling_method}`)**: Parsed `%` and `/10` strings into `0–100` and computed `Scaled_Score`. **Effect:** {parsed_count} values parsed/rescaled.
        - **3. Missing Value Imputation (`{num_impute_strategy}` / `{cat_impute_strategy}`)**: Handled missing numeric & categorical values. **Effect:** {missing_before_impute} missing cells imputed/handled.
        - **4. Deduplication (`{dedup_strategy}`)**: Resolved exact and canonical duplicates. **Effect:** {rows_removed_dedup} duplicate rows removed.
        - **5. Outlier Treatment (`{outlier_method}` → `{outlier_action}`)**: Detected and treated out-of-range/extreme values. **Effect:** {outliers_flagged} outlier values treated.
        """
    )

    st.markdown("#### Stage 3: Before vs. After Summary & Export")
    summary_df = pd.DataFrame(
        {
            "Metric": ["Total Rows", "Missing Cells", "Duplicates", "Out-of-Range Values (<0 or >100)"],
            "Before (Raw)": [
                raw_audit["total_rows"],
                raw_audit["missing_count"],
                raw_audit["duplicate_count"],
                raw_audit["outliers_count"],
            ],
            "After (Cleaned)": [
                len(df_clean),
                int(df_clean[["Industry_Demand", "Curriculum_Coverage", "Domain"]].isna().sum().sum()),
                int(df_clean["Skill"].duplicated().sum()),
                int(((df_clean["Industry_Demand"] < 0) | (df_clean["Industry_Demand"] > 100)).sum()),
            ],
        }
    )
    c_sum, c_dl = st.columns([1.4, 1])
    with c_sum:
        render_glass_table(summary_df, max_height_px=220)
    with c_dl:
        st.download_button(
            label="⬇️ Download Cleaned CSV",
            data=df_clean.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_skill_gap_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ---------------------------------------------------------
# 4. SKILL-GAP ANALYSIS, SIMULATOR & 3 VISUALIZATIONS
# ---------------------------------------------------------
st.sidebar.divider()
st.sidebar.header("🎯 Analytics & Simulator")

data_mode = st.sidebar.radio(
    "Dataset Mode for Charts",
    ["Cleaned Data (Recommended)", "Raw Data (Unprocessed)"],
    index=0,
)

if data_mode == "Raw Data (Unprocessed)":
    df_active = df_raw.copy()
    df_active["Industry_Demand"] = pd.to_numeric(df_active["Demand_Raw"], errors="coerce").fillna(0)
    df_active["Curriculum_Coverage"] = pd.to_numeric(df_active["Coverage_Raw"], errors="coerce").fillna(0)
    df_active["Domain"] = df_active["Domain"].fillna("Unspecified")
else:
    df_active = df_clean.copy()

gap_method = st.sidebar.selectbox(
    "Analytics / Skill Gap Method",
    [
        "★ Recommended: Weighted Gap + Readiness Index",
        "Simple Gap (Demand - Coverage)",
        "Relative Gap Ratio",
        "Priority Quadrant Score (Demand × Gap)",
    ],
    index=0,
)

roles = ["All Roles"] + sorted(df_active["Role"].dropna().unique().tolist())
selected_role = st.sidebar.selectbox("Target Industry Role", roles, index=0)

tracks = ["All Tracks"] + sorted(df_active["Track"].dropna().unique().tolist())
selected_track = st.sidebar.selectbox("Curriculum Track / Scope", tracks, index=0)

domains = sorted(df_active["Domain"].dropna().unique().tolist())
selected_domains = st.sidebar.multiselect("Filter Skill Domains", domains, default=domains)

st.sidebar.subheader("🧪 Curriculum Alignment Simulator")
boost_cloud = st.sidebar.slider("Cloud & DevOps Labs", 0, 50, 0, step=5, format="+%d%%")
boost_ai = st.sidebar.slider("Applied ML & Data Analytics", 0, 50, 0, step=5, format="+%d%%")
boost_web = st.sidebar.slider("Modern Web & REST APIs", 0, 50, 0, step=5, format="+%d%%")
boost_db = st.sidebar.slider("Production SQL & NoSQL", 0, 50, 0, step=5, format="+%d%%")

domain_boosts = {
    "Cloud & DevOps": boost_cloud,
    "AI & Data": boost_ai,
    "Web & Frameworks": boost_web,
    "Databases": boost_db,
}

# Apply Filters
df_view = df_active.copy()
if selected_role != "All Roles":
    df_view = df_view[df_view["Role"] == selected_role]
if selected_track != "All Tracks":
    df_view = df_view[df_view["Track"] == selected_track]
if selected_domains:
    df_view = df_view[df_view["Domain"].isin(selected_domains)]

if df_view.empty:
    st.warning("No records match the current Role / Track / Domain filters. Please broaden your selection.")
    st.stop()

# Compute Gap Scores & Simulator Effects
df_view["Baseline_Coverage"] = df_view["Curriculum_Coverage"].round(1)
df_view["Simulated_Boost"] = df_view["Domain"].map(domain_boosts).fillna(0)
df_view["Simulated_Coverage"] = np.minimum(100.0, df_view["Baseline_Coverage"] + df_view["Simulated_Boost"]).round(1)
df_view["Raw_Gap"] = (df_view["Industry_Demand"] - df_view["Simulated_Coverage"]).round(1)

if gap_method == "Relative Gap Ratio":
    df_view["Gap_Score"] = ((df_view["Raw_Gap"] / df_view["Industry_Demand"].replace(0, np.nan)) * 100).fillna(0).round(1)
elif gap_method == "Priority Quadrant Score (Demand × Gap)":
    df_view["Gap_Score"] = ((df_view["Industry_Demand"] * df_view["Raw_Gap"]) / 100.0).round(1)
else:
    df_view["Gap_Score"] = df_view["Raw_Gap"]

med_demand = df_view["Industry_Demand"].median()
med_cov = df_view["Simulated_Coverage"].median()


def classify_quadrant(row):
    if row["Industry_Demand"] >= med_demand and row["Simulated_Coverage"] < med_cov:
        return "Critical Gap (High Demand, Low Coverage)"
    elif row["Industry_Demand"] >= med_demand and row["Simulated_Coverage"] >= med_cov:
        return "Well-Aligned (High Demand, High Coverage)"
    elif row["Industry_Demand"] < med_demand and row["Simulated_Coverage"] >= med_cov:
        return "Over-Emphasized / Legacy"
    return "Niche / Low Priority"


df_view["Quadrant"] = df_view.apply(classify_quadrant, axis=1)

readiness_score = max(0.0, min(100.0, 100.0 - df_view["Raw_Gap"].clip(lower=0).mean()))
avg_gap = df_view["Gap_Score"].mean()
critical_count = int((df_view["Quadrant"] == "Critical Gap (High Demand, Low Coverage)").sum())
top_gap_row = df_view.sort_values("Gap_Score", ascending=False).iloc[0]

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Curriculum Readiness</div>
        <div class="kpi-value">{readiness_score:.1f}%</div>
        <div class="kpi-delta">Mode: {data_mode.split(' ')[0]}</div></div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Critical Skill Gaps</div>
        <div class="kpi-value">{critical_count} / {len(df_view)}</div>
        <div class="kpi-delta">High demand, low coverage</div></div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Mean Gap Score</div>
        <div class="kpi-value">{avg_gap:+.1f}</div>
        <div class="kpi-delta">{gap_method.split(':')[0]}</div></div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Largest Single Gap</div>
        <div class="kpi-value" style="font-size:1.25rem;">{top_gap_row['Skill']}</div>
        <div class="kpi-delta">{top_gap_row['Gap_Score']:+.1f} ({top_gap_row['Domain']})</div></div>""",
        unsafe_allow_html=True,
    )

st.write("")

# ---------------------------------------------------------
# CHART 1 & CHART 2
# ---------------------------------------------------------
c1, c2 = st.columns([1.15, 1])

with c1:
    st.subheader("Chart 1 — Demand vs. Coverage / Gap Delta")
    chart1_mode = st.selectbox(
        "Chart 1 View Mode",
        [
            "★ Recommended: Diverging Gap Delta Bars",
            "Side-by-Side Demand vs. Coverage Bars",
        ],
        index=0,
    )
    st.markdown(
        '<div class="method-note"><b>Method &amp; Insight:</b> Compares Industry Demand against Simulated Curriculum Coverage. '
        'Diverging bars highlight positive skill deficits (red) vs. well-covered surplus areas (green).</div>',
        unsafe_allow_html=True,
    )
    df_sorted = df_view.sort_values("Gap_Score", ascending=True)

    if chart1_mode.startswith("★"):
        bar_colors = ["#EF4444" if g > 0 else "#10B981" for g in df_sorted["Gap_Score"]]
        fig_c1 = go.Figure(
            go.Bar(
                x=df_sorted["Gap_Score"],
                y=df_sorted["Skill"],
                orientation="h",
                marker_color=bar_colors,
                customdata=np.stack(
                    [df_sorted["Industry_Demand"], df_sorted["Simulated_Coverage"], df_sorted["Domain"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{y}</b> (%{customdata[2]})<br>"
                    "Gap Score: %{x:+.1f}<br>"
                    "Industry Demand: %{customdata[0]:.1f}%<br>"
                    "Simulated Coverage: %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        )
        fig_c1.add_vline(x=0, line_width=1.5, line_color="rgba(148,163,184,0.6)")
    else:
        fig_c1 = go.Figure()
        fig_c1.add_trace(go.Bar(y=df_sorted["Skill"], x=df_sorted["Industry_Demand"], name="Industry Demand", orientation="h", marker_color="#EF4444"))
        fig_c1.add_trace(go.Bar(y=df_sorted["Skill"], x=df_sorted["Simulated_Coverage"], name="Simulated Coverage", orientation="h", marker_color="#38BDF8"))
        fig_c1.update_layout(barmode="group")

    fig_c1.update_layout(
        xaxis_title="Score (%)",
        yaxis_title="",
        height=460,
        margin=dict(l=10, r=15, t=15, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_c1, use_container_width=True)

with c2:
    st.subheader("Chart 2 — Multi-Dimensional Skill Profile")
    chart2_mode = st.selectbox(
        "Chart 2 View Mode",
        [
            "★ Recommended: Domain Radar / Spider Chart",
            "Domain-by-Metric Heatmap",
        ],
        index=0,
    )
    st.markdown(
        '<div class="method-note"><b>Method &amp; Insight:</b> Aggregates mean Industry Demand vs. Baseline and Simulated Curriculum '
        'across skill domains to expose structural curriculum imbalances.</div>',
        unsafe_allow_html=True,
    )
    dom_sum = (
        df_view.groupby("Domain", as_index=False)[["Industry_Demand", "Baseline_Coverage", "Simulated_Coverage"]]
        .mean()
        .round(1)
    )

    if chart2_mode.startswith("★"):
        fig_c2 = go.Figure()
        fig_c2.add_trace(
            go.Scatterpolar(
                r=dom_sum["Industry_Demand"], theta=dom_sum["Domain"], fill="toself",
                name="Industry Demand", line_color="#EF4444", fillcolor="rgba(239, 68, 68, 0.18)",
            )
        )
        fig_c2.add_trace(
            go.Scatterpolar(
                r=dom_sum["Baseline_Coverage"], theta=dom_sum["Domain"], fill="toself",
                name="Baseline Curriculum", line_color="#6366F1", fillcolor="rgba(99, 102, 241, 0.16)",
            )
        )
        if any(v > 0 for v in domain_boosts.values()):
            fig_c2.add_trace(
                go.Scatterpolar(
                    r=dom_sum["Simulated_Coverage"], theta=dom_sum["Domain"], fill="toself",
                    name="Simulated Curriculum", line_color="#10B981", fillcolor="rgba(16, 185, 129, 0.20)",
                )
            )
        fig_c2.update_layout(
            polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
            height=460,
            margin=dict(l=35, r=35, t=20, b=55),
            paper_bgcolor="rgba(0,0,0,0)",
        )
    else:
        hm_df = dom_sum.set_index("Domain")
        fig_c2 = px.imshow(
            hm_df, text_auto=True, color_continuous_scale="Blues", aspect="auto", height=460,
        )
        fig_c2.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=20, b=30))

    st.plotly_chart(fig_c2, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# CHART 3 — RANKED GAP & PRIORITY EXPLORER
# ---------------------------------------------------------
st.subheader("Chart 3 — Ranked Gap & Priority Explorer")
chart3_mode = st.selectbox(
    "Chart 3 View Mode",
    [
        "★ Recommended: Quadrant Scatter Matrix + Ranked Table",
        "Ranked Priority Table Only",
    ],
    index=0,
)
st.markdown(
    '<div class="method-note"><b>Method &amp; Insight:</b> Median-split Quadrant Matrix isolating '
    '<b>Critical Gaps</b> (top-left: high demand, low coverage) from <b>Well-Aligned</b> strengths (top-right), '
    'paired with an actionable syllabus recommendation table.</div>',
    unsafe_allow_html=True,
)

if chart3_mode.startswith("★"):
    color_map = {
        "Critical Gap (High Demand, Low Coverage)": "#EF4444",
        "Well-Aligned (High Demand, High Coverage)": "#10B981",
        "Over-Emphasized / Legacy": "#6366F1",
        "Niche / Low Priority": "#A855F7",
    }
    hover_cols = [c for c in ["Domain", "Role", "Track", "Gap_Score", "Industry_Tools"] if c in df_view.columns]
    fig_quad = px.scatter(
        df_view,
        x="Simulated_Coverage",
        y="Industry_Demand",
        color="Quadrant",
        size=df_view["Industry_Demand"].clip(lower=5),
        hover_name="Skill",
        hover_data=hover_cols,
        text="Skill",
        color_discrete_map=color_map,
        labels={"Simulated_Coverage": "Curriculum Coverage (%)", "Industry_Demand": "Industry Demand (%)"},
        height=450,
    )
    fig_quad.update_traces(textposition="top center", textfont=dict(size=10))
    fig_quad.add_vline(x=med_cov, line_dash="dash", line_color="gray", annotation_text="Median Coverage")
    fig_quad.add_hline(y=med_demand, line_dash="dash", line_color="gray", annotation_text="Median Demand")
    fig_quad.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_quad, use_container_width=True)

table_cols = [
    c
    for c in [
        "Skill",
        "Domain",
        "Role",
        "Industry_Demand",
        "Simulated_Coverage",
        "Gap_Score",
        "Quadrant",
        "Industry_Tools",
        "Suggested_Addition",
    ]
    if c in df_view.columns
]
render_glass_table(df_view[table_cols].sort_values("Gap_Score", ascending=False), max_height_px=340)
