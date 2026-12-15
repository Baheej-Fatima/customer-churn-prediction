import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Churn Galaxy", page_icon="🌌", layout="wide")

NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
LITE_COLS = ["Contract", "tenure", "MonthlyCharges", "InternetService", "PaymentMethod",
             "TechSupport", "OnlineSecurity"]
CAT_COLS = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"]

PALETTE = ["#7aa2ff", "#ff5fa2", "#b388ff", "#5ce1e6", "#ffd166"]
CHURN_COLORS = {"Stayed": "#7aa2ff", "Churned": "#ff5fa2"}


# ====================== GALAXY THEME ======================
@st.cache_data
def galaxy_css() -> str:
    rnd = random.Random(7)
    tints = ["#ffffff", "#ffffff", "#cfe0ff", "#ffd9ec", "#e2d4ff"]

    def shadows(n):
        return ",".join(f"{rnd.randint(0, 2600)}px {rnd.randint(0, 2000)}px {rnd.choice(tints)}" for _ in range(n))

    layers = ""
    for name, n, size, dur, extra in [("s1", 450, 1, 160, ""), ("s2", 180, 2, 110, ""),
                                      ("s3", 70, 3, 70, ",twinkle 4s ease-in-out infinite alternate")]:
        sh = shadows(n)
        layers += (f".{name}{{width:{size}px;height:{size}px;box-shadow:{sh};"
                   f"animation:drift {dur}s linear infinite{extra}}}"
                   f".{name}::after{{content:'';position:absolute;top:2000px;width:{size}px;height:{size}px;box-shadow:{sh}}}")

    css = f"""
<style>
.stApp{{background:
  radial-gradient(ellipse at 15% 10%, rgba(88,40,170,.55) 0%, transparent 45%),
  radial-gradient(ellipse at 85% 85%, rgba(20,70,160,.50) 0%, transparent 45%),
  radial-gradient(ellipse at 60% 30%, rgba(190,60,140,.22) 0%, transparent 40%),
  #05030f;background-attachment:fixed;color:#eae6ff}}
[data-testid="stHeader"]{{background:transparent}}
.block-container{{position:relative;z-index:2;padding-top:2.5rem}}
.stars{{position:fixed;top:0;left:0;background:transparent;z-index:0;pointer-events:none}}
{layers}
@keyframes drift{{to{{transform:translateY(-2000px)}}}}
@keyframes twinkle{{from{{opacity:.35}}to{{opacity:1}}}}
.galaxy{{position:fixed;inset:-35%;z-index:0;pointer-events:none;filter:blur(35px);
  background:linear-gradient(115deg,transparent 36%,rgba(120,90,255,.16) 43%,rgba(255,160,220,.20) 50%,rgba(90,170,255,.15) 57%,transparent 64%);
  animation:sway 45s ease-in-out infinite alternate}}
.core{{position:fixed;left:30%;top:25%;width:55vw;height:55vw;z-index:0;pointer-events:none;
  background:radial-gradient(circle,rgba(255,220,250,.10) 0%,transparent 60%);animation:pulse 12s ease-in-out infinite alternate}}
@keyframes sway{{from{{transform:rotate(-5deg) translateX(-4%) scale(1)}}to{{transform:rotate(5deg) translateX(4%) scale(1.12)}}}}
@keyframes pulse{{from{{transform:scale(.85);opacity:.5}}to{{transform:scale(1.15);opacity:1}}}}
.shoot{{position:fixed;top:-8%;width:2px;height:130px;z-index:0;pointer-events:none;opacity:0;
  background:linear-gradient(to bottom,rgba(255,255,255,0),#fff);transform:rotate(45deg);animation:shoot 10s linear infinite}}
@keyframes shoot{{0%{{opacity:0;transform:translate(0,0) rotate(45deg)}}2%{{opacity:1}}10%{{opacity:0;transform:translate(-650px,650px) rotate(45deg)}}100%{{opacity:0}}}}

h1,h2,h3{{color:#eae6ff;letter-spacing:.3px}}
h1{{background:linear-gradient(90deg,#8fb4ff,#c9a4ff,#ff8ec7);-webkit-background-clip:text;background-clip:text;
  -webkit-text-fill-color:transparent;font-weight:800;filter:drop-shadow(0 0 14px rgba(160,120,255,.45))}}
p,li,label,[data-testid="stCaptionContainer"]{{color:#d9d3f5}}
.hero{{text-align:center;padding:34px 10px 26px}}
.hero .tag{{letter-spacing:6px;font-size:.8rem;color:#9fb4ff;text-transform:uppercase}}
.hero h1{{font-size:4.2rem;margin:.1em 0;line-height:1.05}}
.hero p{{font-size:1.15rem;max-width:720px;margin:0 auto;color:#cfc8f0}}

[data-testid="stSidebar"]{{background:rgba(8,5,25,.72);backdrop-filter:blur(14px);border-right:1px solid rgba(160,140,255,.2)}}
[data-testid="stMetric"],[data-testid="stForm"],[data-testid="stExpander"],.glass{{
  background:rgba(22,14,56,.55);border:1px solid rgba(160,140,255,.25);border-radius:18px;padding:16px 18px;
  backdrop-filter:blur(10px);box-shadow:0 0 28px rgba(110,80,255,.14);transition:all .25s ease}}
[data-testid="stMetric"]:hover,.glass:hover{{transform:translateY(-3px);box-shadow:0 0 34px rgba(255,120,200,.28);border-color:rgba(255,140,210,.5)}}
[data-testid="stMetricValue"]{{background:linear-gradient(90deg,#8fb4ff,#ff8ec7);-webkit-background-clip:text;background-clip:text;
  -webkit-text-fill-color:transparent;font-weight:800}}
[data-testid="stMetricLabel"] p{{color:#b8b0e8}}
.glass h3{{margin:0 0 4px}}
.big{{font-size:1.6rem;font-weight:800;background:linear-gradient(90deg,#8fb4ff,#ff8ec7);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}}

button[kind="primary"],button[kind="primaryFormSubmit"],[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primaryFormSubmit"],
.stDownloadButton button,[data-testid="stBaseButton-secondary"]{{
  background:linear-gradient(90deg,#6d5dfc,#c04fd6,#ff5fa2)!important;color:#fff!important;border:0!important;border-radius:12px!important;
  font-weight:700;box-shadow:0 0 18px rgba(170,90,255,.45);transition:all .2s ease}}
button[kind="primary"]:hover,button[kind="primaryFormSubmit"]:hover,[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover,.stDownloadButton button:hover{{transform:translateY(-2px);box-shadow:0 0 30px rgba(255,100,200,.6)}}

[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],.stNumberInput input{{
  background:rgba(255,255,255,.06)!important;border-color:rgba(160,140,255,.28)!important;border-radius:10px!important;color:#eae6ff!important}}
.stTabs [data-baseweb="tab-list"]{{gap:6px}}
.stTabs [data-baseweb="tab"]{{background:rgba(255,255,255,.04);border-radius:10px 10px 0 0;padding:8px 18px}}
.stTabs [aria-selected="true"]{{background:rgba(150,110,255,.25)}}
[data-testid="stAlert"]{{background:rgba(22,14,56,.6);border:1px solid rgba(160,140,255,.25);border-radius:14px}}
[data-testid="stPlotlyChart"]{{background:rgba(14,9,40,.35);border:1px solid rgba(160,140,255,.15);border-radius:18px;padding:6px}}
</style>
<div class="galaxy"></div><div class="core"></div>
<div class="stars s1"></div><div class="stars s2"></div><div class="stars s3"></div>
<div class="shoot" style="left:25%;animation-delay:2s"></div>
<div class="shoot" style="left:60%;animation-delay:6s;animation-duration:14s"></div>
<div class="shoot" style="left:90%;animation-delay:10s;animation-duration:12s"></div>
"""
    return "\n".join(line for line in css.splitlines() if line.strip())


st.markdown(galaxy_css(), unsafe_allow_html=True)


def show(fig, scene=False):
    """Render a plotly figure with the galaxy look."""
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      colorway=PALETTE, font=dict(color="#e8e4ff"), margin=dict(t=60, l=10, r=10, b=10),
                      title_font_size=18, legend_title_text="")
    if scene:
        ax = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(160,140,255,.18)", showbackground=False)
        fig.update_layout(scene=dict(xaxis=ax, yaxis=ax, zaxis=ax), height=520)
    else:
        fig.update_xaxes(gridcolor="rgba(160,140,255,.12)")
        fig.update_yaxes(gridcolor="rgba(160,140,255,.12)")
    st.plotly_chart(fig, theme=None)


# ====================== DATA & MODEL ======================
@st.cache_resource
def load_models():
    info = json.load(open(BASE / "models" / "churn_model_lite_info.json"))
    return (joblib.load(BASE / "models" / "churn_model_lite.pkl"),
            joblib.load(BASE / "models" / "clustering_scaler.pkl"),
            info["features"], info["metrics"])


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "data" / "clean_with_clusters.csv")


@st.cache_data
def load_comparison():
    return pd.read_csv(BASE / "data" / "model_comparison.csv")


MODEL, CL_SCALER, FEATURES, LITE_METRICS = load_models()
df = load_data()
df["ChurnLabel"] = df["Churn"].map({0: "Stayed", 1: "Churned"})

# segment centres (scaled space) -> assign a segment to new customers
_scaled = pd.DataFrame(CL_SCALER.transform(df[NUM]), columns=NUM)
CENTROIDS = _scaled.groupby(df["cluster"]).mean()
CLUSTER_NAMES = df.drop_duplicates("cluster").set_index("cluster")["cluster_name"].to_dict()
SEG_CHURN = df.groupby("cluster_name")["Churn"].mean().to_dict()


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean user input and estimate total charges (needed only for the segment)."""
    raw = raw.copy()
    no_net = raw["InternetService"] == "No"
    raw.loc[no_net, ["TechSupport", "OnlineSecurity"]] = "No internet service"
    raw["TotalCharges"] = raw["tenure"] * raw["MonthlyCharges"]
    return raw


def predict(raw: pd.DataFrame):
    raw = prepare(raw)
    enc = pd.get_dummies(raw[CAT_COLS], dtype=int).join(raw[["tenure", "MonthlyCharges"]].astype(float))
    prob = MODEL.predict_proba(enc.reindex(columns=FEATURES, fill_value=0))[:, 1]
    X = CL_SCALER.transform(raw[NUM])
    dist = np.linalg.norm(X[:, None, :] - CENTROIDS.values[None, :, :], axis=2)
    seg = pd.Series(CENTROIDS.index[dist.argmin(axis=1)]).map(CLUSTER_NAMES)
    return prob, seg


def gauge(p):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(color="#fff", size=46)),
        gauge=dict(axis=dict(range=[0, 100], tickcolor="#9fb4ff"),
                   bar=dict(color="#ff5fa2" if p >= .5 else "#7aa2ff"), bgcolor="rgba(255,255,255,.05)",
                   borderwidth=0,
                   steps=[dict(range=[0, 50], color="rgba(122,162,255,.18)"),
                          dict(range=[50, 100], color="rgba(255,95,162,.18)")])))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e8e4ff"), height=260,
                      margin=dict(t=30, b=0, l=20, r=20))
    st.plotly_chart(fig, theme=None)



ABOUT_CSS = """<style>
.pipe{position:relative;margin-top:8px}
.pipe .line{position:absolute;left:10%;right:10%;top:22px;height:2px;background:linear-gradient(90deg,#7aa2ff,#b388ff,#ff5fa2)}
.pipe .row{display:flex;flex-wrap:wrap;gap:16px;position:relative}
.stage{flex:1;min-width:190px;text-align:center}
.node{position:relative;margin:0 auto 16px;width:46px;height:46px;border-radius:50%;color:#05030f;font-weight:800;font-size:20px;line-height:46px;
  animation:nodepulse 2.4s ease-out infinite}
@keyframes nodepulse{from{box-shadow:0 0 0 0 rgba(255,95,162,.55)}to{box-shadow:0 0 0 14px rgba(255,95,162,0)}}
.stage .glass{min-height:290px;box-sizing:border-box}
.stage h3{margin:10px 0 8px;font-size:1.35rem}
.stage p{margin:0;font-size:.93rem;line-height:1.6;color:#c4bde8}
.bigstat{font-size:2.6rem;font-weight:800;line-height:1.1}
.chip{display:inline-block;margin:0 8px 8px 0;padding:6px 14px;border-radius:999px;border:1px solid rgba(160,140,255,.35);
  background:rgba(255,255,255,.05);font-size:.9rem;color:#dcd6fa}
.flow{display:flex;align-items:center;gap:10px;margin-bottom:10px;flex-wrap:wrap}
.flow .arrow{color:#ff8ec7}
@media (max-width:820px){.pipe .line{display:none}}
</style>"""

STAGE_ICONS = {
 "data": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
 "eda": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
 "seg": '<circle cx="7" cy="8" r="3"/><circle cx="17" cy="7" r="2.5"/><circle cx="14" cy="17" r="3.5"/>',
 "model": '<circle cx="5" cy="12" r="2"/><circle cx="19" cy="5" r="2"/><circle cx="19" cy="19" r="2"/><path d="M7 12h4l6-6M11 12l6 6"/>',
 "app": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M8 14h4"/>',
}


def stage_html(n, color, icon, title, text):
    return (f'<div class="stage"><div class="node" style="background:{color};animation-delay:{(n - 1) * .4}s">{n}</div>'
            f'<div class="glass"><svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.6" '
            f'stroke-linecap="round" aria-hidden="true">{STAGE_ICONS[icon]}</svg><h3>{title}</h3><p>{text}</p></div></div>')


# ====================== NAVIGATION ======================
P_HOME, P_ABOUT, P_EXPLORE, P_SEG, P_MODEL, P_PRED = ("🌌 Overview", "📖 About Project", "🔭 Explore Data",
                                                      "✨ Customer Segments", "🛰️ Model Performance", "🚀 Predict Churn")

SIDEBAR_CSS = """<style>
[data-testid="stSidebar"]>div:first-child{padding-top:1rem}
.brand{display:flex;align-items:center;gap:12px;padding:6px 4px 18px;border-bottom:1px solid rgba(160,140,255,.22);margin-bottom:16px}
.brand .logo{width:46px;height:46px;border-radius:14px;display:flex;align-items:center;justify-content:center;
  background:linear-gradient(135deg,#6d5dfc,#c04fd6,#ff5fa2);box-shadow:0 0 22px rgba(170,90,255,.55)}
.brand .name{font-size:1.35rem;font-weight:800;line-height:1.1;background:linear-gradient(90deg,#8fb4ff,#ff8ec7);
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.brand .sub{font-size:.78rem;color:#a79fd8;letter-spacing:.4px}
.menu-label{font-size:.72rem;letter-spacing:3px;color:#8f86c8;text-transform:uppercase;margin:4px 0 8px 4px}
[data-testid="stSidebar"] [role="radiogroup"]{gap:8px}
[data-testid="stSidebar"] [role="radiogroup"]>label{width:100%;box-sizing:border-box;padding:11px 14px;border-radius:12px;cursor:pointer;
  background:rgba(255,255,255,.04);border:1px solid rgba(160,140,255,.18);transition:all .2s ease}
[data-testid="stSidebar"] [role="radiogroup"]>label>div:first-child:not(:has([data-testid="stMarkdownContainer"])){display:none}
[data-testid="stSidebar"] [role="radiogroup"]>label:hover{background:rgba(150,110,255,.2);transform:translateX(4px);border-color:rgba(190,150,255,.55)}
[data-testid="stSidebar"] [role="radiogroup"]>label:has(input:checked){
  background:linear-gradient(90deg,rgba(109,93,252,.6),rgba(255,95,162,.38));border-color:rgba(255,140,210,.75);box-shadow:0 0 18px rgba(170,90,255,.45)}
[data-testid="stSidebar"] [role="radiogroup"]>label p{margin:0;font-size:1rem;font-weight:600;color:#eae6ff}
.side-stats{display:flex;gap:10px;margin-top:22px}
.side-stats .glass{flex:1;padding:12px 10px;text-align:center;border-radius:14px}
.side-stats .v{font-size:1.2rem;font-weight:800;background:linear-gradient(90deg,#8fb4ff,#ff8ec7);-webkit-background-clip:text;
  background-clip:text;-webkit-text-fill-color:transparent}
.side-stats .l{font-size:.72rem;color:#a79fd8}
.side-badge{margin-top:12px;padding:10px 12px;border-radius:12px;font-size:.78rem;color:#c4bde8;text-align:center;
  border:1px dashed rgba(160,140,255,.35);background:rgba(255,255,255,.03)}
</style>"""

st.sidebar.markdown(SIDEBAR_CSS + """<div class="brand"><div class="logo">
<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" aria-hidden="true">
<circle cx="12" cy="12" r="2.2" fill="#fff"/><ellipse cx="12" cy="12" rx="10" ry="4.2" transform="rotate(-30 12 12)"/>
<ellipse cx="12" cy="12" rx="10" ry="4.2" transform="rotate(30 12 12)" opacity=".6"/></svg></div>
<div><div class="name">Churn Galaxy</div><div class="sub">Customer churn intelligence</div></div></div>
<div class="menu-label">Menu</div>""", unsafe_allow_html=True)
page = st.sidebar.radio("Navigate", [P_HOME, P_ABOUT, P_EXPLORE, P_SEG, P_MODEL, P_PRED], label_visibility="collapsed")
st.sidebar.markdown(f"""<div class="side-stats">
<div class="glass"><div class="v">{len(df):,}</div><div class="l">customers</div></div>
<div class="glass"><div class="v">{df['Churn'].mean():.1%}</div><div class="l">churn rate</div></div></div>
<div class="side-badge">Model · Logistic Regression<br>ROC-AUC {LITE_METRICS['AUC']:.3f}</div>""", unsafe_allow_html=True)

# ====================== PAGES ======================
if page == P_HOME:
    st.markdown("""<div class="hero"><div class="tag">✦ Customer Intelligence ✦</div>
<h1>Churn Galaxy</h1>
<p>Navigate the universe of your customers — spot who is about to drift away, understand every segment, and predict churn before it happens.</p></div>""",
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Churn rate", f"{df['Churn'].mean():.1%}")
    c3.metric("Avg tenure", f"{df['tenure'].mean():.0f} months")
    c4.metric("Avg monthly charge", f"${df['MonthlyCharges'].mean():.2f}")
    left, right = st.columns(2)
    with left:
        show(px.pie(df, names="ChurnLabel", hole=0.55, title="Churn distribution",
                    color="ChurnLabel", color_discrete_map=CHURN_COLORS))
    with right:
        show(px.histogram(df, x="Contract", color="ChurnLabel", barmode="group", title="Churn by contract",
                          color_discrete_map=CHURN_COLORS))
    st.info("Use the menu on the left to explore the data, see segments, review models, or launch a prediction 🚀")

elif page == P_EXPLORE:
    st.title("🔭 Explore Data")
    f1, f2, f3 = st.columns(3)
    contract = f1.multiselect("Contract", df["Contract"].unique(), default=list(df["Contract"].unique()))
    internet = f2.multiselect("Internet service", df["InternetService"].unique(), default=list(df["InternetService"].unique()))
    churn = f3.multiselect("Churn", ["Stayed", "Churned"], default=["Stayed", "Churned"])
    view = df[df["Contract"].isin(contract) & df["InternetService"].isin(internet) & df["ChurnLabel"].isin(churn)]
    st.caption(f"{len(view):,} customers in view")
    st.dataframe(view.drop(columns="ChurnLabel"), height=300)
    a, b = st.columns(2)
    with a:
        show(px.histogram(view, x="tenure", color="ChurnLabel", nbins=36, barmode="overlay", opacity=0.75,
                          title="Tenure distribution", color_discrete_map=CHURN_COLORS))
    with b:
        show(px.box(view, x="ChurnLabel", y="MonthlyCharges", color="ChurnLabel",
                    title="Monthly charges by churn", color_discrete_map=CHURN_COLORS))
    cat = st.selectbox("Churn rate by category", ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                                                    "OnlineSecurity", "PaperlessBilling", "gender", "Partner", "Dependents"])
    rate = view.groupby(cat)["Churn"].mean().reset_index()
    show(px.bar(rate, x=cat, y="Churn", title=f"Churn rate by {cat}", text_auto=".0%",
                color="Churn", color_continuous_scale=["#7aa2ff", "#b388ff", "#ff5fa2"]))

elif page == P_SEG:
    st.title("✨ Customer Segments")
    st.write("Customers were grouped with K-Means on tenure, monthly charges and total charges. Drag the 3D galaxy to rotate it.")
    show(px.scatter_3d(df.sample(1800, random_state=1), x="tenure", y="MonthlyCharges", z="TotalCharges",
                       color="cluster_name", opacity=0.85, title="The customer galaxy"), scene=True)
    summary = df.groupby("cluster_name").agg(Customers=("Churn", "size"), AvgTenure=("tenure", "mean"),
                                             AvgMonthly=("MonthlyCharges", "mean"),
                                             AvgTotal=("TotalCharges", "mean"),
                                             ChurnRate=("Churn", "mean")).round(2).reset_index()
    cols = st.columns(len(summary))
    for col, (_, r) in zip(cols, summary.iterrows()):
        col.markdown(f"""<div class="glass"><h3>{r.cluster_name}</h3><div class="big">{r.ChurnRate:.0%} churn</div>
<p>{int(r.Customers):,} customers<br>{r.AvgTenure:.0f} months avg tenure<br>${r.AvgMonthly:.0f}/mo avg bill</p></div>""",
                     unsafe_allow_html=True)
    st.write("")
    show(px.bar(summary, x="cluster_name", y="ChurnRate", text_auto=".0%", title="Churn rate by segment",
                color="cluster_name"))
    with st.expander("Clustering diagnostics (from your notebook)"):
        img = BASE / "data" / "figures" / "elbow_silhouette_curve.png"
        if img.exists():
            st.image(str(img))

elif page == P_MODEL:
    st.title("🛰️ Model Performance")
    comp = load_comparison()
    st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns[2:]}), hide_index=True)
    long = comp.melt(id_vars=["Dataset", "Model"], var_name="Metric", value_name="Score")
    metric = st.selectbox("Metric", list(comp.columns[2:]), index=3)
    show(px.bar(long[long["Metric"] == metric], x="Model", y="Score", color="Dataset",
                barmode="group", text_auto=".3f", title=metric))
    st.success("**Model used on the Predict page: Logistic Regression**, trained on the 7 inputs shown there "
               "(contract, tenure, monthly charges, internet service, payment method, tech support, online security).")
    m = LITE_METRICS
    st.write(f"Accuracy **{m['Accuracy']:.1%}** · Recall **{m['Recall']:.1%}** · F1 **{m['F1']:.3f}** · ROC-AUC **{m['AUC']:.3f}** "
             "— within about 0.01 of the full 19-feature model (AUC 0.841).")

elif page == P_ABOUT:
    n_cust, churn_rate = len(df), df["Churn"].mean()
    mtm = df[df["Contract"] == "Month-to-month"]["Churn"].mean()
    echeck = df[df["PaymentMethod"] == "Electronic check"]["Churn"].mean()
    first_year = df[df["tenure"] <= 12]["Churn"].mean()
    n_seg = df["cluster_name"].nunique()
    seg_names = df.groupby("cluster")["cluster_name"].first().tolist()
    st.markdown(ABOUT_CSS, unsafe_allow_html=True)
    st.markdown(f"""<div class="hero"><div class="tag">✦ About the project ✦</div>
<h1>From raw data to a live prediction</h1>
<p>Churn Galaxy follows {n_cust:,} telecom customers through five stages: understanding them, grouping them, and predicting who is about to leave.</p></div>""",
                unsafe_allow_html=True)
    stages = [
        (1, "#7aa2ff", "data", "Data",
         f"Telco customer records: {n_cust:,} customers and 19 features covering contract, services and billing. Cleaned and encoded for modelling."),
        (2, "#8f9bff", "eda", "Exploration",
         f"Overall churn is {churn_rate:.1%}. Month-to-month contracts ({mtm:.0%}), electronic-check payers ({echeck:.0%}) and first-year customers ({first_year:.0%}) leave the most."),
        (3, "#b388ff", "seg", "Segmentation",
         f"K-Means on tenure and charges finds {n_seg} groups: " + ", ".join(seg_names[:-1]) + f" and {seg_names[-1]}."),
        (4, "#d97fd0", "model", "Modelling",
         f"Logistic Regression, Decision Tree and Random Forest compared. Logistic Regression catches the most churners (recall ~{LITE_METRICS['Recall']:.0%})."),
        (5, "#ff5fa2", "app", "App",
         "A Streamlit app turns the model into a tool: enter seven details and get a churn probability and customer segment."),
    ]
    st.markdown('<div class="pipe"><div class="line"></div><div class="row">' +
                "".join(stage_html(*x) for x in stages) + "</div></div>", unsafe_allow_html=True)

    st.subheader("Results at a glance")
    cols = st.columns(4)
    for col, (val, label) in zip(cols, [(f"{n_cust:,}", "customers analysed"), (str(n_seg), "customer segments found"),
                                         (f"{LITE_METRICS['Recall']:.0%}", "of churners caught (recall)"),
                                         (f"{LITE_METRICS['AUC']:.3f}", "ROC-AUC with only 7 inputs")]):
        col.markdown(f'<div class="glass"><div class="big bigstat">{val}</div><p>{label}</p></div>', unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2)
    left.markdown("""<div class="glass"><h3>Built with</h3>
<span class="chip">Python</span><span class="chip">pandas</span><span class="chip">scikit-learn</span><span class="chip">Streamlit</span><span class="chip">Plotly</span><span class="chip">joblib</span>
<p>The model uses seven inputs on purpose: contract, tenure, monthly charges, internet service, payment method, tech support and online security. It gives up under one point of accuracy compared with all 19 features.</p></div>""",
                  unsafe_allow_html=True)
    right.markdown("""<div class="glass"><h3>How the pieces connect</h3>
<div class="flow"><span class="chip">cleaned_dataset.csv</span><span class="arrow">→</span><span class="chip">train_lite_model.py</span></div>
<div class="flow"><span class="chip">train_lite_model.py</span><span class="arrow">→</span><span class="chip">models/*.pkl</span></div>
<div class="flow"><span class="chip">models/*.pkl</span><span class="arrow">→</span><span class="chip">app.py</span></div></div>""",
                   unsafe_allow_html=True)

elif page == P_PRED:
    st.title("🚀 Predict Churn")
    tab1, tab2 = st.tabs(["Single customer", "Upload CSV (many customers)"])

    with tab1:
        with st.form("customer"):
            c1, c2 = st.columns(2)
            with c1:
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                tenure = st.number_input("Tenure (months)", 0, 72, 12)
                monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0, step=1.0)
                internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
            with c2:
                payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                          "Bank transfer (automatic)", "Credit card (automatic)"])
                support = st.selectbox("Tech support", ["No", "Yes"])
                security = st.selectbox("Online security", ["No", "Yes"])
                st.caption("Tech support / online security are ignored if the customer has no internet service.")
            go_btn = st.form_submit_button("🚀 Launch prediction", type="primary")

        if go_btn:
            row = pd.DataFrame([{"Contract": contract, "tenure": tenure, "MonthlyCharges": monthly,
                                 "InternetService": internet, "PaymentMethod": payment,
                                 "TechSupport": support, "OnlineSecurity": security}])
            prob, seg = predict(row)
            p, segname = float(prob[0]), seg.iloc[0]
            st.divider()
            r1, r2 = st.columns([3, 2])
            with r1:
                gauge(p)
            with r2:
                verdict = "⚠️ High churn risk" if p >= 0.5 else "✅ Low churn risk"
                st.markdown(f"""<div class="glass"><h3>{verdict}</h3>
<p>Customer segment</p><div class="big">{segname}</div>
<p>Customers in this segment churn at {SEG_CHURN[segname]:.0%} on average.</p></div>""", unsafe_allow_html=True)

    with tab2:
        st.write("Upload a CSV with these columns (extra columns such as customerID are ignored):")
        st.code(", ".join(LITE_COLS))
        st.download_button("Download sample template", df[LITE_COLS].head(5).to_csv(index=False), "template.csv", "text/csv")
        up = st.file_uploader("Customer CSV", type="csv")
        if up:
            new = pd.read_csv(up)
            missing = [c for c in LITE_COLS if c not in new.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            else:
                prob, seg = predict(new[LITE_COLS])
                out = new.copy()
                out["ChurnProbability"] = prob.round(3)
                out["Risk"] = np.where(prob >= 0.5, "High", "Low")
                out["Segment"] = seg.values
                st.metric("High-risk customers", f"{(out['Risk'] == 'High').sum()} of {len(out)}")
                st.dataframe(out.sort_values("ChurnProbability", ascending=False))
                st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")