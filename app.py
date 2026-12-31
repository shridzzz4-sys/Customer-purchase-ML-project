"""
Customer Purchase Behavior Analysis — Interactive 3D Dashboard
Run with:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --------------------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Purchase Behavior | 3D Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------------------
# THEME / CSS  (loaded from the separate style.css file next to this script)
# --------------------------------------------------------------------------------------
PRIMARY = "#7F5AF0"
ACCENT = "#2CB67D"
ACCENT2 = "#FF5E78"
BG_DARK = "#0F1021"
CARD = "#1A1B2E"


def load_css(path: str) -> str:
    """Read style.css and swap in the live color tokens defined above."""
    with open(path, "r", encoding="utf-8") as f:
        css = f.read()
    tokens = {
        "__PRIMARY__": PRIMARY,
        "__ACCENT__": ACCENT,
        "__ACCENT2__": ACCENT2,
        "__BG_DARK__": BG_DARK,
        "__CARD__": CARD,
    }
    for token, value in tokens.items():
        css = css.replace(token, value)
    return css


st.markdown(f"<style>{load_css('style.css')}</style>", unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark"
COLORSCALE = ["#2CB67D", "#FF5E78"]  # 0 = not purchased, 1 = purchased


# --------------------------------------------------------------------------------------
# DATA
# --------------------------------------------------------------------------------------
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    return df


@st.cache_resource
def train_model(X_train, y_train, n_estimators, max_depth):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth if max_depth > 0 else None,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


st.markdown(
    """
    <div class="hero">
        <h1>🛍️ Customer Purchase Behavior — 3D Analytics Studio</h1>
        <p>Explore, train and predict who clicks "Buy" — fully interactive, fully 3D.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 📂 Dataset")
    uploaded = st.file_uploader("Upload CSV (optional)", type=["csv"])
    if uploaded is not None:
        df = load_data(uploaded)
    else:
        df = load_data("Social_Network_Ads.csv")

    st.markdown("---")
    st.markdown("### 🎛️ Filters")
    gender_filter = st.multiselect(
        "Gender", options=sorted(df["Gender"].unique()), default=list(df["Gender"].unique())
    )
    age_range = st.slider(
        "Age range", int(df["Age"].min()), int(df["Age"].max()),
        (int(df["Age"].min()), int(df["Age"].max())),
    )
    salary_range = st.slider(
        "Estimated salary range",
        int(df["EstimatedSalary"].min()), int(df["EstimatedSalary"].max()),
        (int(df["EstimatedSalary"].min()), int(df["EstimatedSalary"].max())),
        step=1000,
    )

    st.markdown("---")
    st.markdown("### 🌲 Model settings")
    n_estimators = st.slider("Number of trees", 10, 300, 100, step=10)
    max_depth = st.slider("Max depth (0 = unlimited)", 0, 20, 0)
    test_size = st.slider("Test set size", 0.1, 0.4, 0.25, step=0.05)

# filter
mask = (
    df["Gender"].isin(gender_filter)
    & df["Age"].between(*age_range)
    & df["EstimatedSalary"].between(*salary_range)
)
fdf = df.loc[mask].copy()

if fdf.empty:
    st.warning("No rows match the current filters — widen them in the sidebar.")
    st.stop()

# encode
fdf["GenderCode"] = LabelEncoder().fit_transform(fdf["Gender"])  # Female=0, Male=1 (alpha order)
fdf["PurchasedLabel"] = fdf["Purchased"].map({0: "Not purchased", 1: "Purchased"})

# --------------------------------------------------------------------------------------
# TOP METRICS
# --------------------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(fdf):,}")
c2.metric("Purchase rate", f"{fdf['Purchased'].mean()*100:.1f}%")
c3.metric("Avg. age", f"{fdf['Age'].mean():.1f}")
c4.metric("Avg. salary", f"${fdf['EstimatedSalary'].mean():,.0f}")

tab_overview, tab_3d, tab_model, tab_predict = st.tabs(
    ["📊 Overview", "🧊 3D Explorer", "🌲 Model Training", "🔮 Predict"]
)

# --------------------------------------------------------------------------------------
# TAB 1 — OVERVIEW / EDA
# --------------------------------------------------------------------------------------
with tab_overview:
    colA, colB = st.columns(2)

    with colA:
        st.markdown("#### Age distribution")
        fig = px.histogram(
            fdf, x="Age", color="PurchasedLabel", nbins=25, marginal="box",
            color_discrete_sequence=COLORSCALE, template=PLOTLY_TEMPLATE,
            barmode="overlay", opacity=0.75,
        )
        fig.update_layout(legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    with colB:
        st.markdown("#### Estimated salary distribution")
        fig = px.histogram(
            fdf, x="EstimatedSalary", color="PurchasedLabel", nbins=25, marginal="box",
            color_discrete_sequence=COLORSCALE, template=PLOTLY_TEMPLATE,
            barmode="overlay", opacity=0.75,
        )
        fig.update_layout(legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    colC, colD = st.columns(2)
    with colC:
        st.markdown("#### Purchases by gender")
        gdf = fdf.groupby(["Gender", "PurchasedLabel"]).size().reset_index(name="Count")
        fig = px.bar(
            gdf, x="Gender", y="Count", color="PurchasedLabel", barmode="group",
            color_discrete_sequence=COLORSCALE, template=PLOTLY_TEMPLATE,
        )
        st.plotly_chart(fig, use_container_width=True)

    with colD:
        st.markdown("#### Correlation heatmap")
        corr = fdf[["Age", "EstimatedSalary", "GenderCode", "Purchased"]].corr()
        fig = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="Sunsetdark",
            template=PLOTLY_TEMPLATE, aspect="auto",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Raw data")
    st.dataframe(
        fdf[["User ID", "Gender", "Age", "EstimatedSalary", "Purchased"]],
        use_container_width=True, height=250,
    )

# --------------------------------------------------------------------------------------
# TAB 2 — 3D EXPLORER
# --------------------------------------------------------------------------------------
with tab_3d:
    st.markdown("#### 🧊 Age × Salary × Purchase — rotate, zoom, hover")
    fig3d = go.Figure()
    for val, name, color in [(0, "Not purchased", ACCENT), (1, "Purchased", ACCENT2)]:
        sub = fdf[fdf["Purchased"] == val]
        fig3d.add_trace(
            go.Scatter3d(
                x=sub["Age"], y=sub["EstimatedSalary"], z=sub["Purchased"] + np.random.uniform(-0.03, 0.03, len(sub)),
                mode="markers",
                name=name,
                marker=dict(
                    size=5,
                    color=color,
                    opacity=0.85,
                    line=dict(width=0.5, color="white"),
                ),
                text=sub["Gender"],
                hovertemplate="Age: %{x}<br>Salary: $%{y:,.0f}<br>Gender: %{text}<extra></extra>",
            )
        )
    fig3d.update_layout(
        template=PLOTLY_TEMPLATE,
        height=620,
        scene=dict(
            xaxis_title="Age",
            yaxis_title="Estimated Salary",
            zaxis_title="Purchased",
            xaxis=dict(backgroundcolor=BG_DARK, gridcolor="#30325a"),
            yaxis=dict(backgroundcolor=BG_DARK, gridcolor="#30325a"),
            zaxis=dict(backgroundcolor=BG_DARK, gridcolor="#30325a"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig3d, use_container_width=True)

    st.markdown("#### 🌈 3D Decision Surface (probability of purchase)")
    st.caption("Trained on the current filtered data — surface height/color = predicted purchase probability.")

    X_all = fdf[["Age", "EstimatedSalary", "GenderCode"]]
    y_all = fdf["Purchased"]
    if y_all.nunique() < 2:
        st.info("Need both classes (purchased & not) in the current filter to render a surface.")
    else:
        surf_model = RandomForestClassifier(n_estimators=150, random_state=42)
        surf_model.fit(X_all, y_all)

        age_grid = np.linspace(fdf["Age"].min(), fdf["Age"].max(), 40)
        sal_grid = np.linspace(fdf["EstimatedSalary"].min(), fdf["EstimatedSalary"].max(), 40)
        AG, SG = np.meshgrid(age_grid, sal_grid)
        grid_df = pd.DataFrame({
            "Age": AG.ravel(),
            "EstimatedSalary": SG.ravel(),
            "GenderCode": np.full(AG.size, fdf["GenderCode"].mode()[0]),
        })
        probs = surf_model.predict_proba(grid_df)[:, 1].reshape(AG.shape)

        fig_surf = go.Figure(
            data=[
                go.Surface(
                    x=AG, y=SG, z=probs,
                    colorscale="Sunsetdark",
                    opacity=0.92,
                    colorbar=dict(title="P(buy)"),
                )
            ]
        )
        fig_surf.add_trace(
            go.Scatter3d(
                x=fdf["Age"], y=fdf["EstimatedSalary"], z=fdf["Purchased"],
                mode="markers",
                marker=dict(size=3, color=fdf["Purchased"], colorscale=COLORSCALE, opacity=0.6),
                name="Actual customers",
            )
        )
        fig_surf.update_layout(
            template=PLOTLY_TEMPLATE,
            height=640,
            scene=dict(
                xaxis_title="Age",
                yaxis_title="Estimated Salary",
                zaxis_title="P(Purchase)",
                xaxis=dict(backgroundcolor=BG_DARK, gridcolor="#30325a"),
                yaxis=dict(backgroundcolor=BG_DARK, gridcolor="#30325a"),
                zaxis=dict(backgroundcolor=BG_DARK, gridcolor="#30325a"),
            ),
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_surf, use_container_width=True)

# --------------------------------------------------------------------------------------
# TAB 3 — MODEL TRAINING
# --------------------------------------------------------------------------------------
with tab_model:
    X = fdf[["Age", "EstimatedSalary", "GenderCode"]]
    y = fdf["Purchased"]

    if y.nunique() < 2:
        st.info("Need both classes present to train/evaluate — widen your filters.")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        model = train_model(X_train, y_train, n_estimators, max_depth)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        m1, m2, m3 = st.columns(3)
        m1.metric("Test accuracy", f"{acc*100:.1f}%")
        m2.metric("Train rows", f"{len(X_train):,}")
        m3.metric("Test rows", f"{len(X_test):,}")

        colL, colR = st.columns(2)
        with colL:
            st.markdown("#### Confusion matrix")
            cm = confusion_matrix(y_test, y_pred)
            fig_cm = px.imshow(
                cm, text_auto=True, color_continuous_scale="Sunsetdark",
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=["Not purchased", "Purchased"], y=["Not purchased", "Purchased"],
                template=PLOTLY_TEMPLATE,
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with colR:
            st.markdown("#### Feature importance")
            imp = pd.DataFrame({
                "Feature": ["Age", "EstimatedSalary", "GenderCode"],
                "Importance": model.feature_importances_,
            }).sort_values("Importance", ascending=True)
            fig_imp = px.bar(
                imp, x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale="Sunsetdark",
                template=PLOTLY_TEMPLATE,
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        with st.expander("📋 Full classification report"):
            st.code(classification_report(y_test, y_pred, target_names=["Not purchased", "Purchased"]))

        # stash trained model + columns for prediction tab
        st.session_state["model"] = model
        st.session_state["model_cols"] = list(X.columns)

# --------------------------------------------------------------------------------------
# TAB 4 — PREDICT
# --------------------------------------------------------------------------------------
with tab_predict:
    st.markdown("#### 🔮 Try a customer profile")
    p1, p2, p3 = st.columns(3)
    with p1:
        in_age = st.slider("Age", 18, 65, 30)
    with p2:
        in_salary = st.slider("Estimated salary ($)", 10000, 160000, 60000, step=1000)
    with p3:
        in_gender = st.selectbox("Gender", sorted(df["Gender"].unique()))

    gender_code = 1 if in_gender == "Male" else 0

    if "model" not in st.session_state:
        st.warning("Open the **🌲 Model Training** tab once first to train a model.")
    else:
        model = st.session_state["model"]
        row = pd.DataFrame([[in_age, in_salary, gender_code]], columns=st.session_state["model_cols"])
        proba = model.predict_proba(row)[0][1]
        pred = int(proba >= 0.5)

        colP1, colP2 = st.columns([1, 1.4])
        with colP1:
            if pred == 1:
                st.markdown(
                    f"""<div class="verdict-yes">
                        <h2>🟢 Likely to purchase</h2>
                        <h1 style="font-size:2.6rem;margin:0;">{proba*100:.1f}%</h1>
                        <p>probability of purchase</p>
                    </div>""",
                    unsafe_allow_html=True,
                )
                st.balloons()
            else:
                st.markdown(
                    f"""<div class="verdict-no">
                        <h2>🔴 Unlikely to purchase</h2>
                        <h1 style="font-size:2.6rem;margin:0;">{proba*100:.1f}%</h1>
                        <p>probability of purchase</p>
                    </div>""",
                    unsafe_allow_html=True,
                )

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=proba * 100,
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": ACCENT2 if pred else ACCENT},
                        "steps": [
                            {"range": [0, 50], "color": "#2CB67D33"},
                            {"range": [50, 100], "color": "#FF5E7833"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(template=PLOTLY_TEMPLATE, height=260, margin=dict(l=20, r=20, t=20, b=0))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with colP2:
            st.markdown("##### Where this customer sits in 3D space")
            fig_pred = go.Figure()
            for val, name, color in [(0, "Not purchased", ACCENT), (1, "Purchased", ACCENT2)]:
                sub = fdf[fdf["Purchased"] == val]
                fig_pred.add_trace(
                    go.Scatter3d(
                        x=sub["Age"], y=sub["EstimatedSalary"], z=sub["Purchased"],
                        mode="markers", name=name,
                        marker=dict(size=4, color=color, opacity=0.4),
                    )
                )
            fig_pred.add_trace(
                go.Scatter3d(
                    x=[in_age], y=[in_salary], z=[proba],
                    mode="markers", name="This customer",
                    marker=dict(size=14, color="white", symbol="diamond",
                                line=dict(width=2, color=ACCENT2 if pred else ACCENT)),
                )
            )
            fig_pred.update_layout(
                template=PLOTLY_TEMPLATE,
                height=480,
                scene=dict(
                    xaxis_title="Age", yaxis_title="Estimated Salary", zaxis_title="Purchased / P(buy)",
                    xaxis=dict(backgroundcolor=BG_DARK, gridcolor="#30325a"),
                    yaxis=dict(backgroundcolor=BG_DARK, gridcolor="#30325a"),
                    zaxis=dict(backgroundcolor=BG_DARK, gridcolor="#30325a"),
                ),
                margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_pred, use_container_width=True)

st.markdown(
    """
    <p style="text-align:center;color:#6b6d99;margin-top:10px;font-size:0.8rem;">
    Built with Streamlit + Plotly · Random Forest Classifier
    </p>
    """,
    unsafe_allow_html=True,
)
