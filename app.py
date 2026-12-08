"""Streamlit interface. Run with: streamlit run app.py"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import segmentation as seg

st.set_page_config(page_title="Customer Segmentation with K-Means", page_icon="🛍️", layout="wide")
st.markdown("""<style>
.block-container{max-width:1150px;padding-top:3.5rem}
[data-testid="stMetric"]{background:#EEF4F5;padding:14px 18px;border-radius:8px}
</style>""", unsafe_allow_html=True)

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
          "#56B4E9", "#7A5195", "#8C564B", "#555555", "#A6A600"]
ACTIONS = {
    "High income, high spending": "High-value customers. Offer VIP loyalty rewards and early access.",
    "High income, low spending": "Room to grow. Run targeted campaigns for premium products.",
    "Low income, high spending": "Active shoppers. Use points and affordable bundles to retain them.",
    "Low income, low spending": "Budget customers. Send discounts on everyday items.",
    "Average customers": "Core audience. Use personalised offers to increase visits.",
}


@st.cache_data
def run_elbow(X):
    return seg.elbow(X)


@st.cache_data
def run_cluster(X, k):
    return seg.cluster(X, k)


def show(fig, x_title, y_title):
    fig.update_layout(template="plotly_white", height=520, xaxis_title=x_title, yaxis_title=y_title,
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, theme=None)


# Sidebar: navigation and data source
st.sidebar.title("Customer Segmentation")
page = st.sidebar.radio("Section", ["Project overview", "Dataset explorer", "Elbow method",
                                    "K-Means clustering", "Customer segments", "Business insights"])
upload = st.sidebar.file_uploader("Use another CSV (optional)", type="csv")
try:
    df = pd.read_csv(upload or Path(__file__).parent / "Mall_Customers.csv")
    X, income, spending = seg.prepare_features(df)
except Exception as error:
    st.error(f"Could not use this file. {error} Remove it in the sidebar to return to the original dataset.")
    st.stop()
st.sidebar.caption(f"Data: {upload.name if upload else 'Mall_Customers.csv (original)'}")

curve = run_elbow(X)
st.session_state.setdefault("k", seg.PROJECT_K)
k = min(st.session_state.k, len(curve))

st.title("Customer Segmentation with K-Means" if page == "Project overview" else page)

if page == "Project overview":
    st.write("Customer segmentation divides customers into groups with similar behaviour, so a business "
             "can treat each group differently. **Our objective** is to group mall customers by their "
             "annual income and spending score using K-Means, an unsupervised learning algorithm.")
    a, b, c = st.columns(3)
    a.metric("Customers", len(df))
    b.metric("Features used", 2)
    c.metric("Clusters selected", seg.PROJECT_K)
    st.subheader("The data")
    # Escape "$" so Streamlit does not read "(k$)" as the start of a maths formula
    text = (f"The dataset has {df.shape[1]} columns: {', '.join(df.columns)}. Clustering uses only "
            f"**{income}** and **{spending}**. The spending score describes shopping behaviour; "
            "it is not an amount of money.")
    st.write(text.replace("$", "\\$"))
    st.subheader("How K-Means works")
    st.markdown("1. Choose K, the number of groups.\n2. Place K starting centres (centroids).\n"
                "3. Assign each customer to the nearest centroid.\n4. Move each centroid to the average "
                "of its customers.\n5. Repeat until the groups stop changing.")

elif page == "Dataset explorer":
    a, b, c = st.columns(3)
    a.metric("Customers", len(df))
    b.metric("Columns", df.shape[1])
    c.metric("Missing values", int(df.isna().sum().sum()))
    st.dataframe(df, hide_index=True, height=360)
    st.subheader("Column information")
    st.dataframe(pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str).values,
                               "Non-missing": df.count().values, "Missing": df.isna().sum().values}),
                 hide_index=True)
    st.subheader("Descriptive statistics")
    st.dataframe(df.describe().round(2))
    if len(X) < len(df):
        st.warning(f"{len(df) - len(X)} rows with missing income or spending are left out of clustering.")

elif page == "Elbow method":
    st.write("Inertia (also called WCSS) is the total squared distance between customers and their "
             "centroid. It falls as K grows, so we look for the bend where extra clusters stop helping much.")
    fig = go.Figure(go.Scatter(x=curve.K, y=curve.Inertia, mode="lines+markers+text",
                               text=[f"{v:,.0f}" for v in curve.Inertia], textposition="top right",
                               line=dict(color="#0F6E78", width=3), marker=dict(size=9), name="Inertia"))
    five = curve.Inertia.iloc[seg.PROJECT_K - 1]
    fig.add_trace(go.Scatter(x=[seg.PROJECT_K], y=[five], mode="markers", name="Selected K = 5",
                             marker=dict(size=22, color="#D55E00", symbol="circle-open", line_width=4)))
    fig.update_xaxes(dtick=1)
    show(fig, "Number of clusters (K)", "Inertia (WCSS)")
    drop = -curve.Inertia.pct_change() * 100
    if not upload and len(curve) > seg.PROJECT_K:
        st.success(f"We selected K = 5. Going from 4 to 5 clusters lowers inertia by {drop.iloc[4]:.1f}%, "
                   f"but going from 5 to 6 lowers it by only {drop.iloc[5]:.1f}%.")
    else:
        st.info("K = 5 was selected for the original dataset. Check whether this curve bends at the same place.")
    st.dataframe(curve.assign(**{"Drop from previous K (%)": drop}).round(1), hide_index=True)

else:
    if page == "K-Means clustering":
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        st.session_state.setdefault("slider", k)
        chosen = left.slider("Number of clusters (K)", 2, len(curve), key="slider")
        if right.button("Run Clustering", type="primary", width="stretch"):
            st.session_state.k = k = chosen
        if chosen != k:
            st.info(f"The chart still shows K = {k}. Press Run Clustering to apply K = {chosen}.")

    labels, summary, inertia = run_cluster(X, k)

    if page == "K-Means clustering":
        st.write(f"**Showing K = {k}**, inertia {inertia:,.0f}. Each dot is a customer, each colour is a "
                 "group, and each large X is the centre of a group.")
        fig = go.Figure()
        for r in summary.itertuples():
            pts = X[labels == r.Cluster]
            fig.add_trace(go.Scatter(x=pts[income], y=pts[spending], mode="markers",
                                     name=f"{r.Cluster}: {r.Segment}",
                                     marker=dict(size=9, color=COLORS[r.Cluster])))
        fig.add_trace(go.Scatter(x=summary["Avg income"], y=summary["Avg spending"], mode="markers",
                                 name="Centroids", marker=dict(symbol="x", size=18, color="#111111",
                                                               line=dict(color="white", width=1.5))))
        show(fig, "Annual Income (k$)", "Spending Score (1-100)")

    elif page == "Customer segments":
        st.write(f"Results for K = {k}. Cluster numbers are labels, not rankings.")
        cols = st.columns(3)
        for r in summary.itertuples():
            with cols[r.Cluster % 3].container(border=True):
                st.markdown(f"<div style='border-top:6px solid {COLORS[r.Cluster]};padding-top:8px'>"
                            f"<b>Cluster {r.Cluster}</b><br>{r.Segment}</div>", unsafe_allow_html=True)
                st.metric("Customers", f"{r.Customers} ({r.Customers / len(X):.0%})")
                st.write(f"Average income: **{summary['Avg income'][r.Index]:.1f} k$**  \n"
                         f"Average spending score: **{summary['Avg spending'][r.Index]:.1f}**")
        st.caption("High or low means more than half a standard deviation above or below the average "
                   "of all customers. These names are our interpretation, not an output of K-Means.")
        st.download_button("Download customers with clusters", df.loc[X.index].assign(Cluster=labels)
                           .to_csv(index=False), "customer_segments.csv", "text/csv")

    else:
        st.write(f"How a shopping mall could act on the {k} segments found:")
        for r in summary.itertuples():
            action = ACTIONS.get(r.Segment, "Mixed profile. Test a small campaign before investing more.")
            st.markdown(f"**Cluster {r.Cluster}: {r.Segment}** ({r.Customers} customers). {action}")
        st.subheader("Ways to use segmentation")
        st.markdown("- **Targeted marketing:** send each group messages that fit it.\n"
                    "- **Personalised discounts:** save larger discounts for price-sensitive groups.\n"
                    "- **Loyalty programmes:** reward frequent, active shoppers.\n"
                    "- **High-value customers:** find the high-income, high-spending group.\n"
                    "- **Retention:** watch whether active groups' spending scores fall over time.")
        st.caption("These are suggestions to test. The data does not show that any action will raise sales.")
