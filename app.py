import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="KMeans Clustering",
    page_icon="🔵",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .prediction-box {
            background: linear-gradient(135deg, #1a73e8 0%, #0d47a1 100%);
            padding: 30px; border-radius: 15px; color: white;
            text-align: center; box-shadow: 0 8px 16px rgba(0,0,0,0.2);
        }
        .cluster-info {
            background-color: rgba(255,255,255,0.95);
            padding: 20px; border-radius: 10px;
            margin: 10px 0; border-left: 5px solid #1a73e8;
        }
        .algo-badge {
            background: #1a73e8; color: white; padding: 5px 15px;
            border-radius: 20px; font-size: 13px; font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

CLUSTER_INFO = {
    0: {"name": "High Value Customers",   "color": "#FF6B6B",
        "characteristics": ["Age: Young (25-40)", "Income: High (40-80k)", "Spending Score: High (70-100)"],
        "description": "Young customers with high spending score and good income"},
    1: {"name": "Potential Target",        "color": "#4ECDC4",
        "characteristics": ["Age: Middle-aged (35-50)", "Income: Moderate (30-70k)", "Spending Score: Moderate to High (50-100)"],
        "description": "Middle-aged customers with moderate to high spending"},
    2: {"name": "Average Customers",       "color": "#45B7D1",
        "characteristics": ["Age: Young (20-50)", "Income: Low (20-50k)", "Spending Score: Low to Moderate (20-60)"],
        "description": "Young customers with low to moderate spending"},
    3: {"name": "Loyal Customers",         "color": "#FFA07A",
        "characteristics": ["Age: Older (40-70)", "Income: Variable", "Spending Score: Variable"],
        "description": "Older customers with variable spending patterns"},
    4: {"name": "Budget Conscious",        "color": "#98D8C8",
        "characteristics": ["Age: Varied", "Income: High (50-150k)", "Spending Score: Low (10-50)"],
        "description": "Customers with high income but low spending"},
}

RECOMMENDATIONS = {
    0: "🎯 Premium targeting strategy — Focus on retention and upselling premium products",
    1: "📈 Growth opportunity — Target with seasonal promotions and loyalty programs",
    2: "🎁 Budget offerings — Create value packs and discounts to increase engagement",
    3: "🤝 Relationship building — Personalized communication and special offers",
    4: "💎 Exclusive products — Premium/investment products despite lower spending",
}

@st.cache_data
def load_data():
    df = pd.read_csv("Mall_Customers.csv")
    return df

@st.cache_resource
def train_kmeans(n_clusters=5):
    df = load_data()
    features = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].values
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)
    return model, scaler, labels

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown("<span class='algo-badge'>K-Means Clustering</span>", unsafe_allow_html=True)
st.title("🔵 Mall Customer Segmentation — K-Means")
st.markdown("Partition customers into **K distinct, non-overlapping clusters** based on similarity.")
st.markdown("---")

df = load_data()

# ── Sidebar controls ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ K-Means Settings")
    n_clusters = st.slider("Number of Clusters (K)", 2, 10, 5)
    st.markdown("---")
    st.markdown("**How K-Means works:**")
    st.markdown("""
- Randomly initialise K centroids  
- Assign each point to nearest centroid  
- Recompute centroids from assigned points  
- Repeat until convergence  
    """)

model, scaler, labels = train_kmeans(n_clusters)

# ── Input + Stats ────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📊 Customer Information")
    age            = st.slider("👤 Age",                    int(df['Age'].min()),                         int(df['Age'].max()),                         30)
    annual_income  = st.slider("💰 Annual Income (k$)",    int(df['Annual Income (k$)'].min()),           int(df['Annual Income (k$)'].max()),           50)
    spending_score = st.slider("🎯 Spending Score (1-100)", 1, 100, 50)
    ca, cb, cc = st.columns(3)
    ca.metric("Age",      f"{age} yrs")
    cb.metric("Income",   f"${annual_income}k")
    cc.metric("Spending", f"{spending_score}/100")

with col2:
    st.markdown("### 📈 Dataset Statistics")
    cx, cy, cz = st.columns(3)
    cx.metric("Total Customers", len(df))
    cy.metric("Avg Age",    f"{df['Age'].mean():.1f} yrs")
    cz.metric("Avg Income", f"${df['Annual Income (k$)'].mean():.1f}k")
    st.markdown("---")
    cp, cq, cr = st.columns(3)
    cp.metric("Min Income", f"${df['Annual Income (k$)'].min():.0f}k")
    cq.metric("Max Income", f"${df['Annual Income (k$)'].max():.0f}k")
    cr.metric("Avg Spending", f"{df['Spending Score (1-100)'].mean():.1f}")

st.markdown("---")

# ── Predict ──────────────────────────────────────────────────────────────────
if st.button("🚀 Predict Cluster", use_container_width=True):
    inp = pd.DataFrame({'Age': [age], 'Annual Income (k$)': [annual_income], 'Spending Score (1-100)': [spending_score]})
    scaled_inp = scaler.transform(inp)
    cluster = int(model.predict(scaled_inp)[0])

    # Guard: if K < 5, cap cluster index
    safe_cluster = cluster if cluster in CLUSTER_INFO else 0
    details = CLUSTER_INFO[safe_cluster]

    st.markdown(f"""
        <div class="prediction-box">
            <h2 style='margin:0;font-size:26px;'>K-Means Cluster Prediction</h2>
            <h1 style='margin:10px 0;font-size:52px;'>Cluster {cluster}</h1>
            <h3 style='font-size:22px;'>{details['name']}</h3>
        </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    ci1, ci2 = st.columns(2, gap="large")
    with ci1:
        st.markdown("### 📋 Cluster Description")
        st.markdown(f"<div class='cluster-info'><p><strong>{details['description']}</strong></p></div>", unsafe_allow_html=True)
        st.markdown("### 🎯 Key Characteristics")
        for c in details['characteristics']:
            st.markdown(f"• {c}")
    with ci2:
        st.markdown("### 💡 Cluster Insights")
        mask = labels == cluster
        sub = df[mask]
        st.markdown(f"""
            <div class='cluster-info'>
                <p><strong>Size:</strong> {mask.sum()} customers ({mask.sum()/len(df)*100:.1f}%)</p>
                <p><strong>Avg Age:</strong> {sub['Age'].mean():.1f} yrs</p>
                <p><strong>Avg Income:</strong> ${sub['Annual Income (k$)'].mean():.1f}k</p>
                <p><strong>Avg Spending:</strong> {sub['Spending Score (1-100)'].mean():.1f}/100</p>
            </div>""", unsafe_allow_html=True)

    # ── Visualisations ────────────────────────────────────────────────────────
    st.markdown("### 📊 Visualizations")
    vc1, vc2 = st.columns(2, gap="large")

    with vc1:
        fig = px.scatter_3d(
            x=df['Age'], y=df['Annual Income (k$)'], z=df['Spending Score (1-100)'],
            color=labels.astype(str),
            labels={'x': 'Age', 'y': 'Annual Income (k$)', 'z': 'Spending Score'},
            title='3D Cluster Distribution (K-Means)',
            color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig.add_scatter3d(
            x=[age], y=[annual_income], z=[spending_score],
            mode='markers', marker=dict(size=14, color='red', symbol='diamond'),
            name='Your Input'
        )
        fig.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with vc2:
        counts = pd.Series(labels).value_counts().sort_index()
        cluster_names = [CLUSTER_INFO.get(i, {}).get('name', f'Cluster {i}') for i in counts.index]
        colors_list   = [CLUSTER_INFO.get(i, {}).get('color', '#888888') for i in counts.index]
        fig_pie = go.Figure(data=[go.Pie(
            labels=[f"Cluster {i}: {n}" for i, n in zip(counts.index, cluster_names)],
            values=counts.values, marker=dict(colors=colors_list), textposition='inside'
        )])
        fig_pie.update_layout(title='Customer Distribution by Cluster', height=500)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Elbow curve
    st.markdown("### 📉 Elbow Method — Optimal K")
    inertias = []
    k_range = range(2, 11)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        features = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].values
        km.fit(scaler.transform(features))
        inertias.append(km.inertia_)
    fig_elbow = go.Figure()
    fig_elbow.add_trace(go.Scatter(x=list(k_range), y=inertias, mode='lines+markers',
                                   marker=dict(size=8, color='#1a73e8'), line=dict(width=2)))
    fig_elbow.add_vline(x=n_clusters, line_dash="dash", line_color="red",
                        annotation_text=f"Selected K={n_clusters}")
    fig_elbow.update_layout(title='Elbow Curve', xaxis_title='Number of Clusters (K)',
                             yaxis_title='Inertia (WCSS)', height=350)
    st.plotly_chart(fig_elbow, use_container_width=True)

    st.info(f"**Recommendation:** {RECOMMENDATIONS.get(safe_cluster, '—')}")

st.markdown("---")
st.markdown("<div style='text-align:center;color:gray;'>🔵 K-Means Clustering | Mall Customer Segmentation</div>", unsafe_allow_html=True)