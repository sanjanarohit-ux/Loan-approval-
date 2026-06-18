import streamlit as st
import joblib
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Approval AI",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark Sparkle Blue CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Import Google Font */
  @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@400;600;700&display=swap');

  /* Global background */
  html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
      background: linear-gradient(135deg, #010b1f 0%, #020d2e 30%, #041545 60%, #0a1f5c 100%) !important;
      color: #c8d8ff !important;
      font-family: 'Rajdhani', sans-serif !important;
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #010b1f 0%, #031230 60%, #041545 100%) !important;
      border-right: 1px solid #1a3a8f !important;
  }

  /* Sparkle particle overlay */
  [data-testid="stAppViewContainer"]::before {
      content: '';
      position: fixed;
      top: 0; left: 0; right: 0; bottom: 0;
      background-image:
          radial-gradient(1px 1px at 10% 15%, rgba(100,160,255,0.6) 0%, transparent 100%),
          radial-gradient(1px 1px at 25% 40%, rgba(150,200,255,0.4) 0%, transparent 100%),
          radial-gradient(1px 1px at 50% 10%, rgba(80,140,255,0.7) 0%, transparent 100%),
          radial-gradient(1px 1px at 70% 60%, rgba(120,180,255,0.5) 0%, transparent 100%),
          radial-gradient(1px 1px at 85% 25%, rgba(200,220,255,0.6) 0%, transparent 100%),
          radial-gradient(2px 2px at 15% 75%, rgba(60,120,255,0.4) 0%, transparent 100%),
          radial-gradient(1px 1px at 90% 80%, rgba(100,170,255,0.5) 0%, transparent 100%),
          radial-gradient(1px 1px at 40% 90%, rgba(140,200,255,0.3) 0%, transparent 100%),
          radial-gradient(2px 2px at 60% 45%, rgba(80,150,255,0.4) 0%, transparent 100%),
          radial-gradient(1px 1px at 33% 55%, rgba(160,210,255,0.5) 0%, transparent 100%);
      pointer-events: none;
      z-index: 0;
  }

  /* Title styling */
  .main-title {
      font-family: 'Orbitron', monospace !important;
      font-size: 2.6rem;
      font-weight: 900;
      text-align: center;
      background: linear-gradient(90deg, #4a90ff, #00d4ff, #a78bfa, #4a90ff);
      background-size: 200% auto;
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
      animation: shine 3s linear infinite;
      letter-spacing: 3px;
      padding: 10px 0;
      text-shadow: none;
  }
  @keyframes shine {
      to { background-position: 200% center; }
  }

  /* Subtitle */
  .subtitle {
      text-align: center;
      color: #6a9fd8;
      font-size: 1rem;
      letter-spacing: 4px;
      text-transform: uppercase;
      margin-bottom: 30px;
  }

  /* Metric cards */
  .metric-card {
      background: linear-gradient(135deg, rgba(10,30,80,0.8), rgba(5,18,55,0.9));
      border: 1px solid rgba(74,144,255,0.35);
      border-radius: 16px;
      padding: 20px 24px;
      text-align: center;
      box-shadow: 0 0 20px rgba(74,144,255,0.15), inset 0 1px 0 rgba(255,255,255,0.05);
      backdrop-filter: blur(10px);
  }
  .metric-card h3 { color: #6aaeff; font-size: 0.8rem; letter-spacing: 2px; text-transform: uppercase; margin: 0 0 6px; }
  .metric-card p  { color: #ffffff; font-size: 1.9rem; font-weight: 700; margin: 0; font-family: 'Orbitron', monospace; }

  /* Result box */
  .result-approved {
      background: linear-gradient(135deg, rgba(0,200,100,0.12), rgba(0,150,80,0.08));
      border: 2px solid rgba(0,220,100,0.5);
      border-radius: 20px;
      padding: 30px;
      text-align: center;
      box-shadow: 0 0 40px rgba(0,220,100,0.2);
  }
  .result-rejected {
      background: linear-gradient(135deg, rgba(220,50,50,0.12), rgba(180,30,30,0.08));
      border: 2px solid rgba(240,60,60,0.5);
      border-radius: 20px;
      padding: 30px;
      text-align: center;
      box-shadow: 0 0 40px rgba(240,60,60,0.2);
  }
  .result-text { font-family: 'Orbitron', monospace; font-size: 2rem; font-weight: 900; letter-spacing: 2px; }

  /* Section headers */
  .section-header {
      font-family: 'Orbitron', monospace;
      font-size: 1rem;
      color: #4a90ff;
      letter-spacing: 3px;
      text-transform: uppercase;
      border-bottom: 1px solid rgba(74,144,255,0.3);
      padding-bottom: 8px;
      margin: 20px 0 16px;
  }

  /* Streamlit widgets dark override */
  [data-testid="stNumberInput"] input,
  [data-testid="stSelectbox"] > div > div,
  [data-testid="stSlider"] {
      background-color: rgba(5,18,55,0.8) !important;
      color: #c8d8ff !important;
      border-color: rgba(74,144,255,0.4) !important;
      border-radius: 8px !important;
  }

  /* Predict button */
  .stButton > button {
      background: linear-gradient(90deg, #1a3a9f, #2a5acf, #1a3a9f) !important;
      color: white !important;
      border: 1px solid rgba(100,160,255,0.6) !important;
      border-radius: 10px !important;
      padding: 12px 40px !important;
      font-family: 'Orbitron', monospace !important;
      font-size: 0.9rem !important;
      letter-spacing: 2px !important;
      width: 100% !important;
      transition: all 0.3s !important;
      box-shadow: 0 0 20px rgba(74,144,255,0.3) !important;
  }
  .stButton > button:hover {
      background: linear-gradient(90deg, #2a5acf, #4a90ff, #2a5acf) !important;
      box-shadow: 0 0 35px rgba(74,144,255,0.6) !important;
      transform: translateY(-1px) !important;
  }

  /* Dividers */
  hr { border-color: rgba(74,144,255,0.2) !important; }

  /* Tab styling */
  [data-testid="stTabs"] button {
      color: #6a9fd8 !important;
      font-family: 'Orbitron', monospace !important;
      font-size: 0.75rem !important;
      letter-spacing: 1px !important;
  }
  [data-testid="stTabs"] button[aria-selected="true"] {
      color: #4a90ff !important;
      border-bottom-color: #4a90ff !important;
  }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #010b1f; }
  ::-webkit-scrollbar-thumb { background: #1a3a8f; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("loan_approval_model.pkl")

model = load_model()

FEATURES = [
    'no_of_dependents', ' income_annum', ' loan_amount', ' loan_term',
    ' cibil_score', ' residential_assets_value', ' commercial_assets_value',
    ' luxury_assets_value', ' bank_asset_value', ' education_ Graduate',
    ' education_ Not Graduate', ' self_employed_ No', ' self_employed_ Yes'
]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">💎 LOAN APPROVAL AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">✦ Random Forest Intelligence Engine ✦</div>', unsafe_allow_html=True)

# ── Sidebar Inputs ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-header">⚙ APPLICANT PROFILE</div>', unsafe_allow_html=True)

    dependents    = st.slider("👨‍👩‍👧 Dependents", 0, 10, 2)
    income        = st.number_input("💰 Annual Income (₹)", min_value=0, value=500000, step=50000)
    loan_amount   = st.number_input("🏦 Loan Amount (₹)", min_value=0, value=1000000, step=50000)
    loan_term     = st.slider("📅 Loan Term (months)", 2, 360, 120)
    cibil         = st.slider("📊 CIBIL Score", 300, 900, 700)

    st.markdown('<div class="section-header">🏠 ASSETS</div>', unsafe_allow_html=True)
    res_assets    = st.number_input("🏘 Residential Assets (₹)", min_value=0, value=2000000, step=100000)
    com_assets    = st.number_input("🏢 Commercial Assets (₹)", min_value=0, value=500000, step=100000)
    lux_assets    = st.number_input("💍 Luxury Assets (₹)", min_value=0, value=300000, step=100000)
    bank_assets   = st.number_input("🏧 Bank Assets (₹)", min_value=0, value=400000, step=50000)

    st.markdown('<div class="section-header">📋 PROFILE</div>', unsafe_allow_html=True)
    education     = st.selectbox("🎓 Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("💼 Employment", ["Salaried", "Self-Employed"])

    predict_btn   = st.button("🔮  PREDICT APPROVAL")

# ── Build feature vector ──────────────────────────────────────────────────────
edu_grad     = 1 if education == "Graduate" else 0
edu_not_grad = 1 - edu_grad
self_yes     = 1 if self_employed == "Self-Employed" else 0
self_no      = 1 - self_yes

input_data = np.array([[
    dependents, income, loan_amount, loan_term, cibil,
    res_assets, com_assets, lux_assets, bank_assets,
    edu_grad, edu_not_grad, self_no, self_yes
]])

# ── Prediction result ─────────────────────────────────────────────────────────
prediction   = model.predict(input_data)[0]
probability  = model.predict_proba(input_data)[0]
approval_pct = probability[1] * 100
reject_pct   = probability[0] * 100

# ── KPI Row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f'<div class="metric-card"><h3>Approval Probability</h3><p>{approval_pct:.1f}%</p></div>', unsafe_allow_html=True)
with k2:
    dti = (loan_amount / income * 100) if income > 0 else 0
    st.markdown(f'<div class="metric-card"><h3>Debt-to-Income</h3><p>{dti:.1f}%</p></div>', unsafe_allow_html=True)
with k3:
    total_assets = res_assets + com_assets + lux_assets + bank_assets
    st.markdown(f'<div class="metric-card"><h3>Total Assets (₹)</h3><p>{total_assets/1e6:.2f}M</p></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="metric-card"><h3>CIBIL Score</h3><p>{cibil}</p></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Result Banner ─────────────────────────────────────────────────────────────
if predict_btn or True:  # always show live result
    if prediction == 1:
        st.markdown(f'''
        <div class="result-approved">
            <div class="result-text" style="color:#00e676;">✅ LOAN APPROVED</div>
            <p style="color:#a0f0c0; margin-top:10px; font-size:1.1rem;">
                Confidence: <b>{approval_pct:.1f}%</b> — Application meets approval criteria
            </p>
        </div>''', unsafe_allow_html=True)
    else:
        st.markdown(f'''
        <div class="result-rejected">
            <div class="result-text" style="color:#ff5252;">❌ LOAN REJECTED</div>
            <p style="color:#f0a0a0; margin-top:10px; font-size:1.1rem;">
                Rejection Confidence: <b>{reject_pct:.1f}%</b> — Application does not meet criteria
            </p>
        </div>''', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── 3D Charts ─────────────────────────────────────────────────────────────────
PLOT_BG   = "rgba(1,11,31,0)"
PAPER_BG  = "rgba(1,11,31,0)"
GRID_CLR  = "rgba(74,144,255,0.15)"
FONT_CLR  = "#6a9fd8"
AXIS_FONT = dict(color=FONT_CLR, size=11)

tab1, tab2, tab3, tab4 = st.tabs(["🌐 3D Risk Surface", "🔵 3D Scatter", "📊 Feature Radar", "🍩 Asset Mix"])

# ── Tab 1 : 3D Risk Surface ───────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">3D APPROVAL RISK SURFACE</div>', unsafe_allow_html=True)

    cibil_range  = np.linspace(300, 900, 40)
    income_range = np.linspace(100000, 2000000, 40)
    Z = np.zeros((40, 40))

    for i, c in enumerate(cibil_range):
        for j, inc in enumerate(income_range):
            row = np.array([[
                dependents, inc, loan_amount, loan_term, c,
                res_assets, com_assets, lux_assets, bank_assets,
                edu_grad, edu_not_grad, self_no, self_yes
            ]])
            Z[i, j] = model.predict_proba(row)[0][1] * 100

    fig = go.Figure(data=[go.Surface(
        z=Z, x=income_range / 1e5, y=cibil_range,
        colorscale=[[0,"#0a0a4a"],[0.3,"#1a3a9f"],[0.6,"#2a7adf"],[0.85,"#00aaff"],[1,"#00ffcc"]],
        showscale=True, opacity=0.92,
        contours=dict(
            z=dict(show=True, usecolormap=True, highlightcolor="#4a90ff", project_z=True)
        ),
        colorbar=dict(
    title=dict(
        text="Loan Probability",
        font=dict(size=14)
    )
)
    )])
    fig.update_layout(
        scene=dict(
            xaxis=dict(title="Income (×₹100K)", backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID_CLR, color=FONT_CLR),
            yaxis=dict(title="CIBIL Score",      backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID_CLR, color=FONT_CLR),
            zaxis=dict(title="Approval %",        backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID_CLR, color=FONT_CLR),
            bgcolor="rgba(1,11,31,0.6)",
        ),
        paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
        margin=dict(l=0, r=0, t=40, b=0), height=520,
        title=dict(text="Approval Probability vs Income & CIBIL", font=dict(color="#4a90ff", family="Orbitron"))
    )
    st.plotly_chart(fig, use_container_width=True)

# ── Tab 2 : 3D Scatter ────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">3D FINANCIAL SCATTER ANALYSIS</div>', unsafe_allow_html=True)

    np.random.seed(42)
    n = 300
    syn_income  = np.random.uniform(100000, 2000000, n)
    syn_cibil   = np.random.uniform(300, 900, n)
    syn_loan    = np.random.uniform(50000, 5000000, n)
    syn_labels  = []
    syn_prob    = []

    for i in range(n):
        row = np.array([[
            np.random.randint(0, 5), syn_income[i], syn_loan[i], loan_term,
            syn_cibil[i], res_assets, com_assets, lux_assets, bank_assets,
            edu_grad, edu_not_grad, self_no, self_yes
        ]])
        p = model.predict_proba(row)[0][1]
        syn_labels.append(model.predict(row)[0])
        syn_prob.append(p * 100)

    syn_labels = np.array(syn_labels)
    colors = ["#00e676" if l == 1 else "#ff5252" for l in syn_labels]

    fig2 = go.Figure(data=[
        go.Scatter3d(
    x=syn_income / 1e5,
    y=syn_cibil,
    z=syn_loan / 1e5,
    mode='markers',
    marker=dict(
        size=5,
        color=syn_prob,
        colorscale='Viridis',
        colorbar=dict(
            title=dict(
                text='Risk Score',
                font=dict(size=14)
            ),
            tickfont=dict(size=12)
        )
    )
 )
    ])

    # Highlight current applicant
    fig2.add_trace(go.Scatter3d(
        x=[income / 1e5], y=[cibil], z=[loan_amount / 1e5],
        mode='markers+text',
        marker=dict(size=14, color="#ffffff", symbol="diamond", line=dict(color="#4a90ff", width=3)),
        text=["YOU"], textfont=dict(color="#ffffff", size=12),
        name="Your Application"
    ))

    fig2.update_layout(
        scene=dict(
            xaxis=dict(title="Income (×₹100K)", backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID_CLR, color=FONT_CLR),
            yaxis=dict(title="CIBIL Score",      backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID_CLR, color=FONT_CLR),
            zaxis=dict(title="Loan (×₹100K)",    backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID_CLR, color=FONT_CLR),
            bgcolor="rgba(1,11,31,0.6)",
        ),
        paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
        margin=dict(l=0, r=0, t=40, b=0), height=520,
        title=dict(text="Applicant Population — Colour = Approval Probability", font=dict(color="#4a90ff", family="Orbitron")),
        legend=dict(font=dict(color=FONT_CLR))
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── Tab 3 : Radar Chart ───────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">MULTI-FACTOR RADAR ANALYSIS</div>', unsafe_allow_html=True)

    # Normalise each factor 0-100
    radar_labels = ["CIBIL Score", "Annual Income", "Assets/Loan", "Loan Term", "Dependents Risk"]
    cibil_norm   = (cibil - 300) / 600 * 100
    income_norm  = min(income / 2000000 * 100, 100)
    asset_norm   = min(total_assets / loan_amount * 50, 100) if loan_amount > 0 else 0
    term_norm    = (1 - loan_term / 360) * 100
    dep_norm     = max(0, (10 - dependents) / 10 * 100)
    radar_vals   = [cibil_norm, income_norm, asset_norm, term_norm, dep_norm]
    radar_vals  += [radar_vals[0]]  # close polygon

    fig3 = go.Figure()
    fig3.add_trace(go.Scatterpolar(
        r=radar_vals,
        theta=radar_labels + [radar_labels[0]],
        fill='toself',
        fillcolor='rgba(74,144,255,0.18)',
        line=dict(color="#4a90ff", width=2.5),
        name="Your Profile",
        marker=dict(color="#4a90ff", size=8)
    ))
    # Ideal benchmark
    fig3.add_trace(go.Scatterpolar(
        r=[95, 80, 90, 70, 85, 95],
        theta=radar_labels + [radar_labels[0]],
        fill='toself',
        fillcolor='rgba(0,220,130,0.08)',
        line=dict(color="rgba(0,220,130,0.5)", width=1.5, dash="dash"),
        name="Ideal Benchmark"
    ))
    fig3.update_layout(
        polar=dict(
            bgcolor="rgba(1,11,31,0.5)",
            radialaxis=dict(visible=True, range=[0,100], color=FONT_CLR, gridcolor=GRID_CLR),
            angularaxis=dict(color="#c8d8ff", gridcolor=GRID_CLR)
        ),
        paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
        legend=dict(font=dict(color=FONT_CLR)),
        margin=dict(l=60, r=60, t=60, b=60), height=480,
        title=dict(text="Profile Strength Radar", font=dict(color="#4a90ff", family="Orbitron"))
    )
    st.plotly_chart(fig3, use_container_width=True)

# ── Tab 4 : Donut ─────────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">ASSET PORTFOLIO BREAKDOWN</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        asset_labels = ["Residential", "Commercial", "Luxury", "Bank/Cash"]
        asset_vals   = [res_assets, com_assets, lux_assets, bank_assets]
        fig4 = go.Figure(data=[go.Pie(
            labels=asset_labels, values=asset_vals, hole=0.55,
            marker=dict(colors=["#1a6abf","#2a9fd0","#00d4ff","#a78bfa"],
                        line=dict(color="#010b1f", width=3)),
            textfont=dict(color="#ffffff"),
            hovertemplate="<b>%{label}</b><br>₹%{value:,.0f}<br>%{percent}<extra></extra>"
        )])
        fig4.add_annotation(text=f"₹{total_assets/1e6:.1f}M", x=0.5, y=0.5,
                            font=dict(size=20, color="#ffffff", family="Orbitron"), showarrow=False)
        fig4.update_layout(
            paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG, height=380,
            legend=dict(font=dict(color=FONT_CLR), bgcolor="rgba(0,0,0,0)"),
            title=dict(text="Asset Composition", font=dict(color="#4a90ff", family="Orbitron")),
            margin=dict(l=0, r=0, t=60, b=0)
        )
        st.plotly_chart(fig4, use_container_width=True)

    with col_b:
        gauge_color = "#00e676" if prediction == 1 else "#ff5252"
        fig5 = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=approval_pct,
            title=dict(text="Approval Score", font=dict(color=FONT_CLR, family="Orbitron")),
            number=dict(suffix="%", font=dict(color="#ffffff", size=48, family="Orbitron")),
            delta=dict(reference=50, suffix="%", font=dict(color=FONT_CLR)),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor=FONT_CLR, tickfont=dict(color=FONT_CLR)),
                bar=dict(color=gauge_color, thickness=0.3),
                bgcolor="rgba(10,30,80,0.5)",
                borderwidth=1, bordercolor="rgba(74,144,255,0.3)",
                steps=[
                    dict(range=[0, 40],  color="rgba(255,50,50,0.15)"),
                    dict(range=[40, 65], color="rgba(255,165,0,0.12)"),
                    dict(range=[65, 100],color="rgba(0,220,100,0.12)"),
                ],
                threshold=dict(line=dict(color="#4a90ff", width=3), thickness=0.75, value=50)
            )
        ))
        fig5.update_layout(
            paper_bgcolor=PAPER_BG, height=380,
            font=dict(color=FONT_CLR),
            margin=dict(l=30, r=30, t=60, b=30)
        )
        st.plotly_chart(fig5, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:rgba(100,140,200,0.5); font-size:0.8rem; letter-spacing:2px;">'
    'LOAN APPROVAL AI  ✦  RANDOM FOREST ENGINE  ✦  BUILT WITH STREAMLIT & PLOTLY'
    '</p>', unsafe_allow_html=True
)
