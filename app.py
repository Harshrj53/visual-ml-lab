import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Visual ML Lab",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS FOR PREMIUM VIBE (GLASSMORPHISM & NEON)
# ==========================================
st.markdown("""
<style>
    /* Styling the main container */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    
    /* Make headers glowing and premium */
    h1 {
        background: -webkit-linear-gradient(45deg, #00F0FF, #FF007F);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    
    h2, h3 {
        color: #E0E0E0;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
    }
    
    /* Key Takeaway cards */
    div.stAlert {
        border-radius: 12px;
        background: rgba(40, 40, 55, 0.3) !important;
        border-left: 4px solid #00F0FF !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        color: #E0E0E0;
        box-shadow: 0px 8px 24px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }
    
    /* Custom metric styling */
    [data-testid="stMetricValue"] {
        background: -webkit-linear-gradient(45deg, #00FFAA, #00F0FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
    }
    [data-testid="stMetricLabel"] {
        font-size: 1.1rem;
        color: #A0A0B0;
        font-weight: 500;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: #A0A0B0;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stTabs [aria-selected="true"] {
        color: #00F0FF !important;
        border-bottom: 2px solid #00F0FF !important;
        background: rgba(0, 240, 255, 0.05);
    }
</style>
""", unsafe_allow_html=True)

# Colors theme globally defined for Plotly rendering
C_DATA = '#00F0FF'  # Neon Cyan
C_PRED = '#FF007F'  # Neon Magenta
C_GD = '#00FFAA'    # Electric Green
C_RES = '#FFD700'   # Gold
C_TEXT = '#E0E0E0'
BG_COLOR = 'rgba(0,0,0,0)' # Transparent for Plotly to absorb Streamlit's dark background
PLOTLY_TEMPLATE = "plotly_dark"

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def compute_mse(m, b, X, y):
    predictions = m * X + b
    return np.mean((predictions - y) ** 2)

@st.cache_data
def gradient_descent(X, y, m_init, b_init, lr, epochs):
    m = m_init
    b = b_init
    history = []
    N = len(y)
    
    for _ in range(epochs):
        y_pred = m * X + b
        error = y_pred - y
        cost = np.mean(error**2)
        history.append({'m': m, 'b': b, 'cost': cost})
        
        m_grad = (2/N) * np.sum(error * X)
        b_grad = (2/N) * np.sum(error)
        
        m -= lr * m_grad
        b -= lr * b_grad
        
        if cost > 1e12 or np.isnan(cost) or np.isinf(cost):
            break
            
    y_pred = m * X + b
    error = y_pred - y
    final_cost = np.mean(error**2)
    history.append({'m': m, 'b': b, 'cost': final_cost})
    
    return history

def apply_premium_layout(fig, title="", xtitle="", ytitle=""):
    """Applies a consistent, premium dark theme layout to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=20, color=C_TEXT)),
        xaxis_title=xtitle,
        yaxis_title=ytitle,
        template=PLOTLY_TEMPLATE,
        plot_bgcolor=BG_COLOR,
        paper_bgcolor=BG_COLOR,
        font=dict(color=C_TEXT),
        margin=dict(l=40, r=40, t=60, b=40),
        hoverlabel=dict(bgcolor="rgba(20,20,25,0.9)", font_size=14, font_family="Inter")
    )
    fig.update_xaxes(showgrid=True, gridcolor='rgba(255,255,255,0.1)', zerolinecolor='rgba(255,255,255,0.2)')
    fig.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.1)', zerolinecolor='rgba(255,255,255,0.2)')
    return fig

# ==========================================
# UI COMPONENTS AND SIDEBAR
# ==========================================
st.title("✨ Visual ML Lab")
st.markdown("""
<div style='font-size: 1.1rem; color: #A0A0B0; margin-bottom: 25px;'>
Interactive visual engine designed to explore <b>Linear Regression</b> and <b>Gradient Descent</b>. <br>
Tune hyper-parameters on the sidebar and observe real-time geometric adaptations.
</div>
""", unsafe_allow_html=True)

st.sidebar.header("🎛️ Engine Controls")

# Data Selection
dataset_type = st.sidebar.selectbox("Dataset selection", ["Linear (clean)", "Noisy", "With outliers"])
noise_level = st.sidebar.slider("Noise intensity", 0.0, 20.0, 5.0, step=0.5)

st.sidebar.markdown("---")
# Optimization parameters
st.sidebar.subheader("Gradient Descent")
learning_rate = st.sidebar.slider("Learning rate (α)", 0.001, 1.0, 0.05, step=0.001, format="%.3f")
n_iterations = st.sidebar.slider("Epochs (iterations)", 10, 500, 100)

st.sidebar.markdown("---")
# Manual Parameters
st.sidebar.subheader("Manual Projection")
m_val = st.sidebar.slider("Slope (m) vector", -10.0, 10.0, 1.0, step=0.1)
b_val = st.sidebar.slider("Intercept (b) bias", -20.0, 20.0, 0.0, step=0.5)

st.sidebar.markdown("---")
# Toggles
st.sidebar.subheader("Visual Overlays")
show_gd = st.sidebar.toggle("🌌 Show Gradient Descent path", True)
show_residuals = st.sidebar.toggle("📏 Show Error Residuals", True)
add_outliers = st.sidebar.toggle("🧨 Detonate Outliers", False)

# ==========================================
# DATA GENERATION (Deterministic)
# ==========================================
np.random.seed(42)
X = np.linspace(0, 10, 50)
true_m = 3
true_b = 5

if dataset_type == "Linear (clean)":
    y = true_m * X + true_b
elif dataset_type == "Noisy":
    y = true_m * X + true_b + np.random.normal(0, noise_level, len(X))
elif dataset_type == "With outliers":
    y = true_m * X + true_b + np.random.normal(0, noise_level, len(X))
    y[5] += 60
    y[40] -= 70

if add_outliers and dataset_type != "With outliers":
    y[10] += 80
    y[35] -= 60

y_pred_manual = m_val * X + b_val
current_mse = compute_mse(m_val, b_val, X, y)

# Precalculate Loss Landscape
m_range = np.linspace(-15, 15, 60)
b_range = np.linspace(-25, 25, 60)
M_grid, B_grid = np.meshgrid(m_range, b_range)
Z_grid = np.zeros_like(M_grid)
for i in range(M_grid.shape[0]):
    for j in range(M_grid.shape[1]):
        Z_grid[i, j] = compute_mse(M_grid[i, j], B_grid[i, j], X, y)

# ==========================================
# MAIN TABS LOGIC
# ==========================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Data Formations", 
    "📏 Error Topology", 
    "⛰️ Loss Landscape", 
    "🏃 Optimizer Matrix", 
    "🧪 Learning Rates", 
    "🌪️ Anomaly Shifts"
])

with tab1:
    st.header("Linear Regression: Data and Line Fit")
    st.markdown("Adjust the configuration scalars on the left to project an optimal linear subspace onto the coordinate grid.")
    
    fig1 = go.Figure()
    # Data Scatter
    fig1.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Data Vector', 
                              marker=dict(color=C_DATA, size=10, line=dict(color='white', width=1), opacity=0.85),
                              hovertemplate='Feature: %{x:.2f}<br>Target: %{y:.2f}<extra></extra>'))
    
    # Target manual line
    fig1.add_trace(go.Scatter(x=X, y=y_pred_manual, mode='lines', name=f'Manual Projection', 
                              line=dict(color=C_PRED, width=4)))
    
    if show_gd:
        gd_history_full = gradient_descent(X, y, m_val, b_val, learning_rate, n_iterations)
        fm, fb = gd_history_full[-1]['m'], gd_history_full[-1]['b']
        fig1.add_trace(go.Scatter(x=X, y=fm * X + fb, mode='lines', name=f'Gradient Descent Solution', 
                                  line=dict(color=C_GD, dash='dash', width=3)))
        
    fig1 = apply_premium_layout(fig1, "Interactive Subspace Projection", "Feature Matrix (X)", "Target Output (y)")
    fig1.update_layout(hovermode="x unified")
    st.plotly_chart(fig1, use_container_width=True)
    
    st.info("**KEY INSIGHT:** By mapping a continuous vector across your coordinates, you minimize the Euclidean distance to your actual structural endpoints.")


with tab2:
    st.header("Error Topology: Mean Squared Error")
    st.markdown("Calculating standard deviation penalty against structural endpoints.")
    
    st.metric(label="Calculated Model Mean Squared Error (MSE)", value=f"{current_mse:,.2f}")
    
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Data Vector', marker=dict(color=C_DATA, size=10, opacity=0.7)))
    fig2.add_trace(go.Scatter(x=X, y=y_pred_manual, mode='lines', name='Manual Projection', line=dict(color=C_PRED, width=3)))
    
    if show_residuals:
        # Optimization: Plotting residuals efficiently using None-separated coordinates instead of appending traces
        res_x, res_y = [], []
        for i in range(len(X)):
            res_x.extend([X[i], X[i], None])
            res_y.extend([y[i], y_pred_manual[i], None])
        fig2.add_trace(go.Scatter(x=res_x, y=res_y, mode='lines', name='Geometric Residuals', line=dict(color=C_RES, width=2, dash='dot')))
            
    fig2 = apply_premium_layout(fig2, "Error Vector Calculation", "X", "Y")
    st.plotly_chart(fig2, use_container_width=True)
    
    st.info("**KEY INSIGHT:** Because the MSE algorithm squares residual length, larger geometric anomalies produce hyper-inflated penalties to the entire projection string.")


with tab3:
    st.header("The Loss Landscape Surface")
    st.markdown("A continuous 3D mathematical structure mapping out the penalty cost to every possible scalar adjustment in slope ($m$) and bias ($b$).")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Orthographic Depth Matrix")
        fig_contour = go.Figure(data=go.Contour(z=Z_grid, x=m_range, y=b_range, colorscale='Plasma', contours_coloring='fill', line_width=1))
        fig_contour.add_trace(go.Scatter(x=[m_val], y=[b_val], mode='markers', name='Model Vector', marker=dict(color='#FFFFFF', size=14, symbol='star', line=dict(color='black', width=2))))
        fig_contour = apply_premium_layout(fig_contour, "MSE Spectral Contours", "Slope (m)", "Intercept Bias (b)")
        st.plotly_chart(fig_contour, use_container_width=True)
        
    with col2:
        st.subheader("3D Convex Topology")
        fig_surface = go.Figure(data=[go.Surface(z=Z_grid, x=m_range, y=b_range, colorscale='Plasma', opacity=0.95)])
        fig_surface.add_trace(go.Scatter3d(x=[m_val], y=[b_val], z=[current_mse], mode='markers', name='Active Trajectory', marker=dict(color='cyan', size=10, symbol='diamond')))
        fig_surface.update_layout(
            template=PLOTLY_TEMPLATE, paper_bgcolor=BG_COLOR, plot_bgcolor=BG_COLOR,
            scene=dict(xaxis_title='Slope (m)', yaxis_title='Intercept (b)', zaxis=dict(title='MSE Error Magnitude', backgroundcolor="rgba(0,0,0,0)")),
            margin=dict(l=0, r=0, b=0, t=10)
        )
        st.plotly_chart(fig_surface, use_container_width=True)

    st.info("**KEY INSIGHT:** Finding the best fit is mathematically identical to rolling a ball down the sloped hills of this matrix until it rests precisely in the isolated global minimum trough.")


with tab4:
    st.header("Gradient Descent Optimizer Core")
    st.markdown("Watch the algorithm extract spatial gradients to autonomously navigate down the loss terrain.")
    
    history = gradient_descent(X, y, m_val, b_val, learning_rate, n_iterations)
    m_hist, b_hist = [h['m'] for h in history], [h['b'] for h in history]
    
    step_size = max(1, len(m_hist) // 60)
    frame_indices = list(range(0, len(m_hist), step_size))
    if len(m_hist) - 1 not in frame_indices: frame_indices.append(len(m_hist) - 1)
        
    frames = [
        go.Frame(
            data=[go.Scatter(x=m_hist[:k+1], y=b_hist[:k+1], mode='lines+markers', line=dict(color=C_DATA, width=3), marker=dict(color='white', size=7))],
            name=f"Epoch {k}"
        ) for k in frame_indices
    ]
    
    fig_gd = go.Figure(data=go.Contour(z=Z_grid, x=m_range, y=b_range, colorscale='Plasma', opacity=0.8))
    fig_gd.add_trace(go.Scatter(x=[m_hist[0]], y=[b_hist[0]], mode='markers', marker=dict(color='white', size=10)))
    
    fig_gd.update(frames=frames)
    fig_gd = apply_premium_layout(fig_gd, "Descent Engine Animation", "Slope Scale (m)", "Intercept Deviation (b)")
    fig_gd.update_layout(
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            buttons=[
                dict(label="► INITIALIZE TRAJECTORY", method="animate", args=[None, dict(frame=dict(duration=80, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                dict(label="❚❚ FREEZE", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])
            ],
            x=0.0, y=1.1, xanchor="left", yanchor="top", direction="left", font=dict(color="white"), bgcolor="rgba(255, 0, 127, 0.4)"
        )],
        sliders=[dict(
            steps=[dict(method='animate', args=[[f.name], dict(mode='immediate', frame=dict(duration=80, redraw=True), transition=dict(duration=0))], label=f.name.split()[-1]) for f in frames],
            active=0, x=0.0, y=-0.1, len=1.0, currentvalue=dict(font=dict(size=15, color=C_PRED), prefix="Status: ", visible=True),
            font=dict(color='white')
        )]
    )
    st.plotly_chart(fig_gd, use_container_width=True)
    
    col_k, col_v = st.columns(2)
    with col_k: st.metric("Deployment Point", f"m={m_val:.2f}, b={b_val:.2f}")
    with col_v: st.metric("Terminal Convergence State", f"m={m_hist[-1]:.2f}, b={b_hist[-1]:.2f}")
    
    st.info("**KEY INSIGHT:** Momentum drops sharply as the terrain flattens, preventing the ball from aggressively overshooting the target and destabilizing.")


with tab5:
    st.header("Learning Rate Optimization (α)")
    st.markdown("Test multi-variable descent explosions based on stride magnitudes.")
    
    col_a, col_b, col_c = st.columns(3)
    lr_small = col_a.number_input("CRAWL (α)", value=0.001, format="%f")
    lr_opt = col_b.number_input("OPTIMAL (α)", value=0.04, format="%f")
    lr_large = col_c.number_input("DIVERGE (α)", value=0.08, format="%f")
    
    hist_small = gradient_descent(X, y, -5, -5, lr_small, n_iterations)
    hist_opt = gradient_descent(X, y, -5, -5, lr_opt, n_iterations)
    hist_large = gradient_descent(X, y, -5, -5, lr_large, n_iterations)
    
    fig_lr = go.Figure()
    fig_lr.add_trace(go.Scatter(x=np.arange(len(hist_small)), y=[h['cost'] for h in hist_small], mode='lines', name=f'Crawling (α={lr_small})', line=dict(color=C_DATA, width=3)))
    fig_lr.add_trace(go.Scatter(x=np.arange(len(hist_opt)), y=[h['cost'] for h in hist_opt], mode='lines', name=f'Optimal Stability (α={lr_opt})', line=dict(color=C_GD, width=4)))
    fig_lr.add_trace(go.Scatter(x=np.arange(len(hist_large)), y=[h['cost'] for h in hist_large], mode='lines', name=f'Matrix Divergence (α={lr_large})', line=dict(color=C_PRED, width=3, dash='dot')))
    
    fig_lr = apply_premium_layout(fig_lr, "Cost Collapse Topography", "Iterative Training Epochs", "MSE Magnitude (Log-Scaled)")
    fig_lr.update_layout(yaxis=dict(type='log'), hovermode="x unified")
    st.plotly_chart(fig_lr, use_container_width=True)
    
    st.info("**KEY INSIGHT:** A learning rate that is too massive causes the engine to bounce randomly across the gradient walls, destroying the model and propelling error towards infinity.")


with tab6:
    st.header("Anomaly Resistance & Dataset Contamination")
    st.markdown("Visualizing algorithmic failure cascades triggered by massive outlier injections.")
    
    try:
        y_clean = true_m * X + true_b
        m_clean, b_clean = np.polyfit(X, y_clean, 1)
        m_current, b_current = np.polyfit(X, y, 1)
        
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Contaminated Vectors', marker=dict(color='gray', size=10, opacity=0.7, line=dict(color='white', width=1))))
        fig_comp.add_trace(go.Scatter(x=X, y=m_clean*X + b_clean, mode='lines', name='Baseline Ground Truth', line=dict(color=C_GD, dash='dash', width=3)))
        fig_comp.add_trace(go.Scatter(x=X, y=m_current*X + b_current, mode='lines', name='Tainted Adaptation', line=dict(color=C_PRED, width=4)))
        
        fig_comp = apply_premium_layout(fig_comp, "Structural Resistance Test", "Feature Field", "Output Trajectory")
        st.plotly_chart(fig_comp, use_container_width=True)
    except Exception as e:
        st.warning("Could not calculate fits. Try refreshing parameters.")
        
    st.info("**KEY INSIGHT:** Extreme outliers manipulate the Mean Squared Error aggressively due to squaring, literally warping the decision engine away from the primary data mass.")
