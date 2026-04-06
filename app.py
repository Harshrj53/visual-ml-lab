import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Visual ML Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def compute_mse(m, b, X, y):
    """Computes the Mean Squared Error for given parameters."""
    predictions = m * X + b
    return np.mean((predictions - y) ** 2)

def gradient_descent(X, y, m_init, b_init, lr, epochs):
    """
    Performs gradient descent optimization for linear regression.
    Returns a history of parameters and costs.
    """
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
        
        # Stop early if diverging to avoid overflow errors
        if cost > 1e12 or np.isnan(cost) or np.isinf(cost):
            break
            
    # Always append the final state
    y_pred = m * X + b
    error = y_pred - y
    final_cost = np.mean(error**2)
    history.append({'m': m, 'b': b, 'cost': final_cost})
    
    return history

# ==========================================
# UI COMPONENTS AND SIDEBAR
# ==========================================
st.title("🧠 Visual ML Lab: Interactive Learning of Machine Learning Algorithms")
st.markdown("""
Welcome to the interactive ML lab! This application visualizes how **Linear Regression** and **Gradient Descent** work.
Adjust the parameters on the left to see how the model adapts and learns from the dataset in real-time.
""")

st.sidebar.header("🎛️ Controls")

# Data Selection
dataset_type = st.sidebar.selectbox("Dataset selection", ["Linear (clean)", "Noisy", "With outliers"])
noise_level = st.sidebar.slider("Noise level", 0.0, 20.0, 5.0, step=0.5)

st.sidebar.markdown("---")
# Optimization parameters
st.sidebar.subheader("Gradient Descent")
learning_rate = st.sidebar.slider("Learning rate", 0.001, 1.0, 0.05, step=0.001, format="%.3f")
n_iterations = st.sidebar.slider("Number of iterations", 10, 500, 100)

st.sidebar.markdown("---")
# Manual Parameters
st.sidebar.subheader("Manual Model Parameters")
m_val = st.sidebar.slider("Slope (m)", -10.0, 10.0, 1.0, step=0.1)
b_val = st.sidebar.slider("Intercept (b)", -20.0, 20.0, 0.0, step=0.5)

st.sidebar.markdown("---")
# Toggles
st.sidebar.subheader("Visual Toggles")
show_gd = st.sidebar.toggle("Show Gradient Descent", True)
show_residuals = st.sidebar.toggle("Show Residuals", True)
add_outliers = st.sidebar.toggle("Add Outliers", False)

# ==========================================
# DATA GENERATION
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
    # Inject large outliers
    y[5] += 60
    y[40] -= 70

# Additional manual outlier toggle
if add_outliers and dataset_type != "With outliers":
    y[10] += 80
    y[35] -= 60

# Model predictions for manual parameters
y_pred_manual = m_val * X + b_val
current_mse = compute_mse(m_val, b_val, X, y)

# Precompute loss landscape for visualizations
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
    "📈 1. Data & Line Fit", 
    "📏 2. Error Visualization", 
    "⛰️ 3. Loss Landscape", 
    "🏃 4. Gradient Descent", 
    "🧪 5. LR Experiments", 
    "🌪️ 6. Noise & Outliers"
])

with tab1:
    st.header("Linear Regression: Data and Line Fit")
    st.write("Linear Regression tries to fit a straight line ($y = mx + b$) to a set of data points, finding the best parameters. Adjust $m$ and $b$ manually on the sidebar and watch the line change!")
    
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Dataset', marker=dict(color='dodgerblue', size=8)))
    fig1.add_trace(go.Scatter(x=X, y=y_pred_manual, mode='lines', name=f'Manual Line (m={m_val}, b={b_val})', line=dict(color='salmon', width=3)))
    
    if show_gd:
        gd_history_full = gradient_descent(X, y, m_val, b_val, learning_rate, n_iterations)
        final_gd_m = gd_history_full[-1]['m']
        final_gd_b = gd_history_full[-1]['b']
        fig1.add_trace(go.Scatter(x=X, y=final_gd_m * X + final_gd_b, mode='lines', name=f'Gradient Descent Fit', line=dict(color='springgreen', dash='dash', width=3)))
        
    fig1.update_layout(title="Interactive Regression Line", xaxis_title="X (Feature)", yaxis_title="y (Target)", hovermode="x")
    st.plotly_chart(fig1, use_container_width=True)
    
    st.success("**Key Takeaway:** The goal is to set your parameters (the slope and intercept of the line) so that the line runs as close to all the points as possible.")


with tab2:
    st.header("Error Visualization: Mean Squared Error (MSE)")
    st.write("To mathematically determine how well our line fits, we calculate the difference between predictions and actual values. These differences are your **residuals**, and averaging their squares gets us the MSE.")
    
    st.metric(label="Current Model Mean Squared Error (MSE)", value=f"{current_mse:,.2f}")
    
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Data', marker=dict(color='dodgerblue', size=8)))
    fig2.add_trace(go.Scatter(x=X, y=y_pred_manual, mode='lines', name='Prediction', line=dict(color='salmon', width=3)))
    
    if show_residuals:
        for i in range(len(X)):
            fig2.add_trace(go.Scatter(
                x=[X[i], X[i]], 
                y=[y[i], y_pred_manual[i]], 
                mode='lines', 
                line=dict(color='orange', width=2, dash='dot'), 
                showlegend=(i==0), 
                name='Residuals (Errors)'
            ))
            
    fig2.update_layout(title="Visualizing Prediction Errors", xaxis_title="X", yaxis_title="y")
    st.plotly_chart(fig2, use_container_width=True)
    
    st.success("**Key Takeaway:** A smaller MSE translates to shorter orange dashed lines. Since MSE squares the errors, larger errors are penalized far more severely than small ones.")


with tab3:
    st.header("The Loss Landscape")
    st.write("Imagine we map out the MSE for every possible combination of $m$ and $b$. It forms a 3D bowl shape. Finding the best regression line means finding the lowest point (the bottom of the bowl) on this loss landscape.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Contour Plot (Top-down view)")
        fig_contour = go.Figure(data=go.Contour(z=Z_grid, x=m_range, y=b_range, colorscale='Viridis', contours_coloring='fill'))
        fig_contour.add_trace(go.Scatter(x=[m_val], y=[b_val], mode='markers', name='Current Params', marker=dict(color='red', size=14, symbol='star')))
        fig_contour.update_layout(xaxis_title="Slope (m)", yaxis_title="Intercept (b)", title="MSE Loss Contours")
        st.plotly_chart(fig_contour, use_container_width=True)
        
    with col2:
        st.subheader("3D Surface Plot")
        fig_surface = go.Figure(data=[go.Surface(z=Z_grid, x=m_range, y=b_range, colorscale='Viridis', opacity=0.9)])
        fig_surface.add_trace(go.Scatter3d(x=[m_val], y=[b_val], z=[current_mse], mode='markers', name='Current Position', marker=dict(color='red', size=8)))
        fig_surface.update_layout(scene=dict(xaxis_title='m', yaxis_title='b', zaxis_title='MSE Error Level'), margin=dict(l=0, r=0, b=0, t=30))
        st.plotly_chart(fig_surface, use_container_width=True)

    st.success("**Key Takeaway:** The Loss Landscape for Mean Squared Error is perfectly completely bowl-shaped (convex). Because of this, Gradient Descent will always slide down into the single global minimum if appropriately tuned.")


with tab4:
    st.header("Gradient Descent in Action")
    st.write("Gradient Descent is the optimization algorithm used to train models. It automatically calculates the slope (gradient) of the loss landscape to adjust parameters $m$ and $b$ step-by-step to walk downhill!")
    
    # Run gradient descent tracking
    history = gradient_descent(X, y, m_val, b_val, learning_rate, n_iterations)
    m_hist = [h['m'] for h in history]
    b_hist = [h['b'] for h in history]
    
    # Determine frames
    step_size = max(1, len(m_hist) // 50) # Approx 50 frames to ensure smooth web animation
    frame_indices = list(range(0, len(m_hist), step_size))
    if len(m_hist) - 1 not in frame_indices:
        frame_indices.append(len(m_hist) - 1)
        
    frames = [
        go.Frame(
            data=[go.Scatter(x=m_hist[:k+1], y=b_hist[:k+1], mode='lines+markers', line=dict(color='white', width=2), marker=dict(color='white', size=5))],
            name=f"Iter {k}"
        )
        for k in frame_indices
    ]
    
    fig_gd = go.Figure(data=go.Contour(z=Z_grid, x=m_range, y=b_range, colorscale='Viridis'))
    fig_gd.add_trace(go.Scatter(x=[m_hist[0]], y=[b_hist[0]], mode='markers', line=dict(color='white', width=2), marker=dict(color='white', size=8)))
    
    # Update Frames
    fig_gd.update(frames=frames)
    
    # Layout and Buttons for animation
    fig_gd.update_layout(
        updatemenus=[dict(
            type="buttons",
            buttons=[
                dict(label="▶ Play Trajectory", method="animate", args=[None, dict(frame=dict(duration=80, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                dict(label="⏸️ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])
            ],
            x=0.0, y=1.1, xanchor="left", yanchor="top", direction="left"
        )],
        sliders=[dict(
            steps=[dict(method='animate', args=[[f.name], dict(mode='immediate', frame=dict(duration=80, redraw=True), transition=dict(duration=0))], label=f.name.split()[-1]) for f in frames],
            active=0, x=0.0, y=-0.1, len=1.0, currentvalue=dict(font=dict(size=15), prefix="Iteration: ", visible=True)
        )],
        xaxis_title="Slope (m)", yaxis_title="Intercept (b)", title="Gradient Descent Optimizer Path"
    )
    
    st.plotly_chart(fig_gd, use_container_width=True)
    
    col_k, col_v = st.columns(2)
    col_k.metric("Starting Location", f"m={m_val:.2f}, b={b_val:.2f}")
    col_v.metric("Final Converged Location", f"m={m_hist[-1]:.2f}, b={b_hist[-1]:.2f}")
    
    st.success("**Key Takeaway:** It begins by taking massive leaps on steep parts of the loss landscape, but beautifully slows down and takes miniature steps as it approaches the flat global minimum.")


with tab5:
    st.header("Learning Rate Experiments")
    st.write("The Learning Rate ($\\alpha$) is arguably the most crucial hyperparameter. It determines the scale of steps. Test what happens when it is too small, just right, or aggressively large.")
    
    col_a, col_b, col_c = st.columns(3)
    lr_small = col_a.number_input("Small LR (Crawling)", value=0.001, format="%f")
    lr_opt = col_b.number_input("Optimal LR (Steady)", value=0.04, format="%f")
    lr_large = col_c.number_input("Large LR (Diverging)", value=0.08, format="%f")
    
    hist_small = gradient_descent(X, y, -5, -5, lr_small, n_iterations)
    hist_opt = gradient_descent(X, y, -5, -5, lr_opt, n_iterations)
    hist_large = gradient_descent(X, y, -5, -5, lr_large, n_iterations)
    
    fig_lr = go.Figure()
    fig_lr.add_trace(go.Scatter(x=np.arange(len(hist_small)), y=[h['cost'] for h in hist_small], mode='lines', name=f'Small LR ({lr_small})'))
    fig_lr.add_trace(go.Scatter(x=np.arange(len(hist_opt)), y=[h['cost'] for h in hist_opt], mode='lines', name=f'Optimal LR ({lr_opt})'))
    fig_lr.add_trace(go.Scatter(x=np.arange(len(hist_large)), y=[h['cost'] for h in hist_large], mode='lines', name=f'Large LR ({lr_large})'))
    
    fig_lr.update_layout(title="Learning Curve: Cost History Over Epochs", xaxis_title="Training Iteration", yaxis_title="Mean Squared Error Cost", yaxis=dict(type='log'), hovermode="x unified")
    st.plotly_chart(fig_lr, use_container_width=True)
    
    st.success("**Key Takeaway:** If the learning rate is too small, your model trains excruciatingly slow. If it is too large, the optimizer overshoots the minimum point on the loss curve and diverges into infinity!")


with tab6:
    st.header("Noise & Outliers Impact")
    st.write("Real-world application datasets are rarely perfectly clean. Watch how a rigorous algorithm shifts to adapt to inherent noise and extreme isolated outliers.")
    
    # Analytical best fit line (least squares method via polyfit)
    try:
        y_clean = true_m * X + true_b
        m_clean, b_clean = np.polyfit(X, y_clean, 1)
        m_current, b_current = np.polyfit(X, y, 1)
        
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Current Data Pool', marker=dict(color='gray', size=8)))
        fig_comp.add_trace(go.Scatter(x=X, y=m_clean*X + b_clean, mode='lines', name='True Baseline Line', line=dict(color='mediumseagreen', dash='dash', width=3)))
        fig_comp.add_trace(go.Scatter(x=X, y=m_current*X + b_current, mode='lines', name='Algorithm Best Fit', line=dict(color='crimson', width=3)))
        
        fig_comp.update_layout(title="Algorithm Resilience on Messy Datasets", xaxis_title="X", yaxis_title="y")
        st.plotly_chart(fig_comp, use_container_width=True)
    except Exception as e:
        st.warning("Could not calculate fits. Try refreshing.")
        
    st.success("**Key Takeaway:** Due to how geometric distance works, an outlier aggressively pulls the entire best fit line towards it. Linear regression algorithms can be profoundly sensitive to massive outliers (lacking dataset robustness).")
