import streamlit as st
import numpy as np
import pandas as pd
import json
import plotly.graph_objects as go
import os

st.set_page_config(page_title="VoltVision", layout="wide", page_icon="⚡")

st.sidebar.title("⚡ VoltVision")
st.sidebar.markdown(
    "**VoltVision** is an enterprise-grade AI forecasting engine. "
    "It fuses historical grid load consumption with multivariate environmental data "
    "(PCA-optimized weather patterns and holiday vectors). \n\n"
    "Powered by deep **Long Short-Term Memory (LSTM)** neural architecture, this system "
    "captures complex, non-linear time-series dependencies to deliver hyper-accurate "
    "capacity predictions on a national scale."
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style="
        background: linear-gradient(145deg, #1a1a1a, #232323);
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #333;
        text-align: center;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.5);
    ">
        <div style="font-size: 0.8rem; color: #a3a3a3; letter-spacing: 1.2px; font-weight: 600; text-transform: uppercase; margin-bottom: 5px;">
            Engineered By
        </div>
        <div style="font-size: 1.3rem; color: #00E676; font-weight: 800; font-family: 'Inter', sans-serif; margin-bottom: 3px;">
            Kuldeep Singh
        </div>
        <div style="font-size: 0.85rem; color: #cccccc; font-style: italic;">
            Lead AI Architect & Quant Researcher
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Try to load existing predictions
preds_path = "./results/lstm/multivariate/prediction.json"
actuals_path = "./results/lstm/multivariate/actuals.json"

st.sidebar.markdown("---")
st.sidebar.subheader("Dashboard Options")
app_mode = st.sidebar.radio("Navigation", ["🔍 Forecast Dashboard", "⚙️ Retrain Neural Network"])

def load_data():
    # This function looks for the AI's prediction files on your computer.
    # It reads 'prediction.json' (what the AI guessed) and 'actuals.json' (what really happened).
    # If it finds them, it gives them back so our web dashboard can draw graphs and show results!
    if os.path.exists(preds_path) and os.path.exists(actuals_path):
        with open(preds_path, "r") as f:
            predictions = np.array(json.load(f))
        with open(actuals_path, "r") as f:
            actuals = np.array(json.load(f))
        return predictions, actuals
    return None, None

def plot_interactive_forecast(predictions, actuals, cv_index=0, days=21):
    # This function draws the main interactive line chart.
    # It takes the AI's guesses and the real historical data, and creates a beautiful graph.
    # It lets you hover over lines, zoom in, and see exactly where the AI was right or wrong!
    hours = days * 24
    if hours > predictions.shape[1]:
        hours = predictions.shape[1]
        
    p_data = predictions[cv_index][:hours].flatten()
    a_data = actuals[cv_index][:hours].flatten()
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=a_data, mode='lines', name='Actual Grid Load', line=dict(color='#FFD700', width=2)))
    fig.add_trace(go.Scatter(y=p_data, mode='lines', name='AI Predicted Load', line=dict(color='#00E676', width=2, dash='dot')))
    
    fig.update_layout(
        title=f"Energy Grid Load Forecast vs Actual ({days} Days)",
        xaxis_title="Hours",
        yaxis_title="Total Energy Demand (MW)",
        hovermode="x unified",
        template="plotly_dark"
    )
    return fig

if app_mode == "🔍 Forecast Dashboard":
    st.title("Electricity Load Analysis and Forecasting using Machine Learning 💡")
    st.markdown("Analyze how accurately the VoltVision Neural Network forecasted true consumption peaks and valleys over multi-week periods.")
    
    predictions, actuals = load_data()
    
    if predictions is not None:
        maes = [np.mean(np.abs(a - p)) for a, p in zip(actuals, predictions)]
        mapes = [np.mean(np.abs((a - p) / a)) * 100 for a, p in zip(actuals, predictions)]
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Average MAE", f"{np.mean(maes):.1f} MW")
        col2.metric("Mean Accuracy Error (MAPE)", f"{np.mean(mapes):.2f} %")
        col3.metric("Cross-Validation Runs", len(predictions))
        
        st.markdown("### Interactive Forecast Visualization")
        cv_select = st.selectbox("Select Validation Set", range(len(predictions)))
        days_select = st.slider("Time Window (Days)", min_value=1, max_value=30, value=14)
        
        st.plotly_chart(plot_interactive_forecast(predictions, actuals, cv_select, days_select), use_container_width=True)
        
        st.markdown("### Accuracy Density (Scatter Map)")
        fig_scatter = go.Figure(data=go.Scatter(
            x=actuals.flatten(), y=predictions.flatten(), mode='markers',
            marker=dict(color='#FFD700', opacity=0.3, size=5)
        ))
        min_v = int(min(actuals.flatten()))
        max_v = int(max(actuals.flatten()))
        fig_scatter.add_trace(go.Scatter(x=[min_v, max_v], y=[min_v, max_v], mode='lines', line=dict(color='#00E676', dash='dash'), name='Perfect Accuracy Line'))
        fig_scatter.update_layout(title="Prediction Stability Mapping", template="plotly_dark", xaxis_title="Actual MW", yaxis_title="Forecasted MW")
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # New Analytical Distribution Graph
        st.markdown("### AI Assessment: Residual Error Distribution")
        errors = (actuals - predictions).flatten()
        fig_hist = go.Figure(data=[go.Histogram(x=errors, nbinsx=50, marker_color='#00E676')])
        fig_hist.add_vline(x=0, line_dash="dash", line_color="white", annotation_text="Perfect 0-Error")
        fig_hist.update_layout(template="plotly_dark", xaxis_title="Error Magnitude (MW)", yaxis_title="Hourly Frequency Matrix")
        st.plotly_chart(fig_hist, use_container_width=True)
        
        # New Hourly Average Load Mapper
        st.markdown("### AI Assessment: Hourly Periodic Accuracy (00:00 - 23:00)")
        flat_acts = actuals.flatten()
        flat_preds = predictions.flatten()
        lim = (len(flat_acts) // 24) * 24
        
        fig_hourly = go.Figure()
        fig_hourly.add_trace(go.Scatter(x=np.arange(24), y=flat_acts[:lim].reshape(-1, 24).mean(axis=0), mode='lines+markers', name='Average Actual MW', line=dict(color='#FFD700')))
        fig_hourly.add_trace(go.Scatter(x=np.arange(24), y=flat_preds[:lim].reshape(-1, 24).mean(axis=0), mode='lines+markers', name='Average AI Forecasted MW', line=dict(dash='dot', color='#00E676')))
        fig_hourly.update_layout(template="plotly_dark", xaxis_title="Hour of the Day", yaxis_title="Average MegaWatts (MW)", hovermode="x unified")
        st.plotly_chart(fig_hourly, use_container_width=True)
        
    else:
        st.warning("No prediction components found! Go to the Retrain interface to compile a new Neural Network.")

elif app_mode == "⚙️ Retrain Neural Network":
    st.title("Network Deployment Terminal 🚀")
    st.markdown("Use this terminal to manually trigger the LSTM backend for a new dataset timeframe.")
    
    with st.form("train_form"):
        st.write("Configuration Options")
        start_d = st.date_input("Start Sequence Date", pd.to_datetime('2017-01-01'))
        stop_d = st.date_input("End Sequence Date", pd.to_datetime('2017-12-31'))
        epochs = st.number_input("Neural Epochs (Passes)", min_value=1, max_value=500, value=25)
        lr = st.number_input("Learning Rate", value=0.001, format="%.4f")
        submit = st.form_submit_button("Compile & Train Network")
        
    if submit:
        st.info("System is compiling the backend Neural Network. Please wait...")
        import subprocess
        import sys
        
        log_container = st.empty()
        
        with st.spinner("Executing Deep Learning Pipeline... This may take several minutes."):
            cmd = [sys.executable, "2_train_and_plot.py", "--start", str(start_d), "--stop", str(stop_d), "--epochs", str(epochs), "--lr", str(lr)]
            
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
            
            output_log = "--- Neural Execution Log Starting ---\n"
            log_container.code(output_log, language="bash")
            
            # Dynamically stream terminal logic natively into the web dashboard
            for line in iter(process.stdout.readline, ''):
                output_log += line
                
                # Truncate string slightly so UI doesn't crash from overload
                if len(output_log) > 4000:
                    output_log = output_log[-4000:]
                    
                log_container.code(output_log, language="bash")
                
            process.stdout.close()
            process.wait()
            
            if process.returncode == 0:
                st.success("Successfully retrained the entire network! Go back to the 'Forecast Dashboard' tab on the left to review the new charts.")
            else:
                st.error("Training Error Occurred.")
                st.code(process.stderr.read(), language="bash")
